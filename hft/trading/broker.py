"""One Alpaca paper account trading several stocks, one order book per book key.

Each `SymbolBook` reuses `AlpacaBroker`'s tested order path (durable intent and
client order id before POST, lookup by the same id, cumulative fills, refusal
handling) without its single-stock constructor. `PortfolioBroker` owns the
account lock, saved state, startup checks and a reconciliation covering every
configured stock plus the account cash.

A book is keyed `(sleeve, symbol)` (`BookKey`). A *legacy* run passes `budgets` keyed
by plain symbol strings: every book is in the sleeve `"default"` and the saved state
and journals keep the pre-sleeve layout, so runs started before sleeves resume
unchanged. A *sleeve* run passes `(sleeve, symbol)` keys: several sleeves (strategies)
may hold the same stock in separate books, state keys read `"sleeve/symbol"` and
journals live in `<log dir>/<sleeve>/`. The broker only knows positions per symbol, so
reconciliation compares each symbol with the sum over its sleeves' books.
"""

import re
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlencode

from ..account import Account, decimal
from ..broker import (
    AlpacaBroker,
    BrokerHTTPError,
    BrokerIntegrityError,
    BrokerOrder,
    cash_tolerance,
)
from ..risk import RiskDecision
from ..state import AccountStateStore

MAX_REJECTIONS_PER_SESSION = 3
# Largest numerator or denominator of a split ratio the ledger adopts (e.g. 20-for-1, 3-for-2).
MAX_SPLIT_TERM = 100
DEFAULT_SLEEVE = "default"
# Sleeve names become directory names and state-key prefixes, so keep them plain.
SLEEVE_NAME = re.compile(r"[A-Za-z0-9_-]+")
# One request lists every active US stock; names missing from it are looked up one by one.
ASSET_LIST = "/v2/assets?status=active&asset_class=us_equity"


def _asset_problem(asset) -> str | None:
    """Why an Alpaca asset record cannot be traded here, or None when it can."""
    if not isinstance(asset, dict):
        return "no asset record"
    if asset.get("status", "active") != "active":
        return "inactive"
    if not asset.get("tradable"):
        return "not tradable"
    if not asset.get("fractionable"):
        return "not fractionable"
    if asset.get("class", asset.get("asset_class")) != "us_equity":
        return "not a US stock"
    return None


def asset_problems(client, symbols) -> dict[str, str]:
    """`{symbol: reason}` for every symbol that is not an active, tradable, fractionable
    US stock (empty when all are). Read-only: one bulk `GET /v2/assets` call, then a
    per-symbol GET only for names the bulk list lacks (so a stale or partial list cannot
    hide a valid name); a 404 there is an offender, other errors propagate."""
    listed = client.request("GET", ASSET_LIST)
    index = {}
    for asset in listed if isinstance(listed, list) else ():
        if isinstance(asset, dict) and isinstance(asset.get("symbol"), str):
            index[asset["symbol"]] = asset
    problems = {}
    for symbol in sorted(set(symbols)):
        asset = index.get(symbol)
        if asset is None:
            try:
                asset = client.request("GET", f"/v2/assets/{symbol}")
            except BrokerHTTPError as error:
                if error.status != 404:
                    raise
                asset = None
        problem = _asset_problem(asset)
        if problem is not None:
            problems[symbol] = problem
    return problems


def check_assets(client, symbols) -> None:
    """Raise one `ValueError` naming EVERY symbol that cannot be traded (`asset_problems`)."""
    problems = asset_problems(client, symbols)
    if problems:
        listed = ", ".join(f"{s} ({why})" for s, why in problems.items())
        raise ValueError(
            f"{len(problems)} symbol(s) must be active, tradable, fractionable stocks: {listed}"
        )


BookKey = tuple[str, str]  # (sleeve, symbol)


def _state_key(raw: str) -> BookKey:
    """The book key a saved state key stands for (plain symbols are legacy default books)."""
    sleeve, separator, symbol = raw.rpartition("/")
    return (sleeve, symbol) if separator else (DEFAULT_SLEEVE, raw)


class SymbolBook(AlpacaBroker):
    """Per-book order state; account-level work is delegated to the portfolio."""

    sleeve = DEFAULT_SLEEVE  # set by the portfolio for sleeve runs

    def __init__(self, portfolio, symbol, account, risk):
        self.portfolio, self.client, self.symbol = portfolio, portfolio.client, symbol
        self.account, self.risk, self.clock = account, risk, portfolio.clock
        self.pending = None
        self.rejections = 0
        self.max_live_notional = None
        self.recovered_fills = ()
        self.last_error = None
        self.live_sessions = 0

    @property
    def refreshed_ns(self):
        return self.portfolio.refreshed_ns

    @property
    def market_clock(self):
        return self.portfolio.market_clock

    @property
    def account_snapshot(self):
        return self.portfolio.account_snapshot

    def _save(self):
        self.portfolio.save()

    def refresh(self):
        self.portfolio.refresh()

    def reconcile(self):
        return self.portfolio.reconcile()

    def submit(self, intent, snapshot, now_ns=None):
        if self.rejections >= MAX_REJECTIONS_PER_SESSION and not intent.emergency:
            return RiskDecision(False, "rejection_limit")
        return super().submit(intent, snapshot, now_ns)

    def close(self):
        """The portfolio owns the account lock."""


class PortfolioBroker:
    def __init__(
        self,
        client,
        budgets,
        costs,
        risk_factory,
        *,
        run_dir,
        identity,
        clock,
        book_class=None,
        total_budget=None,
    ):
        """`total_budget` (sleeve runs only) is the most the run ever deploys; the start
        check compares the account's free cash with it instead of the sum of book budgets.

        A portfolio run gives every book its sleeve's whole capital as a soft cap, so books
        of the same sleeve share one capital and their budgets overlap: their sum says
        nothing about the cash the run needs. Legacy runs (and sleeve runs without it) keep
        the sum of the book budgets.
        """
        if client.mode != "broker-paper":
            raise ValueError("multi-stock trading runs on the paper account only")
        if not budgets:
            raise ValueError("at least one stock is required")
        self.client, self.clock, self.identity = client, clock, identity
        book_class = book_class or SymbolBook
        self.sleeved = self._sleeved(budgets)
        if total_budget is not None:
            total_budget = decimal(total_budget)
            if not self.sleeved or not total_budget.is_finite() or total_budget <= 0:
                raise ValueError("total_budget is a positive amount for sleeve runs only")
        self.budgets = {
            key if self.sleeved else (DEFAULT_SLEEVE, key): decimal(b) for key, b in budgets.items()
        }
        self.account_snapshot = client.request("GET", "/v2/account")
        self.account_id = self.account_snapshot["id"]
        # Same lock key as broker-paper: one bot per paper account, whatever the run name.
        self.store = AccountStateStore(self.account_id, client.mode, root=run_dir)
        self.store.__enter__()
        try:
            AlpacaBroker._active_account(self.account_snapshot)
            check_assets(client, {symbol for _, symbol in self.budgets})
            state = self.store.load()
            self.books = {}
            # Run-level state owned by the runner (e.g. the account guard), saved with books.
            self.extra = dict(state.get("extra", {})) if state else {}
            if state:
                if state["identity"] != identity:
                    raise ValueError("run identity changed; start a new run name")
                self.remote_initial_cash = decimal(state["remote_initial_cash"])
                self.cash_anchor = state.get("cash_anchor")
                self.income_ids = set(state.get("income_ids", []))
                if "split_ids" in state:
                    self.split_ids = set(state["split_ids"])
                else:
                    # Saved before splits were tracked: every split the account already shows
                    # is unbooked or predates the run, so none may explain a later change.
                    self.split_ids = self._known_split_ids()
                for raw, saved in state["books"].items():
                    key = _state_key(raw)
                    if self.sleeved != ("/" in raw):
                        raise ValueError(
                            "saved state and configured budgets disagree on sleeves; "
                            "a run is either sleeve-keyed or plain-symbol-keyed"
                        )
                    book = self._new_book(
                        book_class, key, Account.from_state(saved["account"]), risk_factory
                    )
                    book.risk.restore(saved["risk"])
                    book.pending = (
                        BrokerOrder.restore(saved["pending"]) if saved["pending"] else None
                    )
                    self.books[key] = book
            else:
                if client.request("GET", "/v2/positions") or client.request(
                    "GET", "/v2/orders?status=open&limit=500"
                ):
                    raise ValueError(
                        "paper account must be flat with no open orders to start a run"
                    )
                free = min(
                    decimal(self.account_snapshot["cash"]),
                    decimal(
                        self.account_snapshot.get(
                            "non_marginable_buying_power", self.account_snapshot["cash"]
                        )
                    ),
                )
                needed = (
                    sum(self.budgets.values(), Decimal(0)) if total_budget is None else total_budget
                )
                if needed > free:
                    raise ValueError("stock budgets exceed the paper account's non-borrowed cash")
                self.remote_initial_cash = decimal(self.account_snapshot["cash"])
                self.cash_anchor = None
                # Activities posted before the run are already in its starting cash.
                self.income_ids = {r.get("id") for r in self._cash_activities()}
                # Likewise splits already in the account's history cannot explain a later change.
                self.split_ids = self._known_split_ids()
                for key, budget in self.budgets.items():
                    self.books[key] = self._new_book(
                        book_class, key, Account(budget, costs), risk_factory
                    )
            self.refresh()
            self.recovered_fills = self.poll()
            self.reconcile()
            self.save()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _sleeved(budgets) -> bool:
        """True for `(sleeve, symbol)` budget keys, False for plain symbols; mixing is an error."""
        kinds = {isinstance(key, tuple) for key in budgets}
        if len(kinds) > 1:
            raise ValueError("budgets cannot mix plain symbols and (sleeve, symbol) keys")
        if True in kinds:
            for key in budgets:
                if len(key) != 2:
                    raise ValueError("sleeve budgets are keyed (sleeve, symbol)")
                if not SLEEVE_NAME.fullmatch(str(key[0])):
                    raise ValueError(f"invalid sleeve name: {key[0]!r}")
        return True in kinds

    def _new_book(self, book_class, key: BookKey, account, risk_factory) -> SymbolBook:
        """A book for `key`; the risk factory gets the budget key (symbol or BookKey)."""
        sleeve, symbol = key
        book = book_class(self, symbol, account, risk_factory(key if self.sleeved else symbol))
        book.sleeve = sleeve
        return book

    def book(self, sleeve_or_symbol, symbol=None) -> SymbolBook:
        """`book(sleeve, symbol)`; `book(symbol)` is the legacy default-sleeve form."""
        key = (DEFAULT_SLEEVE, sleeve_or_symbol) if symbol is None else (sleeve_or_symbol, symbol)
        return self.books[key]

    def positions_by_symbol(self) -> dict[str, Decimal]:
        """Ledger position per symbol, summed over every sleeve's book (what the broker holds)."""
        held: dict[str, Decimal] = {}
        for (_, symbol), book in self.books.items():
            held[symbol] = held.get(symbol, Decimal(0)) + book.account.position
        return held

    def _label(self, key: BookKey):
        """How callers see a book in fills and poll errors: the symbol (legacy) or the key."""
        return key if self.sleeved else key[1]

    def journal_path(self, log_dir, book: SymbolBook, started_ns) -> Path:
        """Journal file of `book` for the run started at `started_ns`, in the run's layout."""
        log_dir = Path(log_dir)
        if self.sleeved:
            log_dir = log_dir / book.sleeve
        return log_dir / f"{book.symbol}-{started_ns}.jsonl"

    def journal_metadata(self, book: SymbolBook) -> dict:
        """Extra `start` row metadata: the sleeve, for sleeve runs only."""
        return {"sleeve": book.sleeve} if self.sleeved else {}

    def refresh(self):
        self.account_snapshot = self.client.request("GET", "/v2/account")
        AlpacaBroker._active_account(self.account_snapshot)
        self.market_clock = self.client.request("GET", "/v2/clock")
        self.refreshed_ns = self.clock()

    def start_session(self):
        for book in self.books.values():
            book.rejections = 0

    def poll(self):
        """Fills from every book; one failing book cannot hide another book's fills."""
        fills, self.poll_errors = [], {}
        for key, book in self.books.items():
            try:
                fills += [(self._label(key), e) for e in book.poll()]
            except BrokerIntegrityError:
                raise  # the broker contradicts the ledger: stop for review
            except (RuntimeError, OSError) as error:
                self.poll_errors[self._label(key)] = str(error)
        return fills

    def cancel_all(self):
        """Request every cancel, then raise the first failure."""
        failure = None
        for book in self.books.values():
            try:
                book.cancel()
            except (RuntimeError, OSError) as error:
                failure = failure or error
        if failure:
            raise failure

    def reconcile(self):
        positions = self.client.request("GET", "/v2/positions")
        symbols = {symbol for _, symbol in self.books}
        held = {}
        for p in positions:
            if p["symbol"] not in symbols or decimal(p["qty"]) < 0:
                raise RuntimeError(f"unexpected broker position: {p['symbol']}")
            held[p["symbol"]] = decimal(p["qty"])
        # The broker nets every sleeve's shares of a symbol: compare with the summed ledgers.
        for symbol, ledger_position in self.positions_by_symbol().items():
            broker_quantity = held.get(symbol, Decimal(0))
            if broker_quantity != ledger_position and not self._book_split(symbol, broker_quantity):
                raise RuntimeError(f"broker inventory mismatch: {symbol}")
        pending: dict[str, BookKey] = {
            b.pending.intent.client_order_id: key for key, b in self.books.items() if b.pending
        }
        for order in self.client.request("GET", "/v2/orders?status=open&limit=500"):
            owner = pending.get(order.get("client_order_id"))
            if owner is None or owner[1] != order.get("symbol"):
                raise RuntimeError(f"unexpected broker order: {order.get('symbol')}")
        snapshot = self.client.request("GET", "/v2/account")
        AlpacaBroker._active_account(snapshot)
        # Compare cash changes since the last clean reconciliation, allowing the broker's
        # per-fill cent rounding, then re-anchor so the tolerance never accumulates.
        ledger = sum((b.account.cash for b in self.books.values()), Decimal(0))
        fills = sum(len(b.account.fills) for b in self.books.values())
        anchor = self.cash_anchor or {
            "broker": str(self.remote_initial_cash),
            "ledger": str(sum((b.account.initial_cash for b in self.books.values()), Decimal(0))),
            "fills": 0,
        }
        broker_cash = decimal(snapshot["cash"])
        expected = decimal(anchor["broker"]) + ledger - decimal(anchor["ledger"])
        tolerance = cash_tolerance(fills - anchor["fills"])
        if abs(broker_cash - expected) > tolerance:
            income = self._book_income(broker_cash - expected, tolerance)
            if income is None:
                raise RuntimeError("broker cash mismatch; trading stopped for reconciliation")
            ledger += income
        self.cash_anchor = {"broker": str(broker_cash), "ledger": str(ledger), "fills": fills}
        self.account_snapshot = snapshot
        return True

    def _book_split(self, symbol, broker_quantity):
        """Scale the ledgers to a stock split the broker has applied; False when it is not one.

        The broker's quantity is compared with the sum over every sleeve's book of the
        symbol; a split scales each of those books by the same ratio.

        A held stock that splits changes the broker's quantity with no fill: the SNDK
        8-for-1 split left a ledger of 1.547708 against 12.381664, and every restart
        stopped on the mismatch until the book was liquidated by hand. A change counts as
        a split only when all of these hold, so every other disagreement still stops the
        run for review:

        - the ledgers hold the stock and none has an order in flight (a fill would be misread);
        - the broker/ledger quantity is an exact ratio of small whole numbers (at most
          `MAX_SPLIT_TERM`), so no fractional share was cashed out or traded;
        - the broker posted a SPLIT activity for the stock that is not already booked,
          or in the account's history when the run started. Alpaca posts two rows per
          split (REMOVE with the old negative quantity, ADD with the new one); when a
          single such pair is present its quantities must give the same ratio as the
          ledger against the broker, or the run stops for review.
        """
        books = [b for (_, s), b in self.books.items() if s == symbol]
        position = sum((b.account.position for b in books), Decimal(0))
        if position <= 0 or broker_quantity <= 0 or any(b.pending for b in books):
            return False
        ratio = Fraction(broker_quantity) / Fraction(position)
        if ratio == 1 or max(ratio.numerator, ratio.denominator) > MAX_SPLIT_TERM:
            return False
        candidates = [r for r in self._split_activities() if r.get("symbol") == symbol]
        if any(not r.get("id") for r in candidates):
            return False  # a row that cannot be recorded as booked cannot explain a change
        new = [r for r in candidates if r["id"] not in self.split_ids]
        if not new:
            return False
        if not self._split_rows_agree(new, ratio):
            return False
        if not self._split_scales_exactly(books, ratio, broker_quantity):
            return False
        for book in books:
            if book.account.position > 0:  # a flat sleeve has nothing to scale
                book.account.apply_split(
                    ratio.numerator, ratio.denominator, self.clock(), f"SPLIT:{new[0]['id']}"
                )
        self.split_ids.update(r["id"] for r in new)
        self.save()  # the adjusted ledger and its activity id are one fact: persist them together
        return True

    @staticmethod
    def _split_scales_exactly(books, ratio, broker_quantity):
        """True when scaling every book by `ratio` gives finite decimals that sum to the broker's.

        A 1-for-3 reverse split of sleeves holding 1 and 2 shares would leave 1/3 and 2/3:
        no ledger can hold those, and rounding them would disagree with the broker. Checked
        before anything changes, so a refused split leaves every ledger as it was.
        """
        scaled = []
        for book in books:
            exact = Fraction(book.account.position) * ratio
            as_decimal = Decimal(exact.numerator) / Decimal(exact.denominator)
            if Fraction(as_decimal) != exact:
                return False
            scaled.append(as_decimal)
        return sum(scaled, Decimal(0)) == broker_quantity

    @staticmethod
    def _split_rows_agree(rows, ratio):
        """False when one REMOVE/ADD pair of SPLIT rows gives a ratio other than `ratio`."""
        removed = [abs(decimal(r["qty"])) for r in rows if r.get("qty") and decimal(r["qty"]) < 0]
        added = [decimal(r["qty"]) for r in rows if r.get("qty") and decimal(r["qty"]) > 0]
        if len(removed) != 1 or len(added) != 1:
            return True  # no single pair to compare (rows without quantities, several splits)
        return Fraction(added[0]) / Fraction(removed[0]) == ratio

    def _known_split_ids(self):
        """Ids of every SPLIT row the account currently shows (rows without an id are skipped)."""
        return {r["id"] for r in self._split_activities() if r.get("id")}

    def _split_activities(self):
        """The latest stock split activities on the account."""
        query = urlencode({"direction": "desc", "page_size": 100})
        return self.client.request("GET", f"/v2/account/activities/SPLIT?{query}") or []

    def _book_income(self, difference, tolerance):
        """Broker cash activities that explain a cash difference, booked once each.

        Dividends on the run's stocks are credited to the sleeves holding that stock, pro rata
        by quantity (to the first sleeve's book when none holds it). Regulatory
        fees (SEC, FINRA TAF, CAT) arrive hours after the trades they charge, for the
        whole account: a fee dated a day on which the run's stocks sold is split over
        the books that sold by sale proceeds; a fee for days the run did not sell (another run
        on the same account) is recorded as external. Returns the total booked to the
        run's ledgers, or None when the activities do not explain the difference.
        """
        new = [
            r
            for r in self._cash_activities()
            if r.get("id") not in self.income_ids
            and (
                str(r.get("activity_type", "")).startswith("DIV")
                and r.get("symbol") in {symbol for _, symbol in self.books}
                or r.get("activity_type") == "FEE"
            )
        ]
        total = sum((decimal(r["net_amount"]) for r in new), Decimal(0))
        # The broker rounds every activity row to the cent, so allow a cent per row.
        if not new or abs(difference - total) > tolerance + Decimal("0.01") * len(new):
            return None
        booked = Decimal(0)
        external = self.extra.setdefault("external_fees", [])
        for r in new:
            amount, source = decimal(r["net_amount"]), f"{r['activity_type']}:{r['id']}"
            if r["activity_type"] != "FEE":
                for key, part in self._by_holding(r["symbol"], amount).items():
                    self.books[key].account.record_income(part, self.clock(), source)
                booked += amount
            else:
                shares = self._sale_proceeds(str(r.get("date", "")))
                if shares:
                    whole = sum(shares.values(), Decimal(0))
                    for key, proceeds in shares.items():
                        part = amount * proceeds / whole
                        self.books[key].account.record_income(part, self.clock(), source)
                        booked += part
                else:
                    external.append({"id": r["id"], "date": r.get("date"), "amount": str(amount)})
            self.income_ids.add(r["id"])
        return booked

    def _by_holding(self, symbol, amount):
        """`amount` split over the books of `symbol` in proportion to the shares each holds.

        When no book holds shares (e.g. a dividend paid after the sale), the whole amount goes
        to the first book of the symbol in key order.
        """
        keys = sorted(key for key in self.books if key[1] == symbol)
        held = {
            k: self.books[k].account.position for k in keys if self.books[k].account.position > 0
        }
        if not held:
            return {keys[0]: amount}
        whole = sum(held.values(), Decimal(0))
        return {key: amount * quantity / whole for key, quantity in held.items()}

    def _cash_activities(self):
        """The latest dividend and fee activities on the account."""
        rows = []
        for kind in ("DIV", "FEE"):
            query = urlencode({"direction": "desc", "page_size": 100})
            rows += self.client.request("GET", f"/v2/account/activities/{kind}?{query}") or []
        return rows

    def _sale_proceeds(self, day):
        """Sale proceeds per book key of this run on `day` (New York date)."""
        from datetime import UTC, datetime
        from zoneinfo import ZoneInfo

        proceeds = {}
        for key, book in self.books.items():
            for fill in book.account.fills:
                stamp = datetime.fromtimestamp(fill.timestamp_ns / 1e9, UTC)
                if (
                    fill.signed_quantity < 0
                    and stamp.astimezone(ZoneInfo("America/New_York")).date().isoformat() == day
                ):
                    proceeds[key] = (
                        proceeds.get(key, Decimal(0)) - fill.signed_quantity * fill.price
                    )
        return proceeds

    def save(self):
        self.store.save(
            {
                "account_id": self.account_id,
                "mode": self.client.mode,
                "identity": self.identity,
                "remote_initial_cash": str(self.remote_initial_cash),
                "cash_anchor": getattr(self, "cash_anchor", None),
                "income_ids": sorted(getattr(self, "income_ids", set())),
                "split_ids": sorted(getattr(self, "split_ids", set())),
                "extra": getattr(self, "extra", {}),
                "books": {
                    (f"{sleeve}/{symbol}" if self.sleeved else symbol): {
                        "account": b.account.to_state(),
                        "risk": b.risk.to_state(),
                        "pending": b.pending.state() if b.pending else None,
                    }
                    for (sleeve, symbol), b in getattr(self, "books", {}).items()
                },
            }
        )

    def close(self):
        if getattr(self, "store", None):
            self.store.__exit__()
