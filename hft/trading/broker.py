"""One Alpaca paper account trading several stocks, one order book per stock.

Each `SymbolBook` reuses `AlpacaBroker`'s tested order path (durable intent and
client order id before POST, lookup by the same id, cumulative fills, refusal
handling) without its single-stock constructor. `PortfolioBroker` owns the
account lock, saved state, startup checks and a reconciliation covering every
configured stock plus the account cash.
"""

from decimal import Decimal
from fractions import Fraction
from urllib.parse import urlencode

from ..account import Account, decimal
from ..broker import AlpacaBroker, BrokerIntegrityError, BrokerOrder, cash_tolerance
from ..risk import RiskDecision
from ..state import AccountStateStore

MAX_REJECTIONS_PER_SESSION = 3
# Largest numerator or denominator of a split ratio the ledger adopts (e.g. 20-for-1, 3-for-2).
MAX_SPLIT_TERM = 100


class SymbolBook(AlpacaBroker):
    """Per-stock order state; account-level work is delegated to the portfolio."""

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
        self, client, budgets, costs, risk_factory, *, run_dir, identity, clock, book_class=None
    ):
        if client.mode != "broker-paper":
            raise ValueError("multi-stock trading runs on the paper account only")
        if not budgets:
            raise ValueError("at least one stock is required")
        self.client, self.clock, self.identity = client, clock, identity
        book_class = book_class or SymbolBook
        self.budgets = {s: decimal(b) for s, b in budgets.items()}
        self.account_snapshot = client.request("GET", "/v2/account")
        self.account_id = self.account_snapshot["id"]
        # Same lock key as broker-paper: one bot per paper account, whatever the run name.
        self.store = AccountStateStore(self.account_id, client.mode, root=run_dir)
        self.store.__enter__()
        try:
            AlpacaBroker._active_account(self.account_snapshot)
            for symbol in self.budgets:
                asset = client.request("GET", f"/v2/assets/{symbol}")
                if (
                    asset.get("status", "active") != "active"
                    or not asset.get("tradable")
                    or not asset.get("fractionable")
                    or asset.get("class", asset.get("asset_class")) != "us_equity"
                ):
                    raise ValueError(f"{symbol} must be an active, tradable, fractionable stock")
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
                for symbol, saved in state["books"].items():
                    book = book_class(
                        self, symbol, Account.from_state(saved["account"]), risk_factory(symbol)
                    )
                    book.risk.restore(saved["risk"])
                    book.pending = (
                        BrokerOrder.restore(saved["pending"]) if saved["pending"] else None
                    )
                    self.books[symbol] = book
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
                if sum(self.budgets.values(), Decimal(0)) > free:
                    raise ValueError("stock budgets exceed the paper account's non-borrowed cash")
                self.remote_initial_cash = decimal(self.account_snapshot["cash"])
                self.cash_anchor = None
                # Activities posted before the run are already in its starting cash.
                self.income_ids = {r.get("id") for r in self._cash_activities()}
                # Likewise splits already in the account's history cannot explain a later change.
                self.split_ids = self._known_split_ids()
                for symbol, budget in self.budgets.items():
                    self.books[symbol] = book_class(
                        self, symbol, Account(budget, costs), risk_factory(symbol)
                    )
            self.refresh()
            self.recovered_fills = self.poll()
            self.reconcile()
            self.save()
        except BaseException:
            self.close()
            raise

    def book(self, symbol) -> SymbolBook:
        return self.books[symbol]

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
        for symbol, book in self.books.items():
            try:
                fills += [(symbol, e) for e in book.poll()]
            except BrokerIntegrityError:
                raise  # the broker contradicts the ledger: stop for review
            except (RuntimeError, OSError) as error:
                self.poll_errors[symbol] = str(error)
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
        held = {}
        for p in positions:
            if p["symbol"] not in self.books or decimal(p["qty"]) < 0:
                raise RuntimeError(f"unexpected broker position: {p['symbol']}")
            held[p["symbol"]] = decimal(p["qty"])
        for symbol, book in self.books.items():
            if held.get(symbol, Decimal(0)) != book.account.position and not self._book_split(
                symbol, book, held.get(symbol, Decimal(0))
            ):
                raise RuntimeError(f"broker inventory mismatch: {symbol}")
        pending = {b.pending.intent.client_order_id: s for s, b in self.books.items() if b.pending}
        for order in self.client.request("GET", "/v2/orders?status=open&limit=500"):
            if pending.get(order.get("client_order_id")) != order.get("symbol"):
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

    def _book_split(self, symbol, book, broker_quantity):
        """Scale the ledger to a stock split the broker has applied; False when it is not one.

        A held stock that splits changes the broker's quantity with no fill: the SNDK
        8-for-1 split left a ledger of 1.547708 against 12.381664, and every restart
        stopped on the mismatch until the book was liquidated by hand. A change counts as
        a split only when all of these hold, so every other disagreement still stops the
        run for review:

        - the ledger holds the stock and has no order in flight (a fill would be misread);
        - the broker/ledger quantity is an exact ratio of small whole numbers (at most
          `MAX_SPLIT_TERM`), so no fractional share was cashed out or traded;
        - the broker posted a SPLIT activity for the stock that is not already booked,
          or in the account's history when the run started. Alpaca posts two rows per
          split (REMOVE with the old negative quantity, ADD with the new one); when a
          single such pair is present its quantities must give the same ratio as the
          ledger against the broker, or the run stops for review.
        """
        position = book.account.position
        if position <= 0 or broker_quantity <= 0 or book.pending:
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
        book.account.apply_split(
            ratio.numerator, ratio.denominator, self.clock(), f"SPLIT:{new[0]['id']}"
        )
        self.split_ids.update(r["id"] for r in new)
        self.save()  # the adjusted ledger and its activity id are one fact: persist them together
        return True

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

        Dividends on the run's stocks are credited to that stock's ledger. Regulatory
        fees (SEC, FINRA TAF, CAT) arrive hours after the trades they charge, for the
        whole account: a fee dated a day on which the run's stocks sold is split over
        those stocks by sale proceeds; a fee for days the run did not sell (another run
        on the same account) is recorded as external. Returns the total booked to the
        run's ledgers, or None when the activities do not explain the difference.
        """
        new = [
            r
            for r in self._cash_activities()
            if r.get("id") not in self.income_ids
            and (
                str(r.get("activity_type", "")).startswith("DIV")
                and r.get("symbol") in self.books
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
                self.books[r["symbol"]].account.record_income(amount, self.clock(), source)
                booked += amount
            else:
                shares = self._sale_proceeds(str(r.get("date", "")))
                if shares:
                    whole = sum(shares.values(), Decimal(0))
                    for symbol, proceeds in shares.items():
                        part = amount * proceeds / whole
                        self.books[symbol].account.record_income(part, self.clock(), source)
                        booked += part
                else:
                    external.append({"id": r["id"], "date": r.get("date"), "amount": str(amount)})
            self.income_ids.add(r["id"])
        return booked

    def _cash_activities(self):
        """The latest dividend and fee activities on the account."""
        rows = []
        for kind in ("DIV", "FEE"):
            query = urlencode({"direction": "desc", "page_size": 100})
            rows += self.client.request("GET", f"/v2/account/activities/{kind}?{query}") or []
        return rows

    def _sale_proceeds(self, day):
        """Sale proceeds per stock of this run on `day` (New York date)."""
        from datetime import UTC, datetime
        from zoneinfo import ZoneInfo

        proceeds = {}
        for symbol, book in self.books.items():
            for fill in book.account.fills:
                stamp = datetime.fromtimestamp(fill.timestamp_ns / 1e9, UTC)
                if (
                    fill.signed_quantity < 0
                    and stamp.astimezone(ZoneInfo("America/New_York")).date().isoformat() == day
                ):
                    proceeds[symbol] = (
                        proceeds.get(symbol, Decimal(0)) - fill.signed_quantity * fill.price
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
                    s: {
                        "account": b.account.to_state(),
                        "risk": b.risk.to_state(),
                        "pending": b.pending.state() if b.pending else None,
                    }
                    for s, b in getattr(self, "books", {}).items()
                },
            }
        )

    def close(self):
        if getattr(self, "store", None):
            self.store.__exit__()
