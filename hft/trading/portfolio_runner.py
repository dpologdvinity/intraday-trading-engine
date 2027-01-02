"""Portfolio paper runner: several strategy sleeves on one paper account, sized by evidence.

`--strategy portfolio:<config.toml>` (`hft/trading/portfolio_config.py`) runs every sleeve of
the config in one process on one Alpaca paper account. Each `(sleeve, symbol)` pair has its
own book (`PortfolioBroker` in sleeve mode), so two sleeves may hold the same stock and the
broker's position is reconciled against their sum.

Schedule of a session (New York times from the config):

- `refresh_time` (08:55), once per session: `refresh` downloads the daily bars through
  yesterday (`hft.portfolio.live_bars.refresh_daily`), then the bars are rebuilt from disk
  (`load_live_bars`). After a restart in the same session only the rebuild runs. Without
  this session's bars nothing trades.
- Weekly allocator step: on the first session of an ISO week on or after
  `allocate_weekday` (and whenever no weights are saved yet), `_allocate` builds each
  sleeve's evidence (validation series plus this run's paper record) and calls
  `hft.portfolio.allocator.allocate`. The decision and its inputs go to
  `<log dir>/allocator.jsonl` (one row per session: a restart after a crash before the
  save allocates again without a second row); the applied weights are saved in
  `extra["portfolio"]`.
  Each weight is clipped to the sleeve's `fraction` (a clipped excess stays in cash) and
  the fallback gets the allocator's remainder. A `series` sleeve takes part in the
  allocation but has no live trader, so its weight also stays in cash. A sleeve whose config
  sets `weight_override` gets that weight in place of its evidence tier's (unless it is
  defunded), with reason `override`. The allocation's `allocator.jsonl` row records each
  configured override under `overrides`: weight, written reason, whether it was applied and the
  tier and weight the evidence alone gave.
- `trade_window` (09:31-10:30): once per session the account guard is checked, today's
  open (the latest trade) is appended to the bars (`with_today_open`), each sleeve decides
  and the books are marked; then orders move each trading sleeve's books toward their
  targets. After the window, unfilled entry limits are cancelled.

Decisions follow the backtester's hold rule (`hft.portfolio.backtest`): a non-empty target
list replaces the sleeve's holdings, `[]` keeps them, except on a month's first row where it
means cash. The runner evaluates the rows after the sleeve's last saved decision, up to
`hold + 3` rows back, so a decision missed while the machine was off is made up from the
row it was due on (closes of past rows are known, so this stays causal). Today's row holds
only the open. New names must clear the edge gate (`k` times the round-trip cost on traded,
unadjusted prices); names already held are kept, and exempt sleeves (the fallback) skip it.

Sizing: a target of weight `w` in a sleeve with allocator weight `a` is worth
`w x a x total_budget` dollars. Exits come first and depend on no data step: on every tick
in the window, names missing from the sleeve's saved decision (or all of a sleeve whose
weight is 0) are sold with day market orders, retried each minute, even when the morning
refresh, the bars or today's quotes failed. In a session with a new decision or a new
allocation, a holding worth more than `1 + TRIM_BAND` times its target is sold down once;
between them weights drift, as in the backtester. New names are bought with marketable
day limits 1% above the latest trade (`DAY_LIMIT`), each attempted once per decision: in
the deciding session, or in a later one if that session never reached the buy (a crash,
the 2% halt, no quotes all window, a multi-day halt released later in the month, or a
weekly allocation that funds a previously unfunded sleeve; the decision's `entered` and
`entries_session` record this). Like the backtester, which drops an unfilled buy and
keeps its weight in cash, a buy cancelled at the end of the window is not retried until
the next decision. A buy larger than the book's cash is capped and logged. In the same resizing sessions, a held name worth less than
`1 - TRIM_BAND` times its target gets one top-up buy for the shortfall (step `"topup"`,
priced and capped like an entry, attempted once per session, never after a trim of that
name in the session). A top-up missed in its resizing session (crash, halt, no fresh quote)
is not carried into later sessions like entries are; it waits for the next resizing session,
which recurs weekly, so the failure mode is idle cash. Top-ups are entries: the 2% halt and a multi-day halt block them, and
shadow sleeves send none. The edge gate is not applied to them, since it filters new names
and the decision already keeps the held one. Only top-ups may buy into a long book
(`OvernightBook.submit_order(add=True)`); the legacy bots never pass it. The backtester
resizes exactly; live leaves a 25% band each way (issue #32). A held name with no known trade price is
never marked or trimmed at its entry price: the session's mark waits and is retried.

Cash yield (`cash_symbol`, fallback sleeve only; spec
`docs/specs/2026-12-31-cash-yield-holding-design.md`): while the sleeve's saved decision is cash
(a month start with the trend filter off), its capital is held in that symbol, a Treasury bill
ETF, instead of cash (`_held_targets`). The sleeve then holds either the basket or the ETF,
never both: the ETF is bought for the sleeve's capital (capped by the book's cash, priced and
sent like an entry: a fresh trade, a day limit 1% above it) only once every other book of the
sleeve is flat with no order pending (`_swap_pending`), and when a new decision picks the
basket, `_exits` sells the ETF with a day market order on the next tick while the basket's
buys wait until that sale has filled, all in the same trade window. Unlike a decision's
entries, the ETF buy is a state, not a one-off: it is attempted once per session whenever the
sleeve is out of the market and flat, so a buy cancelled at the end of the window is sent
again in the next session. The 2% halt and the sleeve's multi-day halt block it like any
entry. In a resizing session the holding is trimmed back to the capital once it is worth more
than 2% above it (`CASH_TRIM_BAND`, instead of the 25% band: it stays within the sleeve's
budget, yet a week's accrued yield is not sold every Monday) and topped up below 75% of it,
like any holding. Sell first holds across the account too: sleeves with a cash holding
rebalance first in each step, and every sleeve's buys (entries and top-ups) wait while a cash
holding's sale is in flight (`_buy_waits`), so capital a weekly allocation moves from the
fallback to another sleeve is paid from the ETF's sale, not from cash the account may not have.
It is marked, guarded, journaled (its journal's `start` row carries `role` "cash_yield") and
shadow-tracked like any holding, except that the account guard and its shadow row's open use
its latest trade of any age: the ETF can go half an hour without an IEX trade, and a fresh
trade is required only for its orders. Dividends reach its book through the broker's
reconcile. Without `cash_symbol` nothing here changes.

Timing versus the backtester: live decides on the month's first session with closes
through the prior session and fills that morning; the backtester decides after that
session's close and fills at the next open, one session later. Momentum picks are
identical; the fallback trend check sees one more close in the backtest.

Budgets: every `(sleeve, symbol)` book has its sleeve's whole capital as a soft cap
(`portfolio_config.book_budgets`), and the account needs only `total_budget` in free cash.
The operative limits are the account-wide `AccountGuard`, the broker's cash check on every
buy and the per-sleeve multi-day guard; the per-book gateway limits are not.

Shadow tracking: a sleeve at weight 0 (with `shadow_when_unfunded`) places no orders. Each
session it journals `shadow` rows (`sleeve`, `symbol`, `target_weight`, `open`, `session`)
for its targets and for names it dropped since the last row. `paper_daily` turns them into
open-to-open returns, minus one side of the cost per unit of weight changed. Trading
sleeves journal `equity` rows with `session` and `sleeve_capital` at each session's mark,
and `paper_daily` returns the change of the sleeve's summed book equity divided by the
capital it had. Only COMPLETED sessions count (session id before the current one). Shadow
returns are paper evidence for the defund and recovery check only, never for funding
(`SleeveEvidence.tracked_daily`).

Restarts: every order step is recorded in `attempted` as `(sleeve, symbol, session, step)`
and the current session's keys are saved, so a restart in the same session never re-sends
an entry. Decisions, weights, the refresh and the mark are saved too.

`--shadow-only` (`ShadowBroker`): every sleeve is shadow, no order can be sent (a book's
`submit_order` raises), positions and cash are never reconciled (the run holds none) and the
paper account's state lock is never taken, so it can run beside another bot on the same
account. It reads only the broker's trading calendar (and clock) and the latest quotes,
and still writes journals, shadow rows and `allocator.jsonl`.
Its client is a `ReadOnlyClient`: any non-GET request or other client helper raises
`ShadowOrderError`, so no order endpoint is reachable.

The account-wide `AccountGuard` is measured on `total_budget + profit` of all books, not on
the books' idle cash. Its 2% daily loss halt applies to the whole account. Its 5% peak
drawdown latch is built for runs that flatten daily and is OFF here whenever every traded
sleeve is multi-day (`MULTIDAY_KINDS`: momentum, fallback, accruals), because it would override
the per-sleeve guards with a permanent halt; it would stay on if a traded intraday sleeve
existed. Instead, each traded multi-day sleeve named in the config's `multiday_drawdown`
gets a `MultiDayGuard` (`hft/trading/multiday_guard.py`, pre-registered in
`docs/specs/2026-12-22-multiday-guard-preregistration.md`). At each session's mark the
runner feeds it the sleeve's return index: the index is multiplied by `1 + (profit now -
profit at the last mark) / capital at the last mark` (profit is the sum of the sleeve's
books' marked equity minus initial cash, so weekly resizing never reads as a loss). A halt
blocks only that sleeve's NEW ENTRIES (`_rebalance`); `_exits`, trims and every other
sleeve are unaffected. Each guard and its index are saved in `extra["portfolio"]["multiday"]`
with the mark, so a restart neither forgets a halt nor counts a session twice. The config
requires a limit for every traded multi-day sleeve, since this guard is their only drawdown
bound. A halt is released only by a strict new high above the peak it began at; the index
is divided by `max(allocator capital, marked held value)` of the previous mark. Paper only.
"""

import asyncio
import json
import logging
import math
import os
import time
from datetime import date, datetime, timedelta
from datetime import time as clock_time
from decimal import ROUND_DOWN, Decimal
from functools import partial
from itertools import pairwise
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ..account import Account
from ..broker import BrokerIntegrityError
from ..ideas.signals import Bars
from ..logs import EventLog
from ..portfolio.allocator import AllocatorLog, SleeveEvidence, allocate
from ..portfolio.factors import FactorSource
from ..portfolio.fundamentals_refresh import (
    FundamentalsRefresher,
    read_cursor,
    refresh_fundamentals,
)
from ..portfolio.live_bars import (
    PartialRefreshError,
    load_live_bars,
    refresh_daily,
    with_today_open,
)
from ..portfolio.sleeve import (
    Horizon,
    SeriesSleeve,
    SleeveView,
    Target,
    edge_gate,
    round_trip_cost_bps,
)
from ..portfolio.sleeves.accruals import EDGE_BPS, AccrualsSleeve
from ..portfolio.sleeves.fallback import FallbackSleeve
from ..portfolio.sleeves.momentum import MomentumSleeve
from ..state import AccountStateStore
from .broker import BookKey, PortfolioBroker
from .budget import AccountGuard
from .multiday_guard import MULTIDAY_KINDS, MultiDayGuard
from .overnight import (
    CASH_USE,
    DAY_LIMIT,
    ERROR_BUDGET_SECONDS,
    MINIMUM_NOTIONAL,
    MINUTE,
    NS,
    QUANTITY_STEP,
    RETRY_FIRST_SECONDS,
    RETRY_MAX_SECONDS,
    STUCK_ORDER_NS,
    OvernightRunner,
    last_trade_prices,
)
from .status import CASH_YIELD, journal_paths

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger(__name__)
EARNINGS_ROOT = ROOT / "data" / "earnings"
FILINGS = "edgar-8k-broad.parquet"
IDEA_LEDGER = ROOT / "docs" / "research" / "idea-ledger.md"
NEW_YORK = ZoneInfo("America/New_York")
TRIM_BAND = Decimal("0.25")  # on a resizing session, sell down a holding above 125% of target
LOOKBACK_EXTRA = 3  # rows beyond `hold` searched for a missed decision (months of 23 rows)
RETRY_NS = 10 * MINUTE  # after a failed refresh or bars rebuild
PRICE_RETRY_NS = 10 * NS  # after a failed quote fetch (the data rate limit)
WEIGHT_TOLERANCE = 1e-9
# Half-spread estimate of a cash symbol for shadow costs: 0 leaves the half-cent floor of
# `hft.ml.fills.half_spread_bps`, the real one-cent spread of a ~$100 Treasury bill ETF.
CASH_HALF_SPREAD_BPS = 0.0
# A cash holding worth more than 102% of its sleeve's capital is trimmed on a resizing session:
# tight enough to keep the sleeve inside its budget, loose enough to leave a week's accrued
# yield alone (about $4 on $4,750) instead of selling it every Monday.
CASH_TRIM_BAND = Decimal("0.02")


class ShadowOrderError(BrokerIntegrityError):
    """An order reached a shadow-only book: a bug, so the run stops."""


class ReadOnlyClient:
    """A broker client proxy through which only reads reach the broker.

    `request("GET", path)` without a body is passed on; any other method (`POST`,
    `DELETE`, `PATCH`, ...) or a GET carrying a body raises `ShadowOrderError` before the
    wrapped client is called. Plain attributes (`mode`, `base`) are passed through; every
    other callable (an order or position helper) raises, so a shadow-only run cannot reach
    an order endpoint whatever code path holds the client.
    """

    def __init__(self, client) -> None:
        object.__setattr__(self, "_client", client)

    def request(self, method, path, body=None):
        if method != "GET" or body is not None:
            raise ShadowOrderError(f"a shadow-only run is read-only: {method} {path} refused")
        return self._client.request(method, path)

    def __getattr__(self, name):
        value = getattr(self._client, name)
        if callable(value):
            raise ShadowOrderError(f"a shadow-only run is read-only: {name} refused")
        return value

    def __setattr__(self, name, value):
        raise AttributeError("a read-only client cannot be changed")


def at_new_york(session_id: str, hhmm: str) -> int:
    """UTC nanoseconds of `hhmm` (New York time) on the session's date."""
    hours, minutes = (int(part) for part in hhmm.split(":"))
    moment = datetime.combine(
        date.fromisoformat(session_id), clock_time(hours, minutes), tzinfo=NEW_YORK
    )
    return int(moment.timestamp()) * NS


def load_validation(folder: Path) -> tuple[np.ndarray, float | None]:
    """Daily validation returns and the optional `pbo` from a series directory.

    The layout is `scripts/portfolio_backtest.py`'s `--series` one: `oos-daily.npy`,
    `oos-dates.npy` and `config.json`. The series is checked by `SeriesSleeve` (finite,
    dates strictly increasing). Raises `FileNotFoundError` naming the first missing file.
    """
    folder = Path(folder)
    paths = {name: folder / name for name in ("oos-daily.npy", "oos-dates.npy", "config.json")}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} not found in {folder}")
    config = json.loads(paths["config.json"].read_text())
    series = SeriesSleeve(
        str(config.get("variant", folder.name)),
        Horizon(config.get("horizon", "weeks")),
        np.load(paths["oos-dates.npy"]),
        np.load(paths["oos-daily.npy"]),
    )
    daily = np.array([series.daily_return(d) for d in series.dates], float)
    pbo = config.get("pbo")
    return daily, None if pbo is None else float(pbo)


def _edgar_refresh(earnings_root, symbols, ciks, *, since, stop=None):
    """`refresh_fundamentals` with a live EDGAR client (User-Agent from the environment).

    A missing `SEC_EDGAR_USER_AGENT` raises `EdgarError` on the worker thread, which the
    runner journals as a failed refresh; the cached documents keep serving.
    """
    from ..ml.earnings import EdgarClient, EdgarError

    agent = os.environ.get("SEC_EDGAR_USER_AGENT", "")
    if not agent:
        raise EdgarError("SEC_EDGAR_USER_AGENT is not set (EDGAR needs 'name email@host')")
    client = EdgarClient(agent)
    return refresh_fundamentals(earnings_root, symbols, ciks, client, since=since, stop=stop)


def filing_ciks(root: Path, file_name: str = FILINGS) -> dict[str, int]:
    """Most frequent CIK per symbol in the cached EDGAR filings (`hft.ml.earnings`).

    Raises `FileNotFoundError` naming the download step when the cache is missing.
    """
    from collections import Counter

    from ..ml.earnings import read_filings

    root = Path(root)
    if not (root / file_name).is_file():
        raise FileNotFoundError(
            f"{root / file_name} is missing: the accruals sleeve maps symbols to CIKs "
            "through the cached EDGAR filings; download them first"
        )
    table = read_filings(root, file_name)
    counts: dict[str, Counter] = {}
    for symbol, cik in zip(
        table.column("symbol").to_pylist(), table.column("cik").to_pylist(), strict=True
    ):
        if symbol is not None and cik is not None:
            counts.setdefault(symbol, Counter())[int(cik)] += 1
    # Ties go to the smallest CIK, so the choice never depends on row order.
    return {s: min(c, key=lambda k: (-c[k], k)) for s, c in counts.items()}


def validation_edge_bps(folder: Path | None) -> float:
    """The `edge_bps` a validation series' `config.json` records, else `EDGE_BPS` (also,
    with a logged warning, when the recorded value is not a positive finite number)."""
    path = None if folder is None else Path(folder) / "config.json"
    if path is None or not path.is_file():
        return EDGE_BPS
    value = json.loads(path.read_text()).get("edge_bps")
    if value is None:
        return EDGE_BPS
    try:
        edge = float(value)
    except (TypeError, ValueError):
        edge = math.nan
    if isinstance(value, bool) or not (math.isfinite(edge) and edge > 0):
        LOG.warning("%s: edge_bps %r is not a positive number; using %s", path, value, EDGE_BPS)
        return EDGE_BPS
    return edge


def traded_closes(bars: Bars, row: int) -> dict[str, float]:
    """Each symbol's last known close at or before `row`, as a traded (unadjusted) price.

    The close is multiplied by that session's adjustment factor when the bars carry
    factors (`hft.ml.prices.traded_price`), so the edge gate's half-cent floor uses the
    price actually traded. Today's live row has no closes, so yesterday's is used.
    """
    closes = bars.closes[: row + 1]
    finite = np.isfinite(closes)
    prices: dict[str, float] = {}
    for column, symbol in enumerate(bars.symbols):
        rows = np.flatnonzero(finite[:, column])
        if not len(rows):
            continue
        last = rows[-1]
        price = float(closes[last, column])
        if bars.factors is not None and np.isfinite(bars.factors[last, column]):
            price *= float(bars.factors[last, column])
        if price > 0:
            prices[symbol] = price
    return prices


class _ShadowRisk:
    """Risk flags of a shadow book; nothing ever halts because nothing trades."""

    halted = None
    permanent_halt = False

    def to_state(self) -> dict:
        return {"halted": None, "permanent_halt": False}


class ShadowBook:
    """A book that keeps its budget as cash and refuses every order."""

    def __init__(self, sleeve: str, symbol: str, account: Account) -> None:
        self.sleeve, self.symbol, self.account = sleeve, symbol, account
        self.risk = _ShadowRisk()
        self.pending = None

    def submit_order(self, *args, **kwargs):
        raise ShadowOrderError(f"{self.sleeve}/{self.symbol}: a shadow-only run sends no orders")

    def poll(self):
        return ()

    def cancel(self):
        return None


class ShadowBroker:
    """Stands in for `PortfolioBroker` in a `--shadow-only` run.

    It never sends orders, never reads or reconciles positions, orders or cash, and never
    takes the paper account's state lock, so another bot may own the account. Its state
    (runner decisions in `extra`) is saved under the run directory with a lock keyed by
    that directory, so two processes cannot share one shadow run. `refresh` reads the
    broker clock only; the command reads the trading calendar.
    """

    account_id = "shadow"
    sleeved = True

    def __init__(self, client, budgets, costs, *, run_dir, identity, clock) -> None:
        if not budgets or not all(isinstance(key, tuple) for key in budgets):
            raise ValueError("a shadow-only run needs (sleeve, symbol) budgets")
        PortfolioBroker._sleeved(budgets)  # same sleeve-name checks as the real broker
        # GET-only: no order endpoint is reachable from this broker (ReadOnlyClient).
        self.client, self.clock, self.identity = ReadOnlyClient(client), clock, identity
        self.books: dict[BookKey, ShadowBook] = {
            key: ShadowBook(key[0], key[1], Account(budget, costs))
            for key, budget in budgets.items()
        }
        self.recovered_fills = ()
        self.market_clock = None
        self.refreshed_ns = clock()
        run_dir = Path(run_dir)
        self.store = AccountStateStore(f"shadow:{run_dir.resolve()}", "shadow", root=run_dir)
        self.store.__enter__()
        try:
            state = self.store.load()
            if state and state["identity"] != identity:
                raise ValueError("run identity changed; start a new run name")
            self.extra = dict(state.get("extra", {})) if state else {}
            self.save()
        except BaseException:
            self.close()
            raise

    def book(self, sleeve_or_symbol, symbol=None) -> ShadowBook:
        if symbol is None:
            raise KeyError("shadow books are keyed (sleeve, symbol)")
        return self.books[(sleeve_or_symbol, symbol)]

    def journal_path(self, log_dir, book, started_ns) -> Path:
        return Path(log_dir) / book.sleeve / f"{book.symbol}-{started_ns}.jsonl"

    def journal_metadata(self, book) -> dict:
        return {"sleeve": book.sleeve, "shadow_only": True}

    def refresh(self):
        self.market_clock = self.client.request("GET", "/v2/clock")
        self.refreshed_ns = self.clock()

    def reconcile(self):
        return True  # holds nothing, so there is nothing to compare

    def poll(self):
        return []

    def start_session(self):
        return None

    def cancel_all(self):
        return None

    def save(self):
        self.store.save(
            {
                "account_id": self.account_id,
                "mode": "shadow",
                "identity": self.identity,
                "extra": getattr(self, "extra", {}),
                "books": {
                    f"{sleeve}/{symbol}": {
                        "account": b.account.to_state(),
                        "risk": b.risk.to_state(),
                        "pending": None,
                    }
                    for (sleeve, symbol), b in self.books.items()
                },
            }
        )

    def close(self):
        if getattr(self, "store", None):
            self.store.__exit__()


def _journal_rows(folder: Path):
    """Rows of every journal in `folder`, oldest run first; partial lines are skipped."""

    def started(path):  # journals are named <SYMBOL>-<run start ns>.jsonl
        suffix = path.stem.rpartition("-")[2]
        return (int(suffix) if suffix.isdigit() else 0, path.name)

    for path in sorted(journal_paths(folder), key=started):  # strays are skipped
        with path.open() as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


class PortfolioRunner(OvernightRunner):
    """Runs the sleeves of a `PortfolioConfig` on sleeve-keyed books (module docstring)."""

    def __init__(
        self,
        config,
        broker,
        windows,
        *,
        portfolio,
        data_root,
        log_dir=None,
        clock=time.time_ns,
        sleep=asyncio.sleep,
        prices=None,
        calendar_source=None,
        refresh=None,
        load_bars=None,
        half_spreads=None,
        shadow_only=False,
        trials=None,
        fundamentals=None,
        retry_first=RETRY_FIRST_SECONDS,
        retry_max=RETRY_MAX_SECONDS,
        error_budget=ERROR_BUDGET_SECONDS,
    ):
        if config.strategy.name != "portfolio":
            raise ValueError("the portfolio runner trades a portfolio:<config.toml> strategy")
        self.config, self.broker, self.windows = config, broker, windows
        self.prices = prices if prices is not None else last_trade_prices
        self.clock, self.sleep, self.calendar_source = clock, sleep, calendar_source
        self.portfolio, self.data_root = portfolio, Path(data_root)
        self.log_dir = Path(log_dir if log_dir is not None else config.log_dir)
        self._init_retry(self.log_dir, retry_first, retry_max, error_budget)
        # The default refresh checks the stop flag before each name and while it waits
        # for the shared refresh lock, so a SIGTERM never waits out a 495-name refresh.
        self.refresh = (
            refresh if refresh is not None else partial(refresh_daily, stop=self.stopping)
        )
        self.load_bars = load_bars if load_bars is not None else load_live_bars
        self.shadow_only = shadow_only
        self.started_ns = clock()
        if half_spreads is None:
            from ..ml.universe import UNIVERSE

            half_spreads = {s.ticker: s.half_spread_bps for s in UNIVERSE}
        # The fallback ranks only names with a known half-spread (the ML universe); the edge
        # gate also prices other names at `half_spread_default_bps` when the config sets it.
        self.universe_spreads = {
            s: float(half_spreads[s]) for s in portfolio.symbols if s in half_spreads
        }
        default = portfolio.half_spread_default_bps
        self.half_spreads = {
            s: self.universe_spreads.get(s, default)
            for s in portfolio.symbols
            if s in self.universe_spreads or default is not None
        }
        self.sleeve_configs = {s.name: s for s in portfolio.sleeves}
        # Sleeve -> the symbol that holds its capital while it is out of the market.
        self.cash_symbols = {
            s.name: s.cash_symbol for s in portfolio.sleeves if s.traded and s.cash_symbol
        }
        for symbol in self.cash_symbols.values():
            self.half_spreads[symbol] = CASH_HALF_SPREAD_BPS
        # Every symbol the run needs a latest trade for: the portfolio's and the cash holdings.
        self.quote_symbols = tuple(dict.fromkeys((*portfolio.symbols, *self.cash_symbols.values())))
        self.cash_keys: list[BookKey] = sorted(self.cash_symbols.items())
        # Weekly companyfacts refresh for traded accruals sleeves (`_fundamentals_step`);
        # `fundamentals(root, symbols, ciks, *, since)` returns a `RefreshReport`.
        self.earnings_root = EARNINGS_ROOT
        self.accruals_ciks: dict[str, int] = {}
        self.fundamentals = fundamentals if fundamentals is not None else _edgar_refresh
        self.refresher: FundamentalsRefresher | None = None
        self.traders = {s.name: self._make_sleeve(s) for s in portfolio.sleeves if s.traded}
        # Sleeves with a cash holding rebalance first, so its trims go out before any other
        # sleeve's buys (sell first across the account); otherwise the config's order.
        self.rebalance_order = sorted(self.traders, key=lambda name: name not in self.cash_symbols)
        self.keys: list[BookKey] = sorted(broker.books)
        expected = {
            (s.name, symbol)
            for s in portfolio.sleeves
            if s.traded
            for symbol in portfolio.book_symbols(s)
        }
        if set(self.keys) != expected:
            raise ValueError("the broker's books do not match the portfolio's sleeves and symbols")
        if trials is None:
            from ..ideas.harness import ledger_trials

            trials = ledger_trials(IDEA_LEDGER) + len(portfolio.sleeves) - 1
        self.trials = trials
        # Measured on the sized budget, not on the books' idle cash (module docstring).
        # The peak-drawdown latch stays only for a traded sleeve that is not multi-day.
        intraday = any(s.traded and s.kind not in MULTIDAY_KINDS for s in portfolio.sleeves)
        self.guard = AccountGuard(
            portfolio.total_budget,
            config.daily_loss,
            config.max_drawdown,
            latch_drawdown=intraday,
        )
        if "guard" in broker.extra:
            self.guard.restore(broker.extra["guard"])
        self.state = broker.extra.setdefault("portfolio", {})
        for name in ("weights", "decisions", "shadow", "multiday", "closing"):
            self.state.setdefault(name, {})
        # One rolling guard per traded multi-day sleeve with a configured limit.
        self.multiday: dict[str, MultiDayGuard] = {}
        for sleeve in portfolio.sleeves:
            limit = portfolio.multiday_drawdown.get(sleeve.name)
            if sleeve.traded and sleeve.kind in MULTIDAY_KINDS and limit is not None:
                self.multiday[sleeve.name] = MultiDayGuard(limit)
                saved = self.state["multiday"].get(sleeve.name)
                if saved:
                    self.multiday[sleeve.name].restore(saved["guard"])
        # (sleeve, symbol, session_id, step); run-level steps use (None, None, ...).
        self.attempted = set()
        saved = self.state.get("attempted")
        if saved:
            for sleeve, symbol, step in saved["keys"]:
                self.attempted.add((sleeve, symbol, saved["session"], step))
        self.retry_after = {}
        self.session_id = None
        self.last_prices = {}
        self.bars = self.today = None
        self.bars_session = self.today_session = None
        self.partial_session = None  # session whose bars came from a partial refresh
        self.today_opens: dict[str, Decimal] = {}
        self.decided: dict[str, str] = {}  # sleeve -> session decided in this process
        self.validation_noted: set[str] = set()
        self.logs = {}
        for key in self.keys:
            book = broker.books[key]
            log = EventLog(broker.journal_path(self.log_dir, book, self.started_ns), clock=clock)
            log.write(
                "start",
                event_ns=self.started_ns,
                symbol=book.symbol,
                source="trade-paper",
                synthetic=False,
                initial_cash=book.account.initial_cash,
                position=book.account.position,
                metadata={
                    "run": config.name,
                    "strategy": config.strategy.name,
                    "strategy_version": config.strategy.version,
                    "account_id": broker.account_id,
                    "shadow_only": shadow_only,
                    **broker.journal_metadata(book),
                    # Only the cash holding's book says so; every other book is a risk book.
                    **({"role": CASH_YIELD} if self._is_cash(key) else {}),
                },
            )
            self.logs[key] = log
        self.trades_seen = {key: len(broker.books[key].account.trades) for key in self.keys}

    def _make_sleeve(self, sleeve_config):
        params = sleeve_config.params
        kind = sleeve_config.kind
        if kind == "momentum":
            sleeve = MomentumSleeve(
                top=params["top"], lookback=params.get("lookback"), skip=params.get("skip")
            )
        elif kind == "fallback":
            symbols = self.portfolio.sleeve_symbols(sleeve_config)
            spreads = {s: self.universe_spreads[s] for s in symbols if s in self.universe_spreads}
            sleeve = FallbackSleeve(
                spreads, names=params["names"], trend_window=params["trend_window"]
            )
        elif kind == "accruals":
            self.accruals_ciks = filing_ciks(self.earnings_root)
            sleeve = AccrualsSleeve(
                FactorSource.from_cache(
                    self.earnings_root, self.portfolio.symbols, self.accruals_ciks
                ),
                top=params["top"],
                edge_bps=validation_edge_bps(sleeve_config.validation_series),
            )
        else:
            raise ValueError(f"sleeve {sleeve_config.name}: no live trader for kind {kind!r}")
        sleeve.name = sleeve_config.name
        return sleeve

    # Helpers --------------------------------------------------------------
    def _at(self, window, hhmm):
        return at_new_york(window.session_id, hhmm)

    @staticmethod
    def _near(window, now):
        """One-second ticks from 90 minutes before the open until just after the close.

        Static like the base method it overrides, so it cannot read the config's times; the
        span covers the default 08:55 refresh and any trade window inside the session (an
        earlier refresh just runs on the ten-second cadence).
        """
        return window.open_ns - 90 * MINUTE <= now < window.close_ns + 5 * MINUTE

    def _book(self, key):
        return self.broker.books[key]

    def _sleeve_keys(self, sleeve):
        return [key for key in self.keys if key[0] == sleeve]

    def _quality(self, reason, symbols=None):
        """Base-compatible: a quality row on every book of `symbols` (all books if none)."""
        wanted = set(symbols or ())
        self._note(reason, [k for k in self.keys if k[1] in wanted])

    def _note(self, reason, keys=None):
        """A quality row on the books `keys` (every book when none of them is known)."""
        known = [k for k in keys or () if k in self.logs] or list(self.logs)
        for key in known:
            self.logs[key].write("quality", event_ns=self.clock(), reason=reason)

    def _fetch(self, symbols):
        """Latest trades into `last_prices`; False on an error, noted at most once a minute.

        Callers throttle their own retries (`PRICE_RETRY_NS`); the note limit keeps a long
        data outage from writing a quality row on every retry of every caller.
        """
        try:
            self.last_prices.update(self.prices(list(symbols)))
            return True
        except (RuntimeError, OSError, KeyError, TypeError, ValueError) as error:
            if self.clock() >= self.retry_after.get((None, None, None, "price-note"), 0):
                self.retry_after[(None, None, None, "price-note")] = self.clock() + MINUTE
                self._quality(f"price: {error}", symbols)
            return False

    def _weight(self, sleeve) -> float:
        """The sleeve's applied allocator weight (0 in a shadow-only run)."""
        if self.shadow_only:
            return 0.0
        return float(self.state["weights"].get(sleeve, 0.0))

    def _capital(self, sleeve) -> Decimal:
        return (Decimal(str(self._weight(sleeve))) * self.portfolio.total_budget).quantize(
            Decimal("0.01"), ROUND_DOWN
        )

    def _is_shadow(self, sleeve) -> bool:
        if self.shadow_only:
            return True
        return self._weight(sleeve) <= 0 and self.sleeve_configs[sleeve].shadow_when_unfunded

    def _holds(self, sleeve) -> set[str]:
        return {k[1] for k in self._sleeve_keys(sleeve) if self._book(k).account.position > 0}

    def _is_cash(self, key) -> bool:
        """True for the book of a sleeve's cash holding."""
        return self.cash_symbols.get(key[0]) == key[1]

    def _held_targets(self, sleeve, decision) -> dict[str, float]:
        """Symbol -> weight the sleeve may hold under its saved decision (None: nothing).

        The decision's targets, except that a cash decision (no targets) of a sleeve with a
        `cash_symbol` holds that symbol at weight 1: the whole capital.
        """
        if decision is None:
            return {}
        targets = decision["targets"]
        cash = self.cash_symbols.get(sleeve)
        return {cash: 1.0} if cash is not None and not targets else targets

    def _cash_sale_pending(self) -> bool:
        """True while any cash holding has a sale in flight (a trim or an exit)."""
        for key in self.cash_keys:
            order = self._book(key).pending
            if order is not None and order.intent.side == "sell":
                return True
        return False

    def _buy_waits(self, sleeve, symbol) -> bool:
        """True while a buy must wait for a cash holding to be sold first.

        The sleeve's own swap (`_swap_pending`), and, across the account, any cash holding's
        sale in flight: a weekly allocation that moves capital from the fallback to another
        sleeve trims the cash holding, and the other sleeve's buys (entries and top-ups) wait
        for that fill, because an account funded at exactly its budget has no other cash.
        """
        return self._swap_pending(sleeve, symbol) or self._cash_sale_pending()

    def _swap_pending(self, sleeve, symbol) -> bool:
        """True while a buy of `symbol` must wait for the sleeve's other side to be sold.

        A sleeve with a `cash_symbol` holds the basket or the cash holding, never both: the
        cash holding's buy waits while any basket book holds shares or has an order pending,
        and a basket buy waits while the cash book does. Sleeves without one never wait.
        """
        cash = self.cash_symbols.get(sleeve)
        if cash is None:
            return False
        keys = self._sleeve_keys(sleeve)
        others = [k for k in keys if k[1] != cash] if symbol == cash else [(sleeve, cash)]
        return any(self._book(k).account.position > 0 or self._book(k).pending for k in others)

    def _save_attempted(self, session_id):
        keys = sorted(
            [k[0], k[1], k[3]] for k in self.attempted if k[2] == session_id and k[0] is not None
        )
        self.state["attempted"] = {"session": session_id, "keys": keys}
        self.broker.save()

    def _record(self, symbol, execution):
        """Base-compatible: in sleeve runs the broker labels each fill with its BookKey."""
        self._record_fill(symbol, execution)

    def _record_fill(self, key, execution):
        book, log = self._book(key), self.logs[key]
        log.write("fill", event_ns=execution.timestamp, execution=execution)
        trades = book.account.trades
        for trade in trades[self.trades_seen[key] :]:
            log.write(
                "trade",
                event_ns=trade.closed,
                entry_ns=trade.opened,
                exit_ns=trade.closed,
                pnl=trade.pnl,
                opening_notional=trade.opening_notional,
            )
        self.trades_seen[key] = len(trades)
        if book.account.cash < 0:
            self._note("fill cost more than the book's cash; entries wait", [key])
        log.write(
            "equity",
            event_ns=execution.timestamp,
            equity=book.account.mark(execution.price),
            cash=book.account.cash,
            position=book.account.position,
        )

    def _poll(self):
        """Poll each book separately so one failure cannot hide another book's fills."""
        for key in self.keys:
            try:
                fills = self._book(key).poll()
            except ValueError as error:  # the ledger refused a confirmed fill: stop for review
                raise BrokerIntegrityError(f"{key[0]}/{key[1]} fill mismatch: {error}") from error
            except BrokerIntegrityError:
                raise
            except (RuntimeError, OSError) as error:
                self._note(f"poll: {error}", [key])
                continue
            for execution in fills:
                self._record_fill(key, execution)

    def _reconcile(self):
        if any(self._book(k).pending for k in self.keys):
            return
        try:
            self.broker.reconcile()
        except RuntimeError as first:
            self._note(f"reconcile retry: {first}")
            self._poll()
            self.broker.refresh()
            self.broker.reconcile()  # a second mismatch stops the run
        self.broker.save()

    def _send(
        self,
        sleeve,
        symbol,
        side,
        quantity,
        tif,
        price,
        now,
        step,
        window,
        limit=None,
        cap=None,
        add=False,
    ):
        """Send one order from the `(sleeve, symbol)` book; the attempt key carries the sleeve.

        `add` lets a buy grow an existing long (top-ups); every other buy needs a flat book.
        """
        if self.shadow_only:
            raise ShadowOrderError("a shadow-only run sends no orders")
        key = (sleeve, symbol, window.session_id, step)
        if self.clock() < self.retry_after.get(key, 0):
            return None
        if self.clock() - self.broker.refreshed_ns > 4 * NS:
            self.broker.refresh()
        book = self.broker.book(sleeve, symbol)
        extra = {"add": True} if add else {}  # legacy books never see the keyword
        decision = book.submit_order(
            side, quantity, tif, price, self.clock(), limit=limit, cap=cap, **extra
        )
        sent = decision.allowed or (decision.reason or "").startswith("broker_rejected")
        if sent:
            self.attempted.add(key)
            self._save_attempted(window.session_id)
        else:
            self.retry_after[key] = self.clock() + MINUTE  # local refusal: retry next minute
        self.logs[(sleeve, symbol)].write(
            "order",
            event_ns=now,
            side=side,
            quantity=quantity,
            time_in_force=tif,
            reference_price=price,
            limit_price=limit,
            allowed=decision.allowed,
            reason=decision.reason,
            step=step,
            sleeve=sleeve,
        )
        return decision

    def _cancel_late_entries(self, window, now):
        """A day limit the price ran away from would stay open all day."""
        for key in self.keys:
            book = self._book(key)
            order = book.pending
            if order and order.intent.side == "buy" and not order.cancel_requested:
                step = "top-up" if book.account.position > 0 else "entry"  # long: a top-up
                self._note(f"{step} not filled in the trade window; cancelled", [key])
                book.cancel()

    # Account guard ----------------------------------------------------------
    def _check_guard(self, window, now):
        """Once per session before entries, on `total_budget` plus every book's profit."""
        key = (None, None, window.session_id, "guard")
        if key in self.attempted:
            return True
        saved = self.broker.extra.get("guard_session")
        if saved and saved["session"] == window.session_id:
            # Keep this session's decision across a restart (a re-check would lift a halt).
            self.attempted.add(key)
            self._apply_guard(saved["reason"], now, log=False)
            return True
        if self.clock() < self.retry_after.get(key, 0):
            return False
        if not self._fetch(self.quote_symbols):
            self.retry_after[key] = self.clock() + PRICE_RETRY_NS
            return False
        profit = Decimal(0)
        for book_key in self.keys:
            account = self._book(book_key).account
            price = self._fresh_price(book_key[1], now)
            if price is None and self._is_cash(book_key):
                # A T-bill ETF moves by cents and may not trade on IEX for half an hour after
                # the open: its latest trade of any age marks it (as `_mark` does), so it
                # never holds up every sleeve's entries. Its orders still need fresh trades.
                price = self.last_prices.get(book_key[1], (None, 0))[0]
            if account.position > 0 and price is None:
                self._note("guard: no recent price for a held stock", [book_key])
                self.retry_after[key] = self.clock() + PRICE_RETRY_NS
                return False  # never mark a holding at zero; retry shortly
            equity = account.mark(price) if price is not None else account.cash
            profit += equity - account.initial_cash
        equity = self.portfolio.total_budget + profit
        self.attempted.add(key)
        reason = self.guard.observe(equity)
        self.guard.start_session(equity)
        self.broker.extra["guard"] = self.guard.to_state()
        self.broker.extra["guard_session"] = {"session": window.session_id, "reason": reason}
        self._apply_guard(reason, now, log=True)
        self.broker.save()
        return True

    def _apply_guard(self, reason, now, *, log):
        """Entries stop on a halt; exits are never blocked."""
        for key in self.keys:
            book = self._book(key)
            book.risk.halted = reason or self.guard.latched
            book.risk.permanent_halt = book.risk.permanent_halt or self.guard.latched is not None
            if reason and log:
                self.logs[key].write("halt", event_ns=now, reason=reason)

    # Bars, allocation and decisions ----------------------------------------
    def _refresh_step(self, window, now):
        """Refresh the daily bars once per session at `refresh_time`, then rebuild them.

        A partial failure (`PartialRefreshError`: some symbols written) still loads the
        bars, carrying each failed symbol's last stored values, writes one `refresh_partial`
        row to the run-level `refresh.jsonl`
        and keeps retrying every 10 minutes; a later success reloads them. A total failure
        leaves the session without bars until a retry succeeds.
        """
        sid = window.session_id
        settled = self.bars_session == sid and self.partial_session != sid
        if settled or not (self._at(window, self.portfolio.refresh_time) <= now < window.close_ns):
            return
        key = (None, None, sid, "refresh")
        if self.clock() < self.retry_after.get(key, 0):
            return
        yesterday = date.fromisoformat(sid) - timedelta(days=1)
        symbols = list(self.portfolio.symbols)
        partial = None
        if self.state.get("refreshed") != sid:
            try:
                self.refresh(self.data_root, symbols, end=yesterday)
            except PartialRefreshError as error:
                partial = error
                self.retry_after[key] = self.clock() + RETRY_NS
                row = {
                    "event": "refresh_partial",
                    "session": sid,
                    "failed": error.failed,
                    "succeeded": error.succeeded,
                    "retry_at": self.retry_after[key],
                    "event_ns": self.clock(),
                }
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with (self.log_dir / "refresh.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")  # once per retry
                if self.bars_session == sid:
                    return  # bars already loaded from an earlier partial refresh
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                if self.stopping():
                    return  # the refresh stopped early for shutdown; nothing to journal
                self._note(f"refresh: {error}; retrying in 10 minutes")
                self.retry_after[key] = self.clock() + RETRY_NS
                return
            else:
                self.state["refreshed"] = sid
                self.broker.save()
        try:
            self.bars = self.load_bars(self.data_root, symbols, through=yesterday.isoformat())
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            self._note(f"bars: {error}; retrying in 10 minutes")
            self.retry_after[key] = self.clock() + RETRY_NS
            return
        self.bars_session, self.today, self.today_session = sid, None, None
        self.partial_session = sid if partial is not None else None

    def _fundamentals_step(self, window, now):
        """Weekly point-in-time companyfacts refresh on a worker thread (module docstring).

        A no-op without a traded accruals sleeve. Due on the first session of an ISO week
        once the bars are rebuilt; only starting the thread and checking `done` run here,
        so the trade step is never blocked. A failure is journaled and retried after this
        session's close (the next session); the sleeves keep their current source.
        """
        sleeves = [t for t in self.traders.values() if isinstance(t, AccrualsSleeve)]
        if not sleeves:
            return
        sid = window.session_id
        week = "{}-W{:02d}".format(*date.fromisoformat(sid).isocalendar()[:2])
        if self.refresher is None:
            if (
                self.bars_session != sid
                or self.state.get("fundamentals", {}).get("week") == week
                or now < self.retry_after.get(("fundamentals",), 0)
            ):
                return
            try:
                since = read_cursor(self.earnings_root)
            except (OSError, ValueError) as error:
                since = None
                self._note(f"fundamentals cursor unreadable ({error}); checking every name")
            self.refresher = FundamentalsRefresher(
                self.fundamentals,
                self.earnings_root,
                list(self.portfolio.symbols),
                dict(self.accruals_ciks),
                since=since,
            )
            self.refresher.start()
            return
        if not self.refresher.done:
            return
        result, self.refresher = self.refresher.result, None
        row = {"event": "fundamentals_refresh", "session": sid, "week": week}
        if result is None:
            result = RuntimeError("fundamentals worker died without a result")
        if isinstance(result, BaseException):
            row["error"] = f"{type(result).__name__}: {result}"
            self.retry_after[("fundamentals",)] = window.close_ns  # next session
            self._note(f"fundamentals refresh: {row['error']}; retrying next session")
        else:
            try:
                for sleeve in sleeves:
                    sleeve.replace_source(
                        FactorSource.from_cache(
                            self.earnings_root, self.portfolio.symbols, self.accruals_ciks
                        )
                    )
            except (OSError, ValueError) as error:  # corrupt cache: keep the old source
                row["error"] = f"{type(error).__name__}: {error}"
                self.retry_after[("fundamentals",)] = window.close_ns
                self._note(f"fundamentals reload: {row['error']}; retrying next session")
            row.update(
                checked=result.checked,
                refreshed=list(result.refreshed),
                failures=list(result.failures),
                cursor=result.cursor,
            )
            if "error" not in row:
                self.state["fundamentals"] = {"week": week, "session": sid}
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with (self.log_dir / "fundamentals.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({**row, "event_ns": self.clock()}, sort_keys=True) + "\n")
        self.broker.save()

    def _allocation_due(self, window) -> bool:
        saved = self.state.get("allocation")
        if not saved or not self.state["weights"]:
            return True
        day = date.fromisoformat(window.session_id)
        week = "{}-W{:02d}".format(*day.isocalendar()[:2])
        return saved["week"] != week and day.weekday() >= self.portfolio.allocate_weekday

    def _allocate_step(self, window, now):
        if now < window.close_ns and self._allocation_due(window):
            self._allocate(window.session_id)

    def _validation(self, sleeve_config) -> tuple[np.ndarray, float | None, str | None]:
        """Validation returns, the series' PBO and why it is empty (None when loaded)."""
        folder = sleeve_config.validation_series
        if folder is None:
            return np.empty(0), None, "no validation_series configured"
        try:
            daily, pbo = load_validation(folder)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return np.empty(0), None, f"validation series unreadable: {error}"
        return daily, pbo, None

    def _allocate(self, session_id):
        """Weekly allocator step: evidence per sleeve, `allocate`, log and save the weights."""
        evidence, summary = {}, {}
        for sleeve in self.portfolio.sleeves:
            if sleeve.kind == "fallback":
                continue
            validation, series_pbo, missing = self._validation(sleeve)
            if missing and sleeve.name not in self.validation_noted:
                self.validation_noted.add(sleeve.name)  # logged once per process
                self._note(
                    f"{sleeve.name}: {missing}; validation evidence is empty",
                    self._sleeve_keys(sleeve.name),
                )
            pbo = sleeve.pbo if sleeve.pbo is not None else series_pbo
            paper = self.paper_daily(sleeve.name, before=session_id)
            tracked = self.paper_daily(sleeve.name, before=session_id, shadow=True)
            evidence[sleeve.name] = SleeveEvidence(validation, paper, self.trials, pbo, tracked)
            summary[sleeve.name] = {
                "validation_days": len(validation),
                "validation_mean": float(validation.mean()) if len(validation) else None,
                "validation_missing": missing,
                "paper_sessions": len(paper),
                "paper_sum": float(paper.sum()),
                "tracked_sessions": len(tracked),
                "pbo": pbo,
                "trials": self.trials,
                "traded": sleeve.traded,  # False: a series sleeve's weight stays in cash
            }
        overrides = {s.name: s.override for s in self.portfolio.sleeves if s.override is not None}
        allocation = allocate(evidence, self.portfolio.allocator, overrides=overrides)
        weights = {
            name: min(allocation.weights[name], self.sleeve_configs[name].fraction)
            for name in allocation.weights
        }
        fallback = self.portfolio.fallback
        weights[fallback.name] = min(allocation.fallback, fallback.fraction)
        day = date.fromisoformat(session_id)
        self.state["weights"] = weights
        self.state["allocation"] = {
            "session": session_id,
            "week": "{}-W{:02d}".format(*day.isocalendar()[:2]),
            "fallback": allocation.fallback,
            "reasons": allocation.reasons,
        }
        log = AllocatorLog(self.log_dir / "allocator.jsonl")
        # Idempotent per session: a crash between this row and the save below leaves the row
        # but no weights, so the restart allocates again; the first row stays the record.
        if session_id not in log.sessions():
            log.append(
                session_id,
                allocation,
                {"sleeves": summary, "applied_weights": weights, "shadow_only": self.shadow_only},
            )
        self.broker.save()

    def _today_bars(self, window, now):
        """This session's bars plus today's open (the latest trade), once per session."""
        sid = window.session_id
        if self.today_session == sid:
            return self.today
        if self.bars_session != sid or self.bars is None:
            return None
        key = (None, None, sid, "opens")
        if self.clock() < self.retry_after.get(key, 0):
            return None
        # Cash holdings are not in the bars (`with_today_open` ignores them); their opens
        # price the shadow rows.
        symbols = self.quote_symbols
        if not any(self._fresh_price(s, now) for s in symbols) and not self._fetch(symbols):
            self.retry_after[key] = self.clock() + PRICE_RETRY_NS
            return None
        opens = {s: p for s in symbols if (p := self._fresh_price(s, now)) is not None}
        for symbol in self.cash_symbols.values():
            if symbol not in opens and symbol in self.last_prices:
                # A T-bill ETF can go half an hour without an IEX trade: its latest trade of
                # any age prices its shadow row (as in the account guard), so a shadow record
                # has no gap. It never enters the bars.
                opens[symbol] = self.last_prices[symbol][0]
        try:
            today = with_today_open(self.bars, {s: float(p) for s, p in opens.items()}, sid)
        except ValueError as error:
            self._note(f"bars: {error}")
            self.retry_after[key] = self.clock() + RETRY_NS
            return None
        self.today, self.today_session, self.today_opens = today, sid, opens
        return today

    def _decide(self, name, window, now):
        """Once per session: the sleeve's latest decision since its last saved one."""
        sid = window.session_id
        if self.decided.get(name) == sid:
            return
        sleeve, bars = self.traders[name], self.today
        if bars is None:
            raise RuntimeError("decisions need this session's bars")
        dates = np.asarray(bars.dates).astype(str)
        last = len(dates) - 1
        saved = self.state["decisions"].get(name)
        start = max(0, last - (sleeve.hold + LOOKBACK_EXTRA))
        if saved:
            start = max(start, int(np.searchsorted(dates, saved["date"], side="right")))
        found = None
        for row in range(start, last + 1):
            view = SleeveView(bars, row)
            targets = sleeve.targets(view)
            if targets or view.is_month_start:
                found = (row, targets)
        if found is None:
            self.decided[name] = sid  # nothing new: the saved decision stands
            return
        row, targets = found
        problem = self._invalid(targets, bars.symbols)
        if problem:
            # Not marked decided: this sleeve neither buys nor trims this session (exits of
            # names outside its saved decision still run). Logged once per session.
            if (name, None, sid, "invalid") not in self.attempted:
                self.attempted.add((name, None, sid, "invalid"))
                self._note(f"{name}: invalid targets ({problem}); decision skipped")
            return
        held = self._holds(name)
        if self._is_shadow(name):
            held |= set(self.state["shadow"].get(name, {}).get("targets", {}))
        proposed = [t.symbol for t in targets]
        if not getattr(sleeve, "exempt_from_edge_gate", False):
            # Entries only: a held name is kept even if its claimed edge fell below the gate.
            kept = [t for t in targets if t.symbol in held]
            entries = [t for t in targets if t.symbol not in held]
            prices = traded_closes(bars, row)
            targets = kept + edge_gate(entries, prices, self.half_spreads, self.portfolio.k)
        chosen = {t.symbol: float(t.weight) for t in targets}
        self.state["decisions"][name] = {
            "date": str(dates[row]),
            "session": sid,
            "targets": chosen,
            # Entries stay eligible until every target was attempted once (`_rebalance`).
            "entered": [],
            "entries_session": None,
        }
        gated = [s for s in proposed if s not in chosen]
        for key in self._sleeve_keys(name):
            self.logs[key].write(
                "picks",
                event_ns=now,
                session=sid,
                decision_date=str(dates[row]),
                picks=sorted(chosen),
                picked=key[1] in chosen,
                target_weight=chosen.get(key[1], 0.0),
                gated=gated,
            )
        self.broker.save()
        self.decided[name] = sid  # only after the decision is saved and journaled

    @staticmethod
    def _invalid(targets: list[Target], symbols) -> str | None:
        seen = set()
        for target in targets:
            if target.symbol not in symbols or target.symbol in seen:
                return f"unknown or repeated symbol {target.symbol!r}"
            if not (np.isfinite(target.weight) and target.weight >= 0):
                return f"weight of {target.symbol!r}"
            seen.add(target.symbol)
        if sum(t.weight for t in targets) > 1 + WEIGHT_TOLERANCE:
            return "weights sum above 1"
        return None

    def _sleeve_marks(self, sleeve) -> tuple[Decimal, Decimal]:
        """`(profit, held value)` over the sleeve's books: marked equity minus initial cash
        (fees included), and the marked value of what it holds."""
        profit = held = Decimal(0)
        for key in self._sleeve_keys(sleeve):
            account = self._book(key).account
            equity = account.cash
            if account.position > 0:
                # `_mark` runs only when every held name has a known trade (`_unpriced`).
                price = self.last_prices[key[1]][0]
                equity = account.mark(price)
                held += account.position * price
            profit += equity - account.initial_cash
        return profit, held

    def _observe_multiday(self, sleeve, session_id, rows) -> None:
        """Advance the sleeve's return index and rolling guard once; queue halt rows.

        The index changes by the profit since the last mark over the denominator saved then,
        `max(allocator capital, marked held value)`: a sleeve whose trims failed holds more
        than its capital, and its losses are measured against what it really held. The index
        does not move while the sleeve had neither. A non-positive index halts (the guard
        never raises) with a quality row.
        """
        guard = self.multiday.get(sleeve)
        if guard is None or self.shadow_only:
            return
        saved = self.state["multiday"].get(sleeve)
        index = Decimal(saved["index"]) if saved else Decimal(1)
        profit, held = self._sleeve_marks(sleeve)
        if saved and Decimal(saved["capital"]) > 0:
            index *= 1 + (profit - Decimal(saved["profit"])) / Decimal(saved["capital"])
        before = guard.halted
        reason = guard.observe(session_id, index)
        self.state["multiday"][sleeve] = {
            "guard": guard.to_state(),
            "index": str(index),
            "profit": str(profit),
            "capital": str(max(self._capital(sleeve), held)),
        }
        if index <= 0:
            self._note(
                f"multi-day index of {sleeve} is {index}: entries halted", self._sleeve_keys(sleeve)
            )
        keys = self._sleeve_keys(sleeve)
        if reason and not before:
            rows.extend((key, "halt", {"reason": reason}) for key in keys)
        elif before and not reason:
            rows.extend((key, "release", {"reason": before, "index": index}) for key in keys)

    def _unpriced(self) -> list[str]:
        """Held symbols of trading sleeves with no known trade price, sorted."""
        return sorted(
            {
                key[1]
                for name in self.traders
                for key in self._sleeve_keys(name)
                if self._book(key).account.position > 0 and key[1] not in self.last_prices
            }
        )

    def _mark(self, window, now):
        """Once per session: equity rows of trading sleeves and shadow rows of the others."""
        sid = window.session_id
        if self.state.get("marked") == sid:
            return
        missing = self._unpriced()
        retry = (None, None, sid, "mark-price")
        if missing and self.clock() >= self.retry_after.get(retry, 0):
            if self._fetch(missing):
                missing = self._unpriced()
            if missing:  # no trade yet: ask again after PRICE_RETRY_NS, not every tick
                self.retry_after[retry] = self.clock() + PRICE_RETRY_NS
        if missing:
            # Never marked at the entry price, which would hide a loss from the guards: the
            # mark waits for a trade and is retried on the next tick (one note a session).
            if (None, None, sid, "unpriced") not in self.attempted:
                self.attempted.add((None, None, sid, "unpriced"))
                self._note(f"no trade price for held {', '.join(missing)}: mark retried")
            return
        rows = []
        for name in self.traders:
            self._observe_multiday(name, sid, rows)
            capital = self._capital(name)
            keys = self._sleeve_keys(name)
            if capital > 0 or self._holds(name):
                for key in keys:
                    account = self._book(key).account
                    equity = account.cash
                    if account.position > 0:
                        # The latest trade, however old (`_unpriced` checked one exists).
                        equity = account.mark(self.last_prices[key[1]][0])
                    rows.append(
                        (
                            key,
                            "equity",
                            {
                                "symbol": key[1],
                                "equity": equity,
                                "cash": account.cash,
                                "position": account.position,
                                "session": sid,
                                "sleeve_capital": capital,
                            },
                        )
                    )
            if self._is_shadow(name):
                previous = self.state["shadow"].get(name, {}).get("targets", {})
                current = self._held_targets(name, self.state["decisions"].get(name))
                for symbol in sorted(set(previous) | set(current)):
                    price = self.today_opens.get(symbol)
                    if price is None:
                        continue  # no open today: the symbol is not marked this session
                    row = {
                        "sleeve": name,
                        "symbol": symbol,
                        "target_weight": current.get(symbol, 0.0),
                        "open": price,
                        "session": sid,
                    }
                    rows.append(((name, symbol), "shadow", row))
                self.state["shadow"][name] = {"session": sid, "targets": current}
        for key, event, values in rows:
            self.logs[key].write(event, event_ns=now, **values)
        self.state["marked"] = sid
        self.broker.save()

    # Orders -------------------------------------------------------------------
    def _exits(self, window, now):
        """Every in-window tick, before any data step: sell what no saved decision holds.

        A held book is sold when its sleeve's capital is 0 or its symbol is missing from the
        sleeve's saved decision (`_held_targets`: a cash holding is sold once the decision
        picks the basket, the basket once the decision is cash). Nothing here needs the
        refresh, the bars or today's quotes
        (the reference price is the latest known trade, else the entry price), so a failed
        morning download never keeps a defunded sleeve's holdings.
        """
        sid = window.session_id
        for name in self.traders:
            capital = self._capital(name)
            decision = self.state["decisions"].get(name)
            if capital > 0 and decision is None:
                continue  # nothing decided yet: no target to compare holdings with
            targets = self._held_targets(name, decision) if capital > 0 else {}
            for key in self._sleeve_keys(name):
                book = self._book(key)
                position = book.account.position
                if position <= 0 or book.pending or key[1] in targets:
                    continue
                step = f"exit-{(now - window.open_ns) // MINUTE}"  # retry each minute
                if (name, key[1], sid, step) in self.attempted:
                    continue
                if capital <= 0:
                    # The closing mark belongs to the session of the latest exit send; saved
                    # with the send's attempt, so a restart writes it with this session id.
                    self.state["closing"][name] = sid
                price = self.last_prices.get(key[1], (book.account.entry_price, 0))[0]
                self._send(name, key[1], "sell", position, "day", price, now, step, window)

    def _closing_marks(self, now):
        """One closing mark for a defunded sleeve once its exits have all filled.

        `_mark` stops marking a sleeve with no capital and no holdings, so the last exit
        link (with its costs) would never reach `paper_daily`. `_exits` flags a weight-0
        sleeve when it sends a sell; once none of its books holds or has an order pending,
        every book gets one equity row (the `_mark` shape) and the flag is cleared. The row
        carries the session saved in the flag (that of the latest exit send), so a restart
        between the fill and the mark, even before the next window, keeps it in that
        session. A sleeve funded again drops the flag: its regular marks resume.
        """
        closing = self.state["closing"]
        if not closing:
            return
        for name in sorted(closing):
            keys = self._sleeve_keys(name)
            capital = self._capital(name)
            if capital > 0:
                del closing[name]
            elif self._holds(name) or any(self._book(k).pending for k in keys):
                continue
            else:
                for key in keys:
                    account = self._book(key).account
                    self.logs[key].write(
                        "equity",
                        event_ns=now,
                        symbol=key[1],
                        equity=account.cash,
                        cash=account.cash,
                        position=account.position,
                        session=closing[name],
                        sleeve_capital=capital,
                        closing=True,
                    )
                del closing[name]
            self.broker.save()

    def _rebalance(self, name, window, now, *, entries):
        """Trims and entries toward `target weight x sleeve capital` (exits: `_exits`)."""
        sid = window.session_id
        if self.decided.get(name) != sid:
            return
        capital = self._capital(name)
        decision = self.state["decisions"].get(name)
        targets = decision["targets"] if decision and capital > 0 else {}
        held_targets = self._held_targets(name, decision) if capital > 0 else {}
        decided_today = (decision or {}).get("session") == sid
        # Like the backtester, weights drift between decisions: a holding is sold down only
        # in a session that made a new decision or a new allocation, never for price drift.
        resized = decided_today or self.state.get("allocation", {}).get("session") == sid
        for key in self._sleeve_keys(name):
            book = self._book(key)
            position = book.account.position
            weight = held_targets.get(key[1])
            if position <= 0 or book.pending or weight is None or key[1] not in self.last_prices:
                continue  # no known trade: no trim sized on the entry price
            price = self.last_prices[key[1]][0]
            want = Decimal(str(weight)) * capital
            held = position * price
            # A risk holding drifts inside the band (issue #32); the cash holding is trimmed back
            # to the sleeve's capital once it is worth more than `CASH_TRIM_BAND` above it.
            ceiling = want * (1 + (CASH_TRIM_BAND if self._is_cash(key) else TRIM_BAND))
            if resized and held > ceiling and held - want >= MINIMUM_NOTIONAL:
                quantity = ((held - want) / price).quantize(QUANTITY_STEP, ROUND_DOWN)
                if 0 < quantity <= position and (name, key[1], sid, "trim") not in self.attempted:
                    self._send(name, key[1], "sell", quantity, "day", price, now, "trim", window)
            elif (
                resized
                and entries
                and held < want * (1 - TRIM_BAND)
                and want - held >= MINIMUM_NOTIONAL
            ):
                self._top_up(name, key, want - held, now, window)
        if entries and decision is not None and capital > 0:
            self._cash_entry(name, decision, capital, window, now)
        # A decision's buys are attempted once each: in the deciding session, or in a later
        # one if that session never reached them (a crash, the 2% halt, no quotes all
        # window). An attempted buy left unfilled is not chased later. Decisions saved
        # before `entries_session` existed count as done after their own session.
        if not entries or decision is None or capital <= 0:
            return
        if decision.get("entries_session", decision["session"] if not decided_today else None):
            return
        entered = decision.setdefault("entered", [])
        for symbol, weight in targets.items():
            book = self.broker.book(name, symbol)
            key = (name, symbol, sid, "entry")
            if symbol in entered or book.account.position > 0 or book.pending:
                continue
            if book.risk.halted:
                continue
            if key in self.attempted:
                entered.append(symbol)
                self.broker.save()
                continue
            if self.clock() < self.retry_after.get(key, 0) or self._buy_waits(name, symbol):
                continue  # a cash holding is sold first; the buy waits for that fill
            price = self._fresh_price(symbol, now)
            if price is None and self._fetch([symbol]):
                price = self._fresh_price(symbol, now)
            if price is None:
                self.retry_after[key] = self.clock() + PRICE_RETRY_NS
                continue
            notional = Decimal(str(weight)) * capital
            if notional > book.account.cash * CASH_USE:
                notional = book.account.cash * CASH_USE
                if (name, symbol, sid, "capped") not in self.attempted:
                    self.attempted.add((name, symbol, sid, "capped"))
                    self._note(
                        f"{name}: target ${weight * float(capital):.2f} capped by the book's "
                        f"cash ${notional:.2f}",
                        [(name, symbol)],
                    )
            limit = (price * DAY_LIMIT).quantize(Decimal("0.01"), ROUND_DOWN)
            quantity = (notional / limit).quantize(QUANTITY_STEP, ROUND_DOWN)
            if quantity * limit < MINIMUM_NOTIONAL:
                self.attempted.add(key)  # too small to trade: counts as attempted
                entered.append(symbol)
                self.broker.save()
                continue
            # Listed BEFORE the send: `_send` saves the state with its attempt marker, so a
            # crash right after it can never re-send this buy in a later session. A send
            # refused locally saves nothing and is unlisted again.
            entered.append(symbol)
            self._send(name, symbol, "buy", quantity, "day", price, now, "entry", window, limit)
            if key not in self.attempted:
                entered.remove(symbol)
        # Done once every target was attempted or is held; until then later ticks (and
        # later sessions) keep trying the rest.
        if all(
            symbol in entered or self.broker.book(name, symbol).account.position > 0
            for symbol in targets
        ):
            decision["entries_session"] = sid
            self.broker.save()

    def _top_up(self, name, key, shortfall, now, window):
        """Buy a held name's shortfall below its target (one attempt per resizing session).

        Called only with `entries` allowed (no 2% halt, no multi-day halt): a top-up spends
        cash like an entry. The edge gate is not applied again: it filters NEW names, and a
        held name is already kept by the decision. Sized and priced like an entry. A top-up
        missed in its resizing session (crash, halt, no fresh quote) is not carried into later
        sessions like entries are: it waits for the next resizing session, which recurs
        weekly, so the failure mode is idle cash.
        """
        sid = window.session_id
        symbol = key[1]
        step_key = (name, symbol, sid, "topup")
        book = self._book(key)
        if step_key in self.attempted or book.risk.halted:
            return
        if any(k[:3] == (name, symbol, sid) and k[3] == "trim" for k in self.attempted):
            return  # never buy back what this session sold
        if self.clock() < self.retry_after.get(step_key, 0) or self._buy_waits(name, symbol):
            return
        price = self._fresh_price(symbol, now)
        if price is None and self._fetch([symbol]):
            price = self._fresh_price(symbol, now)
        if price is None:
            self.retry_after[step_key] = self.clock() + PRICE_RETRY_NS
            return
        notional = min(shortfall, book.account.cash * CASH_USE)
        limit = (price * DAY_LIMIT).quantize(Decimal("0.01"), ROUND_DOWN)
        quantity = (notional / limit).quantize(QUANTITY_STEP, ROUND_DOWN)
        if quantity * limit < MINIMUM_NOTIONAL:
            self.attempted.add(step_key)  # too small to trade: counts as attempted
            return
        self._send(
            name, symbol, "buy", quantity, "day", price, now, "topup", window, limit, add=True
        )

    def _cash_entry(self, name, decision, capital, window, now):
        """Buy the sleeve's cash holding for its capital while it is out of the market.

        Only for a sleeve with a `cash_symbol` whose saved decision is cash (no targets), and
        only once the cash book is flat with no order pending and every other book of the
        sleeve is too (`_swap_pending`), so the sleeve never holds the basket and the cash
        holding at once. Called only with entries allowed (no 2% halt, no multi-day halt).
        Attempted once per session, not once per decision: a buy cancelled unfilled at the
        end of the window is sent again in the next session. Sized and priced like an entry:
        the capital, capped by the book's cash, at a day limit 1% above a fresh trade.
        """
        cash = self.cash_symbols.get(name)
        if cash is None or decision["targets"]:
            return
        sid = window.session_id
        book = self.broker.book(name, cash)
        key = (name, cash, sid, "cash-entry")
        if book.account.position > 0 or book.pending or book.risk.halted:
            return
        if key in self.attempted or self._swap_pending(name, cash):
            return
        if self.clock() < self.retry_after.get(key, 0):
            return
        price = self._fresh_price(cash, now)
        if price is None and self._fetch([cash]):
            price = self._fresh_price(cash, now)
        if price is None:
            self.retry_after[key] = self.clock() + PRICE_RETRY_NS
            return
        notional = capital
        if notional > book.account.cash * CASH_USE:
            notional = book.account.cash * CASH_USE
            if (name, cash, sid, "capped") not in self.attempted:
                self.attempted.add((name, cash, sid, "capped"))
                self._note(
                    f"{name}: cash holding ${capital:.2f} capped by the book's cash "
                    f"${notional:.2f}",
                    [(name, cash)],
                )
        limit = (price * DAY_LIMIT).quantize(Decimal("0.01"), ROUND_DOWN)
        quantity = (notional / limit).quantize(QUANTITY_STEP, ROUND_DOWN)
        if quantity * limit < MINIMUM_NOTIONAL:
            self.attempted.add(key)  # too small to trade: counts as attempted
            return
        self._send(name, cash, "buy", quantity, "day", price, now, "cash-entry", window, limit)

    def _trade_step(self, window, now):
        start = self._at(window, self.portfolio.trade_window[0])
        end = self._at(window, self.portfolio.trade_window[1])
        if end <= now < window.close_ns:
            if not self.shadow_only:
                self._cancel_late_entries(window, now)
            return
        if not start <= now < end:
            return
        if not self.shadow_only:
            self._exits(window, now)  # never waits on the refresh, the bars or the quotes
        if self.bars_session != window.session_id:
            return
        guard_ok = True if self.shadow_only else self._check_guard(window, now)
        if self._today_bars(window, now) is None:
            return
        for name in self.traders:
            self._decide(name, window, now)
        self._mark(window, now)
        if self.shadow_only:
            return
        for name in self.rebalance_order:
            if not self._is_shadow(name) or self._holds(name):
                halted = name in self.multiday and self.multiday[name].halted is not None
                self._rebalance(name, window, self.clock(), entries=guard_ok and not halted)

    # Paper evidence -------------------------------------------------------------
    def paper_daily(self, sleeve, *, before=None, shadow=False) -> np.ndarray:
        """The sleeve's daily paper returns from its journals, COMPLETED sessions only.

        Only rows of sessions before `before` (default: the current session) count, so the
        session in progress never enters the allocator. Without `shadow`, the returns are
        those of sessions the sleeve traded: the change in its summed book equity between
        consecutive session marks, divided by `max(capital, held value)` at the first of
        them (`_paper_returns`).
        With `shadow`, sessions without capital are filled in from shadow rows (open-to-open
        return of the previous targets, less one side of the cost per unit of weight
        changed), in session order: the record for the defund and recovery check.
        """
        before = before or self.session_id
        if before is None:
            raise ValueError("paper_daily needs the current session")
        marks: dict[str, dict[str, tuple[float, float]]] = {}  # session -> symbol -> (equity,
        # held value); a later row of the same session (a closing mark) replaces the earlier
        capital: dict[str, float] = {}  # session -> sleeve capital at its mark
        shadows: dict[str, dict[str, tuple[float, float]]] = {}  # session -> (weight, open)
        folder = self.log_dir / sleeve
        for row in _journal_rows(folder) if folder.is_dir() else ():
            session = row.get("session")
            if not isinstance(session, str) or session >= before:
                continue  # the session in progress (or a later one) is not evidence yet
            if row.get("event") == "equity" and "sleeve_capital" in row and "symbol" in row:
                value = float(row["equity"])
                holding = value - float(row["cash"]) if "cash" in row else 0.0
                marks.setdefault(session, {})[row["symbol"]] = (value, holding)
                capital[session] = float(row["sleeve_capital"])
            elif row.get("event") == "shadow" and row.get("sleeve") == sleeve:
                weight, price = float(row["target_weight"]), float(row["open"])
                shadows.setdefault(session, {})[row["symbol"]] = (weight, price)
        paper = self._paper_returns(marks, capital)
        if not shadow:
            return np.array([paper[s] for s in sorted(paper)], float)
        imagined = self._shadow_returns(shadows)
        merged = []
        sessions = sorted(set(marks) | set(shadows))
        for previous, session in zip([None, *sessions], sessions, strict=False):
            if session in paper:
                merged.append(paper[session])
            elif session in imagined and imagined[session][0] == previous:
                merged.append(imagined[session][1])  # only across adjacent shadow sessions
        return np.array(merged, float)

    @staticmethod
    def _paper_returns(marks, capital) -> dict[str, float]:
        """Session -> return between consecutive marks, over the first mark's denominator.

        `marks` maps session -> symbol -> (equity, held value), the held value being equity
        minus cash. The denominator is `max(sleeve capital, summed held value)` at the first
        mark, the rule of `hft.trading.sleeve_return` and of `_observe_multiday`: a defunded
        sleeve whose exits had not filled is measured on what it held, so the exit link up
        to the closing mark counts, and a mark with neither capital nor holdings starts no
        link. A book without a row in a session keeps its last equity and held value.
        """
        returns, equity, held = {}, {}, {}
        sessions = sorted(marks)
        for previous, session in zip([None, *sessions], sessions, strict=False):
            before = sum(equity.values())
            divisor = 0.0 if previous is None else max(capital[previous], sum(held.values()))
            for symbol, (value, holding) in marks[session].items():
                equity[symbol], held[symbol] = value, holding
            if divisor > 0:
                returns[session] = (sum(equity.values()) - before) / divisor
        return returns

    def _shadow_returns(self, shadows) -> dict[str, tuple[str, float]]:
        """Session -> (previous shadow session, open-to-open return of its targets less costs)."""
        returns = {}
        sessions = sorted(shadows)
        for previous, session in pairwise(sessions):
            old, new = shadows[previous], shadows[session]
            value = 0.0
            for symbol, (weight, price) in old.items():
                if symbol in new and weight > 0 and price > 0:
                    value += weight * (new[symbol][1] / price - 1)
            for symbol, (weight, price) in new.items():
                change = abs(weight - old.get(symbol, (0.0, price))[0])
                spread = self.half_spreads.get(symbol)
                if change > 0 and spread is not None and price > 0:
                    value -= change * round_trip_cost_bps(spread, price) / 2 / 1e4
            returns[session] = (previous, value)
        return returns

    # Main loop --------------------------------------------------------------
    def _tick(self, state):
        now = self.clock()
        for key in self.keys:
            order = self._book(key).pending
            if order and now - order.intent.created_ns > STUCK_ORDER_NS:
                raise BrokerIntegrityError(f"{key[0]}/{key[1]} order unresolved for 3 hours")
        if not self.shadow_only:  # a shadow run holds nothing: no polls, no reconciliation
            busy = any(self._book(k).pending for k in self.keys)
            if now - state["poll"] >= (5 if busy else 60) * NS:
                self._poll()
                state["poll"] = now
            self._closing_marks(now)
            if now - state["reconcile"] >= MINUTE:
                self.broker.refresh()
                self._reconcile()
                state["reconcile"] = now
        window = self._window(now)
        if window and window.session_id != self.session_id:
            self.session_id = window.session_id
            self.broker.start_session()
        if window:
            # A stop request skips the remaining steps: no decision runs on a stopped refresh.
            for step in (
                self._refresh_step,
                self._fundamentals_step,
                self._allocate_step,
                self._trade_step,
            ):
                if self.stopping():
                    return window
                step(window, self.clock())
        if (
            self.calendar_source
            and (window is None or now < self._at(window, self.portfolio.refresh_time) - MINUTE)
            and now >= state["calendar"]
        ):
            try:
                self.windows = self.calendar_source()
                state["calendar"] = now + 6 * 3600 * NS
            except (RuntimeError, OSError, KeyError, ValueError) as error:
                self._note(f"calendar: {error}")
                state["calendar"] = now + MINUTE  # keep the old calendar; retry soon
        return window

    async def shutdown(self):
        """Cancel open orders; positions stay and are managed again after a restart."""
        if self.refresher is not None:
            self.refresher.stop()  # daemon worker: ends before its next EDGAR symbol
        try:
            for key in self.keys:
                try:
                    self._book(key).cancel()
                except (RuntimeError, OSError) as error:
                    self._note(f"cancel: {error}", [key])
            for _ in range(10):
                if self.shadow_only:
                    break
                self._poll()
                if not any(self._book(k).pending for k in self.keys):
                    break
                await self.sleep(0.5)
        finally:
            self.broker.save()
            for key, log in self.logs.items():
                log.write(
                    "finish", event_ns=self.clock(), position=self._book(key).account.position
                )
                log.close()

    def summary(self):
        return {
            f"{sleeve}/{symbol}": {
                "position": str(self._book((sleeve, symbol)).account.position),
                "cash": str(self._book((sleeve, symbol)).account.cash),
                "trades": len(self._book((sleeve, symbol)).account.trades),
                "halted": self._book((sleeve, symbol)).risk.halted,
            }
            for sleeve, symbol in self.keys
        }
