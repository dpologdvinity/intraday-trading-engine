"""Family K: long-only index timing rules on a session calendar, costs and scoring.

Pre-registration: docs/specs/2026-12-31-index-timing-preregistration.md (five trials on SPY,
development window 1993-02-01..2022-12-30; holdout 2023-2024 and the test years are never
read: `load_tiingo` filters the parquet at read time and refuses any later row).

Segments. Each session i has a NIGHT segment (previous close to the open of i) and a DAY
segment (open to close of i). A rule is a pair of boolean arrays `night`, `day`: fully long
or in cash during each segment. With split- and dividend-adjusted prices (so a night held
across an ex-date earns the dividend, as the holder at that close would):

    overnight_i = adjOpen_i / adjClose_{i-1} - 1
    intraday_i  = adjClose_i / adjOpen_i - 1
    gross_i     = (1 + night_i * overnight_i) * (1 + day_i * intraday_i) - 1

Costs. A change of exposure between two consecutive segments is one market order (15:59 at
the close, 09:31 at the open; the daily bar's close and open stand in for those fills). One
side costs `multiple * max(HALF_SPREAD_BPS, half a cent / raw price)` at the raw (as-traded)
price of that moment: the harness's half-cent floor (`hft.ideas.harness.per_row_costs`)
without its slippage term, because the spec lists the half-spread and the floor as the only
costs. A buy is charged to the session whose segment it enters and a sell to the session
whose segment it leaves, so each cost lands on a session whose return it touches:

    buy at the close of i-1 (entering night i)   -> session i, raw close of i-1
    any order at the open of i                   -> session i, raw open of i
    sell at the close of i (leaving day i)       -> session i, raw close of i

Every rule starts in cash at the close before the first series session (for SPY the
inception close, 1993-01-29). No order is charged at the final close: positions still open
on the last session are marked there, as buy-and-hold is. Costs subtract from the session's
return (`net = gross - costs`, the harness's additive convention).

Rules (the calendar is the SPY session calendar; month positions count sessions):

* `overnight-only`: every night, no day.
* `turn-of-month`: night and day of the last 3 and the first 3 sessions of each month, i.e.
  long from the close of the 4th-to-last session through the close of the 3rd session of
  the next month.
* `pre-fomc-a`: night and day of each scheduled announcement day A (close of A-1 to close
  of A).
* `pre-fomc-b`: night and day of A-1 (close of A-2 to close of A-1).
* `overnight-plus-windows`: every night; the day too inside turn-of-month or pre-fomc-a.

Controls: `buy-and-hold` (every segment) and `intraday-only` (every day, no night).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from hft.ml.evaluate import deflated_sharpe
from hft.ml.fills import TICK
from hft.portfolio.series_stats import block_bootstrap_ci, sharpe

FIRST = date(1993, 2, 1)  # first series session of the development window (SPY)
LAST = date(2022, 12, 30)  # last development session; every read is cut here
HALF_SPREAD_BPS = 0.5
TRADING_DAYS = 252
LEVEL = 98.75
BLOCK = 21  # bootstrap block, sessions (as `hft.portfolio.series_stats` for daily series)
RESAMPLES = 10_000
PLACEBO_DRAWS = 1_000
TOM_LAST, TOM_FIRST = 3, 3  # last / first sessions of a month inside the window
RULES = (
    "overnight-only",
    "turn-of-month",
    "pre-fomc-a",
    "pre-fomc-b",
    "overnight-plus-windows",
)
CONTROL_RULES = ("buy-and-hold", "intraday-only")
PLACEBO_RULES = ("turn-of-month", "pre-fomc-a", "pre-fomc-b")
WINDOW_SESSIONS = {  # the ledger's `hold` cell: sessions per window (statistics are daily)
    "overnight-only": 1,
    "turn-of-month": TOM_LAST + TOM_FIRST,
    "pre-fomc-a": 1,
    "pre-fomc-b": 1,
    "overnight-plus-windows": 1,
    "buy-and-hold": 1,
    "intraday-only": 1,
}


@dataclass(frozen=True)
class Bars:
    """Daily bars of one ETF through `LAST`: raw and adjusted prices, ascending dates."""

    symbol: str
    dates: np.ndarray  # datetime64[D]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    adj_open: np.ndarray
    adj_close: np.ndarray


def load_tiingo(path: Path, symbol: str, last: date = LAST) -> Bars:
    """The Tiingo parquet (`hft.ml.tiingo.PRICE_SCHEMA`) of `symbol`, rows through `last` only.

    The date filter runs inside the parquet reader, so no later row reaches memory; a row
    after `last` in the result, unsorted or repeated dates all raise.
    """
    table = pq.read_table(Path(path), filters=[("date", "<=", last)])
    dates = np.asarray(table.column("date").to_numpy(), dtype="datetime64[D]")
    if len(dates) and dates.max() > np.datetime64(last):
        raise ValueError(f"{symbol}: a row after {last} was read")
    if len(dates) > 1 and not (np.diff(dates) > np.timedelta64(0, "D")).all():
        raise ValueError(f"{symbol}: dates are not strictly ascending")

    def column(name: str) -> np.ndarray:
        return np.asarray(table.column(name).to_numpy(zero_copy_only=False), float)

    return Bars(
        symbol,
        dates,
        column("open"),
        column("high"),
        column("low"),
        column("close"),
        column("volume"),
        column("adjOpen"),
        column("adjClose"),
    )


@dataclass(frozen=True)
class Market:
    """The series sessions of one ETF with their segment returns and trade prices.

    `prev_close` is the raw close of the session before each series session (the price of
    a buy entering that session's night).
    """

    symbol: str
    dates: np.ndarray  # datetime64[D], the series sessions
    overnight: np.ndarray
    intraday: np.ndarray
    prev_close: np.ndarray
    open: np.ndarray
    close: np.ndarray

    def __len__(self) -> int:
        return len(self.dates)


def market(bars: Bars, first: date = FIRST) -> Market:
    """Series from the first session on or after `first` that has a previous session."""
    start = max(int(np.searchsorted(bars.dates, np.datetime64(first))), 1)
    if start >= len(bars.dates):
        raise ValueError(f"{bars.symbol}: no session on or after {first}")
    prices = (bars.open, bars.close, bars.adj_open, bars.adj_close)
    if not all(np.isfinite(p[start - 1 :]).all() and (p[start - 1 :] > 0).all() for p in prices):
        raise ValueError(f"{bars.symbol}: missing or non-positive prices in the series")
    s = slice(start, None)
    return Market(
        bars.symbol,
        bars.dates[s],
        bars.adj_open[s] / bars.adj_close[start - 1 : -1] - 1.0,
        bars.adj_close[s] / bars.adj_open[s] - 1.0,
        bars.close[start - 1 : -1],
        bars.open[s],
        bars.close[s],
    )


def stale_opens(m: Market) -> np.ndarray:
    """Series sessions whose raw open equals the previous raw close (a possible carried price).

    In 2016-2017, 18 of the 19 such SPY opens differ from the Alpaca SIP open by 10 cents to
    $1.98, i.e. the vendor carried the previous close into the open. The repository treats a
    carried price as no executable quote, so these sessions feed a disclosed sensitivity that
    drops them (`scripts/index_timing.py`); the pre-registered series keeps them.
    """
    return m.open == m.prev_close


# -- calendar and windows -------------------------------------------------------------------


def month_positions(calendar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1-based position of each session in its calendar month, from the start and the end.

    `calendar` must cover whole months at both ends for the positions there to be right:
    the development calendar ends on 2022-12-30, the last session of 2022.
    """
    months = np.asarray(calendar, "datetime64[M]")
    new = np.concatenate([[True], months[1:] != months[:-1]])
    group = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    sizes = np.diff(np.concatenate([starts, [len(months)]]))
    from_start = np.arange(len(months)) - starts[group] + 1
    from_end = sizes[group] - from_start + 1
    return from_start, from_end


def positions_in(calendar: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Index of each of `dates` in `calendar`; ValueError if one is not a calendar session."""
    calendar = np.asarray(calendar, "datetime64[D]")
    dates = np.asarray(dates, "datetime64[D]")
    index = np.searchsorted(calendar, dates)
    inside = index < len(calendar)
    if not inside.all() or not (calendar[index] == dates).all():
        missing = dates[~inside | (calendar[np.minimum(index, len(calendar) - 1)] != dates)]
        raise ValueError(f"not sessions of the calendar: {[str(d) for d in missing[:5]]}")
    return index


def turn_of_month(dates: np.ndarray, calendar: np.ndarray) -> np.ndarray:
    """Sessions inside the turn-of-month window: last 3 or first 3 of their month."""
    from_start, from_end = month_positions(calendar)
    index = positions_in(calendar, dates)
    return (from_end[index] <= TOM_LAST) | (from_start[index] <= TOM_FIRST)


def fomc_windows(dates: np.ndarray, announcements: Iterable[date]) -> tuple[np.ndarray, np.ndarray]:
    """(`a`, `b`) session masks: each announcement day A, and the session A-1 before it.

    Every announcement inside the series span must be a series session (ValueError
    otherwise); days before the series start or after its end are ignored. `b` needs A-1
    inside the series too.
    """
    dates = np.asarray(dates, "datetime64[D]")
    days = np.array(sorted(announcements), dtype="datetime64[D]")
    days = days[(days >= dates[0]) & (days <= dates[-1])]
    index = positions_in(dates, days)
    a = np.zeros(len(dates), bool)
    b = np.zeros(len(dates), bool)
    a[index] = True
    b[index[index >= 1] - 1] = True
    return a, b


def exposures(rule: str, tom: np.ndarray, fomc_a: np.ndarray, fomc_b: np.ndarray):
    """(`night`, `day`) exposure arrays of `rule` from the window masks."""
    n = len(tom)
    every, never = np.ones(n, bool), np.zeros(n, bool)
    table = {
        "overnight-only": (every, never),
        "turn-of-month": (tom, tom),
        "pre-fomc-a": (fomc_a, fomc_a),
        "pre-fomc-b": (fomc_b, fomc_b),
        "overnight-plus-windows": (every, tom | fomc_a),
        "buy-and-hold": (every, every),
        "intraday-only": (never, every),
    }
    if rule not in table:
        raise ValueError(f"unknown rule {rule!r}")
    night, day = table[rule]
    return night.copy(), day.copy()


# -- returns and costs ----------------------------------------------------------------------


def side_cost(price: np.ndarray, multiple: float) -> np.ndarray:
    """Fraction lost on one order at raw `price`: max(half-spread, half a cent) x multiple."""
    floor = TICK / 2 / np.asarray(price, float) * 1e4
    return multiple * np.maximum(HALF_SPREAD_BPS, floor) / 1e4


@dataclass(frozen=True)
class Daily:
    """A rule's daily series: gross return, charged costs, net, and the order counts."""

    gross: np.ndarray
    costs: np.ndarray
    net: np.ndarray
    orders: int


def daily(m: Market, night: np.ndarray, day: np.ndarray, multiple: float = 1.0) -> Daily:
    """Gross, cost and net series of an exposure pair on market `m` (see the module notes)."""
    night, day = np.asarray(night, bool), np.asarray(day, bool)
    if night.shape != (len(m),) or day.shape != (len(m),):
        raise ValueError("exposures must have one flag per series session")
    gross = (1.0 + night * m.overnight) * (1.0 + day * m.intraday) - 1.0
    day_before = np.concatenate([[False], day[:-1]])  # cash before the first session
    night_after = np.concatenate([night[1:], day[-1:]])  # final close: no order
    buy_prev_close = night & ~day_before
    at_open = night != day
    sell_close = day & ~night_after
    costs = (
        buy_prev_close * side_cost(m.prev_close, multiple)
        + at_open * side_cost(m.open, multiple)
        + sell_close * side_cost(m.close, multiple)
    )
    orders = int(buy_prev_close.sum() + at_open.sum() + sell_close.sum())
    return Daily(gross, costs, gross - costs, orders)


def trades(m: Market, night: np.ndarray, day: np.ndarray, multiple: float = 1.0) -> dict:
    """Round trips: maximal runs of long segments, in order.

    Returns `{"entry": session index of the first segment, "net": compounded gross minus
    the entry and exit costs}` arrays. A run still open at the final close pays no exit
    (the final mark), so the trades' costs add up to `daily(...).costs.sum()`.
    """
    n = len(m)
    seg = np.empty(2 * n, bool)
    seg[0::2], seg[1::2] = night, day
    ret = np.empty(2 * n)
    ret[0::2], ret[1::2] = m.overnight, m.intraday
    edges = np.diff(np.concatenate([[0], seg.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    log_growth = np.concatenate([[0.0], np.cumsum(np.log1p(np.where(seg, ret, 0.0)))])
    gross = np.expm1(log_growth[ends + 1] - log_growth[starts])
    session_start, session_end = starts // 2, ends // 2
    entry_cost = np.where(
        starts % 2 == 0,
        side_cost(m.prev_close[session_start], multiple),
        side_cost(m.open[session_start], multiple),
    )
    exit_cost = np.where(
        ends % 2 == 0,
        side_cost(m.open[session_end], multiple),
        side_cost(m.close[session_end], multiple),
    )
    exit_cost = np.where(ends == 2 * n - 1, 0.0, exit_cost)  # open at the final close
    return {"entry": session_start, "net": gross - entry_cost - exit_cost}


# -- placebo windows ------------------------------------------------------------------------


def year_runs(mask: np.ndarray, years: np.ndarray) -> dict[int, list[int]]:
    """Lengths of the runs of consecutive window sessions inside each calendar year.

    A run crossing New Year counts as its two in-year parts, so each year keeps exactly its
    own window sessions.
    """
    out: dict[int, list[int]] = {}
    for year in np.unique(years):
        inside = np.asarray(mask, bool)[years == year].astype(np.int8)
        edges = np.diff(np.concatenate([[0], inside, [0]]))
        out[int(year)] = (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).tolist()
    return out


def draw_runs(lengths: Sequence[int], sessions: int, rng: np.random.Generator) -> np.ndarray:
    """Random non-overlapping, non-touching runs of `lengths` (random order) in `sessions`.

    Uniform over arrangements: with L the total length and k runs, pick k distinct values
    c_1 < ... < c_k from 0..sessions-L and start run j at c_j + (length of the runs before
    it), which leaves at least one session between runs (each run keeps its own entry and
    exit). Returns a boolean mask of length `sessions`.
    """
    mask = np.zeros(sessions, bool)
    if not len(lengths):
        return mask
    order = rng.permutation(np.asarray(lengths, int))
    room = sessions - int(order.sum())
    if room + 1 < len(order):
        raise ValueError("the runs do not fit into the year with a gap between them")
    c = np.sort(rng.choice(room + 1, size=len(order), replace=False))
    starts = c + np.concatenate([[0], np.cumsum(order)[:-1]])
    for start, length in zip(starts, order, strict=True):
        mask[start : start + length] = True
    return mask


def placebo_masks(mask: np.ndarray, dates: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One placebo mask: per calendar year, the real mask's run lengths at random places."""
    years = np.asarray(dates, "datetime64[Y]").astype(int) + 1970
    out = np.zeros(len(mask), bool)
    for year, lengths in year_runs(mask, years).items():
        where = np.flatnonzero(years == year)
        out[where] = draw_runs(lengths, len(where), rng)
    return out


def placebo(
    m: Market,
    mask: np.ndarray,
    holding: np.ndarray,
    rng: np.random.Generator,
    draws: int = PLACEBO_DRAWS,
) -> dict:
    """Mean excess (bp/day) of the real close-to-close window rule against `draws` placebos.

    The percentile counts placebo means below the real one plus half the ties.
    """
    real = float((daily(m, mask, mask).net - holding).mean() * 1e4)
    values = np.empty(draws)
    for k in range(draws):
        fake = placebo_masks(mask, m.dates, rng)
        values[k] = (daily(m, fake, fake).net - holding).mean() * 1e4
    below = float((values < real).sum() + 0.5 * (values == real).sum())
    return {
        "real_excess_bp": real,
        "draws": draws,
        "percentile": 100.0 * below / draws,
        "placebo_mean_bp": float(values.mean()),
        "placebo_p05_bp": float(np.percentile(values, 5)),
        "placebo_p95_bp": float(np.percentile(values, 95)),
    }


# -- quote spread sample --------------------------------------------------------------------

SPREAD_YEARS = tuple(range(2016, 2023))  # Alpaca history starts in 2016; development years only
SPREAD_MONTHS = (2, 5, 8, 11)
SPREAD_DAY = 15
SPREAD_STARTS = {"open": (9, 31), "close": (15, 59)}  # New York time of the market orders


def spread_sessions(
    calendar: np.ndarray,
    years: Iterable[int] = SPREAD_YEARS,
    months: Iterable[int] = SPREAD_MONTHS,
    day: int = SPREAD_DAY,
) -> list[date]:
    """The sample sessions: the first session on or after `day` of each month, each year.

    A fixed rule (not a random draw), chosen before any quote was read: four sessions a
    year, spread over the year. Months without such a session are skipped.
    """
    calendar = np.asarray(calendar, "datetime64[D]")
    out = []
    for year in years:
        for month in months:
            first = np.datetime64(date(year, month, day), "D")
            last = np.datetime64(date(year, month, 1), "M") + np.timedelta64(1, "M")
            index = int(np.searchsorted(calendar, first))
            if index < len(calendar) and calendar[index] < last.astype("datetime64[D]"):
                out.append(date.fromisoformat(str(calendar[index])))
    return out


def half_spreads_bps(quotes: Sequence[dict]) -> tuple[np.ndarray, int]:
    """Half-spread in bp of the mid for each two-sided quote, and how many were dropped.

    A quote counts when its bid is positive and its ask is above the bid (Alpaca fields `bp`
    and `ap`); one-sided, locked or crossed quotes are dropped and counted. Each quote update
    counts once (event-weighted, not time-weighted).
    """
    bids = np.array([float(q.get("bp") or 0.0) for q in quotes])
    asks = np.array([float(q.get("ap") or 0.0) for q in quotes])
    keep = (bids > 0) & (asks > bids)
    mid = (asks[keep] + bids[keep]) / 2
    return (asks[keep] - bids[keep]) / 2 / mid * 1e4, int((~keep).sum())


# -- statistics -----------------------------------------------------------------------------


def _row_sharpe(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=1, ddof=1)
    mean = x.mean(axis=1)
    return np.divide(mean, sd, out=np.zeros_like(mean), where=sd > 0) * math.sqrt(TRADING_DAYS)


def sharpe_difference_interval(
    a: np.ndarray,
    b: np.ndarray,
    *,
    block: int = BLOCK,
    level: float = LEVEL,
    resamples: int = RESAMPLES,
    seed: int = 0,
    chunk: int = 500,
) -> tuple[float, float]:
    """Paired moving-block bootstrap interval of Sharpe(a) - Sharpe(b) (annualised, daily).

    Both series are resampled with the same blocks, so their correlation is kept.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    if b.shape != a.shape or n < block:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    count = -(-n // block)
    parts = []
    for done in range(0, resamples, chunk):
        size = min(chunk, resamples - done)
        starts = rng.integers(0, n - block + 1, size=(size, count))
        index = (starts[..., None] + np.arange(block)).reshape(size, -1)[:, :n]
        parts.append(_row_sharpe(a[index]) - _row_sharpe(b[index]))
    tail = (100 - level) / 2
    low, high = np.percentile(np.concatenate(parts), [tail, 100 - tail])
    return float(low), float(high)


def folds(dates, net, net_3x, holding, holding_3x, entries) -> dict[str, dict]:
    """Per calendar year: excess and net in bp/day, Sharpes, 3x excess, days, trades entered."""
    years = np.asarray(dates, "datetime64[Y]").astype(int) + 1970
    entry_years = years[np.asarray(entries, int)] if len(entries) else np.array([], int)
    out = {}
    for year in np.unique(years):
        on = years == year
        e = net[on] - holding[on]
        out[str(int(year))] = {
            "days": int(on.sum()),
            "trades": int((entry_years == year).sum()),
            "excess_bp": float(e.mean() * 1e4),
            "excess_bp_3x": float((net_3x[on] - holding_3x[on]).mean() * 1e4),
            "net_bp": float(net[on].mean() * 1e4),
            "holding_bp": float(holding[on].mean() * 1e4),
            "sharpe": sharpe(net[on]),
            "holding_sharpe": sharpe(holding[on]),
            "excess_sharpe": sharpe(e),
        }
    return out


def score(
    name: str,
    config: dict,
    dates: np.ndarray,
    run_1x: Daily,
    run_3x: Daily,
    holding_1x: Daily,
    holding_3x: Daily,
    round_trips: dict,
    trials: int,
    *,
    seed: int = 0,
) -> dict:
    """The variant summary (keys of `hft.ml.wave2.ledger_row`) under the spec's ledger rule.

    Excess is the rule's net minus buy-and-hold's net on every series session (cash days
    count as zero returns). Pass: 98.75% moving-block bootstrap (21 sessions) CI low of
    the mean excess > 0 and mean 3x-cost excess > 0. `mean_sharpe` (the ledger's Sharpe
    and the DSR input) is the annualised Sharpe of the daily excess series, as
    `hft.portfolio.series_stats.score_series` defines it for the daily-series sleeves;
    the strategy's own Sharpe, buy-and-hold's and their paired bootstrap difference
    interval are the spec's secondary statistics. `trades`, `per_trade` and `hit_rate`
    describe round trips; `hold` is the rule's window in sessions (ledger cell only).
    """
    e = run_1x.net - holding_1x.net
    e3 = run_3x.net - holding_3x.net
    low, high = block_bootstrap_ci(e, block=BLOCK, level=LEVEL, seed=seed)
    info = sharpe(e)
    own, bh = sharpe(run_1x.net), sharpe(holding_1x.net)
    d_low, d_high = sharpe_difference_interval(run_1x.net, holding_1x.net, seed=seed)
    net_trades = np.asarray(round_trips["net"], float)
    summary = {
        "name": name,
        "config": config,
        "hold": WINDOW_SESSIONS[config["rule"]],
        "days": len(e),
        "active_days": len(e),
        "calendar_days": len(e),
        "first_date": str(dates[0]),
        "last_date": str(dates[-1]),
        "trades": len(net_trades),
        "orders": run_1x.orders,
        "per_trade": float(net_trades.mean()) if len(net_trades) else 0.0,
        "hit_rate": float((net_trades > 0).mean()) if len(net_trades) else 0.0,
        "net_bp": float(run_1x.net.mean() * 1e4),
        "gross_bp": float(run_1x.gross.mean() * 1e4),
        "cost_bp": float(run_1x.costs.mean() * 1e4),
        "holding_bp": float(holding_1x.net.mean() * 1e4),
        "excess_bp": float(e.mean() * 1e4),
        "mean_daily_difference": float(e.mean()),
        "ci_low": low,
        "ci_high": high,
        "net_bp_3x": float(e3.mean() * 1e4),
        "strategy_net_bp_3x": float(run_3x.net.mean() * 1e4),
        "mean_sharpe": info,
        "sharpe": info,
        "strategy_sharpe": own,
        "holding_sharpe": bh,
        "sharpe_difference": own - bh,
        "sharpe_difference_ci": [d_low, d_high],
        "deflated_sharpe": float(deflated_sharpe(info, trials, len(e))),
        "strategy_dsr": float(deflated_sharpe(own, trials, len(e))),
        "trials": trials,
        "passed": bool(low > 0 and e3.mean() > 0),
        "per_fold_3x": False,
        "folds": folds(
            dates, run_1x.net, run_3x.net, holding_1x.net, holding_3x.net, round_trips["entry"]
        ),
    }
    return summary


def excess_pbo(matrix: np.ndarray, blocks: int = 16) -> float:
    """CSCV probability of backtest overfitting over the columns of a daily excess matrix.

    `hft.ml.rl_train.pbo` is imported here because that module loads torch.
    """
    from hft.ml.rl_train import pbo

    return float(pbo(np.asarray(matrix, float), blocks=blocks, nan_aware=True))
