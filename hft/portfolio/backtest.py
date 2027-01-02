"""Nested walk-forward backtester for scheduled (daily-horizon) strategy sleeves.

Each sleeve runs its own sub-portfolio, worth 1.0 at row 0, with fractional shares and
no leverage. The sleeve decides after the close of row ``r`` and its orders fill at
``opens[r + 1]``; every buy and sell pays the per-row cost of ``per_row_costs`` at the
fill row (estimated half-spread with the half-cent floor, plus slippage, times
``cost_multiple``). Non-exempt sleeves pass through ``edge_gate`` first, priced at the
last known close. Both use the traded price (``bars.factors``, see
``hft.ml.prices.traded_price``), so the gate's floor equals the fills' floor. The gate
applies to entries only: a name already held in the sleeve's book is kept when the sleeve
re-targets it, even if its claimed edge has fallen below ``k`` times the cost; only names
not yet held must clear it.

Daily returns are open to open. Entry ``t`` of a daily series is the change of value
from the open of row ``t - 1`` (after that open's trades) to the open of row ``t``
(after its trades), so it includes the cost of the orders that fill at ``opens[t]``.
Entry 0 is 0. The series is realised by the open of row ``t``, so a decision after the
close of row ``r`` may use entries ``0..r`` and nothing later.

Target semantics (the "hold rule"): a non-empty target list replaces the sleeve's book
(only the differences trade; names left out are sold). ``[]`` keeps the book, except on
the first row of a calendar month, where it means cash. Both shipped sleeves decide on
month starts (``hold = 21`` sessions, about a month), so their books run from one month
start to the next. A fixed ``hold``-row expiry was rejected: months have 19 to 23
sessions, so it would sell momentum a day or two before the next month start and buy it
back, charging a round trip that the live sleeve never pays. A target list that the
edge gate empties (no held name re-targeted, every new name gated out) also means cash.

Fills: a symbol whose open (or cost) is NaN at the fill row is not traded. An unfilled
buy is dropped and its weight stays in cash. An unfilled sell is retried at each later
open until it fills or a new order replaces it. Held positions are marked at the last
valid open. At the last row every position with a valid open is liquidated there and
pays its exit cost. A carried price is not an executable quote, so a position whose
symbol has no open at the last row is not sold: it stays marked at its last valid open
and is listed in ``BacktestResult.unresolved_positions``; inventory never disappears.

Allocation is nested: from row ``first_allocation_rows``, every ``rebalance_every``
rows, ``allocate`` sees each sleeve's realised daily returns so far (from the row of its
first fill; zeros before a sleeve ever trades are not evidence). The weights it returns
apply from the next row until the next call. The backtester estimates no probability of
backtest overfitting and has no paper record, so the allocator funds no sleeve here (a
missing PBO is not funded); a sleeve with a positive record gets at most the probation
weight. The portfolio return is
``sum(weight * sleeve_daily) + fallback_weight * fallback_daily``, a blend that rebalances
the sleeve weights daily. Before the first allocation the portfolio is all fallback.

A series sleeve (``SeriesSleeve``, detected by its ``shift_to_next_row`` attribute) is a
precomputed out-of-sample return series. It has no book, no fills, no edge gate and no
unresolved positions, and its costs are those baked into the series (the backtester adds
none, and ``cost_multiple`` does not reprice it). A value dated ``d`` is realised after
the open of ``d`` (at the close of ``d`` intraday, at the open of ``d + 1`` overnight), so
it is booked on the next bar row, the first row whose date is later than ``d``. That keeps
the rule above: entry ``r`` is known by the open of row ``r``, and a decision at row ``r``
never sees a value realised after that open. The value dated on the last bar row has no
next row and is dropped, as are values dated before the first row. Allocator evidence
starts at the row where the first value lands, so the zeros before the series exists are
not evidence.

Rulings that any results doc built on this module must state:

* Costs: a ``cost_multiple=3.0`` run reprices the same decisions; the edge gate keeps
  its 1x estimate, consistent with ``hft.ml.rule_tests`` (3x costs stress the realised
  returns, not the choice of trades).
* Transfers between sleeves and the daily weight blend are cost-free here: only trades
  inside each sleeve's own book are charged. The real portfolio pays for the
  rebalancing between sleeves that this blend assumes.

Data reaching the reserved final-test years (``RESERVED_FROM`` onward) is refused before
anything runs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..ideas.harness import per_row_costs
from ..ideas.signals import Bars
from ..ml.evaluate import TRADING_DAYS, deflated_sharpe
from ..ml.prices import traded_price
from ..ml.rule_tests import annualized
from .allocator import DEFAULT_CONFIG, AllocatorConfig, SleeveEvidence, allocate
from .sleeve import Sleeve, SleeveView, Target, edge_gate
from .sleeves.fallback import FallbackSleeve

RESERVED_FROM = "2025-01-01"  # first reserved final-test session date (exclusive bound)
TRADE_EPSILON = 1e-12  # trades smaller than this fraction of book value are skipped
WEIGHT_TOLERANCE = 1e-9  # slack on a sleeve's weights summing to at most 1
ALLOCATOR_SEED = 0  # fixed seed keeps `simulate` deterministic
MONTHS_POSITIVE_MIN = 20
DSR_MIN = 0.5


@dataclass(frozen=True)
class BacktestConfig:
    """Backtest policy.

    ``budget`` is the paper capital the returns describe. With fractional shares and
    costs proportional to notional, returns do not depend on it; it is kept so a report
    can state the capital it assumed. ``k`` is the edge-gate multiple of the round-trip
    cost. ``cost_multiple`` scales realised trading costs (run 3.0 for the stress test);
    the edge gate keeps its 1x estimate, so a 3x run makes the same decisions.
    """

    budget: float = 5000.0
    k: float = 2.0
    cost_multiple: float = 1.0
    rebalance_every: int = 5
    allocator: AllocatorConfig = DEFAULT_CONFIG
    first_allocation_rows: int = 252

    def __post_init__(self) -> None:
        if not self.budget > 0:
            raise ValueError("budget must be positive")
        if not self.k >= 0:
            raise ValueError("k must not be negative")
        if not self.cost_multiple > 0:
            raise ValueError("cost_multiple must be positive")
        if self.rebalance_every < 1:
            raise ValueError("rebalance_every must be at least 1")
        if self.first_allocation_rows < 0:
            raise ValueError("first_allocation_rows must not be negative")


@dataclass(frozen=True)
class BacktestResult:
    """Daily open-to-open returns (fractions) on ``dates``, one entry per bar row.

    ``weights_by_date`` lists ``(decision date, sleeve weights, fallback weight)``: first
    the all-fallback start at ``dates[0]``, then every allocator call. Weights decided on
    a date apply from the next row. ``unresolved_positions`` maps a sleeve (or the
    fallback) name to the symbols it still held at the end without a valid open to sell
    at; sleeves without any are left out.
    """

    dates: np.ndarray
    portfolio_daily: np.ndarray
    sleeve_daily: dict[str, np.ndarray]
    fallback_daily: np.ndarray
    holding_daily: np.ndarray
    weights_by_date: list[tuple[str, dict[str, float], float]]
    unresolved_positions: dict[str, list[str]] = field(default_factory=dict)


class _Book:
    """One sleeve's sub-portfolio: cash plus fractional shares, worth 1.0 at the start."""

    def __init__(self, symbols: int) -> None:
        self.cash = 1.0
        self.shares = np.zeros(symbols)
        self.order: np.ndarray | None = None  # target weights to fill at the next open
        self.retry = np.full(symbols, np.nan)  # target weight of sells still unfilled
        self.first_fill: int | None = None

    def value(self, marks: np.ndarray) -> float:
        """Cash plus positions at ``marks`` (positions without a mark are never held)."""
        held = self.shares != 0.0
        return self.cash + float(self.shares[held] @ marks[held])

    def fill(self, row: int, opens: np.ndarray, costs: np.ndarray, marks: np.ndarray) -> None:
        """Fill the pending order (or retry unfilled sells) at this row's open."""
        if self.order is not None:
            weights, active, allow_buys = self.order, np.ones(len(self.shares), bool), True
            self.order = None
        else:
            active = np.isfinite(self.retry)
            if not active.any():
                return
            weights, allow_buys = np.nan_to_num(self.retry), False
        value = self.value(marks)
        tradable = active & np.isfinite(opens) & np.isfinite(costs)
        held_value = np.where(self.shares != 0.0, self.shares * marks, 0.0)
        delta = np.where(tradable, weights * value - held_value, 0.0)
        delta[np.abs(delta) <= TRADE_EPSILON * max(value, 0.0)] = 0.0

        traded = False
        sells = tradable & (delta < 0)
        if sells.any():
            sold = np.where(weights[sells] == 0.0, held_value[sells], -delta[sells])
            self.cash += float(sold @ (1 - costs[sells]))
            self.shares[sells] -= sold / opens[sells]
            self.shares[sells & (weights == 0.0)] = 0.0  # a full exit leaves no residue
            traded = True
        buys = tradable & (delta > 0) if allow_buys else np.zeros_like(tradable)
        if buys.any():
            spend = delta[buys] * (1 + costs[buys])
            total = float(spend.sum())
            scale = min(1.0, max(self.cash, 0.0) / total)  # never borrow
            self.shares[buys] += delta[buys] * scale / opens[buys]
            self.cash -= total * scale
            traded = True

        # Sells that could not fill wait for the next valid open.
        blocked = active & ~tradable & (weights * value < held_value) & (self.shares != 0.0)
        self.retry = np.where(blocked, weights, np.nan)
        if traded and self.first_fill is None:
            self.first_fill = row

    def sellable(self, opens: np.ndarray, costs: np.ndarray) -> np.ndarray:
        """Held positions that this row's open and cost would let us sell."""
        return (self.shares != 0.0) & np.isfinite(opens) & np.isfinite(costs)

    def liquidation_value(self, opens: np.ndarray, costs: np.ndarray, marks: np.ndarray) -> float:
        """Value after selling every sellable position at ``opens`` net of ``costs``;
        positions without a valid open stay marked at ``marks`` and are not sold."""
        sold = self.sellable(opens, costs)
        kept = (self.shares != 0.0) & ~sold
        proceeds = float((self.shares[sold] * opens[sold]) @ (1 - costs[sold]))
        return self.cash + proceeds + float(self.shares[kept] @ marks[kept])

    def held(self) -> np.ndarray:
        """Mask of columns with a non-zero position."""
        return self.shares != 0.0


def _forward_fill(values: np.ndarray) -> np.ndarray:
    """Carry each column's last finite value down the rows (NaN before the first)."""
    rows = np.arange(len(values))[:, None]
    last = np.maximum.accumulate(np.where(np.isfinite(values), rows, -1), axis=0)
    filled = values[np.maximum(last, 0), np.arange(values.shape[1])]
    return np.where(last >= 0, filled, np.nan)


def _weights(targets: list[Target], index: dict[str, int], symbols: int) -> np.ndarray:
    """Target list as a weight vector over the bar columns, validated."""
    weights = np.zeros(symbols)
    seen: set[str] = set()
    for target in targets:
        if target.symbol not in index:
            raise ValueError(f"target for unknown symbol {target.symbol!r}")
        if target.symbol in seen:
            raise ValueError(f"duplicate target for {target.symbol!r}")
        if not (np.isfinite(target.weight) and target.weight >= 0):
            raise ValueError(f"target weight for {target.symbol!r} must be finite and >= 0")
        seen.add(target.symbol)
        weights[index[target.symbol]] = target.weight
    if weights.sum() > 1 + WEIGHT_TOLERANCE:
        raise ValueError(f"sleeve target weights sum to {weights.sum()!r} > 1")
    return weights


def _holding_daily(opens: np.ndarray) -> np.ndarray:
    """Equal-weight open-to-open return of every symbol with both opens, no costs."""
    daily = np.zeros(len(opens))
    if len(opens) > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            moves = opens[1:] / opens[:-1] - 1
        valid = np.isfinite(moves)
        counts = valid.sum(axis=1)
        sums = np.where(valid, moves, 0.0).sum(axis=1)
        daily[1:] = np.divide(sums, counts, out=np.zeros(len(sums)), where=counts > 0)
    return daily


def simulate(
    bars: Bars,
    sleeves: Sequence[Sleeve],
    fallback: FallbackSleeve,
    half_spreads: dict[str, float],
    config: BacktestConfig,
) -> BacktestResult:
    """Run every sleeve and the fallback over ``bars`` and blend them with the allocator.

    See the module docstring for timing, fills, the hold rule and allocation. Raises
    ``ValueError`` before the loop if any date reaches ``RESERVED_FROM``, if sleeve names
    repeat, or if a sleeve issues invalid targets.
    """
    dates = np.asarray(bars.dates).astype(str)
    if any(str(date)[:10] >= RESERVED_FROM for date in dates):
        raise ValueError(f"bars reach the reserved sessions from {RESERVED_FROM} (2025+)")
    names = [sleeve.name for sleeve in sleeves]
    if len(set(names)) != len(names):
        raise ValueError("sleeve names must be unique")
    rows, symbols = bars.opens.shape
    index = {symbol: i for i, symbol in enumerate(bars.symbols)}
    spreads = np.array([half_spreads.get(s, np.nan) for s in bars.symbols], float)
    costs = per_row_costs(bars, spreads, config.cost_multiple)  # NaN: never traded
    marks = _forward_fill(bars.opens)
    trials = config.allocator.trials_prior + len(sleeves)

    runners: list[Sleeve] = [*sleeves, fallback]
    books = [_Book(symbols) for _ in runners]
    daily = np.zeros((len(runners), rows))
    previous = [1.0] * len(runners)
    weights = np.zeros((rows, len(sleeves)))
    fallback_weight = np.ones(rows)
    weights_by_date: list[tuple[str, dict[str, float], float]] = []
    if rows:
        weights_by_date.append((str(dates[0]), {name: 0.0 for name in names}, 1.0))

    # Series sleeves are fixed up front: each value moves to the row after its date.
    series_sleeves = {k for k, r in enumerate(runners) if hasattr(r, "shift_to_next_row")}
    for k in series_sleeves:
        booked = runners[k].shift_to_next_row(dates)
        landed = np.flatnonzero(np.isfinite(booked))
        daily[k] = np.nan_to_num(booked, nan=0.0)
        books[k].first_fill = int(landed[0]) if len(landed) else None

    for row in range(rows):
        last = row == rows - 1
        prices: dict[str, float] | None = None
        for k, (runner, book) in enumerate(zip(runners, books, strict=True)):
            if k in series_sleeves:  # series sleeve: no book, costs are in the series
                continue
            if row > 0:
                book.fill(row, bars.opens[row], costs[row], marks[row])
            now = (
                book.liquidation_value(bars.opens[row], costs[row], marks[row])
                if last
                else book.value(marks[row])
            )
            if row > 0:
                daily[k, row] = now / previous[k] - 1
            previous[k] = now
            if last:
                continue
            view = SleeveView(bars, row)
            targets = runner.targets(view)
            if targets:
                if not getattr(runner, "exempt_from_edge_gate", False):
                    if prices is None:  # traded closes: the same floor as the fills
                        factors = None if bars.factors is None else bars.factors[row]
                        closes = traded_price(bars.closes[row], factors)
                        prices = {
                            s: float(closes[i]) for s, i in index.items() if np.isfinite(closes[i])
                        }
                    # Entries only: held names are re-targeted without the gate.
                    held = book.held()
                    kept = [t for t in targets if t.symbol in index and held[index[t.symbol]]]
                    entries = [t for t in targets if t not in kept]
                    targets = kept + edge_gate(entries, prices, half_spreads, config.k)
                book.order = _weights(targets, index, symbols)
            elif view.is_month_start:
                book.order = np.zeros(symbols)  # `[]` on a month start: go to cash

        due = row - config.first_allocation_rows
        if not last and due >= 0 and due % config.rebalance_every == 0:
            evidence = {
                name: SleeveEvidence(
                    validation_daily=(
                        daily[k, book.first_fill : row + 1]
                        if book.first_fill is not None
                        else np.empty(0)
                    ),
                    paper_daily=np.empty(0),
                    trials=trials,
                )
                for k, (name, book) in enumerate(zip(names, books[: len(names)], strict=True))
            }
            allocation = allocate(evidence, config.allocator, seed=ALLOCATOR_SEED)
            weights[row + 1 :] = [allocation.weights[name] for name in names]
            fallback_weight[row + 1 :] = allocation.fallback
            weights_by_date.append((str(dates[row]), dict(allocation.weights), allocation.fallback))

    unresolved: dict[str, list[str]] = {}
    if rows:
        for runner, book in zip(runners, books, strict=True):
            stuck = book.held() & ~book.sellable(bars.opens[-1], costs[-1])
            if stuck.any():
                unresolved[runner.name] = [bars.symbols[i] for i in np.flatnonzero(stuck)]
    sleeve_daily = {name: daily[k] for k, name in enumerate(names)}
    fallback_daily = daily[-1]
    portfolio = (weights * daily[:-1].T).sum(axis=1) + fallback_weight * fallback_daily
    return BacktestResult(
        dates=dates,
        portfolio_daily=portfolio,
        sleeve_daily=sleeve_daily,
        fallback_daily=fallback_daily,
        holding_daily=_holding_daily(bars.opens),
        weights_by_date=weights_by_date,
        unresolved_positions=unresolved,
    )


def _total_pct(daily: np.ndarray) -> float:
    """Compounded return of ``daily`` in percent."""
    return float((np.prod(1 + daily) - 1) * 100)


def success_report(
    result: BacktestResult,
    *,
    years: tuple[int, int] = (2023, 2024),
    stress_year: int = 2022,
    trials: int,
) -> dict:
    """Development success criteria of the portfolio over ``years`` (inclusive).

    Months are the calendar months (``YYYY-MM``) of the rows inside ``years``, so two
    full years give 24 whatever the holiday count. Drawdown is from the compounded
    curve; the Sharpe ratio is annualised; the deflated Sharpe uses ``trials`` and the
    number of sessions in ``years``. ``passed`` needs at least 20 positive months, a
    positive ``stress_year`` and a deflated Sharpe above 0.5. Rerun ``simulate`` with
    ``cost_multiple=3.0`` for the 3x-cost report. Raises ``ValueError`` when no row
    falls inside ``years`` or ``trials`` is below 1. ``unresolved_positions`` counts the
    symbols left held without a valid final open, summed over sleeves.
    """
    if trials < 1:
        raise ValueError("trials must be at least 1")
    year_of = np.array([int(str(d)[:4]) for d in result.dates], int)
    inside = (year_of >= years[0]) & (year_of <= years[1])
    if not inside.any():
        raise ValueError(f"no sessions in {years[0]}-{years[1]}")
    daily = result.portfolio_daily[inside]
    days = len(daily)

    months = np.array([str(d)[:7] for d in result.dates[inside]])
    starts = np.concatenate([[0], np.flatnonzero(months[1:] != months[:-1]) + 1])
    month_returns = np.multiply.reduceat(1 + daily, starts) - 1  # dates are sorted
    curve = np.concatenate([[1.0], np.cumprod(1 + daily)])
    drawdown = float(np.max(1 - curve / np.maximum.accumulate(curve)))
    std = float(daily.std(ddof=1)) if days > 1 else 0.0
    sharpe = float(daily.mean()) / std * np.sqrt(TRADING_DAYS) if std > 0 else 0.0
    dsr = deflated_sharpe(sharpe, trials, days)
    stress = result.portfolio_daily[year_of == stress_year]
    stress_pct = _total_pct(stress) if len(stress) else float("nan")
    months_positive = int((month_returns > 0).sum())
    return {
        "total_pct": _total_pct(daily),
        "annualized_pct": annualized(daily) * 100,
        "months_positive": months_positive,
        "months_total": len(month_returns),
        "stress_year_pct": stress_pct,
        "sharpe": float(sharpe),
        "deflated_sharpe": float(dsr),
        "max_drawdown_pct": drawdown * 100,
        "holding_total_pct": _total_pct(result.holding_daily[inside]),
        "fallback_total_pct": _total_pct(result.fallback_daily[inside]),
        "unresolved_positions": sum(len(v) for v in result.unresolved_positions.values()),
        "passed": bool(months_positive >= MONTHS_POSITIVE_MIN and stress_pct > 0 and dsr > DSR_MIN),
    }
