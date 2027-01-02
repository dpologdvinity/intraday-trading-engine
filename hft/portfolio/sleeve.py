"""Sleeve interface for the portfolio core.

A sleeve is one strategy module. At each decision row it sees the daily bars up to and
including that row (`SleeveView`) and returns target weights (`Target`). The decision is
made after the close of `row` and executes at the open of `row + 1`; the backtester owns
that timing, so a sleeve never touches future bars: `SleeveView` only exposes slices
`[: row + 1]`.

`edge_gate` drops targets whose claimed edge does not clear a multiple of the round-trip
cost, using the shared cost model (`hft.ml.fills`): the estimated half-spread with its
half-cent floor plus slippage, paid on entry and exit.

`SeriesSleeve` wraps a precomputed out-of-sample daily return series (a trained model's
`oos-daily.npy`) as a sleeve. It holds no book and issues no targets. A series sleeve's
costs are those baked into the series, and the backtester adds none. A value dated `d` is
realised after the open of `d` (an intraday trade at the close of `d`, an overnight hold
at the open of `d + 1`), so the backtester books it on the next bar row
(`SeriesSleeve.shift_to_next_row`), never on the row of `d` itself.
"""

from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from typing import Protocol, runtime_checkable

import numpy as np

from ..ideas.signals import Bars
from ..ml.fills import SLIPPAGE_BPS, half_spread_bps


class Horizon(StrEnum):
    """How long a sleeve typically holds a position."""

    INTRADAY = "intraday"
    OVERNIGHT = "overnight"
    DAYS = "days"
    WEEKS = "weeks"


@dataclass(frozen=True)
class Target:
    """A desired long position: `weight` of the sleeve's capital (sleeve weights sum to <= 1)
    and the sleeve's claimed `expected_edge_bps` per round trip before costs."""

    symbol: str
    weight: float
    expected_edge_bps: float


@dataclass(frozen=True)
class SleeveView:
    """Bars up to and including `row`; `closes[row]` is the last known close.

    Every array property is a slice `[: row + 1]`, so a sleeve cannot read the future by
    accident. Decisions execute at `opens[row + 1]`, which is deliberately not visible.
    """

    bars: Bars
    row: int

    @property
    def dates(self) -> np.ndarray:
        """`YYYY-MM-DD` strings for rows `0..row`."""
        return self.bars.dates[: self.row + 1]

    @property
    def opens(self) -> np.ndarray:
        """Opens for rows `0..row`, shape `(row + 1, S)`."""
        return self.bars.opens[: self.row + 1]

    @property
    def highs(self) -> np.ndarray:
        """Highs for rows `0..row`, shape `(row + 1, S)`."""
        return self.bars.highs[: self.row + 1]

    @property
    def lows(self) -> np.ndarray:
        """Lows for rows `0..row`, shape `(row + 1, S)`."""
        return self.bars.lows[: self.row + 1]

    @property
    def closes(self) -> np.ndarray:
        """Closes for rows `0..row`, shape `(row + 1, S)`."""
        return self.bars.closes[: self.row + 1]

    @property
    def volumes(self) -> np.ndarray:
        """Volumes for rows `0..row`, shape `(row + 1, S)`."""
        return self.bars.volumes[: self.row + 1]

    @property
    def symbols(self) -> tuple[str, ...]:
        """Symbol names, one per column."""
        return self.bars.symbols

    @property
    def is_month_start(self) -> bool:
        """True when `row` is the first row of a calendar month (row 0 counts)."""
        dates = self.bars.dates
        return self.row == 0 or str(dates[self.row])[:7] != str(dates[self.row - 1])[:7]


@runtime_checkable
class Sleeve(Protocol):
    """One strategy module.

    Optional attribute `exempt_from_edge_gate: bool` (default False when absent). The
    backtester reads it with `getattr(sleeve, "exempt_from_edge_gate", False)` and skips
    `edge_gate` for sleeves that set it, such as the fallback, which claims no edge.
    """

    name: str
    horizon: Horizon
    hold: int  # sessions between rebalances

    def targets(self, view: SleeveView) -> list[Target]:
        """Target weights decided after the close of `view.row`; `[]` means hold."""
        ...


class SeriesSleeve:
    """A sleeve that is a precomputed daily return series rather than a book of positions.

    `dates` are `YYYY-MM-DD` strings, strictly increasing, and `daily[i]` is the return
    the model attributes to session `dates[i]`: for an intraday sleeve it is realised at
    the close of that session, for an overnight sleeve at the next open. Either way it is
    not known at the open of `dates[i]`, which is when the backtester's row for that date
    starts. `daily_return(date)` therefore answers "what was dated `date`", not "what is
    booked on the bar row of `date`". The backtester detects this class by its
    `shift_to_next_row` attribute and books each value on the first bar row dated after
    it, so a decision at row `r` sees only values realised by the open of `r`. The series
    carries its own costs; nothing is charged on top.
    """

    hold = 1
    exempt_from_edge_gate = True

    def __init__(self, name: str, horizon: Horizon, dates: np.ndarray, daily: np.ndarray) -> None:
        dates_list = [str(d) for d in np.asarray(dates).ravel()]
        values = np.asarray(daily, float).ravel()
        if len(dates_list) != len(values):
            raise ValueError(
                f"dates and daily must have the same length: {len(dates_list)} != {len(values)}"
            )
        if not np.isfinite(values).all():
            raise ValueError("daily returns must be finite")
        if any(a >= b for a, b in pairwise(dates_list)):
            raise ValueError("dates must be strictly increasing")
        self.name = name
        self.horizon = horizon
        self.dates: tuple[str, ...] = tuple(dates_list)  # the series' own dates, sorted
        self._by_date = dict(zip(dates_list, (float(v) for v in values), strict=True))

    def targets(self, view: SleeveView) -> list[Target]:
        """A series sleeve holds no positions."""
        return []

    def covers(self, date: str) -> bool:
        """True when the series has a value on `date`."""
        return str(date) in self._by_date

    def daily_return(self, date: str) -> float:
        """The series value dated `date` (not the value booked on the row of `date`), or
        0.0 when the series does not cover it."""
        return self._by_date.get(str(date), 0.0)

    def shift_to_next_row(self, dates: np.ndarray) -> np.ndarray:
        """The series as returns booked on the bar rows `dates` (sorted `YYYY-MM-DD`).

        The value dated `d` lands on the first row whose date is later than `d`, the
        first open-to-open interval that ends after the value was realised. Values with
        no such row (dated on or after the last bar row) are dropped, and so are values
        dated before `dates[0]`, which land on row 0: row 0 has no interval (its return
        is 0 by the backtester's convention) and those returns predate the window. Values
        that land on the same row (dates missing from the bars) are compounded. Rows that
        receive nothing are NaN, so the first finite row is where evidence starts.
        """
        rows = np.asarray(dates).astype(str)
        out = np.full(len(rows), np.nan)
        for date, value in self._by_date.items():
            row = int(np.searchsorted(rows, date, side="right"))
            if 0 < row < len(rows):
                out[row] = value if np.isnan(out[row]) else (1 + out[row]) * (1 + value) - 1
        return out


def round_trip_cost_bps(half_spread_bps_estimate: float, price: float) -> float:
    """Entry plus exit cost in bp: two times (half-spread with half-cent floor + slippage).

    `price` must be the traded (unadjusted) price, `hft.ml.prices.traded_price`, so the
    half-cent floor matches `hft.ideas.harness.per_row_costs`. A split-adjusted price of a
    name that later split overstates the floor (pessimistic).
    """
    return 2 * (half_spread_bps(half_spread_bps_estimate, price) + SLIPPAGE_BPS)


def edge_gate(
    targets: list[Target],
    prices: dict[str, float],
    half_spreads: dict[str, float],
    k: float = 2.0,
) -> list[Target]:
    """Keep targets whose `expected_edge_bps >= k * round_trip_cost_bps`.

    `prices` are traded prices (the backtester passes each close times its session's
    adjustment factor). A target with no price or no half-spread estimate cannot be
    costed and is dropped.
    """
    kept: list[Target] = []
    for target in targets:
        price, spread = prices.get(target.symbol), half_spreads.get(target.symbol)
        if price is None or spread is None or not price > 0:
            continue
        if target.expected_edge_bps >= k * round_trip_cost_bps(spread, price):
            kept.append(target)
    return kept
