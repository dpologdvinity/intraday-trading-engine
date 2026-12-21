"""Sleeve interface for the portfolio core.

A sleeve is one strategy module. At each decision row it sees the daily bars up to and
including that row (`SleeveView`) and returns target weights (`Target`). The decision is
made after the close of `row` and executes at the open of `row + 1`; the backtester owns
that timing, so a sleeve never touches future bars: `SleeveView` only exposes slices
`[: row + 1]`.

`edge_gate` drops targets whose claimed edge does not clear a multiple of the round-trip
cost, using the shared cost model (`hft.ml.fills`): the estimated half-spread with its
half-cent floor plus slippage, paid on entry and exit.
"""

from dataclasses import dataclass
from enum import StrEnum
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


def round_trip_cost_bps(half_spread_bps_estimate: float, price: float) -> float:
    """Entry plus exit cost in bp: two times (half-spread with half-cent floor + slippage).

    `price` is a split-adjusted bar price, so for names that later split the half-cent
    floor is overstated (see `hft.ideas.harness.per_row_costs`); the bias is pessimistic.
    """
    return 2 * (half_spread_bps(half_spread_bps_estimate, price) + SLIPPAGE_BPS)


def edge_gate(
    targets: list[Target],
    prices: dict[str, float],
    half_spreads: dict[str, float],
    k: float = 2.0,
) -> list[Target]:
    """Keep targets whose `expected_edge_bps >= k * round_trip_cost_bps`.

    A target with no price or no half-spread estimate cannot be costed and is dropped.
    """
    kept: list[Target] = []
    for target in targets:
        price, spread = prices.get(target.symbol), half_spreads.get(target.symbol)
        if price is None or spread is None or not price > 0:
            continue
        if target.expected_edge_bps >= k * round_trip_cost_bps(spread, price):
            kept.append(target)
    return kept
