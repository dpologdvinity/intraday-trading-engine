"""Net-of-cost return labels for the intraday and overnight sleeves.

Both sleeves trade daily bars on a common calendar, so a label is a `(D, S)` array
aligned with `Bars`, NaN wherever a needed price is missing.

Intraday: buy at the open of row d and sell at its close.
    gross = closes[d] / opens[d] - 1
    cost  = 2 * `per_row_costs(...)[d]`, so entry and exit both pay the row's open-based
    side cost (estimated half-spread raised to the half-cent floor, plus slippage).

Overnight: buy at the close of row d with a market-on-close order and sell at the open of
row d + 1 with a market-on-open order.
    gross = opens[d + 1] / closes[d] - 1, NaN on the last row
    cost  = entry side + exit side, each `SLIPPAGE_BPS + OVERNIGHT_FEE_PER_SHARE / price * 1e4`
    bp, with the entry priced at the traded `closes[d]` and the exit at the traded
    `opens[d + 1]`. Auction orders cross no spread, so `OVERNIGHT_HALF_SPREAD_BPS` is 0
    and the half-cent floor is not applied. This is the convention of
    `scripts/overnight_auction.py`.

Traded prices: the bars are split- and dividend-adjusted, so early prices of names that
later split are far below the prices actually traded, and a per-share fee or half-cent
floor measured against them is overstated in basis points. Every per-share cost here is
therefore taken at `hft.ml.prices.traded_price(price, bars.factors)`: a session's factor
prices its own open and close, and the overnight exit uses the NEXT session's factor
(a split between the two legs changes the share count, not the return). Gross returns
stay on adjusted prices, which are scale-free. Without factors (`bars.factors` None) the
adjusted price stands in, which overstates the cost (pessimistic).

`multiple` scales the whole round-trip cost (for the 2x and 3x stress tests).

Decision cost: a trade is chosen before its exit price exists, so the selection margin
uses `decision_cost`, which needs only prices known at entry. Intraday it equals
`round_trip_cost` (both legs are priced at the row's open). Overnight it prices both
auction legs at `closes[d]`, so the next open never influences which names are bought;
realised labels and returns keep `round_trip_cost`, with the exit at the actual open.
"""

from enum import StrEnum

import numpy as np

from hft.ideas.harness import per_row_costs
from hft.ideas.signals import Bars
from hft.ml.fills import SLIPPAGE_BPS
from hft.ml.prices import traded_price

OVERNIGHT_HALF_SPREAD_BPS: float = 0.0  # auction orders cross no spread
OVERNIGHT_FEE_PER_SHARE: float = 0.005  # dollars per share per side, as in overnight_auction.py


class SleeveHorizon(StrEnum):
    """Holding horizon of a sleeve."""

    INTRADAY = "intraday"
    OVERNIGHT = "overnight"


def _shift_up(values: np.ndarray, fill: float) -> np.ndarray:
    """Row d + 1 of `values` on row d; `fill` on the last row."""
    out = np.full(values.shape, fill)
    out[:-1] = values[1:]
    return out


def _next_open(bars: Bars) -> np.ndarray:
    """Open of the following row; NaN on the last row."""
    return _shift_up(bars.opens, np.nan)


def _traded_close(bars: Bars) -> np.ndarray:
    """Each row's close at the traded price (its own session's factor)."""
    return traded_price(bars.closes, bars.factors)


def _traded_next_open(bars: Bars) -> np.ndarray:
    """The following row's open at the traded price (the following session's factor)."""
    factors = None if bars.factors is None else _shift_up(bars.factors, np.nan)
    return traded_price(_next_open(bars), factors)


def gross_return(bars: Bars, horizon: SleeveHorizon) -> np.ndarray:
    """Return before costs, shape (D, S): open to close, or close to next open."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if horizon == SleeveHorizon.INTRADAY:
            return bars.closes / bars.opens - 1.0
        return _next_open(bars) / bars.closes - 1.0


def _overnight_side(price: np.ndarray) -> np.ndarray:
    """One auction side as a fraction: slippage plus the per-share fee at the traded `price`."""
    with np.errstate(divide="ignore", invalid="ignore"):
        fee_bp = OVERNIGHT_FEE_PER_SHARE / price * 1e4
    return (OVERNIGHT_HALF_SPREAD_BPS + SLIPPAGE_BPS + fee_bp) / 1e4


def round_trip_cost(
    bars: Bars,
    half_spreads: np.ndarray,
    horizon: SleeveHorizon,
    multiple: float = 1.0,
) -> np.ndarray:
    """Entry plus exit cost as a fraction of notional, shape (D, S).

    `half_spreads` (bp per symbol) only matter for the intraday horizon. Overnight is NaN
    where the entry close or the next open is NaN, which includes the last row.
    """
    if horizon == SleeveHorizon.INTRADAY:
        return per_row_costs(bars, half_spreads, multiple) * 2.0
    entry = _overnight_side(_traded_close(bars))
    exit_ = _overnight_side(_traded_next_open(bars))
    return (entry + exit_) * multiple


def net_label(
    bars: Bars,
    half_spreads: np.ndarray,
    horizon: SleeveHorizon,
    multiple: float = 1.0,
) -> np.ndarray:
    """Gross return minus round-trip cost; NaN where either is NaN."""
    return gross_return(bars, horizon) - round_trip_cost(bars, half_spreads, horizon, multiple)


def decision_cost(
    bars: Bars,
    half_spreads: np.ndarray,
    horizon: SleeveHorizon,
    multiple: float = 1.0,
) -> np.ndarray:
    """Round-trip cost estimated from prices known at entry, shape (D, S), as a fraction.

    Intraday: identical to `round_trip_cost` (the decision is made at the open of row d).
    Overnight: both legs priced at the traded `closes[d]` (row d's factor), NaN only where
    that close is NaN; the next open and the next session's factor (unknown at the close)
    are never read. Use for selection margins, not for labels.
    """
    if horizon == SleeveHorizon.INTRADAY:
        return round_trip_cost(bars, half_spreads, horizon, multiple)
    return 2.0 * _overnight_side(_traded_close(bars)) * multiple
