"""Shared synthetic 4:1 split for the traded-price cost tests (issue #21).

Adjusted prices are 25.0 on every session. Before the split the traded (raw) price was
100.0, so the adjustment factor is 4.0; from the split session on, raw equals adjusted
and the factor is 1.0. A half cent is therefore 0.5 bp of the traded price before the
split and 2.0 bp after it, while the adjusted price alone would say 2.0 bp throughout.
"""

import numpy as np

from hft.ideas.signals import Bars

ADJUSTED = 25.0  # adjusted open and close on every session
SPLIT_FACTOR = 4.0  # raw / adjusted before the split
HALF_CENT = 0.005  # dollars


def floor_bp(traded: float) -> float:
    """Half a cent at `traded` dollars, in basis points."""
    return HALF_CENT / traded * 1e4


def business_days(start: str, rows: int) -> np.ndarray:
    """`rows` consecutive business days from `start` as `YYYY-MM-DD` strings."""
    first = np.datetime64(start)
    days = np.arange(first, first + np.timedelta64(rows * 2 + 7, "D"))
    return days[np.is_busday(days)][:rows].astype(str)


def split_factors(dates: np.ndarray, symbols: int, split_date: str) -> np.ndarray:
    """`(D, symbols)` factors: SPLIT_FACTOR on sessions before `split_date`, 1.0 from it."""
    before = np.asarray(dates).astype(str) < split_date
    return np.where(before, SPLIT_FACTOR, 1.0)[:, None].repeat(symbols, axis=1)


def split_bars(
    rows: int = 8, split_row: int = 4, symbols: int = 1, start: str = "2016-03-01"
) -> Bars:
    """Flat adjusted bars (opens and closes 25.0) whose factors drop from 4 to 1 at
    `split_row`; symbols are named S0, S1, ..."""
    dates = business_days(start, rows)
    prices = np.full((rows, symbols), ADJUSTED)
    return Bars(
        dates=dates,
        opens=prices.copy(),
        highs=prices.copy(),
        lows=prices.copy(),
        closes=prices.copy(),
        volumes=np.ones_like(prices),
        symbols=tuple(f"S{i}" for i in range(symbols)),
        factors=split_factors(dates, symbols, dates[split_row]),
    )
