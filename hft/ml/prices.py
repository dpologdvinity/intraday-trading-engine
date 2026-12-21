"""Traded prices: the unadjusted price behind each split- and dividend-adjusted bar.

The daily bars used for research are downloaded adjusted (`adjustment=all`), so the
early prices of names that later split sit far below the prices actually traded. A
half-cent tick is a different number of basis points at $0.78 than at $32, so the cost
floor must be computed on the traded price. `hft.ml.download --raw-daily` stores the
unadjusted bars in `1DayRaw/`; this module turns them into a factor per session:

    factor = raw close / adjusted close,    traded price = adjusted price * factor

An open and a close of the same session share one factor, because split and dividend
adjustments are applied per session, not per bar field. Minute bars are downloaded with
the same adjustment, so a session's daily factor also turns its adjusted minute prices
into traded ones (`session_factors`, used by the minute pipelines).
"""

import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .download import read_bars
from .features import _aligned, _day


def _stderr(message: str) -> None:
    """Default log sink: stderr, so a JSON result on stdout stays parseable."""
    print(message, file=sys.stderr)


def adjustment_factors(
    root: Path,
    symbols: Sequence[str],
    dates: np.ndarray,
    adjusted_closes: np.ndarray,
    *,
    until_year: int | None,
) -> tuple[np.ndarray, dict[str, int]]:
    """`(D, S)` float64 factors (raw close over adjusted close) and a fallback count.

    `dates` are the `(D,)` 'YYYY-MM-DD' sessions of the caller's adjusted bars and
    `adjusted_closes` their `(D, S)` closes; the adjusted close comes from the caller
    so the factor always matches the bars that will be priced with it. Raw rows are
    matched to `dates` by New York session date, never by position: the raw series can
    have more or fewer rows (a symbol's raw history may include today's bar).

    A factor is computed where the raw and the adjusted close are both finite and
    positive. Any other session borrows the factor of the nearest EARLIER session that
    has one, never a later one, and is 1.0 when none precedes it (a symbol without a
    `1DayRaw` directory is 1.0 throughout, i.e. priced as adjusted). The returned dict
    counts those fallback sessions per symbol, but only sessions with a finite adjusted
    close: a session where the symbol has no bar (before its listing, a halt) is never
    traded or costed, so it is not a fallback. Only `<YEAR>.parquet` files up to
    `until_year` are opened.
    """
    index = np.asarray(dates).astype("datetime64[D]")
    names = list(symbols)
    adjusted = np.asarray(adjusted_closes, dtype=float)
    if adjusted.shape != (len(index), len(names)):
        raise ValueError(
            f"adjusted_closes must have shape {(len(index), len(names))}, got {adjusted.shape}"
        )
    factors = np.ones(adjusted.shape)
    fallback: dict[str, int] = {}
    for col, name in enumerate(names):
        raw = np.full(len(index), np.nan)
        table = read_bars(root, "1DayRaw", name, until_year)
        if len(table):
            days = np.array([_day(t) for t in table.column("t").to_numpy()], "datetime64[D]")
            rows = np.searchsorted(index, days)
            hit = rows < len(index)
            hit[hit] = index[rows[hit]] == days[hit]
            raw[rows[hit]] = table.column("c").to_numpy()[hit]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = raw / adjusted[:, col]
        known = (
            np.isfinite(raw) & (raw > 0) & np.isfinite(adjusted[:, col]) & (adjusted[:, col] > 0)
        )
        # Forward fill from earlier sessions only; 1.0 before the first known factor.
        last = np.maximum.accumulate(np.where(known, np.arange(len(index)), -1))
        filled = np.where(last >= 0, ratio[np.maximum(last, 0)], 1.0)
        factors[:, col] = filled
        fallback[name] = int((np.isfinite(adjusted[:, col]) & ~known).sum())
    return factors, fallback


def traded_price(adjusted: np.ndarray, factors: np.ndarray | None) -> np.ndarray:
    """Unadjusted price: `adjusted * factors`, or `adjusted` itself when `factors` is None.

    Works on `(D, S)` against `(D, S)`, or a `(S,)` price row against a `(S,)` factor row.
    """
    if factors is None:
        return adjusted
    return adjusted * factors


def session_factors(
    root: Path,
    symbols: Sequence[str],
    dates: np.ndarray,
    *,
    until_year: int | None = None,
    log: Callable[[str], None] | None = _stderr,
) -> np.ndarray:
    """`(D, S)` factors on the daily calendar `dates`, for pipelines without a `Bars`.

    The adjusted closes are read from `<root>/1Day` (year files up to `until_year`; None
    opens every year, as the minute pipelines already do) and passed to
    `adjustment_factors`. Multiply an adjusted price of session `d` (a daily open or a
    minute open) by `factors[d, s]` to get the traded price. Without `1DayRaw` every
    factor is 1.0, i.e. the old adjusted convention. When any traded session lacks a raw
    factor, one summary line goes to `log` (None: silent).
    """
    index = np.asarray(dates).astype("datetime64[D]")
    names = list(symbols)
    closes = np.full((len(index), len(names)), np.nan)
    for col, name in enumerate(names):
        closes[:, col] = _aligned(root, name, index, until_year)[3]
    factors, fallback = adjustment_factors(
        root, names, index.astype(str), closes, until_year=until_year
    )
    missing = {name: count for name, count in fallback.items() if count}
    if missing and log is not None:
        traded = int(np.isfinite(closes).sum())
        listed = ", ".join(f"{name} {count}" for name, count in sorted(missing.items()))
        log(
            f"cost floor: {sum(missing.values())} of {traded} symbol-sessions have no "
            f"1DayRaw factor and use an earlier factor or the adjusted price ({listed})"
        )
    return factors
