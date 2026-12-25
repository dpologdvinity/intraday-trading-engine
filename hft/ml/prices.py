"""Traded prices: the unadjusted price behind each split- and dividend-adjusted bar.

The daily bars used for research are downloaded adjusted (`adjustment=all`), so the
early prices of names that later split sit far below the prices actually traded. A
half-cent tick is a different number of basis points at $0.78 than at $32, so the cost
floor must be computed on the traded price. `hft.ml.download --raw-daily` stores the
unadjusted bars in `1DayRaw/`; this module turns them into a factor per session:

    factor = raw close / adjusted close,    traded price = adjusted price * factor

An open and a close of the same session share one factor, because split and dividend
adjustments are applied per session, not per bar field.

The factor is only valid for prices on the same adjustment basis as the close it was
divided by. The minute bars do NOT share the daily bars' basis: `1Min` was downloaded
once (2026-10-08) and never re-adjusted, while `1Day` is re-adjusted on every refresh,
so after a later split or dividend the two disagree (SNDK's minute closes sit about 8x
its daily closes after the 2026-11-20 split, PDBC's about 1.6x). Daily prices therefore
use `session_factors` (the `(D, S)` daily-basis factors, e.g. RL Track B's daily opens),
and minute prices use `minute_session_factors`, which divides the raw daily close by the
minute series' own last close of the session. `basis_mismatch` measures how far a
symbol's minute and daily closes disagree; a warning is logged above `BASIS_TOLERANCE`.
"""

import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .download import read_bars
from .features import MINUTES, MinuteData, _aligned, _day

# Median |minute close / daily close - 1| above which a symbol's minute bars are reported
# as being on a different adjustment basis than its daily bars (0.5%).
BASIS_TOLERANCE = 0.005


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
        raw = _closes_on(root, "1DayRaw", name, index, until_year)
        factors[:, col], known = _ratio_filled(raw, adjusted[:, col])
        fallback[name] = int((np.isfinite(adjusted[:, col]) & ~known).sum())
    return factors, fallback


def _closes_on(
    root: Path, timeframe: str, symbol: str, index: np.ndarray, until_year: int | None
) -> np.ndarray:
    """`(len(index),)` closes of `<root>/<timeframe>/<symbol>` on the sorted datetime64[D]
    sessions `index`, matched by New York session date (never by position); NaN where the
    symbol has no bar. Only year files up to `until_year` are opened (None: all)."""
    out = np.full(len(index), np.nan)
    table = read_bars(root, timeframe, symbol, until_year)
    if len(table):
        days = np.array([_day(t) for t in table.column("t").to_numpy()], "datetime64[D]")
        rows = np.searchsorted(index, days)
        hit = rows < len(index)
        hit[hit] = index[rows[hit]] == days[hit]
        out[rows[hit]] = table.column("c").to_numpy()[hit]
    return out


def _ratio_filled(raw: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`raw / basis` where both are finite and positive, else forward-filled from the
    nearest EARLIER known session (never a later one), 1.0 before the first; plus the
    boolean mask of sessions with their own factor."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = raw / basis
    known = np.isfinite(raw) & (raw > 0) & np.isfinite(basis) & (basis > 0)
    last = np.maximum.accumulate(np.where(known, np.arange(len(raw)), -1))
    return np.where(last >= 0, ratio[np.maximum(last, 0)], 1.0), known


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
    """`(D, S)` daily-basis factors on the calendar `dates`, for pipelines without `Bars`.

    The adjusted closes are read from `<root>/1Day` (year files up to `until_year`; None
    opens every year) and passed to
    `adjustment_factors`. Multiply an adjusted DAILY price of session `d` (a `1Day`
    open or close) by `factors[d, s]` to get the traded price; minute prices need
    `minute_session_factors`, because `1Min` is not on `1Day`'s basis. Without `1DayRaw` every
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


def minute_closes(minute: MinuteData) -> np.ndarray:
    """`(n,)` float64 price level of each minute session: the close of its last bar.

    Hand-built stores without `last_close` fall back to the open of the session's last
    valid minute (the nearest price to the close they carry). NaN for a session without
    any valid minute.
    """
    if minute.last_close is not None:
        return np.asarray(minute.last_close, dtype=float)
    valid = np.asarray(minute.valid, dtype=bool)
    out = np.full(len(valid), np.nan)
    any_bar = valid.any(axis=1)
    last = MINUTES - 1 - np.argmax(valid[:, ::-1], axis=1)
    out[any_bar] = np.asarray(minute.open, dtype=float)[any_bar, last[any_bar]]
    return out


def basis_mismatch(minute_close: np.ndarray, daily_close: np.ndarray) -> float:
    """Median of |minute close / daily close - 1| over sessions where both are finite and
    positive; NaN when there is no such session.

    Two series on the same adjustment basis differ only by the gap between the last
    minute bar and the official close (a few basis points); a different basis shows up as
    a constant ratio (8x for SNDK on real data, i.e. 7.0).
    """
    minute = np.asarray(minute_close, dtype=float)
    daily = np.asarray(daily_close, dtype=float)
    usable = np.isfinite(minute) & (minute > 0) & np.isfinite(daily) & (daily > 0)
    if not usable.any():
        return float("nan")
    return float(np.median(np.abs(minute[usable] / daily[usable] - 1.0)))


def minute_factor_fallbacks(
    root: Path, symbol: str, minute: MinuteData, *, until_year: int | None = None
) -> int:
    """Traded minute sessions of `symbol` with no usable `1DayRaw` factor.

    These are the sessions for which `minute_session_factors` borrows an earlier factor or
    keeps the minute price (factor 1.0); the count is the one its log line reports.
    """
    index = np.asarray(minute.dates).astype("datetime64[D]")
    close = minute_closes(minute)
    raw = _closes_on(root, "1DayRaw", symbol, index, until_year)
    _, known = _ratio_filled(raw, close)
    traded = np.isfinite(close) & (close > 0)
    return int((traded & ~known).sum())


def minute_session_factors(
    root: Path,
    symbol: str,
    minute: MinuteData,
    *,
    until_year: int | None = None,
    log: Callable[[str], None] | None = _stderr,
) -> np.ndarray:
    """`(n,)` float64 factors on the rows of `minute`: raw daily close over the minute
    series' own close of the session (`minute_closes`).

    Multiply a minute price of row `r` (e.g. the day's first open) by `factors[r]` to get
    the traded price. The factor is taken against the minute series itself because the
    minute bars are not on the daily bars' adjustment basis (module docstring); dividing
    by the daily adjusted close instead would price SNDK's minute bars 8x too high.
    Raw rows (`<root>/1DayRaw`, years up to `until_year`) are matched by session date. A
    session without a usable raw close or minute close borrows the nearest EARLIER
    session's factor and is 1.0 before the first one (a symbol without `1DayRaw` keeps its
    minute prices as they are).

    With a `log`, one line reports traded sessions that had to borrow a factor, and one
    warns when `basis_mismatch` of the minute closes against the `1Day` closes exceeds
    `BASIS_TOLERANCE` (call once per symbol, so each warning appears once per symbol).
    """
    index = np.asarray(minute.dates).astype("datetime64[D]")
    close = minute_closes(minute)
    raw = _closes_on(root, "1DayRaw", symbol, index, until_year)
    factors, known = _ratio_filled(raw, close)
    if log is not None:
        daily = _closes_on(root, "1Day", symbol, index, until_year)
        mismatch = basis_mismatch(close, daily)
        if mismatch > BASIS_TOLERANCE:
            log(
                f"cost floor: {symbol} minute bars are on a different adjustment basis than "
                f"1Day (median |minute close / daily close - 1| = {mismatch:.2%}); its "
                "minute-path factors are taken against the minute series itself"
            )
        traded = np.isfinite(close) & (close > 0)
        borrowed = int((traded & ~known).sum())
        if borrowed:
            log(
                f"cost floor: {symbol}: {borrowed} of {int(traded.sum())} minute sessions "
                "have no 1DayRaw factor and use an earlier factor or the minute price"
            )
    return factors
