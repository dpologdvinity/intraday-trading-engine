"""Tiingo 2009-2015 + SIP 2016-2022 stitched daily panel for the family-J accruals test.

Implements Task 4 of docs/plans/2026-12-31-accruals-extended-panel.md (pre-registration
docs/specs/2026-12-31-accruals-extended-panel-preregistration.md). Reuses the family-I
layout and helpers of `hft.ml.long_history` (`Series`, `Stitched`, `overlap_check`,
`write_symbol`, `calendar_rows`, `session_dates`); only the price source before 2016 differs.

* Tiingo parquet files (`hft.ml.tiingo.PRICE_SCHEMA`) carry raw (`open`..`volume`) and
  split- and dividend-adjusted (`adjOpen`..`adjVolume`) fields per date. `read_tiingo`
  filters on the date column at load, so no research path ever sees a row after
  `DEV_END` (the files run to 2026).
* Adjusted fields (times the seam ratio) become the `1Day` rows before 2016 and feed
  returns; raw fields become the `1DayRaw` rows and are the traded prices behind the
  half-cent floor and the sub-$1 mask (`load_bars` turns them into `Bars.factors`).
* A symbol with SIP bars must pass `overlap_check` of the Tiingo adjusted closes against the
  SIP closes on `OVERLAP_J`; the stitch multiplies the Tiingo adjusted prices by
  `seam_ratio`, the median SIP/Tiingo close ratio of the first `SEAM_SESSIONS` overlapping
  sessions (the ratio at the 2015/2016 seam).
* The pass rule is the pre-registered one (`overlap_passes`): the ratio within 1% on at
  least 95% of at least 100 overlapping sessions. `overlap_check` additionally fails a
  series with more than three one-day ratio jumps (tuned on family I's 470-session window);
  on the 1,762-session window one-day bad prints alone exceed it for same-company series
  (BAC, CVX, NKE: 99.8% of sessions within 1%), so that limit is recorded, not applied.
* As pre-registered, Tiingo supplies 2009-2015 only: a symbol without SIP bars has no bars
  after 2015.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .long_history import (
    MIN_OVERLAP,
    OVERLAP_SHARE,
    OVERLAP_TOLERANCE,
    SIP_START,
    OverlapResult,
    Series,
    Stitched,
)

TIINGO_FIRST = "2009-01-01"  # 2009 is warmup (momentum lookback); no fold uses it
TIINGO_LAST = "2015-12-31"
DEV_END = "2022-12-30"  # last development session; nothing later is ever read
OVERLAP_J = ("2016-01-04", DEV_END)
SEAM_SESSIONS = 20
SEAM_MAJORITY = 0.5  # share of seam sessions within 1% of the seam ratio needed
# Single-row junk histories found by the Tiingo download (PR #77): treated as missing.
SUSPECT_HISTORIES = frozenset(
    {"EQR", "AMBC", "PSKY", "IAC", "SBEV", "SLE", "BBBY", "KLG", "PEAK", "WRK"}
)
RAW_FIELDS = ("open", "high", "low", "close", "volume")
ADJ_FIELDS = ("adjOpen", "adjHigh", "adjLow", "adjClose", "adjVolume")


def _empty() -> Series:
    return Series(np.empty(0, "U10"), *(np.empty(0) for _ in range(5)))


def read_tiingo(path: Path, first: str, last: str) -> tuple[Series, Series]:
    """`(adjusted, raw)` series of one Tiingo file for `first <= date <= last`.

    Rows whose raw or adjusted open, high, low or close is missing or not positive are
    dropped. Raises ValueError when `last` is after `DEV_END` (reserved years)."""
    if last > DEV_END:
        raise ValueError(f"development rows only: {last} is after {DEV_END}")
    table = pq.read_table(
        path,
        columns=["date", *RAW_FIELDS, *ADJ_FIELDS],
        filters=[
            ("date", ">=", date.fromisoformat(first)),
            ("date", "<=", date.fromisoformat(last)),
        ],
    )
    if table.num_rows == 0:
        return _empty(), _empty()
    days = np.array([d.isoformat() for d in table.column("date").to_pylist()], dtype="U10")
    raw = [table.column(c).to_numpy(zero_copy_only=False).astype(float) for c in RAW_FIELDS]
    adj = [table.column(c).to_numpy(zero_copy_only=False).astype(float) for c in ADJ_FIELDS]
    prices = np.vstack(raw[:4] + adj[:4])
    with np.errstate(invalid="ignore"):
        keep = np.all(np.isfinite(prices) & (prices > 0), axis=0)
    order = np.argsort(days[keep], kind="stable")
    pick = np.flatnonzero(keep)[order]
    return (
        Series(days[pick], *(a[pick] for a in adj)),
        Series(days[pick], *(a[pick] for a in raw)),
    )


def seam_check(
    tiingo: Series, sip: Series, *, sessions: int = SEAM_SESSIONS, window=OVERLAP_J
) -> tuple[float, float]:
    """`(ratio, share)`: the median SIP/Tiingo close ratio over the first `sessions` common
    sessions of `window` and the share of those sessions within 1% of it ((NaN, 0.0) when
    there is none). The seam is established when `share > SEAM_MAJORITY`: a median stands
    when fewer than half of its inputs are outliers (APTV's first SIP sessions of 2016 sit
    3.6 times the later level, so its median is not the seam ratio)."""
    k, s = tiingo.window(*window), sip.window(*window)
    _, ki, si = np.intersect1d(k.dates, s.dates, return_indices=True)
    kc, sc = k.c[ki], s.c[si]
    good = np.isfinite(kc) & np.isfinite(sc) & (kc > 0) & (sc > 0)
    ratio = (sc[good] / kc[good])[:sessions]
    if not len(ratio):
        return float("nan"), 0.0
    middle = float(np.median(ratio))
    return middle, float(np.mean(np.abs(ratio / middle - 1.0) <= OVERLAP_TOLERANCE))


def seam_ratio(
    tiingo: Series, sip: Series, *, sessions: int = SEAM_SESSIONS, window=OVERLAP_J
) -> float:
    """The median of `seam_check` (NaN when there is no common session)."""
    return seam_check(tiingo, sip, sessions=sessions, window=window)[0]


def overlap_passes(result: OverlapResult) -> bool:
    """The pre-registered overlap rule: at least `MIN_OVERLAP` common sessions and the
    (aligned) ratio within 1% of its level on at least `OVERLAP_SHARE` of them; the
    family-I step-count limit is not part of it (see the module docstring)."""
    return bool(result.sessions >= MIN_OVERLAP and result.share_within >= OVERLAP_SHARE)


def on_sessions(series: Series, sessions: np.ndarray) -> Series:
    """Rows of `series` whose date is one of `sessions` (stray non-session rows dropped)."""
    keep = np.isin(series.dates, sessions)
    return Series(*(np.asarray(a)[keep] for a in series))


def stitch_tiingo(
    adjusted: Series | None,
    raw: Series | None,
    sip: Series | None,
    sip_raw: Series | None,
    scale: float,
) -> Stitched:
    """Tiingo rows through `TIINGO_LAST` (adjusted o/h/l/c times `scale`, adjusted volume;
    raw rows unscaled), then the SIP adjusted and raw rows from `SIP_START` through 2022.

    `adjusted` and `raw` must share dates (`read_tiingo`). A SIP session missing from
    `sip_raw` gets a NaN raw row (its factor is borrowed downstream, as in family I)."""
    parts_adj: list[Series] = []
    parts_raw: list[Series] = []
    sources: dict[str, list[str]] = {}
    if adjusted is not None and raw is not None and len(adjusted.dates):
        a = adjusted.window("0000-00-00", TIINGO_LAST)
        r = raw.window("0000-00-00", TIINGO_LAST)
        if not np.array_equal(a.dates, r.dates):
            raise ValueError("Tiingo adjusted and raw rows must share dates")
        if len(a.dates):
            parts_adj.append(Series(a.dates, *(x * scale for x in (a.o, a.h, a.low, a.c)), a.v))
            parts_raw.append(r)
            sources["tiingo"] = [str(a.dates[0]), str(a.dates[-1])]
    if sip is not None and len(sip.dates):
        s = sip.window(SIP_START, DEV_END)
        if len(s.dates):
            parts_adj.append(s)
            cube = np.full((5, len(s.dates)), np.nan)
            if sip_raw is not None and len(sip_raw.dates):
                w = sip_raw.window(SIP_START, DEV_END)
                _, si, ri = np.intersect1d(s.dates, w.dates, return_indices=True)
                for j, arr in enumerate((w.o, w.h, w.low, w.c, w.v)):
                    cube[j, si] = arr[ri]
            parts_raw.append(Series(s.dates, *cube))
            sources["sip"] = [str(s.dates[0]), str(s.dates[-1])]

    def join(parts: list[Series]) -> Series:
        if not parts:
            return _empty()
        return Series(*(np.concatenate(cols) for cols in zip(*(tuple(p) for p in parts))))

    return Stitched(join(parts_adj), join(parts_raw), scale, sources)
