"""Long-history, survivorship-reduced daily panel 2000-2022 (family I).

Implements the data side of docs/specs/2026-12-31-extended-history-preregistration.md:
free Kaggle daily bars for 2000-2015 stitched to the `data/ml-broad` SIP bars from 2016,
with point-in-time S&P 500 membership from yearly SPY holdings snapshots (2000-2015) and the
Wikipedia-derived `membership.json` (2016-2022).

Sources (both CC0, downloaded with the Kaggle CLI, never committed):

* `borismarjanovic/price-volume-data-for-all-us-stocks-etfs`: one `Data/Stocks/<ticker>.us.txt`
  per stock (`Date,Open,High,Low,Close,Volume,OpenInt`) through 2017-11-10. The tickers are
  the 2017 tickers (lower case, class shares with `-`: `brk-b`). Checked on AAPL, T and XOM:
  the prices are split- AND dividend-adjusted as of the file date (AAPL 2016-01-04 closes at
  101.44 against a traded 105.35), so 2000-2015 returns are total returns like the SIP
  `1Day` bars (`adjustment=all`); the pre-registration assumed price returns. Almost no
  stock delisted before 2017 is in the dataset (110 of 7,163 files end before 2017-11), so
  the panel recovers the delisted-before-2016 members only where some file survives.
* `devaangbarthwal/s-and-p-500-holdings-and-weights-spy-2000-2024`: `<year>.csv` with
  `Company,Weight,Ticker` (the September 30 SPY holdings). The `Ticker` column is the
  company's CURRENT or SUCCESSOR ticker (Bear Stearns -> JPM, WorldCom -> VZ, EMC -> DELL,
  Enron -> DELISTED), so several companies of one year can share a ticker.

Stitching (`stitch`): for each symbol the Kaggle rows through 2015-12-31 and the SIP rows
from 2016-01-04. The overlap 2016-01-04..2017-11-10 only CHECKS the two sources
(`overlap_check`): both series are split- and dividend-adjusted, so their close ratio is a
constant (the adjustments after 2017-11-10); the constant is the median ratio, and the check
passes when the ratio stays within 1% of it on at least 95% of at least 100 overlapping
sessions; up to three one-day steps (spin-offs, special dividends the two sources adjust
differently) are aligned like splits (see `overlap_check`). The Kaggle prices are
multiplied by the seam ratio so the stitched adjusted series is continuous across the seam. The `1DayRaw` rows before 2016 hold the unscaled Kaggle
prices: the "traded" price behind the half-cent floor is the (split-adjusted) Kaggle close,
as pre-registered, i.e. the factor raw / adjusted is 1 / scale before 2016 (1.0 for a
symbol without SIP bars). A symbol in `data/ml-broad` is matched to the Kaggle file of the
same ticker when that file passes the check, else to the single best-matching Kaggle file
(a ticker change such as BALL <- bll is found by the price series itself); a symbol whose
same-ticker file fails and that matches no other file is an overlap failure and is
excluded. A symbol without SIP bars uses the same-ticker Kaggle file through 2015 only.

Membership (`membership_intervals`): a ticker is a member for the whole calendar year of
each 2000-2015 snapshot that lists it (changes inside a year are up to 12 months late), and
from 2016 on as in `membership.json`. A snapshot row whose company name does not resemble
any name the same ticker carries in its latest snapshot up to 2017 (`same_company`) is a
successor mapping (the bars under that ticker belong to the acquirer) and does not make the
ticker a member that year unless another row of that year does (`snapshot_membership`).
"""

import csv
import difflib
import json
import re
import shutil
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .download import RAW_TIMEFRAME_DIR, SCHEMA, read_bars
from .membership import Interval

NEW_YORK = ZoneInfo("America/New_York")
PRICES_DATASET = "borismarjanovic/price-volume-data-for-all-us-stocks-etfs"
HOLDINGS_DATASET = "devaangbarthwal/s-and-p-500-holdings-and-weights-spy-2000-2024"
KAGGLE_END = "2015-12-31"  # last Kaggle session used for returns
SIP_START = "2016-01-04"  # first SIP session used
SWITCH = "2016-01-01"  # membership: snapshots before, membership.json from here
OVERLAP = ("2016-01-04", "2017-11-10")  # check window: both sources have bars
OVERLAP_TOLERANCE = 0.01  # |ratio / median ratio - 1| at most this ...
OVERLAP_SHARE = 0.95  # ... on at least this share of overlapping sessions ...
MIN_OVERLAP = 100  # ... of at least this many sessions
MAX_STEPS = 3  # one-day ratio steps (corporate actions) the alignment may cut at
MIN_SEGMENT = 5  # sessions a segment needs to be aligned on its own level
SNAPSHOT_YEARS = tuple(range(2000, 2016))
ANCHOR_YEARS = (2016, 2017)  # snapshot names near the Kaggle file date (names only)
DEV_LAST_YEAR = 2022  # nothing later is ever written into the long root
NON_TICKERS = frozenset({"DELISTED", "PRIVATE", ""})
SESSION_SHARE = 0.5  # a Kaggle date is a session when this share of the local median trades
_STOP = frozenset(
    [
        "inc",
        "co",
        "corp",
        "corporation",
        "company",
        "cos",
        "the",
        "ltd",
        "plc",
        "group",
        "holdings",
        "holding",
        "class",
        "a",
        "b",
        "new",
        "de",
        "llc",
        "lp",
        "n",
        "v",
        "sa",
        "nv",
        "ag",
        "of",
        "and",
        "international",
        "intl",
    ]
)


# Kaggle files ---------------------------------------------------------------------------


def kaggle_ticker(symbol: str) -> str:
    """The Kaggle file stem of `symbol`: `BRK.B` -> `brk-b` (files are `<stem>.us.txt`)."""
    return symbol.strip().lower().replace(".", "-")


@dataclass(frozen=True)
class Series:
    """One symbol's daily bars: ISO dates (sorted, unique) and float64 o, h, l, c, v."""

    dates: np.ndarray
    o: np.ndarray
    h: np.ndarray
    low: np.ndarray
    c: np.ndarray
    v: np.ndarray

    def window(self, first: str, last: str) -> "Series":
        """Rows with `first <= date <= last`."""
        keep = (self.dates >= first) & (self.dates <= last)
        return Series(*(np.asarray(a)[keep] for a in self))

    def __iter__(self):
        return iter((self.dates, self.o, self.h, self.low, self.c, self.v))


def read_kaggle(path: Path) -> Series:
    """Parse one Kaggle `Date,Open,High,Low,Close,Volume,OpenInt` file.

    Rows with a non-positive or unparsable price are dropped, duplicate dates keep the
    first row. An empty file gives an empty series.
    """
    rows: dict[str, tuple[float, ...]] = {}
    with open(path, newline="") as handle:
        for record in csv.reader(handle):
            if not record or record[0] == "Date" or len(record) < 6:
                continue
            try:
                values = tuple(float(x) for x in record[1:6])
            except ValueError:
                continue
            if min(values[:4]) <= 0 or record[0] in rows:
                continue
            rows[record[0]] = values
    dates = np.array(sorted(rows), dtype="U10")
    cube = np.array([rows[d] for d in dates], float).reshape(len(dates), 5)
    return Series(dates, *(cube[:, k] for k in range(5)))


def series_from_table(table: pa.Table) -> Series:
    """A `Series` from a `hft.ml.download.SCHEMA` table (New York session dates)."""
    days = [
        datetime.fromtimestamp(t / 1e9, NEW_YORK).date().isoformat()
        for t in table.column("t").to_numpy()
    ]
    cols = [table.column(k).to_numpy().astype(float) for k in "ohlcv"]
    return Series(np.array(days, dtype="U10"), *cols)


# Overlap check and stitching ------------------------------------------------------------


@dataclass(frozen=True)
class OverlapResult:
    """Outcome of comparing a Kaggle and a SIP close series on their common sessions."""

    sessions: int
    share_within: float
    scale: float  # SIP / Kaggle close ratio at the seam; multiplies the Kaggle prices
    passed: bool
    steps: int = 0  # one-day level changes aligned (corporate actions)


def overlap_check(
    kaggle: Series,
    sip: Series,
    *,
    window: tuple[str, str] = OVERLAP,
    tolerance: float = OVERLAP_TOLERANCE,
    share: float = OVERLAP_SHARE,
    min_sessions: int = MIN_OVERLAP,
    max_steps: int = MAX_STEPS,
) -> OverlapResult:
    """Compare closes on the common sessions inside `window`.

    Both series are adjusted for splits and dividends, so `sip / kaggle` is a constant
    when they describe the same company, except for one-day steps where the two sources
    treat a corporate action differently (spin-offs such as DHR/Fortive 2016-07-05 or
    YUM/Yum China 2016-11-01, special dividends, mergers). The split alignment therefore
    cuts the ratio at every day-over-day change larger than `tolerance` (at most
    `max_steps` of them; more means the series do not describe one company) and divides
    each segment of at least `MIN_SEGMENT` sessions by its own median; a shorter segment
    (a one-day bad print) keeps the previous segment's level, so it counts as outside.
    Passes when at least `min_sessions` sessions are shared and the aligned ratio is
    within `tolerance` of 1 on at least `share` of them. `scale` is the median of the
    first long segment: the ratio at the 2015/2016 seam, which stitches the Kaggle prices.
    """
    k, s = kaggle.window(*window), sip.window(*window)
    _, ki, si = np.intersect1d(k.dates, s.dates, return_indices=True)
    kc, sc = k.c[ki], s.c[si]
    good = np.isfinite(kc) & np.isfinite(sc) & (kc > 0) & (sc > 0)
    if good.sum() == 0:
        return OverlapResult(0, 0.0, float("nan"), False)
    ratio = sc[good] / kc[good]
    n = len(ratio)
    jumps = np.flatnonzero(np.abs(np.diff(np.log(ratio))) > np.log1p(tolerance)) + 1
    if len(jumps) > max_steps:
        level = np.full(n, np.median(ratio))
        scale = float(level[0])
    else:
        level = np.empty(n)
        bounds = [0, *jumps.tolist(), n]
        previous = None
        for a, b in pairwise(bounds):
            if b - a >= MIN_SEGMENT or previous is None:
                previous = float(np.median(ratio[a:b]))
            level[a:b] = previous
        long_first = next((a for a, b in pairwise(bounds) if b - a >= MIN_SEGMENT), 0)
        scale = float(level[long_first])
    within = float(np.mean(np.abs(ratio / level - 1.0) <= tolerance))
    passed = bool(n >= min_sessions and within >= share and len(jumps) <= max_steps)
    return OverlapResult(n, within, scale, passed, len(jumps))


@dataclass(frozen=True)
class Stitched:
    """Adjusted and raw rows of one stitched symbol (same dates)."""

    adjusted: Series
    raw: Series
    scale: float
    sources: dict = field(default_factory=dict)


def stitch(
    kaggle: Series | None, sip: Series | None, sip_raw: Series | None, scale: float
) -> Stitched:
    """Kaggle rows through `KAGGLE_END` (adjusted = Kaggle x `scale`, raw = Kaggle), then
    the SIP adjusted and raw rows from `SIP_START` through 2022.

    `sip_raw` must have the same dates as `sip` (the SIP 1Day and 1DayRaw series); a SIP
    session missing from `sip_raw` gets a NaN raw row (its factor is borrowed downstream).
    """
    parts_adj, parts_raw = [], []
    sources = {}
    if kaggle is not None and len(kaggle.dates):
        k = kaggle.window("0000-00-00", KAGGLE_END)
        if len(k.dates):
            prices = [a * scale for a in (k.o, k.h, k.low, k.c)]
            parts_adj.append(Series(k.dates, *prices, k.v))
            parts_raw.append(k)
            sources["kaggle"] = [str(k.dates[0]), str(k.dates[-1])]
    if sip is not None and len(sip.dates):
        s = sip.window(SIP_START, f"{DEV_LAST_YEAR}-12-31")
        if len(s.dates):
            parts_adj.append(s)
            raw = sip_raw.window(SIP_START, f"{DEV_LAST_YEAR}-12-31") if sip_raw else None
            cube = np.full((5, len(s.dates)), np.nan)
            if raw is not None and len(raw.dates):
                _, si, ri = np.intersect1d(s.dates, raw.dates, return_indices=True)
                for j, arr in enumerate((raw.o, raw.h, raw.low, raw.c, raw.v)):
                    cube[j, si] = arr[ri]
            parts_raw.append(Series(s.dates, *cube))
            sources["sip"] = [str(s.dates[0]), str(s.dates[-1])]

    def join(parts: list[Series]) -> Series:
        if not parts:
            return Series(np.empty(0, "U10"), *(np.empty(0) for _ in range(5)))
        return Series(*(np.concatenate(cols) for cols in zip(*(tuple(p) for p in parts))))

    return Stitched(join(parts_adj), join(parts_raw), scale, sources)


def _day_ns(day: str) -> int:
    """Nanoseconds of New York midnight on ISO `day` (the `t` convention of `1Day`)."""
    moment = datetime.fromisoformat(day).replace(tzinfo=NEW_YORK)
    return int(moment.timestamp()) * 1_000_000_000


def _table(series: Series) -> pa.Table:
    """A `SCHEMA` table of `series` (vw = NaN and n = 0: not in the Kaggle files)."""
    n = len(series.dates)
    return pa.table(
        {
            "t": pa.array([_day_ns(str(d)) for d in series.dates], pa.int64()),
            "o": pa.array(series.o, pa.float64()),
            "h": pa.array(series.h, pa.float64()),
            "l": pa.array(series.low, pa.float64()),
            "c": pa.array(series.c, pa.float64()),
            "v": pa.array(series.v, pa.float64()),
            "vw": pa.array(np.full(n, np.nan), pa.float64()),
            "n": pa.array(np.zeros(n, np.int64), pa.int64()),
        },
        schema=SCHEMA,
    )


def write_symbol(root: Path, symbol: str, stitched: Stitched, sip_root: Path | None) -> None:
    """Write `<root>/1Day/<symbol>/<YEAR>.parquet` and the `1DayRaw` twin.

    Kaggle years are written from the stitched rows; SIP years 2016-2022 are copied
    byte-for-byte from `sip_root` (never a later year), so the long root holds no
    reserved row.
    """
    for folder in ("1Day", RAW_TIMEFRAME_DIR):
        target = Path(root) / folder / symbol
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
    for folder, series in (("1Day", stitched.adjusted), (RAW_TIMEFRAME_DIR, stitched.raw)):
        if not len(series.dates):
            continue
        years = np.array([int(d[:4]) for d in series.dates])
        for year in sorted(set(years.tolist())):
            if year >= int(SIP_START[:4]):
                continue
            keep = years == year
            part = Series(*(np.asarray(a)[keep] for a in series))
            pq.write_table(_table(part), Path(root) / folder / symbol / f"{year}.parquet")
    if sip_root is not None and "sip" in stitched.sources:
        for folder in ("1Day", RAW_TIMEFRAME_DIR):
            for year in range(int(SIP_START[:4]), DEV_LAST_YEAR + 1):
                source = Path(sip_root) / folder / symbol / f"{year}.parquet"
                if source.exists():
                    shutil.copy2(source, Path(root) / folder / symbol / f"{year}.parquet")


def read_sip(root: Path, symbol: str) -> tuple[Series | None, Series | None]:
    """The SIP adjusted and raw series of `symbol` through 2022 (None when absent)."""
    out = []
    for folder in ("1Day", RAW_TIMEFRAME_DIR):
        if not (Path(root) / folder / symbol).is_dir():
            out.append(None)
            continue
        table = read_bars(root, folder, symbol, DEV_LAST_YEAR)
        out.append(series_from_table(table) if len(table) else None)
    return out[0], out[1]


# Matching -------------------------------------------------------------------------------


def overlap_matrix(
    files: Mapping[str, Series], sessions: np.ndarray
) -> tuple[list[str], np.ndarray]:
    """(stems, (F, len(sessions)) closes of every Kaggle file on `sessions`, NaN elsewhere)."""
    stems = sorted(files)
    out = np.full((len(stems), len(sessions)), np.nan)
    for row, stem in enumerate(stems):
        series = files[stem]
        _, si, ki = np.intersect1d(sessions, series.dates, return_indices=True)
        out[row, si] = series.c[ki]
    return stems, out


def best_match(
    sip_closes: np.ndarray,
    stems: Sequence[str],
    matrix: np.ndarray,
    *,
    tolerance: float = OVERLAP_TOLERANCE,
    share: float = OVERLAP_SHARE,
    min_sessions: int = MIN_OVERLAP,
) -> tuple[str | None, float]:
    """The Kaggle stem whose closes pass the overlap check against `sip_closes` (aligned
    with the matrix columns) with the highest within-share, and that share; (None, 0.0)
    when none passes. Vectorised `overlap_check` over every file."""
    sip = np.asarray(sip_closes, float)[None, :]
    good = np.isfinite(matrix) & (matrix > 0) & np.isfinite(sip) & (sip > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(good, sip / matrix, np.nan)
    counts = good.sum(axis=1)
    usable = counts >= min_sessions
    if not usable.any():
        return None, 0.0
    med = np.full(len(stems), np.nan)
    med[usable] = np.nanmedian(ratio[usable], axis=1)
    with np.errstate(invalid="ignore"):
        within = np.where(good, np.abs(ratio / med[:, None] - 1.0) <= tolerance, False)
    shares = np.where(usable, within.sum(axis=1) / np.maximum(counts, 1), 0.0)
    row = int(np.argmax(shares))
    if shares[row] < share:
        return None, 0.0
    return stems[row], float(shares[row])


# Membership ------------------------------------------------------------------------------


def _tokens(name: str) -> list[str]:
    """Lower-case alphanumeric tokens of a company name without legal-form words."""
    words = re.findall(r"[a-z0-9]+", name.lower().replace("&", " and "))
    return [w for w in words if w not in _STOP]


def same_company(a: str, b: str) -> bool:
    """Heuristic: two company names describe the same company.

    True when they share a significant token of three or more letters (`Wal-Mart Stores`
    / `Wal-Mart Stores, Inc`), or their squashed forms (tokens joined) are at least 60%
    similar or one starts with the other (`Wal Mart` / `Walmart`). Renames to an unrelated
    name (Philip Morris -> Altria) are not recognised; such rows are reported.
    """
    ta, tb = _tokens(a), _tokens(b)
    if {t for t in ta if len(t) >= 3} & {t for t in tb if len(t) >= 3}:
        return True
    sa, sb = "".join(ta), "".join(tb)
    if not sa or not sb:
        return False
    if sa.startswith(sb) or sb.startswith(sa):
        return True
    return difflib.SequenceMatcher(None, sa, sb).ratio() >= 0.6


def read_snapshot(path: Path) -> list[tuple[str, str]]:
    """`(company, ticker)` rows of one holdings CSV (tickers stripped and upper-cased)."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return [
            (row["Company"].strip(), row["Ticker"].strip().upper())
            for row in csv.DictReader(handle)
        ]


@dataclass(frozen=True)
class SnapshotMembership:
    """Ticker -> member years, plus the per-year counts and rejected rows."""

    years: dict[str, set[int]]
    rows_per_year: dict[int, int]  # company rows in the snapshot
    rejected: dict[int, list[dict]]  # successor mappings and non-tickers, by year


def snapshot_membership(
    snapshots: Mapping[int, list[tuple[str, str]]],
    years: Iterable[int] = SNAPSHOT_YEARS,
    anchors: Iterable[int] = ANCHOR_YEARS,
) -> SnapshotMembership:
    """Member years per ticker from the yearly `(company, ticker)` snapshots.

    For each ticker the anchor names are its company names in the LATEST snapshot year
    (among `years` and `anchors`) that lists it. A row makes its ticker a member of the
    year when the ticker is a real ticker (not DELISTED/PRIVATE) and the row's company
    resembles an anchor name (`same_company`); otherwise it is rejected (reported),
    unless another row of the same year already makes the ticker a member.
    """
    years = tuple(years)
    look = sorted(set(years) | set(anchors))
    latest: dict[str, list[str]] = {}
    for year in look:  # later years overwrite: the latest listing wins
        by_ticker: dict[str, list[str]] = defaultdict(list)
        for company, ticker in snapshots.get(year, []):
            by_ticker[ticker].append(company)
        latest.update(by_ticker)
    member: dict[str, set[int]] = defaultdict(set)
    rejected: dict[int, list[dict]] = {}
    counts = {}
    for year in years:
        rows = snapshots.get(year, [])
        counts[year] = len(rows)
        out = []
        for company, ticker in rows:
            if ticker in NON_TICKERS:
                out.append({"company": company, "ticker": ticker, "reason": "no ticker"})
                continue
            if any(same_company(company, anchor) for anchor in latest.get(ticker, [])):
                member[ticker].add(year)
            else:
                out.append(
                    {
                        "company": company,
                        "ticker": ticker,
                        "reason": "successor mapping",
                        "anchor": latest.get(ticker, [])[:2],
                    }
                )
        rejected[year] = [r for r in out if year not in member.get(r["ticker"], set())]
    return SnapshotMembership(dict(member), counts, rejected)


def membership_intervals(
    snapshot_years: Mapping[str, Iterable[int]],
    later: Mapping[str, Sequence[Interval]],
    switch: str = SWITCH,
) -> dict[str, list[Interval]]:
    """Merged intervals: whole calendar years from the snapshots before `switch`, and the
    `later` intervals (membership.json) clipped to start at `switch`."""
    out: dict[str, list[Interval]] = defaultdict(list)
    switch_year = int(switch[:4])
    for ticker, yrs in snapshot_years.items():
        for year in sorted(int(y) for y in yrs if int(y) < switch_year):
            start, end = f"{year}-01-01", f"{year + 1}-01-01"
            if out[ticker] and out[ticker][-1].end == start:
                out[ticker][-1] = Interval(out[ticker][-1].start, end)
            else:
                out[ticker].append(Interval(start, end))
    for ticker, spells in later.items():
        for spell in spells:
            if spell.end is not None and spell.end <= switch:
                continue
            start = max(spell.start, switch)
            prior = out[ticker]
            if prior and prior[-1].end == start:
                prior[-1] = Interval(prior[-1].start, spell.end)
            else:
                prior.append(Interval(start, spell.end))
    return {t: v for t, v in out.items() if v}


# Calendar ---------------------------------------------------------------------------------


def session_dates(counts: Mapping[str, int], share: float = SESSION_SHARE) -> list[str]:
    """Dates (from the union of Kaggle files) that are exchange sessions.

    A date counts when it is a weekday and at least `share` of the median file count of
    the 21 surrounding dates have a bar on it; stray rows (a single file with a bar on a
    holiday) are dropped.
    """
    dates = sorted(counts)
    values = np.array([counts[d] for d in dates], float)
    keep = []
    for i, day in enumerate(dates):
        if datetime.fromisoformat(day).weekday() >= 5:
            continue
        lo, hi = max(0, i - 10), min(len(dates), i + 11)
        if values[i] >= share * np.median(values[lo:hi]):
            keep.append(day)
    return keep


def calendar_rows(dates: Sequence[str]) -> list[dict]:
    """`calendar.json` rows (09:30-16:00 New York; early closes are not marked)."""
    rows = []
    for day in dates:
        base = datetime.fromisoformat(day)
        open_ = base.replace(hour=9, minute=30, tzinfo=NEW_YORK)
        close = base.replace(hour=16, tzinfo=NEW_YORK)
        rows.append(
            {
                "session_id": day,
                "open_ns": int(open_.timestamp()) * 1_000_000_000,
                "close_ns": int(close.timestamp()) * 1_000_000_000,
            }
        )
    return rows


def write_calendar(root: Path, kaggle_sessions: Sequence[str], sip_calendar: Path) -> dict:
    """Write `<root>/calendar.json`: the Kaggle sessions before 2016 and the SIP calendar
    rows 2016-2022. Returns the comparison of the Kaggle sessions with the SIP calendar
    on the overlap window (dates only in one of them)."""
    sip_rows = json.loads(Path(sip_calendar).read_text())
    sip_rows = [r for r in sip_rows if SIP_START <= r["session_id"] <= f"{DEV_LAST_YEAR}-12-31"]
    early = [r for r in calendar_rows([d for d in kaggle_sessions if d < SIP_START])]
    (Path(root) / "calendar.json").write_text(json.dumps(early + sip_rows) + "\n")
    sip_days = {r["session_id"] for r in sip_rows if OVERLAP[0] <= r["session_id"] <= OVERLAP[1]}
    kag_days = {d for d in kaggle_sessions if OVERLAP[0] <= d <= OVERLAP[1]}
    return {
        "overlap_only_kaggle": sorted(kag_days - sip_days),
        "overlap_only_sip": sorted(sip_days - kag_days),
        "overlap_sessions": len(sip_days),
    }


# Masks -------------------------------------------------------------------------------------


def low_price_member_mask(
    closes: np.ndarray,
    dates: Sequence[str],
    member: np.ndarray,
    *,
    min_price: float = 1.0,
    before: str = SIP_START,
) -> np.ndarray:
    """(D, S) bool: member sessions before `before` whose close (the split-adjusted Kaggle
    close, the panel's traded-price stand-in) is below `min_price`. These sessions are
    masked, not the whole name: on split-adjusted prices the sprint-2 "$1" identity rule
    would otherwise drop names that split later (AAPL closes at 0.91 in March 2003)."""
    days = np.asarray(dates).astype("U10")
    early = (days < before)[:, None]
    with np.errstate(invalid="ignore"):
        low = np.asarray(closes, float) < min_price
    return early & low & np.asarray(member, bool)
