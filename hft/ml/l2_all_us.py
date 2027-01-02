"""Family L2: rankers on the survivorship-reduced all-US panel (2010-2022).

Implements docs/specs/2027-01-02-l2-all-us-ranker-preregistration.md with the plan
docs/plans/2027-01-02-l2-all-us-ranker.md (issue #105). This module holds the pure parts;
`scripts/l2_all_us.py` wires them to `data/us-all`, `data/fsds` and the harness.

Layout: every matrix is (D, S) over the bar calendar (rows, 'YYYY-MM-DD') and the panel
symbols (columns). Row d of a feature reads bars through d - 1 only; filings are usable from
the second session after filing (`hft.ml.fundamentals.usable_index`).

Sections:

- FSDS extras: equity and share counts from the same 10-K accession as each fiscal year of
  `hft.ml.fsds.fiscal_tables` (book to market and net share issuance need them);
- tiers: the pre-registered liquidity tiers A (ranks 1-2,000 by 63-session median dollar
  volume) and B (2,001-5,000), with the $3 price, $5 million volume and delisting-window
  exclusions (`tier_matrix`);
- features: 22 raw features and their per-date, within-tier centred ranks;
- targets: forward open-to-open returns with the terminal (delisting) charge, minus the
  tier equal-weight mean;
- models: closed-form ridge and the fixed-parameter LightGBM regressor;
- book: the monthly banded equal-weight book marked daily (`simulate_book`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from scipy.stats import rankdata  # re-exported for the script

from hft.ml.fundamentals import MAX_AGE_DAYS, FiscalYear, _day, factor_values, usable_index

# --- constants fixed by the pre-registration or the plan -----------------------------------

TIER_A = 2000
TIER_B = 3000  # names after tier A
MIN_PRICE = 3.0
MIN_DOLLAR_VOLUME = 5e6
DV_WINDOW = 63
DV_MIN_ROWS = 21
DELIST_WINDOW = 63
TERMINAL = -0.30
HOLDS = (63, 21)
TEST_YEARS = tuple(range(2015, 2023))
FIRST_TRAIN_YEAR = 2010
EMBARGO = 63
TRAIN_EVERY = 5  # training rows: sessions with index % 5 == 0 (plan step 9)
TOP_FRACTION = 0.10
BAND_FRACTION = 0.30
LAST_DATE = "2022-12-30"
HALF_SPREAD_BPS = {"A": 5.0, "B": 20.0}
LOW_PRICE_A = 10.0
LOW_PRICE_A_BPS = 10.0
RIDGE_ALPHA = 1.0
GBM_PARAMS = {
    "objective": "regression",
    "num_boost_round": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "feature_fraction": 0.7,
}
GBM_SEED = 1
SHUFFLE_SEED = 0
YEAR_LAG = 252  # sessions in the one-year change of a fundamentals factor

FUNDAMENTALS = ("accruals", "gp_a", "roa", "asset_growth", "btm", "issuance")
CHANGES = tuple(f"{f}_chg" for f in FUNDAMENTALS)
PRICE_FEATURES = (
    "ret_21",
    "ret_63",
    "ret_126_skip21",
    "ret_252_skip21",
    "vol_63",
    "low_max_21",
    "dvol_63",
    "max_dd_252",
    "idio_vol_63",
    "amihud_63",
)
FEATURES = FUNDAMENTALS + CHANGES + PRICE_FEATURES
MAX_FEATURES = 40
assert len(FEATURES) <= MAX_FEATURES

# --- FSDS extras ---------------------------------------------------------------------------

EQUITY_TAGS = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
SHARE_TAGS = (
    "CommonStockSharesOutstanding",
    "EntityCommonStockSharesOutstanding",
    "WeightedAverageNumberOfSharesOutstandingBasic",
)
EXTRA_QTRS = {
    "StockholdersEquity": 0,
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": 0,
    "CommonStockSharesOutstanding": 0,
    "EntityCommonStockSharesOutstanding": 0,
    "WeightedAverageNumberOfSharesOutstandingBasic": 4,
}
EXTRA_UOM = {t: ("USD" if t in EQUITY_TAGS else "shares") for t in EXTRA_QTRS}
COVER_MAX_DAYS = 200  # a dei cover-page count dated up to this long after the fiscal end
NEAR_DAYS = 10


def select_extra(table: pa.Table, adsh: pa.Array) -> pa.Table:
    """Rows of a `num.txt` batch holding an equity or share fact of the extra tags.

    Kept: tag in `EXTRA_QTRS` with its `qtrs`, unit `EXTRA_UOM[tag]`, a `us-gaap/` or
    `dei/` version, empty `coreg` and `segments`, a value, and an accession in `adsh`.
    """
    keep = None
    for tag, qtrs in EXTRA_QTRS.items():
        one = pc.and_(pc.equal(table["tag"], tag), pc.equal(table["qtrs"], qtrs))
        one = pc.and_(one, pc.equal(table["uom"], EXTRA_UOM[tag]))
        keep = one if keep is None else pc.or_(keep, one)
    version = pc.or_(
        pc.starts_with(table["version"], "us-gaap/"), pc.starts_with(table["version"], "dei/")
    )
    keep = pc.and_(keep, version)
    for column in ("coreg", "segments"):
        keep = pc.and_(keep, pc.fill_null(pc.equal(table[column], ""), True))
    keep = pc.and_(keep, pc.is_valid(table["value"]))
    keep = pc.and_(keep, pc.is_in(table["adsh"], value_set=adsh))
    out = table.filter(pc.fill_null(keep, False))
    return out.select(["adsh", "tag", "ddate", "qtrs", "value"])


def _iso(yyyymmdd: str) -> str:
    text = str(yyyymmdd).strip()
    return f"{text[:4]}-{text[4:6]}-{text[6:8]}"


def extras_by_accession(num: pa.Table) -> dict[str, list[tuple[str, str, float]]]:
    """Accession -> [(tag, ISO ddate, value)] of the extracted extra facts."""
    out: dict[str, list[tuple[str, str, float]]] = {}
    cols = [num[c].to_pylist() for c in ("adsh", "tag", "ddate", "value")]
    for adsh, tag, ddate, value in zip(*cols, strict=True):
        if adsh and tag and ddate and value is not None:
            out.setdefault(adsh, []).append((tag, _iso(ddate), float(value)))
    return out


def _closest(rows: list[tuple[str, str, float]], tag: str, end: date, low: int, high: int):
    """Value of `tag` whose date lies `low..high` days from `end` (closest, then largest)."""
    best = None
    for t, when, value in rows:
        if t != tag:
            continue
        gap = (_day(when) - end).days
        if low <= gap <= high:
            key = (abs(gap), -value)
            if best is None or key < best[0]:
                best = (key, value)
    return None if best is None else best[1]


def year_extras(year: FiscalYear, facts: list[tuple[str, str, float]]) -> dict:
    """Equity and shares of one fiscal year, from its representative accession only.

    `equity`: the first of `EQUITY_TAGS` with an instant within 10 days of the fiscal end.
    `shares` and `share_source`: the first of `SHARE_TAGS` with a positive value, the
    balance-sheet count and the weighted average within 10 days of the end, the dei cover
    count -10..+200 days from it. Missing values are NaN (source None).
    """
    end = _day(year.end)
    equity = math.nan
    for tag in EQUITY_TAGS:
        value = _closest(facts, tag, end, -NEAR_DAYS, NEAR_DAYS)
        if value is not None:
            equity = value
            break
    shares, source = math.nan, None
    for tag in SHARE_TAGS:
        high = COVER_MAX_DAYS if tag == "EntityCommonStockSharesOutstanding" else NEAR_DAYS
        value = _closest(facts, tag, end, -NEAR_DAYS, high)
        if value is not None and value > 0:
            shares, source = value, tag
            break
    return {"equity": equity, "shares": shares, "share_source": source}


# --- point-in-time fundamentals ---------------------------------------------------------


def _ordinals(dates: Sequence[str]) -> np.ndarray:
    return np.array([_day(str(d)).toordinal() for d in dates])


def fundamentals_columns(
    years: list[FiscalYear],
    extras: Mapping[str, dict],
    dates: np.ndarray,
    raw_close: np.ndarray,
    split_cum: np.ndarray,
    *,
    max_age_days: int = MAX_AGE_DAYS,
) -> dict[str, np.ndarray]:
    """(D,) point-in-time fundamentals of one name: the 4 `factor_values`, `btm` and
    `issuance`.

    The latest fiscal year (by end) whose `usable_index` is <= d feeds row d unless its end
    is more than `max_age_days` before the session (then NaN), as `factor_matrix` does.
    `raw_close` (D,) is the traded close and `split_cum` (D,) the running product of the
    Tiingo split factors (shares multiply by it). At row d:

    - btm = equity / (shares x split_cum[d-1] / split_cum[ref] x raw_close[d-1]), with ref =
      the session before the year became usable, so the share count is carried to the
      units of d - 1; NaN unless equity and the market value are positive;
    - issuance = shares_t x split_cum[ref_prev] / (shares_prev x split_cum[ref_t]) - 1,
      where prev is the previous fiscal year ending 350-380 days earlier with the same
      share source.
    """
    d_count = len(dates)
    out = {k: np.full(d_count, np.nan) for k in (*FUNDAMENTALS,)}
    session_days = _ordinals(dates)
    entries = []  # (usable index, end ordinal, year)
    for year in sorted(years, key=lambda y: y.end):
        index = usable_index(year.filed, dates)
        if index is not None:
            entries.append((index, _day(year.end).toordinal(), year))
    prev_close = np.r_[np.nan, raw_close[:-1]]
    prev_split = np.r_[np.nan, split_cum[:-1]]
    by_end = sorted(years, key=lambda y: y.end)
    for pos, (index, end_ord, year) in enumerate(entries):
        stop = d_count
        for later_index, _, _ in entries[pos + 1 :]:
            stop = min(stop, later_index)
        if stop <= index:
            continue
        rows = slice(index, stop)
        fresh = session_days[rows] - end_ord <= max_age_days
        values = factor_values(year)
        for k in ("accruals", "gp_a", "roa", "asset_growth"):
            out[k][rows] = np.where(fresh, values[k], np.nan)
        extra = extras.get(year.accession, {})
        ref = index - 1
        shares, equity = extra.get("shares", math.nan), extra.get("equity", math.nan)
        if ref >= 0 and np.isfinite(split_cum[ref]) and shares > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                cap = shares * prev_split[rows] / split_cum[ref] * prev_close[rows]
                btm = np.where((cap > 0) & (equity > 0), equity / cap, np.nan)
            out["btm"][rows] = np.where(fresh, btm, np.nan)
        prior = _previous_year(by_end, year)
        if prior is not None and ref >= 0:
            prior_extra = extras.get(prior.accession, {})
            same = prior_extra.get("share_source") == extra.get("share_source")
            prior_index = usable_index(prior.filed, dates)
            if same and prior_index is not None and shares > 0:
                p_shares = prior_extra.get("shares", math.nan)
                p_ref = prior_index - 1
                if p_shares > 0 and p_ref >= 0 and np.isfinite(split_cum[[p_ref, ref]]).all():
                    growth = shares * split_cum[p_ref] / (p_shares * split_cum[ref]) - 1.0
                    out["issuance"][rows] = np.where(fresh, growth, np.nan)
    return out


def _previous_year(by_end: list[FiscalYear], year: FiscalYear) -> FiscalYear | None:
    """The fiscal year ending 350-380 days before `year`, if any."""
    end = _day(year.end)
    for other in by_end:
        if 350 <= (end - _day(other.end)).days <= 380:
            return other
    return None


# --- rolling helpers (NaN-tolerant; row d reads rows d-window..d-1) -----------------------


def ffill(x: np.ndarray) -> np.ndarray:
    """Forward fill along axis 0; leading NaNs stay NaN."""
    x = np.asarray(x)
    idx = np.where(np.isfinite(x), np.arange(x.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    out = np.take_along_axis(x, idx, axis=0)
    seen = np.maximum.accumulate(np.isfinite(x), axis=0)
    return np.where(seen, out, np.nan).astype(x.dtype, copy=False)


def bfill_index(valid: np.ndarray) -> np.ndarray:
    """(D, S) int: the first row >= d where `valid` holds, or D when there is none."""
    valid = np.asarray(valid, bool)
    days = valid.shape[0]
    idx = np.where(valid, np.arange(days)[:, None], days)
    return np.minimum.accumulate(idx[::-1], axis=0)[::-1]


def window_sums(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """`(sum, count)` of the finite values over rows d-window..d-1, per row d (0 for d <
    window)."""
    values = np.asarray(values, float)
    ok = np.isfinite(values)
    csum = np.zeros((values.shape[0] + 1,) + values.shape[1:])
    ccnt = np.zeros_like(csum)
    csum[1:] = np.cumsum(np.where(ok, values, 0.0), axis=0)
    ccnt[1:] = np.cumsum(ok, axis=0)
    total = np.zeros(values.shape)
    count = np.zeros(values.shape)
    d = np.arange(window, values.shape[0])
    total[d] = csum[d] - csum[d - window]
    count[d] = ccnt[d] - ccnt[d - window]
    return total, count


def window_mean(values: np.ndarray, window: int, min_rows: int) -> np.ndarray:
    """Mean of finite values over rows d-window..d-1 with at least `min_rows` of them."""
    total, count = window_sums(values, window)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(count >= min_rows, total / np.maximum(count, 1), np.nan)


def window_std(values: np.ndarray, window: int, min_rows: int) -> np.ndarray:
    """Sample std (ddof 1) of finite values over rows d-window..d-1 (>= `min_rows`)."""
    s1, n = window_sums(values, window)
    s2, _ = window_sums(np.asarray(values, float) ** 2, window)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (s2 - s1 * s1 / np.maximum(n, 1)) / np.maximum(n - 1, 1)
    return np.where(n >= min_rows, np.sqrt(np.maximum(var, 0.0)), np.nan)


def window_reduce(
    values: np.ndarray, window: int, min_rows: int, how: str, *, chunk: int = 400
) -> np.ndarray:
    """`how` ("median", "min", "max", "maxdd") over rows d-window..d-1, column chunks.

    "maxdd" is the most negative value / running max - 1 inside the window (closes). Rows
    with fewer than `min_rows` finite values are NaN.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    values = np.asarray(values, np.float32)
    days, cols = values.shape
    out = np.full((days, cols), np.nan, np.float32)
    if days <= window:
        return out
    for a in range(0, cols, chunk):
        part = values[:, a : a + chunk]
        view = sliding_window_view(part, window, axis=0)[: days - window]  # (D-w, c, w)
        count = np.isfinite(view).sum(axis=-1)
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if how == "median":
                    stat = np.nanmedian(view, axis=-1)
                elif how == "min":
                    stat = np.nanmin(view, axis=-1)
                elif how == "max":
                    stat = np.nanmax(view, axis=-1)
                elif how == "maxdd":
                    peak = np.fmax.accumulate(view, axis=-1)
                    stat = np.nanmin(view / peak - 1.0, axis=-1)
                else:
                    raise ValueError(f"unknown reduction {how!r}")
        out[window:, a : a + chunk] = np.where(count >= min_rows, stat, np.nan)
    return out


def lookback_return(closes_ff: np.ndarray, lookback: int, skip: int) -> np.ndarray:
    """close[d-1-skip] / close[d-1-skip-lookback] - 1 on forward-filled closes."""
    out = np.full(closes_ff.shape, np.nan)
    late, early = skip + 1, skip + 1 + lookback
    if closes_ff.shape[0] > early:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[early:] = (
                closes_ff[early - late : closes_ff.shape[0] - late]
                / closes_ff[: closes_ff.shape[0] - early]
                - 1.0
            )
    out[~np.isfinite(out)] = np.nan
    return out


# --- tiers -------------------------------------------------------------------------------


def sessions_to_delisting(dates: np.ndarray, delisted: Sequence[str | None]) -> np.ndarray:
    """(D, S) sessions from row d to each name's delisting date (inf when none).

    Dates inside the calendar count calendar rows; later dates add NumPy business days
    after the last calendar date (the calendar past 2022-12-30 is not on disk).
    """
    dates = np.asarray(dates).astype("U10")
    days = len(dates)
    rows = np.arange(days)[:, None]
    target = np.full(len(delisted), np.inf)
    last = np.datetime64(dates[-1])
    for s, when in enumerate(delisted):
        if not when:
            continue
        stamp = np.datetime64(str(when)[:10])
        if stamp <= last:
            target[s] = float(np.searchsorted(dates, str(stamp), side="left"))
        else:
            target[s] = (
                days
                - 1
                + float(
                    np.busday_count(last + np.timedelta64(1, "D"), stamp + np.timedelta64(1, "D"))
                )
            )
    return target[None, :] - rows


def tier_matrix(
    dvol: np.ndarray,
    prev_close: np.ndarray,
    has_bar: np.ndarray,
    to_delist: np.ndarray | None,
    *,
    tier_a: int = TIER_A,
    tier_b: int = TIER_B,
    min_price: float = MIN_PRICE,
    min_dollar_volume: float = MIN_DOLLAR_VOLUME,
    delist_window: int = DELIST_WINDOW,
    min_dollar_volume_b: float | None = None,
) -> np.ndarray:
    """(D, S) int8 tier: 1 = A, 2 = B, 0 = neither.

    Eligible on d: a bar on d, the raw close of d - 1 >= `min_price`, the 63-session median
    dollar volume `dvol` >= `min_dollar_volume`, and (when `to_delist` is given) more than
    `delist_window` sessions to the delisting date. Eligible names are ranked by `dvol`
    (descending; the lower column first on ties): the first `tier_a` are A, the next
    `tier_b` are B. With `min_dollar_volume_b` (family L2 Amendment 1), tier B is instead
    the first `tier_b` names by `dvol` after tier A among the names passing every rule
    with that lower dollar-volume floor; tier A is unchanged.
    """
    base = np.asarray(has_bar, bool) & np.isfinite(dvol) & np.isfinite(prev_close)
    with np.errstate(invalid="ignore"):
        base &= prev_close >= min_price
        if to_delist is not None:
            base &= ~(np.asarray(to_delist) <= delist_window)
        ok = base & (dvol >= min_dollar_volume)
        floor_b = min_dollar_volume if min_dollar_volume_b is None else min_dollar_volume_b
        ok_b = base & (dvol >= floor_b)
    key = np.where(ok_b, -np.asarray(dvol, float), np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(key.shape[1])[None, :], axis=1)
    tier = np.zeros(key.shape, np.int8)
    a = ok & (rank < tier_a)
    tier[a] = 1
    # every name of `ok` out-ranks every name below the higher floor, so the first
    # `tier_a` ranks over `ok_b` that pass `ok` are exactly the pre-registered tier A
    size_a = a.sum(axis=1, keepdims=True)
    tier[ok_b & ~a & (rank < size_a + tier_b)] = 2
    return tier


def centred_ranks(values: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """(D, S) float32 per-row (rank - 1) / (n - 1) - 0.5 over the pool cells with a finite
    value (average ties); a single value is 0; NaN elsewhere."""
    values = np.asarray(values, float)
    pool = np.asarray(pool, bool)
    out = np.full(values.shape, np.nan, np.float32)
    for d in range(values.shape[0]):
        cols = np.flatnonzero(pool[d] & np.isfinite(values[d]))
        if cols.size == 1:
            out[d, cols] = 0.0
        elif cols.size:
            out[d, cols] = (rankdata(values[d, cols]) - 1.0) / (cols.size - 1.0) - 0.5
    return out


# --- price features ---------------------------------------------------------------------


@dataclass
class PanelBars:
    """The all-US panel on one calendar (float32 (D, S); NaN where no real bar)."""

    dates: np.ndarray
    symbols: tuple[str, ...]
    open: np.ndarray  # adjusted
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    raw_open: np.ndarray
    raw_close: np.ndarray
    volume: np.ndarray  # raw shares
    split: np.ndarray  # Tiingo splitFactor (1 on non-split rows, NaN without a bar)
    last_row: np.ndarray = field(default=None)  # (S,) last row with a bar (-1 if none)

    def __post_init__(self) -> None:
        if self.last_row is None:
            has = np.isfinite(self.open)
            rows = np.where(has, np.arange(has.shape[0])[:, None], -1)
            self.last_row = rows.max(axis=0)


def split_cumulative(split: np.ndarray) -> np.ndarray:
    """(D, S) running product of the split factors (missing rows count as 1)."""
    factor = np.where(np.isfinite(split) & (split > 0), split, 1.0)
    return np.cumprod(factor, axis=0)


def daily_returns(close_ff: np.ndarray, has_bar: np.ndarray) -> np.ndarray:
    """Row t: close_ff[t] / close_ff[t-1] - 1 on rows with a bar (NaN otherwise)."""
    out = np.full(close_ff.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:] = close_ff[1:] / close_ff[:-1] - 1.0
    out[~(np.isfinite(out) & np.asarray(has_bar, bool))] = np.nan
    return out


def shift_down(x: np.ndarray, rows: int = 1) -> np.ndarray:
    """Row d holds x[d - rows] (NaN on the first rows)."""
    out = np.full(x.shape, np.nan, np.result_type(x, np.float32))
    if rows < x.shape[0]:
        out[rows:] = x[:-rows]
    return out


def tier_index_returns(returns: np.ndarray, tier: np.ndarray, code: int) -> np.ndarray:
    """(D,) equal-weight mean daily return of the names in tier `code` on each row."""
    use = (tier == code) & np.isfinite(returns)
    count = use.sum(axis=1)
    total = np.where(use, returns, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(count > 0, total / count, np.nan)


def idio_vol(returns: np.ndarray, market: np.ndarray, window: int, min_rows: int) -> np.ndarray:
    """(D, S) residual std of daily returns on `market` (D,) over rows d-window..d-1.

    One-factor OLS with intercept on the rows where both are finite: residual variance =
    var(r) - cov(r, m)^2 / var(m) (population moments scaled by n / (n - 2)).
    """
    r = np.asarray(returns, float)
    m = np.broadcast_to(np.asarray(market, float)[:, None], r.shape)
    both = np.isfinite(r) & np.isfinite(m)
    rr = np.where(both, r, np.nan)
    mm = np.where(both, m, np.nan)
    sr, n = window_sums(rr, window)
    sm, _ = window_sums(mm, window)
    srr, _ = window_sums(rr * rr, window)
    smm, _ = window_sums(mm * mm, window)
    srm, _ = window_sums(rr * mm, window)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.maximum(n, 1)
        var_r = srr / k - (sr / k) ** 2
        var_m = smm / k - (sm / k) ** 2
        cov = srm / k - (sr / k) * (sm / k)
        resid = np.where(var_m > 0, var_r - cov * cov / var_m, var_r)
        resid = resid * k / np.maximum(n - 2, 1)
    return np.where(n >= min_rows, np.sqrt(np.maximum(resid, 0.0)), np.nan)


def dollar_volume_median(bars: PanelBars) -> np.ndarray:
    """(D, S) median raw dollar volume (close x volume) over rows d-63..d-1 (>= 21 bars)."""
    has = np.isfinite(bars.open) & (bars.volume > 0)
    dollar = np.where(has, bars.raw_close.astype(float) * bars.volume, np.nan)
    return window_reduce(dollar, DV_WINDOW, DV_MIN_ROWS, "median")


def by_columns(fn, *arrays: np.ndarray, chunk: int = 1500) -> np.ndarray:
    """float32 `fn(*column slices)` assembled over column chunks (bounds the float64
    temporaries of the window helpers)."""
    cols = arrays[0].shape[1]
    out = np.empty(arrays[0].shape, np.float32)
    for a in range(0, cols, chunk):
        out[:, a : a + chunk] = fn(*(x[:, a : a + chunk] for x in arrays))
    return out


def price_features_iter(bars: PanelBars, tier: np.ndarray, dvol: np.ndarray):
    """Yield `(name, float32 (D, S))` for the 10 price/volume features, one at a time.

    Row d reads rows before d. Closes are forward-filled inside each name's life for
    lookbacks; daily returns exist only on rows with a bar. `idio_vol_63` uses the
    equal-weight index of the name's tier on d (`tier` (D, S)); names outside both tiers
    get the tier-B index. `dvol` is `dollar_volume_median` (the tier-ranking quantity).
    """
    has = np.isfinite(bars.open)
    close_ff = ffill(bars.close.astype(np.float32))
    rets = daily_returns(close_ff, has).astype(np.float32)
    for name, lookback, skip in (
        ("ret_21", 21, 0),
        ("ret_63", 63, 0),
        ("ret_126_skip21", 126, 21),
        ("ret_252_skip21", 252, 21),
    ):
        yield name, lookback_return(close_ff, lookback, skip).astype(np.float32)
    yield "vol_63", by_columns(lambda r: window_std(r, 63, 40), rets)
    low = window_reduce(bars.low, 21, 10, "min")
    high = window_reduce(bars.high, 21, 10, "max")
    with np.errstate(divide="ignore", invalid="ignore"):
        low_max = np.where(high > 0, low / high, np.nan).astype(np.float32)
    del low, high
    yield "low_max_21", low_max
    yield "dvol_63", np.asarray(dvol, np.float32)
    yield "max_dd_252", window_reduce(close_ff, 252, 126, "maxdd", chunk=150)
    del close_ff
    index = {code: tier_index_returns(rets, tier, code) for code in (1, 2)}
    iv = np.empty(rets.shape, np.float32)
    for code in (1, 2):
        part = by_columns(lambda r, c=code: idio_vol(r, index[c], 63, 40), rets)
        iv = np.where(tier == code, part, iv) if code == 1 else np.where(tier == 1, iv, part)
        del part
    yield "idio_vol_63", iv
    del iv
    dollar = np.where(has & (bars.volume > 0), bars.raw_close * bars.volume, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        illiq = (np.abs(rets) / dollar * 1e6).astype(np.float32)
    del dollar
    yield "amihud_63", by_columns(lambda x: window_mean(x, 63, 21), illiq)


def price_feature_matrices(
    bars: PanelBars, tier: np.ndarray, dvol: np.ndarray
) -> dict[str, np.ndarray]:
    """All 10 price/volume features at once (`price_features_iter` as a dict)."""
    return dict(price_features_iter(bars, tier, dvol))


def one_year_change(values: np.ndarray, lag: int = YEAR_LAG) -> np.ndarray:
    """values[d] - values[d - lag] (NaN when either is missing)."""
    return (np.asarray(values, np.float32) - shift_down(values, lag)).astype(np.float32)


# --- targets -----------------------------------------------------------------------------


def forward_returns(bars: PanelBars, hold: int, terminal: float = TERMINAL) -> np.ndarray:
    """(D, S) open[d] to exit return for an entry at open d, hold `hold` sessions.

    The exit is the first bar at or after row d + `hold`. When the name has no bar after
    d up to d + hold (its data ends first), the exit is its last adjusted close x (1 +
    `terminal`). NaN without a bar on d, or when d + hold lies past the calendar.
    """
    opens = bars.open.astype(float)
    days = opens.shape[0]
    has = np.isfinite(opens)
    nxt = bfill_index(has)
    out = np.full(opens.shape, np.nan)
    rows = np.arange(days - hold)
    exit_row = nxt[rows + hold]  # (n, S)
    cols = np.arange(opens.shape[1])[None, :]
    alive = exit_row < days
    alive &= exit_row <= bars.last_row[None, :]
    exit_open = np.where(alive, opens[np.minimum(exit_row, days - 1), cols], np.nan)
    last = np.maximum(bars.last_row, 0)
    terminal_px = bars.close[last, np.arange(opens.shape[1])].astype(float) * (1.0 + terminal)
    dead = ~alive & (bars.last_row[None, :] < rows[:, None] + hold)
    price = np.where(alive, exit_open, np.where(dead, terminal_px[None, :], np.nan))
    with np.errstate(divide="ignore", invalid="ignore"):
        out[rows] = np.where(has[rows], price / opens[rows] - 1.0, np.nan)
    return out


def date_centred_ranks(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(N,) per-date centred rank (rank - 0.5) / n - 0.5 of the finite values of a panel
    in row order (`rows` non-decreasing); NaN elsewhere."""
    values = np.asarray(values, float)
    out = np.full(len(values), np.nan)
    for a, b in date_slices(rows):
        idx = np.flatnonzero(np.isfinite(values[a:b]))
        if idx.size:
            out[a + idx] = (rankdata(values[a:b][idx]) - 0.5) / idx.size - 0.5
    return out


def date_slices(rows: np.ndarray) -> list[tuple[int, int]]:
    """`(start, stop)` of each run of equal values in the non-decreasing `rows`."""
    rows = np.asarray(rows)
    if not rows.size:
        return []
    if np.any(np.diff(rows) < 0):
        raise ValueError("rows must be non-decreasing")
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    ends = np.r_[starts[1:], rows.size]
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def shuffle_within_dates(values: np.ndarray, rows: np.ndarray, seed: int = SHUFFLE_SEED):
    """(N,) the finite values permuted within each date (the shuffled-target null)."""
    rng = np.random.default_rng(seed)
    out = np.array(values, float)
    for a, b in date_slices(rows):
        idx = a + np.flatnonzero(np.isfinite(out[a:b]))
        out[idx] = out[rng.permutation(idx)]
    return out


# --- models ------------------------------------------------------------------------------


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float = RIDGE_ALPHA) -> np.ndarray:
    """Closed-form ridge with an unpenalised intercept on 0-imputed features.

    Returns (F + 1,) coefficients, the intercept last."""
    x = np.nan_to_num(np.asarray(x, float), nan=0.0)
    y = np.asarray(y, float)
    design = np.column_stack([x, np.ones(len(x))])
    gram = design.T @ design
    penalty = np.eye(design.shape[1]) * alpha
    penalty[-1, -1] = 0.0
    return np.linalg.solve(gram + penalty, design.T @ y)


def predict_ridge(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Ridge scores of the 0-imputed `x`."""
    x = np.nan_to_num(np.asarray(x, float), nan=0.0)
    return x @ beta[:-1] + beta[-1]


def fit_lightgbm(x: np.ndarray, y: np.ndarray, *, threads: int = 8):
    """LightGBM regressor with the pre-registered parameters (NaN passed natively)."""
    import lightgbm as lgb

    params = {
        "objective": GBM_PARAMS["objective"],
        "max_depth": GBM_PARAMS["max_depth"],
        "learning_rate": GBM_PARAMS["learning_rate"],
        "feature_fraction": GBM_PARAMS["feature_fraction"],
        "seed": GBM_SEED,
        "num_threads": threads,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    data = lgb.Dataset(np.asarray(x, np.float32), label=np.asarray(y, float), free_raw_data=True)
    return lgb.train(params, data, num_boost_round=GBM_PARAMS["num_boost_round"])


# --- book --------------------------------------------------------------------------------


def month_start_rows(dates: Sequence[str], years: Iterable[int]) -> np.ndarray:
    """Rows of the first session of each month of `years`."""
    dates = np.asarray(dates).astype("U10")
    wanted = {str(y) for y in years}
    out, seen = [], set()
    for i, d in enumerate(dates):
        if d[:4] in wanted and d[:7] not in seen:
            seen.add(d[:7])
            out.append(i)
    return np.array(out, int)


def mark_returns(bars: PanelBars, terminal: float) -> np.ndarray:
    """(D, S) return of a position held from the open of row t to the open of row t + 1.

    Prices are the adjusted opens forward-filled inside the name's life. On the last row
    with a bar the position moves to the last adjusted close x (1 + `terminal`); later rows
    return 0 (the slot is cash). The last calendar row is NaN (no next open).
    """
    opens = bars.open.astype(float)
    days, cols = opens.shape
    price = ffill(opens)
    out = np.full((days, cols), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:-1] = price[1:] / price[:-1] - 1.0
    rows = np.arange(days)[:, None]
    last = bars.last_row[None, :]
    close_last = bars.close[np.maximum(bars.last_row, 0), np.arange(cols)].astype(float)
    ends_inside = (bars.last_row >= 0) & (bars.last_row < days - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = close_last * (1.0 + terminal) / price[np.maximum(bars.last_row, 0), np.arange(cols)]
    on_last = (rows == last) & ends_inside[None, :]
    out = np.where(on_last, (jump - 1.0)[None, :], out)
    out = np.where((rows > last) & ends_inside[None, :], 0.0, out)
    out[~np.isfinite(out)] = 0.0  # before listing (never held) or the price is missing
    out[-1] = np.nan
    return out


def cost_matrix(bars: PanelBars, tier_code: str, multiple: float = 1.0) -> np.ndarray:
    """(D, S) per-side cost fraction of a trade at the open of each row for the tier's
    cost model: the half-spread (A: 5 bp, 10 bp below a $10 raw open; B: 20 bp) raised to
    the half-cent floor at the raw open, plus 1 bp slippage, times `multiple`
    (`hft.ideas.harness.per_row_costs`)."""
    from hft.ml.fills import SLIPPAGE_BPS, TICK

    raw = np.asarray(bars.raw_open, float)
    half = np.full(raw.shape, HALF_SPREAD_BPS[tier_code])
    if tier_code == "A":
        half = np.where(raw < LOW_PRICE_A, LOW_PRICE_A_BPS, half)
    with np.errstate(divide="ignore", invalid="ignore"):
        floor = TICK / 2 / raw * 1e4
    spread = np.maximum(half, floor)
    return np.where(np.isfinite(raw) & (raw > 0), (spread + SLIPPAGE_BPS) * multiple / 1e4, np.nan)


@dataclass
class BookResult:
    """Daily book returns over rows `rows` (entry day of each open-to-open interval), the
    round trips `(entry_row, exit_row or -1, column, net return)`, `names` and `turnover`
    per rebalance, and `invested` (the book share held in positions at each day's open)."""

    rows: np.ndarray
    daily: np.ndarray
    trades: list[tuple[int, int, int, float]]
    names: list[int]
    turnover: list[float]
    invested: np.ndarray


def select_counts(n: int, top: int | None, band: int | None) -> tuple[int, int]:
    """Entry and band sizes over n scored names: fixed counts, or 10% / 30% (rounded, at
    least 1) when None."""
    if n == 0:
        return 0, 0
    enter = top if top is not None else max(1, round(TOP_FRACTION * n))
    keep = band if band is not None else max(1, round(BAND_FRACTION * n))
    return min(enter, n), min(max(keep, enter), n)


def simulate_book(
    score: np.ndarray,
    tradable: np.ndarray,
    marks: np.ndarray,
    costs: np.ndarray,
    rebalances: np.ndarray,
    last_row: np.ndarray,
    *,
    hold_periods: int,
    end_row: int,
    top: int | None = None,
    band: int | None = None,
    hold_all: bool = False,
) -> BookResult:
    """Monthly banded equal-weight long book, marked daily.

    On each rebalance row r, the names with a finite `score[r]` are ranked (higher is
    better; the lower column first on ties). Names in the entry set (top 10%, or `top`) are
    bought. A held name stays while it is in the band (top 30%, or `band`) and has held
    fewer than `hold_periods` periods; after that it stays only inside the entry set (a
    costless continuation that restarts its period count). A held name without a bar on r
    (`tradable` False) cannot trade and keeps its drifted weight; a name whose data ended
    (its mark slot turned to cash) is dropped without a trade. The other names are set to
    equal weight; each weight change pays `costs[r]` per unit. `hold_all` holds every
    scored name (the tier holding). Between rebalances weights drift with `marks`
    (`mark_returns`); `last_row` (S,) is each name's last row with a bar, after whose mark
    the slot is cash.
    The result covers rows rebalances[0] .. end_row - 1.
    """
    days, cols = score.shape
    start = int(rebalances[0])
    rows = np.arange(start, end_row)
    daily = np.zeros(len(rows))
    invested = np.zeros(len(rows))
    weights = np.zeros(cols)
    age = np.zeros(cols, int)
    entry_row = np.full(cols, -1)
    entry_value = np.ones(cols)  # cumulative growth of the position since entry
    entry_cost = np.zeros(cols)
    trades: list[tuple[int, int, int, float]] = []
    names, turnover = [], []
    next_rebalance = {int(r): k for k, r in enumerate(rebalances)}
    dead = np.zeros(cols, bool)  # the slot's data ended: cash inside the book
    for i, t in enumerate(rows):
        cost_today = 0.0
        if t in next_rebalance:
            held = weights > 0
            finite = np.isfinite(score[t])
            order = np.flatnonzero(finite)
            order = order[np.argsort(-score[t, order], kind="stable")]
            if hold_all:
                enter_set = set(order.tolist())
                band_set = enter_set
            else:
                n_enter, n_band = select_counts(order.size, top, band)
                enter_set = set(order[:n_enter].tolist())
                band_set = set(order[:n_band].tolist())
            can_trade = np.asarray(tradable[t], bool) & np.isfinite(costs[t])
            new = np.zeros(cols, bool)
            forced = np.zeros(cols, bool)
            for s in np.flatnonzero(held):
                if dead[s]:
                    trades.append(
                        (int(entry_row[s]), int(t), int(s), entry_value[s] - 1.0 - entry_cost[s])
                    )
                    continue
                if not can_trade[s]:
                    forced[s] = True
                    continue
                if s in enter_set:
                    new[s] = True
                    if age[s] >= hold_periods:
                        age[s] = 0
                elif s in band_set and age[s] < hold_periods:
                    new[s] = True
            for s in enter_set:
                if can_trade[s]:
                    new[s] = True
            free = 1.0 - float(weights[forced].sum())
            target = np.zeros(cols)
            target[forced] = weights[forced]
            if free <= 1e-12:  # forced holds carry the whole book
                new[:] = False
            n_new = int(new.sum())
            if n_new:
                target[new] = free / n_new
            change = np.abs(target - np.where(dead, 0.0, weights))
            change[forced] = 0.0
            side = np.where(np.isfinite(costs[t]), costs[t], 0.0)
            cost_today = float((change * side).sum())
            for s in np.flatnonzero(held & ~new & ~forced & ~dead):
                exit_cost = side[s]
                trades.append(
                    (
                        int(entry_row[s]),
                        int(t),
                        int(s),
                        entry_value[s] - 1.0 - entry_cost[s] - exit_cost,
                    )
                )
            opened = new & ~(held & ~dead)
            entry_row[opened] = t
            entry_value[opened] = 1.0
            entry_cost[opened] = side[opened]
            age[opened] = 0
            age[new | forced] += 1
            dead[:] = False
            weights = target
            names.append(int((weights > 0).sum()))
            turnover.append(float(change.sum()))
        invested[i] = float(weights[~dead].sum())
        r = np.where(weights > 0, marks[t], 0.0)
        r = np.where(np.isfinite(r), r, 0.0)
        gross = float((weights * r).sum())
        daily[i] = gross - cost_today
        grown = weights * (1.0 + r)
        value = 1.0 + gross  # cash share (1 - sum w) returns 0
        weights = grown / value if value > 0 else grown
        entry_value = np.where(weights > 0, entry_value * (1.0 + r), entry_value)
        # a slot whose data ended has jumped to its terminal price and is now cash
        dead |= (weights > 0) & (last_row == t) & (last_row < days - 1)
    for s in np.flatnonzero(weights > 0):
        trades.append((int(entry_row[s]), -1, int(s), entry_value[s] - 1.0 - entry_cost[s]))
    return BookResult(rows, daily, trades, names, turnover, invested)


# --- walk-forward rows -------------------------------------------------------------------


def _purged_split(entry, start, end, *, label_horizon, embargo_sessions):
    """`hft.ml.folds.purged_split` (evaluation conventions v2, #103) when present, else the
    same rule: training rows need `entry + h < start` and `entry + embargo < start`, and the
    embargo must be at least the label horizon."""
    try:
        from hft.ml.folds import purged_split
    except ImportError:  # the #103 helpers are not merged yet
        purged_split = None
    if purged_split is not None:
        return purged_split(
            entry, start, end, label_horizon=label_horizon, embargo_sessions=embargo_sessions
        )
    if embargo_sessions < label_horizon:
        raise ValueError(
            f"embargo of {embargo_sessions} sessions is shorter than the label horizon "
            f"of {label_horizon} sessions"
        )
    entry = np.asarray(entry)
    test = (entry >= start) & (entry <= end)
    train = (entry + label_horizon < start) & (entry + embargo_sessions < start)
    return np.flatnonzero(train), np.flatnonzero(test)


def training_rows(
    rows: np.ndarray,
    dates: np.ndarray,
    year: int,
    *,
    hold: int,
    embargo: int = EMBARGO,
    first_year: int = FIRST_TRAIN_YEAR,
    every: int = TRAIN_EVERY,
) -> np.ndarray:
    """Indices into a panel's `rows` (bar-row entry sessions) that train the model of test
    `year`: dated from `first_year`, on sessions with index % `every` == 0, purged and
    embargoed against the year's first session (`_purged_split`)."""
    dates = np.asarray(dates).astype("U10")
    years = dates.astype("U4").astype(int)
    block = np.flatnonzero(years == year)
    if not block.size:
        raise ValueError(f"no session of {year}")
    train, _ = _purged_split(
        rows, int(block[0]), int(block[-1]), label_horizon=hold, embargo_sessions=embargo
    )
    keep = (years[rows[train]] >= first_year) & (rows[train] % every == 0)
    return train[keep]


# --- rank-IC gate ------------------------------------------------------------------------

IC_T = 3.0  # the pre-registered gate: year-block t >= 3


def ic_gate(predictions: np.ndarray, target: np.ndarray, dates: Sequence[str]) -> dict:
    """Per-year rank IC, year-block t-statistic and the gate (t >= `IC_T`).

    Uses `hft.ml.ic_gate.rank_ic_report` (evaluation conventions v2, #103) when present;
    otherwise the same computation: per-date Spearman correlation over rows with both
    values finite (at least 3, neither side constant), yearly means, and `mean / (sd /
    sqrt(years))` over the yearly means (sample sd).
    """
    try:
        from hft.ml.ic_gate import rank_ic_report
    except ImportError:
        rank_ic_report = None
    if rank_ic_report is not None:
        report = rank_ic_report(predictions, target, dates).as_dict()
        t = float(report["t_stat"])
        report["gate_passed"] = bool(math.isfinite(t) and t >= IC_T)
        return report
    p, y = np.asarray(predictions, float), np.asarray(target, float)
    d = np.asarray(dates).astype("U10")
    ok = np.isfinite(p) & np.isfinite(y)
    by_year: dict[str, list[float]] = {}
    for day in np.unique(d[ok]):
        sel = ok & (d == day)
        if sel.sum() < 3:
            continue
        a, b = rankdata(p[sel]), rankdata(y[sel])
        if a.std() == 0 or b.std() == 0:
            continue
        by_year.setdefault(day[:4], []).append(float(np.corrcoef(a, b)[0, 1]))
    means = {k: float(np.mean(v)) for k, v in sorted(by_year.items())}
    values = np.array(list(means.values()))
    t = float("nan")
    if values.size >= 2 and values.std(ddof=1) > 0:
        t = float(values.mean() / (values.std(ddof=1) / math.sqrt(values.size)))
    return {
        "by_year": means,
        "dates_per_year": {k: len(v) for k, v in sorted(by_year.items())},
        "mean": float(values.mean()) if values.size else float("nan"),
        "t_stat": t,
        "years": int(values.size),
        "gate_passed": bool(math.isfinite(t) and t >= IC_T),
    }
