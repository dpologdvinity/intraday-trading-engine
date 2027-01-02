"""Family L1: ML ranker on the extended survivorship-reduced S&P panel (2010-2022).

Implements docs/specs/2027-01-02-ml-ranker-extended-panel-preregistration.md with the plan
docs/plans/2027-01-02-ml-ranker-extended-panel.md. This module holds the pure parts: the
feature matrices, the excess-return targets, the panel, the walk-forward splits, the
lambdarank GBM and the MLP walk-forwards, rank IC and the picks. The script
`scripts/ml_ranker_extended.py` wires them to the family J panel (`data/tiingo-long`, the
Amendment 1 identity and FSDS tables, the point-in-time mask).

Cells, all (D, S) over the bar calendar and the panel symbols:

- tradable: a finite open on d (family J Amendment 1's ranking pool);
- member: the point-in-time mask (membership, identity, exclusions, dead bars, sub-$1);
- training rows: member and tradable, dated from the first session of `FIRST_TRAIN_YEAR`;
- scored rows: every tradable cell of the test years (members or not).

Features (`FEATURES`, 14 columns). Row d reads bars through d - 1 and filings usable on d
(second session after filing, 548-day staleness, one CIK per (symbol, year)):

- `accruals`, `gp_a`, `roa`, `asset_growth`: `hft.ml.fundamentals.factor_matrix` on the
  fiscal table of the CIK assigned to (symbol, year of d) (`factor_matrix_by_cik`);
- `<factor>_pct`: per-date percentile among tradable names with a finite value (average
  ties, (rank - 1) / (n - 1), at least `MIN_NAMES` names), not direction-flipped;
- `ret_21` = close[d-1] / close[d-22] - 1, `ret_126` = close[d-1] / close[d-127] - 1,
  `ret_21_skip5` = close[d-6] / close[d-27] - 1, `vol_63` = std (ddof 1) of close-to-close
  returns on rows d-63..d-1, `low_max_21` = min(low[d-21..d-1]) / max(high[d-21..d-1]),
  `dollar_volume_rank_63` = per-date percentile among tradable names of mean(close x
  volume) over rows d-63..d-1 (volume <= 0 missing).

Target (`excess_returns`): open[d+h] / open[d] - 1 minus the point-in-time equal-weight
holding return over the same window (`cohort_series(gross, valid & mask)`, the harness
benchmark); NaN where the trade is invalid (a missing open, or an exit past the data).

Walk-forward (`walk_forward_splits`): for test year Y, training rows have a finite target
and an exit row d + h strictly before the first session of Y, so no training target is
realised at or after the first decision of Y; test rows are every panel row dated in Y.
Each year's model is fitted once and never refitted inside the year.

Picks (`pit_picks`): the `TOP` highest finite scores of the tradable pool per session, then
`& mask`: Amendment 1's trial construction with a model score in place of the accruals
percentile.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from scipy.stats import rankdata

from hft.ideas.signals import Bars, _daily_returns, _lookback_return, _rolling_ending
from hft.ml.folds import check_embargo
from hft.ml.fundamentals import FiscalYear, factor_matrix
from hft.ml.fundamentals_rank import top_picks
from hft.ml.hold21 import cohort_series, hold_matrices
from hft.ml.ranker import fit_mlp, predict_mlp, rolling_std_ending
from hft.ml.xsec_features import rank_normalise

FUNDAMENTALS = ("accruals", "gp_a", "roa", "asset_growth")
PERCENTILES = tuple(f"{f}_pct" for f in FUNDAMENTALS)
PRICE_FEATURES = (
    "ret_21",
    "ret_126",
    "ret_21_skip5",
    "vol_63",
    "low_max_21",
    "dollar_volume_rank_63",
)
FEATURES = FUNDAMENTALS + PERCENTILES + PRICE_FEATURES
HOLDS = (63, 21)
FIRST_TRAIN_YEAR = 2010
TEST_YEARS = tuple(range(2013, 2023))
MIN_TRAIN_YEARS = 3
TOP = 25
MIN_NAMES = 5
GRADES = 5  # lambdarank relevance: per-date quintile of the target (plan, not the spec)
# Fixed by the pre-registration (objective, rounds, depth, learning rate); everything else
# stays at the LightGBM default (31 leaves, 20 rows per leaf, truncation level 30,
# normalised lambdas, default label gains, no bagging or feature subsampling).
GBM_PARAMS = {"num_boost_round": 400, "max_depth": 6, "learning_rate": 0.03}
GBM_SEED = 1  # without subsampling the booster does not depend on the seed
MLP_HIDDEN = (128, 64)
MLP_BATCH = 1024  # not named by the spec; fixed in the plan before any run
MLP_SEEDS = (1, 2, 3)  # not named by the spec; fixed in the plan before any run
WINSOR = (1.0, 99.0)  # MLP input winsorisation percentiles (training rows)
SHUFFLE_SEED = 0


class Panel(NamedTuple):
    """One entry per training or scored cell, ordered by bar row, then column."""

    rows: np.ndarray  # (N,) bar row d, non-decreasing
    cols: np.ndarray  # (N,) symbol column
    dates: np.ndarray  # (N,) 'YYYY-MM-DD'
    x: np.ndarray  # (N, F) float32 raw features in `FEATURES` order, NaN missing
    member: np.ndarray  # (N,) bool: in the point-in-time mask on d
    excess: dict[int, np.ndarray]  # hold -> (N,) excess return, NaN unknown

    @property
    def years(self) -> np.ndarray:
        """(N,) calendar year of each row."""
        return np.asarray(self.dates).astype("U4").astype(int)


# features ---------------------------------------------------------------------------------


def factor_matrix_by_cik(
    tables: Mapping[int, list[FiscalYear]],
    year_cik: Mapping[str, Mapping[str, int | None]],
    symbols: Sequence[str],
    dates: np.ndarray,
    factor: str,
) -> np.ndarray:
    """(D, S) point-in-time `factor`: row d of symbol s uses the fiscal table of the CIK
    assigned to (s, year of d); `factor_matrix` applies usability and staleness.

    Family J's `accruals_matrix` (scripts/accruals_extended.py) for any of the four
    fundamentals factors; a (symbol, year) without a CIK is NaN.
    """
    years = np.array([int(str(d)[:4]) for d in dates])
    out = np.full((len(dates), len(symbols)), np.nan)
    cache: dict[int, np.ndarray] = {}
    for col, symbol in enumerate(symbols):
        mapping = {int(y): c for y, c in year_cik.get(symbol, {}).items()}
        for cik in {c for c in mapping.values() if c is not None}:
            if cik not in cache:
                cache[cik] = factor_matrix({"x": tables.get(cik, [])}, ("x",), dates, factor)[:, 0]
            rows = np.isin(years, [y for y, c in mapping.items() if c == cik])
            out[rows, col] = cache[cik][rows]
    return out


def pool_percentile(
    values: np.ndarray, pool: np.ndarray, *, min_names: int = MIN_NAMES
) -> np.ndarray:
    """(D, S) per-row percentile over the pool cells with a finite value, NaN elsewhere.

    Average ties, (rank - 1) / (n - 1); a row with fewer than `min_names` such cells is NaN.
    """
    values = np.asarray(values, float)
    return rank_normalise(values[:, :, None], np.asarray(pool, bool), min_names=min_names)[:, :, 0]


def price_features(bars: Bars) -> dict[str, np.ndarray]:
    """(D, S) raw price/volume features; row d reads only bar rows strictly before d.

    `dollar_volume_63` is the raw mean dollar volume; `feature_matrices` ranks it.
    """
    closes = np.asarray(bars.closes, float)
    returns = _daily_returns(closes)
    lows = np.asarray(bars.lows, float)
    highs = np.asarray(bars.highs, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        low_max = -_rolling_ending(-lows, 21, "max") / _rolling_ending(highs, 21, "max")
    low_max[~np.isfinite(low_max)] = np.nan
    volumes = np.asarray(bars.volumes, float)
    dollar = _rolling_ending(closes * np.where(volumes > 0, volumes, np.nan), 63, "mean")
    return {
        "ret_21": _lookback_return(closes, 21, 0),
        "ret_126": _lookback_return(closes, 126, 0),
        "ret_21_skip5": _lookback_return(closes, 21, 5),
        "vol_63": rolling_std_ending(returns, 63),
        "low_max_21": low_max,
        "dollar_volume_63": dollar,
    }


def tradable_pool(bars: Bars) -> np.ndarray:
    """(D, S) bool: the name has a bar (a finite open) on the session."""
    return np.isfinite(np.asarray(bars.opens, float))


def feature_matrices(bars: Bars, fundamentals: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The 14 (D, S) feature matrices of `FEATURES`; percentiles over the tradable pool."""
    pool = tradable_pool(bars)
    prices = price_features(bars)
    out: dict[str, np.ndarray] = {}
    for factor in FUNDAMENTALS:
        out[factor] = np.asarray(fundamentals[factor], float)
        out[f"{factor}_pct"] = pool_percentile(out[factor], pool)
    for name in PRICE_FEATURES[:-1]:
        out[name] = prices[name]
    out["dollar_volume_rank_63"] = pool_percentile(prices["dollar_volume_63"], pool)
    return out


# targets and panel ------------------------------------------------------------------------


def excess_returns(bars: Bars, half_spreads: np.ndarray, mask: np.ndarray, hold: int) -> np.ndarray:
    """(D, S) open-to-open hold-`hold` return minus the point-in-time holding return.

    The holding return on d is the equal-weight gross return of the mask names with a valid
    trade (`hold_matrices` validity: both opens and costs finite), as the harness scores
    it; cells without a valid trade are NaN.
    """
    h = hold_matrices(bars, half_spreads, hold=hold)
    base = cohort_series(h.gross, h.valid & np.asarray(mask, bool))
    return np.where(h.valid, h.gross - base[:, None], np.nan)


def first_rows(dates: Sequence[str]) -> dict[int, int]:
    """Bar row of the first session of each calendar year."""
    out: dict[int, int] = {}
    for i, d in enumerate(dates):
        out.setdefault(int(str(d)[:4]), i)
    return out


def build_panel(
    bars: Bars,
    mask: np.ndarray,
    matrices: Mapping[str, np.ndarray],
    excess: Mapping[int, np.ndarray],
    *,
    first_train: int,
    first_score: int,
) -> Panel:
    """Training cells (mask and tradable, row >= `first_train`) and scored cells
    (tradable, row >= `first_score`), in row-major order."""
    pool = tradable_pool(bars)
    mask = np.asarray(mask, bool)
    day = np.arange(pool.shape[0])[:, None]
    cells = (pool & mask & (day >= first_train)) | (pool & (day >= first_score))
    r, c = np.nonzero(cells)  # row-major: by row, then column
    x = np.column_stack([np.asarray(matrices[f], float)[r, c] for f in FEATURES])
    return Panel(
        r,
        c,
        np.asarray(bars.dates).astype("U10")[r],
        x.reshape(len(r), len(FEATURES)).astype(np.float32),
        mask[r, c],
        {int(h): np.asarray(e, float)[r, c] for h, e in excess.items()},
    )


def date_groups(rows: np.ndarray) -> list[slice]:
    """Slices of equal consecutive values of the non-decreasing `rows` (one per date)."""
    rows = np.asarray(rows)
    if not len(rows):
        return []
    if np.any(np.diff(rows) < 0):
        raise ValueError("rows must be non-decreasing (panel order)")
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    ends = np.r_[starts[1:], len(rows)]
    return [slice(int(a), int(b)) for a, b in zip(starts, ends, strict=True)]


def walk_forward_splits(
    panel: Panel,
    firsts: Mapping[int, int],
    hold: int,
    *,
    years: Sequence[int] = TEST_YEARS,
    first_year: int = FIRST_TRAIN_YEAR,
    min_years: int = MIN_TRAIN_YEARS,
    embargo_sessions: int | None = None,
    label_horizon: int | None = None,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """`(year, train index, test index)` per test year for the hold-`hold` target.

    Training rows: members dated from `first_year` with a finite target whose exit row
    `d + hold` is strictly before `firsts[year]` (the year's first session). Test rows:
    every panel row dated in the year. ValueError when fewer than `min_years` years precede.

    `embargo_sessions` (default None: the purge by `hold` only, family L1's registered
    rule) also drops entries within that many sessions of the year's first session.
    When given, it must be at least `label_horizon` (if passed) and at least `hold`
    (`hft.ml.folds.check_embargo`).
    """
    if embargo_sessions is not None:
        check_embargo(embargo_sessions, label_horizon)
        check_embargo(embargo_sessions, hold)
    elif label_horizon is not None:
        check_embargo(hold, label_horizon)
    embargo = hold if embargo_sessions is None else embargo_sessions
    year_of = panel.years
    target = panel.excess[hold]
    base = panel.member & np.isfinite(target) & (year_of >= first_year)
    out = []
    for year in years:
        if year - first_year < min_years:
            raise ValueError(f"test year {year}: fewer than {min_years} training years")
        keep = (panel.rows + hold < firsts[year]) & (panel.rows + embargo < firsts[year])
        train = np.flatnonzero(base & keep)
        test = np.flatnonzero(year_of == year)
        out.append((year, train, test))
    return out


# labels -----------------------------------------------------------------------------------


def quantile_grades(values: np.ndarray, rows: np.ndarray, grades: int = GRADES) -> np.ndarray:
    """(N,) per-date relevance grade `floor(grades * (rank - 0.5) / n)` in 0..grades-1.

    Ranks use average ties over the date's finite values; NaN rows get -1.
    """
    values = np.asarray(values, float)
    out = np.full(len(values), -1, int)
    for g in date_groups(rows):
        idx = np.flatnonzero(np.isfinite(values[g]))
        if idx.size:
            rank = rankdata(values[g][idx])
            grade = np.floor(grades * (rank - 0.5) / idx.size).astype(int)
            out[g.start + idx] = np.minimum(grade, grades - 1)
    return out


def rank_targets(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(N,) per-date centred rank `(rank - 0.5) / n - 0.5` of finite values (NaN elsewhere)."""
    values = np.asarray(values, float)
    out = np.full(len(values), np.nan)
    for g in date_groups(rows):
        idx = np.flatnonzero(np.isfinite(values[g]))
        if idx.size:
            out[g.start + idx] = (rankdata(values[g][idx]) - 0.5) / idx.size - 0.5
    return out


def shuffle_within_dates(values: np.ndarray, rows: np.ndarray, seed: int = SHUFFLE_SEED):
    """(N,) values with the finite entries permuted within each date (the null target)."""
    rng = np.random.default_rng(seed)
    out = np.array(values, float)
    for g in date_groups(rows):
        idx = g.start + np.flatnonzero(np.isfinite(out[g]))
        out[idx] = out[rng.permutation(idx)]
    return out


def date_percentile(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(N,) per-date (rank - 1) / (n - 1) of finite values; a single value is 0.5."""
    values = np.asarray(values, float)
    out = np.full(len(values), np.nan)
    for g in date_groups(rows):
        idx = np.flatnonzero(np.isfinite(values[g]))
        if idx.size == 1:
            out[g.start + idx] = 0.5
        elif idx.size:
            out[g.start + idx] = (rankdata(values[g][idx]) - 1.0) / (idx.size - 1.0)
    return out


# models -----------------------------------------------------------------------------------


def fit_gbm_ranker(x: np.ndarray, labels: np.ndarray, groups: np.ndarray, *, threads: int = 1):
    """LightGBM lambdarank booster with the spec's fixed parameters; `groups` are the
    sizes of consecutive query (date) runs of `x`."""
    import lightgbm as lgb

    params = {
        "objective": "lambdarank",
        "max_depth": GBM_PARAMS["max_depth"],
        "learning_rate": GBM_PARAMS["learning_rate"],
        "seed": GBM_SEED,
        "num_threads": threads,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    data = lgb.Dataset(x, label=labels, group=groups, free_raw_data=False)
    return lgb.train(params, data, num_boost_round=GBM_PARAMS["num_boost_round"])


def gbm_walk_forward(
    panel: Panel,
    splits: list[tuple[int, np.ndarray, np.ndarray]],
    target: np.ndarray,
    *,
    threads: int = 1,
    log=None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(N,) lambdarank scores on each split's test rows (NaN elsewhere) and the per-year
    gain importances. Labels are the per-date quintile grades of `target` on the training
    rows; `log` (optional callable) receives one line per fitted year."""
    predictions = np.full(len(panel.rows), np.nan)
    gains: dict[str, np.ndarray] = {}
    for year, train, test in splits:
        labels = quantile_grades(target[train], panel.rows[train])
        if (labels < 0).any():
            raise ValueError(f"test year {year}: training rows without a target")
        _, groups = np.unique(panel.rows[train], return_counts=True)
        model = fit_gbm_ranker(panel.x[train], labels, groups, threads=threads)
        predictions[test] = model.predict(panel.x[test], num_threads=threads)
        gains[str(year)] = model.feature_importance(importance_type="gain")
        if log is not None:
            log(f"gbm {year}: train {train.size} rows / {groups.size} dates, test {test.size}")
    return predictions, gains


class Scaler(NamedTuple):
    """Per-column MLP input statistics fitted on a fold's training rows."""

    low: np.ndarray
    high: np.ndarray
    median: np.ndarray
    mean: np.ndarray
    std: np.ndarray


def fit_scaler(x: np.ndarray) -> Scaler:
    """Winsorisation bounds (`WINSOR` percentiles), median, and the mean and std after
    winsorising and imputing, per column of `x`; an all-missing column maps to 0."""
    x = np.asarray(x, float)
    f = x.shape[1]
    low, high, median, mean, std = (np.zeros(f), np.zeros(f), np.zeros(f), np.zeros(f), np.ones(f))
    for k in range(f):
        col = x[:, k]
        finite = col[np.isfinite(col)]
        if not finite.size:
            continue
        lo, hi = np.percentile(finite, WINSOR)
        med = float(np.median(np.clip(finite, lo, hi)))
        filled = np.where(np.isfinite(col), np.clip(col, lo, hi), med)
        spread = float(filled.std())
        low[k], high[k], median[k], mean[k] = lo, hi, med, float(filled.mean())
        std[k] = spread if np.isfinite(spread) and spread > 0 else 1.0
    return Scaler(low, high, median, mean, std)


def transform(scaler: Scaler, x: np.ndarray) -> np.ndarray:
    """(N, 2F) float32 MLP input: winsorised, median-imputed, z-scored columns, then the
    missing indicators (1 where the raw value is missing)."""
    x = np.asarray(x, float)
    missing = ~np.isfinite(x)
    filled = np.where(missing, scaler.median, np.clip(x, scaler.low, scaler.high))
    z = (filled - scaler.mean) / scaler.std
    return np.concatenate([z, missing.astype(float)], axis=1).astype(np.float32)


def mlp_split(
    panel: Panel, train: np.ndarray, year: int, firsts: Mapping[int, int], hold: int
) -> tuple[np.ndarray, np.ndarray]:
    """`(fit, val)` of one fold: validation = training rows dated in `year - 1`; fit =
    training rows whose exit row is before the first session of `year - 1`."""
    years = panel.years[train]
    val = train[years == year - 1]
    fit = train[panel.rows[train] + hold < firsts[year - 1]]
    if not (val.size and fit.size):
        raise ValueError(f"test year {year}: empty fit or early-stopping rows")
    return fit, val


def mlp_walk_forward(
    panel: Panel,
    splits: list[tuple[int, np.ndarray, np.ndarray]],
    target: np.ndarray,
    firsts: Mapping[int, int],
    hold: int,
    *,
    seeds: Sequence[int] = MLP_SEEDS,
    device: str = "cpu",
    log=None,
) -> tuple[np.ndarray, dict[str, list[dict]]]:
    """(N,) seed-averaged MLP scores on each split's test rows and the training logs.

    Pointwise rank regression on `rank_targets(target)`; inputs from `fit_scaler` on the
    fold's training rows; early stopping on the last training year (`mlp_split`).
    """
    predictions = np.full(len(panel.rows), np.nan)
    logs: dict[str, list[dict]] = {}
    for year, train, test in splits:
        fit, val = mlp_split(panel, train, year, firsts, hold)
        y = np.full(len(panel.rows), np.nan)
        y[train] = rank_targets(target[train], panel.rows[train])
        scaler = fit_scaler(panel.x[train])
        x_fit, x_val = transform(scaler, panel.x[fit]), transform(scaler, panel.x[val])
        x_test = transform(scaler, panel.x[test])
        total = np.zeros(len(test))
        logs[str(year)] = []
        for seed in seeds:
            model, info = fit_mlp(
                x_fit,
                y[fit],
                x_val,
                y[val],
                seed,
                device=device,
                hidden=MLP_HIDDEN,
                batch_size=MLP_BATCH,
            )
            total += predict_mlp(model, x_test, device=device)
            entry = {"seed": seed, "fit_rows": int(fit.size), "val_rows": int(val.size)}
            logs[str(year)].append(entry | info)
            if log is not None:
                log(f"mlp {year} seed {seed}: best epoch {info['best_epoch']}")
        predictions[test] = total / len(seeds)
    return predictions, logs


# evaluation helpers -----------------------------------------------------------------------


def rank_ic_by_year(
    scores: np.ndarray,
    target: np.ndarray,
    rows: np.ndarray,
    dates: np.ndarray,
    use: np.ndarray,
) -> dict[str, float]:
    """Mean per-date Spearman correlation of `scores` with `target` over `use` rows, by
    year; dates with fewer than 3 rows having both values are skipped. `all` is the mean
    over every scored date."""
    scores = np.asarray(scores, float)
    target = np.asarray(target, float)
    ok_all = np.asarray(use, bool) & np.isfinite(scores) & np.isfinite(target)
    by_year: dict[str, list[float]] = {}
    for g in date_groups(rows):
        ok = np.flatnonzero(ok_all[g])
        if ok.size < 3:
            continue
        a = rankdata(scores[g][ok])
        b = rankdata(target[g][ok])
        if a.std() == 0 or b.std() == 0:
            continue
        ic = float(np.corrcoef(a, b)[0, 1])
        by_year.setdefault(str(dates[g.start])[:4], []).append(ic)
    out = {y: float(np.mean(v)) for y, v in sorted(by_year.items())}
    every = [ic for v in by_year.values() for ic in v]
    out["all"] = float(np.mean(every)) if every else float("nan")
    return out


def score_matrix(panel: Panel, values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(D, S) matrix holding `values` on the panel cells and NaN elsewhere."""
    out = np.full(shape, np.nan)
    out[panel.rows, panel.cols] = np.asarray(values, float)
    return out


def pit_picks(score: np.ndarray, mask: np.ndarray, top: int = TOP) -> np.ndarray:
    """(D, S) bool: the `top` highest finite scores per session (lower column first on
    ties), then `& mask` (family J Amendment 1's trial construction)."""
    return top_picks(score, top) & np.asarray(mask, bool)


def panel_counts(
    panel: Panel,
    splits: Mapping[int, list[tuple[int, np.ndarray, np.ndarray]]],
    bar_dates: Sequence[str],
) -> dict:
    """Coverage before any model: rows, names per date, finite targets and missing shares
    per year, and the walk-forward sizes per hold (`splits` maps hold -> splits)."""
    years = panel.years
    groups = date_groups(panel.rows)
    starts = np.array([g.start for g in groups], int)
    sizes = np.array([g.stop - g.start for g in groups], int)
    members = np.add.reduceat(panel.member.astype(int), starts) if len(starts) else sizes
    group_year = years[starts] if len(starts) else np.empty(0, int)
    missing = ~np.isfinite(panel.x)
    out: dict = {
        "rows": len(panel.rows),
        "member_rows": int(panel.member.sum()),
        "features": list(FEATURES),
        "per_year": {},
        "walk_forward": {},
    }
    for year in sorted(set(years.tolist())):
        idx = years == year
        on = group_year == year
        member = idx & panel.member
        out["per_year"][str(year)] = {
            "dates": int(on.sum()),
            "rows": int(idx.sum()),
            "member_rows": int(member.sum()),
            "names_min": int(sizes[on].min()),
            "names_mean": float(sizes[on].mean()),
            "names_max": int(sizes[on].max()),
            "members_min": int(members[on].min()),
            "members_mean": float(members[on].mean()),
            "members_max": int(members[on].max()),
            "finite_target": {
                str(h): int((member & np.isfinite(e)).sum()) for h, e in panel.excess.items()
            },
            "missing_share": {f: float(missing[idx, k].mean()) for k, f in enumerate(FEATURES)},
            "member_missing_share": {
                f: float(missing[member, k].mean()) if member.any() else float("nan")
                for k, f in enumerate(FEATURES)
            },
        }
    bar_dates = np.asarray(bar_dates).astype(str)
    for hold, rows in splits.items():
        out["walk_forward"][str(hold)] = {
            str(y): {
                "train_rows": int(tr.size),
                "train_dates": int(np.unique(panel.rows[tr]).size),
                # split indices are ascending and the panel is date-ordered
                "first_train_date": str(panel.dates[tr[0]]) if tr.size else None,
                "last_train_date": str(panel.dates[tr[-1]]) if tr.size else None,
                "last_train_exit": (
                    str(bar_dates[int(panel.rows[tr].max()) + int(hold)]) if tr.size else None
                ),
                "test_rows": int(te.size),
                "test_member_rows": int(panel.member[te].sum()),
                "first_test_date": str(panel.dates[te[0]]) if te.size else None,
            }
            for y, tr, te in rows
        }
    return out
