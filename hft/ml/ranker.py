"""Point-in-time cross-sectional ML ranker (family G).

Implements docs/specs/2026-12-31-ml-ranker-pit-preregistration.md. This module holds the
pure parts: the monthly panel, its percentile features, the demeaned target, the
walk-forward splits, the two fixed models (LightGBM and a small MLP), the per-date ranks
and rank IC, and the pick matrices. `scripts/sprint_ranker.py` wires them to the data.

Panel (`build_panel`): one row per (month-start session d, eligible symbol), eligible
meaning a point-in-time member (`hft.ml.membership.pit_mask`) with a finite open on d.
Every feature value of row d comes from information available before the open of d:

- price/volume (`price_features`), computed from rows strictly before d (closes, highs and
  volumes through d - 1): momentum 126/21 (`_lookback_return(closes, 126, 21)`), the
  21-session return, 63-session volatility of daily returns (ddof 1), 52-week-high
  proximity (close[d-1] / max(high[d-252..d-1])), log of the 63-session mean dollar volume
  (close x volume, non-positive volume missing) and the 21-session MAX daily return;
- fundamentals, already point in time in their own pipelines (usable from the second
  session after filing, 548-day staleness): accruals, ROA, gross profitability, asset
  growth (`hft.ml.fundamentals.factor_matrix`), net issuance over 12 months (the share
  growth `latest / year_ago - 1`, the negative of `hft.ml.issuance.issuance_matrix`), and
  book-to-market, earnings yield and free-cash-flow yield (`hft.ml.value_ratios`, market
  cap at close[d-1]).

Each feature is percentile-ranked among that date's panel rows ((rank - 1) / (n - 1),
average ranks for ties); a missing value becomes 0.5 and its `<feature>_missing`
indicator is 1. A feature with fewer than `MIN_NAMES` finite values on a date is missing
for every row of that date. The model input is the percentiles then the indicators.

Target: the open-to-open return from d to d + 21 minus the mean of that return over the
date's rows with a finite one (NaN when the exit open is missing or past the data).

Walk-forward (`walk_forward_splits`): for test year Y, training rows are those with a
finite target whose exit row d + 21 lies strictly before the first session of Y (the
first decision of Y), so no training target is realised at or after it; test rows are
every panel row dated in Y. Seeds 1..5 are averaged per row.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import rankdata, spearmanr

from hft.ideas.signals import Bars, _daily_returns, _lookback_return, _rolling_ending
from hft.ml.folds import EMBARGO_SESSIONS, check_embargo

PRICE_FEATURES = (
    "mom_126_21",
    "ret_21",
    "vol_63",
    "high52",
    "log_dollar_vol_63",
    "low_max_21",
)
FUNDAMENTAL_FEATURES = (
    "accruals",
    "roa",
    "gp_a",
    "asset_growth",
    "net_issuance",
    "btm",
    "ep",
    "fcfp",
)
FEATURES = PRICE_FEATURES + FUNDAMENTAL_FEATURES
HORIZON = 21
TEST_YEARS = (2018, 2019, 2020, 2021, 2022)
SEEDS = (1, 2, 3, 4, 5)
MIN_NAMES = 5
# Fixed by the pre-registration; never searched. "400 trees" is num_boost_round and
# "min 50 leaves" is read as LightGBM's min_data_in_leaf (at least 50 rows per leaf);
# num_leaves stays at its default 31 (depth 4 caps a tree at 16 leaves). No bagging.
GBM_PARAMS = {
    "num_boost_round": 400,
    "max_depth": 4,
    "learning_rate": 0.03,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
}
MLP_HIDDEN = 64
MLP_DROPOUT = 0.2
MLP_LR = 1e-3
MLP_EPOCHS = 30
MLP_BATCH = 256  # not named by the spec; fixed here before any run


class Panel(NamedTuple):
    """Monthly cross-sections, one entry per (month-start session, eligible symbol)."""

    rows: np.ndarray  # (N,) bar row index d
    cols: np.ndarray  # (N,) symbol column
    dates: np.ndarray  # (N,) 'YYYY-MM-DD'
    raw: np.ndarray  # (N, F) raw feature values (NaN missing)
    x: np.ndarray  # (N, 2F) float32: percentiles (0.5 when missing) then missing indicators
    forward: np.ndarray  # (N,) open[d+21] / open[d] - 1, NaN when unknown
    target: np.ndarray  # (N,) forward minus the date's mean forward

    @property
    def years(self) -> np.ndarray:
        """(N,) calendar year of each row."""
        return np.array([int(str(d)[:4]) for d in self.dates])


def month_start_rows(dates: Sequence[str]) -> np.ndarray:
    """Indices of the first session of every calendar month in `dates` (sorted ISO strings)."""
    months = [str(d)[:7] for d in dates]
    return np.array([i for i, m in enumerate(months) if i == 0 or m != months[i - 1]], int)


def rolling_std_ending(values: np.ndarray, window: int) -> np.ndarray:
    """Per row d, the sample std (ddof 1) of rows d-window..d-1; NaN if any is missing."""
    out = np.full(values.shape, np.nan)
    if len(values) < window + 1:
        return out
    windows = sliding_window_view(values, window, axis=0)
    stat = windows.std(axis=-1, ddof=1)
    out[window:] = stat[: len(values) - window]
    return out


def price_features(bars: Bars) -> dict[str, np.ndarray]:
    """(D, S) price/volume features; row d reads only bar rows strictly before d."""
    closes = np.asarray(bars.closes, float)
    returns = _daily_returns(closes)
    days = len(closes)
    high52 = np.full(closes.shape, np.nan)
    if days > 252:
        peak = _rolling_ending(np.asarray(bars.highs, float), 252, "max")
        with np.errstate(divide="ignore", invalid="ignore"):
            high52[252:] = closes[251 : days - 1] / peak[252:]
    volumes = np.asarray(bars.volumes, float)
    dollar = _rolling_ending(closes * np.where(volumes > 0, volumes, np.nan), 63, "mean")
    with np.errstate(divide="ignore", invalid="ignore"):
        log_dollar = np.where(dollar > 0, np.log(dollar), np.nan)
    return {
        "mom_126_21": _lookback_return(closes, 126, 21),
        "ret_21": _lookback_return(closes, 21, 0),
        "vol_63": rolling_std_ending(returns, 63),
        "high52": high52,
        "log_dollar_vol_63": log_dollar,
        "low_max_21": _rolling_ending(returns, 21, "max"),
    }


def forward_returns(opens: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """(D, S) open[d + horizon] / open[d] - 1; NaN past the data or without both opens."""
    opens = np.asarray(opens, float)
    out = np.full(opens.shape, np.nan)
    if len(opens) > horizon:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:-horizon] = opens[horizon:] / opens[:-horizon] - 1.0
    out[~np.isfinite(out)] = np.nan
    return out


def _groups(dates: np.ndarray) -> Iterator[np.ndarray]:
    """Index arrays of the rows sharing each date, in date order."""
    dates = np.asarray(dates)
    for day in np.unique(dates):
        yield np.flatnonzero(dates == day)


def percentile_with_missing(
    values: np.ndarray, dates: np.ndarray, *, min_names: int = MIN_NAMES
) -> tuple[np.ndarray, np.ndarray]:
    """Per-date percentiles of a (N,) column and its missing indicator.

    Finite values on a date with at least `min_names` of them rank to (rank - 1) / (n - 1)
    (ties averaged; a single-name date would divide by zero, so it is below any floor >= 2).
    Every other row gets 0.5 and indicator 1.
    """
    values = np.asarray(values, float)
    pct = np.full(values.shape, 0.5)
    missing = np.ones(values.shape)
    for idx in _groups(dates):
        finite = idx[np.isfinite(values[idx])]
        if finite.size >= max(min_names, 2):
            pct[finite] = (rankdata(values[finite]) - 1.0) / (finite.size - 1.0)
            missing[finite] = 0.0
    return pct, missing


def demean_by_date(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """(N,) values minus the mean of the finite values on the same date (NaN stays NaN)."""
    values = np.asarray(values, float)
    out = np.full(values.shape, np.nan)
    for idx in _groups(dates):
        finite = idx[np.isfinite(values[idx])]
        if finite.size:
            out[finite] = values[finite] - values[finite].mean()
    return out


def build_panel(
    bars: Bars,
    eligible: np.ndarray,
    matrices: dict[str, np.ndarray],
    rows: np.ndarray,
    *,
    features: Sequence[str] = FEATURES,
    horizon: int = HORIZON,
) -> Panel:
    """The monthly panel on decision rows `rows` over `eligible` (D, S) cells.

    `matrices` maps each feature name to its (D, S) point-in-time values (the caller adds
    `price_features(bars)` and the fundamentals). Eligible cells also need a finite open
    on d. Rows are ordered by date, then column.
    """
    eligible = np.asarray(eligible, bool) & np.isfinite(np.asarray(bars.opens, float))
    rr, cc = [], []
    for d in np.asarray(rows, int):
        cols = np.flatnonzero(eligible[d])
        rr.append(np.full(cols.size, d))
        cc.append(cols)
    r = np.concatenate(rr) if rr else np.empty(0, int)
    c = np.concatenate(cc) if cc else np.empty(0, int)
    dates = np.asarray(bars.dates).astype("U10")[r]
    raw = np.column_stack([np.asarray(matrices[f], float)[r, c] for f in features])
    raw = raw.reshape(len(r), len(features))
    pct = np.empty(raw.shape)
    missing = np.empty(raw.shape)
    for k in range(raw.shape[1]):
        pct[:, k], missing[:, k] = percentile_with_missing(raw[:, k], dates)
    forward = forward_returns(bars.opens, horizon)[r, c]
    x = np.concatenate([pct, missing], axis=1).astype(np.float32)
    return Panel(r, c, dates, raw, x, forward, demean_by_date(forward, dates))


def walk_forward_splits(
    panel: Panel,
    first_rows: dict[int, int],
    *,
    years: Sequence[int] = TEST_YEARS,
    horizon: int = HORIZON,
    embargo_sessions: int | None = None,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """`(year, train index, test index)` per test year.

    `first_rows[Y]` is the bar row of the first session of Y. Training rows have a finite
    target, an exit row `d + horizon` strictly before it and an entry row `d` more than
    the embargo before it; test rows are dated in Y. `horizon` is the label horizon.
    `embargo_sessions=None` (default) uses `EMBARGO_SESSIONS` (21) without a check, which
    reproduces family G's splits; an explicit embargo shorter than `horizon` raises
    ValueError (`hft.ml.folds.check_embargo`).
    """
    if embargo_sessions is None:
        embargo_sessions = EMBARGO_SESSIONS
    else:
        check_embargo(embargo_sessions, horizon)
    year_of = panel.years
    out = []
    for year in years:
        first = first_rows[year]
        keep = (panel.rows + horizon < first) & (panel.rows + embargo_sessions < first)
        train = np.flatnonzero(np.isfinite(panel.target) & keep)
        test = np.flatnonzero(year_of == year)
        out.append((year, train, test))
    return out


def fit_gbm(x: np.ndarray, y: np.ndarray, seed: int, *, threads: int = 1):
    """LightGBM booster (native API, L2 regression) with the spec's fixed parameters."""
    import lightgbm as lgb

    params = {
        "objective": "regression",
        **{k: v for k, v in GBM_PARAMS.items() if k != "num_boost_round"},
        "seed": seed,
        "num_threads": threads,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    data = lgb.Dataset(x, label=y, free_raw_data=False)
    return lgb.train(params, data, num_boost_round=GBM_PARAMS["num_boost_round"])


def _mlp(inputs: int, hidden: Sequence[int] = (MLP_HIDDEN, MLP_HIDDEN)):
    """The fixed MLP: ReLU hidden layers of `hidden` widths, dropout 0.2 after each.

    The default (64, 64) is family G's network; family L1 passes (128, 64).
    """
    from torch import nn

    layers: list = []
    width = inputs
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(MLP_DROPOUT)]
        width = size
    return nn.Sequential(*layers, nn.Linear(width, 1))


def fit_mlp(
    x: np.ndarray,
    y: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    *,
    device: str = "cpu",
    hidden: Sequence[int] = (MLP_HIDDEN, MLP_HIDDEN),
    batch_size: int = MLP_BATCH,
) -> tuple[object, dict]:
    """Train the MLP on (x, y) with MSE and Adam for up to `MLP_EPOCHS` epochs.

    Early stopping: the weights of the epoch with the lowest validation MSE on
    (x_val, y_val) (the last training year) are kept. Returns the model and a log.
    `hidden` and `batch_size` default to family G's fixed (64, 64) and 256.
    """
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = _mlp(x.shape[1], hidden).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    xv = torch.as_tensor(x_val, dtype=torch.float32, device=device)
    yv = torch.as_tensor(y_val, dtype=torch.float32, device=device)
    best, best_epoch, best_state, losses = float("inf"), -1, None, []
    for epoch in range(MLP_EPOCHS):
        model.train()
        order = rng.permutation(len(x))
        for start in range(0, len(order), batch_size):
            batch = torch.as_tensor(order[start : start + batch_size], device=device)
            optimiser.zero_grad()
            loss = torch.mean((model(xt[batch]).squeeze(-1) - yt[batch]) ** 2)
            loss.backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            val = float(torch.mean((model(xv).squeeze(-1) - yv) ** 2))
        losses.append(val)
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch + 1, "best_val_mse": best, "val_mse": losses}


def predict_mlp(model, x: np.ndarray, *, device: str = "cpu") -> np.ndarray:
    """(N,) MLP predictions in eval mode."""
    import torch

    with torch.no_grad():
        xt = torch.as_tensor(x, dtype=torch.float32, device=device)
        return model(xt).squeeze(-1).cpu().numpy().astype(float)


def shuffle_within_date(values: np.ndarray, dates: np.ndarray, seed: int = 0) -> np.ndarray:
    """(N,) values with the finite entries permuted within each date (the null model)."""
    rng = np.random.default_rng(seed)
    out = np.array(values, float)
    for idx in _groups(dates):
        finite = idx[np.isfinite(out[idx])]
        out[finite] = out[rng.permutation(finite)]
    return out


def date_ranks(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """(N,) per-date percentile of finite values (NaN elsewhere; no floor)."""
    values = np.asarray(values, float)
    out = np.full(values.shape, np.nan)
    for idx in _groups(dates):
        finite = idx[np.isfinite(values[idx])]
        if finite.size == 1:
            out[finite] = 0.5
        elif finite.size:
            out[finite] = (rankdata(values[finite]) - 1.0) / (finite.size - 1.0)
    return out


def rank_ic_by_year(predictions: np.ndarray, panel: Panel) -> dict[str, float]:
    """Mean per-date Spearman correlation of predictions with the target, by year.

    Dates with fewer than 3 rows having both values are skipped; years without a
    prediction are absent. The key `all` is the mean over every scored date.
    """
    predictions = np.asarray(predictions, float)
    by_year: dict[str, list[float]] = {}
    for idx in _groups(panel.dates):
        ok = idx[np.isfinite(predictions[idx]) & np.isfinite(panel.target[idx])]
        if ok.size < 3:
            continue
        ic = spearmanr(predictions[ok], panel.target[ok]).statistic
        if np.isfinite(ic):
            by_year.setdefault(str(panel.dates[ok[0]])[:4], []).append(float(ic))
    out = {y: float(np.mean(v)) for y, v in sorted(by_year.items())}
    every = [ic for v in by_year.values() for ic in v]
    out["all"] = float(np.mean(every)) if every else float("nan")
    return out


def score_matrix(panel: Panel, values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(D, S) matrix holding `values` on the panel cells and NaN elsewhere."""
    out = np.full(shape, np.nan)
    out[panel.rows, panel.cols] = np.asarray(values, float)
    return out


def ranker_picks(panel: Panel, values: np.ndarray, shape: tuple[int, int], top: int) -> np.ndarray:
    """(D, S) bool: per panel date, the `top` rows with the largest finite values.

    Only panel cells (eligible members on month-start rows) can be picked; ties go to the
    lower column (`hft.ml.fundamentals_rank.top_picks`).
    """
    from hft.ml.fundamentals_rank import top_picks

    return top_picks(score_matrix(panel, values, shape), top)


def gbm_walk_forward(
    panel: Panel,
    splits: list[tuple[int, np.ndarray, np.ndarray]],
    target: np.ndarray,
    *,
    seeds: Sequence[int] = SEEDS,
    threads: int = 1,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(N,) seed-averaged LightGBM predictions on each split's test rows (NaN elsewhere)
    and the per-year gain importances (summed over seeds, (2F,) per year)."""
    predictions = np.full(len(panel.rows), np.nan)
    gains: dict[str, np.ndarray] = {}
    for year, train, test in splits:
        total = np.zeros(len(test))
        gain = np.zeros(panel.x.shape[1])
        for seed in seeds:
            model = fit_gbm(panel.x[train], target[train], seed, threads=threads)
            total += model.predict(panel.x[test])
            gain += model.feature_importance(importance_type="gain")
        predictions[test] = total / len(seeds)
        gains[str(year)] = gain
    return predictions, gains


def mlp_walk_forward(
    panel: Panel,
    splits: list[tuple[int, np.ndarray, np.ndarray]],
    target: np.ndarray,
    *,
    seeds: Sequence[int] = SEEDS,
    device: str = "cpu",
) -> tuple[np.ndarray, dict[str, list[dict]]]:
    """(N,) seed-averaged MLP predictions on each split's test rows and the training logs.

    The early-stopping set of test year Y is the training rows dated in Y - 1 (the last
    training year); the network fits the earlier training rows.
    """
    predictions = np.full(len(panel.rows), np.nan)
    years = panel.years
    logs: dict[str, list[dict]] = {}
    for year, train, test in splits:
        val = train[years[train] == year - 1]
        fit = train[years[train] < year - 1]
        if not (val.size and fit.size):
            raise ValueError(f"test year {year}: empty fit or early-stopping rows")
        total = np.zeros(len(test))
        logs[str(year)] = []
        for seed in seeds:
            model, log = fit_mlp(
                panel.x[fit], target[fit], panel.x[val], target[val], seed, device=device
            )
            total += predict_mlp(model, panel.x[test], device=device)
            logs[str(year)].append({"seed": seed, "fit_rows": int(fit.size), **log})
        predictions[test] = total / len(seeds)
    return predictions, logs
