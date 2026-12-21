"""Cost-aware tree models for the intraday and overnight sleeves, refit yearly.

A `SleeveSpec` names one variant: the holding horizon, how far the predicted net return
must clear the round-trip cost, an optional cap on names per day, LightGBM overrides
and a seed. `run_sleeve` trains it on the walk-forward folds of `hft.ml.folds`
(validation years 2019-2022, 21-row embargo) and scores each validation year once.

Model inputs, shape (D, S, F + 1) float32: the 21 `DAILY_FEATURES` of
`hft.ml.features.daily_frame` plus one horizon flag column (`HORIZON_FLAG`, 0.0
intraday / 1.0 overnight). The flag is constant within a spec, so it never splits a
tree; it keeps one feature schema for both horizons so boosters and configs stay
comparable.

Target: `hft.ml.labels.net_label` (gross return minus round-trip cost, as a fraction).
`frame.label` is a gross log return and is deliberately ignored. Rows with a NaN label
or `frame.valid == False` are never fitted, predicted on or traded.

Per fold: the last 15% of training days (by date) are the early-stopping set, as in
`hft.ml.train._fit_daily`. Validation-year predictions are turned into trades with
`select` (predicted net >= `margin_multiple` x decision cost, then the `top` largest), and the
sleeve's daily return is the equal-weight mean net return of the traded names
(`sleeve_daily_returns`, 0.0 on days without trades).

Unresolved exits: a selected, valid name whose realised net return is NaN (no next open
for an overnight entry: a halt, a delisting, or the final development row 2022-12-30)
stays in the book. It is counted in the day's mean at 0.0 (held at the carried mark,
never exited) and in `trades`, so knowing which names can be exited never shrinks the
denominator. `unresolved_positions` counts these per fold (`unresolved`). Earlier folds'
final rows exit at the next year's first open, which is scoring, not fitting. Holding is the equal-weight gross
return of the whole universe over the same horizon. The same predictions are re-scored
with 3x costs (`STRESS_MULTIPLE`) as a stress test.

Artifacts, under `out / variant_id(spec)` (git-ignored `artifacts/sleeves/<id>/`):

    config.json              spec, feature names, rounds, threads, fold settings
    fold-<year>.txt          LightGBM weights of the fold's booster
    fold-<year>-metrics.json `hft.ml.evaluate.report` dict plus `at_3x`, `year`,
                             `best_iteration`, `days_with_trades`, `unresolved`
    oos-daily.npy            float64 sleeve returns of every validation row, date order
    oos-dates.npy            matching 'YYYY-MM-DD' strings
    summary.json             the dict `run_sleeve` returns

Causality of the margin: `select` compares predictions with
`hft.ml.labels.decision_cost`, built only from prices known when the trade is chosen
(the open for intraday, the entry close for both overnight legs). Realised returns and
training labels use `round_trip_cost`, which prices the overnight exit at the actual
next open.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from hft.ideas.signals import Bars
from hft.ml.evaluate import deflated_sharpe, report
from hft.ml.features import DAILY_FEATURES, DailyFrame
from hft.ml.folds import HOLDOUT_START, yearly_folds
from hft.ml.labels import SleeveHorizon, decision_cost, gross_return, net_label
from hft.ml.models import train_lightgbm

HORIZON_FLAG = "horizon_overnight"
FEATURES: tuple[str, ...] = (*DAILY_FEATURES, HORIZON_FLAG)
STOP_FRACTION = 0.85  # days before this quantile fit; the rest stop early
STRESS_MULTIPLE = 3.0
FIRST_YEAR, LAST_YEAR, EMBARGO = 2019, 2022, 21
RESAMPLES = 10_000


@dataclass(frozen=True)
class SleeveSpec:
    """One sleeve variant.

    `margin_multiple` scales the cost a prediction must clear (1.0: predicted net return
    >= round-trip cost, i.e. gross edge >= 2x cost). `top` caps the names traded per day,
    highest predicted net first; None trades every name that clears the margin.
    `params` overrides `hft.ml.models.train_lightgbm` defaults.
    """

    name: str
    horizon: SleeveHorizon
    margin_multiple: float = 1.0
    top: int | None = None
    params: dict | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.top is not None and self.top <= 0:
            raise ValueError(f"top must be a positive name count or None, got {self.top}")


def _spec_dict(spec: SleeveSpec) -> dict:
    """JSON-ready spec with the horizon as its string value."""
    out = asdict(spec)
    out["horizon"] = SleeveHorizon(spec.horizon).value
    return out


def variant_id(spec: SleeveSpec) -> str:
    """First 12 hex digits of the sha256 of the spec's canonical JSON (all fields)."""
    text = json.dumps(_spec_dict(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def fit_fold(
    spec: SleeveSpec,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    threads: int,
    rounds: int = 2000,
) -> lgb.Booster:
    """Fit one booster on training days `x_train` (D, S, F) and net labels `y_train` (D, S).

    NaN labels are excluded (callers set excluded cells to NaN). Days are in date order;
    the last 15% of days with any label are the early-stopping set. `rounds` caps the
    boosting rounds (a smoke-test knob; the grid keeps the default).
    """
    keep = np.isfinite(y_train)
    days = np.flatnonzero(keep.any(axis=1))
    if len(days) < 2:
        raise ValueError("a fold needs at least two training days with labels")
    stop_from = days[int(len(days) * STOP_FRACTION)]
    fit, stop = keep.copy(), keep.copy()
    fit[stop_from:] = False
    stop[:stop_from] = False
    return train_lightgbm(
        x_train[fit],
        y_train[fit],
        x_train[stop],
        y_train[stop],
        seed=spec.seed,
        threads=threads,
        params=spec.params,
        rounds=rounds,
    )


def select(pred_net: np.ndarray, cost: np.ndarray, spec: SleeveSpec) -> np.ndarray:
    """Boolean (D, S) trades: `pred_net >= margin_multiple * cost`, NaN never selected,
    then only the `spec.top` largest predictions per day if `top` is set."""
    pred_net, cost = np.asarray(pred_net, float), np.asarray(cost, float)
    with np.errstate(invalid="ignore"):
        chosen = pred_net >= spec.margin_multiple * cost  # NaN compares False
    if spec.top is not None and spec.top < chosen.shape[1]:
        ranked = np.where(chosen, pred_net, -np.inf)
        order = np.argsort(-ranked, axis=1, kind="stable")[:, : spec.top]
        capped = np.zeros_like(chosen)
        np.put_along_axis(capped, order, True, axis=1)
        chosen &= capped
    return chosen


def sleeve_daily_returns(selected: np.ndarray, net: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(D,) equal-weight mean of `net` over selected, valid names; 0.0 on days with none.

    A held name whose `net` is not finite (no exit price) counts in the mean at 0.0.
    """
    held = np.asarray(selected, bool) & np.asarray(valid, bool)
    count = held.sum(axis=1)
    total = np.where(held & np.isfinite(net), net, 0.0).sum(axis=1)
    return np.divide(total, count, out=np.zeros(len(count)), where=count > 0)


def unresolved_positions(selected: np.ndarray, net: np.ndarray, valid: np.ndarray) -> int:
    """Number of selected, valid positions with no finite realised `net` (no exit)."""
    held = np.asarray(selected, bool) & np.asarray(valid, bool)
    return int((held & ~np.isfinite(net)).sum())


def _holding(gross: np.ndarray) -> np.ndarray:
    """(D,) NaN-aware equal-weight mean gross return; 0.0 on days with no prices."""
    finite = np.isfinite(gross)
    count = finite.sum(axis=1)
    total = np.where(finite, gross, 0.0).sum(axis=1)
    return np.divide(total, count, out=np.zeros(len(count)), where=count > 0)


def _check_inputs(bars: Bars, frame: DailyFrame, half_spreads: np.ndarray) -> np.ndarray:
    """Refuse holdout rows and misaligned inputs; return the ISO dates."""
    dates = np.asarray(bars.dates).astype(str)
    frame_dates = np.asarray(frame.dates).astype("datetime64[D]").astype(str)
    for name, values in (("bars", dates), ("frame", frame_dates)):
        if values.size and (values >= HOLDOUT_START).any():
            raise ValueError(
                f"{name} has dates on or after {HOLDOUT_START}: holdout data is reserved "
                "and sleeve training is development-only"
            )
    if dates.shape != frame_dates.shape or (dates != frame_dates).any():
        raise ValueError("bars.dates and frame.dates differ; align them before training")
    if tuple(np.asarray(frame.symbols).astype(str)) != tuple(bars.symbols):
        raise ValueError("bars.symbols and frame.symbols differ; align them before training")
    if np.shape(half_spreads) != (len(bars.symbols),):
        raise ValueError(
            f"half_spreads has shape {np.shape(half_spreads)}, expected ({len(bars.symbols)},)"
        )
    if frame.x.shape[-1] != len(DAILY_FEATURES):
        raise ValueError(
            f"frame.x has {frame.x.shape[-1]} features, expected {len(DAILY_FEATURES)}"
        )
    return dates


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


@dataclass(frozen=True)
class SleeveInputs:
    """Model inputs and realised returns for one horizon, all aligned on (days, symbols).

    `x` (D, S, F + 1) float32 features plus the horizon flag; `valid` (D, S) rows that may
    be fitted and traded; `cost` / `cost_3x` the decision costs the margin is compared with;
    `net` / `net_3x` the realised net returns at 1x and 3x costs; `target` is `net` with
    invalid rows set to NaN (the training label); `holding` the (D,) equal-weight gross
    return of the whole universe over the horizon.
    """

    x: np.ndarray
    valid: np.ndarray
    cost: np.ndarray
    cost_3x: np.ndarray
    net: np.ndarray
    net_3x: np.ndarray
    target: np.ndarray
    holding: np.ndarray


def build_inputs(
    bars: Bars, frame: DailyFrame, half_spreads: np.ndarray, horizon: SleeveHorizon
) -> SleeveInputs:
    """Assemble `SleeveInputs`; `bars` and `frame` must already be aligned by the caller.

    Per-share costs (half-cent floor, overnight fee) use the traded price from
    `bars.factors`, which `hft.ideas.harness.load_bars` fills from `1DayRaw`.
    """
    horizon = SleeveHorizon(horizon)
    valid = np.asarray(frame.valid, bool)
    flag = np.full((*frame.x.shape[:2], 1), float(horizon == SleeveHorizon.OVERNIGHT))
    net = net_label(bars, half_spreads, horizon)
    return SleeveInputs(
        x=np.concatenate([frame.x, flag], axis=-1).astype(np.float32),
        valid=valid,
        cost=decision_cost(bars, half_spreads, horizon),  # margin: prices known at entry only
        cost_3x=decision_cost(bars, half_spreads, horizon, STRESS_MULTIPLE),
        net=net,
        net_3x=net_label(bars, half_spreads, horizon, STRESS_MULTIPLE),
        target=np.where(valid, net, np.nan),
        holding=_holding(gross_return(bars, horizon)),
    )


def score_rows(
    spec: SleeveSpec,
    booster: lgb.Booster,
    inputs: SleeveInputs,
    rows: np.ndarray,
    *,
    threads: int,
    trials: int,
) -> tuple[dict, np.ndarray]:
    """Score `booster` on the boolean day mask `rows`: `(metrics, daily sleeve returns)`.

    Predictions become trades with `select` against the decision cost, the sleeve's daily
    return is the equal-weight mean net return of the traded names, and `report` compares
    it with holding. The same predictions are re-selected and re-scored at 3x costs
    (`at_3x`). Shared by `run_sleeve` (validation years) and the one-time holdout run.
    """
    valid = inputs.valid[rows]
    x_rows = inputs.x[rows]
    pred = booster.predict(x_rows.reshape(-1, x_rows.shape[-1]), num_threads=threads)
    pred = np.where(valid, pred.reshape(x_rows.shape[:2]), np.nan)
    net, net_3x, holding = inputs.net[rows], inputs.net_3x[rows], inputs.holding[rows]
    chosen = select(pred, inputs.cost[rows], spec)
    daily = sleeve_daily_returns(chosen, net, valid)
    traded = chosen & valid  # unresolved exits stay in
    chosen_3x = select(pred, inputs.cost_3x[rows], spec)
    daily_3x = sleeve_daily_returns(chosen_3x, net_3x, valid)
    traded_3x = chosen_3x & valid

    metrics = report(
        daily,
        holding,
        np.where(np.isfinite(net), net, 0.0)[traded],  # unresolved: 0.0
        trials=trials,
        resamples=RESAMPLES,
        seed=spec.seed,
    )
    metrics.update(
        best_iteration=int(booster.best_iteration),
        days_with_trades=int(traded.any(axis=1).sum()),
        unresolved=unresolved_positions(chosen, net, valid),
        at_3x={
            "total": float(np.prod(1.0 + daily_3x) - 1.0),
            "trades": int(traded_3x.sum()),
            "unresolved": unresolved_positions(chosen_3x, net_3x, valid),
            "daily_difference": float((daily_3x - holding).mean()),
        },
    )
    return metrics, daily


def run_sleeve(
    spec: SleeveSpec,
    bars: Bars,
    frame: DailyFrame,
    half_spreads: np.ndarray,
    *,
    out: Path,
    threads: int = 4,
    trials: int,
    rounds: int = 2000,
) -> dict:
    """Train and score `spec` on every walk-forward fold; write artifacts; return the summary.

    `bars` and `frame` must share dates and symbols (ValueError otherwise) and end before
    the holdout (ValueError before anything is read or written). `trials` is the number of
    variants tried so far, for the deflated Sharpe. Artifacts go to `out / variant_id(spec)`.

    Summary keys: `variant`, `folds` ({'<year>': metrics}), `mean_daily_difference`,
    `mean_sharpe`, `deflated_sharpe`, `trades`, `days_with_trades`, `unresolved`, `passed`, `weights`
    ({'fold-<year>.txt': sha256}), `oos_sha256` (of oos-daily.npy).
    """
    dates = _check_inputs(bars, frame, half_spreads)
    folds = yearly_folds(dates, first=FIRST_YEAR, last=LAST_YEAR, embargo=EMBARGO)
    horizon = SleeveHorizon(spec.horizon)
    vid = variant_id(spec)
    folder = Path(out) / vid
    folder.mkdir(parents=True, exist_ok=True)
    _write_json(
        folder / "config.json",
        {
            **_spec_dict(spec),
            "variant": vid,
            "features": list(FEATURES),
            "rounds": rounds,
            "threads": threads,
            "folds": {"first": FIRST_YEAR, "last": LAST_YEAR, "embargo": EMBARGO},
            "stress_multiple": STRESS_MULTIPLE,
        },
    )

    inputs = build_inputs(bars, frame, half_spreads, horizon)

    fold_metrics: dict[str, dict] = {}
    weights: dict[str, str] = {}
    oos_returns, oos_dates = [], []
    for fold in folds:
        booster = fit_fold(
            spec, inputs.x[fold.train], inputs.target[fold.train], threads=threads, rounds=rounds
        )
        weight_file = folder / f"fold-{fold.year}.txt"
        booster.save_model(str(weight_file))
        weights[weight_file.name] = _sha256(weight_file)

        rows = fold.validate
        metrics, daily = score_rows(spec, booster, inputs, rows, threads=threads, trials=trials)
        metrics["year"] = fold.year
        metrics = json.loads(json.dumps(metrics))  # plain JSON types, identical on reload
        _write_json(folder / f"fold-{fold.year}-metrics.json", metrics)
        fold_metrics[str(fold.year)] = metrics
        oos_returns.append(daily)
        oos_dates.append(dates[rows])

    oos = np.concatenate(oos_returns).astype(np.float64)
    np.save(folder / "oos-daily.npy", oos)
    np.save(folder / "oos-dates.npy", np.concatenate(oos_dates).astype("U10"))
    values = list(fold_metrics.values())
    mean_difference = float(np.mean([m["daily_difference"] for m in values]))
    mean_sharpe = float(np.mean([m["strategy"].get("sharpe", 0.0) for m in values]))
    deflated = deflated_sharpe(mean_sharpe, trials, len(oos))
    summary = {
        "variant": vid,
        "folds": fold_metrics,
        "mean_daily_difference": mean_difference,
        "mean_sharpe": mean_sharpe,
        "deflated_sharpe": float(deflated),
        "trades": int(sum(m["trades"] for m in values)),
        "days_with_trades": int(sum(m["days_with_trades"] for m in values)),
        "unresolved": int(sum(m["unresolved"] for m in values)),
        "passed": bool(
            mean_difference > 0 and all(m["at_3x"]["total"] > 0 for m in values) and deflated > 0.5
        ),
        "weights": weights,
        "oos_sha256": _sha256(folder / "oos-daily.npy"),
    }
    _write_json(folder / "summary.json", summary)
    return summary
