"""Minute-bar sequence sleeve: walk-forward training, trade simulation and summary.

Pre-registered in `docs/specs/2026-12-25-minute-sequence-sleeve-design.md`; the constants
here are binding. Each variant is a `SeqSpec` (model, horizon H, gate k). Per validation
year (2019-2022) one model per (model, horizon) is fit on all earlier development sessions
minus a 21-session embargo, early-stopped on the last 15% of those sessions by date, and
scored once on the validation year. The gates share that fit (the weights are cached under
`out/fits/`). Trading: at decision minute m with no open position, enter at `open[m+1]`
when `pred >= k * c * rt_cost_bp`, leave at `open[m+1+H]`, at most two round trips per
symbol-session, net = gross log return in bp minus `c * rt_cost_bp` (c = 1, or 3 under
stress). Artifacts follow `hft.ml.sleeve_train`:

    out/<variant>/config.json, fold-<year>-metrics.json, oos-daily.npy (float64, fractional
    daily returns), oos-dates.npy ('U10'), summary.json; out/summary.json from `summarize`.

Nothing is frozen or deployed here; `summarize` only reports. Only development years are
ever loaded (`seq_data.load_symbol_minutes` refuses the holdout and reserved sessions).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn

from ..ideas.harness import append_ledger_row, ledger_trials
from .evaluate import deflated_sharpe, report
from .models import MinuteCNN, MinuteGRU
from .rl_env import CHANNEL_SCALE
from .rl_train import pbo
from .seq_data import (
    LOOKBACK,
    MAX_TRADES_PER_SESSION,
    TRAIN_SAMPLES_PER_SESSION,
    SymbolMinutes,
    decision_minutes,
    gather_windows,
    load_symbol_minutes,
    sample_training_points,
)
from .sleeve_search import LEDGER, PBO_BLOCKS, PBO_LIMIT, oos_matrix, universe_symbols
from .sleeve_train import RESAMPLES, STOP_FRACTION, STRESS_MULTIPLE

TRIALS_PRIOR = 292  # idea-ledger trials on 2026-12-25 (the spec's "292 + 8 = 300")
FIRST_TRAIN_YEAR = 2016
FOLDS = (2019, 2020, 2021, 2022)
SMOKE_FOLDS = (2021, 2022)
SMOKE_LOOKBACK = LOOKBACK
EMBARGO_SESSIONS = 21
HUBER_DELTA = 50.0  # bp
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 2
RANDOM_DRAWS = 20
MODELS = {"gru": MinuteGRU, "cnn": MinuteCNN}
CHANNELS = 5
EASTERN = ZoneInfo("America/New_York")  # ledger rows carry the market date


@dataclass(frozen=True)
class SeqSpec:
    """One pre-registered variant; `gate` is the multiple of the round-trip cost to enter."""

    model: str
    horizon: int
    gate: float
    lookback: int = LOOKBACK
    width: int = 64
    epochs: int = 8
    batch: int = 2048
    seed: int = 0

    @property
    def variant_id(self) -> str:
        """First 12 hex digits of the sha256 of the spec's sorted JSON."""
        text = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    @property
    def name(self) -> str:
        return f"seq-{self.model}-h{self.horizon}-k{self.gate:.1f}"

    def fit_key(self) -> str:
        """Identity of the trained model, shared by variants that differ only in `gate`."""
        fields = asdict(self)
        fields.pop("gate")
        text = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:12]


GRID: tuple[SeqSpec, ...] = tuple(
    SeqSpec(m, h, k) for m in ("gru", "cnn") for h in (15, 60) for k in (1.0, 2.0)
)


@dataclass(frozen=True)
class Trade:
    """One round trip: entry and exit minutes (opens) and the net return in bp."""

    entry_minute: int
    exit_minute: int
    net_bp: float


# Folds ----------------------------------------------------------------------------------


def all_sessions(data: Sequence[SymbolMinutes]) -> np.ndarray:
    """Sorted union of every symbol's session dates."""
    return np.unique(np.concatenate([np.asarray(sm.dates, "U10") for sm in data]))


def fold_sessions(sessions: np.ndarray, year: int):
    """`(train, stop, validate)` date arrays for validation `year`.

    Train + stop = sessions from `FIRST_TRAIN_YEAR` to `year - 1` minus the last
    `EMBARGO_SESSIONS`; stop = the last `1 - STOP_FRACTION` of those by date.
    """
    sessions = np.sort(np.asarray(sessions, "U10"))
    years = np.array([int(d[:4]) for d in sessions])
    before = sessions[(years >= FIRST_TRAIN_YEAR) & (years < year)]
    usable = before[: max(len(before) - EMBARGO_SESSIONS, 0)]
    cut = int(np.floor(STOP_FRACTION * len(usable)))
    return usable[:cut], usable[cut:], sessions[years == year]


# Training -------------------------------------------------------------------------------


def build_model(spec: SeqSpec) -> nn.Module:
    """The spec's minute model on the 5 channels."""
    return MODELS[spec.model](channels=CHANNELS, width=spec.width)


def _points(data, sessions, horizon, per_session, rng):
    """Concatenated `(symbol index, row, minute, y)` training points in `sessions`."""
    wanted = set(np.asarray(sessions).tolist())
    parts = []
    for i, sm in enumerate(data):
        rows = np.flatnonzero([d in wanted for d in sm.dates.tolist()])
        r, m, y = sample_training_points(sm, rows, horizon, per_session, rng)
        parts.append((np.full(len(r), i), r, m, y))
    if not parts:
        return (np.empty(0, np.int64),) * 3 + (np.empty(0),)
    return tuple(np.concatenate(p) for p in zip(*parts, strict=True))


def scaled_windows(channels, rows, minutes, lookback) -> np.ndarray:
    """`gather_windows` times the fixed, non-fitted `rl_env.CHANNEL_SCALE` per channel.

    Used for both training and prediction so the two see identical inputs (returns and
    VWAP distance are ~1e-3 and the gap ~1e-2 unscaled, which fp16 autocast would squash).
    """
    return gather_windows(channels, rows, minutes, lookback) * CHANNEL_SCALE


def _windows(data, points, index, lookback) -> np.ndarray:
    """Windows for the points at `index`, gathered per symbol on the fly."""
    sym, rows, minutes = (p[index] for p in points[:3])
    out = np.empty((len(index), lookback, CHANNELS), np.float32)
    for s in np.unique(sym):
        pick = sym == s
        out[pick] = scaled_windows(data[s].channels, rows[pick], minutes[pick], lookback)
    return out


def fit_fold(
    spec: SeqSpec,
    data: list[SymbolMinutes],
    train_sessions,
    stop_sessions,
    *,
    device: str,
    rng: np.random.Generator,
    per_session: int = TRAIN_SAMPLES_PER_SESSION,
) -> nn.Module:
    """Fit one model on `train_sessions`, early-stopped by Huber loss on `stop_sessions`.

    Returns the best-epoch model in eval mode. Only rows dated in the two session sets are
    ever gathered; AMP is used only on CUDA.
    """
    torch.manual_seed(spec.seed)
    train = _points(data, train_sessions, spec.horizon, per_session, rng)
    stop = _points(data, stop_sessions, spec.horizon, per_session, rng)
    model = build_model(spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.HuberLoss(delta=HUBER_DELTA)
    cuda = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    def batches(points, order):
        for start in range(0, len(order), spec.batch):
            index = order[start : start + spec.batch]
            x = torch.from_numpy(_windows(data, points, index, spec.lookback)).to(device)
            y = torch.as_tensor(points[3][index], dtype=torch.float32, device=device)
            yield x, y

    def stop_loss() -> float:
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", enabled=cuda):
            for x, y in batches(stop, np.arange(len(stop[3]))):
                total += float(loss_fn(model(x).float(), y)) * len(y)
                count += len(y)
        return total / count if count else float("inf")

    best, best_state, waited = float("inf"), None, 0
    for _ in range(spec.epochs):
        model.train()
        for x, y in batches(train, rng.permutation(len(train[3]))):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cuda):
                loss = loss_fn(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        current = stop_loss()
        if current < best or best_state is None:
            best, waited = current, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval()


def predict_session(
    model: nn.Module,
    sm: SymbolMinutes,
    row: int,
    horizon: int,
    *,
    device,
    lookback: int = LOOKBACK,
):
    """Predicted net bp at each of the session's decision minutes (`lookback`-minute windows,
    the spec's value for the model)."""
    minutes = decision_minutes(int(sm.last_minute[row]), horizon)
    if not len(minutes):
        return np.empty(0)
    x = scaled_windows(sm.channels, np.full(len(minutes), row), minutes, lookback)
    with torch.no_grad():
        return model(torch.from_numpy(x).to(device)).float().cpu().numpy().astype(np.float64)


# Simulation -----------------------------------------------------------------------------


def simulate_session(
    preds,
    minutes,
    sm: SymbolMinutes,
    row: int,
    horizon: int,
    gate: float,
    cost_multiple: float = 1.0,
    stats: dict | None = None,
) -> list[Trade]:
    """Non-overlapping long round trips in one symbol-session (at most two).

    Enters when `pred >= gate * cost_multiple * rt_cost_bp` and both the entry open and the
    exit open (`horizon` minutes later, not past `last_minute`) exist. When `stats` is
    given, `stats["skipped_no_exit"]` counts qualifying entries dropped for a missing open
    or an exit past `last_minute`.
    """
    cost = float(sm.rt_cost_bp[row])
    if not np.isfinite(cost):
        return []
    threshold = gate * cost_multiple * cost
    last = int(sm.last_minute[row])
    trades: list[Trade] = []
    free_at = 0  # first minute whose open may start a new position
    for pred, minute in zip(np.asarray(preds), np.asarray(minutes), strict=True):
        if len(trades) >= MAX_TRADES_PER_SESSION:
            break
        entry, leave = int(minute) + 1, int(minute) + 1 + horizon
        if entry < free_at or not pred >= threshold:
            continue
        a = float(sm.open[row, entry])
        b = float(sm.open[row, leave]) if leave <= last else np.nan
        if not (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0):
            if stats is not None:
                stats["skipped_no_exit"] = stats.get("skipped_no_exit", 0) + 1
            continue
        trades.append(Trade(entry, leave, 1e4 * np.log(b / a) - cost * cost_multiple))
        free_at = leave
    return trades


def daily_series(trades_by_symbol_session: dict, sessions) -> np.ndarray:
    """Fractional daily returns: per session, the mean over symbols that traded of the
    symbol's summed net bp, divided by 1e4; 0 when nothing traded."""
    index = {d: i for i, d in enumerate(np.asarray(sessions).tolist())}
    sums = np.zeros(len(index))
    counts = np.zeros(len(index))
    for (_, day), trades in trades_by_symbol_session.items():
        if trades and day in index:
            sums[index[day]] += sum(t.net_bp for t in trades)
            counts[index[day]] += 1
    return np.where(counts > 0, sums / np.maximum(counts, 1), 0.0) / 1e4


def holding_series(data: Sequence[SymbolMinutes], sessions) -> np.ndarray:
    """Equal-weight open-to-close return before costs: first finite open to
    `open[last_minute]` (or the last finite open up to it), averaged over symbols.

    It ends at `open[last_minute]`, five minutes before the close, and uses simple returns
    while the strategy sums log returns: a slight bias against the strategy.
    """
    index = {d: i for i, d in enumerate(np.asarray(sessions).tolist())}
    sums = np.zeros(len(index))
    counts = np.zeros(len(index))
    for sm in data:
        for row, day in enumerate(sm.dates.tolist()):
            if day not in index:
                continue
            prices = sm.open[row, : int(sm.last_minute[row]) + 1].astype(np.float64)
            good = np.flatnonzero(np.isfinite(prices) & (prices > 0))
            if len(good) < 2:
                continue
            sums[index[day]] += prices[good[-1]] / prices[good[0]] - 1
            counts[index[day]] += 1
    return np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)


def _tradeable(sm: SymbolMinutes, row: int, minute: int, horizon: int) -> bool:
    """Whether a long entered after `minute` has finite entry and exit opens in time."""
    entry, leave = minute + 1, minute + 1 + horizon
    if leave > int(sm.last_minute[row]):
        return False
    a, b = sm.open[row, entry], sm.open[row, leave]
    return bool(np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0)


def _random_matched(data, trades, horizon, sessions, rng) -> tuple[np.ndarray, float]:
    """Random non-overlapping tradeable decision minutes with the model's trade count per
    symbol-session, realised at 1x costs; returns the daily series averaged over
    `RANDOM_DRAWS` draws and the mean trade count per draw."""
    lookup = {sm.symbol: sm for sm in data}
    rows = {sm.symbol: {d: r for r, d in enumerate(sm.dates.tolist())} for sm in data}
    total, count = np.zeros(len(sessions)), 0
    for _ in range(RANDOM_DRAWS):
        drawn = {}
        for (symbol, day), done in trades.items():
            if not done:
                continue
            sm, row = lookup[symbol], rows[symbol][day]
            chosen: list[int] = []
            for minute in rng.permutation(decision_minutes(int(sm.last_minute[row]), horizon)):
                if len(chosen) == len(done):
                    break
                m = int(minute)
                if _tradeable(sm, row, m, horizon) and all(abs(m - c) >= horizon for c in chosen):
                    chosen.append(m)
            pick = np.sort(np.array(chosen, np.int64))
            drawn[(symbol, day)] = simulate_session(
                np.ones(len(pick)), pick, sm, row, horizon, gate=-np.inf
            )
            count += len(drawn[(symbol, day)])
        total += daily_series(drawn, sessions)
    return total / RANDOM_DRAWS, count / RANDOM_DRAWS


# Variants -------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def passes(summary: dict) -> bool:
    """Sleeve rule: mean daily difference > 0, every fold's 3x total > 0, DSR > 0.5."""
    folds = list(summary["folds"].values())
    return bool(
        summary["mean_daily_difference"] > 0
        and folds
        and all(f["at_3x"]["total"] > 0 for f in folds)
        and summary["deflated_sharpe"] > 0.5
    )


def data_fingerprint(data: Sequence[SymbolMinutes]) -> str:
    """sha256 of the sorted symbols and each symbol's session dates."""
    digest = hashlib.sha256()
    for sm in sorted(data, key=lambda sm: sm.symbol):
        digest.update(sm.symbol.encode() + b"\0" + "\n".join(sm.dates.tolist()).encode())
    return digest.hexdigest()


def _fold_model(spec, data, year, sessions, out, device, per_session, log=print):
    """Fit (or reload the cached) model for `spec` and fold `year`; returns model, info.

    The cache is keyed by `spec.fit_key()` and checked against a sidecar JSON (symbols,
    data fingerprint, per_session, seed, lookback); any mismatch refits.
    """
    path = out / "fits" / f"{spec.fit_key()}-{year}.pt"
    sidecar = path.with_suffix(".json")
    fingerprint = {
        "symbols": sorted(sm.symbol for sm in data),
        "data_sha256": data_fingerprint(data),
        "per_session": per_session,
        "seed": spec.seed,
        "lookback": spec.lookback,
    }
    model = build_model(spec).to(device)
    started = time.monotonic()
    cached = path.exists() and sidecar.exists() and json.loads(sidecar.read_text()) == fingerprint
    if cached:
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
    else:
        if path.exists():
            log(f"{path.name}: cached fit has a different fingerprint, refitting")
        train, stop, _ = fold_sessions(sessions, year)
        rng = np.random.default_rng([spec.seed, year])
        model = fit_fold(spec, data, train, stop, device=device, rng=rng, per_session=per_session)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
        _write_json(sidecar, fingerprint)
    cuda = str(device).startswith("cuda")
    info = {
        "torch_version": torch.__version__,
        "device": str(device),
        "cudnn_deterministic": bool(cuda and torch.backends.cudnn.deterministic),
        "wall_seconds": time.monotonic() - started,
        "fit_cached": cached,
        "weights": path.name,
        "weights_sha256": _sha256(path),
    }
    return model, info


def run_variant(
    spec: SeqSpec,
    data: list[SymbolMinutes],
    *,
    out: Path,
    device: str,
    trials: int,
    folds: Sequence[int] = FOLDS,
    per_session: int = TRAIN_SAMPLES_PER_SESSION,
) -> dict:
    """Walk-forward train and score one variant; writes the sleeve artifact layout."""
    out = Path(out)
    seed = spec.seed
    if str(device).startswith("cuda"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    folder = out / spec.variant_id
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    _write_json(
        folder / "config.json",
        {
            **asdict(spec),
            "variant": spec.variant_id,
            "name": spec.name,
            "folds": list(folds),
            "embargo_sessions": EMBARGO_SESSIONS,
            "stop_fraction": STOP_FRACTION,
            "stress_multiple": STRESS_MULTIPLE,
            "per_session": per_session,
            "symbols": [sm.symbol for sm in data],
            "trials": trials,
            "factor_fallback_sessions": sum(sm.factor_fallbacks for sm in data),
        },
    )
    sessions = all_sessions(data)
    fold_metrics, oos_returns, oos_dates = {}, [], []
    for year in sorted(folds):
        model, info = _fold_model(spec, data, year, sessions, out, device, per_session)
        _, _, validate = fold_sessions(sessions, year)
        wanted = set(validate.tolist())
        one, three, stats = {}, {}, {"skipped_no_exit": 0}
        for sm in data:
            for row in np.flatnonzero([d in wanted for d in sm.dates.tolist()]).tolist():
                minutes = decision_minutes(int(sm.last_minute[row]), spec.horizon)
                preds = predict_session(
                    model, sm, row, spec.horizon, device=device, lookback=spec.lookback
                )
                key = (sm.symbol, str(sm.dates[row]))
                one[key] = simulate_session(
                    preds, minutes, sm, row, spec.horizon, spec.gate, stats=stats
                )
                three[key] = simulate_session(
                    preds, minutes, sm, row, spec.horizon, spec.gate, STRESS_MULTIPLE
                )
        daily = daily_series(one, validate)
        stressed = daily_series(three, validate)
        hold = holding_series(data, validate)
        nets = np.array([t.net_bp for ts in one.values() for t in ts]) / 1e4
        nets3 = np.array([t.net_bp for ts in three.values() for t in ts]) / 1e4
        metrics = report(daily, hold, nets, trials=trials, resamples=RESAMPLES, seed=seed)
        at_3x = report(stressed, hold, nets3, trials=trials, resamples=1, seed=seed)
        random, random_trades = _random_matched(
            data, one, spec.horizon, validate, np.random.default_rng(seed)
        )
        rand = report(random, hold, np.empty(0), trials=trials, resamples=1, seed=seed)
        metrics.update(
            {
                "year": year,
                "sharpe": metrics["strategy"].get("sharpe", 0.0),
                "days_with_trades": int((daily != 0).sum()),
                "at_3x": {**at_3x["strategy"], "trades": len(nets3)},
                "random_matched": {
                    "daily_difference": rand["daily_difference"],
                    "total": rand["strategy"].get("total", 0.0),
                    "sharpe": rand["strategy"].get("sharpe", 0.0),
                    "draws": RANDOM_DRAWS,
                },
                "random_trades": random_trades,
                "skipped_no_exit": stats["skipped_no_exit"],
                **info,
            }
        )
        metrics = json.loads(json.dumps(metrics))
        _write_json(folder / f"fold-{year}-metrics.json", metrics)
        fold_metrics[str(year)] = metrics
        oos_returns.append(daily)
        oos_dates.append(validate)

    oos = np.concatenate(oos_returns).astype(np.float64)
    np.save(folder / "oos-daily.npy", oos)
    np.save(folder / "oos-dates.npy", np.concatenate(oos_dates).astype("U10"))
    values = list(fold_metrics.values())
    mean_sharpe = float(np.mean([m["sharpe"] for m in values]))
    summary = {
        "variant": spec.variant_id,
        "name": spec.name,
        "spec": asdict(spec),
        "folds": fold_metrics,
        "mean_daily_difference": float(np.mean([m["daily_difference"] for m in values])),
        "mean_sharpe": mean_sharpe,
        "deflated_sharpe": deflated_sharpe(mean_sharpe, trials, len(oos)),
        "trials": trials,
        "days": len(oos),
        "trades": int(sum(m["trades"] for m in values)),
        "oos_sha256": _sha256(folder / "oos-daily.npy"),
    }
    summary["passed"] = passes(summary)
    _write_json(folder / "summary.json", summary)
    return summary


# Summary --------------------------------------------------------------------------------


def smoke_spec(spec: SeqSpec) -> SeqSpec:
    """The `--smoke` version of a grid spec (1 epoch, width 8)."""
    return replace(spec, epochs=1, width=8, lookback=SMOKE_LOOKBACK)


def summarize(
    out: Path,
    *,
    trials: int,
    expected: int,
    blocks: int = PBO_BLOCKS,
    grid: Sequence[SeqSpec] = GRID,
) -> dict:
    """Re-score the finished variants of `grid` at `trials`, compute the grid PBO, write
    `out/summary.json`.

    Directories of other variants (smoke runs, older grids) are ignored. PBO and freeze
    candidates (passed, PBO < `PBO_LIMIT`) are computed only when all `expected` variants
    finished and the matrix has at least `blocks` days; otherwise `frozen` is empty,
    `frozen_blocked_by_pbo` is True and `blocked_reason` says why. Nothing is frozen here.
    """
    out = Path(out)
    allowed = {spec.variant_id for spec in grid}
    variants = {}
    for vid in sorted(allowed):
        path = out / vid / "summary.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text())
        summary["deflated_sharpe"] = deflated_sharpe(
            summary["mean_sharpe"], trials, summary["days"]
        )
        summary["trials"] = trials
        summary["passed"] = passes(summary)
        variants[vid] = summary
    ids = sorted(variants)
    complete = len(ids) == expected
    grid_pbo, reason = None, None
    if not complete:
        reason = f"incomplete grid: {len(ids)} of {expected} variants"
    else:
        matrix = oos_matrix(out, ids)
        if len(ids) < 2 or len(matrix) < blocks:
            reason = f"too few variants or days for PBO ({len(ids)} x {len(matrix)})"
        else:
            grid_pbo = float(pbo(matrix, blocks))
            if grid_pbo >= PBO_LIMIT:
                reason = f"PBO {grid_pbo:.2f} >= {PBO_LIMIT}"
    blocked = reason is not None
    frozen = [] if blocked else [v for v in ids if variants[v]["passed"]]
    result = {
        "trials": trials,
        "expected": expected,
        "complete": complete,
        "pbo": grid_pbo,
        "pbo_blocks": blocks,
        "frozen": frozen,
        "frozen_blocked_by_pbo": blocked,
        "blocked_reason": reason,
        "variants": variants,
    }
    _write_json(out / "summary.json", result)
    return result


def ledger_row(summary: dict, trials: int, day: date) -> str:
    """One idea-ledger row in `LEDGER_COLUMNS` order (units as in `sleeve_search.ledger_row`)."""
    folds = list(summary["folds"].values())
    weights = np.array([f["trades"] for f in folds], float)
    total = weights.sum()

    def weighted(key: str) -> float:
        values = np.array([f[key] for f in folds], float)
        return float((values * weights).sum() / total) if total else 0.0

    low = float(np.mean([f["daily_difference_ci95"][0] for f in folds])) * 1e4
    high = float(np.mean([f["daily_difference_ci95"][1] for f in folds])) * 1e4
    at_3x = float(np.mean([f["at_3x"]["total"] for f in folds])) * 100.0
    spec = summary["spec"]
    cells = [
        day.isoformat(),
        f"seq {summary['variant']} {summary['name']}",
        "minute sequence sleeve",
        f"model={spec['model']}, H={spec['horizon']}, k={spec['gate']:g}, L={spec['lookback']}",
        f"{spec['horizon']} min",
        summary["trades"],
        f"{weighted('per_trade') * 1e4:+.1f} bp/trade",
        f"95%/day: {low:+.1f} .. {high:+.1f} bp",
        f"{weighted('hit_rate'):.2f}",
        f"{at_3x:+.1f}%/yr",
        f"{summary['mean_daily_difference'] * 1e4:+.1f} bp/day",
        f"{summary['mean_sharpe']:.2f}",
        f"{summary['deflated_sharpe']:.2f} ({trials} trials)",
        "pass (sleeve rule)" if summary["passed"] else "fail (sleeve rule)",
    ]
    return "| " + " | ".join(str(c) for c in cells) + " |"


# CLI ------------------------------------------------------------------------------------


def _is_seq_row(line: str) -> bool:
    """True for a dated ledger row whose idea cell starts with `seq ` (this grid's rows)."""
    cells = [c.strip() for c in line.split("|")]
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", cells[1])) and cells[2].startswith("seq ")


def summary_trials(ledger: Path, requested: int | None = None) -> int:
    """Trial count for `--summarize`: never below `TRIALS_PRIOR + len(GRID)` (300) or the
    ledger's trials plus the grid, whatever `requested` says.

    Ledger rows of this grid (idea cell starting with `seq `) are excluded, so re-summarising
    after `--record` does not count the grid twice.
    """
    own = 0
    if ledger.exists():
        own = sum(
            1
            for line in ledger.read_text().splitlines()
            if line.startswith("|") and line.count("|") > 2 and _is_seq_row(line)
        )
    floor = ledger_trials(ledger) - own + len(GRID)
    return max(requested or 0, TRIALS_PRIOR + len(GRID), floor)


def load_universe(root: Path, symbols: Sequence[str]) -> list[SymbolMinutes]:
    """Development minute data (through 2022) for `symbols`."""
    return [load_symbol_minutes(root, s, last_year=2022) for s in symbols]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path("data/ml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", type=int, nargs="*", help="GRID indices (default all)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--expected", type=int, default=len(GRID))
    parser.add_argument("--record", type=Path, help="idea ledger to append one row per variant")
    args = parser.parse_args(argv)

    if args.summarize:
        ledger = args.record or LEDGER
        trials = summary_trials(ledger, args.trials)
        grid = [smoke_spec(s) for s in GRID] if args.smoke else GRID
        result = summarize(args.out, trials=trials, expected=args.expected, grid=grid)
        if args.record:
            text = args.record.read_text() if args.record.exists() else ""
            for summary in result["variants"].values():
                if f"seq {summary['variant']} " in text:
                    continue  # already recorded
                append_ledger_row(
                    args.record, ledger_row(summary, trials, datetime.now(EASTERN).date())
                )
        print(json.dumps(result, indent=2, sort_keys=True))  # exactly out/summary.json
        return

    indices = args.variants if args.variants else range(len(GRID))
    specs = [GRID[i] for i in indices]
    symbols = universe_symbols()
    folds, per_session = FOLDS, TRAIN_SAMPLES_PER_SESSION
    if args.smoke:
        symbols, folds, per_session = symbols[:2], SMOKE_FOLDS, 2
        specs = [smoke_spec(s) for s in specs]
    data = load_universe(args.root, symbols)
    trials = args.trials or TRIALS_PRIOR + len(GRID)
    for spec in specs:
        started = time.monotonic()
        summary = run_variant(
            spec,
            data,
            out=args.out,
            device=args.device,
            trials=trials,
            folds=folds,
            per_session=per_session,
        )
        print(
            f"{spec.name} {spec.variant_id}: diff {summary['mean_daily_difference'] * 1e4:+.2f}"
            f" bp/day, DSR {summary['deflated_sharpe']:.2f}, passed {summary['passed']}"
            f" ({time.monotonic() - started:.0f} s)"
        )


if __name__ == "__main__":
    main()
