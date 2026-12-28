"""Cross-sectional daily net: research wave 2, method D (GPU).

Spec: docs/specs/2026-12-27-research-wave-2-design.md, section "D. Cross-sectional daily
net (GPU)". Every development session d, each name of the broad universe (493 S&P 500
names; SPY/QQQ feed the market features) is encoded from its last `lookback` daily bars
through d-1 (a GRU over 5 channels) concatenated with the 21 rank-normalised daily features
of `hft.ml.features`; two transformer encoder layers then attend across the SET of names of
that day (never across days) and a linear head gives one score per name. The model is
trained with ListMLE on the hold-21 net return (`hft.ml.hold21`) within each day, or with an
L2 twin on the same inputs (the control that shows what the ranking objective adds).

Daily channels of bar t (the window for day d is bars d-lookback .. d-1):

| channel | definition | fixed scale |
| --- | --- | --- |
| return | log(close_t / close_{t-1}) | x1e2 |
| volume | log(volume_t / mean(volume_{t-19..t})) | x1 |
| range | (high_t - low_t) / close_t | x1e2 |
| gap | open_t / close_{t-1} - 1 | x1e2 |
| body | close_t / open_t - 1 | x1e2 |

The scales were fixed before any run (`CHANNEL_SCALE`); NaNs become 0. A name has valid
inputs on day d when its `lookback + 1` closes through d-1 are finite and its open at d is
finite and positive (the open is the entry price). Labels never gate eligibility: picks are
the top-N scores among names with valid inputs; a day with fewer than N such names takes no
entry. Training and early-stopping losses use only names that also have a finite label.

    python -m hft.ml.xsec_train --root data/ml-broad \\
        --symbols-file configs/sp500-2026-12-26.txt --half-spread-default 5 \\
        --out artifacts/wave2/xsec --grid base --device cuda
    python -m hft.ml.xsec_train --out artifacts/wave2/xsec --summarize   # pools 4 + 8

The Kaggle base grid (`source` "kaggle") and the Colab heavy grid (`source` "colab") are
written to the same `artifacts/wave2/xsec` root and scored together: `--summarize`
expects all 12 variants by default, so PBO and the trial count cover both sources.
A day whose model scores are not all finite among eligible names takes no entry (it is
inactive) and is counted in the fold extra `nonfinite_days`; NaN is never ranked.

`ndcg10` (fold extra) is the mean over validation days of NDCG@10 with gains equal to the
percentile rank of the true net among that day's labelled eligible names.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn

from ..ideas.harness import Bars
from .evaluate import deflated_sharpe
from .features import DAILY_FEATURES, DailyFrame
from .hold21 import cohort_series, fold_rows, hold21_matrices, holding_series
from .meta_label import _frame_rows
from .wave2 import (
    FoldResult,
    controls_table,
    variant_id,
    wave2_summarize,
    write_json_atomic,
    write_variant,
)
from .xsec_features import rank_normalise

YEARS = (2019, 2020, 2021, 2022)
SMOKE_YEARS = (2021, 2022)
SMOKE_SYMBOLS = 12
DAYS_PER_BATCH = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 2
HEADS = 4
VOLUME_WINDOW = 20
CHANNELS = ("return", "volume", "range", "gap", "body")
CHANNEL_SCALE = (1e2, 1.0, 1e2, 1e2, 1e2)  # fixed before any run; see the module docstring
L2_UNIT = 1e4  # the L2 twin regresses the net return in basis points
FEATURES = len(DAILY_FEATURES)  # the daily frame's column count, never hard-coded
SYMBOLS_FILE = Path("configs/sp500-2026-12-26.txt")
Objective = Literal["listmle", "l2"]


@dataclass(frozen=True)
class XsecSpec:
    """One variant: loss objective, daily top-N, model width, epochs, seed, bar lookback."""

    objective: Objective
    top: int
    width: int = 64
    epochs: int = 12
    seed: int = 0
    lookback: int = 60

    @property
    def name(self) -> str:
        """`xsec-<objective>-top<N>-w<width>-s<seed>`."""
        return f"xsec-{self.objective}-top{self.top}-w{self.width}-s{self.seed}"

    def config(self) -> dict:
        """The variant's config.json: spec fields, method, universe and input scaling."""
        return {
            **asdict(self),
            "method": "xsec",
            "universe": "broad",
            "channels": list(CHANNELS),
            "channel_scale": list(CHANNEL_SCALE),
            "l2_unit": L2_UNIT,
            "days_per_batch": DAYS_PER_BATCH,
        }

    @property
    def variant_id(self) -> str:
        """Hash of `config()` (`hft.ml.wave2.variant_id`)."""
        return variant_id(self.config())


_BASE: tuple[tuple[Objective, int], ...] = (
    ("listmle", 10),
    ("listmle", 25),
    ("l2", 10),
    ("l2", 25),
)
GRID: tuple[XsecSpec, ...] = tuple(XsecSpec(o, n) for o, n in _BASE)
COLAB_GRID: tuple[XsecSpec, ...] = tuple(
    XsecSpec(o, n, width=128, epochs=24, seed=s) for s in (1, 2) for o, n in _BASE
)
GRIDS = {"base": GRID, "colab": COLAB_GRID}
SOURCES = {"base": "kaggle", "colab": "colab"}  # default `source` config field per grid
EXPECTED_ALL = len(GRID) + len(COLAB_GRID)  # pooled summary of both sources


def variant_config(spec: XsecSpec, source: str) -> dict:
    """config.json of `spec` as run by `source` ("kaggle" or "colab")."""
    if source not in SOURCES.values():
        raise ValueError(f"source must be one of {sorted(SOURCES.values())}")
    return {**spec.config(), "source": source}


def variant_key(spec: XsecSpec, source: str) -> str:
    """Artifact folder name of `spec` run by `source` (hash of `variant_config`)."""
    return variant_id(variant_config(spec, source))


def smoke_spec(spec: XsecSpec) -> XsecSpec:
    """The CPU smoke version of `spec`: width 8, 1 epoch, lookback 10."""
    return replace(spec, width=8, epochs=1, lookback=10)


def _rolling_mean(v: np.ndarray, window: int) -> np.ndarray:
    """(D, S) mean of rows t-window+1 .. t, NaN unless all `window` values are finite."""
    out = np.full(v.shape, np.nan)
    if len(v) < window:
        return out
    finite = np.isfinite(v)
    csum = np.zeros((len(v) + 1, v.shape[1]))
    ccount = np.zeros((len(v) + 1, v.shape[1]))
    csum[1:] = np.cumsum(np.where(finite, v, 0.0), axis=0)
    ccount[1:] = np.cumsum(finite, axis=0)
    total = csum[window:] - csum[:-window]
    count = ccount[window:] - ccount[:-window]
    out[window - 1 :] = np.where(count == window, total / window, np.nan)
    return out


def bar_channels(bars: Bars) -> np.ndarray:
    """(D, S, 5) scaled float32 channels of every bar (NaN where undefined), see docstring."""
    o, h, low, c, v = (
        np.asarray(a, float) for a in (bars.opens, bars.highs, bars.lows, bars.closes, bars.volumes)
    )
    prev = np.full_like(c, np.nan)
    prev[1:] = c[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        chans = [
            np.log(c / prev),
            np.log(v / _rolling_mean(v, VOLUME_WINDOW)),
            (h - low) / c,
            o / prev - 1.0,
            c / o - 1.0,
        ]
    out = np.stack([x * s for x, s in zip(chans, CHANNEL_SCALE, strict=True)], axis=2)
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


def input_valid(bars: Bars, lookback: int) -> np.ndarray:
    """(D, S) names with `lookback + 1` finite closes through d-1 and a positive open at d."""
    closes = np.asarray(bars.closes, float)
    opens = np.asarray(bars.opens, float)
    count = np.zeros((closes.shape[0] + 1, closes.shape[1]), int)
    count[1:] = np.cumsum(np.isfinite(closes), axis=0)
    need = lookback + 1
    out = np.zeros(closes.shape, bool)
    d = np.arange(need, closes.shape[0])
    out[d] = (count[d] - count[d - need]) == need  # closes d-need .. d-1
    with np.errstate(invalid="ignore"):
        out &= np.isfinite(opens) & (opens > 0)
    return out


@dataclass(frozen=True)
class XsecData:
    """Everything a fold needs, on the bars' calendar (D sessions, S names).

    `channels` (D, S, 5), `features` (D, S, 21) rank-normalised with NaN -> 0, `valid`
    (D, S) eligibility (inputs only), `net` (D, S) hold-21 net (NaN without a label).
    """

    dates: np.ndarray
    channels: np.ndarray
    features: np.ndarray
    valid: np.ndarray
    net: np.ndarray
    lookback: int


@dataclass(frozen=True)
class DayBatch:
    """Up to `DAYS_PER_BATCH` days, each a padded set of its own valid names.

    `seq` (B, N, L, 5), `feats` (B, N, 21), `net` (B, N) float32 (0 where unknown),
    `mask` (B, N) name present (valid inputs), `label` (B, N) present with a finite net,
    `cols` (B, N) symbol index (-1 for padding), `days` (B,) session rows. Row b only
    holds names of `days[b]`: the per-day sets never mix.
    """

    seq: np.ndarray
    feats: np.ndarray
    net: np.ndarray
    mask: np.ndarray
    label: np.ndarray
    cols: np.ndarray
    days: np.ndarray


def build_batch(data: XsecData, days: Sequence[int]) -> DayBatch:
    """Gather the padded per-day name sets of `days` (rows >= the lookback)."""
    days = np.asarray(days, int)
    if days.size and days.min() < data.lookback:
        raise ValueError("a batch day has fewer earlier sessions than the lookback")
    members = [np.flatnonzero(data.valid[d]) for d in days]
    width = max((len(m) for m in members), default=0)
    lb = data.lookback
    shape = (len(days), width)
    seq = np.zeros((*shape, lb, len(CHANNELS)), np.float32)
    feats = np.zeros((*shape, FEATURES), np.float32)
    net = np.zeros(shape, np.float32)
    mask = np.zeros(shape, bool)
    label = np.zeros(shape, bool)
    cols = np.full(shape, -1, int)
    for b, (d, m) in enumerate(zip(days, members, strict=True)):
        k = len(m)
        window = data.channels[d - lb : d][:, m]  # (L, k, 5): bars d-L .. d-1
        seq[b, :k] = np.nan_to_num(np.transpose(window, (1, 0, 2)))
        feats[b, :k] = data.features[d, m]
        y = data.net[d, m]
        label[b, :k] = np.isfinite(y)
        net[b, :k] = np.nan_to_num(y)
        mask[b, :k] = True
        cols[b, :k] = m
    return DayBatch(seq, feats, net, mask, label, cols, days)


class XsecNet(nn.Module):
    """GRU per name over its bars, plus features, then set attention across a day's names."""

    def __init__(self, width: int, layers: int = 2, features: int = FEATURES) -> None:
        super().__init__()
        self.gru = nn.GRU(len(CHANNELS), width, batch_first=True)
        self.project = nn.Linear(width + features, width)
        layer = nn.TransformerEncoderLayer(
            width, HEADS, dim_feedforward=4 * width, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(width, 1)

    def forward(self, seq: torch.Tensor, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """(B, N) scores; `mask` (B, N) True for present names (padding is never attended).

        Each batch row is one day, so attention (within a row) never crosses days.
        """
        b, n, lb, c = seq.shape
        _, hidden = self.gru(seq.reshape(b * n, lb, c))
        z = torch.cat([hidden[-1].reshape(b, n, -1), feats.to(hidden.dtype)], dim=-1)
        z = self.encoder(torch.relu(self.project(z)), src_key_padding_mask=~mask)
        return self.head(z).squeeze(-1)


def listmle_loss(scores: torch.Tensor, net: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over days (with >= 2 names) of the per-name ListMLE negative log-likelihood.

    For each day the names in `mask` are ordered by true `net` (descending); the loss of
    position i is logsumexp(scores of positions i..n) - score_i. Masked names take no part.
    """
    scores = scores.float()
    neg = torch.full_like(scores, -torch.inf)
    key = torch.where(mask, net.float(), neg)
    order = torch.argsort(key, dim=1, descending=True)
    s = torch.gather(torch.where(mask, scores, neg), 1, order)
    m = torch.gather(mask, 1, order)
    tail = torch.logcumsumexp(s.flip(1), dim=1).flip(1)
    term = torch.where(m, tail - torch.where(m, s, torch.zeros_like(s)), torch.zeros_like(s))
    count = m.sum(dim=1)
    use = count >= 2
    if not bool(use.any()):
        return scores.sum() * 0.0
    return (term.sum(dim=1)[use] / count[use]).mean()


def l2_loss(scores: torch.Tensor, net: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE of the scores against the net return in basis points over `mask` names."""
    diff = (scores.float() - net.float() * L2_UNIT)[mask]
    return (diff**2).mean() if diff.numel() else scores.sum() * 0.0


LOSSES = {"listmle": listmle_loss, "l2": l2_loss}


def _tensors(batch: DayBatch, device: str) -> tuple[torch.Tensor, ...]:
    """`(seq, feats, net, mask, label)` of a batch as tensors on `device`."""
    return tuple(
        torch.as_tensor(a, device=device)
        for a in (batch.seq, batch.feats, batch.net, batch.mask, batch.label)
    )


def _batches(data: XsecData, days: np.ndarray) -> Iterator[DayBatch]:
    """Consecutive `DAYS_PER_BATCH`-day batches of `days` in the given order."""
    for start in range(0, len(days), DAYS_PER_BATCH):
        yield build_batch(data, days[start : start + DAYS_PER_BATCH])


def trainable_days(data: XsecData, rows: np.ndarray) -> np.ndarray:
    """Rows with a full lookback and at least two eligible names with a label."""
    rows = np.asarray(rows, int)
    rows = rows[rows >= data.lookback]
    labelled = (data.valid[rows] & np.isfinite(data.net[rows])).sum(axis=1)
    return rows[labelled >= 2]


def fit_fold(
    spec: XsecSpec,
    data: XsecData,
    train_rows: np.ndarray,
    stop_rows: np.ndarray,
    *,
    device: str,
    rng: np.random.Generator,
) -> tuple[nn.Module, int]:
    """Fit on `train_rows` sessions, early-stopped (patience 2) on `stop_rows` sessions.

    Returns `(best-epoch model in eval mode, epochs run)`. Only the two session sets are
    ever gathered; AMP is used only on CUDA.
    """
    torch.manual_seed(spec.seed)
    train = trainable_days(data, train_rows)
    stop = trainable_days(data, stop_rows)
    model = XsecNet(spec.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = LOSSES[spec.objective]
    cuda = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    def stop_loss() -> float:
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", enabled=cuda):
            for batch in _batches(data, stop):
                seq, feats, net, mask, label = _tensors(batch, device)
                total += float(loss_fn(model(seq, feats, mask), net, label)) * len(batch.days)
                count += len(batch.days)
        return total / count if count else float("inf")

    best, best_state, waited, epochs = float("inf"), None, 0, 0
    for _ in range(spec.epochs):
        epochs += 1
        model.train()
        for batch in _batches(data, rng.permutation(train)):
            seq, feats, net, mask, label = _tensors(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cuda):
                loss = loss_fn(model(seq, feats, mask), net, label)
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
    return model.eval(), epochs


def predict_days(model: nn.Module, data: XsecData, rows: np.ndarray, *, device: str) -> np.ndarray:
    """(len(rows), S) scores; NaN for names without valid inputs (or rows before lookback)."""
    rows = np.asarray(rows, int)
    out = np.full((len(rows), data.valid.shape[1]), np.nan, np.float32)
    usable = np.flatnonzero((rows >= data.lookback) & data.valid[rows].any(axis=1))
    cuda = str(device).startswith("cuda")
    with torch.no_grad(), torch.autocast("cuda", enabled=cuda):
        for start in range(0, len(usable), DAYS_PER_BATCH):
            at = usable[start : start + DAYS_PER_BATCH]
            batch = build_batch(data, rows[at])
            seq, feats, _, mask, _ = _tensors(batch, device)
            scores = model(seq, feats, mask).float().cpu().numpy()
            for b, i in enumerate(at):
                present = batch.mask[b]
                out[i, batch.cols[b, present]] = scores[b, present]
    return out


def drop_nonfinite(scores: np.ndarray, eligible: np.ndarray) -> tuple[np.ndarray, int]:
    """Blank every day with a non-finite score on an eligible name; return (scores, days).

    Such a day gets all-NaN scores, so `top_picks` takes no entry and the day is inactive.
    """
    scores = np.array(scores, np.float32, copy=True)
    bad = (np.asarray(eligible, bool) & ~np.isfinite(scores)).any(axis=1)
    scores[bad] = np.nan
    return scores, int(bad.sum())


def top_picks(scores: np.ndarray, top: int) -> np.ndarray:
    """(D, S) top-`top` finite scores per day; a day with fewer finite scores picks none."""
    picks = np.zeros(scores.shape, bool)
    for d, row in enumerate(scores):
        finite = np.flatnonzero(np.isfinite(row))
        if len(finite) >= top:
            picks[d, finite[np.argsort(-row[finite], kind="stable")[:top]]] = True
    return picks


def ndcg_at(scores: np.ndarray, net: np.ndarray, k: int = 10) -> float:
    """Mean per-day NDCG@k with percentile-rank gains of the true net (NaN without days)."""
    from scipy.stats import rankdata

    values = []
    for s, y in zip(scores, net, strict=True):
        use = np.flatnonzero(np.isfinite(s) & np.isfinite(y))
        if len(use) < 2:
            continue
        gain = (rankdata(y[use]) - 1) / (len(use) - 1)
        discount = 1.0 / np.log2(np.arange(2, min(k, len(use)) + 2))
        got = gain[np.argsort(-s[use], kind="stable")[:k]]
        ideal = np.sort(gain)[::-1][:k]
        if ideal @ discount > 0:
            values.append(float(got @ discount / (ideal @ discount)))
    return float(np.mean(values)) if values else float("nan")


def prepare(
    bars: Bars, frame: DailyFrame, half_spreads: np.ndarray, lookback: int
) -> tuple[XsecData, np.ndarray, np.ndarray]:
    """`(XsecData, net at 3x costs, holding series)` on the bars' calendar."""
    h1 = hold21_matrices(bars, half_spreads)
    h3 = hold21_matrices(bars, half_spreads, multiple=3.0)
    x = _frame_rows(bars, frame)
    ranked = rank_normalise(x, np.isfinite(x).any(axis=2))
    data = XsecData(
        np.asarray(bars.dates).astype(str),
        bar_channels(bars),
        np.nan_to_num(ranked).astype(np.float32),
        input_valid(bars, lookback),
        h1.net,
        lookback,
    )
    return data, h3.net, holding_series(h1)


def load_inputs(root: Path, symbols: Sequence[str], half_spread_default: float):
    """Development bars, frame and half-spreads (`hft.ml.sleeve_search.load_development`)."""
    from .sleeve_search import load_development

    return load_development(root, symbols, default_bps=half_spread_default)


def run_variant(
    spec: XsecSpec,
    root: Path,
    symbols: Sequence[str],
    *,
    out: Path,
    device: str,
    trials: int,
    half_spread_default: float = 5.0,
    source: str = "kaggle",
    years: Sequence[int] = YEARS,
    allow_empty: bool = False,
    log=print,
) -> dict:
    """Walk-forward train and score one variant; write the sleeve layout; return the summary.

    Per fold (`fold_rows`): fit on train sessions, stop on stop sessions, score every
    validation session. A fold without trainable train/stop days raises `ValueError`
    unless `allow_empty` (smoke runs), which logs and skips it. The summary also records
    `deflated_sharpe` at `trials` (`dsr_trials`); `wave2_summarize` recomputes it.
    """
    if str(device).startswith("cuda"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(spec.seed)
    np.random.seed(spec.seed)
    bars, frame, spreads = load_inputs(Path(root), symbols, half_spread_default)
    data, net3, hold = prepare(bars, frame, spreads, spec.lookback)
    folds: dict[int, FoldResult] = {}
    used: list[np.ndarray] = []
    for year in years:
        t0 = time.time()
        train, stop, valid = fold_rows(data.dates, year)
        ready = len(trainable_days(data, train)) and len(trainable_days(data, stop))
        if not (ready and len(valid)):
            if not allow_empty:
                raise ValueError(f"fold {year}: no trainable train, stop or validation days")
            log(f"{spec.name}: fold {year} skipped (empty train, stop or validation days)")
            continue
        rng = np.random.default_rng([spec.seed, year])
        model, epochs = fit_fold(spec, data, train, stop, device=device, rng=rng)
        scores = predict_days(model, data, valid, device=device)
        eligible = data.valid[valid] & (valid >= data.lookback)[:, None]
        scores, nonfinite = drop_nonfinite(scores, eligible)
        picks = np.zeros(data.valid.shape, bool)
        picks[valid] = top_picks(scores, spec.top)
        daily = cohort_series(data.net, picks)[valid]
        daily3 = cohort_series(net3, picks)[valid]
        holding = hold[valid]
        trades = data.net[picks & np.isfinite(data.net)]
        extra = {
            "ndcg10": ndcg_at(scores, data.net[valid]),
            "days_picked": int(picks[valid].any(axis=1).sum()),
            "picks": int(picks.sum()),
            "wall_seconds": round(time.time() - t0, 2),
            "epochs_run": epochs,
            "nonfinite_days": nonfinite,
        }
        folds[year] = FoldResult(
            daily,
            holding,
            trades,
            daily3,
            active=(picks & np.isfinite(data.net))[valid].any(axis=1),
            extra=extra,
        )
        used.append(valid)
        log(f"{spec.name}: fold {year} epochs={epochs} picks={extra['picks']}")
    dates = np.concatenate([data.dates[v] for v in used] or [np.array([], "U10")])
    daily = np.concatenate([folds[y].daily for y in folds] or [np.array([])])
    config = variant_config(spec, source)
    summary = write_variant(Path(out), spec.name, config, folds, daily, dates)
    summary["source"] = source
    summary["dsr_trials"] = trials
    summary["deflated_sharpe"] = deflated_sharpe(summary["mean_sharpe"], trials, summary["days"])
    # The completed summary (with `source`) replaces the first one atomically; the Colab
    # runner treats a summary without `source` as unfinished.
    write_json_atomic(Path(out) / summary["variant"] / "summary.json", summary, indent=2)
    return summary


def summary_table(result: dict) -> str:
    """Markdown table of a pooled summary: one row per variant with its source."""
    rows = ["| variant | name | source | passed | DSR |", "| --- | --- | --- | --- | --- |"]
    for vid, v in sorted(result["variants"].items(), key=lambda kv: kv[1]["name"]):
        dsr = v.get("deflated_sharpe", float("nan"))
        rows.append(f"| {vid} | {v['name']} | {v.get('source', '?')} | {v['passed']} | {dsr:.2f} |")
    return "\n".join(rows) + controls_table(result)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description="Cross-sectional daily net (wave 2 method D)")
    parser.add_argument("--root", type=Path, default=Path("data/ml-broad"))
    parser.add_argument("--symbols-file", type=Path, default=SYMBOLS_FILE)
    parser.add_argument("--half-spread-default", type=float, default=5.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid", choices=tuple(GRIDS), default="base")
    parser.add_argument("--variants", type=int, nargs="*", help="indices into the --grid")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trials", type=int, help="DSR trials (default: ledger + 12)")
    parser.add_argument(
        "--smoke", action="store_true", help="12 symbols, 2021-2022, 1 epoch, width 8, lookback 10"
    )
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument(
        "--expected", type=int, help=f"variants expected (default: {EXPECTED_ALL}, both grids)"
    )
    parser.add_argument(
        "--source", choices=sorted(SOURCES.values()), help="config source (default: from --grid)"
    )
    parser.add_argument("--record", type=Path, metavar="LEDGER", help="append ledger rows")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the selected variants of the grid on the broad universe, or summarize `--out`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    grid = GRIDS[args.grid]
    if args.summarize:
        result = wave2_summarize(
            args.out,
            method="xsec",
            expected=args.expected or EXPECTED_ALL,
            trials=args.trials,
            ledger=args.record,
            record=args.record is not None,
        )
        print(json.dumps({"trials": result["trials"], "pbo": result["pbo"]}))
        print(summary_table(result))
        return 0
    from ..ideas.harness import ledger_trials
    from .hold21 import broad_market_check
    from .sleeve_search import LEDGER
    from .universe import read_symbol_file

    if args.variants and any(not 0 <= i < len(grid) for i in args.variants):
        parser.error(f"--variants must be {args.grid} grid indices 0..{len(grid) - 1}")
    chosen = [grid[i] for i in args.variants] if args.variants else list(grid)
    trials = args.trials
    if trials is None:
        trials = ledger_trials(LEDGER) + len(GRID) + len(COLAB_GRID)
    broad_market_check(args.root)
    symbols = list(read_symbol_file(args.symbols_file))
    years: Sequence[int] = YEARS
    if args.smoke:
        symbols, years = symbols[:SMOKE_SYMBOLS], SMOKE_YEARS
        chosen = [smoke_spec(s) for s in chosen]
    for spec in chosen:
        t0 = time.time()
        s = run_variant(
            spec,
            args.root,
            symbols,
            out=args.out,
            device=args.device,
            trials=trials,
            half_spread_default=args.half_spread_default,
            source=args.source or SOURCES[args.grid],
            years=years,
            allow_empty=args.smoke,
        )
        print(f"{spec.name} {s['variant']} passed={s['passed']} {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
