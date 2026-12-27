"""Meta-labelled momentum: research wave 2, method A.

Spec: docs/specs/2026-12-27-research-wave-2-design.md, section "A. Meta-labelled momentum".
The primary signal is `momentum lookback=126 skip=21 top=10 hold=21`. A LightGBM binary
classifier, refit per walk-forward fold, predicts whether each primary entry's hold-21
net return (`hft.ml.hold21`) is positive. Decision variants either take entries with
p >= tau or weight every entry by p. The control is the same primary entries, unfiltered
and equally weighted, on the same validation sessions.

Entry features at entry day d use data through d-1 plus the day's open:
- the 21 daily features of `hft.ml.features` (the frame guarantees this causality);
- the momentum score (`_lookback_return`, newest close d-1-skip) and its percentile;
- the 63-session realised volatility of close-to-close returns through d-1 and its
  percentile;
- sessions since the same name's previous primary entry (capped at 252; 252 when none).

    python -m hft.ml.meta_label --root data/ml --universe ml --out artifacts/wave2/meta
    python -m hft.ml.meta_label --out artifacts/wave2/meta --summarize --expected 6

Pass rule: the wave-2 rule (`hft.ml.wave2`) AND `control_dsr_gain > 0` (the spec's "higher
DSR than the unfiltered momentum"); `control_passed_gate` records the second part.

Notes: the early-stopping set (last 15% of training sessions) is not embargoed from the
training sessions, so overlapping labels there only affect the number of boosting rounds,
never validation. For size-by-p, per-trade and hit-rate figures are unweighted over the
taken entries (the daily series is weighted by p).
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..ideas.harness import Bars
from ..ideas.signals import _lookback_return, momentum
from .evaluate import deflated_sharpe
from .features import DailyFrame
from .hold21 import Hold21, cohort_series, fold_rows, hold21_matrices, holding_series
from .wave2 import (
    FoldResult,
    cohort_sharpe,
    variant_id,
    wave2_summarize,
    write_json_atomic,
    write_variant,
)
from .xsec_features import rank_normalise

PRIMARY = {"lookback": 126, "skip": 21, "top": 10}
PRIMARY_TEXT = "momentum lookback=126 skip=21 top=10 hold=21"
YEARS = (2019, 2020, 2021, 2022)
VOL_WINDOW = 63
GAP_CAP = 252
# Spec model: 31 leaves, min 200 rows per leaf, lr 0.03 (train_lightgbm defaults), binary.
LGB_PARAMS: dict = {"objective": "binary", "metric": "binary_logloss"}
ROUNDS = 2000
# The primary picks 10 names and marks nothing on a day with fewer eligible names, so a
# smoke run needs more than 10 symbols to take any entry.
SMOKE_SYMBOLS = 12


@dataclass(frozen=True)
class MetaSpec:
    """One decision variant: universe, threshold (None = size by p) and seed."""

    universe: str
    tau: float | None
    size_by_p: bool
    seed: int = 0

    @property
    def name(self) -> str:
        """`meta-<universe>-tau0.55` or `meta-<universe>-sizep`."""
        tail = "sizep" if self.size_by_p else f"tau{self.tau:g}"
        return f"meta-{self.universe}-{tail}"

    def config(self) -> dict:
        """The variant's config.json (spec fields plus method and primary signal)."""
        return {**asdict(self), "method": "meta", "primary": PRIMARY_TEXT}

    @property
    def variant_id(self) -> str:
        """Hash of `config()` (`hft.ml.wave2.variant_id`)."""
        return variant_id(self.config())


GRID: tuple[MetaSpec, ...] = tuple(
    MetaSpec(u, tau, sizep)
    for u in ("ml", "broad")
    for tau, sizep in ((0.55, False), (0.65, False), (None, True))
)


def _percentile(score: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(D, S) per-day percentile of `score` among valid finite names (NaN otherwise)."""
    return rank_normalise(score[:, :, None], valid)[:, :, 0]


def realised_vol(closes: np.ndarray, window: int = VOL_WINDOW) -> np.ndarray:
    """(D, S) std of the `window` close-to-close returns ending at close d-1 (NaN early)."""
    closes = np.asarray(closes, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = closes[1:] / closes[:-1] - 1.0  # ret[i] = return into close i+1
    out = np.full(closes.shape, np.nan)
    # row d uses returns into closes d-window .. d-1, i.e. ret[d-window-1 .. d-2]
    for d in range(window + 1, closes.shape[0]):
        out[d] = np.std(ret[d - window - 1 : d - 1], axis=0, ddof=1)
    return out


def days_since_entry(picks: np.ndarray, cap: int = GAP_CAP) -> np.ndarray:
    """(D, S) sessions since the name's previous primary entry before d, capped at `cap`."""
    picks = np.asarray(picks, bool)
    out = np.full(picks.shape, float(cap))
    last = np.full(picks.shape[1], -1)
    for d in range(picks.shape[0]):
        seen = last >= 0
        out[d, seen] = np.minimum(d - last[seen], cap)
        last[picks[d]] = d
    return out


def _frame_rows(bars: Bars, frame: DailyFrame) -> np.ndarray:
    """(D_bars, S, 21) frame features on the bars' calendar and symbol order (NaN gaps)."""
    if tuple(np.asarray(frame.symbols).astype(str)) != tuple(bars.symbols):
        raise ValueError("frame and bars must list the same symbols in order")
    want = np.asarray(bars.dates).astype("datetime64[D]")
    index = {d: i for i, d in enumerate(np.asarray(frame.dates).astype("datetime64[D]"))}
    x = np.full((len(want), len(bars.symbols), frame.x.shape[2]), np.nan)
    for i, d in enumerate(want):
        j = index.get(d)
        if j is not None:
            x[i] = np.where(frame.valid[j][:, None], frame.x[j], np.nan)
    return x


def entry_features(
    bars: Bars, frame: DailyFrame, picks: np.ndarray, hold21: Hold21
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows, features and labels of every primary entry with a hold-21 label.

    Returns `(rows, X, y, day_index)`: `rows` (n, 2) of (day, symbol), `X` (n, 21 + 5),
    `y` (n,) bool `net > 0`, `day_index` (n,) the entry session. Entries without a label
    (exit past the data or a missing open) are dropped.
    """
    picks = np.asarray(picks, bool)
    tradable = np.isfinite(np.asarray(bars.opens, float))
    score = _lookback_return(np.asarray(bars.closes, float), PRIMARY["lookback"], PRIMARY["skip"])
    vol = realised_vol(bars.closes)
    extra = np.stack(
        [
            score,
            _percentile(score, tradable),
            vol,
            _percentile(vol, tradable),
            days_since_entry(picks),
        ],
        axis=2,
    )
    full = np.concatenate([_frame_rows(bars, frame), extra], axis=2)
    use = picks & hold21.valid
    days, names = np.nonzero(use)
    rows = np.stack([days, names], axis=1)
    return rows, full[days, names].astype(np.float32), hold21.net[days, names] > 0, days


def rank_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney AUC of scores `p` for labels `y` (NaN when one class is missing)."""
    from scipy.stats import rankdata

    y = np.asarray(y, bool)
    pos, neg = int(y.sum()), int((~y).sum())
    if not pos or not neg:
        return float("nan")
    ranks = rankdata(p)
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def _fit_predict(x, y, xs, ys, xv, seed: int, rounds: int, threads: int) -> np.ndarray:
    """Fit the binary classifier on (x, y), stop on (xs, ys), return p for `xv`."""
    from .models import train_lightgbm

    model = train_lightgbm(
        x,
        y.astype(float),
        xs,
        ys.astype(float),
        seed=seed,
        threads=threads,
        params=LGB_PARAMS,
        rounds=rounds,
    )
    return np.asarray(model.predict(xv, num_iteration=model.best_iteration), float)


def decide(spec: MetaSpec, p: np.ndarray, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(take mask (n,), weights (n,)) for scored entries: p >= tau, or p normalised per day."""
    if spec.size_by_p:
        weights = np.zeros(len(p))
        for day in np.unique(days):
            at = days == day
            weights[at] = p[at] / p[at].sum() if p[at].sum() > 0 else 0.0
        return weights > 0, weights
    take = p >= float(spec.tau)
    return take, take.astype(float)


def run_meta(
    spec: MetaSpec,
    bars: Bars,
    frame: DailyFrame,
    half_spreads: np.ndarray,
    *,
    out: Path,
    seed: int | None = None,
    years: Sequence[int] = YEARS,
    rounds: int = ROUNDS,
    threads: int = 4,
    trials: int | None = None,
    allow_empty: bool = False,
    log=print,
) -> dict:
    """Walk-forward meta-labelling for `spec`; write the sleeve layout; return the summary.

    Per fold (`fold_rows`): train on entries of train sessions, stop early on entries of
    stop sessions, score entries of the validation year. The summary also gets
    `control_dsr_gain` = DSR(filtered) - DSR(control) at `trials` (default: the grid size;
    pass the ledger count so it matches the ledger), `dsr_trials`, and `passed` also requires
    `control_dsr_gain > 0`. A fold with no train, stop or validation entry raises
    `ValueError` unless `allow_empty` (smoke runs), which logs and skips it.
    """
    seed = spec.seed if seed is None else seed
    shape = np.asarray(bars.opens).shape
    picks = momentum(bars, PRIMARY)
    h1 = hold21_matrices(bars, half_spreads)
    h3 = hold21_matrices(bars, half_spreads, multiple=3.0)
    hold = holding_series(h1)
    rows, x, y, day_index = entry_features(bars, frame, picks, h1)
    folds: dict[int, FoldResult] = {}
    controls: list[np.ndarray] = []
    for year in years:
        train, stop, valid = fold_rows(bars.dates, year)
        sel = [np.isin(day_index, part) for part in (train, stop, valid)]
        if not all(m.any() for m in sel) or len(valid) == 0:
            if not allow_empty:
                raise ValueError(f"fold {year}: empty train, stop or validation entry set")
            log(f"{spec.name}: fold {year} skipped (empty train, stop or validation set)")
            continue
        p = _fit_predict(
            x[sel[0]], y[sel[0]], x[sel[1]], y[sel[1]], x[sel[2]], seed, rounds, threads
        )
        vrows = rows[sel[2]]
        take, weight = decide(spec, p, day_index[sel[2]])
        mask, wmat, entries = (np.zeros(shape, bool), np.zeros(shape), np.zeros(shape, bool))
        mask[vrows[:, 0], vrows[:, 1]] = take
        wmat[vrows[:, 0], vrows[:, 1]] = weight
        entries[vrows[:, 0], vrows[:, 1]] = True
        daily = cohort_series(h1.net, mask, wmat)[valid]
        daily3 = cohort_series(h3.net, mask, wmat)[valid]
        control = cohort_series(h1.net, entries)[valid]
        # The control's own entry days, as wave2 scores the filtered series on its own.
        control_on = (entries & np.isfinite(h1.net))[valid].any(axis=1)
        holding = hold[valid]
        controls.append(control[control_on])
        extra = {
            "control_sharpe": cohort_sharpe(control[control_on]),
            "control_daily_difference": (
                float(np.mean((control - holding)[control_on])) if control_on.any() else 0.0
            ),
            "control_days": int(control_on.sum()),
            "taken": int(take.sum()),
            "entries": len(take),
            "auc": rank_auc(y[sel[2]], p),
        }
        folds[year] = FoldResult(
            daily,
            holding,
            h1.net[mask],
            daily3,
            active=(mask & np.isfinite(h1.net))[valid].any(axis=1),
            extra=extra,
        )
    dates = np.concatenate(
        [np.asarray(bars.dates)[fold_rows(bars.dates, y)[2]] for y in folds]
        or [np.array([], "U10")]
    )
    daily = np.concatenate([folds[y].daily for y in folds] or [np.array([])])
    summary = write_variant(Path(out), spec.name, spec.config(), folds, daily, dates)
    count = len(GRID) if trials is None else trials
    # Pooled over the control's own entry days, like the filtered series' DSR Sharpe.
    control_sharpe = cohort_sharpe(np.concatenate(controls or [np.array([])]))
    control_days = sum(folds[y].extra["control_days"] for y in folds)
    summary["control_sharpe"] = control_sharpe
    summary["control_days"] = control_days
    summary["control_mean_sharpe"] = control_sharpe
    summary["base_passed"] = summary["passed"]
    # Information at the run's trial count; wave2_summarize recomputes it at the final count.
    summary["control_dsr_gain"] = deflated_sharpe(
        summary["mean_sharpe"], count, summary["days"]
    ) - deflated_sharpe(control_sharpe, count, control_days)
    summary["dsr_trials"] = count
    summary["control_passed_gate"] = bool(summary["control_dsr_gain"] > 0)
    summary["passed"] = bool(summary["passed"] and summary["control_passed_gate"])
    path = Path(out) / summary["variant"] / "summary.json"
    write_json_atomic(path, summary, indent=2)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description="Meta-labelled momentum (wave 2 method A)")
    parser.add_argument("--root", type=Path, default=Path("data/ml"))
    parser.add_argument("--universe", choices=("ml", "broad"), default="ml")
    parser.add_argument("--symbols-file", type=Path, help="tickers, one per line")
    parser.add_argument(
        "--half-spread-default",
        type=float,
        default=5.0,
        help="bp for names outside the research universe (default 5, the spec's broad default)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", type=int, nargs="*", help="GRID indices to run")
    parser.add_argument("--smoke", action="store_true", help="12 symbols, 2021-2022, 20 rounds")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--expected", type=int, default=len(GRID))
    parser.add_argument(
        "--trials", type=int, help="DSR trials for the control gain (default: ledger + 6)"
    )
    parser.add_argument("--record", type=Path, metavar="LEDGER", help="append ledger rows")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the selected variants of the universe, or summarize `--out`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.summarize:
        result = wave2_summarize(
            args.out,
            method="meta",
            expected=args.expected,
            ledger=args.record,
            record=args.record is not None,
        )
        print(json.dumps({"trials": result["trials"], "pbo": result["pbo"]}))
        return 0
    from ..ideas.harness import ledger_trials
    from .hold21 import broad_market_check
    from .sleeve_search import LEDGER, load_development, universe_symbols
    from .universe import read_symbol_file

    if args.universe == "broad" and not args.symbols_file:
        parser.error("--universe broad needs --symbols-file")
    chosen = [s for s in GRID if s.universe == args.universe]
    if args.variants:
        if any(not 0 <= i < len(GRID) for i in args.variants):
            parser.error(f"--variants must be GRID indices 0..{len(GRID) - 1}")
        chosen = [GRID[i] for i in args.variants]
        if any(s.universe != args.universe for s in chosen):
            parser.error(f"--variants must all be {args.universe!r} variants")
    trials = args.trials if args.trials is not None else ledger_trials(LEDGER) + len(GRID)
    if args.universe == "broad":
        broad_market_check(args.root)
    symbols = list(read_symbol_file(args.symbols_file)) if args.symbols_file else universe_symbols()
    years, rounds = YEARS, ROUNDS
    if args.smoke:
        symbols, years, rounds = symbols[:SMOKE_SYMBOLS], (2021, 2022), 20
    bars, frame, spreads = load_development(
        args.root, symbols, default_bps=args.half_spread_default
    )
    for spec in chosen:
        s = run_meta(
            spec,
            bars,
            frame,
            spreads,
            out=args.out,
            years=years,
            rounds=rounds,
            threads=args.threads,
            trials=trials,
            allow_empty=args.smoke,
        )
        print(f"{spec.name} {s['variant']} passed={s['passed']} gain={s['control_dsr_gain']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
