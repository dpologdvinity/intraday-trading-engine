"""Cross-sectional ranking with LightGBM: research wave 2, method B.

Spec: docs/specs/2026-12-27-research-wave-2-design.md, section "B. Cross-sectional
ranking (LightGBM)". Features are the 21 daily features of `hft.ml.features`
rank-normalised per day across valid names (`hft.ml.xsec_features.rank_normalise`), with
the raw `short_history` flag appended (22 columns). The label is the hold-21 net return
(`hft.ml.hold21`). `lambdarank` learns per-day relevance deciles (0-9, one query group per
day, linear gains); the L2 twin regresses net in bp on the same rows and folds, so the
ranking objective's contribution is visible.

Each validation day the model scores every name with finite features; the top-N by score
among names with finite features and a finite open that day are entered (equal weight,
hold 21). The label never decides eligibility. Folds come from `hft.ml.hold21.fold_rows`
(21-session embargo before each validation year).

    python -m hft.ml.rank_train --root data/ml --universe ml --out artifacts/wave2/rank
    python -m hft.ml.rank_train --out artifacts/wave2/rank --summarize --expected 8

Disclosures: `cohort_series` drops a picked name whose hold-21 net is NaN (a missing exit
open), which is mildly optimistic if missing exits go with losses. Eligibility needs all 22
features finite, which can idle early days on the 68-name universe; fold extras report
`days_valid`, `days_picked`, `picks`, `rows_scored` and `rows_eligible`.

Notes: training and stop days with fewer than `MIN_GROUP` labelled rows are dropped for
both objectives (so the twin sees identical rows). The stop set is not embargoed from the
training sessions; overlapping labels there only affect the number of boosting rounds.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ..ideas.harness import Bars
from .evaluate import deflated_sharpe
from .features import DAILY_FEATURES, DailyFrame
from .hold21 import cohort_series, fold_rows, hold21_matrices, holding_series
from .meta_label import _frame_rows
from .wave2 import FoldResult, variant_id, wave2_summarize, write_json_atomic, write_variant
from .xsec_features import rank_normalise

YEARS = (2019, 2020, 2021, 2022)
ROUNDS = 2000
MIN_GROUP = 10
DECILES = 10
NDCG_AT = 10
SHORT_HISTORY = DAILY_FEATURES.index("short_history")
SMOKE_SYMBOLS = 12
# Spec model, shared by BOTH objectives so the L2 twin differs only in objective/metric
# (the regularisation matches `hft.ml.models.train_lightgbm`). The seed is added per fit.
TREE_PARAMS: dict = {
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}
OBJECTIVE_PARAMS: dict[str, dict] = {
    "lambdarank": {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [10],
        "label_gain": list(range(10)),
    },
    "l2": {"objective": "regression", "metric": "l2"},
}

Objective = Literal["lambdarank", "l2"]


@dataclass(frozen=True)
class RankSpec:
    """One variant: universe, objective, portfolio size N and seed."""

    universe: str
    objective: Objective
    top: int
    seed: int = 0

    @property
    def name(self) -> str:
        """`rank-<universe>-<objective>-top<N>`."""
        return f"rank-{self.universe}-{self.objective}-top{self.top}"

    def config(self) -> dict:
        """The variant's config.json (spec fields plus the method)."""
        return {**asdict(self), "method": "rank"}

    @property
    def variant_id(self) -> str:
        """Hash of `config()` (`hft.ml.wave2.variant_id`)."""
        return variant_id(self.config())


GRID: tuple[RankSpec, ...] = tuple(
    RankSpec(u, o, n) for u in ("ml", "broad") for o in ("lambdarank", "l2") for n in (10, 25)
)

Groups = tuple[np.ndarray, np.ndarray, list[int], np.ndarray]


def rank_features(bars: Bars, frame: DailyFrame) -> np.ndarray:
    """(D_bars, S, 22): per-day percentiles of the 21 features plus raw `short_history`."""
    x = _frame_rows(bars, frame)
    valid = np.isfinite(x).any(axis=2)
    return np.concatenate(
        [rank_normalise(x, valid), x[:, :, SHORT_HISTORY : SHORT_HISTORY + 1]], axis=2
    )


def _deciles(net: np.ndarray) -> np.ndarray:
    """Relevance 0-9 of each value by its rank within the array (one day)."""
    rank = np.argsort(np.argsort(net, kind="stable"), kind="stable")
    return np.clip(np.floor(rank / len(net) * DECILES), 0, DECILES - 1).astype(int)


def build_day_groups(
    x_rank: np.ndarray,
    net: np.ndarray,
    valid: np.ndarray,
    rows: np.ndarray,
    *,
    relevance: bool = True,
    min_group: int = MIN_GROUP,
) -> Groups:
    """Stack the labelled rows of sessions `rows` into contiguous per-day groups.

    A row is (day, name) with `valid`, a finite `net` and all-finite features. Days with
    fewer than `min_group` such rows are dropped. Returns `(X (n, F), y (n,), groups,
    day_of (n,))`; `y` is the within-day decile (int) when `relevance`, else net in bp.
    """
    days, names, groups = _group_rows(x_rank, net, valid, rows, min_group=min_group)
    if relevance:
        parts = [_deciles(net[d, n]) for d, n in _split(days, names, groups)]
        y = np.concatenate(parts) if parts else np.empty(0, int)
    else:
        y = net[days, names] * 1e4
    return x_rank[days, names], y, groups, days


def _group_rows(
    x_rank: np.ndarray,
    net: np.ndarray,
    valid: np.ndarray,
    rows: np.ndarray,
    *,
    min_group: int = MIN_GROUP,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """(days, names, groups) of the labelled rows of sessions `rows`, day by day."""
    days, names, groups = [], [], []
    for d in np.asarray(rows, int):
        use = np.flatnonzero(
            np.asarray(valid[d], bool) & np.isfinite(net[d]) & np.isfinite(x_rank[d]).all(axis=1)
        )
        if use.size >= min_group:
            days.append(np.full(use.size, d))
            names.append(use)
            groups.append(int(use.size))
    if not groups:
        return np.empty(0, int), np.empty(0, int), []
    return np.concatenate(days), np.concatenate(names), groups


def _split(days: np.ndarray, names: np.ndarray, groups: list[int]):
    """Yield (day, names) per contiguous group."""
    start = 0
    for n in groups:
        yield days[start], names[start : start + n]
        start += n


def fit_predict(
    objective: Objective,
    tr: Groups,
    st: Groups,
    xv: np.ndarray,
    *,
    seed: int,
    rounds: int,
    threads: int,
) -> np.ndarray:
    """Fit `objective` on `tr`, stop early on `st`, return scores for `xv`."""
    from .models import train_ranker

    params = {**TREE_PARAMS, "seed": seed, **OBJECTIVE_PARAMS[objective]}
    grouped = objective == "lambdarank"
    model = train_ranker(
        tr[0],
        tr[1],
        tr[2] if grouped else None,
        st[0],
        st[1],
        st[2] if grouped else None,
        seed=seed,
        threads=threads,
        params=params,
        rounds=rounds,
    )
    return np.asarray(model.predict(xv, num_iteration=model.best_iteration), float)


def top_n_picks(scores: np.ndarray, eligible: np.ndarray, top: int) -> np.ndarray:
    """(D, S) mask of each day's `top` highest finite scores among `eligible` names."""
    picks = np.zeros(scores.shape, bool)
    for d in range(scores.shape[0]):
        cols = np.flatnonzero(eligible[d] & np.isfinite(scores[d]))
        if cols.size:
            best = cols[np.argsort(-scores[d, cols], kind="stable")[:top]]
            picks[d, best] = True
    return picks


def ndcg_at(scores: np.ndarray, rel: np.ndarray, groups: list[int], k: int = NDCG_AT) -> float:
    """Mean NDCG@k over groups (linear gains, log2 discount); NaN without groups."""
    out, start = [], 0
    for n in groups:
        s, r = scores[start : start + n], rel[start : start + n].astype(float)
        start += n
        disc = 1.0 / np.log2(np.arange(2, min(k, n) + 2))
        ideal = float(np.sort(r)[::-1][:k] @ disc)
        if ideal > 0:
            out.append(float(r[np.argsort(-s, kind="stable")][:k] @ disc) / ideal)
    return float(np.mean(out)) if out else float("nan")


def run_rank(
    spec: RankSpec,
    bars: Bars,
    frame: DailyFrame,
    half_spreads: np.ndarray,
    *,
    out: Path,
    seed: int | None = None,
    trials: int,
    years: Sequence[int] = YEARS,
    rounds: int = ROUNDS,
    threads: int = 4,
    allow_empty: bool = False,
    log=print,
) -> dict:
    """Walk-forward ranking for `spec`; write the sleeve layout; return the summary.

    The summary also records `dsr` at `dsr_trials` = `trials` (required; the CLI passes the
    ledger count plus the grid size). A fold with
    no train, stop or validation group raises `ValueError` unless `allow_empty` (smoke).
    """
    seed = spec.seed if seed is None else seed
    opens = np.asarray(bars.opens, float)
    feats = rank_features(bars, frame)
    has_feats = np.isfinite(feats).all(axis=2)
    eligible = has_feats & np.isfinite(opens)
    h1 = hold21_matrices(bars, half_spreads)
    h3 = hold21_matrices(bars, half_spreads, multiple=3.0)
    hold = holding_series(h1)
    relevance = spec.objective == "lambdarank"
    folds: dict[int, FoldResult] = {}
    for year in years:
        train, stop, valid = fold_rows(bars.dates, year)
        tr = build_day_groups(feats, h1.net, h1.valid, train, relevance=relevance)
        st = build_day_groups(feats, h1.net, h1.valid, stop, relevance=relevance)
        vd, vs = np.nonzero(has_feats[valid])
        if not tr[2] or not st[2] or vd.size == 0:
            if not allow_empty:
                raise ValueError(f"fold {year}: empty train, stop or validation set")
            log(f"{spec.name}: fold {year} skipped (empty train, stop or validation set)")
            continue
        vd = valid[vd]
        score = fit_predict(
            spec.objective, tr, st, feats[vd, vs], seed=seed, rounds=rounds, threads=threads
        )
        scores = np.full(opens.shape, np.nan)
        scores[vd, vs] = score
        picks = np.zeros(opens.shape, bool)
        picks[valid] = top_n_picks(scores[valid], eligible[valid], spec.top)
        ev_days, ev_names, ev_groups = _group_rows(feats, h1.net, h1.valid, valid)
        ev_rel = np.concatenate(
            [_deciles(h1.net[d, n]) for d, n in _split(ev_days, ev_names, ev_groups)]
            or [np.empty(0, int)]
        )
        ndcg = ndcg_at(scores[ev_days, ev_names], ev_rel, ev_groups)
        daily = cohort_series(h1.net, picks)[valid]
        daily3 = cohort_series(h3.net, picks)[valid]
        taken = picks & np.isfinite(h1.net)
        extra = {
            "ndcg10": ndcg,
            "rows_train": len(tr[1]),
            "rows_scored": int(vd.size),
            "rows_eligible": int(eligible[valid].sum()),
            "picks": int(picks[valid].sum()),
            "days_picked": int(picks[valid].any(axis=1).sum()),
            "days_valid": len(valid),
        }
        folds[year] = FoldResult(
            daily,
            hold[valid],
            h1.net[taken],
            daily3,
            active=taken[valid].any(axis=1),
            extra=extra,
        )
    dates = np.concatenate(
        [np.asarray(bars.dates)[fold_rows(bars.dates, y)[2]] for y in folds]
        or [np.array([], "U10")]
    )
    daily = np.concatenate([folds[y].daily for y in folds] or [np.array([])])
    summary = write_variant(Path(out), spec.name, spec.config(), folds, daily, dates)
    count = int(trials)
    summary["dsr"] = deflated_sharpe(summary["mean_sharpe"], count, summary["days"])
    summary["dsr_trials"] = count
    write_json_atomic(Path(out) / summary["variant"] / "summary.json", summary, indent=2)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface (mirrors `hft.ml.meta_label`)."""
    parser = argparse.ArgumentParser(description="Cross-sectional ranking (wave 2 method B)")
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
    parser.add_argument("--trials", type=int, help="DSR trials (default: ledger + 8)")
    parser.add_argument("--record", type=Path, metavar="LEDGER", help="append ledger rows")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the selected variants of the universe, or summarize `--out`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.summarize:
        result = wave2_summarize(
            args.out,
            method="rank",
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
        s = run_rank(
            spec,
            bars,
            frame,
            spreads,
            out=args.out,
            trials=trials,
            years=years,
            rounds=rounds,
            threads=args.threads,
            allow_empty=args.smoke,
        )
        print(f"{spec.name} {s['variant']} passed={s['passed']} dsr={s['dsr']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
