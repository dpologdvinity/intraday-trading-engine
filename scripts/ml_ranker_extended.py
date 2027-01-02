"""Family L1: ML ranker on the extended survivorship-reduced S&P panel (2010-2022).

Implements docs/specs/2027-01-02-ml-ranker-extended-panel-preregistration.md with the plan
docs/plans/2027-01-02-ml-ranker-extended-panel.md on development years only: bars end at
2022-12-30 (the `development` split of `load_bars`, asserted at load), and the holdout and
test years are never read. Inputs are family J's (`scripts/accruals_extended.py`, loaded as
a module): the panel `data/tiingo-long`, the Amendment 1 identity verdicts, CIK map and
FSDS fiscal tables in `artifacts/accruals-ext/amendment-1/`, and its point-in-time mask.

* `features`: the panel (`hft.ml.ranker_ext.build_panel`: member rows from 2010 for
  training, every tradable cell of 2013-2022 for scoring) to `<out>/panel.npz`, with
  `features.json` (definitions) and `counts.json` (rows, names per date, missing shares,
  walk-forward sizes), all BEFORE any model is trained.
* `train-gbm --model gbm-h63|gbm-h21|shuffled-h63`: the lambdarank walk-forward (the null
  trains on targets permuted within date); `predictions-<model>.npy`, `<model>.json`.
* `train-mlp`: the MLP walk-forward at hold 63; `predictions-mlp-h63.npy`, `mlp-h63.json`.
  `--years` trains only some test years into `mlp-h63.part-*` files so folds can run in
  parallel processes; `merge-mlp` joins the parts (each year exactly once).
* `run`: the reproduction check (family J Amendment 1 hold-63 rule on 2010-2022 against its
  recorded summary), the 4 trials and the controls on 2013-2022, and `models.json` (rank IC
  per year, names a day).
* `summarize`: `wave2_summarize(method="ranker_ext", expected=4, pbo_per_session=True)`,
  the comparison table (DSR at ledger trials + 4) and per-year excess. `--record` is for
  the controller only.

    taskset -c 0-3,6-9 .venv/bin/python scripts/ml_ranker_extended.py features
    taskset -c 0-3,6-9 .venv/bin/python scripts/ml_ranker_extended.py train-gbm --model gbm-h63
    taskset -c 0-3,6-9 .venv/bin/python scripts/ml_ranker_extended.py train-gbm --model gbm-h21
    taskset -c 0-3,6-9 .venv/bin/python scripts/ml_ranker_extended.py train-gbm --model shuffled-h63
    taskset -c 0-3,6-9 .venv/bin/python scripts/ml_ranker_extended.py train-mlp
    taskset -c 0-3,6-9 .venv/bin/python scripts/ml_ranker_extended.py run
    .venv/bin/python scripts/ml_ranker_extended.py summarize
"""

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ml.earnings_broad import evaluate_variant
from hft.ml.evaluate import deflated_sharpe
from hft.ml.fundamentals_rank import factor_percentile, top_picks
from hft.ml.ranker_ext import (
    FEATURES,
    FIRST_TRAIN_YEAR,
    FUNDAMENTALS,
    GBM_PARAMS,
    GRADES,
    HOLDS,
    MLP_BATCH,
    MLP_HIDDEN,
    MLP_SEEDS,
    SHUFFLE_SEED,
    TEST_YEARS,
    TOP,
    WINSOR,
    Panel,
    build_panel,
    date_percentile,
    excess_returns,
    factor_matrix_by_cik,
    feature_matrices,
    first_rows,
    gbm_walk_forward,
    mlp_walk_forward,
    panel_counts,
    pit_picks,
    rank_ic_by_year,
    score_matrix,
    shuffle_within_dates,
    walk_forward_splits,
)
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.wave2 import (
    controls_table,
    variant_id,
    wave2_summarize,
    write_json_atomic,
    write_variant,
)

METHOD = "ranker_ext"
EXPECTED = 4
UNIVERSE = "sp500-pit-2010-2022-tiingo"
LAST_DATE = "2022-12-30"
GBM_MODELS = {"gbm-h63": 63, "gbm-h21": 21, "shuffled-h63": 63}
REPRODUCE = {"name": "accruals-top25-h63-pit-ext-tradable", "hold": 63}
FEATURE_LAGS = {
    "accruals": "(net income - CFO) / assets of the latest usable 10-K of the (symbol, year) CIK",
    "gp_a": "gross profit / assets, same 10-K rule",
    "roa": "net income / assets, same 10-K rule",
    "asset_growth": "assets / prior assets - 1, same 10-K rule",
    "accruals_pct": "per-date percentile of accruals among tradable names (>= 5 values)",
    "gp_a_pct": "per-date percentile of gp_a among tradable names (>= 5 values)",
    "roa_pct": "per-date percentile of roa among tradable names (>= 5 values)",
    "asset_growth_pct": "per-date percentile of asset_growth among tradable names (>= 5 values)",
    "ret_21": "close[d-1] / close[d-22] - 1",
    "ret_126": "close[d-1] / close[d-127] - 1",
    "ret_21_skip5": "close[d-6] / close[d-27] - 1 (21-session return skipping the last 5)",
    "vol_63": "std (ddof 1) of daily close-to-close returns on rows d-63..d-1",
    "low_max_21": "min(low[d-21..d-1]) / max(high[d-21..d-1])",
    "dollar_volume_rank_63": (
        "per-date percentile among tradable names of mean(close x volume) over rows d-63..d-1"
    ),
}


def _log(message: str) -> None:
    print(message, flush=True)


# inputs ----------------------------------------------------------------------------------


def _family_j():
    """`scripts/accruals_extended.py` as a module (its loaders and mask, unchanged)."""
    path = ROOT / "scripts" / "accruals_extended.py"
    spec = importlib.util.spec_from_file_location("accruals_extended", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _inputs(args: argparse.Namespace):
    """Family J module, development bars, mask, half spreads, fiscal tables, identity."""
    j = _family_j()
    ns = argparse.Namespace(root=args.root, out=args.j_out)
    built = j._built(ns)
    bars = load_bars(args.root, built["symbols"], "development")
    if str(bars.dates[-1]) > LAST_DATE:
        raise SystemExit(f"error: bars end {bars.dates[-1]}, after {LAST_DATE}")
    identity = j._identity(ns)
    mask, _ = j.masks(ns, bars, identity)
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    tables = j._cik_tables(ns)
    return j, bars, mask, spreads, tables, identity


def _fundamentals(j, bars, tables: dict, identity: dict) -> dict[str, np.ndarray]:
    """The four (D, S) factors; accruals must equal family J's `accruals_matrix`."""
    out = {
        f: factor_matrix_by_cik(tables, identity["year_cik"], bars.symbols, bars.dates, f)
        for f in FUNDAMENTALS
    }
    reference = j.accruals_matrix(tables, identity["year_cik"], bars.symbols, bars.dates)
    if not np.array_equal(reference, out["accruals"], equal_nan=True):
        raise SystemExit("error: accruals differ from family J's accruals_matrix")
    return out


# panel io --------------------------------------------------------------------------------


def write_panel(path: Path, panel: Panel) -> None:
    """Panel arrays as an uncompressed npz (local artifact, never committed)."""
    np.savez(
        path,
        rows=panel.rows.astype(np.int32),
        cols=panel.cols.astype(np.int32),
        dates=panel.dates.astype("U10"),
        x=panel.x,
        member=panel.member,
        **{f"excess_{h}": e for h, e in panel.excess.items()},
    )


def read_panel(path: Path) -> Panel:
    """Panel written by `write_panel`."""
    if not path.exists():
        raise SystemExit(f"error: {path} is missing; run `features` first")
    with np.load(path, allow_pickle=False) as z:
        return Panel(
            z["rows"].astype(int),
            z["cols"].astype(int),
            z["dates"].astype("U10"),
            z["x"],
            z["member"].astype(bool),
            {h: z[f"excess_{h}"].astype(float) for h in HOLDS},
        )


def _training_inputs(args: argparse.Namespace):
    """Panel and first rows; refuses unless counts.json exists (coverage precedes training)."""
    if not (args.out / "counts.json").exists():
        raise SystemExit("error: counts.json is missing; run `features` first")
    description = json.loads((args.out / "features.json").read_text())
    return read_panel(args.out / "panel.npz"), {
        int(y): r for y, r in description["first_rows"].items()
    }


def read_predictions(path: Path, panel: Panel) -> np.ndarray:
    """(N,) predictions aligned to the panel (length checked)."""
    if not path.exists():
        raise SystemExit(f"error: {path} is missing; train that model first")
    values = np.load(path)
    if values.shape != panel.rows.shape:
        raise SystemExit(f"error: {path} does not match the panel")
    return values


# features --------------------------------------------------------------------------------


def features_cmd(args: argparse.Namespace) -> int:
    """Build and write the panel, features.json and counts.json (no model is trained)."""
    start = time.time()
    j, bars, mask, spreads, tables, identity = _inputs(args)
    fundamentals = _fundamentals(j, bars, tables, identity)
    matrices = feature_matrices(bars, fundamentals)
    excess = {h: excess_returns(bars, spreads, mask, h) for h in HOLDS}
    firsts = first_rows(bars.dates)
    panel = build_panel(
        bars,
        mask,
        matrices,
        excess,
        first_train=firsts[FIRST_TRAIN_YEAR],
        first_score=firsts[TEST_YEARS[0]],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_panel(args.out / "panel.npz", panel)
    splits = {h: walk_forward_splits(panel, firsts, h) for h in HOLDS}
    counts = panel_counts(panel, splits, bars.dates)
    counts["panel"] = {
        "symbols": len(bars.symbols),
        "first_bar_date": str(bars.dates[0]),
        "last_bar_date": str(bars.dates[-1]),
        "mask_member_cells_2010_2022": int(mask[firsts[FIRST_TRAIN_YEAR] :].sum()),
    }
    write_json_atomic(args.out / "counts.json", counts, indent=2)
    description = {
        "spec": "docs/specs/2027-01-02-ml-ranker-extended-panel-preregistration.md",
        "plan": "docs/plans/2027-01-02-ml-ranker-extended-panel.md",
        "symbols": list(bars.symbols),
        "first_rows": {str(y): int(r) for y, r in firsts.items()},
        "first_bar_date": str(bars.dates[0]),
        "last_bar_date": str(bars.dates[-1]),
        "rows": (
            "training: point-in-time members with an open on d, 2010-2022; scored: every"
            " panel name with an open on d (the tradable pool), 2013-2022"
        ),
        "features": {f: {"lag": FEATURE_LAGS[f]} for f in FEATURES},
        "target": (
            "open[d+h] / open[d] - 1 minus the equal-weight point-in-time holding return"
            " over the same window, h in (63, 21)"
        ),
        "gbm": {
            "objective": "lambdarank",
            **GBM_PARAMS,
            "label": f"per-date grade floor({GRADES} * (rank - 0.5) / n) of the target",
            "input": "14 raw features, NaN kept",
        },
        "mlp": {
            "hidden": list(MLP_HIDDEN),
            "batch": MLP_BATCH,
            "seeds": list(MLP_SEEDS),
            "label": "per-date (rank - 0.5) / n - 0.5 of the target",
            "input": (
                f"winsorised at the training {WINSOR} percentiles, training-median imputed,"
                " z-scored, plus 14 missing indicators (28 columns)"
            ),
        },
    }
    write_json_atomic(args.out / "features.json", description, indent=2)
    _log(f"panel rows {counts['rows']} (members {counts['member_rows']})")
    for year, row in counts["per_year"].items():
        _log(
            f"{year}: dates {row['dates']} names {row['names_mean']:.0f} members "
            f"{row['members_mean']:.0f}"
        )
    _log(f"features done in {time.time() - start:.0f} s")
    return 0


# training --------------------------------------------------------------------------------


def _importances(gains: dict[str, np.ndarray]) -> dict:
    """Gain shares per feature, averaged over years, sorted descending."""
    shares = [g / g.sum() if g.sum() > 0 else g for g in gains.values()]
    mean = np.mean(shares, axis=0)
    return {FEATURES[i]: float(mean[i]) for i in np.argsort(-mean)}


def train_gbm(args: argparse.Namespace) -> int:
    """One lambdarank walk-forward: `gbm-h63`, `gbm-h21` or the null `shuffled-h63`."""
    start = time.time()
    panel, firsts = _training_inputs(args)
    hold = GBM_MODELS[args.model]
    target = panel.excess[hold]
    if args.model.startswith("shuffled"):
        target = shuffle_within_dates(target, panel.rows, SHUFFLE_SEED)
    splits = walk_forward_splits(panel, firsts, hold)
    predictions, gains = gbm_walk_forward(panel, splits, target, threads=args.threads, log=_log)
    np.save(args.out / f"predictions-{args.model}.npy", predictions)
    report = {
        "model": args.model,
        "hold": hold,
        "params": {"objective": "lambdarank", **GBM_PARAMS},
        "grades": GRADES,
        "shuffle_seed": SHUFFLE_SEED if args.model.startswith("shuffled") else None,
        # IC against the real target (for the null too: it should be near zero)
        "rank_ic": rank_ic_by_year(
            predictions, panel.excess[hold], panel.rows, panel.dates, panel.member
        ),
        "importance_gain_share": _importances(gains),
        "train_rows": {str(y): int(tr.size) for y, tr, _ in splits},
        "seconds": round(time.time() - start, 1),
    }
    write_json_atomic(args.out / f"{args.model}.json", report, indent=2)
    _log(f"{args.model} rank IC {report['rank_ic']}")
    return 0


def panel_sha256(path: Path) -> str:
    """SHA-256 of `panel.npz`, recorded in MLP parts so a merge cannot mix panels."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _mlp_part_name(years: list[int]) -> str:
    """File stem of the partial MLP output for `years` (see `train-mlp --years`)."""
    return f"mlp-h63.part-{years[0]}-{years[-1]}"


def train_mlp(args: argparse.Namespace) -> int:
    """The MLP walk-forward at hold 63 (CPU by default; `--device cuda` for a GPU).

    With `--years`, only those test years are trained and the output goes to
    `mlp-h63.part-<first>-<last>.{npy,json}`; `merge-mlp` joins the parts into the canonical
    files. Each fold trains from scratch with fixed seeds, so the split does not change any
    prediction; it only lets folds run in parallel processes.
    """
    import torch

    torch.set_num_threads(args.threads)
    start = time.time()
    panel, firsts = _training_inputs(args)
    hold = 63
    years = sorted(args.years) if args.years else list(TEST_YEARS)
    if not set(years) <= set(TEST_YEARS):
        raise SystemExit(f"error: --years must be within {TEST_YEARS[0]}-{TEST_YEARS[-1]}")
    splits = walk_forward_splits(panel, firsts, hold, years=years)
    predictions, logs = mlp_walk_forward(
        panel, splits, panel.excess[hold], firsts, hold, device=args.device, log=_log
    )
    stem = "mlp-h63" if years == list(TEST_YEARS) else _mlp_part_name(years)
    np.save(args.out / f"predictions-{stem}.npy", predictions)
    report = {
        "model": "mlp-h63",
        "hold": hold,
        "device": args.device,
        "hidden": list(MLP_HIDDEN),
        "batch": MLP_BATCH,
        "seeds": list(MLP_SEEDS),
        "threads": args.threads,
        "panel_sha256": panel_sha256(args.out / "panel.npz"),
        "years": years,
        "rank_ic": rank_ic_by_year(
            predictions, panel.excess[hold], panel.rows, panel.dates, panel.member
        ),
        "logs": logs,
        "seconds": round(time.time() - start, 1),
    }
    write_json_atomic(args.out / f"{stem}.json", report, indent=2)
    _log(f"{stem} rank IC {report['rank_ic']}")
    return 0


def merge_mlp_parts(
    parts: list[tuple[np.ndarray, dict]],
    years: list[int] | tuple[int, ...] = TEST_YEARS,
    *,
    sha256: str | None = None,
    required: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Join partial MLP walk-forwards into one prediction vector and report.

    Every year of `years` must come from exactly one part, and no row may be predicted by
    two parts. All parts must share the device, thread count (torch CPU results depend on
    it) and panel checksum, which must equal `sha256` when given. After the merge every
    `required` row must hold a finite prediction, so a part with missing scores cannot drop
    names from the picks. Any violation raises ValueError. Rank IC is left to the caller
    (it needs the panel); the logs and the seconds are combined.
    """
    if not parts:
        raise ValueError("no MLP parts to merge")
    for key in ("device", "threads", "panel_sha256"):
        values = {str(report.get(key)) for _, report in parts}
        if len(values) != 1:
            raise ValueError(f"MLP parts differ in {key}: {sorted(values)}")
    if sha256 is not None and parts[0][1].get("panel_sha256") != sha256:
        raise ValueError("MLP parts were trained on a different panel.npz")
    seen: list[int] = []
    for _, report in parts:
        seen.extend(report["years"])
    if sorted(seen) != sorted(years):
        raise ValueError(f"MLP parts cover years {sorted(seen)}, expected {sorted(years)}")
    merged = np.full(parts[0][0].shape, np.nan)
    logs: dict[str, list[dict]] = {}
    for predictions, report in parts:
        done = np.isfinite(predictions)
        if (done & np.isfinite(merged)).any():
            raise ValueError("two MLP parts predict the same rows")
        merged[done] = predictions[done]
        logs.update(report["logs"])
    report = {k: v for k, v in parts[0][1].items() if k not in ("years", "rank_ic", "logs")}
    report["years"] = sorted(seen)
    report["logs"] = {y: logs[y] for y in sorted(logs)}
    report["seconds"] = round(sum(r["seconds"] for _, r in parts), 1)
    report["parts"] = [[r["years"][0], r["years"][-1]] for _, r in parts]
    if required is not None and not np.isfinite(merged[np.asarray(required, bool)]).all():
        missing = int((~np.isfinite(merged[np.asarray(required, bool)])).sum())
        raise ValueError(f"merged MLP predictions miss {missing} required rows")
    return merged, report


def merge_mlp(args: argparse.Namespace) -> int:
    """Merge `mlp-h63.part-*` outputs into `predictions-mlp-h63.npy` and `mlp-h63.json`."""
    stems = sorted(p.stem for p in args.out.glob("mlp-h63.part-*.json"))
    parts = [
        (
            np.load(args.out / f"predictions-{stem}.npy"),
            json.loads((args.out / f"{stem}.json").read_text()),
        )
        for stem in stems
    ]
    panel, _ = _training_inputs(args)
    try:
        predictions, report = merge_mlp_parts(
            parts,
            sha256=panel_sha256(args.out / "panel.npz"),
            required=np.isin(panel.years, TEST_YEARS),
        )
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    report["rank_ic"] = rank_ic_by_year(
        predictions, panel.excess[63], panel.rows, panel.dates, panel.member
    )
    np.save(args.out / "predictions-mlp-h63.npy", predictions)
    write_json_atomic(args.out / "mlp-h63.json", report, indent=2)
    _log(f"mlp-h63 merged {report['parts']} rank IC {report['rank_ic']}")
    return 0


# run -------------------------------------------------------------------------------------


def variant_plan() -> list[tuple[str, dict]]:
    """`(name, config)`: the 4 pre-registered trials, then the controls (not trials)."""
    base = {
        "method": METHOD,
        "top": TOP,
        "universe": UNIVERSE,
        "pool": "tradable",
        "cohorts": "daily",
        "years": f"{TEST_YEARS[0]}-{TEST_YEARS[-1]}",
    }
    trials = (
        ("l1-gbm-top25-h63", "gbm-h63", 63),
        ("l1-gbm-top25-h21", "gbm-h21", 21),
        ("l1-mlp-top25-h63", "mlp-h63", 63),
        ("l1-ensemble-top25-h63", "ensemble-h63", 63),
    )
    plan = [(n, base | {"rule": n, "model": m, "hold": h}) for n, m, h in trials]
    control = base | {"control": True}
    controls = (
        ("control-accruals-a1-top25-h63", "accruals-rule", 63, TOP),
        ("control-accruals-a1-top25-h21", "accruals-rule", 21, TOP),
        ("control-shuffled-gbm-top25-h63", "shuffled-h63", 63, TOP),
        ("control-pit-holding-h63", "holding", 63, 0),
        ("control-pit-holding-h21", "holding", 21, 0),
    )
    plan += [(n, control | {"rule": n, "model": m, "hold": h, "top": t}) for n, m, h, t in controls]
    return plan


def _recorded(folder: Path, name: str) -> dict:
    """The summary of variant `name` under `folder`."""
    for path in sorted(folder.iterdir()):
        summary = path / "summary.json"
        if summary.exists():
            data = json.loads(summary.read_text())
            if data.get("name") == name:
                return data
    raise SystemExit(f"error: no recorded variant {name} under {folder}")


def reproduce(args: argparse.Namespace, bars, mask, spreads, rule: np.ndarray) -> dict:
    """Family J Amendment 1's hold-63 rule on 2010-2022 against its recorded summary."""
    config = {"method": "reproduction", "rule": REPRODUCE["name"], "hold": REPRODUCE["hold"]}
    folds, daily, dates = evaluate_variant(
        bars, spreads, rule, hold=REPRODUCE["hold"], universe=mask, years=range(2010, 2023)
    )
    mine = write_variant(
        args.out / "reproduction",
        REPRODUCE["name"],
        config,
        folds,
        daily,
        dates,
        hold=REPRODUCE["hold"],
        per_fold_3x=False,
    )
    recorded = _recorded(args.j_out, REPRODUCE["name"])
    keys = ("trades", "net_bp", "excess_bp", "ci_low", "ci_high", "net_bp_3x", "mean_sharpe")
    result = {
        "name": REPRODUCE["name"],
        "recorded": {k: recorded[k] for k in keys},
        "reproduced": {k: mine[k] for k in keys},
    }
    result["matches"] = bool(
        recorded["trades"] == mine["trades"]
        and all(np.isclose(recorded[k], mine[k], rtol=1e-9, atol=1e-12) for k in keys[1:])
    )
    write_json_atomic(args.out / "reproduction.json", result, indent=2)
    return result


def run(args: argparse.Namespace) -> int:
    """Reproduction check, then the 4 trials and the controls on 2013-2022; models.json."""
    start = time.time()
    panel, _ = _training_inputs(args)
    j, bars, mask, spreads, tables, identity = _inputs(args)
    description = json.loads((args.out / "features.json").read_text())
    if description["symbols"] != list(bars.symbols):
        raise SystemExit("error: panel symbols differ from the loaded bars")
    shape = mask.shape
    if not np.array_equal(panel.member, mask[panel.rows, panel.cols]):
        raise SystemExit("error: panel member flags differ from the point-in-time mask")
    accruals = j.accruals_matrix(tables, identity["year_cik"], bars.symbols, bars.dates)
    rule_score = factor_percentile(j.tradable(accruals, bars.opens), "accruals")
    rule = top_picks(rule_score, TOP) & mask
    check = reproduce(args, bars, mask, spreads, rule)
    _log(f"reproduction {check['reproduced']} matches={check['matches']}")
    if not check["matches"]:
        _log("error: the family J Amendment 1 rule does not reproduce; no trial is scored")
        return 2
    preds = {m: read_predictions(args.out / f"predictions-{m}.npy", panel) for m in GBM_MODELS}
    preds["mlp-h63"] = read_predictions(args.out / "predictions-mlp-h63.npy", panel)
    tested = np.isin(panel.years, TEST_YEARS)
    for model, values in preds.items():
        if not np.isfinite(values[tested]).all():
            raise SystemExit(f"error: {model} predictions miss scored rows of 2013-2022")
    preds["ensemble-h63"] = (
        date_percentile(preds["gbm-h63"], panel.rows)
        + date_percentile(preds["mlp-h63"], panel.rows)
    ) / 2
    tradable = np.isfinite(np.asarray(bars.opens, float))
    names_per_day: dict[str, float] = {}
    for name, config in variant_plan():
        model, hold = config["model"], config["hold"]
        if model in preds:
            score = score_matrix(panel, np.where(tested, preds[model], np.nan), shape)
            picks = pit_picks(score, mask, TOP)
        elif model == "accruals-rule":
            picks = rule
        else:  # point-in-time holding: every mask name with a bar
            picks = mask & tradable
        folds, daily, dates = evaluate_variant(
            bars, spreads, picks, hold=hold, universe=mask, years=TEST_YEARS
        )
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=hold, per_fold_3x=False
        )
        rows = np.isin(np.asarray(bars.dates).astype("U4").astype(int), TEST_YEARS)
        per_day = picks[rows].sum(axis=1)
        names_per_day[name] = float(per_day[per_day > 0].mean()) if (per_day > 0).any() else 0.0
        _log(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} ci=[{summary['ci_low'] * 1e4:+.1f}, "
            f"{summary['ci_high'] * 1e4:+.1f}] sharpe={summary['sharpe']:.2f} "
            f"passed={summary['passed']}"
        )
    rule_panel = rule_score[panel.rows, panel.cols]
    on_rule = panel.member & np.isfinite(rule_panel)
    ic = {}
    for model, series in preds.items():
        hold = 21 if model.endswith("h21") else 63
        target = panel.excess[hold]
        ic[model] = rank_ic_by_year(series, target, panel.rows, panel.dates, panel.member)
        ic[f"{model} on accruals rows"] = rank_ic_by_year(
            series, target, panel.rows, panel.dates, on_rule
        )
    for hold in HOLDS:
        ic[f"accruals-rule-h{hold}"] = rank_ic_by_year(
            np.where(tested, rule_panel, np.nan),
            panel.excess[hold],
            panel.rows,
            panel.dates,
            on_rule,
        )
    models = {
        "rank_ic": ic,
        "names_per_day": names_per_day,
        "importance_gain_share": {
            m: json.loads((args.out / f"{m}.json").read_text())["importance_gain_share"]
            for m in GBM_MODELS
        },
        "mlp_best_epochs": {
            y: [r["best_epoch"] for r in v]
            for y, v in json.loads((args.out / "mlp-h63.json").read_text())["logs"].items()
        },
        "seconds": round(time.time() - start, 1),
    }
    write_json_atomic(args.out / "models.json", models, indent=2)
    return 0


# summarize -------------------------------------------------------------------------------


def comparison(out: Path, trials: int) -> list[dict]:
    """Every variant with its DSR at `trials`, in plan order."""
    rows = []
    for name, config in variant_plan():
        path = Path(out) / variant_id(config) / "summary.json"
        if not path.exists():
            continue
        s = json.loads(path.read_text())
        rows.append(
            {
                "name": name,
                "trial": not config.get("control", False),
                "trades": s["trades"],
                "net_bp": s["net_bp"],
                "excess_bp": s["excess_bp"],
                "ci_low_bp": s["ci_low"] * 1e4,
                "ci_high_bp": s["ci_high"] * 1e4,
                "net_bp_3x": s["net_bp_3x"],
                "sharpe": s["mean_sharpe"],
                "dsr": deflated_sharpe(s["mean_sharpe"], trials, s["days"]),
                "passed": s["passed"],
                "fold_excess_bp": s["fold_excess_bp"],
            }
        )
    return rows


def _table(rows: list[dict]) -> str:
    head = (
        f"{'name':<34}{'trades':>9}{'net bp':>9}{'excess':>9}{'CI low':>9}{'CI high':>9}"
        f"{'3x bp':>8}{'Sharpe':>8}{'DSR':>6} pass"
    )
    lines = [head]
    for r in rows:
        lines.append(
            f"{r['name']:<34}{r['trades']:>9}{r['net_bp']:>+9.1f}{r['excess_bp']:>+9.1f}"
            f"{r['ci_low_bp']:>+9.1f}{r['ci_high_bp']:>+9.1f}{r['net_bp_3x']:>+8.1f}"
            f"{r['sharpe']:>8.2f}{r['dsr']:>6.2f} {'pass' if r['passed'] else 'fail'}"
        )
    return "\n".join(lines)


def summarize(args: argparse.Namespace) -> int:
    """Score the 4 trials, print the comparison and per-year excess, write comparison.json."""
    result = wave2_summarize(
        args.out,
        method=METHOD,
        expected=args.expected,
        ledger=args.record,
        record=args.record is not None,
        pbo_per_session=True,
    )
    rows = comparison(args.out, result["trials"])
    write_json_atomic(
        args.out / "comparison.json",
        {"trials": result["trials"], "pbo": result["pbo"], "rows": rows},
        indent=2,
    )
    print(_table(rows))
    print(f"trials={result['trials']} pbo={result['pbo']} complete={result['complete']}")
    for r in rows:
        if r["trial"]:
            cells = " ".join(f"{y}:{v:+.0f}" for y, v in sorted(r["fold_excess_bp"].items()))
            print(f"per-year excess bp {r['name']}: {cells}")
    for v in result["variants"].values():
        verdict = (
            "candidate" if v["candidate"] else ("pass below the gate" if v["passed"] else "fail")
        )
        print(f"{v['name']}: DSR {v['deflated_sharpe']:.2f} verdict={verdict}")
    text = controls_table(result)
    if text:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with features, train-gbm, train-mlp, merge-mlp, run and summarize."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    out = Path("artifacts/l1-ranker")
    handlers = (
        ("features", features_cmd),
        ("train-gbm", train_gbm),
        ("train-mlp", train_mlp),
        ("merge-mlp", merge_mlp),
        ("run", run),
    )
    for name, handler in handlers:
        cmd = sub.add_parser(name)
        cmd.set_defaults(handler=handler)
        cmd.add_argument("--root", type=Path, default=Path("data/tiingo-long"))
        cmd.add_argument(
            "--j-out",
            type=Path,
            default=Path("artifacts/accruals-ext/amendment-1"),
            help="family J Amendment 1 identity.json, fsds-fiscal-tables.json and variants",
        )
        cmd.add_argument("--out", type=Path, default=out)
        cmd.add_argument("--half-spread-default", type=float, default=5.0)
        cmd.add_argument("--threads", type=int, default=8)
        if name == "train-gbm":
            cmd.add_argument("--model", choices=sorted(GBM_MODELS), required=True)
        if name == "train-mlp":
            cmd.add_argument(
                "--years", type=int, nargs="+", help="train only these test years (a part)"
            )
            cmd.add_argument(
                "--device", default="cpu", help="torch device for the MLP (cpu or cuda)"
            )
    summ = sub.add_parser("summarize")
    summ.set_defaults(handler=summarize)
    summ.add_argument("--out", type=Path, default=out)
    summ.add_argument("--expected", type=int, default=EXPECTED)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file (controller)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
