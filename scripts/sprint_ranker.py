"""Family G: point-in-time cross-sectional ML ranker (gbm, mlp, ensemble) and its controls.

Implements docs/specs/2026-12-31-ml-ranker-pit-preregistration.md on development years only
(bars through 2022; the holdout and test years are never read).

* `features`: the monthly panel (`hft.ml.ranker.build_panel`) over the point-in-time mask
  of family H (members, exclusions from `artifacts/sprint-h/coverage.json`, dead bars),
  written to `<out>/panel.parquet` with `features.json` (every column and its lag) and
  `counts.json` (rows per year, names per date, missing shares, walk-forward row counts),
  all BEFORE any model is trained.
* `train-gbm`: LightGBM walk-forward 2018..2022 (seeds 1..5 averaged) on the demeaned
  target, plus the null model (the same LightGBM on targets permuted within date);
  writes `predictions-gbm.parquet`, `predictions-shuffled.parquet` and `gbm.json`.
* `train-mlp`: the fixed MLP walk-forward (CPU here; disclosed), `predictions-mlp.parquet`
  and `mlp.json`.
* `run`: the 5 trials (gbm/mlp top 10 and 25, ensemble top 25; hold 21, month-start
  cohorts) and the controls (not trials): PIT accruals top 25 hold 63, PIT momentum
  126/21 top 10 hold 21 (the family-H rules, daily cohorts), the same momentum on
  month-start rows only, equal-weight PIT holding on month-start rows, and the
  features-shuffled null (gbm top 25). Scored with `evaluate_variant` (holding over PIT
  members) on the test years 2018..2022 only and `write_variant(hold=21|63,
  per_fold_3x=False)`. Writes `models.json` (importances and per-year rank IC).
* `summarize`: `wave2_summarize(method="ranker", expected=5, pbo_per_session=True)`;
  `--record LEDGER` appends the ledger rows once (the controller does that, never a run).

    taskset -c 0-3,6-9 .venv/bin/python scripts/sprint_ranker.py features
    taskset -c 0-3,6-9 .venv/bin/python scripts/sprint_ranker.py train-gbm
    taskset -c 0-3,6-9 .venv/bin/python scripts/sprint_ranker.py train-mlp
    taskset -c 0-3,6-9 .venv/bin/python scripts/sprint_ranker.py run
    .venv/bin/python scripts/sprint_ranker.py summarize --out artifacts/sprint-g
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ideas.signals import momentum
from hft.ml.earnings_broad import evaluate_variant, resolve_sessions
from hft.ml.fundamentals import FACTORS, FiscalYear, factor_matrix
from hft.ml.fundamentals_rank import factor_percentile, top_picks
from hft.ml.issuance import SharesFact, issuance_matrix
from hft.ml.membership import dead_bar_mask, load_membership, pit_mask
from hft.ml.ranker import (
    FEATURES,
    GBM_PARAMS,
    HORIZON,
    SEEDS,
    TEST_YEARS,
    Panel,
    build_panel,
    date_ranks,
    gbm_walk_forward,
    mlp_walk_forward,
    month_start_rows,
    price_features,
    rank_ic_by_year,
    ranker_picks,
    shuffle_within_date,
    walk_forward_splits,
)
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.value_ratios import value_matrices
from hft.ml.wave2 import (
    FoldResult,
    controls_table,
    wave2_summarize,
    write_json_atomic,
    write_variant,
)

METHOD = "ranker"
EXPECTED = 5
HOLD = 21
ACCRUALS_HOLD = 63
SHUFFLE_SEED = 0
MOMENTUM = {"lookback": 126, "skip": 21, "top": 10}
FEATURE_LAGS = {
    "mom_126_21": "close[d-22] / close[d-148] - 1 (126-session return skipping 21)",
    "ret_21": "close[d-1] / close[d-22] - 1",
    "vol_63": "std (ddof 1) of daily close-to-close returns on rows d-63..d-1",
    "high52": "close[d-1] / max(high[d-252..d-1])",
    "log_dollar_vol_63": "log mean(close x volume) over rows d-63..d-1 (volume <= 0 missing)",
    "low_max_21": "max daily return over rows d-21..d-1",
    "accruals": "(net income - CFO) / assets, latest 10-K usable from the 2nd session after filing",
    "roa": "net income / assets, same 10-K rule",
    "gp_a": "gross profit / assets, same 10-K rule",
    "asset_growth": "assets / prior assets - 1, same 10-K rule",
    "net_issuance": "12-month share growth latest / year-ago - 1 (10-Q/10-K, 2nd session after filing)",
    "btm": "book equity / (shares x price at close[d-1]), 10-K rule",
    "ep": "net income / market cap at close[d-1], 10-K rule",
    "fcfp": "(CFO - capex) / market cap at close[d-1], 10-K rule",
}
MODELS = ("gbm", "mlp")


# shared loading -------------------------------------------------------------------------


def _symbols(args: argparse.Namespace) -> list[str]:
    """Universe tickers with a 1Day folder (as family H)."""
    return [s for s in read_symbol_file(args.symbols_file) if (args.root / "1Day" / s).is_dir()]


def _inputs(args: argparse.Namespace):
    """Development bars, half spreads and the point-in-time mask of family H."""
    cover = args.coverage
    if not cover.exists():
        raise SystemExit(f"error: {cover} is missing; run scripts/sprint_pit.py coverage first")
    excluded = json.loads(cover.read_text())["excluded"]
    membership = load_membership(args.root / "membership.json")
    bars = load_bars(args.root, _symbols(args), "development")
    resolve_sessions(args.calendar_root, args.root, bars)  # calendar identity check
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    mask = pit_mask(membership, bars, excluded, dead=dead_bar_mask(bars))
    return bars, spreads, mask, excluded


def _read_json(path: Path) -> dict:
    """JSON from `path`; SystemExit names a missing input."""
    if not path.exists():
        raise SystemExit(f"error: {path} is missing")
    return json.loads(path.read_text())


def fundamentals(args: argparse.Namespace, bars) -> dict[str, np.ndarray]:
    """(D, S) point-in-time fundamentals of the panel from the cached extractions."""
    tables = {
        s: [FiscalYear(**r) for r in rows] for s, rows in _read_json(args.fiscal_tables).items()
    }
    value_tables = {
        s: [FiscalYear(**r) for r in rows] for s, rows in _read_json(args.value_tables).items()
    }
    series = {
        s: [SharesFact(**r) for r in rows] for s, rows in _read_json(args.shares_series).items()
    }
    out = {f: factor_matrix(tables, bars.symbols, bars.dates, f) for f in FACTORS}
    out["net_issuance"] = -issuance_matrix(series, bars.symbols, bars.dates)
    raw = bars.closes * bars.factors if bars.factors is not None else bars.closes
    out.update(value_matrices(value_tables, bars.symbols, bars.dates, raw, bars.closes))
    return out


def first_rows(dates) -> dict[int, int]:
    """Bar row of the first session of each year."""
    out: dict[int, int] = {}
    for i, d in enumerate(dates):
        out.setdefault(int(str(d)[:4]), i)
    return out


# panel io --------------------------------------------------------------------------------


def write_panel(path: Path, panel: Panel, symbols) -> None:
    """Panel as parquet: keys, raw values, percentiles, indicators, forward and target."""
    f = len(FEATURES)
    columns = {
        "date": pa.array(panel.dates.astype(str)),
        "symbol": pa.array([symbols[c] for c in panel.cols]),
        "row": pa.array(panel.rows.astype(np.int32)),
        "col": pa.array(panel.cols.astype(np.int32)),
    }
    for k, name in enumerate(FEATURES):
        columns[f"{name}_raw"] = pa.array(panel.raw[:, k])
        columns[name] = pa.array(panel.x[:, k])
        columns[f"{name}_missing"] = pa.array(panel.x[:, f + k])
    columns["forward"] = pa.array(panel.forward)
    columns["target"] = pa.array(panel.target)
    pq.write_table(pa.table(columns), path)


def read_panel(path: Path) -> Panel:
    """Panel written by `write_panel`."""
    if not path.exists():
        raise SystemExit(f"error: {path} is missing; run `features` first")
    t = pq.read_table(path).to_pydict()
    x = np.column_stack(
        [np.asarray(t[n], np.float32) for n in FEATURES]
        + [np.asarray(t[f"{n}_missing"], np.float32) for n in FEATURES]
    )
    return Panel(
        np.asarray(t["row"], int),
        np.asarray(t["col"], int),
        np.asarray(t["date"]).astype("U10"),
        np.column_stack([np.asarray(t[f"{n}_raw"], float) for n in FEATURES]),
        x,
        np.asarray(t["forward"], float),
        np.asarray(t["target"], float),
    )


def write_predictions(path: Path, panel: Panel, values: np.ndarray) -> None:
    """Per-row predictions keyed like the panel."""
    pq.write_table(
        pa.table(
            {
                "date": pa.array(panel.dates.astype(str)),
                "row": pa.array(panel.rows.astype(np.int32)),
                "col": pa.array(panel.cols.astype(np.int32)),
                "prediction": pa.array(np.asarray(values, float)),
            }
        ),
        path,
    )


def read_predictions(path: Path, panel: Panel) -> np.ndarray:
    """Predictions aligned to `panel` (keys checked)."""
    if not path.exists():
        raise SystemExit(f"error: {path} is missing; train that model first")
    t = pq.read_table(path).to_pydict()
    if not (
        np.array_equal(np.asarray(t["row"]), panel.rows)
        and np.array_equal(np.asarray(t["col"]), panel.cols)
    ):
        raise SystemExit(f"error: {path} keys do not match the panel")
    return np.asarray(t["prediction"], float)


# features --------------------------------------------------------------------------------


def panel_counts(panel: Panel, dates, splits) -> dict:
    """Row counts per year, names per date, missing shares and walk-forward sizes."""
    years = panel.years
    out: dict = {"rows": len(panel.rows), "per_year": {}}
    for year in sorted(set(years.tolist())):
        idx = years == year
        per_date = [int((panel.dates == d).sum()) for d in np.unique(panel.dates[idx])]
        missing = panel.x[idx, len(FEATURES) :].mean(axis=0)
        out["per_year"][str(year)] = {
            "rows": int(idx.sum()),
            "dates": len(per_date),
            "names_min": min(per_date),
            "names_max": max(per_date),
            "names_mean": float(np.mean(per_date)),
            "finite_target": int(np.isfinite(panel.target[idx]).sum()),
            "missing_share": {f: float(m) for f, m in zip(FEATURES, missing, strict=True)},
        }
    out["walk_forward"] = {
        str(y): {
            "train_rows": int(tr.size),
            "test_rows": int(te.size),
            "last_train_date": str(max(panel.dates[tr])) if tr.size else None,
            "last_train_exit": str(dates[int(panel.rows[tr].max()) + HORIZON]) if tr.size else None,
            "first_test_date": str(min(panel.dates[te])) if te.size else None,
        }
        for y, tr, te in splits
    }
    return out


def features_cmd(args: argparse.Namespace) -> int:
    """Build and write the panel, features.json and counts.json (no model is trained)."""
    bars, _, mask, excluded = _inputs(args)
    matrices = {**price_features(bars), **fundamentals(args, bars)}
    rows = month_start_rows(bars.dates)
    panel = build_panel(bars, mask, matrices, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_panel(args.out / "panel.parquet", panel, bars.symbols)
    splits = walk_forward_splits(panel, first_rows(bars.dates))
    counts = panel_counts(panel, bars.dates, splits)
    write_json_atomic(args.out / "counts.json", counts, indent=2)
    description = {
        "spec": "docs/specs/2026-12-31-ml-ranker-pit-preregistration.md",
        "symbols": list(bars.symbols),
        "excluded": excluded,
        "first_bar_date": str(bars.dates[0]),
        "last_bar_date": str(bars.dates[-1]),
        "decision_rows": "first session of each calendar month; entry at the open of d",
        "eligible": "PIT member (family-H mask: membership, exclusions, dead bars) with an open on d",
        "features": {f: {"lag": FEATURE_LAGS[f]} for f in FEATURES},
        "columns": {
            "<feature>_raw": "raw value (NaN missing)",
            "<feature>": "per-date percentile among the date's panel rows; 0.5 when missing",
            "<feature>_missing": "1 when the raw value is missing or the date has < 5 values",
            "forward": f"open[d+{HORIZON}] / open[d] - 1 (NaN past the data)",
            "target": "forward minus the date's mean forward",
        },
        "model_input": "percentiles of FEATURES then their missing indicators (28 columns)",
    }
    write_json_atomic(args.out / "features.json", description, indent=2)
    print(f"panel rows {counts['rows']}")
    for year, row in counts["per_year"].items():
        print(f"{year}: rows {row['rows']} dates {row['dates']} names {row['names_mean']:.0f}")
    for year, row in counts["walk_forward"].items():
        print(f"test {year}: train {row['train_rows']} (last exit {row['last_train_exit']})")
    return 0


# training --------------------------------------------------------------------------------


def _training_inputs(args: argparse.Namespace):
    """Panel and splits; refuses unless counts.json exists (counts precede training)."""
    if not (args.out / "counts.json").exists():
        raise SystemExit("error: counts.json is missing; run `features` first")
    panel = read_panel(args.out / "panel.parquet")
    # first rows from the panel's own decision rows: the first panel date of each year is the
    # year's first session (month-start of January), so its bar row is the first decision.
    first = {}
    for year, row in zip(panel.years, panel.rows, strict=True):
        first[int(year)] = min(first.get(int(year), row), row)
    return panel, walk_forward_splits(panel, first)


def _importances(gains: dict[str, np.ndarray]) -> dict:
    """Gain shares per input column, averaged over years, sorted descending."""
    names = list(FEATURES) + [f"{f}_missing" for f in FEATURES]
    shares = [g / g.sum() if g.sum() > 0 else g for g in gains.values()]
    mean = np.mean(shares, axis=0)
    order = np.argsort(-mean)
    return {names[i]: float(mean[i]) for i in order}


def train_gbm(args: argparse.Namespace) -> int:
    """LightGBM walk-forward on the real and the within-date shuffled targets."""
    panel, splits = _training_inputs(args)
    report = {"params": GBM_PARAMS, "seeds": list(SEEDS)}
    shuffled = shuffle_within_date(panel.target, panel.dates, SHUFFLE_SEED)
    for name, target in (("gbm", panel.target), ("shuffled", shuffled)):
        predictions, gains = gbm_walk_forward(panel, splits, target, threads=args.threads)
        write_predictions(args.out / f"predictions-{name}.parquet", panel, predictions)
        report[name] = {
            "rank_ic": rank_ic_by_year(predictions, panel),
            "importance_gain_share": _importances(gains),
        }
        print(f"{name} rank IC {report[name]['rank_ic']}", flush=True)
    report["shuffle_seed"] = SHUFFLE_SEED
    write_json_atomic(args.out / "gbm.json", report, indent=2)
    return 0


def train_mlp(args: argparse.Namespace) -> int:
    """The fixed MLP walk-forward on `--device` (CPU fallback disclosed in mlp.json)."""
    import torch

    torch.set_num_threads(args.threads)
    panel, splits = _training_inputs(args)
    predictions, logs = mlp_walk_forward(panel, splits, panel.target, device=args.device)
    write_predictions(args.out / "predictions-mlp.parquet", panel, predictions)
    report = {
        "device": args.device,
        "cpu_fallback": args.device == "cpu",
        "seeds": list(SEEDS),
        "rank_ic": rank_ic_by_year(predictions, panel),
        "logs": logs,
    }
    write_json_atomic(args.out / "mlp.json", report, indent=2)
    print(f"mlp rank IC {report['rank_ic']}")
    return 0


# run -------------------------------------------------------------------------------------


def variant_plan() -> list[tuple[str, dict]]:
    """`(name, config)`: the 5 pre-registered trials, then the controls (not trials)."""
    base = {"method": METHOD, "hold": HOLD, "universe": "broad-pit", "cohorts": "month-start"}
    plan = [
        ("gbm-top10", {**base, "model": "gbm", "top": 10}),
        ("gbm-top25", {**base, "model": "gbm", "top": 25}),
        ("mlp-top10", {**base, "model": "mlp", "top": 10}),
        ("mlp-top25", {**base, "model": "mlp", "top": 25}),
        ("ensemble-top25", {**base, "model": "ensemble", "top": 25}),
    ]
    control = {**base, "control": True}
    plan += [
        ("control-features-shuffled-gbm-top25", {**control, "model": "shuffled", "top": 25}),
        ("control-pit-holding", {**control, "model": "holding"}),
        (
            "control-pit-accruals-top25-h63",
            {**control, "model": "accruals", "top": 25, "hold": ACCRUALS_HOLD, "cohorts": "daily"},
        ),
        (
            "control-pit-momentum-126-21-top10-h21",
            {**control, "model": "momentum", "top": 10, "cohorts": "daily"},
        ),
        (
            "control-pit-momentum-126-21-top10-monthstart",
            {**control, "model": "momentum", "top": 10},
        ),
    ]
    return plan


def restrict_years(folds: dict[int, FoldResult], dates, years=TEST_YEARS):
    """Folds of `years` only, with the pooled daily series and dates rebuilt."""
    years_of = np.array([int(str(d)[:4]) for d in dates])
    kept = {y: folds[y] for y in years if y in folds}
    daily = np.concatenate([kept[y].daily for y in kept]) if kept else np.empty(0)
    pooled = np.concatenate([np.asarray(dates)[years_of == y] for y in kept]) if kept else []
    return kept, daily, np.asarray(pooled)


def run(args: argparse.Namespace) -> int:
    """Score the 5 trials and the controls on the test years and write models.json."""
    panel = read_panel(args.out / "panel.parquet")
    bars, spreads, mask, _ = _inputs(args)
    description = _read_json(args.out / "features.json")
    if description["symbols"] != list(bars.symbols):
        raise SystemExit("error: panel symbols differ from the loaded bars")
    shape = mask.shape
    preds = {m: read_predictions(args.out / f"predictions-{m}.parquet", panel) for m in MODELS}
    preds["shuffled"] = read_predictions(args.out / "predictions-shuffled.parquet", panel)
    preds["ensemble"] = (
        date_ranks(preds["gbm"], panel.dates) + date_ranks(preds["mlp"], panel.dates)
    ) / 2
    tested = np.isin(panel.years, TEST_YEARS)
    starts = np.zeros(shape, bool)
    starts[panel.rows[tested], :] = True  # month-start decision rows of the test years
    accruals = factor_percentile(
        factor_matrix(
            {
                s: [FiscalYear(**r) for r in rows]
                for s, rows in _read_json(args.fiscal_tables).items()
            },
            bars.symbols,
            bars.dates,
            "accruals",
        ),
        "accruals",
    )
    for name, config in variant_plan():
        model = config["model"]
        if model in preds:
            picks = ranker_picks(
                panel, np.where(tested, preds[model], np.nan), shape, config["top"]
            )
        elif model == "holding":
            picks = mask & starts
        elif model == "accruals":
            picks = top_picks(accruals, config["top"]) & mask
        else:
            picks = momentum(bars, MOMENTUM) & mask
            if config["cohorts"] == "month-start":
                picks &= starts
        folds, _, dates = evaluate_variant(bars, spreads, picks, hold=config["hold"], universe=mask)
        folds, daily, dates = restrict_years(folds, bars.dates)
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=config["hold"], per_fold_3x=False
        )
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} ci=[{summary['ci_low'] * 1e4:+.1f}, "
            f"{summary['ci_high'] * 1e4:+.1f}] sharpe={summary['sharpe']:.2f} "
            f"passed={summary['passed']}",
            flush=True,
        )
    gbm = _read_json(args.out / "gbm.json")
    mlp = _read_json(args.out / "mlp.json")
    models = {
        "rank_ic": {
            "gbm": gbm["gbm"]["rank_ic"],
            "mlp": mlp["rank_ic"],
            "ensemble": rank_ic_by_year(preds["ensemble"], panel),
            "shuffled": gbm["shuffled"]["rank_ic"],
        },
        "importance_gain_share": {
            "gbm": gbm["gbm"]["importance_gain_share"],
            "shuffled": gbm["shuffled"]["importance_gain_share"],
        },
        "mlp_device": mlp["device"],
        "mlp_best_epochs": {y: [r["best_epoch"] for r in v] for y, v in mlp["logs"].items()},
    }
    write_json_atomic(args.out / "models.json", models, indent=2)
    return 0


# summarize -------------------------------------------------------------------------------


def _table(result: dict) -> str:
    """Plain-text table of the scored trials."""
    head = (
        f"{'name':<18}{'trades':>8}{'net bp':>9}{'excess':>9}{'CI low':>9}{'CI high':>9}"
        f"{'3x bp':>8}{'Sharpe':>8}{'DSR':>6} pass"
    )
    lines = [head]
    for s in sorted(result["variants"].values(), key=lambda s: s["name"]):
        lines.append(
            f"{s['name']:<18}{s['trades']:>8}{s['net_bp']:>+9.1f}{s['excess_bp']:>+9.1f}"
            f"{s['ci_low'] * 1e4:>+9.1f}{s['ci_high'] * 1e4:>+9.1f}{s['net_bp_3x']:>+8.1f}"
            f"{s['mean_sharpe']:>8.2f}{s['deflated_sharpe']:>6.2f} "
            f"{'pass' if s['passed'] else 'fail'}"
        )
    return "\n".join(lines)


def summarize(args: argparse.Namespace) -> int:
    """Score the 5 trials (controls are not trials) and print the tables."""
    result = wave2_summarize(
        args.out,
        method=METHOD,
        expected=args.expected,
        ledger=args.record,
        record=args.record is not None,
        pbo_per_session=True,
    )
    print(_table(result))
    print(f"trials={result['trials']} pbo={result['pbo']} complete={result['complete']}")
    text = controls_table(result)
    if text:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with `features`, `train-gbm`, `train-mlp`, `run` and `summarize`."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    out = Path("artifacts/sprint-g")

    def data_args(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument("--symbols-file", type=Path, default=Path("configs/sp500-2026-12-26.txt"))
        cmd.add_argument("--root", type=Path, default=Path("data/ml-broad"))
        cmd.add_argument("--calendar-root", type=Path, default=Path("data/ml"))
        cmd.add_argument("--coverage", type=Path, default=Path("artifacts/sprint-h/coverage.json"))
        cmd.add_argument(
            "--fiscal-tables", type=Path, default=Path("artifacts/fundamentals/fiscal-tables.json")
        )
        cmd.add_argument(
            "--value-tables", type=Path, default=Path("artifacts/sprint-f/fiscal-tables-value.json")
        )
        cmd.add_argument(
            "--shares-series", type=Path, default=Path("artifacts/sprint-d/shares-series.json")
        )
        cmd.add_argument("--half-spread-default", type=float, default=5.0)

    feat = sub.add_parser("features")
    feat.set_defaults(handler=features_cmd)
    data_args(feat)
    feat.add_argument("--out", type=Path, default=out)

    gbm = sub.add_parser("train-gbm")
    gbm.set_defaults(handler=train_gbm)
    gbm.add_argument("--out", type=Path, default=out)
    gbm.add_argument("--threads", type=int, default=1)  # threads > 1 ran 50x slower here

    mlp = sub.add_parser("train-mlp")
    mlp.set_defaults(handler=train_mlp)
    mlp.add_argument("--out", type=Path, default=out)
    mlp.add_argument("--threads", type=int, default=8)
    mlp.add_argument("--device", default="cpu")

    run_cmd = sub.add_parser("run")
    run_cmd.set_defaults(handler=run)
    data_args(run_cmd)
    run_cmd.add_argument("--out", type=Path, default=out)

    summ = sub.add_parser("summarize")
    summ.set_defaults(handler=summarize)
    summ.add_argument("--out", type=Path, default=out)
    summ.add_argument("--expected", type=int, default=EXPECTED)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
