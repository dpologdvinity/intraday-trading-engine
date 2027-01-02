"""Idea sprint 2 Family F: value ratios (book-to-market, earnings yield, FCF yield, composite).

Implements docs/specs/2026-12-31-idea-sprint-2-preregistration.md, Family F: four variants
(top 25, hold 63, broad universe) plus two controls (holding; momentum 126/21 top 10 hold 21),
scored on development years 2016-2022 only with the shared harness costs.

    .venv/bin/python scripts/sprint_value.py extract --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_value.py run --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_value.py summarize --out artifacts/sprint-f
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ideas.signals import REGISTRY
from hft.ml.earnings import read_filings
from hft.ml.earnings_broad import evaluate_variant, resolve_sessions
from hft.ml.earnings_sue import read_companyfacts
from hft.ml.fundamentals import FiscalYear
from hft.ml.fundamentals_rank import composite_percentile, factor_percentile, top_picks
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.value_ratios import VALUE_FACTORS, value_counts, value_matrices, value_table
from hft.ml.wave2 import controls_table, wave2_summarize, write_json_atomic, write_variant

METHOD = "value"
TOP = 25
HOLD = 63
CONTROL_HOLD = 21
EXPECTED = 4
TABLES_FILE = "fiscal-tables-value.json"
COUNTS_FILE = "counts.json"
FACTOR_CHOICES = (*VALUE_FACTORS, "value_composite")


def _symbol_ciks(filings) -> dict[str, list[int]]:
    """CIKs seen per symbol in the filings table, most frequent first."""
    from collections import Counter, defaultdict

    seen: dict[str, Counter] = defaultdict(Counter)
    rows = filings.select(["symbol", "cik"]).to_pydict()
    for symbol, cik in zip(rows["symbol"], rows["cik"], strict=True):
        seen[symbol][cik] += 1
    return {s: [c for c, _ in n.most_common()] for s, n in seen.items()}


def extract(args: argparse.Namespace) -> int:
    """Write the value fiscal tables and coverage counts (reads no prices)."""
    symbols = read_symbol_file(args.symbols_file)
    name = args.name if args.name.endswith(".parquet") else f"{args.name}.parquet"
    ciks = _symbol_ciks(read_filings(args.earnings_root, name))
    tables: dict[str, list[FiscalYear]] = {}
    skipped: list[str] = []
    for symbol in symbols:
        payload = None
        for cik in ciks.get(symbol, ()):
            try:
                payload = read_companyfacts(args.earnings_root, cik)
                break
            except FileNotFoundError:
                continue
        if payload is None:
            skipped.append(symbol)
            continue
        tables[symbol] = value_table(payload)
    counts = value_counts(tables)
    counts["symbols"] = len(symbols)
    counts["skipped_no_companyfacts"] = skipped
    counts["no_10k"] = sorted(s for s, y in tables.items() if not y)
    write_json_atomic(
        args.out / TABLES_FILE,
        {s: [y._asdict() for y in years] for s, years in tables.items()},
        sort_keys=True,
    )
    write_json_atomic(args.out / COUNTS_FILE, counts, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in counts.items() if not isinstance(v, list)}, indent=1))
    return 0


def read_tables(path: Path) -> dict[str, list[FiscalYear]]:
    """Value tables written by `extract`; ValueError names a missing file."""
    if not path.exists():
        raise ValueError(f"{path} is missing; run `extract` first")
    raw = json.loads(path.read_text())
    return {s: [FiscalYear(**row) for row in rows] for s, rows in raw.items()}


def variant_plan() -> list[tuple[str, dict]]:
    """`(name, config)` of the 4 pre-registered variants, then the 2 controls."""
    base = {"method": METHOD, "top": TOP, "hold": HOLD, "universe": "broad"}
    plan = [(f"value-{f}-top{TOP}-h{HOLD}", {**base, "factor": f}) for f in FACTOR_CHOICES]
    plan.append(
        (
            "control-equal-weight",
            {**base, "factor": "always", "hold": CONTROL_HOLD, "control": True},
        )
    )
    plan.append(
        (
            "control-momentum-126-21-top10",
            {**base, "factor": "momentum", "top": 10, "hold": CONTROL_HOLD, "control": True},
        )
    )
    return plan


def run(args: argparse.Namespace) -> int:
    """Score the variants and controls on development bars and write their artifacts."""
    try:
        tables = read_tables(args.out / TABLES_FILE)
    except ValueError as error:
        print(f"error: {error}")
        return 2
    symbols = read_symbol_file(args.symbols_file)
    bars = load_bars(args.root, symbols, "development")
    resolve_sessions(args.calendar_root, args.root, bars)
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    raw = bars.closes * bars.factors if bars.factors is not None else bars.closes
    matrices = value_matrices(tables, bars.symbols, bars.dates, raw, bars.closes)
    percentiles = {f: factor_percentile(matrices[f], f) for f in VALUE_FACTORS}
    percentiles["value_composite"] = composite_percentile(percentiles, minimum=2)
    ranked = {
        f: {
            y: int(np.isfinite(p).sum(axis=1)[[str(d)[:4] == y for d in bars.dates]].max())
            for y in sorted({str(d)[:4] for d in bars.dates})
        }
        for f, p in percentiles.items()
    }
    write_json_atomic(
        args.out / "counters.json",
        {"ranked_max_per_year": ranked, "no_factors_matrix": bars.factors is None},
        indent=2,
        sort_keys=True,
    )
    for name, config in variant_plan():
        factor = config["factor"]
        if factor in percentiles:
            picks = top_picks(percentiles[factor], config["top"])
        elif factor == "always":
            picks = REGISTRY["always"](bars, {})
        else:
            picks = REGISTRY["momentum"](bars, {"lookback": 126, "skip": 21, "top": config["top"]})
        folds, daily, dates = evaluate_variant(bars, spreads, picks, hold=config["hold"])
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=config["hold"], per_fold_3x=False
        )
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} 3x={summary['net_bp_3x']:+.1f} "
            f"passed={summary['passed']}",
            flush=True,
        )
    return 0


def _table(result: dict) -> str:
    """Plain-text table of the scored variants."""
    head = (
        f"{'name':<30}{'trades':>8}{'net bp':>9}{'CI low':>9}{'CI high':>9}{'3x bp':>9}"
        f"{'excess':>9}{'Sharpe':>8}{'DSR':>6} pass"
    )
    lines = [head]
    for s in result["variants"].values():
        lines.append(
            f"{s['name']:<30}{s['trades']:>8}{s['net_bp']:>+9.1f}{s['ci_low'] * 1e4:>+9.1f}"
            f"{s['ci_high'] * 1e4:>+9.1f}{s['net_bp_3x']:>+9.1f}{s['excess_bp']:>+9.1f}"
            f"{s['mean_sharpe']:>8.2f}{s['deflated_sharpe']:>6.2f} "
            f"{'candidate' if s['candidate'] else 'pass' if s['passed'] else 'fail'}"
        )
    return "\n".join(lines)


def summarize(args: argparse.Namespace) -> int:
    """Score the variants (controls are not trials); `--record LEDGER` runs exactly once."""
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
    """Argument parser with `extract`, `run` and `summarize`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    out = Path("artifacts/sprint-f")
    ext = sub.add_parser("extract")
    ext.set_defaults(handler=extract)
    ext.add_argument("--earnings-root", type=Path, default=Path("data/earnings"))
    ext.add_argument("--name", default="edgar-8k-broad")
    ext.add_argument("--symbols-file", type=Path, required=True)
    ext.add_argument("--out", type=Path, default=out)
    run_cmd = sub.add_parser("run")
    run_cmd.set_defaults(handler=run)
    run_cmd.add_argument("--root", type=Path, default=Path("data/ml-broad"))
    run_cmd.add_argument("--symbols-file", type=Path, required=True)
    run_cmd.add_argument("--calendar-root", type=Path, default=Path("data/ml"))
    run_cmd.add_argument("--half-spread-default", type=float, default=5.0)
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
