"""Fundamentals factors on the broad universe: extract, run and summarize commands.

Implements docs/specs/2026-12-28-fundamentals-factors-preregistration.md.

* `extract`: fiscal-year tables from the cached SEC companyfacts files (no prices read);
  writes `fiscal-tables.json` and `extraction-counts.json` and prints the counts.
* `run`: the 10 pre-registered variants (four factors and their composite, each alone and
  blended with momentum, top 25, hold 63) plus two controls (`control: true`: momentum
  alone, and the composite alone at hold 21) on development years only.
* `summarize`: scores the variants with `hft.ml.wave2` (controls are not trials).

    .venv/bin/python scripts/fundamentals_factors.py extract \\
        --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/fundamentals_factors.py run \\
        --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/fundamentals_factors.py summarize --out artifacts/fundamentals
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ml.earnings import read_filings
from hft.ml.earnings_broad import evaluate_variant, resolve_sessions
from hft.ml.earnings_sue import read_companyfacts
from hft.ml.fundamentals import (
    FACTORS,
    FiscalYear,
    annual_facts,
    extraction_counts,
    factor_matrix,
    fiscal_table,
)
from hft.ml.fundamentals_rank import (
    combined_score,
    composite_percentile,
    factor_percentile,
    momentum_percentile,
    top_picks,
)
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import controls_table, wave2_summarize, write_json_atomic, write_variant

TOP = 25
HOLD = 63
CONTROL_COMPOSITE_HOLD = 21
FACTOR_CHOICES = (*FACTORS, "composite")
TABLES_FILE = "fiscal-tables.json"
COUNTS_FILE = "extraction-counts.json"


def _symbol_ciks(filings) -> dict[str, list[int]]:
    """CIKs seen per symbol in the filings table, most frequent first."""
    seen: dict[str, Counter] = defaultdict(Counter)
    rows = filings.select(["symbol", "cik"]).to_pydict()
    for symbol, cik in zip(rows["symbol"], rows["cik"], strict=True):
        seen[symbol][cik] += 1
    return {s: [c for c, _ in n.most_common()] for s, n in seen.items()}


# extract ---------------------------------------------------------------------------------


def build_tables(earnings_root: Path, filings, symbols) -> tuple[dict, list[str]]:
    """`(tables, skipped)`: fiscal tables per symbol and symbols with no cached companyfacts."""
    ciks = _symbol_ciks(filings)
    tables: dict[str, list[FiscalYear]] = {}
    skipped: list[str] = []
    for symbol in symbols:
        payload = None
        for cik in ciks.get(symbol, ()):
            try:
                payload = read_companyfacts(earnings_root, cik)
                break
            except FileNotFoundError:
                continue
        if payload is None:
            skipped.append(symbol)
            continue
        tables[symbol] = fiscal_table(annual_facts(payload))
    return tables, skipped


def extract(args: argparse.Namespace) -> int:
    """Write the fiscal tables and extraction counts; prints counts (reads no prices)."""
    symbols = read_symbol_file(args.symbols_file)
    filings = read_filings(args.earnings_root, _file_name(args.name))
    tables, skipped = build_tables(args.earnings_root, filings, symbols)
    counts = extraction_counts(tables)
    counts["skipped_no_companyfacts"] = skipped
    write_json_atomic(
        args.out / TABLES_FILE,
        {s: [y._asdict() for y in years] for s, years in tables.items()},
        sort_keys=True,
    )
    write_json_atomic(args.out / COUNTS_FILE, counts, indent=2, sort_keys=True)
    print(f"{len(symbols)} symbols, {len(tables)} with companyfacts, {len(skipped)} skipped")
    for concept, n in counts["counts"].items():
        print(f"{concept}: {n} names with >= {counts['min_years']} fiscal years")
    print(f"no 10-K: {len(counts['no_10k'])} names")
    return 0


def _file_name(name: str) -> str:
    return name if name.endswith(".parquet") else f"{name}.parquet"


# run -------------------------------------------------------------------------------------


def read_tables(path: Path) -> dict[str, list[FiscalYear]]:
    """Fiscal tables written by `extract`; ValueError names the missing file."""
    if not path.exists():
        raise ValueError(f"{path} is missing; run `extract` first")
    raw = json.loads(path.read_text())
    return {s: [FiscalYear(**row) for row in rows] for s, rows in raw.items()}


def variant_plan() -> list[tuple[str, dict]]:
    """`(name, config)` of the 10 pre-registered variants followed by the 2 controls."""
    base = {"method": "fundamentals", "top": TOP, "hold": HOLD, "universe": "broad"}
    plan = []
    for factor in FACTOR_CHOICES:
        for mom, tag in ((False, "solo"), (True, "mom")):
            config = {**base, "factor": factor, "with_momentum": mom}
            plan.append((f"fund-{factor}-{tag}-h{HOLD}", config))
    plan.append(
        (
            f"fund-control-momentum-h{HOLD}",
            {**base, "factor": "momentum", "with_momentum": False, "control": True},
        )
    )
    plan.append(
        (
            f"fund-control-composite-h{CONTROL_COMPOSITE_HOLD}",
            {
                **base,
                "factor": "composite",
                "with_momentum": False,
                "hold": CONTROL_COMPOSITE_HOLD,
                "control": True,
            },
        )
    )
    return plan


def _finite_per_year(percentile: np.ndarray, dates) -> dict[str, int]:
    """Most names ranked on any one session, per calendar year."""
    years = np.array([str(d)[:4] for d in dates])
    finite = np.isfinite(percentile).sum(axis=1)
    return {y: int(finite[years == y].max()) for y in sorted(set(years))}


def run(args: argparse.Namespace) -> int:
    """Score the 10 variants and 2 controls on development bars; write counters.json."""
    plan = variant_plan()
    names = {name for name, _ in plan}
    wanted = set(args.variants) if args.variants else None
    if wanted and not wanted <= names:
        print(f"error: unknown variants {sorted(wanted - names)}")
        return 2
    try:
        tables = read_tables(args.out / TABLES_FILE)
    except ValueError as error:
        print(f"error: {error}")
        return 2
    symbols = read_symbol_file(args.symbols_file)
    bars = load_bars(args.root, symbols, "development")
    resolve_sessions(args.calendar_root, args.root, bars)  # calendar identity check
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    percentiles = {}
    for factor in FACTORS:
        matrix = factor_matrix(tables, bars.symbols, bars.dates, factor)
        percentiles[factor] = factor_percentile(matrix, factor)
    percentiles["composite"] = composite_percentile({f: percentiles[f] for f in FACTORS})
    momentum = momentum_percentile(bars)
    counters: dict = {
        "calendar_root": str(args.calendar_root),
        "skipped": sorted(set(bars.symbols) - set(tables)),
        "ranked": {f: _finite_per_year(p, bars.dates) for f, p in percentiles.items()},
    }
    counters["ranked"]["momentum"] = _finite_per_year(momentum, bars.dates)
    for name, config in plan:
        if wanted and name not in wanted:
            continue
        factor = config["factor"]
        if factor == "momentum":
            score = momentum
        elif config["with_momentum"]:
            score = combined_score(percentiles[factor], momentum)
        else:
            score = percentiles[factor]
        picks = top_picks(score, config["top"])
        folds, daily, dates = evaluate_variant(bars, spreads, picks, hold=config["hold"])
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=config["hold"], per_fold_3x=False
        )
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} passed={summary['passed']}"
        )
    write_json_atomic(args.out / "counters.json", counters, indent=2, sort_keys=True)
    return 0


# summarize -------------------------------------------------------------------------------


def _table(result: dict) -> str:
    """Plain-text table of the scored variants."""
    head = f"{'name':<26}{'trades':>8}{'net bp':>9}{'excess bp':>11}{'3x bp':>9}{'DSR':>7} pass"
    lines = [head]
    for s in result["variants"].values():
        lines.append(
            f"{s['name']:<26}{s['trades']:>8}{s['net_bp']:>+9.1f}{s['excess_bp']:>+11.1f}"
            f"{s['net_bp_3x']:>+9.1f}{s['deflated_sharpe']:>7.2f} "
            f"{'candidate' if s['candidate'] else 'pass' if s['passed'] else 'fail'}"
        )
    return "\n".join(lines)


def summarize(args: argparse.Namespace) -> int:
    """Score the variants (controls are not trials) and print the table and controls.

    `--record LEDGER` appends the ledger rows; by procedure it is run exactly once.
    """
    result = wave2_summarize(
        args.out,
        method="fundamentals",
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
    """Argument parser with one subcommand per step."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    artifacts = Path("artifacts/fundamentals")

    extract_cmd = sub.add_parser("extract")
    extract_cmd.set_defaults(handler=extract)
    extract_cmd.add_argument("--earnings-root", type=Path, default=Path("data/earnings"))
    extract_cmd.add_argument("--name", default="edgar-8k-broad")
    extract_cmd.add_argument("--symbols-file", type=Path, required=True)
    extract_cmd.add_argument("--out", type=Path, default=artifacts)

    run_cmd = sub.add_parser("run")
    run_cmd.set_defaults(handler=run)
    run_cmd.add_argument("--root", type=Path, default=Path("data/ml-broad"))
    run_cmd.add_argument("--symbols-file", type=Path, required=True)
    run_cmd.add_argument("--calendar-root", type=Path, default=Path("data/ml"))
    run_cmd.add_argument("--half-spread-default", type=float, default=5.0)
    run_cmd.add_argument("--out", type=Path, default=artifacts)
    run_cmd.add_argument("--variants", nargs="+", help="score only these variant names")

    summ = sub.add_parser("summarize")
    summ.set_defaults(handler=summarize)
    summ.add_argument("--out", type=Path, default=artifacts)
    summ.add_argument("--expected", type=int, default=10)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file")
    return parser


def main(argv=None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
