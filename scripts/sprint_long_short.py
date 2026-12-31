"""Idea sprint Family C: market-neutral long/short variants (research only).

Implements the "Family C" section of docs/specs/2026-12-31-idea-sprint-preregistration.md:
four trials on development bars of the broad universe, scored by `hft.ml.long_short`
(long leg minus short leg, costs on both legs, borrow cost 0, benchmark zero).

* `run`: writes the 4 variants and `counters.json` under `--out`.
* `summarize`: scores them with `hft.ml.wave2` (method `long_short`, PBO on the
  per-session basis). `--record LEDGER` appends the ledger rows; run it exactly once.

    .venv/bin/python scripts/sprint_long_short.py run \\
        --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_long_short.py summarize --out artifacts/sprint-c
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ml.earnings_broad import resolve_sessions
from hft.ml.long_short import evaluate_long_short, leg_picks, rule_score
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import wave2_summarize, write_json_atomic, write_variant
from hft.portfolio.factors import FactorSource

METHOD = "long_short"
EXPECTED = 4
ARTIFACTS = Path("artifacts/sprint-c")
TABLES = Path("artifacts/fundamentals/fiscal-tables.json")


def variant_plan() -> list[tuple[str, dict]]:
    """`(name, config)` of the 4 pre-registered Family C variants."""
    base = {"method": METHOD, "universe": "broad"}
    rows = (
        ("ls_momentum", 10, 21),
        ("ls_momentum", 25, 21),
        ("ls_accruals", 25, 63),
        ("ls_composite", 25, 21),
    )
    return [
        (f"{rule}-{n}x{n}-h{hold}", {**base, "rule": rule, "long": n, "short": n, "hold": hold})
        for rule, n, hold in rows
    ]


def _with_benchmark(out: Path, summary: dict) -> dict:
    """Record the zero benchmark and the zero borrow cost in the variant's summary.json."""
    summary = {**summary, "benchmark": "zero", "borrow_cost_bp": 0.0}
    write_json_atomic(out / summary["variant"] / "summary.json", summary, indent=2)
    return summary


def run(args: argparse.Namespace) -> int:
    """Score the 4 variants on development bars and write counters.json."""
    plan = variant_plan()
    wanted = set(args.variants) if args.variants else None
    names = {name for name, _ in plan}
    if wanted and not wanted <= names:
        print(f"error: unknown variants {sorted(wanted - names)}")
        return 2
    if not args.tables.exists():
        print(f"error: {args.tables} is missing; run scripts/fundamentals_factors.py extract")
        return 2
    symbols = read_symbol_file(args.symbols_file)
    bars = load_bars(args.root, symbols, "development")
    resolve_sessions(args.calendar_root, args.root, bars)  # calendar identity check
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    accruals = FactorSource.from_json(args.tables).matrix(bars.dates, bars.symbols, "accruals")
    counters: dict = {
        "symbols": len(bars.symbols),
        "first_date": str(bars.dates[0]),
        "last_date": str(bars.dates[-1]),
        "half_spread_default_bp": args.half_spread_default,
        "borrow_cost_bp": 0.0,
        "benchmark": "zero",
        "variants": {},
    }
    for name, config in plan:
        if wanted and name not in wanted:
            continue
        score = rule_score(config["rule"], bars, accruals)
        long_p, short_p = leg_picks(score, bars.opens, config["long"], config["short"])
        folds, daily, dates = evaluate_long_short(
            bars, spreads, long_p, short_p, hold=config["hold"]
        )
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=config["hold"], per_fold_3x=False
        )
        summary = _with_benchmark(args.out, summary)
        counters["variants"][name] = {
            "id": summary["variant"],
            "rows_with_picks": int(long_p.any(axis=1).sum()),
            "cohorts": {str(y): f.extra["cohorts"] for y, f in folds.items()},
            "long_trades": sum(f.extra["long_trades"] for f in folds.values()),
            "short_trades": sum(f.extra["short_trades"] for f in folds.values()),
            "picks_without_net": sum(f.extra["picks_without_net"] for f in folds.values()),
            "mean_eligible": float(np.isfinite(score).sum(axis=1).mean()),
        }
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"3x_bp={summary['net_bp_3x']:+.1f} ci=({summary['ci_low'] * 1e4:+.1f}, "
            f"{summary['ci_high'] * 1e4:+.1f}) sharpe={summary['sharpe']:.2f} "
            f"passed={summary['passed']}"
        )
    write_json_atomic(args.out / "counters.json", counters, indent=2, sort_keys=True)
    return 0


def _table(result: dict) -> str:
    """Plain-text table of the scored variants."""
    head = (
        f"{'name':<26}{'trades':>8}{'net bp':>9}{'CI bp':>18}{'3x bp':>9}"
        f"{'Sharpe':>8}{'DSR':>7} pass"
    )
    lines = [head]
    for s in result["variants"].values():
        ci = f"{s['ci_low'] * 1e4:+.1f}..{s['ci_high'] * 1e4:+.1f}"
        lines.append(
            f"{s['name']:<26}{s['trades']:>8}{s['net_bp']:>+9.1f}{ci:>18}"
            f"{s['net_bp_3x']:>+9.1f}{s['sharpe']:>8.2f}{s['deflated_sharpe']:>7.2f} "
            f"{'candidate' if s['candidate'] else 'pass' if s['passed'] else 'fail'}"
        )
    return "\n".join(lines)


def summarize(args: argparse.Namespace) -> int:
    """Score the variants and print the table; `--record LEDGER` appends ledger rows once."""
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
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with the `run` and `summarize` subcommands."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run")
    run_cmd.set_defaults(handler=run)
    run_cmd.add_argument("--root", type=Path, default=Path("data/ml-broad"))
    run_cmd.add_argument("--symbols-file", type=Path, required=True)
    run_cmd.add_argument("--calendar-root", type=Path, default=Path("data/ml"))
    run_cmd.add_argument("--tables", type=Path, default=TABLES)
    run_cmd.add_argument("--half-spread-default", type=float, default=5.0)
    run_cmd.add_argument("--out", type=Path, default=ARTIFACTS)
    run_cmd.add_argument("--variants", nargs="+", help="score only these variant names")

    summ = sub.add_parser("summarize")
    summ.set_defaults(handler=summarize)
    summ.add_argument("--out", type=Path, default=ARTIFACTS)
    summ.add_argument("--expected", type=int, default=EXPECTED)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file")
    return parser


def main(argv=None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
