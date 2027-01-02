"""Idea sprint Family A: cross-sectional price and volume rules on the broad universe.

Implements docs/specs/2026-12-31-idea-sprint-preregistration.md, Family A: the 17
pre-registered (signal, top, hold) variants of `hft.ideas.signals.SPRINT_VARIANTS` plus two
controls (equal-weight holding; momentum 126/21 top 10 hold 21), scored on the development
years 2016-2022 only (`hft.ideas.harness.load_bars` refuses later rows) with the harness's
shared costs: 5 bp half-spread outside the ML universe, the half-cent floor and 1 bp
slippage per side, priced on the traded price.

* `run`: write every variant's artifacts under `--out` in the sleeve layout of
  `hft.ml.wave2` (`<out>/<variant id>/{config.json, fold-*-metrics.json, oos-*.npy,
  summary.json}`).
* `summarize`: score them with `wave2_summarize` (method `sprint-a`, trials = ledger trials
  + 17, PBO per session across the 17, controls outside the trial count) and print the
  table. `--record LEDGER` appends the 17 ledger rows once; the controller does that, a run
  never does.

    .venv/bin/python scripts/sprint_a.py run --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_a.py summarize --out artifacts/sprint-a
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ideas.signals import REGISTRY, SPRINT_VARIANTS
from hft.ml.earnings_broad import evaluate_variant
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import controls_table, wave2_summarize, write_variant

METHOD = "sprint-a"
EXPECTED = len(SPRINT_VARIANTS)
CONTROL_HOLD = 21
# (name, signal, params) of the two pre-registered controls; neither is a trial.
CONTROLS = (
    ("control-equal-weight", "always", {}),
    ("control-momentum-126-21-top10", "momentum", {"lookback": 126, "skip": 21, "top": 10}),
)


def variant_name(signal: str, top: int, hold: int) -> str:
    """`high52-top10-h21`."""
    return f"{signal}-top{top}-h{hold}"


def run(args: argparse.Namespace) -> int:
    """Score the 17 variants and 2 controls on development bars and write their artifacts."""
    symbols = list(read_symbol_file(args.symbols_file))
    bars = load_bars(args.root, symbols, "development")
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    print(f"{len(bars.symbols)} symbols, {len(bars.dates)} rows, {bars.dates[0]}..{bars.dates[-1]}")

    def score(name: str, config: dict, signal: str, params: dict, hold: int) -> None:
        picks = REGISTRY[signal](bars, params)
        folds, daily, dates = evaluate_variant(bars, spreads, picks, hold=hold)
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=hold, per_fold_3x=False
        )
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} 3x={summary['net_bp_3x']:+.1f} "
            f"passed={summary['passed']}",
            flush=True,
        )

    for signal, top, hold in SPRINT_VARIANTS:
        config = {
            "method": METHOD,
            "signal": signal,
            "top": top,
            "hold": hold,
            "universe": "broad",
        }
        score(variant_name(signal, top, hold), config, signal, {"top": top}, hold)
    for name, signal, params in CONTROLS:
        config = {
            "method": METHOD,
            "control": True,
            "signal": signal,
            "params": params,
            "hold": CONTROL_HOLD,
            "universe": "broad",
        }
        score(name, config, signal, params, CONTROL_HOLD)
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
    """Score the variants (controls are not trials) and print the table, PBO and controls."""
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
    """Argument parser with `run` and `summarize`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run")
    run_cmd.set_defaults(handler=run)
    run_cmd.add_argument("--symbols-file", type=Path, required=True)
    run_cmd.add_argument("--root", type=Path, default=Path("data/ml-broad"))
    run_cmd.add_argument("--half-spread-default", type=float, default=5.0)
    run_cmd.add_argument("--out", type=Path, default=Path("artifacts/sprint-a"))
    summ = sub.add_parser("summarize")
    summ.set_defaults(handler=summarize)
    summ.add_argument("--out", type=Path, default=Path("artifacts/sprint-a"))
    summ.add_argument("--expected", type=int, default=EXPECTED)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
