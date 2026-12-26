"""Try one daily-bar idea on development data and keep an honest ledger of every attempt.

Runs a registered signal (`hft.ideas.signals.REGISTRY`) through the idea harness with
the shared cost model, prints the verdict, and with `--record` appends one row to
`docs/research/idea-ledger.md`. The deflated Sharpe ratio uses the number of trials so
far: the 124 variants already tried in docs/ml-daytrader-results.md plus every ledger
row, plus this attempt. Development years are the default; `--split holdout` is for an
idea that already passed development and spends the holdout for it; its ledger idea name
ends in ` [holdout]` (also with `--name`), the marker `parse_ledger` reads the split from.
The test years are reserved and refused.

    .venv/bin/python scripts/try_idea.py --signal momentum --param lookback=252 \\
        --param skip=21 --param top=10 --hold 21 --record
"""

import argparse
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import (
    IdeaSpec,
    append_ledger_row,
    ledger_trials,
    load_bars,
    result_row,
    run_idea,
)
from hft.ideas.signals import REGISTRY, missing_params
from hft.ml.rule_tests import LEVEL
from hft.ml.sleeve_search import universe_half_spreads as _spreads_with_default
from hft.ml.universe import UNIVERSE, read_symbol_file

LEDGER = ROOT / "docs" / "research" / "idea-ledger.md"


def parse_params(items: list[str]) -> dict:
    """`key=value` strings to a dict; values become int when possible, else float, else str."""
    params: dict = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--param expects key=value, got {item!r}")
        for cast in (int, float, str):
            try:
                params[key] = cast(raw)
                break
            except ValueError:
                continue
    return params


def universe_symbols() -> list[str]:
    """Tickers of the research universe that have enough history to evaluate."""
    return [s.ticker for s in UNIVERSE if not s.trade_only]


def universe_half_spreads(symbols: list[str]) -> np.ndarray:
    """Estimated half-spread in bp for each of `symbols`, in order."""
    spreads = {s.ticker: s.half_spread_bps for s in UNIVERSE}
    return np.array([spreads[name] for name in symbols], float)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--signal", required=True, choices=sorted(REGISTRY))
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--hold", type=int, default=1, help="holding period in sessions")
    parser.add_argument("--split", default="development", help="development (default) or holdout")
    parser.add_argument("--name", help="idea name for the ledger (default: signal and split)")
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "ml")
    parser.add_argument(
        "--symbols-file",
        type=Path,
        help="run on these tickers (one per line) instead of the ML universe; the ledger idea "
        "name gets a ` [broad:<file stem>]` marker",
    )
    parser.add_argument(
        "--half-spread-default",
        type=float,
        metavar="BPS",
        help="half-spread in bp for symbols outside the ML universe (required when the "
        "symbols file has any; the pre-registered value is 5)",
    )
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--record", action="store_true", help="append the row to the ledger")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one idea, print its verdict, optionally record it. Returns the exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.split == "test":
        parser.exit(2, "error: the test split is reserved for one final run and is refused here\n")
    if args.split not in ("development", "holdout"):
        parser.error(f"unknown split {args.split!r}; choose development or holdout")
    try:
        params = parse_params(args.param)
    except ValueError as error:
        parser.error(str(error))
    if args.hold < 1:
        parser.error("--hold must be at least 1")
    missing = missing_params(args.signal, params)
    if missing:
        parser.error(
            f"--signal {args.signal} needs "
            + " ".join(f"--param {k}=VALUE" for k in missing)
            + f" (missing: {', '.join(missing)})"
        )
    if args.split == "holdout":
        print(
            "warning: holdout is spent for this idea once you look at it; "
            "do not tune on this result",
            file=sys.stderr,
        )
    trials = ledger_trials(args.ledger) + 1
    if args.symbols_file:
        try:
            symbols = list(read_symbol_file(args.symbols_file))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if not symbols:
            parser.error(f"{args.symbols_file} lists no tickers")
        outside = sorted(set(symbols) - {s.ticker for s in UNIVERSE})
        if outside and args.half_spread_default is None:
            parser.error(
                f"{len(outside)} symbols are outside the ML universe (e.g. {outside[0]}); "
                "give --half-spread-default BPS (the pre-registration fixes 5)"
            )
    else:
        if args.half_spread_default is not None:
            parser.error("--half-spread-default only applies with --symbols-file")
        symbols = universe_symbols()
    if args.half_spread_default is not None and args.half_spread_default <= 0:
        parser.error("--half-spread-default must be positive")
    name = args.name or f"{args.signal} {args.split}"
    if args.symbols_file:
        # Distinguishes broad-universe rows; before the split marker, which must stay last.
        stem = re.sub(r"[^A-Za-z0-9-]", "-", args.symbols_file.stem)
        name += f" [broad:{stem}]"
    if args.split != "development":
        # The ledger has no split column: the bracket marker is how `parse_ledger` (and
        # so the proposer and the reports) tells this row from a development one.
        name += f" [{args.split}]"
    spec = IdeaSpec(
        name=name,
        signal=args.signal,
        params=params,
        hold=args.hold,
        split=args.split,
    )
    try:
        bars = load_bars(args.root, symbols, args.split)
    except FileNotFoundError as error:
        parser.exit(2, f"error: {error}\n")
    if args.symbols_file:
        half_spreads = _spreads_with_default(list(bars.symbols), args.half_spread_default)
    else:
        half_spreads = universe_half_spreads(list(bars.symbols))
    result = run_idea(spec, bars, half_spreads=half_spreads, trials=trials)
    row = result_row(result, datetime.now(UTC).date().isoformat())
    print(row)
    print(
        f"{spec.signal} {params} hold {spec.hold} on {spec.split}: {result.n_trades} trades; "
        f"mean {spec.hold}-session hold return of the names entered each day "
        f"{result.net_bp:+.1f} bp after costs ({LEVEL:g}% CI {result.ci_low_bp:+.1f} to "
        f"{result.ci_high_bp:+.1f}), 3x costs {result.net_bp_3x:+.1f} bp, excess vs equal "
        f"weight {result.excess_bp:+.1f} bp, deflated Sharpe {result.deflated_sharpe:.2f} "
        f"({trials} trials): {'PASS' if result.passed else 'FAIL'}"
    )
    if args.record:
        if result.n_trades == 0:
            # A zero-trade row is a data or parameter mistake, not evidence about the idea.
            raise SystemExit(
                "error: no trades (check --root, the split and the params); nothing recorded"
            )
        append_ledger_row(args.ledger, row)
        print(f"recorded in {args.ledger.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
