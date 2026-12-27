"""CSCV probability of backtest overfitting over several daily-bar idea variants.

Runs each `--variant "signal:key=val,key=val"` on the development split with the shared
cost model, aligns the entry-day cohort net returns by date into a (days x variants)
matrix (only days on which every variant entered) and prints `hft.ml.rl_train.pbo`
plus each variant's mean daily net. Never opens holdout or test years.

    .venv/bin/python scripts/idea_pbo.py --root data/ml-broad \\
        --symbols-file configs/sp500-2026-12-26.txt --half-spread-default 5 --hold 21 \\
        --variant momentum:lookback=126,skip=21,top=10 --variant momentum:lookback=126,skip=21,top=25
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import IdeaSpec, load_bars, run_idea
from hft.ideas.signals import REGISTRY, Bars
from hft.ml.rl_train import pbo
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file


def parse_variant(text: str) -> tuple[str, dict]:
    """`signal:key=val,key=val` to (signal, params); values are int, else float, else str."""
    signal, _, rest = text.partition(":")
    if signal not in REGISTRY:
        raise ValueError(f"unknown signal {signal!r} in variant {text!r}")
    params: dict = {}
    for item in filter(None, rest.split(",")):
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"expected key=value, got {item!r} in variant {text!r}")
        for cast in (int, float, str):
            try:
                params[key] = cast(raw)
                break
            except ValueError:
                continue
    return signal, params


def pbo_matrix(
    bars: Bars,
    half_spreads: np.ndarray,
    variants: list[tuple[str, dict]],
    hold: int,
) -> tuple[np.ndarray, list[str]]:
    """(days, variants) daily net matrix on the development split, plus variant labels."""
    series: list[dict[str, float]] = []
    labels: list[str] = []
    for signal, params in variants:
        label = f"{signal} " + ", ".join(f"{k}={v}" for k, v in params.items())
        spec = IdeaSpec(name=label, signal=signal, params=params, hold=hold, split="development")
        result = run_idea(spec, bars, half_spreads=half_spreads, trials=1)
        series.append(result.daily_net or {})
        labels.append(label)
    # Common days only: a long lookback has no entries during its warmup, and filling those
    # days with 0 would hand the short-lookback variants a spurious edge in the comparison.
    days = sorted(set.intersection(*(set(s) for s in series)))
    matrix = np.array([[s[d] for s in series] for d in days], float)
    return matrix, labels


def main(argv: list[str] | None = None) -> int:
    """Print the PBO and per-variant mean daily net. Returns the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--symbols-file", type=Path, required=True)
    parser.add_argument("--half-spread-default", type=float, required=True, metavar="BPS")
    parser.add_argument("--hold", type=int, required=True)
    parser.add_argument("--variant", action="append", required=True, metavar="SIGNAL:K=V,...")
    parser.add_argument("--blocks", type=int, default=16)
    args = parser.parse_args(argv)
    if args.hold < 1 or args.half_spread_default <= 0 or len(args.variant) < 2:
        parser.error("need --hold >= 1, a positive --half-spread-default and 2+ variants")
    try:
        variants = [parse_variant(v) for v in args.variant]
        symbols = list(read_symbol_file(args.symbols_file))
        bars = load_bars(args.root, symbols, "development")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    spreads = universe_half_spreads(list(bars.symbols), args.half_spread_default)
    matrix, labels = pbo_matrix(bars, spreads, variants, args.hold)
    for label, mean in zip(labels, matrix.mean(axis=0) * 1e4, strict=True):
        print(f"{label}: mean daily net {mean:+.1f} bp")
    print(f"days {len(matrix)}, variants {len(labels)}, blocks {args.blocks}")
    print(f"PBO {pbo(matrix, blocks=args.blocks):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
