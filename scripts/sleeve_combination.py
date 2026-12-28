"""Score the equal-weight and inverse-volatility blends of the momentum and accruals sleeves.

Pre-registration: docs/specs/2026-12-28-two-sleeve-combination-preregistration.md.

`run` simulates both sleeves plus the fallback in one `hft.portfolio.backtest.simulate` call
per cost multiple (1x and 3x) on the DEVELOPMENT split, keeps the rows from the first one
where both sleeves have a non-zero daily value, saves `series.npz` and `summary.json`.
`summarize` prints the table and, with `--record LEDGER`, appends one ledger row per variant
(idempotent: a variant whose `combo <id>` idea prefix is already present is skipped).

Series semantics: daily open-to-open returns (see `hft/portfolio/backtest.py`). Excess is
blend minus the equal-weight gross holding series. Interval convention: two-sided moving
block bootstrap of the mean with quantiles (1 - level) / 2 and 1 - (1 - level) / 2, i.e.
`level=98.75` is the same 98.75% interval `hft.ml.wave2` computes (`LEVEL = 98.75`
percent, percentiles (100 - level) / 2 and 100 - that). Interval bounds are stored in
return units per day (`ledger_row` multiplies by 1e4).

    .venv/bin/python scripts/sleeve_combination.py run --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sleeve_combination.py summarize --out artifacts/combo
"""

import argparse
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import append_ledger_row, ledger_trials, load_bars
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import LEDGER, ledger_row, write_json_atomic
from hft.portfolio.backtest import BacktestConfig, simulate
from hft.portfolio.factors import FactorSource
from hft.portfolio.series_stats import (
    WINDOW,
    equal_blend,
    invvol_blend,
    per_year_bp,
    score_series,
    sharpe,
)
from hft.portfolio.sleeves.accruals import EDGE_BPS, AccrualsSleeve
from hft.portfolio.sleeves.fallback import FallbackSleeve
from hft.portfolio.sleeves.momentum import MomentumSleeve

SPLIT = "development"
CONTROLS = ("momentum", "accruals", "fallback")


def score(dates, series: dict[str, np.ndarray], trials: int) -> dict:
    """The summary dict from the aligned series (keys as in `series.npz`)."""
    dates = np.asarray(dates).astype(str)
    hold, hold3 = series["holding"], series["holding_3x"]
    blends = {
        "combo-equal": (
            {"method": "combo", "rule": "equal", "universe": "broad"},
            equal_blend(series["momentum"], series["accruals"]),
            equal_blend(series["momentum_3x"], series["accruals_3x"]),
        ),
        "combo-invvol": (
            {"method": "combo", "rule": "invvol", "universe": "broad", "window": WINDOW},
            invvol_blend(series["momentum"], series["accruals"], dates),
            invvol_blend(series["momentum_3x"], series["accruals_3x"], dates),
        ),
    }
    variants = {}
    for name, (config, blend, blend3) in blends.items():
        v = score_series(name, config, dates, blend, blend3, hold, hold3, trials)
        variants[v["variant"]] = v
    controls = {}
    for key in CONTROLS:
        e = series[key] - hold
        controls[key] = {
            "excess_bp": float(e.mean() * 1e4),
            "sharpe": sharpe(e),
            "per_year_excess_bp": per_year_bp(dates, e),
        }
    corr = float(np.corrcoef(series["momentum"] - hold, series["accruals"] - hold)[0, 1])
    return {
        "variants": variants,
        "controls": controls,
        "correlation": corr,
        "trials": trials,
        "pbo": None,
        "pbo_note": "not estimable from two variants; a missing PBO never funds",
    }


def run(args: argparse.Namespace) -> int:
    """Simulate both sleeves at 1x and 3x costs, save the series and the summary."""
    symbols = read_symbol_file(args.symbols_file)
    bars = load_bars(args.root, symbols, SPLIT)
    source = FactorSource.from_json(args.fiscal_tables)
    spreads = dict(
        zip(
            bars.symbols,
            universe_half_spreads(bars.symbols, args.half_spread_default).tolist(),
        )
    )
    results = []
    for multiple in (1.0, 3.0):
        sleeves = [MomentumSleeve(top=10), AccrualsSleeve(source, top=25, edge_bps=EDGE_BPS)]
        results.append(
            simulate(
                bars,
                sleeves,
                FallbackSleeve(half_spreads=spreads),
                spreads,
                BacktestConfig(cost_multiple=multiple),
            )
        )
    r1, r3 = results
    m, a = (np.asarray(r1.sleeve_daily[k], float) for k in ("momentum", "accruals"))
    both = np.flatnonzero((m != 0.0) & (a != 0.0))
    if not len(both):
        print("error: the two sleeves never both traded", file=sys.stderr)
        return 2
    first = int(both[0])

    def cut(x):
        return np.asarray(x, float)[first:]

    series = {
        "momentum": cut(m),
        "accruals": cut(a),
        "holding": cut(r1.holding_daily),
        "fallback": cut(r1.fallback_daily),
        "momentum_3x": cut(r3.sleeve_daily["momentum"]),
        "accruals_3x": cut(r3.sleeve_daily["accruals"]),
        "holding_3x": cut(r3.holding_daily),
    }
    dates = np.asarray(r1.dates[first:]).astype(str)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "series.npz", dates=dates, **series)
    trials = ledger_trials(LEDGER) + 2
    write_json_atomic(args.out / "summary.json", score(dates, series, trials), indent=2)
    print(f"combination series: {len(dates)} sessions {dates[0]}..{dates[-1]}")
    return summarize(args.out)


def summarize(out: Path, record: Path | None = None, day: date | None = None) -> int:
    """Print the summary table; with `record`, append missing variants' ledger rows."""
    summary = json.loads((Path(out) / "summary.json").read_text())
    print(
        "name | days | net bp/day | 98.75% interval bp/day | 3x bp/day | excess | Sharpe | DSR | pass"
    )
    for v in summary["variants"].values():
        print(
            f"{v['name']} | {v['days']} | {v['net_bp']:+.2f} | "
            f"{v['ci_low'] * 1e4:+.2f} .. {v['ci_high'] * 1e4:+.2f} | {v['net_bp_3x']:+.2f} | "
            f"{v['excess_bp']:+.2f} | {v['mean_sharpe']:.2f} | {v['deflated_sharpe']:.2f} | "
            f"{'pass' if v['passed'] else 'fail'}"
        )
    for k, c in summary["controls"].items():
        print(f"control {k}: excess {c['excess_bp']:+.2f} bp/day Sharpe {c['sharpe']:.2f}")
    print(f"excess correlation (momentum, accruals): {summary['correlation']:+.3f}")
    if record is not None:
        record = Path(record)
        for vid, v in summary["variants"].items():
            text = record.read_text() if record.exists() else ""
            if f"| combo {vid} " in text:
                continue
            row = ledger_row(
                "combo", v, v["config"], summary["trials"], day or datetime.now(UTC).date()
            )
            append_ledger_row(record, row)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="simulate and score")
    p.add_argument("--root", type=Path, default=ROOT / "data" / "ml-broad")
    p.add_argument("--symbols-file", type=Path, required=True)
    p.add_argument(
        "--fiscal-tables", type=Path, default=ROOT / "artifacts/fundamentals/fiscal-tables.json"
    )
    p.add_argument("--half-spread-default", type=float, default=5.0)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "combo")
    s = sub.add_parser("summarize", help="print the table, optionally record ledger rows")
    s.add_argument("--out", type=Path, default=ROOT / "artifacts" / "combo")
    s.add_argument("--record", type=Path, default=None, help="ledger file to append to")
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            return run(args)
        except FileNotFoundError as error:
            parser.exit(2, f"error: {error}\n")
    return summarize(args.out, args.record)


if __name__ == "__main__":
    sys.exit(main())
