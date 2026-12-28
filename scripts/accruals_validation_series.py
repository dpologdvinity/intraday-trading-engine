"""Write the low-accruals sleeve's development-split daily returns as its validation series.

The portfolio allocator funds a sleeve from its validation evidence. For the accruals
sleeve that evidence is its own daily returns in the nested backtester
(`hft.portfolio.backtest.simulate`) on the DEVELOPMENT split only (`load_bars` refuses
the reserved 2025+ sessions), with the fallback sleeve and 1x costs. The series starts at
the sleeve's first non-zero value (its first fill) and is written in the layout that
`hft.trading.portfolio_runner.load_validation` reads:

    <out>/oos-daily.npy   daily open-to-open returns (fractions)
    <out>/oos-dates.npy   'YYYY-MM-DD' bar dates
    <out>/config.json     variant, horizon, top, edge_bps, edge_bps_source, realised_excess_bps_21, pbo, source, root, symbols

`pbo` (0.576) and `variant` (f87cdb29608b) are the published fundamentals-factor results
(hold-63 rule); the sleeve itself rebalances monthly, so the series is the backtester's
number for this exact rule, not the published one.

The sleeve claims a FIXED edge, as the momentum sleeve does: `EDGE_BPS` = 121.2 bp per 21
sessions (accruals solo, hold 63, +363.6 bp per 63-session trade / 3, from
docs/fundamentals-factors-results.md), overridable with `--edge-bps`. It is written to
`config.json` as `edge_bps` with `edge_bps_source`. `realised_excess_bps_21` is informational:
mean over the series rows of (sleeve daily return - equal-weight gross universe daily return)
* 21 * 1e4. The backtester books returns open to open, so the gross return is its own
`holding_daily` (mean over names with finite consecutive opens of open[t] / open[t-1] - 1).

Prints `mean_bp_per_session` (1x costs), `mean_3x_bp_per_session` (a second run with
`cost_multiple=3.0`) and `POSITIVE`/`NOT_POSITIVE` for the 1x mean.

    .venv/bin/python scripts/accruals_validation_series.py --root data/ml-broad \\
        --symbols-file configs/sp500-2026-12-26.txt --half-spread-default 5 \\
        --fiscal-tables artifacts/fundamentals/fiscal-tables.json \\
        --out artifacts/portfolio/accruals-oos
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.portfolio.backtest import BacktestConfig, simulate
from hft.portfolio.factors import FactorSource
from hft.portfolio.sleeves.accruals import EDGE_BPS, AccrualsSleeve
from hft.portfolio.sleeves.fallback import FallbackSleeve

SPLIT = "development"
TOP = 25
PBO = 0.576
VARIANT = "f87cdb29608b"
EDGE_SOURCE = "fundamentals accruals-solo-h63 excess +363.6 bp/trade / 3"
SOURCE = "scripts/accruals_validation_series.py"


def _run(bars, source, spreads, top, multiple, edge_bps):
    """One backtest of the sleeve claiming `edge_bps`; returns (sleeve, result)."""
    sleeve = AccrualsSleeve(source, top=top, edge_bps=edge_bps)
    fallback = FallbackSleeve(half_spreads=spreads)
    config = BacktestConfig(cost_multiple=multiple)
    return sleeve, simulate(bars, [sleeve], fallback, spreads, config)


def accruals_series(
    bars, source: FactorSource, half_spreads: dict[str, float], top: int = TOP, edge_bps=EDGE_BPS
):
    """(dates, daily, holding, daily_3x) of the sleeve from its first non-zero value.

    The 1x and 3x runs both construct the sleeve with the claimed `edge_bps`. Raises
    `ValueError` when the sleeve never trades.
    """
    sleeve, result = _run(bars, source, half_spreads, top, 1.0, edge_bps)
    sleeve3, stress = _run(bars, source, half_spreads, top, 3.0, edge_bps)
    full = np.asarray(result.sleeve_daily[sleeve.name], float)
    traded = np.flatnonzero(full != 0.0)
    if not len(traded):
        raise ValueError("the accruals sleeve never traded on these bars")
    first = int(traded[0])
    return (
        np.asarray(result.dates[first:]).astype(str),
        full[first:],
        np.asarray(result.holding_daily, float)[first:],
        np.asarray(stress.sleeve_daily[sleeve3.name], float)[first:],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "Accruals validation series.").splitlines()[0]
    )
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "ml-broad")
    parser.add_argument("--symbols-file", type=Path, required=True)
    parser.add_argument("--half-spread-default", type=float, default=5.0)
    parser.add_argument("--fiscal-tables", type=Path, required=True)
    parser.add_argument("--edge-bps", type=float, default=EDGE_BPS)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/portfolio/accruals-oos")
    args = parser.parse_args(argv)
    symbols = read_symbol_file(args.symbols_file)
    try:
        bars = load_bars(args.root, symbols, SPLIT)
        source = FactorSource.from_json(args.fiscal_tables)
    except FileNotFoundError as error:
        parser.exit(2, f"error: {error}\n")
    spreads = dict(
        zip(bars.symbols, universe_half_spreads(bars.symbols, args.half_spread_default).tolist())
    )
    dates, daily, holding, daily_3x = accruals_series(bars, source, spreads, edge_bps=args.edge_bps)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "oos-daily.npy", daily)
    np.save(args.out / "oos-dates.npy", dates)
    config = {
        "pbo": PBO,
        "variant": VARIANT,
        "horizon": "weeks",
        "top": TOP,
        "edge_bps": args.edge_bps,
        "edge_bps_source": EDGE_SOURCE,
        "realised_excess_bps_21": float(np.mean(daily - holding)) * 21 * 1e4,
        "source": SOURCE,
        "root": str(args.root),
        "symbols": len(bars.symbols),
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    mean_bp = float(daily.mean()) * 1e4
    verdict = "POSITIVE" if mean_bp > 0 else "NOT_POSITIVE"
    print(
        f"accruals validation series: {len(daily)} sessions {dates[0]}..{dates[-1]} "
        f"edge_bps={args.edge_bps:+.1f} mean_bp_per_session={mean_bp:+.3f} "
        f"mean_3x_bp_per_session={float(daily_3x.mean()) * 1e4:+.3f} {verdict}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
