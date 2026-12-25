"""Write the momentum sleeve's development-split daily returns as its validation series.

The portfolio paper runner (`hft/trading/portfolio_runner.py`) funds a sleeve from its
validation evidence. For the momentum sleeve that evidence is its own daily returns in the
plan-1 nested backtester (`hft.portfolio.backtest.simulate`), run here on the DEVELOPMENT
split only (2016-2022, loaded with `hft.ideas.harness.load_bars`, which refuses the
reserved years) with the trend-filtered fallback, at 1x costs, as in
`scripts/portfolio_backtest.py`. The sleeve's series starts at its first fill (the zeros
before it ever trades are not evidence) and is written in the layout that
`scripts/portfolio_backtest.py --series` and the runner read:

    artifacts/portfolio/momentum-oos/oos-daily.npy   daily open-to-open returns (fractions)
    artifacts/portfolio/momentum-oos/oos-dates.npy   'YYYY-MM-DD' bar dates
    artifacts/portfolio/momentum-oos/config.json     variant, horizon, split, rows, pbo

Limits stated plainly: the momentum rule was pre-registered and tested on these same
development years (docs/longer-horizons-results.md), so this is development evidence, not
an untouched holdout. No probability of backtest overfitting has been estimated
(`pbo` is null), so the allocator cannot fund the sleeve through the deflated Sharpe; it
can reach probation or earn funding from its paper record.

Timing versus the live runner: live decides on the month's first session with closes
through the prior session and fills that morning; the backtester decides after that
session's close and fills at the next open, one session later. Momentum picks are
identical; the fallback trend check sees one more close in the backtest.

    .venv/bin/python scripts/momentum_validation_series.py --root data/ml
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ideas.signals import Bars
from hft.ml.universe import UNIVERSE
from hft.portfolio.backtest import BacktestConfig, simulate
from hft.portfolio.sleeves.fallback import FallbackSleeve
from hft.portfolio.sleeves.momentum import MomentumSleeve

OUT = ROOT / "artifacts" / "portfolio" / "momentum-oos"
SPLIT = "development"
TOP = 10


def momentum_series(
    bars: Bars, half_spreads: dict[str, float], top: int = TOP
) -> tuple[np.ndarray, np.ndarray]:
    """(dates, daily) of the momentum sleeve in the nested backtest, from its first fill.

    The backtester books 0 on every row before a sleeve's first fill, and the fill row
    itself pays the entry cost, so the first non-zero entry is where evidence starts.
    Raises `ValueError` when the sleeve never trades on these bars.
    """
    sleeve = MomentumSleeve(top=top)
    fallback = FallbackSleeve(half_spreads=half_spreads)
    result = simulate(bars, [sleeve], fallback, half_spreads, BacktestConfig())
    daily = result.sleeve_daily[sleeve.name]
    traded = np.flatnonzero(daily != 0.0)
    if not len(traded):
        raise ValueError("the momentum sleeve never traded on these bars")
    first = int(traded[0])
    return np.asarray(result.dates[first:]).astype(str), np.asarray(daily[first:], float)


def write_series(folder: Path, dates: np.ndarray, daily: np.ndarray, top: int = TOP) -> None:
    """Save the series files; the config records the split, the rule and that no PBO exists."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "oos-daily.npy", np.asarray(daily, float))
    np.save(folder / "oos-dates.npy", np.asarray(dates).astype(str))
    config = {
        "variant": "momentum",
        "horizon": "weeks",
        "split": SPLIT,
        "rule": f"12-1 month momentum, top {top}, monthly (hft.portfolio.sleeves.momentum)",
        "source": "hft.portfolio.backtest.simulate, 1x costs, with the fallback sleeve",
        "first_date": str(dates[0]),
        "last_date": str(dates[-1]),
        "rows": len(daily),
        "pbo": None,
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "Momentum validation series.").splitlines()[0]
    )
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "ml")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    symbols = [s.ticker for s in UNIVERSE if not s.trade_only]
    spreads = {s.ticker: float(s.half_spread_bps) for s in UNIVERSE if not s.trade_only}
    try:
        bars = load_bars(args.root, symbols, SPLIT)
    except FileNotFoundError as error:
        parser.exit(2, f"error: {error}\n")
    dates, daily = momentum_series(bars, spreads)
    write_series(args.out, dates, daily)
    total = float(np.prod(1 + daily) - 1)
    print(
        f"momentum validation series: {len(daily)} sessions {dates[0]}..{dates[-1]}, "
        f"total {total:+.1%}, mean {daily.mean() * 1e4:+.2f} bp/day -> {args.out.name}/"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
