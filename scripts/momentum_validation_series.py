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

Aligned-signal option (docs/specs/2026-12-31-momentum-lookback-alignment-preregistration.md):
`--lookback 126 --skip 21` runs the sleeve with the ledger's daily-lookback score instead of
the 12-1 month-end one. Every run also saves `oos-holding.npy` (the backtester's equal-weight
holding on the same rows) and `oos-daily-3x.npy` (the 3x-cost series) beside the series, and
the config gains `mean_excess_bp_per_day` and `mean_3x_bp_per_day`.

Wave 2 method C (volatility-managed momentum, docs/specs/2026-12-27-research-wave-2-design.md):
`--vol-target 0.10 --vol-target 0.15` (repeatable, annualised) writes, instead of the
default series, wave-2 variants `volmom-t10` and `volmom-t15` plus the unscaled control
`volmom-unscaled` (config method `volmom-control`, which `wave2_summarize` ignores) under
`--out-root` (default `artifacts/wave2/volmom`). Each variant's folds are the development
series sliced by validation year 2019-2022; holding is the backtester's equal-weight
universe open-to-open return, and the 3x-cost total comes from a second backtest run.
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
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import UNIVERSE, read_symbol_file
from hft.ml.wave2 import FoldResult, write_variant
from hft.portfolio.backtest import BacktestConfig, simulate
from hft.portfolio.sleeves.fallback import FallbackSleeve
from hft.portfolio.sleeves.momentum import MomentumSleeve

OUT = ROOT / "artifacts" / "portfolio" / "momentum-oos"
WAVE2_OUT = ROOT / "artifacts" / "wave2" / "volmom"
YEARS = (2019, 2020, 2021, 2022)  # validation years; earlier rows are momentum's warmup
SPLIT = "development"
TOP = 10


def _run(
    bars: Bars,
    half_spreads: dict[str, float],
    top: int,
    vol_target: float | None,
    cost_multiple: float = 1.0,
    lookback: int | None = None,
    skip: int | None = None,
):
    """Backtest the (optionally vol-managed) momentum sleeve; returns (sleeve, result).

    `lookback`/`skip` (both or neither) select the 126/21-style daily-lookback score."""
    sleeve = MomentumSleeve(top=top, vol_target=vol_target, lookback=lookback, skip=skip)
    fallback = FallbackSleeve(half_spreads=half_spreads)
    config = BacktestConfig(cost_multiple=cost_multiple)
    return sleeve, simulate(bars, [sleeve], fallback, half_spreads, config)


def momentum_run(
    bars: Bars,
    half_spreads: dict[str, float],
    top: int = TOP,
    vol_target: float | None = None,
    lookback: int | None = None,
    skip: int | None = None,
) -> dict[str, np.ndarray]:
    """Dates, 1x daily returns, equal-weight holding and 3x-cost returns from the first fill.

    The backtester books 0 on every row before a sleeve's first fill, and the fill row
    itself pays the entry cost, so the first non-zero entry is where evidence starts.
    `holding` is the backtester's equal-weight universe open-to-open return (fallback-free)
    and `daily_3x` the same sleeve under 3x costs, both on the same rows. Raises `ValueError`
    when the sleeve never trades on these bars.
    """
    sleeve, result = _run(bars, half_spreads, top, vol_target, lookback=lookback, skip=skip)
    daily = result.sleeve_daily[sleeve.name]
    traded = np.flatnonzero(daily != 0.0)
    if not len(traded):
        raise ValueError("the momentum sleeve never traded on these bars")
    first = int(traded[0])
    _, stress = _run(
        bars, half_spreads, top, vol_target, cost_multiple=3.0, lookback=lookback, skip=skip
    )
    return {
        "dates": np.asarray(result.dates[first:]).astype(str),
        "daily": np.asarray(daily[first:], float),
        "holding": np.asarray(result.holding_daily[first:], float),
        "daily_3x": np.asarray(stress.sleeve_daily[sleeve.name][first:], float),
    }


def momentum_series(
    bars: Bars,
    half_spreads: dict[str, float],
    top: int = TOP,
    vol_target: float | None = None,
    lookback: int | None = None,
    skip: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(dates, daily) of the momentum sleeve in the nested backtest, from its first fill."""
    sleeve, result = _run(bars, half_spreads, top, vol_target, lookback=lookback, skip=skip)
    daily = result.sleeve_daily[sleeve.name]
    traded = np.flatnonzero(daily != 0.0)
    if not len(traded):
        raise ValueError("the momentum sleeve never traded on these bars")
    first = int(traded[0])
    return np.asarray(result.dates[first:]).astype(str), np.asarray(daily[first:], float)


def volmom_variant(
    bars: Bars,
    half_spreads: dict[str, float],
    out_root: Path,
    vol_target: float | None,
    top: int = TOP,
) -> dict:
    """Write one wave-2 variant (`vol_target=None` is the control); returns its summary.

    Folds are the years 2019-2022 of the sleeve's series (rows from its first fill); the
    holding series is the backtester's equal-weight open-to-open return on the same rows.
    Every row from the first fill counts as active (`FoldResult.active=None`) for both the
    control and the scaled variants: the sleeve holds its picks every month (scaling never
    reaches zero), and the existing series path already scores every row after the first
    fill, so control and treatment stay comparable.
    """
    sleeve, result = _run(bars, half_spreads, top, vol_target)
    _, stress = _run(bars, half_spreads, top, vol_target, cost_multiple=3.0)
    series = result.sleeve_daily[sleeve.name]
    traded = np.flatnonzero(series != 0.0)
    if not len(traded):
        raise ValueError("the momentum sleeve never traded on these bars")
    dates = np.asarray(result.dates).astype(str)
    years = np.array([int(d[:4]) for d in dates])
    live = np.arange(len(dates)) >= traded[0]
    folds: dict[int, FoldResult] = {}
    for year in YEARS:
        rows = live & (years == year)
        if not rows.any():
            continue
        decisions = [s for d, s in sleeve.scales.items() if d.startswith(str(year))]
        months = np.array([d[:7] for d in dates[rows]])
        # One "trade" is one monthly holding: the sleeve's compounded return that month.
        monthly = np.array(
            [np.prod(1 + series[rows][months == m]) - 1 for m in dict.fromkeys(months)]
        )
        folds[year] = FoldResult(
            daily=series[rows],
            holding=np.asarray(result.holding_daily)[rows],
            trades=monthly,
            net_3x=np.asarray(stress.sleeve_daily[sleeve.name])[rows],
            extra={
                "scale_mean": float(np.mean(decisions)) if decisions else 1.0,
                # Information only: the compounded 3x total of the year's true daily returns.
                "total_3x": float(np.prod(1 + stress.sleeve_daily[sleeve.name][rows]) - 1),
            },
        )
    if not folds:
        raise ValueError("no validation-year rows (2019-2022) after the first fill")
    keep = live & np.isin(years, list(folds))
    name = "volmom-unscaled" if vol_target is None else f"volmom-t{round(vol_target * 100)}"
    config = {
        "method": "volmom-control" if vol_target is None else "volmom",
        "vol_target": vol_target,
        "vol_window": 63,
        "top": top,
        "hold": 21,
        "universe": "ml",
    }
    return write_variant(out_root, name, config, folds, series[keep], dates[keep], hold=1)


def write_series(
    folder: Path,
    dates: np.ndarray,
    daily: np.ndarray,
    top: int = TOP,
    extra: dict | None = None,
    *,
    lookback: int | None = None,
    skip: int | None = None,
    holding: np.ndarray | None = None,
    daily_3x: np.ndarray | None = None,
) -> None:
    """Save the series files; the config records the split, the rule and that no PBO exists.

    `extra` adds provenance keys (root, symbols, symbols_file) to the config. With
    `lookback`/`skip` the rule string names the daily-lookback definition. `holding` and
    `daily_3x` (same rows as `daily`) are saved as `oos-holding.npy` and `oos-daily-3x.npy`
    and the config gains the 3x-cost mean and the 1x mean excess over holding; the runner's
    reader ignores these extra files.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "oos-daily.npy", np.asarray(daily, float))
    np.save(folder / "oos-dates.npy", np.asarray(dates).astype(str))
    if lookback is not None and skip is not None:
        rule = (
            f"momentum {lookback}/{skip} daily lookback, monthly, top {top} "
            "(hft.portfolio.sleeves.momentum)"
        )
    else:
        rule = f"12-1 month momentum, top {top}, monthly (hft.portfolio.sleeves.momentum)"
    config: dict = {
        "variant": "momentum",
        "horizon": "weeks",
        "split": SPLIT,
        "rule": rule,
        "source": "hft.portfolio.backtest.simulate, 1x costs, with the fallback sleeve",
        "first_date": str(dates[0]),
        "last_date": str(dates[-1]),
        "rows": len(daily),
        "pbo": None,
    }
    if lookback is not None and skip is not None:
        config.update(lookback=lookback, skip=skip)
    if holding is not None:
        np.save(folder / "oos-holding.npy", np.asarray(holding, float))
        config["mean_excess_bp_per_day"] = float((np.asarray(daily) - holding).mean() * 1e4)
    if daily_3x is not None:
        np.save(folder / "oos-daily-3x.npy", np.asarray(daily_3x, float))
        config["mean_3x_bp_per_day"] = float(np.asarray(daily_3x).mean() * 1e4)
    config.update(extra or {})
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "Momentum validation series.").splitlines()[0]
    )
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "ml")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--symbols-file",
        type=Path,
        default=None,
        help="one symbol per line; default is the ML universe",
    )
    parser.add_argument("--half-spread-default", type=float, default=5.0)
    parser.add_argument("--vol-target", type=float, action="append", default=None)
    parser.add_argument("--out-root", type=Path, default=WAVE2_OUT)
    parser.add_argument(
        "--lookback", type=int, default=None, help="daily-lookback momentum rows (with --skip)"
    )
    parser.add_argument(
        "--skip", type=int, default=None, help="most recent rows left out (with --lookback)"
    )
    args = parser.parse_args(argv)
    if (args.lookback is None) != (args.skip is None):
        parser.error("--lookback and --skip go together")
    if args.lookback is not None and (args.lookback < 1 or args.skip < 0):
        parser.error("--lookback must be at least 1 and --skip not negative")
    if args.symbols_file is None:
        symbols = [s.ticker for s in UNIVERSE if not s.trade_only]
        spreads = {s.ticker: float(s.half_spread_bps) for s in UNIVERSE if not s.trade_only}
    else:
        symbols = read_symbol_file(args.symbols_file)
        spreads = {}
    try:
        bars = load_bars(args.root, symbols, SPLIT)
    except FileNotFoundError as error:
        parser.exit(2, f"error: {error}\n")
    if args.symbols_file is not None:
        values = universe_half_spreads(bars.symbols, args.half_spread_default).tolist()
        spreads = dict(zip(bars.symbols, values))
    if args.vol_target:
        for target in [*args.vol_target, None]:  # None: the unscaled control
            summary = volmom_variant(bars, spreads, args.out_root, target)
            print(f"{summary['name']} {summary['variant']}: passed={summary['passed']}")
        return 0
    run = momentum_run(bars, spreads, lookback=args.lookback, skip=args.skip)
    dates, daily = run["dates"], run["daily"]
    extra = None
    if args.symbols_file is not None:
        extra = {
            "root": str(args.root),
            "symbols": len(bars.symbols),
            "symbols_file": str(args.symbols_file),
        }
    write_series(
        args.out,
        dates,
        daily,
        extra=extra,
        lookback=args.lookback,
        skip=args.skip,
        holding=run["holding"],
        daily_3x=run["daily_3x"],
    )
    total = float(np.prod(1 + daily) - 1)
    print(
        f"momentum validation series: {len(daily)} sessions {dates[0]}..{dates[-1]}, "
        f"total {total:+.1%}, mean {daily.mean() * 1e4:+.2f} bp/day -> {args.out.name}/"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
