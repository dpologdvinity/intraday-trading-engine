"""Backtest the portfolio core on daily bars and write a percent-first results document.

Runs the momentum sleeve and the trend-filtered fallback through the nested walk-forward
backtester (`hft.portfolio.backtest`) at 1x and 3x costs and writes the markdown report.
By default only the development years (2016-2022) are loaded: the report covers the
calendar months of 2021-2022 and the 2022 stress year. `--holdout` additionally loads
2023-2024 and reports the criteria over those two years; it spends the holdout for the
frozen sleeve set, so it is not run until the sleeve set is frozen. The reserved test
years are refused.

    .venv/bin/python scripts/portfolio_backtest.py --root data/ml --split development \\
        --out docs/portfolio-backtest-results.md
"""

import argparse
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ideas.signals import Bars
from hft.ml.universe import UNIVERSE
from hft.portfolio.backtest import (
    DSR_MIN,
    MONTHS_POSITIVE_MIN,
    BacktestConfig,
    BacktestResult,
    simulate,
    success_report,
)
from hft.portfolio.sleeves.fallback import FallbackSleeve
from hft.portfolio.sleeves.momentum import MomentumSleeve

ALLOCATION_ROWS = 12  # most recent allocator decisions shown in the report
STRESS_YEAR = 2022
DEVELOPMENT_YEARS = (2021, 2022)  # calendar months counted in the development dry run
HOLDOUT_YEARS = (2023, 2024)


@dataclass(frozen=True)
class Scope:
    """What a report covers, for its scope paragraph and table labels."""

    first_date: str = "?"
    last_date: str = "?"
    symbols: int = 0
    sleeves: tuple[str, ...] = ("momentum",)
    budget: float = 5000.0
    years: tuple[int, int] = DEVELOPMENT_YEARS
    stress_year: int = STRESS_YEAR
    trials: int = 0
    holdout: bool = False


def universe_symbols() -> list[str]:
    """Tickers of the research universe that have enough history to evaluate."""
    return [s.ticker for s in UNIVERSE if not s.trade_only]


def universe_half_spreads(symbols: list[str]) -> dict[str, float]:
    """Estimated half-spread in bp for each of `symbols`."""
    spreads = {s.ticker: s.half_spread_bps for s in UNIVERSE}
    return {name: float(spreads[name]) for name in symbols}


def _concat(first: Bars, second: Bars) -> Bars:
    """`second` appended below `first`; both must hold the same symbols in the same order."""
    if first.symbols != second.symbols:
        raise ValueError("the two bar sets cover different symbols")
    if len(first.dates) and len(second.dates) and str(first.dates[-1]) >= str(second.dates[0]):
        raise ValueError("bar sets overlap or are out of order; dates must strictly increase")
    return Bars(
        np.concatenate([first.dates, second.dates]),
        np.concatenate([first.opens, second.opens]),
        np.concatenate([first.highs, second.highs]),
        np.concatenate([first.lows, second.lows]),
        np.concatenate([first.closes, second.closes]),
        np.concatenate([first.volumes, second.volumes]),
        first.symbols,
    )


def load_run_bars(root: Path, symbols: list[str], holdout: bool) -> Bars:
    """Development bars (2016-2022); with `holdout` also the holdout years (to 2024).

    The nested backtest needs the development years as history either way, and the
    holdout is requested only when the flag asks for it.
    """
    bars = load_bars(root, symbols, "development")
    if holdout:
        bars = _concat(bars, load_bars(root, symbols, "holdout"))
    return bars


def _pct(value: float) -> str:
    """Signed percent with one decimal; `n/a` when the value is not a number."""
    return "n/a" if math.isnan(value) else f"{value:+.1f}%"


def _count(report: dict) -> str:
    return f"{report['months_positive']} / {report['months_total']}"


def _passes(report_1x: dict, report_3x: dict) -> bool:
    """The full rule: the 1x run passes its criteria and the 3x-cost run is positive."""
    return bool(report_1x["passed"] and report_3x["total_pct"] > 0)


def render(
    report_1x: dict,
    report_3x: dict,
    weights: list,
    scope: Scope | None = None,
) -> str:
    """Markdown results document: percent-first table, verdict, references, allocations.

    `weights` is `BacktestResult.weights_by_date` (date, sleeve weights, fallback weight);
    the last 12 rows are shown. `scope` describes the data and policy for the header.
    """
    scope = scope or Scope()
    first, last = scope.years
    kind = "holdout run" if scope.holdout else "development dry run"
    sleeve_names = ", ".join(scope.sleeves)
    lines = [
        "# Portfolio backtest: results",
        "",
        (
            f"This is the {kind} of the portfolio core: the {sleeve_names} sleeve and a "
            f"trend-filtered fallback (five lowest-spread names, cash below the 200-session "
            f"trend), blended daily by the evidence-based allocator. Bars run from "
            f"{scope.first_date} to {scope.last_date} on {scope.symbols} symbols with "
            f"open-to-open returns, each symbol's half-spread plus 1 bp slippage per side, "
            f"and a ${scope.budget:,.0f} budget (returns are budget-independent with "
            f"fractional shares). The criteria are measured over {first}-{last}, with "
            f"{scope.stress_year} as the stress year, and the deflated Sharpe counts "
            f"{scope.trials} trials. The final allocator weights are shown below."
        ),
        "",
        "```bash",
        ".venv/bin/python scripts/portfolio_backtest.py --root data/ml --split development"
        + (" --holdout" if scope.holdout else "")
        + " --out docs/portfolio-backtest-results.md",
        "```",
        "",
        "## Summary",
        "",
        "| Measure | 1x costs | 3x costs |",
        "| --- | ---: | ---: |",
        (
            f"| Total return {first}-{last} | {_pct(report_1x['total_pct'])} "
            f"| {_pct(report_3x['total_pct'])} |"
        ),
        (
            f"| Annualised return | {_pct(report_1x['annualized_pct'])} "
            f"| {_pct(report_3x['annualized_pct'])} |"
        ),
        f"| Months positive / total | {_count(report_1x)} | {_count(report_3x)} |",
        (
            f"| Stress year {scope.stress_year} | {_pct(report_1x['stress_year_pct'])} "
            f"| {_pct(report_3x['stress_year_pct'])} |"
        ),
        (
            f"| Maximum drawdown | {report_1x['max_drawdown_pct']:.1f}% "
            f"| {report_3x['max_drawdown_pct']:.1f}% |"
        ),
        f"| Sharpe | {report_1x['sharpe']:.2f} | {report_3x['sharpe']:.2f} |",
        (
            f"| Deflated Sharpe | {report_1x['deflated_sharpe']:.2f} "
            f"| {report_3x['deflated_sharpe']:.2f} |"
        ),
        (
            f"| Unresolved positions | {report_1x['unresolved_positions']} "
            f"| {report_3x['unresolved_positions']} |"
        ),
        "",
        (
            f"**Result: {'PASS' if _passes(report_1x, report_3x) else 'FAIL'}.** "
            f"The rule needs, at 1x costs, at least {MONTHS_POSITIVE_MIN} positive calendar "
            f"months over {first}-{last}, a positive {scope.stress_year} return and a "
            f"deflated Sharpe above {DSR_MIN}, and the 3x-cost run must have a positive "
            f"total return. At 1x costs the criteria give "
            f"{'PASS' if report_1x['passed'] else 'FAIL'}; the 3x run returns "
            f"{_pct(report_3x['total_pct'])}."
        ),
        "",
        "References over the same sessions (reference, not a gate):",
        "",
        f"- Holding the same symbols equal weight: {_pct(report_1x['holding_total_pct'])}.",
        f"- Fallback sleeve alone: {_pct(report_1x['fallback_total_pct'])}.",
        "",
        f"## Last {ALLOCATION_ROWS} allocations",
        "",
    ]
    names = list(weights[-1][1]) if weights else list(scope.sleeves)
    lines += [
        "| Date | " + " | ".join(names) + " | fallback |",
        "| --- | " + " | ".join("---:" for _ in names) + " | ---: |",
    ]
    for date, by_sleeve, fallback in weights[-ALLOCATION_ROWS:]:
        cells = " | ".join(f"{by_sleeve.get(name, 0.0) * 100:.1f}%" for name in names)
        lines.append(f"| {date} | {cells} | {fallback * 100:.1f}% |")
    lines += [
        "",
        "## Limitations",
        "",
        (
            "- Transfers between sleeves and the daily blend of sleeve weights are cost-free here; "
            "only trades inside each sleeve's own book are charged. The real portfolio pays for "
            "that rebalancing."
        ),
        (
            "- The 3x run reprices the same decisions: the edge gate keeps its 1x estimate, so "
            "3x costs stress the realised returns, not the choice of trades."
        ),
        "- "
        + (
            "The holdout years were spent by this run for this sleeve set; do not tune on them."
            if scope.holdout
            else "Development years only: the holdout run is deferred to plan 2, after the "
            "sleeve set is frozen."
        ),
        "- The allocator here sees only backtest returns, never paper results.",
        (
            "- The momentum sleeve's edge claim failed its own confidence interval "
            "([longer-horizons results](longer-horizons-results.md)); this run measures it, "
            "it does not confirm it."
        ),
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "ml")
    parser.add_argument("--split", default="development", help="development (the only choice)")
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="also load 2023-2024 and report over them; spends the holdout",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "portfolio-backtest-results.md")
    return parser


def run(bars: Bars, half_spreads: dict[str, float], holdout: bool) -> tuple[str, dict, dict]:
    """Simulate at 1x and 3x costs; return the markdown and both reports."""
    config = BacktestConfig()
    sleeves = [MomentumSleeve(top=10)]
    trials = config.allocator.trials_prior + len(sleeves)
    years = HOLDOUT_YEARS if holdout else DEVELOPMENT_YEARS
    results: list[BacktestResult] = []
    for multiple in (1.0, 3.0):
        fallback = FallbackSleeve(half_spreads=half_spreads)
        results.append(
            simulate(bars, sleeves, fallback, half_spreads, replace(config, cost_multiple=multiple))
        )
    reports = [
        success_report(r, years=years, stress_year=STRESS_YEAR, trials=trials) for r in results
    ]
    scope = Scope(
        first_date=str(bars.dates[0]),
        last_date=str(bars.dates[-1]),
        symbols=len(bars.symbols),
        sleeves=tuple(s.name for s in sleeves),
        budget=config.budget,
        years=years,
        trials=trials,
        holdout=holdout,
    )
    return render(reports[0], reports[1], results[0].weights_by_date, scope), *reports


def main(argv: list[str] | None = None) -> int:
    """Run the backtest, write the document and print the headline. Returns the status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.split == "test":
        parser.exit(2, "error: the test split is reserved for one final run and is refused here\n")
    if args.split != "development":
        parser.error(f"unknown split {args.split!r}; the only choice is development")
    if args.holdout:
        print(
            "warning: the holdout is spent for this sleeve set once you look at it; "
            "do not tune on this result",
            file=sys.stderr,
        )
    symbols = universe_symbols()
    bars = load_run_bars(args.root, symbols, args.holdout)
    text, report_1x, report_3x = run(bars, universe_half_spreads(list(bars.symbols)), args.holdout)
    args.out.write_text(text)
    for label, report in (("1x", report_1x), ("3x", report_3x)):
        print(
            f"{label}: total {report['total_pct']:+.1f}%, months positive "
            f"{report['months_positive']}/{report['months_total']}, stress year "
            f"{report['stress_year_pct']:+.1f}%, deflated Sharpe {report['deflated_sharpe']:.2f}, "
            f"{'PASS' if report['passed'] else 'FAIL'}; holding "
            f"{report['holding_total_pct']:+.1f}%, fallback {report['fallback_total_pct']:+.1f}%"
        )
    print(f"wrote {args.out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
