"""Backtest the portfolio core on daily bars and write a percent-first results document.

Runs the momentum sleeve and the trend-filtered fallback through the nested walk-forward
backtester (`hft.portfolio.backtest`) at 1x and 3x costs and writes the markdown report.
By default only the development years (2016-2022) are loaded: the report covers the
calendar months of 2021-2022 and the 2022 stress year. `--holdout` loads history through
2024 instead (the development years stay as warmup) and reports the criteria over
2023-2024; it spends the holdout for the frozen sleeve set, so it is not run until the
sleeve set is frozen. The reserved test years are refused. The deflated Sharpe counts
every idea in docs/research/idea-ledger.md (with its 124 prior variants) plus the
sleeves.

`--series DIR` (repeatable) adds a model sleeve: DIR is a variant directory written by
`scripts/sleeve_search.py` (e.g. `artifacts/sleeves-rawfloor/<variant>`), whose out-of-sample daily
returns (`oos-daily.npy`, `oos-dates.npy`) become a `SeriesSleeve` named
`sleeve-<variant>`. The series carries its own 1x costs, so the 3x run does not reprice it.
Each series value is booked on the bar row after its date (see `hft.portfolio.backtest`).
A run with `--series` is a diagnostic: without `--out` it writes
docs/portfolio-backtest-series-results.md, so it never overwrites the main dry run in
docs/portfolio-backtest-results.md. A series that has no date inside the scored years
(2021-2022, or 2023-2024 with `--holdout`) would only contribute zeros, so it is refused
before any bars are loaded.

    .venv/bin/python scripts/portfolio_backtest.py --root data/ml --split development
    .venv/bin/python scripts/portfolio_backtest.py --series artifacts/sleeves/<variant>
"""

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import ledger_trials, load_bars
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
from hft.portfolio.sleeve import Horizon, SeriesSleeve
from hft.portfolio.sleeves.fallback import FallbackSleeve
from hft.portfolio.sleeves.momentum import MomentumSleeve

ALLOCATION_ROWS = 12  # most recent allocator decisions shown in the report
STRESS_YEAR = 2022
DEVELOPMENT_YEARS = (2021, 2022)  # calendar months counted in the development dry run
HOLDOUT_YEARS = (2023, 2024)
LEDGER = ROOT / "docs" / "research" / "idea-ledger.md"
RESULTS_DOC = "docs/portfolio-backtest-results.md"  # main dry run, cited by the README
SERIES_RESULTS_DOC = "docs/portfolio-backtest-series-results.md"  # --series diagnostic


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
    series: tuple[str, ...] = ()  # variant directories given with --series, for the command


def universe_symbols() -> list[str]:
    """Tickers of the research universe that have enough history to evaluate."""
    return [s.ticker for s in UNIVERSE if not s.trade_only]


def universe_half_spreads(symbols: list[str]) -> dict[str, float]:
    """Estimated half-spread in bp for each of `symbols`."""
    spreads = {s.ticker: s.half_spread_bps for s in UNIVERSE}
    return {name: float(spreads[name]) for name in symbols}


def load_series_sleeve(folder: Path) -> SeriesSleeve:
    """A `SeriesSleeve` from a sleeve-search variant directory.

    Reads `oos-daily.npy`, `oos-dates.npy` and `config.json` (its `variant` id names the
    sleeve `sleeve-<variant>`, its `horizon` is the sleeve's horizon). Raises
    `FileNotFoundError` naming the first missing file.
    """
    folder = Path(folder)
    paths = {name: folder / name for name in ("oos-daily.npy", "oos-dates.npy", "config.json")}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} not found in {folder}")
    config = json.loads(paths["config.json"].read_text())
    return SeriesSleeve(
        f"sleeve-{config.get('variant', folder.name)}",
        Horizon(config["horizon"]),
        np.load(paths["oos-dates.npy"]),
        np.load(paths["oos-daily.npy"]),
    )


def _series_label(folder: Path) -> str:
    """The directory as shown in the report command: relative to the repository root.

    Symlinks are deliberately not resolved: a worktree's `artifacts` is often a link to
    the main checkout's, and the command must name the directory the reader replays
    (`artifacts/sleeves-rawfloor/<variant>`), not the link target. The label is never an
    absolute path, so no home directory ends up in the report.
    """
    return Path(os.path.relpath(Path(folder).absolute(), ROOT)).as_posix()


def load_run_bars(root: Path, symbols: list[str], holdout: bool) -> Bars:
    """Development bars (2016-2022), or with `holdout` all bars through 2024.

    `load_bars` keeps every year from the start through the end of the requested split,
    so the holdout run has the development years as history in one load, and the
    holdout is requested only when the flag asks for it.
    """
    return load_bars(root, symbols, "holdout" if holdout else "development")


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
    sleeve_names = (
        ", ".join(scope.sleeves[:-1]) + " and " + scope.sleeves[-1]
        if len(scope.sleeves) > 1
        else ", ".join(scope.sleeves)
    )
    lines = [
        "# Portfolio backtest: results",
        "",
        (
            f"This is the {kind} of the portfolio core: the {sleeve_names} "
            f"{'sleeves' if len(scope.sleeves) > 1 else 'sleeve'} and a "
            f"trend-filtered fallback (five lowest-spread names, cash below the 200-session "
            f"trend), blended daily by the evidence-based allocator. Bars run from "
            f"{scope.first_date} to {scope.last_date} on {scope.symbols} symbols with "
            f"open-to-open returns, each symbol's half-spread plus 1 bp slippage per side, "
            f"and a ${scope.budget:,.0f} budget (returns are budget-independent with "
            f"fractional shares). The criteria are measured over {first}-{last}, with "
            f"{scope.stress_year} as the stress year, and the deflated Sharpe counts "
            f"{scope.trials} trials. The last {ALLOCATION_ROWS} allocation rows are shown below."
        ),
        "",
        "```bash",
        ".venv/bin/python scripts/portfolio_backtest.py --root data/ml --split development"
        + (" --holdout" if scope.holdout else "")
        + "".join(f" --series {path}" for path in scope.series)
        + f" --out {SERIES_RESULTS_DOC if scope.series else RESULTS_DOC}",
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
        (
            "- The 2023-2024 holdout is not fresh for the momentum sleeve: the same 12-1 "
            "momentum rule was already evaluated on those years in experiment 19 "
            "([longer-horizons results](longer-horizons-results.md)). The plan 2 holdout "
            "run is a fresh test only for the fallback and the allocator. The sleeve's "
            "claimed edge comes from that study's development years only."
        ),
        (
            "- The momentum sleeve's edge claim failed its own confidence interval in that "
            "study; this run measures it, it does not confirm it."
        ),
        (
            "- Per-share costs use the traded price: the adjusted price times each session's "
            "raw-to-adjusted close factor from the unadjusted bars in `1DayRaw`, so the "
            "half-cent spread floor and the edge gate no longer inflate for names that later "
            "split (NVDA early in 2016 pays about 1.6 bp per side, not over 60 bp). Gross "
            "returns stay on adjusted prices. The earlier version of this document used "
            "adjusted prices for the floor (issue #21); the "
            "[corrected-cost pre-registration](specs/2026-12-22-corrected-costs-rerun-"
            "preregistration.md) describes the change."
        ),
    ]
    if scope.series:
        lines += [
            (
                "- Series sleeves replay precomputed out-of-sample returns (2019-2022) with the "
                "costs of the sleeve search at 1x. The 3x run does not reprice them, so its "
                "stress applies only to the momentum sleeve and the fallback; the series' own "
                "3x result and whether the variant is frozen are in the "
                "[sleeve search results](sleeve-search-results.md)."
            ),
            (
                "- Each series value is booked on the bar row after its date, the first "
                "open-to-open interval that ends after it was realised, so the allocator never "
                "sees a return before it happened. The value dated on the last bar row has no "
                "next row and is dropped."
            ),
        ]
    lines += [
        "- The allocator here sees only backtest returns, never paper results.",
        (
            "- A sleeve with no probability of backtest overfitting (PBO) estimate counts as "
            "passing the PBO test. Plan 3 must require a PBO estimate before a sleeve gets "
            "paper funding."
        ),
        (
            "- The defund rule reduces to a negative 40-session paper mean, and a sleeve at "
            "weight 0 builds no paper record, so a defunded sleeve can never recover. Plan 3 "
            "adds shadow tracking, which evaluates defunded sleeves on paper prices without "
            "capital, before paper evidence is wired into the allocator."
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
        help="load history through 2024 and report over 2023-2024; spends the holdout",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"results document (default {RESULTS_DOC}, or {SERIES_RESULTS_DOC} with --series)",
    )
    parser.add_argument(
        "--ledger", type=Path, default=LEDGER, help="idea ledger whose rows count as trials"
    )
    parser.add_argument(
        "--series",
        type=Path,
        action="append",
        default=[],
        metavar="DIR",
        help="sleeve-search variant directory whose out-of-sample returns become a sleeve "
        "(repeatable)",
    )
    return parser


def run(
    bars: Bars,
    half_spreads: dict[str, float],
    holdout: bool,
    ledger: Path = LEDGER,
    series: Sequence[SeriesSleeve] = (),
    series_paths: Sequence[str] = (),
) -> tuple[str, dict, dict]:
    """Simulate at 1x and 3x costs; return the markdown and both reports.

    The momentum sleeve and any `series` sleeves are blended with the fallback. The
    deflated Sharpe counts every trial in `ledger` (prior variants plus ledger rows)
    plus one per sleeve in this run. `series_paths` are shown in the report's command.
    """
    config = BacktestConfig()
    sleeves = [MomentumSleeve(top=10), *series]
    trials = ledger_trials(ledger) + len(sleeves)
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
        series=tuple(series_paths),
    )
    return render(reports[0], reports[1], results[0].weights_by_date, scope), *reports


def series_outside(series: Sequence[SeriesSleeve], years: tuple[int, int]) -> list[str]:
    """Names of the `series` sleeves with no date inside `years` (inclusive)."""
    first, last = years
    return [s.name for s in series if not any(first <= int(d[:4]) <= last for d in s.dates)]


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
    out = args.out or ROOT / (SERIES_RESULTS_DOC if args.series else RESULTS_DOC)
    symbols = universe_symbols()
    try:
        series = [load_series_sleeve(folder) for folder in args.series]
        years = HOLDOUT_YEARS if args.holdout else DEVELOPMENT_YEARS
        if outside := series_outside(series, years):
            parser.exit(
                2,
                f"error: series {', '.join(outside)} has no date in the scored years "
                f"{years[0]}-{years[1]} and would only contribute zeros\n",
            )
        bars = load_run_bars(args.root, symbols, args.holdout)
    except FileNotFoundError as error:
        parser.exit(2, f"error: {error}\n")
    text, report_1x, report_3x = run(
        bars,
        universe_half_spreads(list(bars.symbols)),
        args.holdout,
        args.ledger,
        series,
        [_series_label(folder) for folder in args.series],
    )
    out.write_text(text)
    for label, report in (("1x", report_1x), ("3x", report_3x)):
        print(
            f"{label}: total {report['total_pct']:+.1f}%, months positive "
            f"{report['months_positive']}/{report['months_total']}, stress year "
            f"{report['stress_year_pct']:+.1f}%, deflated Sharpe {report['deflated_sharpe']:.2f}, "
            f"{'PASS' if report['passed'] else 'FAIL'}; holding "
            f"{report['holding_total_pct']:+.1f}%, fallback {report['fallback_total_pct']:+.1f}%"
        )
    print(f"wrote {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
