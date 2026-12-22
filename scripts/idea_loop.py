"""Run a budgeted loop of untried daily-bar ideas and write a cycle report.

Each cycle asks `hft.ideas.proposer.propose` for untried development-split specs, runs
every one through the idea harness with the shared cost model, and appends its row to
`docs/research/idea-ledger.md` right after it finishes, so a crash loses nothing. Bars are
loaded once. The deflated Sharpe ratio of each idea counts every ledger row so far, which
includes the rows this loop appended earlier in the same run. The loop stops after the
requested cycles, when the wall-clock budget is spent (checked before each idea, so it can
stop mid-cycle), or when the proposer has nothing untried left.

A report goes to `docs/research/loop-reports/<date>-seed<seed>.md` (a numeric suffix if
the file exists): the caps and what stopped the run, the trial counts used, every idea
run, a holding reference (`always` at each hold the session used, same bars, costs and
trial count, never written to the ledger), the ledger's current top-5 development rows by
Sharpe ratio (positive excess first) and by excess over equal-weight holding, and the
signal families with the fewest ledger rows. If the run stops on an exception the report
is still written, marked partial, and the exception is raised again; ledger rows appended
before it stay. A pass is a research result, not funding. Only the development split is
read; the holdout and test years are never touched.

    taskset -c 0-3,6-9 .venv/bin/python scripts/idea_loop.py --root data/ml --cycles 3 \\
        --proposals-per-cycle 12 --budget-seconds 1200 --seed 1 [--families breakout low_vol]

`--families` restricts the proposals to the named signal families. `--dry-run` runs the
ideas and prints the report to stdout, writing no ledger row and no file.
"""

import argparse
import math
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import (
    PRIOR_TRIALS,
    IdeaResult,
    IdeaSpec,
    append_ledger_row,
    ledger_trials,
    load_bars,
    params_cell,
    result_row,
    run_idea,
)
from hft.ideas.proposer import (
    LedgerRow,
    parse_ledger,
    proposable_families,
    propose,
    rank_rows,
    spec_key,
)
from hft.ideas.signals import SPACES
from hft.ml.rule_tests import LEVEL
from hft.ml.universe import UNIVERSE

LEDGER = ROOT / "docs" / "research" / "idea-ledger.md"
REPORTS = ROOT / "docs" / "research" / "loop-reports"
TOP_N = 5
MARKET_TZ = ZoneInfo("America/New_York")  # the repo's date convention for ledger rows
NOT_FUNDING = (
    "A pass in this table is a research result, not funding; capital allocation is decided "
    "by the portfolio allocator from out-of-sample evidence."
)
BETA_CAVEAT = (
    "A pass is the absolute rule on the 2016-2022 development sample; a pass with "
    "non-positive excess over equal-weight holding is market beta, not an edge."
)
DUPLICATE_NOTE = (
    "Near-duplicate rows are expected: regime-wrapped variants that share an inner signal "
    "often share statistics, so the rows are fewer independent trials than their count."
)
REFERENCE_HEADING = "## Holding reference (not a trial)"
DSR_NOTE = (
    "DSR here is computed on absolute development returns and is not comparable to the "
    "allocator's out-of-sample deflated Sharpe gate (0.9)."
)
REFERENCE_SUFFIX = " (holding reference)"  # in the reference spec names; never a ledger row


@dataclass(frozen=True)
class LoopSummary:
    """What a loop run did. `cycles_run` counts cycles begun; `best` is this session's top
    rows by Sharpe ratio, positive excess first (at most `TOP_N`). `references` holds the
    `always` holding reference at each hold the session used; it is not a trial."""

    cycles_run: int
    ideas_run: int
    passed: int
    best: list[LedgerRow]
    stopped_by: str  # "cycles", "budget", "proposals" or "error (<exception type>)"
    report: Path | None = None
    results: list[IdeaResult] = field(default_factory=list)
    references: list[IdeaResult] = field(default_factory=list)
    beta_only: int = 0  # passes whose excess over equal-weight holding is not positive


def universe_symbols() -> list[str]:
    """Tickers of the research universe that have enough history to evaluate."""
    return [s.ticker for s in UNIVERSE if not s.trade_only]


def universe_half_spreads(symbols: list[str]) -> np.ndarray:
    """Estimated half-spread in bp for each of `symbols`, in order."""
    spreads = {s.ticker: s.half_spread_bps for s in UNIVERSE}
    return np.array([spreads[name] for name in symbols], float)


def _ledger_row(result: IdeaResult, date: str) -> LedgerRow:
    """The `LedgerRow` the ledger would hold for `result` (without re-parsing text)."""
    spec = result.spec
    return LedgerRow(
        date=date,
        idea=spec.name,
        signal=spec.signal,
        params=spec.params,
        hold=spec.hold,
        split=spec.split,
        n=result.n_trades,
        net_bp=result.net_bp,
        ci_low_bp=result.ci_low_bp,
        net_bp_3x=result.net_bp_3x,
        dsr=result.deflated_sharpe,
        verdict="pass" if result.passed else "fail",
        excess_bp=result.excess_bp,
        sharpe=result.sharpe,
    )


def shown_verdict(verdict: str, excess_bp: float) -> str:
    """The verdict as the report shows it: a pass with excess <= 0 is flagged beta only.

    The ledger keeps the harness verdict; only the report adds the flag.
    """
    if verdict == "pass" and excess_bp <= 0:
        return "pass (beta only)"
    return verdict


def _top(rows: list[LedgerRow], by: str = "sharpe") -> list[LedgerRow]:
    """The best `TOP_N` development rule rows (sleeve rows use other units).

    `by="sharpe"` ranks like the proposer's seeds (`rank_rows`): rows with positive excess
    over equal-weight holding first, each group by annualised Sharpe ratio. The Sharpe
    ratio does not grow with the hold the way bp per trade does. `by="excess_bp"` ranks by
    excess alone. Rows whose ranking value is not a number are left out.
    """
    rule = [r for r in rows if r.split == "development" and r.signal in SPACES]
    if by == "sharpe":
        return rank_rows(rule)[:TOP_N]
    finite = [r for r in rule if math.isfinite(getattr(r, by))]
    return sorted(finite, key=lambda r: -getattr(r, by))[:TOP_N]


def _table(header: list[str], body: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return lines + ["| " + " | ".join(c.replace("|", "\\|") for c in row) + " |" for row in body]


EXCESS_HEADER = "excess bp (vs equal weight)"


def _top_table(top: list[LedgerRow]) -> list[str]:
    """A table of ledger rows (statistics from the ledger), or a note when there are none."""
    if not top:
        return ["The ledger has no development rows."]
    header = [
        "idea",
        "signal",
        "params",
        "hold (sessions)",
        "n",
        "net bp/trade",
        "CI low bp",
        "3x net bp",
        EXCESS_HEADER,
        "Sharpe",
        "DSR",
        "verdict",
    ]
    body = [
        [
            r.idea,
            r.signal,
            params_cell(r.params),
            str(r.hold),
            str(r.n),
            f"{r.net_bp:+.1f}",
            f"{r.ci_low_bp:+.1f}",
            f"{r.net_bp_3x:+.1f}",
            f"{r.excess_bp:+.1f}",
            f"{r.sharpe:.2f}",
            f"{r.dsr:.2f}",
            shown_verdict(r.verdict, r.excess_bp),
        ]
        for r in top
    ]
    return _table(header, body)


def _reference_table(references: list[IdeaResult]) -> list[str]:
    """The holding reference rows (`always` at each hold), or a note when none ran."""
    if not references:
        return ["No idea ran, so no holding reference was computed."]
    header = ["hold (sessions)", "net bp/trade", f"{LEVEL}% CI bp", "3x net bp", "Sharpe", "DSR"]
    body = [
        [
            str(r.spec.hold),
            f"{r.net_bp:+.1f}",
            f"{r.ci_low_bp:+.1f} to {r.ci_high_bp:+.1f}",
            f"{r.net_bp_3x:+.1f}",
            f"{r.sharpe:.2f}",
            f"{r.deflated_sharpe:.2f}",
        ]
        for r in references
    ]
    trials = sorted({r.trials for r in references})
    counted = " to ".join(str(t) for t in trials)
    intro = (
        "Buying every name at every open (`always`) at each hold this session used, on the "
        f"same bars and costs, DSR at {counted} trials. It is a yardstick: it is not written "
        "to the ledger and does not count as a trial."
    )
    return [intro, "", *_table(header, body)]


def build_report(
    *,
    date: str,
    seed: int,
    caps: dict[str, object],
    summary: LoopSummary,
    trial_range: tuple[int, int] | None,
    rows: list[LedgerRow],
    dry_run: bool,
    families: tuple[str, ...] | None = None,
) -> str:
    """The markdown cycle report; `rows` is the ledger as it stands after the session."""
    out = [f"# Idea loop report {date}, seed {seed}", ""]
    if dry_run:
        out += ["DRY RUN: nothing recorded. No ledger row and no file was written.", ""]
    if summary.stopped_by.startswith("error"):
        out += [
            (
                "PARTIAL REPORT: the run stopped on an exception. Ledger rows appended "
                "before it are kept; the ideas below are the ones that finished."
            ),
            "",
        ]
    scope = ", ".join(families) if families else "all proposable families"
    out += [
        "## Caps and stop",
        "",
        (
            f"Caps: {caps['cycles']} cycles, {caps['proposals']} proposals per cycle, "
            f"{caps['budget']:g} s budget; families: {scope}. Stopped by: "
            f"{summary.stopped_by}. Cycles begun: {summary.cycles_run}; ideas run: "
            f"{summary.ideas_run}; passed: {summary.passed} ({summary.beta_only} beta only)."
        ),
        "",
        "## Trials",
        "",
    ]
    if trial_range is None:
        out.append("No idea ran, so no trial count was used.")
    else:
        lo, hi = trial_range
        out.append(
            f"Deflated Sharpe counted {lo} to {hi} trials ({PRIOR_TRIALS} earlier variants "
            "plus every ledger row so far plus the idea itself)."
        )
    out += ["", "## Ideas run this session", ""]
    body = [
        [
            r.spec.name,
            r.spec.signal,
            params_cell(r.spec.params),
            str(r.spec.hold),
            str(r.n_trades),
            f"{r.net_bp:+.1f}",
            f"{r.ci_low_bp:+.1f} to {r.ci_high_bp:+.1f}",
            f"{r.net_bp_3x:+.1f}",
            f"{r.excess_bp:+.1f}",
            f"{r.deflated_sharpe:.2f}",
            shown_verdict("pass" if r.passed else "fail", r.excess_bp),
        ]
        for r in summary.results
    ]
    header = [
        "idea",
        "signal",
        "params",
        "hold (sessions)",
        "n",
        "net bp/trade",
        f"{LEVEL}% CI bp",
        "3x net bp",
        EXCESS_HEADER,
        "DSR",
        "verdict",
    ]
    out += _table(header, body) if body else ["No idea ran."]
    out += ["", BETA_CAVEAT, "", DUPLICATE_NOTE]
    out += ["", REFERENCE_HEADING, ""]
    out += _reference_table(summary.references) + ["", DSR_NOTE]
    out += [
        "",
        "## Ledger top 5 by Sharpe ratio, positive excess first (development)",
        "",
        (
            "Rows with positive excess over equal-weight holding come first; each group is "
            "ranked by annualised Sharpe ratio, because bp per trade grows with the hold."
        ),
        "",
    ]
    out += _top_table(_top(rows)) + ["", NOT_FUNDING]
    out += ["", "## Ledger top 5 by excess over equal-weight holding (development)", ""]
    out += _top_table(_top(rows, "excess_bp")) + ["", "## Least-tried families", ""]
    counts = Counter(r.signal for r in rows)
    least = sorted(proposable_families(), key=lambda f: (counts[f], f))
    out += [f"- {family}: {counts[family]} ledger rows" for family in least]
    return "\n".join(out) + "\n"


def _report_path(reports_dir: Path, date: str, seed: int) -> Path:
    path = reports_dir / f"{date}-seed{seed}.md"
    suffix = 2
    while path.exists():
        path = reports_dir / f"{date}-seed{seed}-{suffix}.md"
        suffix += 1
    return path


def holding_references(
    holds: list[int], bars, *, half_spreads: np.ndarray, trials: int
) -> list[IdeaResult]:
    """`always` (buy every name at every open) at each of `holds`, for the report only.

    Same bars, half-spreads and trial count as the session's ideas; the results are never
    appended to the ledger and do not count as trials.
    """
    return [
        run_idea(
            IdeaSpec(name=f"always hold={hold}{REFERENCE_SUFFIX}", signal="always", hold=hold),
            bars,
            half_spreads=half_spreads,
            trials=trials,
        )
        for hold in sorted(set(holds))
    ]


def run_loop(
    root: Path,
    *,
    cycles: int,
    proposals_per_cycle: int,
    budget_seconds: float,
    seed: int,
    ledger: Path,
    reports_dir: Path,
    dry_run: bool,
    families: tuple[str, ...] | None = None,
    clock: Callable[[], float] = time.monotonic,
    now: Callable[[], datetime] = lambda: datetime.now(MARKET_TZ),
    log: Callable[[str], None] = print,
) -> LoopSummary:
    """Run up to `cycles` cycles of `proposals_per_cycle` ideas within `budget_seconds`.

    Cycle k proposes with seed `seed + k`, restricted to `families` when given. Each
    result is appended to `ledger` at once (not in a dry run, which also writes no report
    file and prints the report instead). The report file name and the ledger row dates use
    the `now()` date in New York time. A result with no trades is a data or parameter
    mistake, not evidence, so it is not recorded and is not proposed again this session.
    On an exception the partial report is still written (or printed) and the exception is
    raised again; the holding reference is skipped then.
    """
    started = clock()
    date = now().astimezone(MARKET_TZ).date().isoformat()
    symbols = universe_symbols()
    bars = load_bars(root, symbols, "development")
    half_spreads = universe_half_spreads(list(bars.symbols))
    rows = parse_ledger(ledger)  # in memory too, so a dry run does not repeat proposals
    skipped: set[str] = set()
    results: list[IdeaResult] = []
    references: list[IdeaResult] = []
    recorded = 0  # results that are (or in a dry run would be) ledger rows
    trial_counts: list[int] = []
    stopped_by = "cycles"
    cycles_run = 0

    try:
        for cycle in range(cycles):
            specs = [
                s
                for s in propose(
                    rows, count=proposals_per_cycle, seed=seed + cycle, families=families
                )
                if spec_key(s) not in skipped
            ]
            if not specs:
                stopped_by = "proposals"
                break
            cycles_run += 1
            for spec in specs:
                if clock() - started >= budget_seconds:
                    stopped_by = "budget"
                    break
                # The file grows as the loop appends; a dry run counts its own results instead.
                trials = ledger_trials(ledger) + (recorded if dry_run else 0) + 1
                idea_started = clock()
                result = run_idea(spec, bars, half_spreads=half_spreads, trials=trials)
                log(
                    f"cycle {cycle + 1}: {spec.name}: {clock() - idea_started:.1f} s, "
                    f"net {result.net_bp:+.1f} bp, CI low {result.ci_low_bp:+.1f} bp, "
                    f"{'PASS' if result.passed else 'fail'}"
                )
                results.append(result)
                trial_counts.append(trials)
                if result.n_trades == 0:
                    skipped.add(spec_key(spec))
                    log(f"  no trades: not recorded ({spec.name})")
                    continue
                rows.append(_ledger_row(result, date))
                recorded += 1
                if not dry_run:
                    append_ledger_row(ledger, result_row(result, date))
            if stopped_by == "budget":
                break
        if trial_counts:
            references = holding_references(
                [r.spec.hold for r in results],
                bars,
                half_spreads=half_spreads,
                trials=trial_counts[-1],
            )
    except BaseException as error:
        stopped_by = f"error ({type(error).__name__})"
        raise
    finally:
        summary = _finish(
            date=date,
            seed=seed,
            caps={"cycles": cycles, "proposals": proposals_per_cycle, "budget": budget_seconds},
            results=results,
            references=references,
            cycles_run=cycles_run,
            stopped_by=stopped_by,
            trial_counts=trial_counts,
            rows=rows,
            dry_run=dry_run,
            families=families,
            reports_dir=reports_dir,
            log=log,
        )
    return summary


def _finish(
    *,
    date: str,
    seed: int,
    caps: dict[str, object],
    results: list[IdeaResult],
    references: list[IdeaResult],
    cycles_run: int,
    stopped_by: str,
    trial_counts: list[int],
    rows: list[LedgerRow],
    dry_run: bool,
    families: tuple[str, ...] | None,
    reports_dir: Path,
    log: Callable[[str], None],
) -> LoopSummary:
    """Build the summary and the report, then print it (dry run) or write it to a file."""
    session = [_ledger_row(r, date) for r in results if r.n_trades]
    summary = LoopSummary(
        cycles_run=cycles_run,
        ideas_run=len(results),
        passed=sum(r.passed for r in results),
        best=_top(session),
        stopped_by=stopped_by,
        results=results,
        references=references,
        beta_only=sum(r.passed and r.excess_bp <= 0 for r in results),
    )
    report = build_report(
        date=date,
        seed=seed,
        caps=caps,
        summary=summary,
        trial_range=(min(trial_counts), max(trial_counts)) if trial_counts else None,
        rows=rows,
        dry_run=dry_run,
        families=families,
    )
    if dry_run:
        print(report)
        return summary
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = _report_path(reports_dir, date, seed)
    path.write_text(report)
    log(f"report: {path}")
    return replace(summary, report=path)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "ml")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--proposals-per-cycle", type=int, default=12)
    parser.add_argument("--budget-seconds", type=float, default=1200.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument(
        "--families",
        nargs="+",
        choices=proposable_families(),
        metavar="NAME",
        help="propose only these signal families (default: all)",
    )
    parser.add_argument("--dry-run", action="store_true", help="run, print, write nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the loop and print a one-line summary. Returns the exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cycles < 1 or args.proposals_per_cycle < 1 or args.budget_seconds <= 0:
        parser.error("--cycles, --proposals-per-cycle and --budget-seconds must be positive")
    try:
        summary = run_loop(
            args.root,
            cycles=args.cycles,
            proposals_per_cycle=args.proposals_per_cycle,
            budget_seconds=args.budget_seconds,
            seed=args.seed,
            ledger=args.ledger,
            reports_dir=args.reports,
            dry_run=args.dry_run,
            families=tuple(args.families) if args.families else None,
        )
    except FileNotFoundError as error:
        parser.exit(2, f"error: {error}\n")
    print(
        f"{summary.ideas_run} ideas in {summary.cycles_run} cycles, {summary.passed} passed, "
        f"stopped by {summary.stopped_by}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
