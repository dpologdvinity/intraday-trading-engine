"""Idea sprint 2, family D: net share issuance on the broad universe.

Implements docs/specs/2026-12-31-idea-sprint-2-preregistration.md, section "Family D".

* `extract`: shares-outstanding series per symbol from the cached SEC companyfacts, split
  adjusted by the bars' adjustment factors (factors only, no returns), written to
  `shares-series.json` and `counts.json` (names, facts, splits). `run` refuses without them.
* `run`: the 5 pre-registered variants (top {25, 50} x hold {21, 63} by issuance, plus
  issuance+momentum top 25 hold 63) and 2 controls (`control: true`: holding everything at
  hold 21, momentum 126/21 top 10 hold 21) plus one disclosed diagnostic control (issuance
  top 25 hold 63 without implausible share ratios) on development bars only.
* `summarize`: scores the variants with `hft.ml.wave2` (controls are not trials); pass
  `--record <ledger>` only from the controller.

    .venv/bin/python scripts/sprint_issuance.py extract --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_issuance.py run --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_issuance.py summarize
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ideas.signals import always
from hft.ml.earnings import read_filings
from hft.ml.earnings_broad import DEV_END, evaluate_variant, resolve_sessions
from hft.ml.earnings_sue import read_companyfacts
from hft.ml.fundamentals_rank import (
    _rank_rows,
    combined_score,
    momentum_percentile,
    top_picks,
)
from hft.ml.issuance import (
    SharesFact,
    has_year_pair,
    issuance_matrix,
    shares_facts,
    split_adjust,
    symbol_ciks,
)
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import controls_table, wave2_summarize, write_json_atomic, write_variant

SERIES_FILE = "shares-series.json"
COUNTS_FILE = "counts.json"
TOPS = (25, 50)
HOLDS = (21, 63)


def _file_name(name: str) -> str:
    return name if name.endswith(".parquet") else f"{name}.parquet"


# extract ---------------------------------------------------------------------------------


def _factor_lookup(bars, column: int):
    """`date -> factor` for one symbol: the session at or before the date, NaN outside bars."""
    dates = np.asarray(bars.dates).astype(str)

    def at(day: str) -> float:
        if day > str(dates[-1]):
            return float("nan")
        index = int(np.searchsorted(dates, day, side="right")) - 1
        return float("nan") if index < 0 else float(bars.factors[index, column])

    return at


def extract(args: argparse.Namespace) -> int:
    """Write the split-adjusted shares series and the extraction counts (no returns read)."""
    symbols = read_symbol_file(args.symbols_file)
    filings = read_filings(args.earnings_root, _file_name(args.name))
    ciks = symbol_ciks(filings)
    bars = load_bars(args.root, symbols, "development")
    if bars.factors is None:
        print(f"error: {args.root} has no 1DayRaw; split checks need adjustment factors")
        return 2
    column = {s: i for i, s in enumerate(bars.symbols)}
    series: dict[str, list[SharesFact]] = {}
    skipped: list[str] = []
    totals = {"dei": 0, "gaap": 0, "dropped_after_dev": 0}
    split_names: list[str] = []
    counts = {"adjusted": 0, "kept": 0, "unverified": 0, "extreme": 0}
    for symbol in symbols:
        payload = None
        for cik in ciks.get(symbol, ()):
            try:
                payload = read_companyfacts(args.earnings_root, cik)
                break
            except FileNotFoundError:
                continue
        if payload is None:
            skipped.append(symbol)
            continue
        facts = shares_facts(payload)
        kept = [f for f in facts if f.filed <= DEV_END]  # later filings are never usable
        totals["dropped_after_dev"] += len(facts) - len(kept)
        if not kept:
            continue
        if symbol in column:
            kept, stats = split_adjust(kept, _factor_lookup(bars, column[symbol]))
            counts["adjusted"] += stats.adjusted
            counts["kept"] += stats.kept
            counts["unverified"] += stats.unverified
            counts["extreme"] += stats.extreme
            if stats.adjusted:
                split_names.append(symbol)
        for f in kept:
            totals[f.source] += 1
        series[symbol] = kept
    summary = {
        "symbols": len(symbols),
        "with_companyfacts": len(symbols) - len(skipped),
        "skipped_no_companyfacts": skipped,
        "names_with_series": len(series),
        "names_with_year_pair": sum(has_year_pair(v) for v in series.values()),
        "facts_used": sum(len(v) for v in series.values()),
        "facts_dei": totals["dei"],
        "facts_gaap_fallback": totals["gaap"],
        "facts_dropped_filed_after_dev": totals["dropped_after_dev"],
        "split_events_adjusted": counts["adjusted"],
        "names_with_split_adjusted": sorted(split_names),
        "large_ratio_kept_no_factor_match": counts["kept"],
        "large_ratio_kept_extreme_over20x_or_under0.05x": counts["extreme"],
        "large_ratio_unverified_missing_factor": counts["unverified"],
        "bars_last_date": str(bars.dates[-1]),
    }
    write_json_atomic(
        args.out / SERIES_FILE,
        {s: [f._asdict() for f in v] for s, v in series.items()},
        sort_keys=True,
    )
    write_json_atomic(args.out / COUNTS_FILE, summary, indent=2, sort_keys=True)
    for key, value in summary.items():
        if not isinstance(value, list):
            print(f"{key}: {value}")
    return 0


# run -------------------------------------------------------------------------------------


def read_series(path: Path) -> dict[str, list[SharesFact]]:
    """Series written by `extract`; ValueError names the missing file."""
    if not path.exists():
        raise ValueError(f"{path} is missing; run `extract` first")
    raw = json.loads(path.read_text())
    return {s: [SharesFact(**row) for row in rows] for s, rows in raw.items()}


def variant_plan() -> list[tuple[str, dict]]:
    """`(name, config)` of the 5 pre-registered variants, then the 2 controls."""
    base = {"method": "issuance", "universe": "broad"}
    plan = [
        (f"issuance-top{top}-h{hold}", {**base, "rule": "issuance", "top": top, "hold": hold})
        for hold in HOLDS
        for top in TOPS
    ]
    plan.append(
        (
            "issuance+momentum-top25-h63",
            {**base, "rule": "issuance+momentum", "top": 25, "hold": 63},
        )
    )
    plan.append(
        (
            "issuance-control-holding-h21",
            {**base, "rule": "holding", "top": "all", "hold": 21, "control": True},
        )
    )
    # Diagnostic outside the pre-registered trials (control: not scored as one): drops scores
    # whose share ratio is outside 0.2x-5x, i.e. unit errors that the rule keeps.
    plan.append(
        (
            "issuance-control-plausible-top25-h63",
            {**base, "rule": "issuance-plausible", "top": 25, "hold": 63, "control": True},
        )
    )
    plan.append(
        (
            "issuance-control-momentum-top10-h21",
            {**base, "rule": "momentum", "top": 10, "hold": 21, "control": True},
        )
    )
    return plan


def _ranked_per_year(score: np.ndarray, dates) -> dict[str, int]:
    """Most names ranked on any one session, per calendar year."""
    years = np.array([str(d)[:4] for d in dates])
    finite = np.isfinite(score).sum(axis=1)
    return {y: int(finite[years == y].max()) for y in sorted(set(years))}


def run(args: argparse.Namespace) -> int:
    """Score the 5 variants and 2 controls on development bars; write counters.json."""
    plan = variant_plan()
    names = {name for name, _ in plan}
    wanted = set(args.variants) if args.variants else None
    if wanted and not wanted <= names:
        print(f"error: unknown variants {sorted(wanted - names)}")
        return 2
    try:
        series = read_series(args.out / SERIES_FILE)
    except ValueError as error:
        print(f"error: {error}")
        return 2
    if not (args.out / COUNTS_FILE).exists():
        print(f"error: {args.out / COUNTS_FILE} is missing; run `extract` first")
        return 2
    symbols = read_symbol_file(args.symbols_file)
    bars = load_bars(args.root, symbols, "development")
    resolve_sessions(args.calendar_root, args.root, bars)  # calendar identity check
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    score = issuance_matrix(series, bars.symbols, bars.dates)
    issuance_pct = _rank_rows(score)
    momentum = momentum_percentile(bars)
    combined = combined_score(issuance_pct, momentum)
    plausible = _rank_rows(np.where((score >= -4.0) & (score <= 0.8), score, np.nan))
    counters = {
        "calendar_root": str(args.calendar_root),
        "no_series": sorted(set(bars.symbols) - set(series)),
        "ranked_issuance": _ranked_per_year(issuance_pct, bars.dates),
        "ranked_issuance_momentum": _ranked_per_year(combined, bars.dates),
        "implausible_score_cells": int(((score < -4.0) | (score > 0.8)).sum()),
        "ranked_momentum": _ranked_per_year(momentum, bars.dates),
    }
    for name, config in plan:
        if wanted and name not in wanted:
            continue
        rule = config["rule"]
        if rule == "holding":
            picks = always(bars, {})
        elif rule == "momentum":
            picks = top_picks(momentum, config["top"])
        else:
            chosen = {
                "issuance": issuance_pct,
                "issuance+momentum": combined,
                "issuance-plausible": plausible,
            }[rule]
            picks = top_picks(chosen, config["top"])
        folds, daily, dates = evaluate_variant(bars, spreads, picks, hold=config["hold"])
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=config["hold"], per_fold_3x=False
        )
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} passed={summary['passed']}"
        )
    write_json_atomic(args.out / "counters.json", counters, indent=2, sort_keys=True)
    return 0


# summarize -------------------------------------------------------------------------------


def _table(result: dict) -> str:
    """Plain-text table of the scored variants."""
    head = (
        f"{'name':<30}{'trades':>8}{'net bp':>9}{'excess bp':>11}{'ci low':>9}{'ci high':>9}"
        f"{'sharpe':>8}{'3x bp':>9}{'DSR':>7} pass"
    )
    lines = [head]
    for s in result["variants"].values():
        lines.append(
            f"{s['name']:<30}{s['trades']:>8}{s['net_bp']:>+9.1f}{s['excess_bp']:>+11.1f}"
            f"{s['ci_low'] * 1e4:>+9.1f}{s['ci_high'] * 1e4:>+9.1f}{s['mean_sharpe']:>8.2f}"
            f"{s['net_bp_3x']:>+9.1f}{s['deflated_sharpe']:>7.2f} "
            f"{'candidate' if s['candidate'] else 'pass' if s['passed'] else 'fail'}"
        )
    return "\n".join(lines)


def summarize(args: argparse.Namespace) -> int:
    """Score the variants (controls are not trials) and print the table and controls.

    `--record LEDGER` appends the ledger rows; by procedure only the controller uses it,
    exactly once.
    """
    result = wave2_summarize(
        args.out,
        method="issuance",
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
    """Argument parser with one subcommand per step."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    artifacts = Path("artifacts/sprint-d")

    extract_cmd = sub.add_parser("extract")
    extract_cmd.set_defaults(handler=extract)
    extract_cmd.add_argument("--earnings-root", type=Path, default=Path("data/earnings"))
    extract_cmd.add_argument("--name", default="edgar-8k-broad")
    extract_cmd.add_argument("--root", type=Path, default=Path("data/ml-broad"))
    extract_cmd.add_argument("--symbols-file", type=Path, required=True)
    extract_cmd.add_argument("--out", type=Path, default=artifacts)

    run_cmd = sub.add_parser("run")
    run_cmd.set_defaults(handler=run)
    run_cmd.add_argument("--root", type=Path, default=Path("data/ml-broad"))
    run_cmd.add_argument("--symbols-file", type=Path, required=True)
    run_cmd.add_argument("--calendar-root", type=Path, default=Path("data/ml"))
    run_cmd.add_argument("--half-spread-default", type=float, default=5.0)
    run_cmd.add_argument("--out", type=Path, default=artifacts)
    run_cmd.add_argument("--variants", nargs="+", help="score only these variant names")

    summ = sub.add_parser("summarize")
    summ.set_defaults(handler=summarize)
    summ.add_argument("--out", type=Path, default=artifacts)
    summ.add_argument("--expected", type=int, default=5)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file")
    return parser


def main(argv=None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
