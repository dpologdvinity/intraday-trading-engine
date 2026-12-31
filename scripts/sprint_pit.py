"""Idea sprint 2, Family H: point-in-time S&P 500 universe and the two PIT re-tests.

Implements docs/specs/2026-12-31-idea-sprint-2-preregistration.md, Family H (issue #63).

* `fetch`: parse the cached Wikipedia pages (download them once when missing) into
  membership intervals and write `data/ml-broad/membership.json` with the parse counts.
* `coverage`: BEFORE any return is computed, the per-year coverage of historical members
  by `data/ml-broad`, the ticker-reuse suspects (zero-volume stretches masked with a
  20-session buffer; tickers with a traded close below $1 excluded entirely), the
  unverified "Date added" values and manual overrides, and the names whose
  bars predate their membership; writes `<out>/coverage.json`. Reads development bars
  (volumes, closes, adjustment factors) only; no returns.
* `run`: the 2 trials with the point-in-time mask (`picks & pit_mask`, holding benchmark
  restricted to members on each entry date): momentum 126/21 top 10 hold 21 and accruals
  top 25 hold 63; plus controls (not trials): the same two rules without the mask (same
  code path), and the same two ranked among members only (the mask applied before the
  ranking, so a row holds the full 10 / 25 names).
* `summarize`: `wave2_summarize` with method `pit`, expected 2, per-session PBO (with two
  trials a PBO is computable but not meaningful), then a masked-vs-unmasked table with
  every row's DSR at the same trial count. `--record LEDGER` appends the 2 ledger rows
  once; the controller does that, a run never does.

    .venv/bin/python scripts/sprint_pit.py fetch
    .venv/bin/python scripts/sprint_pit.py coverage --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_pit.py run --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_pit.py summarize --out artifacts/sprint-h
"""

import argparse
import json
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ideas.signals import momentum
from hft.ml.earnings_broad import evaluate_variant, resolve_sessions
from hft.ml.evaluate import deflated_sharpe
from hft.ml.fundamentals import FiscalYear, factor_matrix
from hft.ml.fundamentals_rank import factor_percentile, top_picks
from hft.ml.membership import (
    MIN_MEMBER_PRICE,
    build_intervals,
    coverage,
    dead_bar_mask,
    load_membership,
    member_mask,
    parse_changes,
    parse_constituents,
    pit_mask,
    save_membership,
    ticker_reuse_suspects,
    zero_volume_stretches,
)
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import controls_table, wave2_summarize, write_json_atomic, write_variant

METHOD = "pit"
EXPECTED = 2
YEARS = tuple(range(2016, 2023))
PREDATE_SESSIONS = 30  # bars starting this many sessions before membership are listed
CURRENT_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HISTORY_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
USER_AGENT = (
    "hft-research/1.0 (point-in-time S&P 500 membership study; contact kaitlynbassford@gmail.com)"
)
SOURCE = (
    "Wikipedia 'List of S&P 500 companies' (current constituents table: symbol, security, "
    "date added) and 'Historical components of the S&P 500' (changes table: effective date, "
    "added and removed tickers; formerly the 'Selected changes' section of the first page). "
    "Ticker-level, half-open [start, end) intervals; unknown starts set to 1957-03-04 and "
    "flagged assumed. The changes table is selective before about 2000."
)
# (rule name, hold) of the two pre-registered re-tests.
RULES = (("momentum-126-21-top10-h21", 21), ("accruals-top25-h63", 63))
MOMENTUM = {"lookback": 126, "skip": 21, "top": 10}
ACCRUALS_TOP = 25


# fetch -------------------------------------------------------------------------------


def _download(url: str, path: Path) -> None:
    """Fetch `url` once into `path` with a descriptive User-Agent."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        path.write_bytes(response.read())


def fetch(args: argparse.Namespace) -> int:
    """Parse the cached pages (downloading missing ones) and write membership.json."""
    current = args.root / f"wikipedia-sp500-{args.date}.html"
    history = args.root / f"wikipedia-sp500-history-{args.date}.html"
    for url, path in ((CURRENT_URL, current), (HISTORY_URL, history)):
        if not path.exists():
            _download(url, path)
    constituents = parse_constituents(current.read_text())
    changes, unparsed = parse_changes(history.read_text())
    intervals, counts = build_intervals(constituents, changes)
    counts["changes_unparsed_dates"] = unparsed
    counts["pages"] = [current.name, history.name]
    save_membership(
        args.root / "membership.json", intervals, fetched=args.date, source=SOURCE, counts=counts
    )
    for key, value in counts.items():
        print(f"{key}: {len(value) if isinstance(value, list) else value}")
    return 0


# coverage ----------------------------------------------------------------------------


def _symbols(args: argparse.Namespace) -> list[str]:
    """The broad universe's tickers that have a 1Day folder."""
    return [s for s in read_symbol_file(args.symbols_file) if (args.root / "1Day" / s).is_dir()]


def _predating(membership: dict, bars) -> dict[str, dict]:
    """Names whose first development bar is more than `PREDATE_SESSIONS` sessions before
    their first membership start in development years (those rows are masked, not
    excluded), with the counts of masked sessions."""
    mask = member_mask(membership, bars.symbols, bars.dates)
    has = np.isfinite(bars.opens)
    out = {}
    for col, symbol in enumerate(bars.symbols):
        rows = np.flatnonzero(has[:, col])
        if not rows.size:
            continue
        first_member = np.flatnonzero(mask[:, col])
        first = int(first_member[0]) if first_member.size else len(bars.dates)
        if first - int(rows[0]) > PREDATE_SESSIONS:
            out[symbol] = {
                "first_bar": str(bars.dates[rows[0]]),
                "member_from": str(bars.dates[first]) if first < len(bars.dates) else None,
                "masked_sessions": int((has[:, col] & ~mask[:, col]).sum()),
            }
    return out


def coverage_cmd(args: argparse.Namespace) -> int:
    """Write `<out>/coverage.json`: coverage per year, suspects, predating names."""
    raw = json.loads((args.root / "membership.json").read_text())
    membership = load_membership(args.root / "membership.json")
    symbols = _symbols(args)
    bars = load_bars(args.root, symbols, "development")
    suspects = ticker_reuse_suspects(bars)
    mask = member_mask(membership, bars.symbols, bars.dates)
    dead = dead_bar_mask(bars)
    in_sp = {}
    for col, symbol in enumerate(bars.symbols):
        if symbol in suspects:  # evidence inside membership: impossible for a member
            v = bars.volumes[:, col]
            member_rows = mask[:, col] & np.isfinite(v)
            in_sp[symbol] = int((member_rows & (v == 0)).sum())
    stretches = {
        symbol: [
            {"first": str(bars.dates[a]), "last": str(bars.dates[b]), "sessions": b - a + 1}
            for a, b in runs
        ]
        for symbol, runs in zero_volume_stretches(bars).items()
    }
    dead_members = {
        s: int((dead[:, c] & mask[:, c]).sum())
        for c, s in enumerate(bars.symbols)
        if dead[:, c].any()
    }
    excluded = sorted(s for s, i in suspects.items() if i["min_traded_close"] < MIN_MEMBER_PRICE)
    table = coverage(
        membership, YEARS, symbols, bars, skip=raw["counts"].get("open_not_current", [])
    )
    no_interval = [s for s in symbols if s not in membership]
    result = {
        "fetched": raw["fetched"],
        "parse_counts": raw["counts"],
        "coverage": table,
        "suspects": suspects,
        "suspect_zero_volume_member_sessions": in_sp,
        "zero_volume_stretches": stretches,
        "dead_member_sessions_masked": dead_members,
        "excluded": excluded,
        "date_added_unverified": raw["counts"].get("date_added_unverified", []),
        "overrides": raw["counts"].get("overrides", []),
        "no_membership_interval": no_interval,
        "predating_membership": _predating(membership, bars),
        "symbols": len(symbols),
    }
    write_json_atomic(args.out / "coverage.json", result, indent=2, sort_keys=True)
    print(f"{'year':<6}{'members':>9}{'in data':>9}{'with bars':>11}{'share':>8}")
    for year, row in table.items():
        print(
            f"{year:<6}{row['members']:>9}{row['in_data']:>9}{row['with_bars']:>11}"
            f"{row['share_with_bars']:>8.2f}"
        )
    print(f"ticker-reuse suspects: {', '.join(sorted(suspects)) or 'none'}")
    for symbol, info in suspects.items():
        print(f"  {symbol}: {'; '.join(info['reasons'])} (first bar {info['first_bar']})")
    print(f"excluded entirely (traded close below $1): {excluded}")
    print(f"member sessions masked as dead bars: {dead_members}")
    print(f"date added unverified: {result['date_added_unverified']}")
    print(f"overrides: {result['overrides']}")
    print(f"no membership interval: {no_interval}")
    print(f"bars predate membership (masked rows): {len(result['predating_membership'])} names")
    return 0


# run ---------------------------------------------------------------------------------


def variant_plan() -> list[tuple[str, dict, str]]:
    """`(name, config, mode)`: the 2 trials, then the 4 controls.

    Modes: `pit` (picks & mask, holding restricted to members), `none` (no mask) and
    `members` (ranked among members only, holding restricted to members).
    """
    plan = []
    for rule, _ in RULES:
        plan.append(
            (f"pit-{rule}", {"method": METHOD, "rule": rule, "universe": "broad-pit"}, "pit")
        )
    for rule, _ in RULES:
        config = {"method": METHOD, "rule": rule, "universe": "broad", "control": True}
        plan.append((f"control-unmasked-{rule}", config, "none"))
    for rule, _ in RULES:
        config = {
            "method": METHOD,
            "rule": rule,
            "universe": "broad-pit",
            "ranking": "members",
            "control": True,
        }
        plan.append((f"control-members-ranked-{rule}", config, "members"))
    return plan


def _picks(rule: str, bars, accruals: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    """(D, S) picks of `rule` under `mode` (see `variant_plan`)."""
    if rule.startswith("momentum"):
        if mode == "members":  # non-members have no open, so they are never eligible
            return momentum(bars._replace(opens=np.where(mask, bars.opens, np.nan)), MOMENTUM)
        picks = momentum(bars, MOMENTUM)
    else:
        if mode == "members":
            return top_picks(np.where(mask, accruals, np.nan), ACCRUALS_TOP)
        picks = top_picks(accruals, ACCRUALS_TOP)
    return picks & mask if mode == "pit" else picks


def run(args: argparse.Namespace) -> int:
    """Score the 2 trials and 4 controls on development bars; coverage must exist first."""
    cover = args.out / "coverage.json"
    if not cover.exists():
        print(f"error: {cover} is missing; run `coverage` first (coverage precedes returns)")
        return 2
    excluded = json.loads(cover.read_text())["excluded"]
    membership = load_membership(args.root / "membership.json")
    tables_path = args.fiscal_tables
    if not tables_path.exists():
        print(f"error: {tables_path} is missing; run scripts/fundamentals_factors.py extract")
        return 2
    raw = json.loads(tables_path.read_text())  # as fundamentals_factors.read_tables
    tables = {s: [FiscalYear(**row) for row in rows] for s, rows in raw.items()}
    bars = load_bars(args.root, _symbols(args), "development")
    resolve_sessions(args.calendar_root, args.root, bars)  # calendar identity check
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    mask = pit_mask(membership, bars, excluded, dead=dead_bar_mask(bars))
    accruals = factor_percentile(
        factor_matrix(tables, bars.symbols, bars.dates, "accruals"), "accruals"
    )
    holds = dict(RULES)
    print(f"{len(bars.symbols)} symbols, {len(bars.dates)} rows, excluded {excluded}")
    for name, config, mode in variant_plan():
        rule = config["rule"]
        picks = _picks(rule, bars, accruals, mask, mode)
        universe = None if mode == "none" else mask
        folds, daily, dates = evaluate_variant(
            bars, spreads, picks, hold=holds[rule], universe=universe
        )
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=holds[rule], per_fold_3x=False
        )
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} passed={summary['passed']}",
            flush=True,
        )
    return 0


# summarize ---------------------------------------------------------------------------


def comparison(out: Path, trials: int) -> list[dict]:
    """Every variant (trials and controls) with its DSR at `trials`, in plan order."""
    by_name = {}
    for path in sorted(Path(out).iterdir()):
        if (path / "summary.json").exists() and (path / "config.json").exists():
            config = json.loads((path / "config.json").read_text())
            if config.get("method") == METHOD:
                by_name[json.loads((path / "summary.json").read_text())["name"]] = path
    rows = []
    for name, config, mode in variant_plan():
        if name not in by_name:
            continue
        s = json.loads((by_name[name] / "summary.json").read_text())
        rows.append(
            {
                "name": name,
                "mode": mode,
                "trial": not config.get("control", False),
                "trades": s["trades"],
                "net_bp": s["net_bp"],
                "excess_bp": s["excess_bp"],
                "ci_low_bp": s["ci_low"] * 1e4,
                "ci_high_bp": s["ci_high"] * 1e4,
                "net_bp_3x": s["net_bp_3x"],
                "sharpe": s["mean_sharpe"],
                "dsr": deflated_sharpe(s["mean_sharpe"], trials, s["days"]),
                "passed": s["passed"],
            }
        )
    return rows


def _table(rows: list[dict]) -> str:
    """Plain-text comparison table."""
    head = (
        f"{'name':<50}{'trades':>8}{'net bp':>9}{'excess':>9}{'CI low':>9}{'CI high':>9}"
        f"{'3x bp':>8}{'Sharpe':>8}{'DSR':>6} pass"
    )
    lines = [head]
    for r in rows:
        lines.append(
            f"{r['name']:<50}{r['trades']:>8}{r['net_bp']:>+9.1f}{r['excess_bp']:>+9.1f}"
            f"{r['ci_low_bp']:>+9.1f}{r['ci_high_bp']:>+9.1f}{r['net_bp_3x']:>+8.1f}"
            f"{r['sharpe']:>8.2f}{r['dsr']:>6.2f} {'pass' if r['passed'] else 'fail'}"
        )
    return "\n".join(lines)


def summarize(args: argparse.Namespace) -> int:
    """Score the 2 trials (controls are not trials), print both tables and write
    `<out>/comparison.json`."""
    result = wave2_summarize(
        args.out,
        method=METHOD,
        expected=args.expected,
        ledger=args.record,
        record=args.record is not None,
        pbo_per_session=True,
    )
    rows = comparison(args.out, args.dsr_trials or result["trials"])
    write_json_atomic(
        args.out / "comparison.json",
        {
            "trials": result["trials"],
            "dsr_trials": args.dsr_trials or result["trials"],
            "pbo": result["pbo"],
            "rows": rows,
        },
        indent=2,
    )
    print(_table(rows))
    print(
        f"trials={result['trials']} pbo={result['pbo']} complete={result['complete']} "
        "(PBO over 2 trials is not meaningful)"
    )
    text = controls_table(result)
    if text:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with `fetch`, `coverage`, `run` and `summarize`."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    out = Path("artifacts/sprint-h")
    root = Path("data/ml-broad")

    fetch_cmd = sub.add_parser("fetch")
    fetch_cmd.set_defaults(handler=fetch)
    fetch_cmd.add_argument("--root", type=Path, default=root)
    fetch_cmd.add_argument(
        "--date", default=datetime.now(UTC).date().isoformat(), help="fetch date"
    )

    cov = sub.add_parser("coverage")
    cov.set_defaults(handler=coverage_cmd)
    cov.add_argument("--symbols-file", type=Path, required=True)
    cov.add_argument("--root", type=Path, default=root)
    cov.add_argument("--out", type=Path, default=out)

    run_cmd = sub.add_parser("run")
    run_cmd.set_defaults(handler=run)
    run_cmd.add_argument("--symbols-file", type=Path, required=True)
    run_cmd.add_argument("--root", type=Path, default=root)
    run_cmd.add_argument("--calendar-root", type=Path, default=Path("data/ml"))
    run_cmd.add_argument(
        "--fiscal-tables", type=Path, default=Path("artifacts/fundamentals/fiscal-tables.json")
    )
    run_cmd.add_argument("--half-spread-default", type=float, default=5.0)
    run_cmd.add_argument("--out", type=Path, default=out)

    summ = sub.add_parser("summarize")
    summ.set_defaults(handler=summarize)
    summ.add_argument("--out", type=Path, default=out)
    summ.add_argument("--expected", type=int, default=EXPECTED)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file")
    summ.add_argument(
        "--dsr-trials",
        type=int,
        help="trial count for the comparison table's DSR (e.g. the recorded rows' count)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
