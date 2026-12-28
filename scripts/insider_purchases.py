"""Insider open-market purchases: data, counts and evaluation commands.

Implements docs/specs/2026-12-28-insider-purchases-preregistration.md.

* `download`: SEC Form 3/4/5 data-set zips and `events.parquet` / `trades.parquet`
  (issuer CIKs from the symbols file via EDGAR's company_tickers.json). The symbol -> CIK
  map is saved as `issuers.json` beside them; `counts` and `run` use that file as the
  issuer map. When two universe symbols share a CIK (GOOG/GOOGL, NWS/NWSA, FOX/FOXA) the CIK maps
  to the symbol that appears FIRST in the symbols file.
* `fetch-form4`: Form 4 acceptance times for the universe (cache
  `data/earnings/edgar-form4-broad.parquet`).
* `counts`: events per year, issuers, routine/opportunistic counts, purchase-value
  quantiles and the missing-acceptance share with the 1% STOP verdict. Never loads
  prices or the calendar; writes `counts.json` with the sha256 of its inputs (events,
  Form 4 cache, issuers.json and the symbols file). The Form 4 cache starts at
  `FIRST_FILING`, so earlier filings are rule-B history only: they are reported
  separately (`history_filings_before_first_filing`) and are neither in the denominator,
  nor counted as missing, nor in the `routine` owner counts (those cover in-window
  filings only).
* `run`: 8 pre-registered variants (rules A, B, C-value, C-cluster x holds 21, 63) plus
  two controls (any Form 4, sales) on development bars; refuses unless `counts.json`
  says OK for the same inputs (hashes recomputed) and drops pre-`FIRST_FILING` filings.
* `summarize`: scores the variants with `hft.ml.wave2` (controls are not trials).

    .venv/bin/python scripts/insider_purchases.py download \
        --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/insider_purchases.py fetch-form4 \
        --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/insider_purchases.py counts --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/insider_purchases.py run --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/insider_purchases.py summarize --out artifacts/insider
"""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ml.earnings import (
    FIRST_FILING,
    TICKERS_URL,
    EdgarClient,
    acceptance_by_accession,
    cik_map,
    download_filings,
    lookup_cik,
    read_filings,
)
from hft.ml.earnings_broad import evaluate_variant, resolve_sessions
from hft.ml.insider import QUARTERS, build_events, download_insider_zips
from hft.ml.insider_rules import (
    Event,
    control_any4,
    control_sales,
    events_with_timing,
    picks_matrix,
    routine_counts,
    rule_a,
    rule_b,
    rule_c_cluster,
    rule_c_value,
)
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import controls_table, wave2_summarize, write_json_atomic, write_variant

FORM4_FILE = "edgar-form4-broad.parquet"
ISSUERS_FILE = "issuers.json"
MAX_MISSING_SHARE = 0.01  # more filings than this without an acceptance time stops the run
RULES = ("A", "B", "C-value", "C-cluster")
HOLDS = (21, 63)
CONTROL_HOLD = 21
QUANTILES = (10, 25, 50, 75, 90)


def _client() -> EdgarClient:
    """EDGAR client; the user agent comes from the environment and is never printed."""
    return EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))


def _symbol_ciks(client, symbols) -> dict[str, int]:
    """CIK of every symbol EDGAR's company_tickers.json maps (unmapped ones are omitted)."""
    mapping = cik_map(client.get(TICKERS_URL))
    found = {s: lookup_cik(mapping, s) for s in symbols}
    return {s: c for s, c in found.items() if c is not None}


def download(args: argparse.Namespace, client: EdgarClient | None = None) -> int:
    """Download the quarterly zips (idempotent) and build the events and trades tables."""
    symbols = read_symbol_file(args.symbols_file)
    client = client or _client()
    ciks = _symbol_ciks(client, symbols)
    write_json_atomic(args.insider_root / ISSUERS_FILE, ciks, indent=2, sort_keys=True)
    download_insider_zips(args.insider_root, client, quarters=QUARTERS)
    events = build_events(args.insider_root, set(ciks.values()))
    print(f"{len(ciks)} of {len(symbols)} symbols mapped, {events.num_rows} events")
    return 0


def fetch_form4(args: argparse.Namespace, client: EdgarClient | None = None) -> int:
    """Fetch Form 4 acceptance times for the symbols into the Form 4 cache."""
    symbols = read_symbol_file(args.symbols_file)
    client = client or _client()
    download_filings(symbols, args.earnings_root, client, file_name=FORM4_FILE, forms=("4",))
    print(f"{len(symbols)} symbols fetched")
    return 0


# Shared loaders ----------------------------------------------------------------------------


def _load_tables(insider_root: Path):
    """`(events, trades)` parquet tables written by `download`."""
    return pq.read_table(insider_root / "events.parquet"), pq.read_table(
        insider_root / "trades.parquet"
    )


def _issuer_map(insider_root: Path, symbols: list[str]) -> dict[int, str] | None:
    """CIK -> symbol from `issuers.json`, restricted to `symbols`; None if the file is missing.

    A CIK shared by two symbols maps to the one that appears first in `symbols`.
    """
    path = insider_root / ISSUERS_FILE
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    result: dict[int, str] = {}
    for symbol in symbols:
        if symbol in saved:
            result.setdefault(int(saved[symbol]), symbol)
    return result


def _acceptance(earnings_root: Path) -> dict[str, int]:
    """Accession -> acceptance ns from the cached Form 4 filings."""
    return acceptance_by_accession(read_filings(earnings_root, FORM4_FILE))


def _sha256(path: Path) -> str | None:
    """Streaming sha256 of a file, None when it does not exist."""
    if not path.exists():
        return None
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _inputs(args: argparse.Namespace) -> dict:
    """Paths and sha256 of the inputs the verdict depends on."""
    paths = {
        "events": args.insider_root / "events.parquet",
        "acceptance": args.earnings_root / FORM4_FILE,
        "issuers": args.insider_root / ISSUERS_FILE,
        "symbols": args.symbols_file,
    }
    return {k: {"path": str(p), "sha256": _sha256(p)} for k, p in paths.items()}


# counts ------------------------------------------------------------------------------------


def counts(args: argparse.Namespace) -> int:
    """Write `counts.json` (no prices, no calendar) and print the verdict."""
    cik_to_symbol = _issuer_map(args.insider_root, read_symbol_file(args.symbols_file))
    if cik_to_symbol is None:
        print(f"error: {args.insider_root / ISSUERS_FILE} missing; run `download` first")
        return 2
    events, trades = _load_tables(args.insider_root)
    acceptance = _acceptance(args.earnings_root)
    rows = [r for r in events.to_pylist() if r["has_purchase"]]
    mapped = [r for r in rows if int(r["issuer_cik"]) in cik_to_symbol]
    first = FIRST_FILING.isoformat()
    # The acceptance cache starts at FIRST_FILING: earlier filings are rule-B history only.
    in_window = [r for r in mapped if r["filing_date"] >= first]
    missing = sum(1 for r in in_window if r["accession"] not in acceptance)
    share = missing / len(in_window) if in_window else 0.0
    values = np.array([float(r["purchase_value"] or 0.0) for r in rows], float)
    quantiles = None
    if values.size:
        quantiles = {
            "min": float(values.min()),
            **{f"p{q}": float(np.percentile(values, q)) for q in QUANTILES},
            "max": float(values.max()),
        }
    # Day 1 is irrelevant to routine classification, so a placeholder stands in for it.
    typed = [
        Event(
            r["accession"],
            cik_to_symbol[int(r["issuer_cik"])],
            int(r["issuer_cik"]),
            int(acceptance.get(r["accession"], 0)),
            0,
            tuple(int(o) for o in r["owners"]),
            float(r["purchase_value"] or 0.0),
            r["filing_date"],
        )
        for r in in_window
    ]
    report = {
        "events_per_year": dict(sorted(Counter(r["filing_date"][:4] for r in rows).items())),
        "issuers": len({int(r["issuer_cik"]) for r in rows}),
        "routine": routine_counts(typed, trades),
        "purchase_value_quantiles": quantiles,
        "qualifying_after_issuer_map": len(in_window),
        "history_filings_before_first_filing": len(mapped) - len(in_window),
        "missing_acceptance": missing,
        "missing_acceptance_share": share,
        "inputs": _inputs(args),
        "verdict": "STOP" if share > MAX_MISSING_SHARE else "OK",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out / "counts.json", report, indent=2)
    print(f"events={len(rows)} missing_acceptance_share={share:.4f} verdict={report['verdict']}")
    return 0


# run ---------------------------------------------------------------------------------------


def _variant_name(rule: str, hold: int) -> str:
    """`insider-A-h21`, `insider-C-cluster-h63`."""
    return f"insider-{rule}-h{hold}"


def _select(rule: str, events, trades):
    """The rule's event list; C filters run on the A set, B uses the trade history."""
    if rule == "A":
        return rule_a(events)
    if rule == "B":
        return rule_b(events, trades)
    if rule == "C-value":
        return rule_c_value(rule_a(events))
    return rule_c_cluster(rule_a(events))


def run(args: argparse.Namespace) -> int:
    """Score the 8 variants and 2 controls on development bars; write `counters.json`."""
    path = args.out / "counts.json"
    if not path.exists():
        print(f"error: {path} missing; run `counts` first")
        return 2
    recorded = json.loads(path.read_text())
    if recorded.get("verdict") != "OK":
        print("error: counts verdict is not OK (missing acceptance times); fix before running")
        return 2
    if recorded.get("inputs") != _inputs(args) or _inputs(args)["acceptance"]["sha256"] is None:
        print("error: counts.json was made from different (or missing) inputs; rerun `counts`")
        return 2
    symbols = read_symbol_file(args.symbols_file)
    cik_to_symbol = _issuer_map(args.insider_root, symbols)
    if cik_to_symbol is None:
        print(f"error: {args.insider_root / ISSUERS_FILE} missing; run `download` first")
        return 2
    events, trades = _load_tables(args.insider_root)
    acceptance = _acceptance(args.earnings_root)
    total = events.num_rows
    events = events.filter(pc.greater_equal(events.column("filing_date"), FIRST_FILING.isoformat()))
    bars = load_bars(args.root, symbols, "development")
    sessions = resolve_sessions(args.calendar_root, args.root, bars)
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    n = len(sessions.dates)
    counters: dict = {
        "events": {},
        "any4": {},
        "sales": {},
        "calendar_root": str(args.calendar_root),
        "filings_before_first_filing_excluded": total - events.num_rows,
    }

    def score(name, config, picked):
        picks = picks_matrix(picked, bars.symbols, n)
        folds, daily, dates = evaluate_variant(bars, spreads, picks, hold=config["hold"])
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=config["hold"], per_fold_3x=False
        )
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} passed={summary['passed']}"
        )

    timed = events_with_timing(
        events, acceptance, cik_to_symbol, sessions, counters=counters["events"]
    )
    for rule in RULES:
        picked = _select(rule, timed, trades)
        for hold in HOLDS:
            config = {"method": "insider", "rule": rule, "hold": hold, "universe": "broad"}
            score(_variant_name(rule, hold), config, picked)
    controls = {
        "any4": control_any4(
            events, acceptance, cik_to_symbol, sessions, counters=counters["any4"]
        ),
        "sales": control_sales(
            events, acceptance, cik_to_symbol, sessions, counters=counters["sales"]
        ),
    }
    for rule, picked in controls.items():
        config = {
            "method": "insider",
            "control": True,
            "rule": rule,
            "hold": CONTROL_HOLD,
            "universe": "broad",
        }
        score(f"insider-control-{rule}-h{CONTROL_HOLD}", config, picked)
    write_json_atomic(args.out / "counters.json", counters, indent=2, sort_keys=True)
    return 0


# summarize ---------------------------------------------------------------------------------


def _table(result: dict) -> str:
    """Plain-text table of the scored variants."""
    head = f"{'name':<26}{'trades':>8}{'net bp':>9}{'excess bp':>11}{'3x bp':>9}{'DSR':>7} pass"
    lines = [head]
    for s in result["variants"].values():
        lines.append(
            f"{s['name']:<26}{s['trades']:>8}{s['net_bp']:>+9.1f}{s['excess_bp']:>+11.1f}"
            f"{s['net_bp_3x']:>+9.1f}{s['deflated_sharpe']:>7.2f} "
            f"{'candidate' if s['candidate'] else 'pass' if s['passed'] else 'fail'}"
        )
    return "\n".join(lines)


def summarize(args: argparse.Namespace) -> int:
    """Score the variants (controls are not trials) and print table and controls."""
    result = wave2_summarize(
        args.out,
        method="insider",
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
    artifacts = Path("artifacts/insider")

    def command(name, handler, *, symbols=True, insider=False, earnings=False):
        c = sub.add_parser(name)
        c.set_defaults(handler=handler)
        if symbols:
            c.add_argument("--symbols-file", type=Path, required=True)
        if insider:
            c.add_argument("--insider-root", type=Path, default=Path("data/insider"))
        if earnings:
            c.add_argument("--earnings-root", type=Path, default=Path("data/earnings"))
        return c

    command("download", download, insider=True)
    command("fetch-form4", fetch_form4, earnings=True)
    counts_cmd = command("counts", counts, insider=True, earnings=True)
    counts_cmd.add_argument("--out", type=Path, default=artifacts)
    run_cmd = command("run", run, insider=True, earnings=True)
    run_cmd.add_argument("--root", type=Path, default=Path("data/ml-broad"))
    run_cmd.add_argument("--calendar-root", type=Path, default=Path("data/ml"))
    run_cmd.add_argument("--half-spread-default", type=float, default=5.0)
    run_cmd.add_argument("--out", type=Path, default=artifacts)
    summ = command("summarize", summarize, symbols=False)
    summ.add_argument("--out", type=Path, default=artifacts)
    summ.add_argument("--expected", type=int, default=8)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file")
    return parser


def main(argv=None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
