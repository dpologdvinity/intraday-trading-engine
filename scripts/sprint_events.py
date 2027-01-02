"""Idea sprint family B: filing-event rules from cached EDGAR filings.

Implements docs/specs/2026-12-31-idea-sprint-preregistration.md, section "Family B".

* `fetch-items`: every 8-K (with its item codes) and every 10-Q (with its period of report)
  of the universe into the new cache `data/earnings/edgar-8k-items-broad.parquet`; existing
  caches are never touched.
* `fetch-docs`: primary documents of the first 3,000 Item 8.01/7.01 8-K candidates (by
  acceptance order, development window only) into `data/earnings/docs-8k/`, at 5 req/s;
  resumable.
* `counts`: events per year and rule, names covered, repurchase candidates/fetched/matched,
  written to `counts.json` with input hashes. Never loads prices; `run` refuses without it.
* `run`: the 5 pre-registered variants and 2 controls on development bars.
* `summarize`: scores the variants with `hft.ml.wave2` (controls are not trials); pass
  `--record <ledger>` only from the controller.

    .venv/bin/python scripts/sprint_events.py fetch-items --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_events.py fetch-docs
    .venv/bin/python scripts/sprint_events.py counts --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_events.py run --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_events.py summarize
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ml.earnings import EdgarClient, EdgarError, download_filings, read_filings, read_manifest
from hft.ml.earnings_broad import DAY_NS, DEV_END, control_picks, evaluate_variant, resolve_sessions
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.sprint_events import (
    DOC_CAP,
    EAP_VARIANTS,
    calendar_sessions,
    day1_picks,
    doc_path,
    doc_url,
    eap_picks,
    eight_ks,
    filings_from_table,
    item_events,
    lag_events,
    mentions_repurchase,
    predicted_session,
    read_doc,
    repurchase_candidates,
    repurchase_events,
    strip_markup,
)
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import wave2_summarize, write_json_atomic, write_variant

METHOD = "sprint_events"
ITEMS_FILE = "edgar-8k-items-broad.parquet"
BASE_FILE = "edgar-8k-broad.parquet"
DOCS_DIR = "docs-8k"
HOLD_DAY1 = 21
DEV_END_NS = int(datetime.fromisoformat(DEV_END).replace(tzinfo=UTC).timestamp()) * 10**9 + DAY_NS
EXPECTED = 5
MAX_SKIPPED_SHARE = 0.25


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _docs_dir(args) -> Path:
    return args.earnings_root / DOCS_DIR


def variant_plan() -> list[tuple[str, dict]]:
    """The 5 pre-registered variants (name, config), in a fixed order."""
    base = {"method": METHOD, "universe": "broad"}
    plan = [
        (f"sprint-b-eap-w{w}-h{h}", {**base, "rule": "eap", "window": w, "hold": h})
        for w, h in EAP_VARIANTS
    ]
    plan += [
        (f"sprint-b-{name}-h{HOLD_DAY1}", {**base, "rule": rule, "hold": HOLD_DAY1})
        for name, rule in (
            ("filing-lag", "filing_lag"),
            ("item-8-01", "item_8_01"),
            ("repurchase", "repurchase"),
        )
    ]
    return plan


# fetch ----------------------------------------------------------------------------------


def fetch_items(args, client: EdgarClient | None = None) -> int:
    """Download (once) every 8-K and 10-Q of the symbols into the items cache."""
    symbols = read_symbol_file(args.symbols_file)
    client = client or EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
    download_filings(symbols, args.earnings_root, client, file_name=ITEMS_FILE, detail=True)
    skipped = read_manifest(args.earnings_root, ITEMS_FILE)["skipped"]
    print(f"{len(symbols)} symbols, {len(skipped)} skipped")
    return 1 if len(skipped) > MAX_SKIPPED_SHARE * len(symbols) else 0


def fetch_docs(args, client: EdgarClient | None = None) -> int:
    """Fetch (resumably) the documents of the first `DOC_CAP` candidates; stop at the wall cap."""
    filings = filings_from_table(read_filings(args.earnings_root, ITEMS_FILE, detail=True))
    candidates, total = repurchase_candidates(filings, until_ns=DEV_END_NS, cap=DOC_CAP)
    client = client or EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
    folder = _docs_dir(args)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    done = failed = 0
    for n, f in enumerate(candidates, 1):
        path = doc_path(folder, f.accession)
        marker = path.with_suffix(".missing")
        if path.exists() or marker.exists():
            continue
        if time.monotonic() - started > args.max_seconds:
            print(f"wall cap reached after {n - 1} of {len(candidates)} candidates")
            break
        try:
            text = client.get_text(doc_url(f))
        except EdgarError as error:
            marker.write_text(str(error)[:200])
            failed += 1
            continue
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(gzip.compress(text.encode("utf-8")))
        tmp.replace(path)
        done += 1
        if done % 250 == 0:
            print(f"{done} fetched, {failed} missing ({n}/{len(candidates)})", flush=True)
    print(f"candidates {len(candidates)} of {total} qualifying; fetched {done}, missing {failed}")
    return 0


# counts ---------------------------------------------------------------------------------


def _inputs(args) -> dict:
    return {
        "items_cache_sha256": _sha(args.earnings_root / ITEMS_FILE),
        "base_cache_sha256": _sha(args.earnings_root / BASE_FILE),
        "symbols_sha256": _sha(args.symbols_file),
    }


def _by_year(rows) -> dict[str, int]:
    years = Counter(str(f.filing_date)[:4] for f in rows)
    return dict(sorted(years.items()))


def counts(args) -> int:
    """Write `counts.json`: events per year and rule, names, document coverage. No prices."""
    items = filings_from_table(read_filings(args.earnings_root, ITEMS_FILE, detail=True))
    base = filings_from_table(read_filings(args.earnings_root, BASE_FILE))
    sessions = calendar_sessions(args.calendar_root, DEV_END)
    docs = _docs_dir(args)
    candidates, qualifying = repurchase_candidates(items, until_ns=DEV_END_NS)
    fetched = sum(1 for f in candidates if doc_path(docs, f.accession).exists())
    missing = sum(
        1 for f in candidates if doc_path(docs, f.accession).with_suffix(".missing").exists()
    )
    matched = [
        f
        for f in candidates
        if (t := read_doc(docs, f.accession)) is not None and mentions_repurchase(strip_markup(t))
    ]
    eap_rows = [
        f for f in eight_ks(base) if predicted_session(f.acceptance_ns, sessions) is not None
    ]
    eap_years = Counter(
        str(sessions.dates[predicted_session(f.acceptance_ns, sessions)])[:4] for f in eap_rows
    )
    rules = {
        "eap": {
            "events_with_predicted_session": len(eap_rows),
            "events_total": len(eight_ks(base)),
            "per_predicted_year": dict(sorted(eap_years.items())),
            "names": len({f.symbol for f in eap_rows}),
        },
        "filing_lag": _summary(lag_events(items)),
        "item_8_01": _summary(item_events(items)),
        "repurchase": _summary(matched),
        "control_all_8k": _summary(eight_ks(items)),
    }
    ten_q = [f for f in items if f.form == "10-Q"]
    rules["filing_lag"]["ten_q_total"] = len(ten_q)
    rules["filing_lag"]["with_report_date"] = sum(1 for f in ten_q if f.report_date)
    result = {
        "inputs": _inputs(args),
        "dev_end": DEV_END,
        "rules": rules,
        "repurchase_docs": {
            "qualifying_candidates_in_dev_window": qualifying,
            "cap": DOC_CAP,
            "candidates": len(candidates),
            "last_candidate_filing_date": candidates[-1].filing_date if candidates else None,
            "fetched": fetched,
            "missing": missing,
            "matched": len(matched),
            "complete": fetched + missing == len(candidates),
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out / "counts.json", result, indent=2, sort_keys=True)
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


def _summary(rows) -> dict:
    rows = list(rows)
    return {
        "events": len(rows),
        "per_filing_year": _by_year(rows),
        "names": len({f.symbol for f in rows}),
    }


# run ------------------------------------------------------------------------------------


def run(args) -> int:
    """Score the 5 variants and the controls on development bars; needs a matching counts.json."""
    path = args.out / "counts.json"
    if not path.exists():
        print(f"error: {path} missing; run `counts` first")
        return 2
    recorded = json.loads(path.read_text())
    inputs = _inputs(args)
    if recorded.get("inputs") != inputs or inputs["items_cache_sha256"] is None:
        print("error: counts.json was made from different (or missing) inputs; rerun `counts`")
        return 2
    if not recorded["repurchase_docs"]["complete"]:
        print("error: documents are not all fetched (or marked missing); run `fetch-docs`")
        return 2
    symbols = read_symbol_file(args.symbols_file)
    bars = load_bars(args.root, symbols, "development")
    sessions = resolve_sessions(args.calendar_root, args.root, bars)
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    items = filings_from_table(read_filings(args.earnings_root, ITEMS_FILE, detail=True))
    base_table = read_filings(args.earnings_root, BASE_FILE)
    base = filings_from_table(base_table)
    docs = _docs_dir(args)
    counters: dict = {"calendar_root": str(args.calendar_root)}

    def score(name, config, picks):
        folds, daily, dates = evaluate_variant(bars, spreads, picks, hold=config["hold"])
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=config["hold"], per_fold_3x=False
        )
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} passed={summary['passed']}"
        )

    for name, config in variant_plan():
        counters[name] = {}
        rule = config["rule"]
        if rule == "eap":
            picks = eap_picks(
                base, bars, sessions, window=config["window"], counters=counters[name]
            )
        else:
            selected = {
                "filing_lag": lambda: lag_events(items),
                "item_8_01": lambda: item_events(items),
                "repurchase": lambda: repurchase_events(items, docs, until_ns=DEV_END_NS),
            }[rule]()
            picks = day1_picks(selected, bars, sessions, counters[name])
        score(name, config, picks)
    controls = {"method": METHOD, "universe": "broad", "control": True, "hold": HOLD_DAY1}
    counters["control-all-8k"] = {}
    picks = day1_picks(eight_ks(items), bars, sessions, counters["control-all-8k"])
    score(f"sprint-b-control-all-8k-h{HOLD_DAY1}", {**controls, "rule": "all_8k"}, picks)
    counters["control-2-02"] = {}
    picks = control_picks(base_table, bars, sessions, counters["control-2-02"])
    score(f"sprint-b-control-2-02-h{HOLD_DAY1}", {**controls, "rule": "item_2_02"}, picks)
    write_json_atomic(args.out / "counters.json", counters, indent=2, sort_keys=True)
    return 0


# summarize ------------------------------------------------------------------------------


def summarize(args) -> int:
    """Score the variants (controls are not trials) and print the table, PBO and controls."""
    from hft.ml.wave2 import controls_table

    result = wave2_summarize(
        args.out,
        method=METHOD,
        expected=EXPECTED,
        ledger=args.record,
        record=args.record is not None,
        pbo_per_session=True,
    )
    head = f"{'name':<28}{'trades':>8}{'net bp':>9}{'excess bp':>11}{'3x bp':>9}{'DSR':>7} pass"
    print(head)
    for s in result["variants"].values():
        print(
            f"{s['name']:<28}{s['trades']:>8}{s['net_bp']:>+9.1f}{s['excess_bp']:>+11.1f}"
            f"{s['net_bp_3x']:>+9.1f}{s['deflated_sharpe']:>7.2f} "
            f"{'candidate' if s['candidate'] else 'pass' if s['passed'] else 'fail'}"
        )
    print(f"trials={result['trials']} pbo={result['pbo']} complete={result['complete']}")
    text = controls_table(result)
    if text:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with one subcommand per step."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    artifacts = Path("artifacts/sprint-b")

    def command(name, handler, *, symbols=True):
        c = sub.add_parser(name)
        c.set_defaults(handler=handler)
        c.add_argument("--earnings-root", type=Path, default=Path("data/earnings"))
        if symbols:
            c.add_argument("--symbols-file", type=Path, required=True)
        return c

    command("fetch-items", fetch_items)
    docs = command("fetch-docs", fetch_docs, symbols=False)
    docs.add_argument("--max-seconds", type=float, default=3600.0)
    for name, handler in (("counts", counts), ("run", run)):
        c = command(name, handler)
        c.add_argument("--calendar-root", type=Path, default=Path("data/ml"))
        c.add_argument("--out", type=Path, default=artifacts)
        if name == "run":
            c.add_argument("--root", type=Path, default=Path("data/ml-broad"))
            c.add_argument("--half-spread-default", type=float, default=5.0)
    summ = sub.add_parser("summarize")
    summ.set_defaults(handler=summarize)
    summ.add_argument("--out", type=Path, default=artifacts)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file")
    return parser


def main(argv=None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
