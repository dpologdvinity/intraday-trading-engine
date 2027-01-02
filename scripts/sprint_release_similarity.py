"""Idea sprint 2, family E: earnings press-release similarity ("lazy prices").

Implements docs/specs/2026-12-31-idea-sprint-2-preregistration.md, section "Family E".

* `fetch-docs`: primary documents of the first 14,000 Item 2.02 8-K candidates (acceptance
  order, accepted 2015-06-01 .. 2022-12-31) into `data/earnings/docs-2-02/` at 5 req/s;
  resumable; a `.missing` marker only for HTTP 404/403, any other error propagates.
* `counts`: candidates, fetched, missing, scored releases, per-year counts, the cap and the
  last acceptance covered, written to `counts.json` with input hashes. Never loads prices;
  `run` refuses without it.
* `run`: the 4 pre-registered variants and 2 controls on development bars.
* `summarize`: scores the variants with `hft.ml.wave2` (controls are not trials); pass
  `--record <ledger>` only from the controller.

    .venv/bin/python scripts/sprint_release_similarity.py fetch-docs
    .venv/bin/python scripts/sprint_release_similarity.py counts
    .venv/bin/python scripts/sprint_release_similarity.py run --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sprint_release_similarity.py summarize
"""

import argparse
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
from hft.ml.earnings import EdgarClient, read_filings
from hft.ml.earnings_broad import DAY_NS, DEV_END, evaluate_variant, resolve_sessions
from hft.ml.release_similarity import (
    CANDIDATE_START,
    DOC_CAP,
    day1_matrix,
    fetch_one,
    release_candidates,
    releases,
    score_releases,
    trailing_selection,
)
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.sprint_events import doc_path, filings_from_table
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import controls_table, wave2_summarize, write_json_atomic, write_variant

METHOD = "release_sim"
ITEMS_FILE = "edgar-8k-items-broad.parquet"
DOCS_DIR = "docs-2-02"
PCTS = (0.25, 0.50)
HOLDS = (21, 63)
CONTROL_HOLD = 21
EXPECTED = 4
DEV_END_NS = int(datetime.fromisoformat(DEV_END).replace(tzinfo=UTC).timestamp()) * 10**9 + DAY_NS
START_NS = int(datetime.fromisoformat(CANDIDATE_START).replace(tzinfo=UTC).timestamp()) * 10**9


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def variant_plan() -> list[tuple[str, dict]]:
    """The 4 pre-registered variants (name, config), in a fixed order."""
    base = {"method": METHOD, "universe": "broad"}
    return [
        (
            f"sim-top{round(p * 100)}pct-h{h}",
            {**base, "rule": f"top{round(p * 100)}pct", "pct": p, "hold": h},
        )
        for h in HOLDS
        for p in PCTS
    ]


def _inputs(args) -> dict:
    return {
        "items_cache_sha256": _sha(args.earnings_root / ITEMS_FILE),
        "symbols_sha256": _sha(args.symbols_file),
        "docs_cap": DOC_CAP,
    }


def _load(args):
    filings = filings_from_table(read_filings(args.earnings_root, ITEMS_FILE, detail=True))
    candidates, qualifying = release_candidates(
        filings, until_ns=DEV_END_NS, start_ns=START_NS, cap=DOC_CAP
    )
    return filings, candidates, qualifying


# fetch ----------------------------------------------------------------------------------


def fetch_docs(args, client: EdgarClient | None = None) -> int:
    """Fetch (resumably) the candidates' documents; stop at the wall cap."""
    _, candidates, total = _load(args)
    client = client or EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
    folder = args.earnings_root / DOCS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    tally: Counter = Counter()
    for n, f in enumerate(candidates, 1):
        path = doc_path(folder, f.accession)
        if path.exists() or path.with_suffix(".missing").exists():
            continue
        if time.monotonic() - started > args.max_seconds:
            print(f"wall cap reached after {n - 1} of {len(candidates)} candidates")
            break
        tally[fetch_one(client, folder, f)] += 1
        if tally["fetched"] % 250 == 0 and tally["fetched"]:
            print(f"{dict(tally)} ({n}/{len(candidates)})", flush=True)
    print(f"candidates {len(candidates)} of {total} qualifying; {dict(tally)}")
    return 0


# counts ---------------------------------------------------------------------------------


def _scored(args):
    """(counters, rows, scored) of the capped candidates' releases."""
    filings, candidates, qualifying = _load(args)
    covered = {f.accession for f in candidates}
    rows = releases(filings, covered)
    counters: dict = {}
    scored = score_releases(rows, args.earnings_root / DOCS_DIR, counters)
    return counters, candidates, qualifying, rows, scored


def _by_year(items) -> dict[str, int]:
    return dict(sorted(Counter(str(x)[:4] for x in items).items()))


def counts(args) -> int:
    """Write `counts.json`: candidates, fetched, missing, scored, per-year counts. No prices."""
    counters, candidates, qualifying, rows, scored = _scored(args)
    docs = args.earnings_root / DOCS_DIR
    fetched = sum(1 for f in candidates if doc_path(docs, f.accession).exists())
    missing = sum(
        1 for f in candidates if doc_path(docs, f.accession).with_suffix(".missing").exists()
    )
    by_acc = {f.accession: f for f in rows}
    last = candidates[-1] if candidates else None
    result = {
        "inputs": _inputs(args),
        "candidate_window": [CANDIDATE_START, DEV_END],
        "cache_first_filing_date": min((f.filing_date for f in rows), default=None),
        "qualifying_candidates": qualifying,
        "cap": DOC_CAP,
        "candidates": len(candidates),
        "cap_binding": qualifying > DOC_CAP,
        "last_acceptance_covered": (
            datetime.fromtimestamp(last.acceptance_ns / 1e9, UTC).isoformat() if last else None
        ),
        "last_candidate_filing_date": last.filing_date if last else None,
        "fetched": fetched,
        "missing": missing,
        "complete": fetched + missing == len(candidates),
        "releases": len(rows),
        "scored": len(scored),
        "unscored_reasons": dict(sorted(counters.items())),
        "candidates_per_filing_year": _by_year(f.filing_date for f in candidates),
        "scored_per_filing_year": _by_year(by_acc[s.accession].filing_date for s in scored),
        "scored_names": len({s.symbol for s in scored}),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out / "counts.json", result, indent=2, sort_keys=True)
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


# run ------------------------------------------------------------------------------------


def run(args) -> int:
    """Score the 4 variants and the controls on development bars; needs a matching counts.json."""
    path = args.out / "counts.json"
    if not path.exists():
        print(f"error: {path} missing; run `counts` first")
        return 2
    recorded = json.loads(path.read_text())
    inputs = _inputs(args)
    if recorded.get("inputs") != inputs or inputs["items_cache_sha256"] is None:
        print("error: counts.json was made from different (or missing) inputs; rerun `counts`")
        return 2
    if not recorded["complete"]:
        print("error: documents are not all fetched (or marked missing); run `fetch-docs`")
        return 2
    symbols = read_symbol_file(args.symbols_file)
    bars = load_bars(args.root, symbols, "development")
    sessions = resolve_sessions(args.calendar_root, args.root, bars)
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    scored = _scored(args)[4]
    if len(scored) != recorded["scored"]:
        print("error: scored releases differ from counts.json; rerun `counts`")
        return 2
    counters: dict = {"calendar_root": str(args.calendar_root)}

    def score(name, config, selected):
        counters[name] = {}
        picks = day1_matrix(selected, bars, sessions, counters[name])
        folds, daily, dates = evaluate_variant(bars, spreads, picks, hold=config["hold"])
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=config["hold"], per_fold_3x=False
        )
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} passed={summary['passed']}"
        )

    for name, config in variant_plan():
        selected = trailing_selection(
            scored, sessions, pct=config["pct"], counters=counters.setdefault(f"sel-{name}", {})
        )
        score(name, config, selected)
    controls = {"method": METHOD, "universe": "broad", "control": True, "hold": CONTROL_HOLD}
    score(f"sim-control-all-h{CONTROL_HOLD}", {**controls, "rule": "all_scored"}, scored)
    changers = trailing_selection(
        scored, sessions, pct=0.25, side="bottom", counters=counters.setdefault("sel-changers", {})
    )
    score(f"sim-control-bottom25pct-h{CONTROL_HOLD}", {**controls, "rule": "bottom25pct"}, changers)
    write_json_atomic(args.out / "counters.json", counters, indent=2, sort_keys=True)
    return 0


# summarize ------------------------------------------------------------------------------


def summarize(args) -> int:
    """Score the variants (controls are not trials) and print the table, PBO and controls."""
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
    artifacts = Path("artifacts/sprint-e")

    def command(name, handler):
        c = sub.add_parser(name)
        c.set_defaults(handler=handler)
        c.add_argument("--earnings-root", type=Path, default=Path("data/earnings"))
        c.add_argument("--symbols-file", type=Path, default=Path("configs/sp500-2026-12-26.txt"))
        return c

    docs = command("fetch-docs", fetch_docs)
    docs.add_argument("--max-seconds", type=float, default=7200.0)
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
