"""Post-earnings drift on the broad universe: data and evaluation commands.

Implements docs/specs/2026-12-28-earnings-drift-broad-preregistration.md.

* `fetch`: EDGAR 8-K Item 2.02 filings for a symbol list, cached under a name.
* `counts`: events per filing year (prints counts only, never prices).
* `audit`: samples rule-B events and checks that each matched 8-K carries the 10-Q's
  diluted EPS; the verdict `rule_b_entry` ("8k" if fewer than 3 of the sample are
  unmatched, else "10q") is pre-set by the spec. Documents go under tmp/edgar-audit/.
* `reproduce`: rule A (threshold 0, hold 5) on the 60 ML stocks against experiment 22's
  +14.9 bp/trade; runs FIRST and never stops the experiment.
* `run`: the 10 pre-registered variants on development years plus controls
  (`control: true` configs, terciles); only development bars are ever loaded.
* `summarize`: scores the variants with `hft.ml.wave2` (controls are not trials).

Disclosure for the results doc: the audit's EPS match is stricter than the spec's text. A
value may not continue a longer number (1.23 does not match 11.23 or 1.234), so it can
count an event unmatched that a bare substring test would match.

    .venv/bin/python scripts/earnings_broad.py fetch --symbols-file configs/sp500-2026-12-26.txt \\
        --earnings-root data/earnings --name edgar-8k-broad --with-reports
    .venv/bin/python scripts/earnings_broad.py counts --name edgar-8k-broad
    .venv/bin/python scripts/earnings_broad.py audit --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/earnings_broad.py reproduce
    .venv/bin/python scripts/earnings_broad.py run --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/earnings_broad.py summarize --out artifacts/earnings-broad
"""

import argparse
import html
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ml.earnings import (
    EdgarClient,
    EdgarError,
    download_filings,
    earnings_8k,
    event_counts,
    read_filings,
    read_manifest,
)
from hft.ml.earnings_broad import (
    DAY_NS,
    DEV_END,
    announcement_returns,
    control_picks,
    evaluate_variant,
    load_sessions,
    rule_a_picks,
    rule_b_picks,
    tercile_report,
)
from hft.ml.earnings_sue import (
    SueEvent,
    quarter_facts,
    read_companyfacts,
    seasonal_differences,
    sue_events,
)
from hft.ml.hold21 import hold_matrices, holding_series
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import UNIVERSE, read_symbol_file
from hft.ml.wave2 import controls_table, wave2_summarize, write_json_atomic, write_variant

DOCS_ROOT = ROOT / "tmp"  # audit documents are only ever written under the repo's tmp/
MAX_SKIPPED_SHARE = 0.25  # more unmappable tickers than this fails the fetch
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}"
DOC_SUFFIXES = (".htm", ".html", ".txt")
DILUTED_WINDOW = 300  # characters either side of the word "diluted"
AUDIT_UNMATCHED_LIMIT = 3  # this many unmatched events in the sample selects 10-Q entry
AUDIT_Z_MIN = 1.0  # the lowest rule-B threshold: every event the rule could trade
REPRODUCE_TARGET_BP = 14.9  # experiment 22's development mean per trade
REPRODUCE_TOLERANCE_BP = 5.0
A_THRESHOLDS = (0.0, 0.02)
A_HOLDS = (5, 21, 42)
B_Z_MINS = (1.0, 2.0)
B_HOLDS = (21, 42)
CONTROL_HOLD = 21


def _file_name(name: str) -> str:
    return name if name.endswith(".parquet") else f"{name}.parquet"


def fetch(args: argparse.Namespace, client: EdgarClient | None = None) -> int:
    """Download (once) the filings of every symbol in the file; non-zero if >25% skipped."""
    symbols = read_symbol_file(args.symbols_file)
    client = client or EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
    file_name = _file_name(args.name)
    download_filings(
        symbols, args.earnings_root, client, file_name=file_name, with_reports=args.with_reports
    )
    manifest = read_manifest(args.earnings_root, file_name)
    skipped = manifest["skipped"]
    print(f"{len(symbols)} symbols, {len(skipped)} skipped")
    if len(skipped) > MAX_SKIPPED_SHARE * len(symbols):
        print(f"error: more than {MAX_SKIPPED_SHARE:.0%} of the symbols were skipped")
        return 1
    return 0


def counts(args: argparse.Namespace) -> int:
    """Print 8-K events per filing year and the number of names covered."""
    file_name = _file_name(args.name)
    table = read_filings(args.earnings_root, file_name)
    for year, count in event_counts(table).items():
        print(f"{year} {count}")
    names = len(set(earnings_8k(table).column("symbol").to_pylist()))
    print(f"names {names}")
    return 0


# Shared helpers --------------------------------------------------------------------------


def ml_stocks() -> list[str]:
    """The 60 tradable ML-universe stocks (experiment 22's universe)."""
    return [s.ticker for s in UNIVERSE if s.kind == "stock" and not s.trade_only]


def _symbol_ciks(filings) -> dict[str, list[int]]:
    """CIKs seen per symbol in the filings table, most frequent first."""
    seen: dict[str, Counter] = defaultdict(Counter)
    rows = filings.select(["symbol", "cik"]).to_pydict()
    for symbol, cik in zip(rows["symbol"], rows["cik"], strict=True):
        seen[symbol][cik] += 1
    return {s: [c for c, _ in n.most_common()] for s, n in seen.items()}


def load_sue(earnings_root: Path, filings, symbols) -> tuple[dict, dict]:
    """Per-symbol SUE events and the EPS behind each, from the cached companyfacts.

    Returns `(sue, eps)` where `sue[symbol]` is a list of `SueEvent` and
    `eps[(symbol, quarter_end, accession)]` the diluted EPS reported in that filing. The
    CIK is the symbol's most frequent one in the filings table that has a cached
    companyfacts file; symbols without one are skipped and counted on stdout.
    """
    ciks = _symbol_ciks(filings)
    sue: dict[str, list[SueEvent]] = {}
    eps: dict[tuple[str, str, str], float] = {}
    missing = 0
    for symbol in symbols:
        payload = None
        for cik in ciks.get(symbol, ()):
            try:
                payload = read_companyfacts(earnings_root, cik)
                break
            except FileNotFoundError:
                continue
        if payload is None:
            missing += 1
            continue
        facts = quarter_facts(payload)
        for fact in facts:
            eps[(symbol, fact.end, fact.accession)] = fact.val
        sue[symbol] = sue_events(seasonal_differences(facts))
    if missing:
        print(f"companyfacts missing for {missing} symbols")
    return sue, eps


def _eight_k_rows(filings) -> dict[str, list[tuple[int, str, int]]]:
    """Per symbol, sorted `(acceptance_ns, accession, cik)` of the Item 2.02 8-Ks."""
    t = earnings_8k(filings).to_pydict()
    rows: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    for symbol, acc, ns, cik in zip(
        t["symbol"], t["accession"], t["acceptance_ns"], t["cik"], strict=True
    ):
        rows[symbol].append((ns, acc, cik))
    for values in rows.values():
        values.sort()
    return rows


def _match_8k(rows, event: SueEvent):
    """First 8-K accepted after the quarter end and before the SUE filing + 1 day.

    The same window as `rule_b_picks(entry="8k")`; None when the name has no such 8-K.
    """
    start = int(np.datetime64(event.end, "ns").astype(np.int64))
    stop = event.filed_ns + DAY_NS
    return next((r for r in rows if start < r[0] < stop), None)


def _write_text_atomic(path: Path, text: str) -> None:
    """Write `text` via a temp file and `os.replace`, so a crash leaves no truncated file."""
    temp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temp.write_text(text)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _ensure_dir(path: Path) -> Path:
    """Create `path` (and parents) if missing; returns it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _entry_for(args: argparse.Namespace) -> str | None:
    """Rule-B entry: `--rule-b-entry`, else the audit's verdict beside the outputs."""
    if getattr(args, "rule_b_entry", None):
        return args.rule_b_entry
    path = args.out / "audit.json"
    if path.exists():
        return json.loads(path.read_text())["rule_b_entry"]
    return None


# audit -----------------------------------------------------------------------------------

_TAG = re.compile(r"<[^>]*>")


def document_text(raw: str) -> str:
    """Plain text of an HTML/SGML filing: tags to spaces, entities decoded, blanks collapsed."""
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", raw))).strip()


def eps_near_diluted(text: str, value: float) -> bool:
    """True when `value` (as %.2f, or (x.xx) for a loss) is within 300 characters of "diluted".

    The number may not continue a longer number ("11.23" does not contain 1.23).
    """
    forms = [f"{value:.2f}"]
    if value < 0:
        forms.append(f"({abs(value):.2f})")
    pattern = re.compile("|".join(rf"(?<![\d.]){re.escape(f)}(?!\d)" for f in forms))
    for word in re.finditer("diluted", text, re.IGNORECASE):
        window = text[max(0, word.start() - DILUTED_WINDOW) : word.end() + DILUTED_WINDOW]
        if pattern.search(window):
            return True
    return False


def audit_event(client, docs_dir: Path, symbol: str, cik: int, accession: str, value: float):
    """Fetch an 8-K's documents and report `(status, documents_read)`.

    `unreadable` when the index or every document failed to load; `matched` when any
    document has the diluted EPS near "diluted", else `unmatched`.

    Cached: the index listing and every document are kept under `docs_dir/<accession>/`
    and reused on a re-run, so a repeated audit needs no network for events already read.
    Failed fetches are never cached.
    """
    folder = ARCHIVE_URL.format(cik=cik, folder=accession.replace("-", ""))
    target = docs_dir / accession
    cached_index = target / "index.json"
    try:
        if cached_index.exists():
            listing = json.loads(cached_index.read_text())
        else:
            listing = client.get(f"{folder}/index.json")
        names = [i["name"] for i in listing["directory"]["item"]]
    except (EdgarError, KeyError, TypeError, ValueError):
        return "unreadable", 0
    _ensure_dir(target)
    write_json_atomic(cached_index, listing)
    read, hit = 0, False
    for name in names:
        if not name.lower().endswith(DOC_SUFFIXES) or Path(name).name != name:
            continue
        path = target / name
        if path.exists():
            raw = path.read_text()
        else:
            try:
                raw = client.get_text(f"{folder}/{name}")
            except EdgarError:
                continue
            _write_text_atomic(path, raw)
        read += 1
        hit = hit or eps_near_diluted(document_text(raw), value)
    if read == 0:
        return "unreadable", 0
    return ("matched" if hit else "unmatched"), read


def audit_candidates(sue, eps, eight_k) -> list[dict]:
    """Development rule-B events (z above the lowest threshold) with an 8-K match and an EPS."""
    cutoff = int(np.datetime64(DEV_END, "ns").astype(np.int64)) + DAY_NS
    out = []
    for symbol in sorted(sue):
        for event in sorted(sue[symbol], key=lambda e: e.end):
            if not event.z > AUDIT_Z_MIN or event.filed_ns >= cutoff:
                continue
            match = _match_8k(eight_k.get(symbol, ()), event)
            value = eps.get((symbol, event.end, event.accession))
            if match is None or value is None:
                continue
            out.append(
                {
                    "symbol": symbol,
                    "cik": match[2],
                    "end": event.end,
                    "eight_k": match[1],
                    "report": event.accession,
                    "eps": value,
                }
            )
    return out


def audit(args: argparse.Namespace, client=None) -> int:
    """Sample rule-B events and write `audit.json` with the pre-set 8-K/10-Q verdict."""
    docs_dir = args.docs_dir.resolve()
    if not docs_dir.is_relative_to(DOCS_ROOT.resolve()):
        raise SystemExit(
            f"error: --docs-dir must be inside {DOCS_ROOT} (git-ignored), not {docs_dir}"
        )
    symbols = read_symbol_file(args.symbols_file)
    filings = read_filings(args.earnings_root, _file_name(args.name))
    sue, eps = load_sue(args.earnings_root, filings, symbols)
    sue = {s: sue[s] for s in symbols if s in sue}
    candidates = audit_candidates(sue, eps, _eight_k_rows(filings))
    sample = random.Random(args.seed).sample(candidates, min(args.sample, len(candidates)))
    client = client or EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
    rows = []
    for item in sample:
        status, read = audit_event(
            client, docs_dir, item["symbol"], item["cik"], item["eight_k"], item["eps"]
        )
        rows.append({**item, "status": status, "documents": read})
    tally = Counter(r["status"] for r in rows)
    report = {
        "candidates": len(candidates),
        "sample": len(rows),
        "seed": args.seed,
        "matched": tally["matched"],
        "unmatched": tally["unmatched"],
        "unreadable": tally["unreadable"],
        "rule_b_entry": "8k" if tally["unmatched"] < AUDIT_UNMATCHED_LIMIT else "10q",
        "events": rows,
    }
    _ensure_dir(args.out.parent)
    write_json_atomic(args.out, report, indent=2)
    print(
        f"audit: {report['matched']} matched, {report['unmatched']} unmatched, "
        f"{report['unreadable']} unreadable of {report['sample']}; "
        f"rule_b_entry={report['rule_b_entry']}"
    )
    return 0


# reproduce -------------------------------------------------------------------------------


def resolve_sessions(calendar_root: Path, root: Path, bars):
    """Sessions from `calendar_root` (the spec's `data/ml/calendar.json`).

    When `root` has its own calendar.json, the two must agree on every date of `bars`
    (dates, opens and closes); otherwise ValueError names the first difference.
    """
    sessions = load_sessions(calendar_root, bars)
    if (root / "calendar.json").exists() and root.resolve() != calendar_root.resolve():
        other = load_sessions(root, bars)
        for field in sessions._fields:
            a, b = getattr(sessions, field), getattr(other, field)
            if not np.array_equal(a, b):
                first = int(np.flatnonzero(a != b)[0])
                raise ValueError(
                    f"calendar mismatch between {calendar_root} and {root} in {field} at "
                    f"{sessions.dates[first]}: {a[first]} != {b[first]}"
                )
    return sessions


def _variant_name(rule: str, level: float, hold: int) -> str:
    """`earnings-A-t2-h21` (threshold in percent) or `earnings-B-z1-h21`."""
    tag = f"t{level * 100:g}" if rule == "A" else f"z{level:g}"
    return f"earnings-{rule}-{tag}-h{hold}"


def _score(out, name, config, bars, spreads, picks, hold) -> dict:
    """Evaluate `picks` over development folds and write the variant."""
    folds, daily, dates = evaluate_variant(bars, spreads, picks, hold=hold)
    return write_variant(out, name, config, folds, daily, dates, hold=hold, per_fold_3x=False)


def mean_excess_per_trade_bp(bars, spreads, picks, hold: int) -> tuple[float, int]:
    """Mean over trades of (net trade return - benchmark), in bp, and the trade count.

    Experiment 22's statistic (docs/specs/2026-11-12-earnings-drift-preregistration.md,
    "Benchmark and statistic"): the trade's return NET of costs minus the equal-weight
    return of every stock with both opens over the same entry and exit opens WITHOUT
    costs (`holding_series`, gross).
    """
    h = hold_matrices(bars, spreads, hold=hold)
    used = np.asarray(picks, bool) & np.isfinite(h.net)
    excess = (h.net - holding_series(h)[:, None])[used]
    return (float(excess.mean() * 1e4) if excess.size else float("nan")), int(used.sum())


def reproduce(args: argparse.Namespace) -> int:
    """Experiment 22's rule on the ML stocks: print the trigger line, write control variants."""
    _ensure_dir(args.out)
    bars = load_bars(args.root, ml_stocks(), "development")
    sessions = load_sessions(args.root, bars)
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    filings = read_filings(args.earnings_root, _file_name(args.name))
    ann = announcement_returns(filings, bars, sessions)
    for threshold in A_THRESHOLDS:
        picks = rule_a_picks(ann, threshold)
        for hold in A_HOLDS:
            config = {
                "method": "earnings",
                "rule": "A",
                "threshold": threshold,
                "hold": hold,
                "universe": "ml",
                "entry": "8k",
                "control": True,
            }
            _score(
                args.out, _variant_name("A", threshold, hold), config, bars, spreads, picks, hold
            )
    mean, trades = mean_excess_per_trade_bp(bars, spreads, rule_a_picks(ann, 0.0), 5)
    within = abs(mean - REPRODUCE_TARGET_BP) <= REPRODUCE_TOLERANCE_BP
    verdict = "WITHIN_TRIGGER" if within else "INVESTIGATE"
    write_json_atomic(
        args.out / "reproduce.json",
        {
            "mean_excess_bp": mean,
            "trades": trades,
            "target_bp": REPRODUCE_TARGET_BP,
            "tolerance_bp": REPRODUCE_TOLERANCE_BP,
            "verdict": verdict,
        },
        indent=2,
    )
    print(f"mean_excess_bp={mean:.1f} {verdict}")
    return 0


# run -------------------------------------------------------------------------------------


def sue_cells(sue, filings, bars, sessions, entry: str):
    """`(z, entry_row, column)` of every SUE event the rule could trade, any z.

    Reuses `rule_b_picks` one event at a time (a one-name view of `bars`), so the entry
    day is exactly the rule's.
    """
    column = {s: i for i, s in enumerate(bars.symbols)}
    out = []
    for symbol, events in sue.items():
        if symbol not in column:
            continue
        mine = filings.filter(pc.equal(filings.column("symbol"), symbol))
        # Intentional one-name view: `rule_b_picks` reads only `bars.dates` and
        # `bars.symbols`, so the price arrays need not be sliced.
        one = bars._replace(symbols=(symbol,))
        for event in events:
            picks = rule_b_picks({symbol: [event]}, mine, one, sessions, float("-inf"), entry=entry)
            rows = np.flatnonzero(picks[:, 0])
            if rows.size:
                out.append((event.z, int(rows[0]), column[symbol]))
    return out


def tercile_reports(ann, sue_cell_list, bars, spreads) -> dict:
    """Announcement-return and SUE terciles with the mean hold-21 excess (bp) per tercile."""
    h = hold_matrices(bars, spreads, hold=CONTROL_HOLD)
    base = holding_series(h)
    rows, cols = np.nonzero(np.isfinite(ann))
    keep = rows + 1 < ann.shape[0]
    rows, cols = rows[keep], cols[keep]
    excess = h.net[rows + 1, cols] - base[rows + 1]
    report = {"announcement_return": tercile_report(ann[rows, cols], excess)}
    z = np.array([c[0] for c in sue_cell_list], float)
    er = np.array([c[1] for c in sue_cell_list], int)
    ec = np.array([c[2] for c in sue_cell_list], int)
    sue_excess = h.net[er, ec] - base[er] if len(er) else np.empty(0)
    report["sue"] = tercile_report(z, sue_excess)
    return report


def _variant_plan(entry: str | None):
    """`(name, config)` of the 10 pre-registered variants (rule B only when `entry` is set)."""
    base = {"method": "earnings", "universe": "broad"}
    plan = [
        (
            _variant_name("A", t, h),
            {**base, "rule": "A", "threshold": t, "hold": h, "entry": "8k"},
        )
        for t in A_THRESHOLDS
        for h in A_HOLDS
    ]
    if entry:
        plan += [
            (
                _variant_name("B", z, h),
                {**base, "rule": "B", "z_min": z, "hold": h, "entry": entry},
            )
            for z in B_Z_MINS
            for h in B_HOLDS
        ]
    return plan


def run(args: argparse.Namespace) -> int:
    """Score the 10 variants on development bars; write controls, terciles and counters."""
    entry = _entry_for(args)
    wanted = set(args.variants) if args.variants else None
    plan = _variant_plan("8k")  # names only, to validate --variants and find rule-B needs
    names = {name for name, _ in plan}
    if wanted and not wanted <= names:
        print(f"error: unknown variants {sorted(wanted - names)}")
        return 2
    needs_b = wanted is None or any("-B-" in n for n in wanted)
    if needs_b and entry is None:
        print("error: rule B needs --rule-b-entry or an audit.json from `audit` under --out")
        return 2
    _ensure_dir(args.out)
    symbols = read_symbol_file(args.symbols_file)
    bars = load_bars(args.root, symbols, "development")
    sessions = resolve_sessions(args.calendar_root, args.root, bars)
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    filings = read_filings(args.earnings_root, _file_name(args.name))
    counters: dict = {"announcement": {}, "calendar_root": str(args.calendar_root)}
    ann = announcement_returns(filings, bars, sessions, counters["announcement"])
    sue = load_sue(args.earnings_root, filings, bars.symbols)[0] if needs_b else {}
    for name, config in _variant_plan(entry):
        if wanted and name not in wanted:
            continue
        if config["rule"] == "A":
            picks = rule_a_picks(ann, config["threshold"])
        else:
            key = f"B-z{config['z_min']:g}-{entry}"
            counters[key] = {}
            picks = rule_b_picks(
                sue, filings, bars, sessions, config["z_min"], entry=entry, counters=counters[key]
            )
        summary = _score(args.out, name, config, bars, spreads, picks, config["hold"])
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} passed={summary['passed']}"
        )
    if wanted is None:
        _controls(args, entry, bars, sessions, spreads, filings, sue, ann, counters)
    write_json_atomic(args.out / "counters.json", counters, indent=2, sort_keys=True)
    return 0


def _controls(args, entry, bars, sessions, spreads, filings, sue, ann, counters) -> None:
    """No-surprise and opposite-entry twin variants (flagged `control`), and terciles."""
    base = {"method": "earnings", "universe": "broad", "control": True}
    none = {**base, "rule": "control", "hold": CONTROL_HOLD, "entry": "8k"}
    picks = control_picks(filings, bars, sessions)
    _score(args.out, "earnings-control-none-h21", none, bars, spreads, picks, CONTROL_HOLD)
    twin_entry = "10q" if entry == "8k" else "8k"
    twin = {**base, "rule": "B", "z_min": 1.0, "hold": CONTROL_HOLD, "entry": twin_entry}
    key = f"B-z1-{twin_entry}"
    counters[key] = {}
    picks = rule_b_picks(
        sue, filings, bars, sessions, 1.0, entry=twin_entry, counters=counters[key]
    )
    _score(args.out, f"earnings-control-B-z1-h21-{twin_entry}", twin, bars, spreads, picks, 21)
    cells = sue_cells(sue, filings, bars, sessions, entry)
    terciles = tercile_reports(ann, cells, bars, spreads)
    write_json_atomic(args.out / "terciles.json", terciles, indent=2)


# summarize -------------------------------------------------------------------------------


def _table(result: dict) -> str:
    """Plain-text table of the scored variants."""
    head = f"{'name':<22}{'trades':>8}{'net bp':>9}{'excess bp':>11}{'3x bp':>9}{'DSR':>7} pass"
    lines = [head]
    for s in result["variants"].values():
        lines.append(
            f"{s['name']:<22}{s['trades']:>8}{s['net_bp']:>+9.1f}{s['excess_bp']:>+11.1f}"
            f"{s['net_bp_3x']:>+9.1f}{s['deflated_sharpe']:>7.2f} "
            f"{'candidate' if s['candidate'] else 'pass' if s['passed'] else 'fail'}"
        )
    return "\n".join(lines)


def summarize(args: argparse.Namespace) -> int:
    """Score the variants (controls are not trials) and print table, controls, terciles."""
    result = wave2_summarize(
        args.out,
        method="earnings",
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
    for label, path in (
        ("Terciles", args.out / "terciles.json"),
        ("Reproduction", args.out / "reproduce" / "reproduce.json"),
    ):
        if path.exists():
            print(f"\n{label}: {json.dumps(json.loads(path.read_text()), sort_keys=True)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with one subcommand per step."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    artifacts = Path("artifacts/earnings-broad")

    def command(name, handler, *, earnings=True, filings_name="edgar-8k-broad"):
        c = sub.add_parser(name)
        c.set_defaults(handler=handler)
        if earnings:
            c.add_argument("--earnings-root", type=Path, default=Path("data/earnings"))
            c.add_argument("--name", default=filings_name)
        return c

    fetch_cmd = command("fetch", fetch)
    fetch_cmd.add_argument("--symbols-file", type=Path, required=True)
    fetch_cmd.add_argument("--with-reports", action="store_true")
    command("counts", counts)

    audit_cmd = command("audit", audit)
    audit_cmd.add_argument("--symbols-file", type=Path, required=True)
    audit_cmd.add_argument("--sample", type=int, default=30)
    audit_cmd.add_argument("--seed", type=int, default=0)
    audit_cmd.add_argument("--docs-dir", type=Path, default=Path("tmp/edgar-audit"))
    audit_cmd.add_argument("--out", type=Path, default=artifacts / "audit.json")

    repro = command("reproduce", reproduce, filings_name="edgar-8k")
    repro.add_argument("--root", type=Path, default=Path("data/ml"))
    repro.add_argument("--half-spread-default", type=float, default=None)
    repro.add_argument("--out", type=Path, default=artifacts / "reproduce")

    run_cmd = command("run", run)
    run_cmd.add_argument("--root", type=Path, default=Path("data/ml-broad"))
    run_cmd.add_argument("--symbols-file", type=Path, required=True)
    run_cmd.add_argument("--calendar-root", type=Path, default=Path("data/ml"))
    run_cmd.add_argument("--half-spread-default", type=float, default=5.0)
    run_cmd.add_argument("--out", type=Path, default=artifacts)
    run_cmd.add_argument("--rule-b-entry", choices=("8k", "10q"))
    run_cmd.add_argument("--variants", nargs="+", help="score only these variant names")

    summ = command("summarize", summarize, earnings=False)
    summ.add_argument("--out", type=Path, default=artifacts)
    summ.add_argument("--expected", type=int, default=10)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file")
    return parser


def main(argv=None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
