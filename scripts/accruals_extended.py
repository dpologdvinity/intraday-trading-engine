"""Family J: low accruals on the extended, survivorship-reduced panel 2010-2022.

Implements docs/specs/2026-12-31-accruals-extended-panel-preregistration.md with the plan
docs/plans/2026-12-31-accruals-extended-panel.md. Development only: nothing after
2022-12-30 is read (Tiingo reads filter the date column at load; SIP year files stop at
2022).

* `build`: stitch Tiingo 2009-2015 (adjusted for returns, raw for traded prices) and SIP
  2016-2022 bars for the union of the current constituents and the 2010-2015 SPY snapshot
  members into `data/tiingo-long` (`1Day`, `1DayRaw`, `calendar.json`, `membership.json`,
  `build.json`). SIP symbols must pass the family-I overlap check on 2016-01..2022-12.
* `identity`: names only. Member years (snapshots 2010-2015, Wikipedia 2016-2022), Tiingo
  metadata names, FSDS filing-time names; identity verdicts for the Tiingo years, a CIK per
  (symbol, year), FSDS fiscal tables per CIK. Writes `<out>/identity.json` and
  `<out>/fsds-fiscal-tables.json`.
* `coverage`: BEFORE any return: per-year coverage and the FSDS-vs-companyfacts
  consistency check (`<out>/coverage.json`, `<out>/consistency.json`). Reads opens,
  closes, volumes and factors only to build the mask; no returns.
* `run`: the 2 trials and the controls (refuses to run without coverage and a passing
  consistency check).
* `picks`: post-hoc descriptive count of why the mask removes whole-panel picks (no returns).
* `run-amendment`: Amendment 1 (post-hoc, written after the pre-registered trials ran): the
  two tradable-pool trials and the control set on the corrected identity data.
* `identity-diff`: Amendment 1's identity and CIK corrections and the picks they change.
* `summarize`: `wave2_summarize(method="accruals_ext", expected=2, pbo_per_session=True)`,
  the comparison table (DSR at ledger trials + 2) and per-year excess. `--record` is for
  the controller only.

    taskset -c 0-3,6-9 .venv/bin/python scripts/accruals_extended.py build
    taskset -c 0-3,6-9 .venv/bin/python scripts/accruals_extended.py identity
    taskset -c 0-3,6-9 .venv/bin/python scripts/accruals_extended.py coverage
    taskset -c 0-3,6-9 .venv/bin/python scripts/accruals_extended.py run
    .venv/bin/python scripts/accruals_extended.py summarize
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ideas.signals import Bars, momentum
from hft.ml.cik_map import (
    FilerIndex,
    MemberYear,
    decide,
    load_overrides,
    parse_change_names,
    parse_constituent_names,
    read_sec_tickers,
    snapshot_members,
    ticker_ciks_from,
    wikipedia_members,
)
from hft.ml.earnings import read_filings
from hft.ml.earnings_broad import evaluate_variant
from hft.ml.evaluate import deflated_sharpe
from hft.ml.fsds import annual_facts_by_cik, filer_names, fiscal_tables, read_extracted
from hft.ml.fundamentals import FiscalYear, factor_matrix
from hft.ml.fundamentals_rank import factor_percentile, top_picks
from hft.ml.long_history import (
    ANCHOR_YEARS,
    SWITCH,
    calendar_rows,
    low_price_member_mask,
    membership_intervals,
    overlap_check,
    read_sip,
    read_snapshot,
    session_dates,
    snapshot_membership,
    write_symbol,
)
from hft.ml.membership import (
    MIN_MEMBER_PRICE,
    dead_bar_mask,
    load_membership,
    member_mask,
    pit_mask,
    save_membership,
    ticker_reuse_suspects,
)
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.tiingo import load_manifest
from hft.ml.tiingo_panel import (
    DEV_END,
    OVERLAP_J,
    SEAM_MAJORITY,
    SUSPECT_HISTORIES,
    TIINGO_FIRST,
    TIINGO_LAST,
    on_sessions,
    overlap_passes,
    read_tiingo,
    seam_check,
    stitch_tiingo,
)
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import (
    controls_table,
    variant_id,
    wave2_summarize,
    write_json_atomic,
    write_variant,
)

METHOD = "accruals_ext"
EXPECTED = 2
UNIVERSE = "sp500-pit-2010-2022-tiingo"
ALL_YEARS = tuple(range(2010, 2023))
EARLY_YEARS = tuple(range(2010, 2016))
LATE_YEARS = tuple(range(2016, 2023))
SNAPSHOT_YEARS_J = EARLY_YEARS  # SPY snapshots give membership 2010-2015
TOP = 25
# (rule name, hold) of the two pre-registered trials.
RULES = (("accruals-top25-h63-pit-ext", 63), ("accruals-top25-h21-pit-ext", 21))
MOMENTUM = {"lookback": 126, "skip": 21, "top": 10}
AGREE = 0.01  # consistency: components within 1% of the larger magnitude ...
AGREE_SHARE = 0.95  # ... on at least this share of paired fiscal years
COMPONENTS = ("net_income", "cfo", "assets")


def _log(message: str) -> None:
    print(message, flush=True)


# inputs ----------------------------------------------------------------------------------


def _snapshot_rows(holdings: Path) -> tuple[dict, dict]:
    """`(snapshots, weights)`: `(company, ticker)` rows per year 2010-2017 and their weights."""
    folder = holdings / "extracted"
    snapshots, weights = {}, {}
    for year in (*SNAPSHOT_YEARS_J, *ANCHOR_YEARS):
        path = folder / f"{year}.csv"
        if not path.exists():
            continue
        snapshots[year] = read_snapshot(path)
        with open(path, newline="", encoding="utf-8-sig") as handle:
            weights[year] = {
                (r["Company"].strip(), r["Ticker"].strip().upper()): float(r["Weight"] or 0)
                for r in csv.DictReader(handle)
            }
    return snapshots, weights


def _current(args: argparse.Namespace) -> list[str]:
    """Current constituents with SIP `1Day` bars."""
    return [s for s in read_symbol_file(args.symbols_file) if (args.sip / "1Day" / s).is_dir()]


def _built(args: argparse.Namespace) -> dict:
    path = args.root / "build.json"
    if not path.exists():
        raise SystemExit(f"error: {path} is missing; run `build` first")
    return json.loads(path.read_text())


# build -------------------------------------------------------------------------------------


def build(args: argparse.Namespace) -> int:
    """Stitch the union of symbols into the long root; write build.json."""
    snapshots, _ = _snapshot_rows(args.holdings)
    snaps = snapshot_membership(snapshots, SNAPSHOT_YEARS_J, ANCHOR_YEARS)
    current = _current(args)
    union = sorted(set(current) | set(snaps.years))
    manifest = load_manifest(args.tiingo)["symbols"]
    _log(f"current {len(current)}, snapshot members {len(snaps.years)}, union {len(union)}")

    series = {}
    missing, suspects = [], []
    for symbol in union:
        path = args.tiingo / f"{symbol}.parquet"
        if symbol in SUSPECT_HISTORIES:
            suspects.append(symbol)
            continue
        if symbol not in manifest or not path.exists():
            missing.append(symbol)
            continue
        adjusted, raw = read_tiingo(path, TIINGO_FIRST, TIINGO_LAST)
        if len(adjusted.dates):
            series[symbol] = (adjusted, raw)
    counts = Counter(d for adjusted, _ in series.values() for d in adjusted.dates.tolist())
    sessions = np.array(session_dates(counts), dtype="U10")
    dropped_dates = sorted(set(counts) - set(sessions.tolist()))
    series = {
        s: (on_sessions(a, sessions), on_sessions(r, sessions)) for s, (a, r) in series.items()
    }
    _log(f"tiingo series {len(series)}, sessions {len(sessions)}, dropped dates {dropped_dates}")

    args.root.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict] = {}
    failures, step_rule_failures, seam_failures = [], [], []
    for symbol in union:
        sip, sip_raw = read_sip(args.sip, symbol) if symbol in current else (None, None)
        adjusted, raw = series.get(symbol, (None, None))
        entry: dict = {"current": symbol in current, "tiingo_rows_2009_2015": 0, "scale": 1.0}
        if adjusted is not None:
            entry["tiingo_rows_2009_2015"] = len(adjusted.dates)
        scale = 1.0
        if adjusted is not None and sip is not None:
            overlap, _ = read_tiingo(args.tiingo / f"{symbol}.parquet", *OVERLAP_J)
            result = overlap_check(overlap, sip, window=OVERLAP_J)
            seam, seam_share = seam_check(overlap, sip)
            entry["overlap"] = result.__dict__
            entry["seam_ratio"] = seam
            entry["seam_share_within"] = seam_share
            entry["check_scale"] = result.scale
            entry["family_i_step_rule_passed"] = result.passed
            if not result.passed:
                step_rule_failures.append(symbol)
            if overlap_passes(result) and not seam_share > SEAM_MAJORITY:
                seam_failures.append(symbol)
                entry["seam_not_established"] = True
                adjusted = raw = None
            elif overlap_passes(result) and math.isfinite(seam):
                scale = seam
            else:
                failures.append(symbol)
                entry["overlap_failure"] = True
                adjusted = raw = None
        stitched = stitch_tiingo(adjusted, raw, sip, sip_raw, scale)
        entry["scale"] = scale
        entry["sources"] = stitched.sources
        if stitched.sources:
            write_symbol(args.root, symbol, stitched, args.sip if sip is not None else None)
        report[symbol] = entry

    sip_rows = json.loads((args.sip / "calendar.json").read_text())
    late = [r for r in sip_rows if "2016-01-04" <= r["session_id"] <= DEV_END]
    early = calendar_rows([d for d in sessions.tolist() if d < "2016-01-01"])
    (args.root / "calendar.json").write_text(json.dumps(early + late) + "\n")
    later = load_membership(args.sip / "membership.json")
    intervals = membership_intervals(snaps.years, later)
    save_membership(
        args.root / "membership.json",
        intervals,
        fetched=datetime.now(UTC).date().isoformat(),
        source=(
            "2010-2015: SPY holdings snapshots (September 30), member for the whole calendar "
            f"year of each snapshot ({args.holdings}); from {SWITCH}: "
            f"{args.sip / 'membership.json'} (Wikipedia)."
        ),
        counts={
            "snapshot_rows": snaps.rows_per_year,
            "snapshot_member_tickers": {
                y: sum(1 for v in snaps.years.values() if y in v) for y in SNAPSHOT_YEARS_J
            },
            "rejected_rows": snaps.rejected,
        },
    )
    written = sorted(s for s, e in report.items() if e["sources"])
    gaps = [
        abs(e["seam_ratio"] / e["check_scale"] - 1.0)
        for e in report.values()
        if not e.get("overlap_failure")
        and not e.get("seam_not_established")
        and "seam_ratio" in e
        and e["check_scale"]
    ]
    summary = {
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "union": len(union),
        "written": len(written),
        "symbols": written,
        "current": current,
        "tiingo_sessions": len(sessions),
        "tiingo_dropped_dates": dropped_dates,
        "overlap_failures": failures,
        "overlap_rule": "ratio within 1% on >= 95% of >= 100 sessions 2016-01-04..2022-12-30",
        "family_i_step_rule_failures": step_rule_failures,
        "seam_not_established": seam_failures,
        "tiingo_missing": missing,
        "tiingo_suspect_histories": suspects,
        "seam_vs_check_scale": {
            "symbols": len(gaps),
            "median_abs_gap": float(np.median(gaps)) if gaps else None,
            "p95_abs_gap": float(np.percentile(gaps, 95)) if gaps else None,
            "max_abs_gap": float(np.max(gaps)) if gaps else None,
        },
        "symbols_detail": report,
    }
    write_json_atomic(args.root / "build.json", summary, indent=2, sort_keys=True)
    _log(f"written {len(written)}; overlap failures {len(failures)}: {failures}")
    _log(f"family-I step-rule failures (recorded, not applied): {len(step_rule_failures)}")
    _log(f"seam not established (Tiingo rows dropped): {seam_failures}")
    _log(f"tiingo missing {len(missing)}, suspects {suspects}")
    _log(f"seam vs check scale: {summary['seam_vs_check_scale']}")
    return 0


# identity ----------------------------------------------------------------------------------


def _members(args: argparse.Namespace) -> list[MemberYear]:
    """Member years 2010-2015 (snapshots) and 2016-2022 (Wikipedia) with their names."""
    snapshots, weights = _snapshot_rows(args.holdings)
    members = snapshot_members(snapshots, weights, SNAPSHOT_YEARS_J, ANCHOR_YEARS)
    intervals = load_membership(args.sip / "membership.json")
    pages = sorted(args.sip.glob("wikipedia-sp500-history-*.html"))
    current_pages = sorted(p for p in args.sip.glob("wikipedia-sp500-*.html") if p not in pages)
    changes = parse_change_names(pages[-1].read_text())
    names = parse_constituent_names(current_pages[-1].read_text())
    members += wikipedia_members(intervals, changes, names, LATE_YEARS)
    return members


def _companyfacts_ciks(args: argparse.Namespace) -> dict[str, list[int]]:
    """Symbol -> CIKs from the 8-K table, most frequent first (the fundamentals extraction's
    source); the first with a cached companyfacts file is the companyfacts CIK."""
    filings = read_filings(args.earnings, "edgar-8k-broad.parquet")
    seen: dict[str, Counter] = defaultdict(Counter)
    rows = filings.select(["symbol", "cik"]).to_pydict()
    for symbol, cik in zip(rows["symbol"], rows["cik"], strict=True):
        seen[symbol][int(cik)] += 1
    return {s: [c for c, _ in n.most_common()] for s, n in seen.items()}


def _companyfacts_cik(args: argparse.Namespace, ciks: list[int]) -> int | None:
    for cik in ciks:
        if (args.earnings / "companyfacts" / f"CIK{cik:010d}.json.gz").exists():
            return cik
    return None


def _tiingo_years(detail: dict) -> set[int]:
    """Calendar years 2010-2015 in which the panel has Tiingo rows for a symbol."""
    span = detail.get("sources", {}).get("tiingo")
    if not span:
        return set()
    return set(range(max(2010, int(span[0][:4])), min(2015, int(span[1][:4])) + 1))


def identity_cmd(args: argparse.Namespace) -> int:
    """Identity verdicts, a CIK per (symbol, year) and FSDS fiscal tables (names only)."""
    built = _built(args)
    detail = built["symbols_detail"]
    meta = json.loads((args.tiingo / "meta.json").read_text())["symbols"]
    tiingo_names = {s: m["name"] for s, m in meta.items() if m.get("name")}
    members = _members(args)
    sub, num = read_extracted(args.fsds)
    index = FilerIndex(filer_names(sub))
    cf = _companyfacts_ciks(args)
    sec = read_sec_tickers(args.fsds / "company_tickers.json")
    overrides = load_overrides(args.overrides)
    verdicts = decide(members, tiingo_names, ticker_ciks_from(cf, sec), index, overrides)
    by_key = {(v.ticker, v.year): v for v in verdicts}
    weight = {(m.ticker, m.year): m.weight for m in members}
    names_of = {(m.ticker, m.year): list(m.names) for m in members}

    # Default CIK outside member years: the companyfacts CIK when its FSDS names match the
    # Tiingo name or a member name; else the CIK of the nearest member year.
    symbols = built["symbols"]
    year_cik: dict[str, dict[int, int | None]] = {}
    defaults: dict[str, dict] = {}
    for symbol in symbols:
        tiingo_years = _tiingo_years(detail.get(symbol, {}))
        # Amendment 1: a member year whose identity fails (checked in Tiingo years) gets no
        # CIK, so a mislabelled row (UAL 2010-2014 carrying United Technologies' CIK) does not
        # enter the ranking pool.
        assigned = {
            y: (
                None
                if y in tiingo_years and not by_key[(symbol, y)].identity
                else by_key[(symbol, y)].cik
            )
            for y in range(2010, 2023)
            if (symbol, y) in by_key
        }
        default, why = None, "none"
        cf_cik = _companyfacts_cik(args, cf.get(symbol, []))
        labels = [tiingo_names.get(symbol, "")] + [
            n for k, v in names_of.items() if k[0] == symbol for n in v
        ]
        if cf_cik is not None and any(n and index.names_match(cf_cik, n) for n in labels):
            default, why = cf_cik, "companyfacts CIK, names match"
        else:
            known = sorted((y, c) for y, c in assigned.items() if c is not None)
            if known:
                default, why = known[-1][1], "latest member-year CIK"
        mapping = {}
        for year in range(2009, 2023):
            cik = assigned.get(year)
            if cik is None and (symbol, year) not in by_key:
                cik = default  # not a member that year
            mapping[year] = cik
        year_cik[symbol] = mapping
        defaults[symbol] = {"cik": default, "reason": why}

    used = {c for m in year_cik.values() for c in m.values() if c is not None}
    facts = annual_facts_by_cik(sub, num)
    tables = fiscal_tables({c: facts.get(c, []) for c in used})
    write_json_atomic(
        args.out / "fsds-fiscal-tables.json",
        {str(c): [y._asdict() for y in years] for c, years in tables.items()},
        sort_keys=True,
    )
    panel = set(symbols)
    rows = []
    for v in verdicts:
        d = detail.get(v.ticker, {})
        has_tiingo = v.year in _tiingo_years(d)
        has_sip = v.year >= 2016 and "sip" in d.get("sources", {})
        rows.append(
            {
                "ticker": v.ticker,
                "year": v.year,
                "names": names_of.get((v.ticker, v.year), []),
                "weight": weight.get((v.ticker, v.year), 0.0),
                "in_panel": v.ticker in panel,
                "tiingo_bars": has_tiingo,
                "sip_bars": has_sip,
                "identity_checked": has_tiingo,
                "identity": v.identity if has_tiingo else None,
                "identity_reason": v.identity_reason
                if has_tiingo
                else "not checked (no Tiingo bars)",
                "tiingo_name": tiingo_names.get(v.ticker),
                "cik": v.cik,
                "cik_reason": v.cik_reason,
            }
        )
    failed = [r for r in rows if r["identity"] is False]
    unmatched = [r for r in rows if (r["tiingo_bars"] or r["sip_bars"]) and r["cik"] is None]
    result = {
        "verdicts": rows,
        "year_cik": {s: {str(y): c for y, c in m.items()} for s, m in year_cik.items()},
        "default_cik": defaults,
        "overrides": str(args.overrides),
        "counts": {
            "member_years": len(rows),
            "identity_checked": sum(r["identity_checked"] for r in rows),
            "identity_failed": len(failed),
            "identity_by_reason": dict(
                Counter(r["identity_reason"].split(":")[0] for r in rows if r["identity_checked"])
            ),
            "unmatched_with_bars": len(unmatched),
            "cik_by_reason": dict(
                Counter(r["cik_reason"].split(":")[0].split(" (best")[0] for r in rows)
            ),
            "ciks_used": len(used),
        },
    }
    write_json_atomic(args.out / "identity.json", result, indent=2, sort_keys=True)
    _log(json.dumps(result["counts"], indent=1))
    top_failed = sorted(failed, key=lambda r: -r["weight"])[:40]
    _log("identity failures by weight:")
    for r in top_failed:
        _log(
            f"  {r['ticker']} {r['year']} w={r['weight']:.3f} {r['names'][:1]} vs {r['tiingo_name']}"
        )
    _log("unmatched CIKs by weight (with bars):")
    for r in sorted(unmatched, key=lambda r: -r["weight"])[:40]:
        _log(f"  {r['ticker']} {r['year']} w={r['weight']:.3f} {r['names'][:1]} {r['cik_reason']}")
    return 0


# masks, accruals and coverage -------------------------------------------------------------


def _rows_from(bars: Bars, first: str) -> Bars:
    keep = np.asarray(bars.dates).astype("U10") >= first
    return Bars(
        bars.dates[keep],
        *(a[keep] for a in (bars.opens, bars.highs, bars.lows, bars.closes, bars.volumes)),
        bars.symbols,
        None if bars.factors is None else bars.factors[keep],
    )


def _identity(args: argparse.Namespace) -> dict:
    path = args.out / "identity.json"
    if not path.exists():
        raise SystemExit(f"error: {path} is missing; run `identity` first")
    return json.loads(path.read_text())


def masks(args: argparse.Namespace, bars: Bars, identity: dict) -> tuple[np.ndarray, dict]:
    """The PIT mask and its exclusion record.

    Mask = member & identity verified (Tiingo years) & not excluded entirely (a SIP traded
    close below $1, family H) & not dead (zero-volume stretch + 20 sessions) & not a
    pre-2016 member session whose raw Tiingo close is below $1.
    """
    membership = load_membership(args.root / "membership.json")
    member = member_mask(membership, bars.symbols, bars.dates)
    suspects = ticker_reuse_suspects(_rows_from(bars, SWITCH))
    excluded = sorted(s for s, i in suspects.items() if i["min_traded_close"] < MIN_MEMBER_PRICE)
    dead = dead_bar_mask(bars)
    low = low_price_member_mask(bars.closes * bars.factors, bars.dates, member)
    years = np.array([int(str(d)[:4]) for d in bars.dates])
    col = {s: i for i, s in enumerate(bars.symbols)}
    failed = np.zeros_like(member)
    for r in identity["verdicts"]:
        if r["identity"] is False and r["ticker"] in col:
            failed[years == r["year"], col[r["ticker"]]] = True
    mask = pit_mask(membership, bars, excluded, dead=dead | low | failed)
    record = {
        "excluded_sip_traded_close_below_1": excluded,
        "identity_failed_member_sessions": int((failed & member).sum()),
        "dead_member_sessions_masked": int((dead & member).sum()),
        "low_price_member_sessions_masked": {
            s: int(low[:, c].sum()) for c, s in enumerate(bars.symbols) if low[:, c].any()
        },
    }
    return mask, record


def _cik_tables(args: argparse.Namespace) -> dict[int, list[FiscalYear]]:
    raw = json.loads((args.out / "fsds-fiscal-tables.json").read_text())
    return {int(c): [FiscalYear(**row) for row in rows] for c, rows in raw.items()}


def accruals_matrix(
    tables: dict[int, list[FiscalYear]],
    year_cik: dict[str, dict[str, int | None]],
    symbols: tuple[str, ...],
    dates: np.ndarray,
) -> np.ndarray:
    """(D, S) point-in-time accruals: row d of symbol s uses the fiscal table of the CIK
    assigned to (s, year of d); `factor_matrix` applies the usability and staleness rules."""
    years = np.array([int(str(d)[:4]) for d in dates])
    out = np.full((len(dates), len(symbols)), np.nan)
    cache: dict[int, np.ndarray] = {}
    for col, symbol in enumerate(symbols):
        mapping = {int(y): c for y, c in year_cik.get(symbol, {}).items()}
        for cik in {c for c in mapping.values() if c is not None}:
            if cik not in cache:
                cache[cik] = factor_matrix({"x": tables.get(cik, [])}, ("x",), dates, "accruals")[
                    :, 0
                ]
            rows = np.isin(years, [y for y, c in mapping.items() if c == cik])
            out[rows, col] = cache[cik][rows]
    return out


def _agree(a: float, b: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isnan(a) or math.isnan(b):
        return False
    return abs(a - b) <= AGREE * max(abs(a), abs(b))


def consistency(args: argparse.Namespace, tables: dict[int, list[FiscalYear]]) -> dict:
    """FSDS vs companyfacts fiscal years of the same CIK, paired by representative accession."""
    raw = json.loads(args.fiscal_tables.read_text())
    cf = {s: [FiscalYear(**row) for row in rows] for s, rows in raw.items()}
    ciks = _companyfacts_ciks(args)
    sub, num = read_extracted(args.fsds)
    facts = annual_facts_by_cik(sub, num)
    paired, agreeing, same_end_other_acc, only_cf, after_fsds = 0, 0, 0, 0, 0
    per_component = Counter()
    disagreements = []
    no_fsds = []
    for symbol, years in sorted(cf.items()):
        cik = _companyfacts_cik(args, ciks.get(symbol, []))
        fsds_years = tables.get(cik) if cik is not None else None
        if fsds_years is None and cik is not None and cik in facts:
            fsds_years = fiscal_tables({cik: facts[cik]})[cik]
        if not fsds_years:
            no_fsds.append(symbol)
            continue
        by_acc = {y.accession: y for y in fsds_years}
        ends = {y.end[:7] for y in fsds_years}
        for year in years:
            other = by_acc.get(year.accession)
            if other is None:
                if year.end[:7] in ends:
                    same_end_other_acc += 1
                elif year.filed <= "2022-12-31":
                    only_cf += 1  # filed inside the FSDS window, yet no FSDS fiscal year
                else:
                    after_fsds += 1  # filed after 2022q4: outside the data sets
                continue
            paired += 1
            ok = {c: _agree(year.values[c], other.values[c]) for c in COMPONENTS}
            for c, good in ok.items():
                per_component[c] += int(good)
            if all(ok.values()):
                agreeing += 1
            else:
                disagreements.append(
                    {
                        "symbol": symbol,
                        "end": year.end,
                        "accession": year.accession,
                        "companyfacts": {c: year.values[c] for c in COMPONENTS},
                        "fsds": {c: other.values[c] for c in COMPONENTS},
                    }
                )
    share = agreeing / paired if paired else float("nan")
    return {
        "rule": (
            f"paired by accession; a component agrees within {AGREE:.0%} of the larger "
            "magnitude or both missing; a year agrees when net income, CFO and assets all do"
        ),
        "paired_years": paired,
        "agreeing_years": agreeing,
        "share": share,
        "threshold": AGREE_SHARE,
        "passed": bool(paired and share >= AGREE_SHARE),
        "per_component_share": {
            c: per_component[c] / paired if paired else None for c in COMPONENTS
        },
        "companyfacts_years_same_month_other_accession": same_end_other_acc,
        "companyfacts_years_without_fsds_year_filed_by_2022": only_cf,
        "companyfacts_years_filed_after_2022": after_fsds,
        "symbols_without_fsds": no_fsds,
        "disagreements": disagreements,
    }


def coverage_cmd(args: argparse.Namespace) -> int:
    """Write `<out>/coverage.json` and `<out>/consistency.json` and print them (no returns)."""
    built = _built(args)
    identity = _identity(args)
    bars = load_bars(args.root, built["symbols"], "development")
    mask, record = masks(args, bars, identity)
    tables = _cik_tables(args)
    accruals = accruals_matrix(tables, identity["year_cik"], bars.symbols, bars.dates)
    membership = load_membership(args.root / "membership.json")
    raw = json.loads((args.root / "membership.json").read_text())
    skip = set(json.loads((args.sip / "membership.json").read_text())["counts"]["open_not_current"])
    years_of = np.array([int(str(d)[:4]) for d in bars.dates])
    col = {s: i for i, s in enumerate(bars.symbols)}
    has = np.isfinite(bars.opens)
    value = np.isfinite(accruals)
    verdicts = identity["verdicts"]
    sub, _ = read_extracted(args.fsds)
    filed_years: dict[int, set[int]] = defaultdict(set)
    for cik, filed in zip(sub["cik"].to_pylist(), sub["filed"].to_pylist(), strict=True):
        if cik is not None and filed:
            filed_years[int(cik)].add(int(str(filed)[:4]))
    table = {}
    for year in ALL_YEARS:
        first, last = f"{year}-01-01", f"{year}-12-31"
        members = sorted(
            s
            for s, spells in membership.items()
            if any(sp.start <= last and (sp.end is None or sp.end > first) for sp in spells)
            and not (year >= 2016 and s in skip)
        )
        rows = years_of == year
        with_bars = [s for s in members if s in col and has[rows, col[s]].any()]
        usable = [s for s in members if s in col and (mask[rows, col[s]] & has[rows, col[s]]).any()]
        with_value = [
            s
            for s in members
            if s in col and (mask[rows, col[s]] & has[rows, col[s]] & value[rows, col[s]]).any()
        ]
        failed = sorted(
            r["ticker"] for r in verdicts if r["year"] == year and r["identity"] is False
        )
        unmatched = sorted(
            r["ticker"]
            for r in verdicts
            if r["year"] == year and (r["tiingo_bars"] or r["sip_bars"]) and r["cik"] is None
        )
        # A gap loses data only when a registrant the ticker maps to in another year filed a
        # 10-K inside this year's window; otherwise FSDS has nothing to map (XBRL phase-in,
        # a listing that year, a 10-K missing from the data sets).
        gaps = [
            t
            for t in unmatched
            if any(
                {year - 1, year} & filed_years.get(c, set())
                for c in {c for c in identity["year_cik"].get(t, {}).values() if c is not None}
            )
        ]
        daily_mask = (mask[rows] & has[rows]).sum(axis=1)
        daily_value = (mask[rows] & has[rows] & value[rows]).sum(axis=1)
        snapshot_rows = raw["counts"]["snapshot_rows"].get(str(year))
        table[str(year)] = {
            "snapshot_rows": snapshot_rows,
            "members": len(members),
            "with_bars": len(with_bars),
            "usable_after_mask": len(usable),
            "with_accruals": len(with_value),
            "identity_failed": failed,
            "unmatched_cik": unmatched,
            "unmatched_no_fsds_10k_in_window": [t for t in unmatched if t not in gaps],
            "unmatched_mapping_gap": gaps,
            "mean_daily_mask_names": float(daily_mask.mean()) if rows.any() else 0.0,
            "mean_daily_mask_names_with_accruals": float(daily_value.mean()) if rows.any() else 0.0,
            "min_daily_mask_names_with_accruals": int(daily_value.min()) if rows.any() else 0,
            "missing_bars": [s for s in members if s not in with_bars],
        }
    check = consistency(args, tables)
    write_json_atomic(args.out / "consistency.json", check, indent=2, sort_keys=True)
    result = {
        "coverage": table,
        "exclusions": record,
        "identity_counts": identity["counts"],
        "overlap_failures": built["overlap_failures"],
        "tiingo_missing": built["tiingo_missing"],
        "seam_vs_check_scale": built["seam_vs_check_scale"],
        "symbols": len(bars.symbols),
        "rows": len(bars.dates),
        "first_date": str(bars.dates[0]),
        "last_date": str(bars.dates[-1]),
        "consistency": {k: check[k] for k in ("paired_years", "share", "passed")},
    }
    write_json_atomic(args.out / "coverage.json", result, indent=2, sort_keys=True)
    head = (
        f"{'year':<6}{'rows':>6}{'members':>9}{'w/bars':>8}{'usable':>8}{'accr':>6}"
        f"{'idfail':>7}{'nocik':>6}{'gap':>5}{'d-mask':>8}{'d-accr':>8}{'min':>5}"
    )
    _log(head)
    for year, row in table.items():
        rows_cell = row["snapshot_rows"] if row["snapshot_rows"] else "-"
        _log(
            f"{year:<6}{rows_cell:>6}{row['members']:>9}{row['with_bars']:>8}"
            f"{row['usable_after_mask']:>8}{row['with_accruals']:>6}{len(row['identity_failed']):>7}"
            f"{len(row['unmatched_cik']):>6}{len(row['unmatched_mapping_gap']):>5}"
            f"{row['mean_daily_mask_names']:>8.1f}"
            f"{row['mean_daily_mask_names_with_accruals']:>8.1f}"
            f"{row['min_daily_mask_names_with_accruals']:>5}"
        )
    _log(
        f"exclusions: { {k: v for k, v in record.items() if k != 'low_price_member_sessions_masked'} }"
    )
    _log(
        f"consistency: {json.dumps({k: check[k] for k in ('paired_years', 'agreeing_years', 'share', 'passed', 'per_component_share')})}"
    )
    return 0


# run ---------------------------------------------------------------------------------------


def variant_plan() -> list[tuple[str, dict, str, tuple[int, ...]]]:
    """`(name, config, mode, years)`: the 2 trials, then the controls (not trials).

    Modes: `pit` (whole-panel ranking, then `& mask`; holding restricted to the mask),
    `holding` (every mask name: the PIT holding itself), `current` (current constituents
    only, no mask), `momentum` (momentum 126/21 top 10, whole panel then `& mask`),
    `members` (ranked among mask names only).
    """
    plan = []
    for rule, hold in RULES:
        config = {"method": METHOD, "rule": rule, "top": TOP, "hold": hold, "universe": UNIVERSE}
        plan.append((rule, config, "pit", ALL_YEARS))
    for hold in (63, 21):
        config = {"method": METHOD, "rule": "pit-holding", "top": 0, "hold": hold}
        plan.append(
            (
                f"control-pit-holding-h{hold}",
                config | {"universe": UNIVERSE, "control": True},
                "holding",
                ALL_YEARS,
            )
        )
    for label, years in (("2010-2015", EARLY_YEARS), ("2016-2022", LATE_YEARS)):
        for rule, hold in RULES:
            config = {"method": METHOD, "rule": rule, "top": TOP, "hold": hold}
            config |= {"universe": f"sp500-pit-{label}-tiingo", "control": True}
            plan.append((f"control-{label}-{rule}", config, "pit", years))
    for rule, hold in RULES:
        config = {"method": METHOD, "rule": rule, "top": TOP, "hold": hold}
        config |= {"universe": "current-constituents-2010-2022", "control": True}
        plan.append((f"control-unmasked-current-{rule}", config, "current", ALL_YEARS))
    momentum_config = {"method": METHOD, "rule": "momentum-126-21-top10-h21", "top": 10, "hold": 21}
    momentum_config |= {"universe": UNIVERSE, "control": True}
    plan.append(
        ("control-momentum-126-21-top10-h21-pit-ext", momentum_config, "momentum", ALL_YEARS)
    )
    for rule, hold in RULES:
        config = {"method": METHOD, "rule": rule, "top": TOP, "hold": hold}
        config |= {"universe": UNIVERSE, "ranking": "members", "control": True}
        plan.append((f"control-members-ranked-{rule}", config, "members", ALL_YEARS))
    return plan


AMENDMENT_RULES = (
    ("accruals-top25-h63-pit-ext-tradable", 63),
    ("accruals-top25-h21-pit-ext-tradable", 21),
)


def amendment_plan() -> list[tuple[str, dict, str, tuple[int, ...]]]:
    """Amendment 1 (post-hoc, docs/specs/2026-12-31-accruals-extended-panel-preregistration.md):
    the two tradable-pool trials, then the pre-registered control set re-run on the
    corrected data, each accruals control with the tradable pool. Configs carry
    `amendment: 1` so no variant id collides with a pre-registered one."""
    tag = {"amendment": 1}
    plan = []
    for rule, hold in AMENDMENT_RULES:
        config = {"method": METHOD, "rule": rule, "top": TOP, "hold": hold, "universe": UNIVERSE}
        plan.append((rule, config | {"pool": "tradable"} | tag, "pit", ALL_YEARS))
    for name, config, mode, years in variant_plan():
        if not config.get("control"):
            continue
        extra = dict(tag)
        if mode in ("pit", "members", "current"):
            extra["pool"] = "tradable"
        plan.append((f"{name}-amendment-1", config | extra, mode, years))
    return plan


def _columns(bars: Bars, names: list[str]) -> tuple[Bars, np.ndarray]:
    """Bars restricted to `names` (in bars order) and the column indices."""
    wanted = set(names)
    cols = np.array([i for i, s in enumerate(bars.symbols) if s in wanted])
    sliced = Bars(
        bars.dates,
        *(a[:, cols] for a in (bars.opens, bars.highs, bars.lows, bars.closes, bars.volumes)),
        tuple(bars.symbols[i] for i in cols),
        None if bars.factors is None else bars.factors[:, cols],
    )
    return sliced, cols


def masked_pick_share(picks: np.ndarray, mask: np.ndarray, dates: np.ndarray) -> dict[str, float]:
    """Per year, the share of whole-panel picks that the mask removes."""
    years = np.array([int(str(d)[:4]) for d in dates])
    out = {}
    for year in ALL_YEARS:
        rows = years == year
        total = int(picks[rows].sum())
        kept = int((picks[rows] & mask[rows]).sum())
        out[str(year)] = 1.0 - kept / total if total else float("nan")
    return out


def _ready(args: argparse.Namespace) -> bool:
    """Coverage exists and the FSDS-vs-companyfacts consistency check passed."""
    if not (args.out / "coverage.json").exists():
        print(f"error: {args.out / 'coverage.json'} is missing; run `coverage` first")
        return False
    if not json.loads((args.out / "consistency.json").read_text())["passed"]:
        print("error: the FSDS-vs-companyfacts consistency check failed; no returns computed")
        return False
    return True


def tradable(values: np.ndarray, opens: np.ndarray) -> np.ndarray:
    """`values` with NaN where the name has no bar (no open) on the session: Amendment 1's
    ranking pool, so a name that cannot be traded on the entry day takes no rank."""
    return np.where(np.isfinite(np.asarray(opens, float)), np.asarray(values, float), np.nan)


def run_plan(args: argparse.Namespace, plan, *, ranking_file: str) -> int:
    """Score every variant of `plan`; a variant whose folder already holds a summary is
    skipped unless `--overwrite` (the pre-registered artifacts are never replaced by a
    later run on corrected data)."""
    built = _built(args)
    identity = _identity(args)
    bars = load_bars(args.root, built["symbols"], "development")
    mask, _ = masks(args, bars, identity)
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    tables = _cik_tables(args)
    accruals = accruals_matrix(tables, identity["year_cik"], bars.symbols, bars.dates)
    current, cols = _columns(bars, built["current"])
    pools = {"all": accruals, "tradable": tradable(accruals, bars.opens)}
    pct = {k: factor_percentile(v, "accruals") for k, v in pools.items()}
    current_pct = {k: factor_percentile(v[:, cols], "accruals") for k, v in pools.items()}
    whole = {k: top_picks(v, TOP) for k, v in pct.items()}
    share = {k: masked_pick_share(v, mask, bars.dates) for k, v in whole.items()}
    write_json_atomic(
        args.out / ranking_file,
        {
            "ranking": "whole panel (pool), then & mask (family H trial mode)",
            "masked_pick_share": share,
        },
        indent=2,
    )
    _log(f"{len(bars.symbols)} symbols, {len(bars.dates)} rows {bars.dates[0]}..{bars.dates[-1]}")
    _log(f"share of whole-panel picks removed by the mask: {share}")
    for name, config, mode, years in plan:
        if (args.out / variant_id(config) / "summary.json").exists() and not args.overwrite:
            _log(f"{name}: already scored ({variant_id(config)}); skipped")
            continue
        hold = config["hold"]
        pool = config.get("pool", "all")
        panel, cost, universe = bars, spreads, mask
        if mode == "pit":
            picks = whole[pool] & mask
        elif mode == "holding":
            picks = mask & np.isfinite(bars.opens)
        elif mode == "members":
            picks = top_picks(np.where(mask, pct[pool], np.nan), TOP)
        elif mode == "momentum":
            picks = momentum(bars, MOMENTUM) & mask
        else:  # current constituents, no mask
            panel, cost, universe = current, spreads[cols], None
            picks = top_picks(current_pct[pool], TOP)
        folds, daily, dates = evaluate_variant(
            panel, cost, picks, hold=hold, universe=universe, years=years
        )
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=hold, per_fold_3x=False
        )
        _log(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} sharpe={summary['mean_sharpe']:.2f} "
            f"passed={summary['passed']}"
        )
    return 0


def run(args: argparse.Namespace) -> int:
    """Score the pre-registered trials and controls (coverage and consistency first)."""
    if not _ready(args):
        return 2
    return run_plan(args, variant_plan(), ranking_file="ranking.json")


def run_amendment(args: argparse.Namespace) -> int:
    """Score Amendment 1 (post-hoc): the two tradable-pool trials and their controls."""
    if not _ready(args):
        return 2
    return run_plan(args, amendment_plan(), ranking_file="ranking-amendment-1.json")


def picks_cmd(args: argparse.Namespace) -> int:
    """Post-hoc descriptive count (no returns; not a trial or control): per year, why the mask
    removes whole-panel accruals picks (no bar that day, a bar but not a member, a member
    masked by identity/dead/price rules) and how many names a day remain. Writes
    `<out>/pick-diagnostic.json`."""
    built = _built(args)
    identity = _identity(args)
    bars = load_bars(args.root, built["symbols"], "development")
    mask, _ = masks(args, bars, identity)
    accruals = accruals_matrix(_cik_tables(args), identity["year_cik"], bars.symbols, bars.dates)
    picks = top_picks(factor_percentile(accruals, "accruals"), TOP)
    member = member_mask(load_membership(args.root / "membership.json"), bars.symbols, bars.dates)
    has = np.isfinite(bars.opens)
    years = np.array([int(str(d)[:4]) for d in bars.dates])
    out = {}
    for year in ALL_YEARS:
        rows = years == year
        p = picks[rows]
        total = max(int(p.sum()), 1)
        removed = p & ~mask[rows]
        out[str(year)] = {
            "picks_per_day": round(int(p.sum()) / rows.sum(), 1),
            "kept_per_day": round(int((p & mask[rows]).sum()) / rows.sum(), 1),
            "removed_no_bar": round(int((removed & ~has[rows]).sum()) / total, 3),
            "removed_bar_not_member": round(
                int((removed & has[rows] & ~member[rows]).sum()) / total, 3
            ),
            "removed_member_masked": round(
                int((removed & has[rows] & member[rows]).sum()) / total, 3
            ),
        }
    write_json_atomic(args.out / "pick-diagnostic.json", out, indent=2)
    for year, row in out.items():
        _log(f"{year} {row}")
    return 0


def identity_diff(args: argparse.Namespace) -> int:
    """Amendment 1's identity and CIK corrections, counted (no returns): member years whose
    identity verdict or CIK changed between `identity-prereg.json` and `identity.json`, and
    the pre-registered trial's picks (whole panel, all names, then & mask) that change.
    Writes `<out>/identity-diff.json`."""
    old = json.loads((args.prereg_dir / "identity.json").read_text())
    new = _identity(args)
    before = {(r["ticker"], r["year"]): r for r in old["verdicts"]}
    after = {(r["ticker"], r["year"]): r for r in new["verdicts"]}
    flips = sorted(
        f"{t} {y}: {before[(t, y)]['identity']} -> {after[(t, y)]['identity']}"
        for t, y in after
        if (t, y) in before and before[(t, y)]["identity"] != after[(t, y)]["identity"]
    )
    cik_changes = sorted(
        f"{s} {y}: {old['year_cik'].get(s, {}).get(y)} -> {c}"
        for s, years in new["year_cik"].items()
        for y, c in years.items()
        if old["year_cik"].get(s, {}).get(y) != c
    )
    built = _built(args)
    bars = load_bars(args.root, built["symbols"], "development")
    raw_old = json.loads((args.prereg_dir / "fsds-fiscal-tables.json").read_text())
    tables_old = {int(c): [FiscalYear(**row) for row in rows] for c, rows in raw_old.items()}
    picks = {}
    for label, ident, tables in (("before", old, tables_old), ("after", new, _cik_tables(args))):
        mask, _ = masks(args, bars, ident)
        accruals = accruals_matrix(tables, ident["year_cik"], bars.symbols, bars.dates)
        picks[label] = top_picks(factor_percentile(accruals, "accruals"), TOP) & mask
        if label == "after":  # Amendment 1's pool on the corrected data
            pool = tradable(accruals, bars.opens)
            picks["tradable"] = top_picks(factor_percentile(pool, "accruals"), TOP) & mask
    years = np.array([int(str(d)[:4]) for d in bars.dates])
    changed = picks["before"] != picks["after"]
    per_year = {
        str(y): {
            "pick_cells_changed": int(changed[years == y].sum()),
            "picks_before": int(picks["before"][years == y].sum()),
            "picks_after": int(picks["after"][years == y].sum()),
            "picks_tradable_pool": int(picks["tradable"][years == y].sum()),
            "sessions": int((years == y).sum()),
        }
        for y in ALL_YEARS
    }
    result = {
        "identity_flips": flips,
        "cik_changes": cik_changes,
        "pre_registered_pick_changes": per_year,
    }
    write_json_atomic(args.out / "identity-diff.json", result, indent=2)
    _log(f"identity flips {len(flips)}: {flips[:30]}")
    _log(f"CIK changes {len(cik_changes)}: {cik_changes[:30]}")
    for y, row in per_year.items():
        _log(f"{y} {row}")
    return 0


# summarize ---------------------------------------------------------------------------------


def comparison(out: Path, trials: int) -> list[dict]:
    """Every variant with its DSR at `trials`, in plan order."""
    by_name = {}
    for path in sorted(Path(out).iterdir()):
        ready = (path / "summary.json").exists() and (path / "config.json").exists()
        if ready and json.loads((path / "config.json").read_text()).get("method") == METHOD:
            by_name[json.loads((path / "summary.json").read_text())["name"]] = path
    rows = []
    for name, config, mode, _ in [*variant_plan(), *amendment_plan()]:
        if name not in by_name:
            continue
        s = json.loads((by_name[name] / "summary.json").read_text())
        rows.append(
            {
                "name": name,
                "mode": mode,
                "trial": not config.get("control", False),
                "amendment": config.get("amendment", 0),
                "trades": s["trades"],
                "net_bp": s["net_bp"],
                "excess_bp": s["excess_bp"],
                "ci_low_bp": s["ci_low"] * 1e4,
                "ci_high_bp": s["ci_high"] * 1e4,
                "net_bp_3x": s["net_bp_3x"],
                "sharpe": s["mean_sharpe"],
                "dsr": deflated_sharpe(s["mean_sharpe"], trials, s["days"]),
                "passed": s["passed"],
                "fold_excess_bp": s["fold_excess_bp"],
            }
        )
    return rows


def _table(rows: list[dict]) -> str:
    head = (
        f"{'name':<58}{'trades':>8}{'net bp':>9}{'excess':>9}{'CI low':>9}{'CI high':>9}"
        f"{'3x bp':>8}{'Sharpe':>8}{'DSR':>6} pass"
    )
    lines = [head]
    for r in rows:
        lines.append(
            f"{r['name']:<58}{r['trades']:>8}{r['net_bp']:>+9.1f}{r['excess_bp']:>+9.1f}"
            f"{r['ci_low_bp']:>+9.1f}{r['ci_high_bp']:>+9.1f}{r['net_bp_3x']:>+8.1f}"
            f"{r['sharpe']:>8.2f}{r['dsr']:>6.2f} {'pass' if r['passed'] else 'fail'}"
        )
    return "\n".join(lines)


def summarize(args: argparse.Namespace) -> int:
    """Score the 2 trials, print the comparison and per-year excess, write comparison.json."""
    result = wave2_summarize(
        args.out,
        method=METHOD,
        expected=args.expected,
        ledger=args.record,
        record=args.record is not None,
        pbo_per_session=True,
    )
    rows = comparison(args.out, result["trials"])
    write_json_atomic(
        args.out / "comparison.json",
        {"trials": result["trials"], "pbo": result["pbo"], "rows": rows},
        indent=2,
    )
    print(_table(rows))
    print(
        f"trials={result['trials']} pbo={result['pbo']} complete={result['complete']} "
        "(PBO over 2 trials is not estimable; reported as such)"
    )
    for r in rows:
        if r["trial"]:
            cells = " ".join(f"{y}:{v:+.0f}" for y, v in sorted(r["fold_excess_bp"].items()))
            print(f"per-year excess bp {r['name']}: {cells}")
    for v in result["variants"].values():
        verdict = (
            "candidate"
            if v["passed"] and v["deflated_sharpe"] >= 0.9
            else ("pass below the gate" if v["passed"] else "fail")
        )
        print(f"{v['name']}: DSR {v['deflated_sharpe']:.2f} verdict={verdict}")
    text = controls_table(result)
    if text:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with build, identity, coverage, run and summarize."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    out = Path("artifacts/accruals-ext")
    handlers = (
        ("build", build),
        ("identity", identity_cmd),
        ("coverage", coverage_cmd),
        ("run", run),
        ("run-amendment", run_amendment),
        ("picks", picks_cmd),
        ("identity-diff", identity_diff),
    )
    for name, handler in handlers:
        cmd = sub.add_parser(name)
        cmd.set_defaults(handler=handler)
        cmd.add_argument("--root", type=Path, default=Path("data/tiingo-long"))
        cmd.add_argument("--sip", type=Path, default=Path("data/ml-broad"))
        cmd.add_argument("--tiingo", type=Path, default=Path("data/tiingo"))
        cmd.add_argument("--holdings", type=Path, default=Path("data/kaggle-history/spy-holdings"))
        cmd.add_argument("--fsds", type=Path, default=Path("data/fsds"))
        cmd.add_argument("--earnings", type=Path, default=Path("data/earnings"))
        cmd.add_argument(
            "--fiscal-tables", type=Path, default=Path("artifacts/fundamentals/fiscal-tables.json")
        )
        cmd.add_argument(
            "--overrides", type=Path, default=Path("configs/accruals-ext-overrides.json")
        )
        cmd.add_argument("--symbols-file", type=Path, default=Path("configs/sp500-2026-12-26.txt"))
        cmd.add_argument("--out", type=Path, default=out)
        cmd.add_argument("--half-spread-default", type=float, default=5.0)
        cmd.add_argument(
            "--overwrite", action="store_true", help="rescore variants that already have a summary"
        )
        cmd.add_argument(
            "--prereg-dir",
            type=Path,
            default=out,
            help="pre-registered identity.json and fsds-fiscal-tables.json (identity-diff)",
        )

    summ = sub.add_parser("summarize")
    summ.set_defaults(handler=summarize)
    summ.add_argument("--out", type=Path, default=out)
    summ.add_argument("--expected", type=int, default=EXPECTED)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file (controller)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
