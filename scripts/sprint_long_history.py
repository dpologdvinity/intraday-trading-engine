"""Family I: extended-history momentum re-test on a survivorship-reduced panel 2001-2022.

Implements docs/specs/2026-12-31-extended-history-preregistration.md (data in
`hft.ml.long_history`). Development only: the long root holds no file after 2022.

* `download`: fetch both Kaggle datasets with the Kaggle CLI (skipped when the zip is
  already there), unzip them and write `data/kaggle-history/manifest.json` (sha256 of the
  zips, file counts, download date, licence).
* `build`: stitch Kaggle (through 2015) and SIP (from 2016) bars for the union of the
  current constituents and every 2000-2015 snapshot member into `data/kaggle-history/ml-long`
  in the `data/ml-broad` layout (`1Day`, `1DayRaw`, `calendar.json`, `membership.json`)
  plus `build.json` (matches, overlap checks, failures, calendar check).
* `coverage`: BEFORE any return: per year 2000-2022 members, members with usable bars and
  the share; exclusions (overlap failures, successor-mapped snapshot rows, the sprint-2
  identity rules); writes `<out>/coverage.json`. Reads volumes and closes only.
* `run`: the 2 trials (momentum 126/21 top 10 hold 21, top 25 hold 63, picks & PIT mask,
  holding restricted to the mask) with folds by calendar year 2001-2022, and the controls.
* `summarize`: `wave2_summarize` (method `long_history`, expected 2, per-session PBO, which
  is not meaningful with two trials), the comparison table and per-year excess.
  `--record LEDGER` appends the 2 ledger rows once; the controller does that.

    taskset -c 0-3,6-9 .venv/bin/python scripts/sprint_long_history.py download
    taskset -c 0-3,6-9 .venv/bin/python scripts/sprint_long_history.py build
    taskset -c 0-3,6-9 .venv/bin/python scripts/sprint_long_history.py coverage
    taskset -c 0-3,6-9 .venv/bin/python scripts/sprint_long_history.py run
    .venv/bin/python scripts/sprint_long_history.py summarize
"""

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ideas.signals import Bars, momentum
from hft.ml.earnings_broad import evaluate_variant
from hft.ml.evaluate import deflated_sharpe
from hft.ml.long_history import (
    ANCHOR_YEARS,
    HOLDINGS_DATASET,
    KAGGLE_END,
    OVERLAP,
    PRICES_DATASET,
    SNAPSHOT_YEARS,
    SWITCH,
    best_match,
    kaggle_ticker,
    low_price_member_mask,
    membership_intervals,
    overlap_check,
    overlap_matrix,
    read_kaggle,
    read_sip,
    read_snapshot,
    session_dates,
    snapshot_membership,
    stitch,
    write_calendar,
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
    zero_volume_stretches,
)
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import controls_table, wave2_summarize, write_json_atomic, write_variant

METHOD = "long_history"
EXPECTED = 2
UNIVERSE = "sp500-pit-2001-2022"
ALL_YEARS = tuple(range(2001, 2023))
EARLY_YEARS = tuple(range(2001, 2016))
LATE_YEARS = tuple(range(2016, 2023))
COVERAGE_YEARS = tuple(range(2000, 2023))
# (rule name, top, hold) of the two pre-registered trials.
RULES = (
    ("momentum-126-21-top10-h21-pit-long", 10, 21),
    ("momentum-126-21-top25-h63-pit-long", 25, 63),
)
LOOKBACK, SKIP = 126, 21
BASE = Path("data/kaggle-history")
LICENCE = (
    "Both datasets are published on Kaggle under CC0-1.0 (public domain); stored locally, "
    "never committed."
)


# download --------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    """Hex sha256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(args: argparse.Namespace) -> int:
    """Fetch (if missing), unzip and write the manifest; nonzero exit when a fetch fails."""
    entries = {}
    for name, dataset in (("prices", PRICES_DATASET), ("spy-holdings", HOLDINGS_DATASET)):
        folder = args.base / name
        folder.mkdir(parents=True, exist_ok=True)
        zips = sorted(folder.glob("*.zip"))
        if not zips:
            done = subprocess.run(
                [str(args.kaggle), "datasets", "download", "-p", str(folder), dataset],
                check=False,
            )
            zips = sorted(folder.glob("*.zip"))
            if done.returncode or not zips:
                print(f"error: Kaggle download of {dataset} failed")
                return 2
        extracted = folder / "extracted"
        if not extracted.exists():
            with zipfile.ZipFile(zips[0]) as archive:
                archive.extractall(extracted)
        files = [p for p in extracted.rglob("*") if p.is_file()]
        entries[name] = {
            "dataset": dataset,
            "zip": zips[0].name,
            "sha256": _sha256(zips[0]),
            "bytes": zips[0].stat().st_size,
            "files": len(files),
            "files_by_folder": dict(Counter(str(p.parent.relative_to(extracted)) for p in files)),
        }
    manifest = {
        "downloaded": args.date,
        "licence": LICENCE,
        "datasets": entries,
        "notes": (
            "prices: Data/Stocks/<ticker>.us.txt used (Stocks/ is a duplicate copy); "
            "split- and dividend-adjusted as of 2017-11-10. holdings: <year>.csv, "
            "Company,Weight,Ticker as of September 30; tickers are current/successor tickers."
        ),
    }
    write_json_atomic(args.base / "manifest.json", manifest, indent=2, sort_keys=True)
    for name, entry in entries.items():
        print(f"{name}: {entry['zip']} sha256 {entry['sha256'][:16]}... files {entry['files']}")
    return 0


# build -------------------------------------------------------------------------------------


def _snapshots(base: Path) -> dict[int, list[tuple[str, str]]]:
    """Holdings rows of the snapshot years and the anchor years (names only)."""
    folder = base / "spy-holdings" / "extracted"
    return {
        y: read_snapshot(folder / f"{y}.csv")
        for y in (*SNAPSHOT_YEARS, *ANCHOR_YEARS)
        if (folder / f"{y}.csv").exists()
    }


def build(args: argparse.Namespace) -> int:
    """Stitch the union of symbols into the long root; write build.json."""
    stocks = args.base / "prices" / "extracted" / "Data" / "Stocks"
    if not stocks.is_dir():
        print(f"error: {stocks} is missing; run `download` first")
        return 2
    snaps = snapshot_membership(_snapshots(args.base))
    current = [s for s in read_symbol_file(args.symbols_file) if (args.sip / "1Day" / s).is_dir()]
    union = sorted(set(current) | set(snaps.years))
    print(f"current {len(current)}, snapshot members {len(snaps.years)}, union {len(union)}")

    files = {}
    for path in sorted(stocks.glob("*.us.txt")):
        series = read_kaggle(path)
        if len(series.dates):
            files[path.name[: -len(".us.txt")]] = series
    counts = Counter(d for s in files.values() for d in s.dates.tolist())
    sessions = session_dates(counts)
    keep = np.array(sessions, dtype="U10")
    for stem, series in list(files.items()):
        on = np.isin(series.dates, keep)
        files[stem] = type(series)(*(np.asarray(a)[on] for a in series))
    dropped_dates = sorted(set(counts) - set(sessions))
    print(
        f"kaggle files {len(files)}, sessions {len(sessions)}, dropped dates {len(dropped_dates)}"
    )

    sip_cal = json.loads((args.sip / "calendar.json").read_text())
    overlap_days = np.array(
        [r["session_id"] for r in sip_cal if OVERLAP[0] <= r["session_id"] <= OVERLAP[1]], "U10"
    )
    stems, matrix = overlap_matrix(files, overlap_days)

    args.root.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict] = {}
    claimed: dict[str, str] = {}
    failures = []
    for symbol in union:
        sip, sip_raw = read_sip(args.sip, symbol) if symbol in current else (None, None)
        stem = kaggle_ticker(symbol)
        entry: dict = {"current": symbol in current, "same_ticker_file": stem in files}
        kaggle, scale = None, 1.0
        if sip is not None:
            result = overlap_check(files[stem], sip) if stem in files else None
            if result is not None:
                entry["same_ticker_check"] = result.__dict__
            if result is not None and result.passed:
                kaggle, scale, entry["kaggle_file"] = files[stem], result.scale, stem
            else:
                aligned = np.full(len(overlap_days), np.nan)
                _, oi, si = np.intersect1d(overlap_days, sip.dates, return_indices=True)
                aligned[oi] = sip.c[si]
                found, share = best_match(aligned, stems, matrix)
                if found is not None:
                    check = overlap_check(files[found], sip)
                    kaggle, scale, entry["kaggle_file"] = files[found], check.scale, found
                    entry["matched_by_series"] = {"file": found, "share_within": share}
                elif result is not None:
                    failures.append(symbol)
                    entry["overlap_failure"] = True
        elif stem in files:
            kaggle, entry["kaggle_file"] = files[stem], stem
        used = entry.get("kaggle_file")
        if used is not None and used in claimed and kaggle is not None:
            # One Kaggle history must not stand for two symbols: the first (sorted) keeps it.
            entry["duplicate_of"] = claimed[used]
            kaggle = None
            del entry["kaggle_file"]
        elif used is not None:
            claimed[used] = symbol
        if kaggle is not None and not len(kaggle.window("0000-00-00", KAGGLE_END).dates):
            kaggle = None  # listed after 2015: nothing to stitch
        stitched = stitch(kaggle, sip, sip_raw, scale)
        entry["scale"] = scale
        entry["sources"] = stitched.sources
        if stitched.sources:
            write_symbol(args.root, symbol, stitched, args.sip if sip is not None else None)
        report[symbol] = entry

    calendar_check = write_calendar(args.root, sessions, args.sip / "calendar.json")
    later = load_membership(args.sip / "membership.json")
    intervals = membership_intervals(snaps.years, later)
    save_membership(
        args.root / "membership.json",
        {s: v for s, v in intervals.items()},
        fetched=datetime.now(UTC).date().isoformat(),
        source=(
            "2000-2015: SPY holdings snapshots (September 30), member for the whole calendar "
            f"year of each snapshot ({HOLDINGS_DATASET}); from {SWITCH}: "
            f"{args.sip / 'membership.json'} (Wikipedia)."
        ),
        counts={
            "snapshot_rows": snaps.rows_per_year,
            "snapshot_member_tickers": {
                y: sum(1 for v in snaps.years.values() if y in v) for y in SNAPSHOT_YEARS
            },
            "rejected_rows": snaps.rejected,
        },
    )
    written = sorted(s for s, e in report.items() if e["sources"])
    summary = {
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "union": len(union),
        "written": len(written),
        "symbols": written,
        "current": current,
        "kaggle_sessions": len(sessions),
        "kaggle_dropped_dates": dropped_dates,
        "calendar_check": calendar_check,
        "overlap_failures": failures,
        "matched_by_series": {
            s: e["matched_by_series"]["file"] for s, e in report.items() if "matched_by_series" in e
        },
        "duplicates": {s: e["duplicate_of"] for s, e in report.items() if "duplicate_of" in e},
        "current_without_kaggle": sorted(
            s for s, e in report.items() if e["current"] and "kaggle" not in e["sources"]
        ),
        "symbols_detail": report,
    }
    write_json_atomic(args.root / "build.json", summary, indent=2, sort_keys=True)
    print(f"written {len(written)} symbols; overlap failures {len(failures)}: {failures}")
    print(f"matched by series: {summary['matched_by_series']}")
    print(f"duplicates: {summary['duplicates']}")
    print(f"calendar check (overlap): {calendar_check}")
    return 0


# coverage ----------------------------------------------------------------------------------


def _built(args: argparse.Namespace) -> dict:
    """The long root's build.json."""
    path = args.root / "build.json"
    if not path.exists():
        raise SystemExit(f"error: {path} is missing; run `build` first")
    return json.loads(path.read_text())


def _rows_from(bars: Bars, first: str) -> Bars:
    """Rows of `bars` dated `first` or later."""
    keep = np.asarray(bars.dates).astype("U10") >= first
    return Bars(
        bars.dates[keep],
        *(a[keep] for a in (bars.opens, bars.highs, bars.lows, bars.closes, bars.volumes)),
        bars.symbols,
        None if bars.factors is None else bars.factors[keep],
    )


def masks(args: argparse.Namespace, bars: Bars, built: dict) -> tuple[np.ndarray, dict]:
    """The PIT mask and its exclusion record.

    Mask = member on the session & not excluded entirely & not a dead bar (zero-volume
    stretch + 20 sessions) & not a pre-2016 member session with a split-adjusted close
    below $1. Excluded entirely: the sprint-2 rule (a traded close below $1) on the SIP
    years 2016-2022, where traded prices are known.
    """
    membership = load_membership(args.root / "membership.json")
    member = member_mask(membership, bars.symbols, bars.dates)
    late = _rows_from(bars, SWITCH)
    suspects = ticker_reuse_suspects(late)
    excluded = sorted(s for s, i in suspects.items() if i["min_traded_close"] < MIN_MEMBER_PRICE)
    dead = dead_bar_mask(bars)
    low = low_price_member_mask(bars.closes * bars.factors, bars.dates, member)
    mask = pit_mask(membership, bars, excluded, dead=dead | low)
    stretches = zero_volume_stretches(bars)
    record = {
        "excluded_sip_traded_close_below_1": excluded,
        "sip_suspects": suspects,
        "zero_volume_stretches": {
            s: [{"first": str(bars.dates[a]), "last": str(bars.dates[b])} for a, b in runs]
            for s, runs in stretches.items()
        },
        "dead_member_sessions_masked": {
            s: int((dead[:, c] & member[:, c]).sum())
            for c, s in enumerate(bars.symbols)
            if (dead[:, c] & member[:, c]).any()
        },
        "low_price_member_sessions_masked": {
            s: int(low[:, c].sum()) for c, s in enumerate(bars.symbols) if low[:, c].any()
        },
        "overlap_failures": built["overlap_failures"],
    }
    return mask, record


def coverage_cmd(args: argparse.Namespace) -> int:
    """Write `<out>/coverage.json` and print the per-year table (no returns)."""
    built = _built(args)
    raw = json.loads((args.root / "membership.json").read_text())
    membership = load_membership(args.root / "membership.json")
    bars = load_bars(args.root, built["symbols"], "development")
    mask, record = masks(args, bars, built)
    years_of = np.array([int(d[:4]) for d in bars.dates])
    col = {s: i for i, s in enumerate(bars.symbols)}
    has = np.isfinite(bars.opens)
    skip = set(json.loads((args.sip / "membership.json").read_text())["counts"]["open_not_current"])
    table = {}
    for year in COVERAGE_YEARS:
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
        snapshot_rows = raw["counts"]["snapshot_rows"].get(str(year))
        rejected = len(raw["counts"]["rejected_rows"].get(str(year), []))
        denominator = snapshot_rows if snapshot_rows else len(members)
        table[str(year)] = {
            "snapshot_rows": snapshot_rows,
            "rejected_rows": rejected if snapshot_rows else None,
            "member_tickers": len(members),
            "with_bars": len(with_bars),
            "usable": len(usable),
            "share_usable": len(usable) / denominator if denominator else float("nan"),
            "share_basis": "snapshot company rows" if snapshot_rows else "member tickers",
            "missing": [s for s in members if s not in with_bars],
        }
    result = {
        "built": built["built"],
        "coverage": table,
        "exclusions": record,
        "rejected_snapshot_rows": raw["counts"]["rejected_rows"],
        "matched_by_series": built["matched_by_series"],
        "duplicates": built["duplicates"],
        "current_without_kaggle": built["current_without_kaggle"],
        "calendar_check": built["calendar_check"],
        "kaggle_dropped_dates": built["kaggle_dropped_dates"],
        "symbols": len(bars.symbols),
        "rows": len(bars.dates),
        "first_date": str(bars.dates[0]),
        "last_date": str(bars.dates[-1]),
    }
    write_json_atomic(args.out / "coverage.json", result, indent=2, sort_keys=True)
    print(
        f"{'year':<6}{'rows':>6}{'rejected':>9}{'members':>9}{'w/ bars':>9}{'usable':>8}{'share':>7}"
    )
    for year, row in table.items():
        rows_cell = row["snapshot_rows"] if row["snapshot_rows"] else "-"
        rej_cell = row["rejected_rows"] if row["rejected_rows"] is not None else "-"
        print(
            f"{year:<6}{rows_cell:>6}{rej_cell:>9}{row['member_tickers']:>9}"
            f"{row['with_bars']:>9}{row['usable']:>8}{row['share_usable']:>7.2f}"
        )
    print(f"overlap failures: {record['overlap_failures']}")
    print(
        f"excluded entirely (SIP traded close < $1): {record['excluded_sip_traded_close_below_1']}"
    )
    print(f"zero-volume stretches: {len(record['zero_volume_stretches'])} symbols")
    print(f"dead member sessions masked: {sum(record['dead_member_sessions_masked'].values())}")
    low = record["low_price_member_sessions_masked"]
    print(f"pre-2016 member sessions below $1 masked: {sum(low.values())} in {len(low)} symbols")
    return 0


# run ---------------------------------------------------------------------------------------


def variant_plan() -> list[tuple[str, dict, str, tuple[int, ...]]]:
    """`(name, config, mode, years)`: the 2 trials, then the controls (not trials).

    Modes: `pit` (picks & mask, holding restricted to the mask), `members` (ranked among
    mask names only), `holding` (every masked name, the PIT holding itself), `current`
    (current constituents only, no mask).
    """
    plan = []
    for rule, top, hold in RULES:
        config = {"method": METHOD, "rule": rule, "top": top, "hold": hold, "universe": UNIVERSE}
        plan.append((rule, config, "pit", ALL_YEARS))
    holding = {"method": METHOD, "rule": "pit-holding", "top": 0, "hold": 21}
    plan.append(
        (
            "control-pit-holding-h21",
            holding | {"universe": UNIVERSE, "control": True},
            "holding",
            ALL_YEARS,
        )
    )
    for label, years, universe in (
        ("2001-2015", EARLY_YEARS, "sp500-pit-2001-2015"),
        ("2016-2022", LATE_YEARS, "sp500-pit-2016-2022"),
    ):
        for rule, top, hold in RULES:
            config = {"method": METHOD, "rule": rule, "top": top, "hold": hold}
            config |= {"universe": universe, "control": True}
            plan.append((f"control-{label}-{rule}", config, "pit", years))
    for rule, top, hold in RULES:
        config = {"method": METHOD, "rule": rule, "top": top, "hold": hold}
        config |= {"universe": "current-constituents-2001-2022", "control": True}
        plan.append((f"control-unmasked-current-{rule}", config, "current", ALL_YEARS))
    for rule, top, hold in RULES:
        config = {"method": METHOD, "rule": rule, "top": top, "hold": hold}
        config |= {"universe": UNIVERSE, "ranking": "members", "control": True}
        plan.append((f"control-members-ranked-{rule}", config, "members", ALL_YEARS))
    return plan


def _columns(bars: Bars, names: list[str]) -> tuple[Bars, np.ndarray]:
    """Bars restricted to `names` (in bars order) and the column indices."""
    cols = np.array([i for i, s in enumerate(bars.symbols) if s in set(names)])
    sliced = Bars(
        bars.dates,
        *(a[:, cols] for a in (bars.opens, bars.highs, bars.lows, bars.closes, bars.volumes)),
        tuple(bars.symbols[i] for i in cols),
        None if bars.factors is None else bars.factors[:, cols],
    )
    return sliced, cols


def run(args: argparse.Namespace) -> int:
    """Score the trials and controls; coverage must exist first."""
    if not (args.out / "coverage.json").exists():
        print(f"error: {args.out / 'coverage.json'} is missing; run `coverage` first")
        return 2
    built = _built(args)
    bars = load_bars(args.root, built["symbols"], "development")
    mask, _ = masks(args, bars, built)
    spreads = universe_half_spreads(bars.symbols, args.half_spread_default)
    current, cols = _columns(bars, built["current"])
    current_spreads = spreads[cols]
    print(f"{len(bars.symbols)} symbols, {len(bars.dates)} rows {bars.dates[0]}..{bars.dates[-1]}")
    for name, config, mode, years in variant_plan():
        hold = config["hold"]
        params = {"lookback": LOOKBACK, "skip": SKIP, "top": config["top"]}
        panel, cost, universe = bars, spreads, mask
        if mode == "pit":
            picks = momentum(bars, params) & mask
        elif mode == "members":
            picks = momentum(bars._replace(opens=np.where(mask, bars.opens, np.nan)), params)
        elif mode == "holding":
            picks = mask & np.isfinite(bars.opens)
        else:  # current constituents, no mask
            panel, cost, universe = current, current_spreads, None
            picks = momentum(current, params)
        folds, daily, dates = evaluate_variant(
            panel, cost, picks, hold=hold, universe=universe, years=years
        )
        summary = write_variant(
            args.out, name, config, folds, daily, dates, hold=hold, per_fold_3x=False
        )
        print(
            f"{name} trades={summary['trades']} net_bp={summary['net_bp']:+.1f} "
            f"excess_bp={summary['excess_bp']:+.1f} sharpe={summary['mean_sharpe']:.2f} "
            f"passed={summary['passed']}",
            flush=True,
        )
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
    for name, config, mode, _ in variant_plan():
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
                "fold_excess_bp": s["fold_excess_bp"],
            }
        )
    return rows


def _table(rows: list[dict]) -> str:
    """Plain-text comparison table."""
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
        "(PBO over 2 trials is not meaningful; treat it as not estimable)"
    )
    for r in rows:
        if r["trial"]:
            cells = " ".join(f"{y}:{v:+.0f}" for y, v in sorted(r["fold_excess_bp"].items()))
            print(f"per-year excess bp {r['name']}: {cells}")
    for v in result["variants"].values():
        print(f"{v['name']}: DSR {v['deflated_sharpe']:.2f} candidate={v['candidate']}")
    text = controls_table(result)
    if text:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with download, build, coverage, run and summarize."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    out = Path("artifacts/sprint-i")
    root = BASE / "ml-long"
    sip = Path("data/ml-broad")

    dl = sub.add_parser("download")
    dl.set_defaults(handler=download)
    dl.add_argument("--base", type=Path, default=BASE)
    dl.add_argument("--kaggle", type=Path, default=Path("tmp/kaggle-venv/bin/kaggle"))
    dl.add_argument("--date", default=datetime.now(UTC).date().isoformat())

    for name, handler in (("build", build), ("coverage", coverage_cmd), ("run", run)):
        cmd = sub.add_parser(name)
        cmd.set_defaults(handler=handler)
        cmd.add_argument("--base", type=Path, default=BASE)
        cmd.add_argument("--root", type=Path, default=root)
        cmd.add_argument("--sip", type=Path, default=sip)
        cmd.add_argument("--symbols-file", type=Path, default=Path("configs/sp500-2026-12-26.txt"))
        cmd.add_argument("--out", type=Path, default=out)
        cmd.add_argument("--half-spread-default", type=float, default=5.0)

    summ = sub.add_parser("summarize")
    summ.set_defaults(handler=summarize)
    summ.add_argument("--out", type=Path, default=out)
    summ.add_argument("--expected", type=int, default=EXPECTED)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
