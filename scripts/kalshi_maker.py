"""Family N: Kalshi maker-side replay (passive bids held to settlement), scored once.

Pre-registration: docs/specs/2027-01-02-kalshi-maker-preregistration.md. The cache and its
download live in `hft/ml/kalshi_history.py`; the policy, fill models and statistics in
`hft/ml/kalshi_maker.py`. Research only: public GET requests, no key, no orders.

    taskset -c 0-3,6-9 .venv/bin/python scripts/kalshi_maker.py download
    .venv/bin/python scripts/kalshi_maker.py universe      # counts per category and year
    taskset -c 0-3,6-9 .venv/bin/python scripts/kalshi_maker.py run
    .venv/bin/python scripts/kalshi_maker.py summarize --expected 5
    .venv/bin/python scripts/kalshi_maker.py summarize --expected 5 --record PATH

`download` reads only the development window 2021-07-01..2024-06-30 (UTC days): the
historical cutoff, the series list, every trade of every day, then the traded markets and
their events. `run` writes `artifacts/kalshi-maker/<trial>/` and `summary.json`;
`summarize` recomputes the trial count at the ledger (`ledger_trials() + 5`, not counting
this family's rows already there), the DSRs and candidate flags, prints the tables and,
with `--record`, appends one ledger row per trial (controls never), skipping recorded ids.
The controller records once; agents never pass the real ledger to `--record`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from hft.ideas.harness import append_ledger_row, ledger_trials
from hft.ml import kalshi_history as kh
from hft.ml import kalshi_maker as km
from hft.ml.wave2 import LEDGER, variant_id

HISTORY = ROOT / "data" / "kalshi" / "history"
FEES = ROOT / "data" / "kalshi" / "fees.json"
OUT = ROOT / "artifacts" / "kalshi-maker"
METHOD = "kalshi"
SEED = 20270102


def _single_name(history: Path) -> frozenset[str]:
    """Series excluded as single-company markets (`km.SINGLE_NAME_TAGS` on series tags)."""
    return km.single_name_series(kh.read_json(history / "series.json", []))


def _log(message: str) -> None:
    print(f"{datetime.now(UTC).isoformat(timespec='seconds')} {message}", flush=True)


def cmd_download(args: argparse.Namespace) -> int:
    root: Path = args.history
    root.mkdir(parents=True, exist_ok=True)
    client = kh.Client(max_rate=args.rate)
    cutoff = client.get("/historical/cutoff")
    kh.write_json(root / "cutoff.json", cutoff)
    if not (root / "series.json").exists():
        kh.write_json(root / "series.json", client.get("/series").get("series") or [])
    kh.update_manifest(root, client, cutoff=cutoff)
    start = date.fromisoformat(args.start) if args.start else kh.DEV_START
    end = date.fromisoformat(args.end) if args.end else kh.DEV_END
    rows = 0
    began = time.monotonic()
    for i, day in enumerate(kh.days(start, end)):
        n = kh.download_day(client, root, day)
        rows += max(n, 0)
        if n >= 0 and (i % 20 == 0 or day == end):
            _log(f"trades {day} rows {n} (run total {rows}, {time.monotonic() - began:.0f} s)")
            kh.update_manifest(root, client)
    if args.trades_only:
        kh.update_manifest(root, client)
        return 0
    traded = kh.traded_tickers(root)
    _log(f"traded markets {len(traded)}; fetching market rows")
    kh.download_markets(client, root, traded)
    markets = [m for m in kh.read_jsonl(root / "markets.jsonl") if not m.get("missing")]
    events = {m["event_ticker"] for m in markets if m.get("event_ticker")}
    _log(f"markets {len(markets)}; fetching {len(events)} events")
    kh.download_events(client, root, events)
    total_rows = sum(v[2] for v in traded.values())
    kh.update_manifest(
        root,
        client,
        trade_rows=total_rows,
        trade_days=len(kh.days()),
        traded_markets=len(traded),
        markets=len(markets),
        events=len(events),
    )
    _log(f"done: {total_rows} trades, {len(markets)} markets, {len(events)} events")
    return 0


def _fees(path: Path = FEES) -> dict:
    return json.loads(Path(path).read_text())


def cmd_universe(args: argparse.Namespace) -> int:
    """Counts per category and close year (markets and events) and exclusion reasons."""
    universe = km.load_universe(args.history, _fees(args.fees), _single_name(args.history))
    counts = km.universe_counts(universe)
    series_meta = {x["ticker"]: x for x in kh.read_json(args.history / "series.json", [])}
    fin: dict[str, int] = {}
    for r in universe.values():
        keep = not r["reason"] or r["reason"] == "single-name series"
        if keep and r.get("category") == "Financials":
            fin[r["series"]] = fin.get(r["series"], 0) + 1
    counts["financials_series"] = {
        k: {
            "markets": v,
            "title": (series_meta.get(k) or {}).get("title"),
            "tags": (series_meta.get(k) or {}).get("tags"),
        }
        for k, v in sorted(fin.items())
    }
    excluded = _single_name(args.history)
    counts["single_name_excluded"] = sorted(
        {r["series"] for r in universe.values() if r["reason"] == "single-name series"}
    )
    counts["single_name_series_listed"] = len(excluded)
    prints: dict = {}
    for ticker, (_, last, n) in kh.traded_tickers(args.history).items():
        r = universe.get(ticker) or {}
        if r.get("reason") == "":
            year = str(datetime.fromtimestamp(r["close_ts"], UTC).year)
            cell = prints.setdefault(r["category"], {})
            cell[year] = cell.get(year, 0) + n
    counts["prints"] = prints
    counts["manifest"] = kh.read_json(args.history / "manifest.json", {})
    km.write_json(args.out / "universe.json", counts)
    years = sorted({y for c in counts["categories"].values() for y in c})
    print("| Category | " + " | ".join(years) + " |")
    print("| --- | " + " | ".join("---" for _ in years) + " |")
    for cat, by in counts["categories"].items():
        cells = [
            f"{by[y]['markets']:,} / {by[y]['events']:,}" if y in by else "0 / 0" for y in years
        ]
        print(f"| {cat} | " + " | ".join(cells) + " |")
    print("reasons", counts["reasons"])
    print("single-name series excluded", counts["single_name_excluded"])
    for cat, by in sorted(prints.items()):
        print("prints", cat, by, sum(by.values()))
    return 0


def _config(trial: km.Trial) -> dict:
    return {
        "rule": trial.name,
        "groups": "+".join(trial.groups),
        "band": f"{trial.lo:.2f}-{trial.hi:.2f}",
        "lot": km.LOT,
        "day_cap": km.DAY_CAP,
        "total_cap": km.TOTAL_CAP,
        "window": f"{kh.DEV_START}..{kh.DEV_END}",
        "control": trial.control,
    }


def score_trial(markets: list, trial: km.Trial, seed: int) -> tuple[dict, dict]:
    """Stats of one trial under every fill model, plus its monthly base series."""
    subset = [m for m in markets if m.group in trial.groups]
    bids = km.candidate_bids(subset, trial.lo, trial.hi)
    out: dict = {"markets": len(subset), "candidates": len(bids), "models": {}}
    arrays: dict = {}
    for n, model in enumerate(km.MODELS):
        rng = np.random.default_rng(seed + n)
        picks = km.admit(bids, model)
        lots = km.lots_of(subset, bids, picks, model)
        stats = km.lot_stats(lots, rng)
        stress = km.lot_stats(lots, rng, stress=True)
        pseudo, fills = km.random_fills(subset, bids, picks, model, rng)
        random_lots = km.lots_of(subset, pseudo, range(len(pseudo)), model, fills=fills)
        mpseudo, mfills = km.random_fills(subset, bids, picks, model, rng, matched=True)
        matched_lots = km.lots_of(subset, mpseudo, range(len(mpseudo)), model, fills=mfills)
        monthly = km.monthly_returns(lots, lots.net())
        out["models"][model] = {
            "admitted": len(picks),
            "stats": stats,
            "stress": stress,
            "blocks": km.blocks_of(lots),
            "halves": km.blocks_of(lots, km.HALVES),
            "taker": km.taker_stats(lots, rng),
            "random": km.lot_stats(random_lots, rng),
            "random_matched": {
                **km.lot_stats(matched_lots, rng),
                "skipped": len(picks) - len(mpseudo),
            },
            "sharpe": km.sharpe_monthly(monthly),
            "active_months": int(np.isfinite(monthly).sum()),
        }
        arrays[model] = monthly
    models = out["models"]
    out["passed"] = km.passes({m: models[m]["stats"] for m in km.MODELS}, models["base"]["blocks"])
    return out, arrays


def family_trials(ledger: Path, ids: list[str], expected: int) -> int:
    """`ledger_trials() + expected`, not counting this family's rows already recorded."""
    text = ledger.read_text() if ledger.exists() else ""
    recorded = sum(1 for v in ids if f"| {METHOD} {v} " in text)
    return ledger_trials(ledger) - recorded + expected


def cmd_run(args: argparse.Namespace) -> int:
    began = time.monotonic()
    universe = km.load_universe(args.history, _fees(args.fees), _single_name(args.history))
    groups = {g for t in (*km.TRIALS, km.SPORTS) for g in t.groups}
    markets = km.load_markets(args.history, universe, groups)
    _log(f"loaded {len(markets)} markets with prints ({time.monotonic() - began:.0f} s)")
    result: dict = {"variants": {}, "controls": {}, "seed": args.seed}
    matrix = []
    for n, trial in enumerate((*km.TRIALS, km.SPORTS)):
        config = _config(trial)
        vid = variant_id(config)
        scored, arrays = score_trial(markets, trial, args.seed + 10 * n)
        scored.update(variant=vid, name=trial.name, config=config)
        folder = args.out / trial.name
        km.write_json(folder / "config.json", config)
        km.write_json(folder / "summary.json", scored)
        for model, series in arrays.items():
            np.save(folder / f"monthly-{model}.npy", series)
        (result["controls"] if trial.control else result["variants"])[vid] = scored
        if not trial.control:
            matrix.append(arrays["base"])
        _log(f"{trial.name}: {scored['models']['base']['stats']['lots']} base lots")
    result["pbo"] = float(km.pbo(np.column_stack(matrix), km.PBO_BLOCKS, nan_aware=True))
    result["pbo_blocks"] = km.PBO_BLOCKS
    km.write_json(args.out / "summary.json", result)
    return summarize(args.out, expected=len(km.TRIALS))


def _f(value, spec: str = "+.2f") -> str:
    return f"{value:{spec}}" if value is not None and np.isfinite(value) else "n/a"


def ledger_row(s: dict, trials: int, day: date) -> str:
    """One idea-ledger row (sleeve layout, units in each cell; cents per contract)."""
    base = s["models"]["base"]
    st = base["stats"]
    params = ", ".join(f"{k}={s['config'][k]}" for k in sorted(s["config"]))
    excess = st["mean_c"] - base["random_matched"]["mean_c"]
    cells = [
        day.isoformat(),
        f"{METHOD} {s['variant']} {s['name']}",
        "sleeve",
        params + ", fill=base, unit=contract",
        1,
        st["lots"],
        f"{_f(st['mean_c'])} c/contract",
        f"{km.LEVEL:g}%/event cluster: {_f(st['ci_low_c'])} .. {_f(st['ci_high_c'])} c",
        _f(st["hit_rate"], ".2f"),
        f"{_f(base['stress']['mean_c'])} c/contract (taker-fee stress)",
        f"{_f(excess)} c/contract vs price-matched random bids",
        f"{base['sharpe']:.2f}",
        f"{s['dsr_full']:.2f} full, {s['dsr_normal']:.2f} normal ({trials} trials)",
        "pass (family N rule)" if s["passed"] else "fail (family N rule)",
    ]
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def summarize(
    out: Path,
    *,
    expected: int,
    record: Path | None = None,
    ledger: Path = LEDGER,
    day: date | None = None,
) -> int:
    """Rescore the DSRs at the current trial count, print the tables, optionally record."""
    result = json.loads((out / "summary.json").read_text())
    variants = result["variants"]
    trials = family_trials(Path(record or ledger), list(variants), expected)
    complete = len(variants) == expected
    value = result["pbo"] if complete else None
    for s in list(variants.values()) + list(result["controls"].values()):
        series = np.load(out / s["name"] / "monthly-base.npy")
        s["dsr_full"], s["dsr_normal"] = km.dsr_pair(series, trials)
        s["candidate"] = bool(
            not s["config"]["control"]
            and s["passed"]
            and s["dsr_full"] >= km.DSR_GATE
            and value is not None
            and value < km.PBO_LIMIT
        )
    result.update(trials=trials, complete=complete)
    km.write_json(out / "summary.json", result)
    print(
        f"trials {trials}; PBO {_f(value, '.2f')} ({result.get('pbo_blocks')} blocks); complete {complete}"
    )
    print(
        "\n| Trial | Fill model | Lots | Contracts | Events (Kish) | Mean net c/contract | "
        f"{km.LEVEL:g}% CI | Per $ | Stress c | 2021-22 | 2023 | 2024H1 |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for s in list(variants.values()) + list(result["controls"].values()):
        for model in km.MODELS:
            m = s["models"][model]
            st, b = m["stats"], m["blocks"]
            print(
                f"| {s['name']} | {model} | {st['lots']:,} | {st['contracts']:,.0f} | "
                f"{st['events']:,} ({st['kish_events']:,.0f}) | {_f(st['mean_c'])} | "
                f"{_f(st['ci_low_c'])} .. {_f(st['ci_high_c'])} | "
                f"{_f(100 * st['return_per_dollar'])}% | {_f(m['stress']['mean_c'])} | "
                f"{_f(b['2021-22'])} | {_f(b['2023'])} | {_f(b['2024H1'])} |"
            )
    print(
        "\n| Trial | Pass | Sharpe (monthly) | Active months | DSR full | DSR normal | Candidate |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for s in list(variants.values()) + list(result["controls"].values()):
        base = s["models"]["base"]
        print(
            f"| {s['name']} | {'pass' if s['passed'] else 'fail'} | {base['sharpe']:.2f} | "
            f"{base['active_months']} | {s['dsr_full']:.2f} | {s['dsr_normal']:.2f} | "
            f"{s['candidate']} |"
        )
    print(
        "\n| Trial | Fill model | Taker side c/contract (CI) | Random bids, literal (CI) | "
        "Random bids, price-matched (CI) | 2021-22 half | 2023-24 half |"
    )
    print("| --- | --- | --- | --- | --- | ---: | ---: |")
    for s in list(variants.values()) + list(result["controls"].values()):
        for model in km.MODELS:
            m = s["models"][model]
            t, r, h = m["taker"], m["random"], m["halves"]
            rm = m.get("random_matched") or {
                "mean_c": math.nan,
                "ci_low_c": math.nan,
                "ci_high_c": math.nan,
                "lots": 0,
            }
            print(
                f"| {s['name']} | {model} | {_f(t['mean_c'])} ({_f(t['ci_low_c'])} .. "
                f"{_f(t['ci_high_c'])}) | {_f(r['mean_c'])} ({_f(r['ci_low_c'])} .. "
                f"{_f(r['ci_high_c'])}; {r['lots']:,} lots) | {_f(rm['mean_c'])} "
                f"({_f(rm['ci_low_c'])} .. {_f(rm['ci_high_c'])}; {rm['lots']:,} lots) | "
                f"{_f(h['2021-22'])} | {_f(h['2023-24'])} |"
            )
    if record is not None:
        record = Path(record)
        stamp = day or datetime.now(UTC).date()
        for vid, s in variants.items():
            text = record.read_text() if record.exists() else ""
            if f"| {METHOD} {vid} " in text:
                continue
            append_ledger_row(record, ledger_row(s, trials, stamp))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download", help="cache the development window (public GETs only)")
    d.add_argument("--history", type=Path, default=HISTORY)
    d.add_argument("--rate", type=float, default=kh.MAX_RATE)
    d.add_argument("--start", default="")
    d.add_argument("--end", default="")
    d.add_argument("--trades-only", action="store_true")
    d.set_defaults(func=cmd_download)
    u = sub.add_parser("universe", help="universe counts per category and year (no returns)")
    u.add_argument("--history", type=Path, default=HISTORY)
    u.add_argument("--out", type=Path, default=OUT)
    u.add_argument("--fees", type=Path, default=FEES)
    u.set_defaults(func=cmd_universe)
    r = sub.add_parser("run", help="replay the five trials and the controls")
    r.add_argument("--history", type=Path, default=HISTORY)
    r.add_argument("--out", type=Path, default=OUT)
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--fees", type=Path, default=FEES)
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("summarize", help="print the tables; --record appends ledger rows")
    s.add_argument("--out", type=Path, default=OUT)
    s.add_argument("--expected", type=int, required=True)
    s.add_argument("--record", type=Path, default=None, help="ledger file to append to")
    s.set_defaults(func=lambda a: summarize(a.out, expected=a.expected, record=a.record))
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
