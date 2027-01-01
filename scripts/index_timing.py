"""Family K: long-only SPY timing rules (overnight, turn-of-month, pre-FOMC), scored once.

Pre-registration: docs/specs/2026-12-31-index-timing-preregistration.md. Rules, costs and
statistics live in `hft/ml/index_timing.py`; the FOMC calendar in `hft/ml/fomc.py`.

    .venv/bin/python scripts/index_timing.py fomc        # fetch/cache FOMC days (no prices)
    .venv/bin/python scripts/index_timing.py check       # data checks, no returns
    (set -a; . ~/git/hft/.env; set +a; .venv/bin/python scripts/index_timing.py spread)
    taskset -c 0-3,6-9 .venv/bin/python scripts/index_timing.py run
    .venv/bin/python scripts/index_timing.py summarize --expected 5
    .venv/bin/python scripts/index_timing.py summarize --expected 5 --record docs/research/idea-ledger.md

`run` reads SPY and QQQ through 2022-12-30 only (filtered inside the parquet reader), scores
the five SPY trials and the controls (buy-and-hold, intraday-only, the QQQ versions, the
placebo windows) and writes `artifacts/index-timing/`: one folder per variant in the wave-2
layout (`config.json`, `summary.json`, `oos-daily.npy` = net daily series at 1x costs,
`oos-holding.npy` = buy-and-hold's, `oos-dates.npy`, `oos-active.npy` all true, since cash
days are zero-return days of the rule, not idle days) plus `summary.json`. `summarize`
recomputes the trial count at the current ledger (`ledger_trials() + 5`, not counting this
family's rows already there), the DSRs and the candidate flags, prints the tables and, with
`--record`, appends one ledger row per trial (controls never), skipping recorded ids.
"""

import argparse
import json
import sys
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import append_ledger_row, ledger_trials
from hft.ml import fomc
from hft.ml import index_timing as it
from hft.ml.evaluate import deflated_sharpe
from hft.ml.wave2 import DSR_GATE, LEDGER, PBO_LIMIT, ledger_row, variant_id, write_json_atomic
from hft.portfolio.series_stats import block_bootstrap_ci

METHOD = "timing"
FIRST_FOMC_YEAR, LAST_FOMC_YEAR = 1994, 2022
SYMBOLS = ("SPY", "QQQ")
POST_DECIMAL_FROM = 2002  # first full calendar year of decimal quotes (disclosed split)
SPREAD_NOTE = (
    "measured separately by `spread` (artifacts/index-timing/spread-<feed>.json) from "
    "read-only Alpaca quote samples; the spec's 0.5 bp half-spread with the half-cent floor "
    "is used unchanged"
)
NEW_YORK = ZoneInfo("America/New_York")
FEEDS = {
    "iex": "iex (IEX's own top of book, not the NBBO)",
    "sip": "sip (consolidated quotes of all exchanges, as served by Alpaca)",
}


def _default(*parts: str) -> Path:
    return ROOT.joinpath(*parts)


def reserved_guard() -> int:
    """Refuse to run if any SPY/QQQ session is a reserved final-test session; returns 0."""
    from hft.training import reserved_final_sessions  # heavy; only the data commands need it

    hits = sorted((s, d) for s, d in reserved_final_sessions() if s in SYMBOLS)
    if hits:
        raise SystemExit(f"reserved final-test sessions for {SYMBOLS}: {hits[:5]}")
    return len(hits)


def cmd_fomc(args: argparse.Namespace) -> int:
    """Fetch (or reuse) the Fed calendar pages and write the scheduled announcement days."""
    try:
        meetings, pages = fomc.collect(
            FIRST_FOMC_YEAR, LAST_FOMC_YEAR, args.out / "raw", refresh=args.refresh
        )
    except fomc.FomcError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 2
    payload = fomc.write_dates(
        args.out / "dates.json", meetings, pages, FIRST_FOMC_YEAR, LAST_FOMC_YEAR
    )
    print(json.dumps(payload["counts"], indent=1))
    return 0


# -- data checks (no returns) ---------------------------------------------------------------


def bar_checks(bars: it.Bars) -> dict:
    """Structural checks of the loaded bars: counts, gaps, ranges, adjustment consistency."""
    d = bars.dates
    years = d.astype("datetime64[Y]").astype(int) + 1970
    per_year = {str(y): int((years == y).sum()) for y in np.unique(years)}
    gaps = np.diff(d).astype(int)
    long_gaps = [f"{d[i]}..{d[i + 1]}" for i in np.flatnonzero(gaps > 4)]
    prices = {
        "open": bars.open,
        "high": bars.high,
        "low": bars.low,
        "close": bars.close,
        "adjOpen": bars.adj_open,
        "adjClose": bars.adj_close,
    }
    missing = {k: int((~np.isfinite(v)).sum()) for k, v in prices.items()}
    non_positive = {k: int((v <= 0).sum()) for k, v in prices.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        open_out = (bars.open < bars.low) | (bars.open > bars.high)
        close_out = (bars.close < bars.low) | (bars.close > bars.high)
        factor_open, factor_close = bars.adj_open / bars.open, bars.adj_close / bars.close
        mismatch = np.abs(factor_open / factor_close - 1.0) > 1e-6
    flat = (bars.open == bars.high) & (bars.high == bars.low) & (bars.low == bars.close)
    # An open equal to the previous raw close can be a vendor fill for a missing opening
    # print; the overnight decomposition needs real opens, so these are counted per year.
    stale = np.concatenate([[False], bars.open[1:] == bars.close[:-1]])
    stale_years = {str(y): int(stale[years == y].sum()) for y in np.unique(years)}
    return {
        "rows": len(d),
        "first": str(d[0]),
        "last": str(d[-1]),
        "sessions_per_year": per_year,
        "gaps_over_4_calendar_days": long_gaps,
        "missing_values": missing,
        "non_positive_prices": non_positive,
        "open_outside_low_high": int(open_out.sum()),
        "open_outside_low_high_dates": [str(x) for x in d[open_out][:10]],
        "close_outside_low_high": int(close_out.sum()),
        "close_outside_low_high_dates": [str(x) for x in d[close_out][:10]],
        "open_close_adjustment_mismatch": int(mismatch.sum()),
        "open_close_adjustment_mismatch_dates": [str(x) for x in d[mismatch][:10]],
        "zero_volume": int((bars.volume <= 0).sum()),
        "flat_bars_open_eq_high_eq_low_eq_close": int(flat.sum()),
        "open_equal_previous_close": int(stale.sum()),
        "open_equal_previous_close_per_year": stale_years,
        "raw_close_min": float(np.nanmin(bars.close)),
        "raw_close_max": float(np.nanmax(bars.close)),
    }


def _load(args: argparse.Namespace) -> dict[str, it.Bars]:
    return {s: it.load_tiingo(args.tiingo / f"{s}.parquet", s) for s in SYMBOLS}


def cmd_check(args: argparse.Namespace) -> int:
    """Write `checks.json`: sessions, bar sanity, QQQ calendar, FOMC counts and alignment."""
    reserved = reserved_guard()
    bars = _load(args)
    spy, qqq = bars["SPY"], bars["QQQ"]
    calendar = spy.dates
    manifest = json.loads((args.tiingo / "manifest.json").read_text())["symbols"]
    payload = json.loads(args.fomc.read_text())
    days = fomc.load_dates(args.fomc)
    day_array = np.array(days, "datetime64[D]")
    not_sessions = [str(x) for x in day_array[~np.isin(day_array, calendar)]]
    weekdays = (day_array.view("int64") - 4) % 7  # 0 = Monday
    series = calendar[calendar >= np.datetime64(it.FIRST)]
    months = series.astype("datetime64[M]")
    sizes = {str(mo): int((months == mo).sum()) for mo in np.unique(months)}
    tom = it.turn_of_month(series, calendar)
    a, b = it.fomc_windows(series, days)
    years = series.astype("datetime64[Y]").astype(int) + 1970
    spy_from_qqq = calendar[calendar >= qqq.dates[0]]
    checks = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_development_session": it.LAST.isoformat(),
        "reserved_final_sessions_overlap": reserved,
        "tiingo_files": {
            s: {
                k: manifest[s].get(k)
                for k in (
                    "ticker",
                    "first_date",
                    "rows",
                    "requested_start",
                    "fetched_at",
                    "sha256",
                    "exchange",
                    "assetType",
                )
            }
            for s in SYMBOLS
        },
        "SPY": bar_checks(spy),
        "QQQ": bar_checks(qqq),
        "calendar_ends_on_last_session": str(calendar[-1]) == it.LAST.isoformat(),
        "qqq_sessions_are_spy_sessions": bool(np.isin(qqq.dates, calendar).all()),
        "qqq_equals_spy_calendar_from_its_start": bool(
            len(spy_from_qqq) == len(qqq.dates) and (spy_from_qqq == qqq.dates).all()
        ),
        "series": {
            "first": str(series[0]),
            "last": str(series[-1]),
            "sessions": len(series),
            "months": len(sizes),
            "months_under_15_sessions": {k: v for k, v in sizes.items() if v < 15},
            "turn_of_month_sessions_per_full_year": sorted(
                {int(tom[years == y].sum()) for y in np.unique(years) if y > 1993}
            ),
            "turn_of_month_share": float(tom.mean()),
        },
        "fomc": {
            "source_pages": len(payload["sources"]),
            "announcement_days": len(days),
            "per_year": payload["counts"]["scheduled_per_year"],
            "years_not_8": payload["counts"]["years_not_8"],
            "excluded_by_reason": payload["counts"]["excluded_by_reason"],
            "excluded_other_than_conference_calls": {
                y: [e for e in row["excluded"] if e["reason"] != "conference call"]
                for y, row in payload["years"].items()
                if any(e["reason"] != "conference call" for e in row["excluded"])
            },
            "announcement_days_not_spy_sessions": not_sessions,
            "weekday_counts": {
                name: int((weekdays == k).sum())
                for k, name in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"))
            },
            "pre_fomc_a_sessions": int(a.sum()),
            "pre_fomc_b_sessions": int(b.sum()),
            "fomc_days_also_turn_of_month": int((a & tom).sum()),
        },
        "spread": SPREAD_NOTE,
        "costs": {
            "half_spread_bps": it.HALF_SPREAD_BPS,
            "floor": "half a cent per share at the raw price of each order",
            "side_cost_bps_at_spy_raw_close_min_max": [
                float(it.side_cost(np.array([np.nanmin(spy.close)]), 1.0)[0] * 1e4),
                float(it.side_cost(np.array([np.nanmax(spy.close)]), 1.0)[0] * 1e4),
            ],
            "fees": (
                "none charged (spec); Alpaca paper and live trades are commission-free and "
                "sells carry regulatory fees (SEC, FINRA TAF, CAT) that the paper runner books"
            ),
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out / "checks.json", checks, indent=1)
    print(json.dumps(checks, indent=1))
    return 0


# -- quote spread sample (read-only market data) --------------------------------------------


def _quotes(client, symbol: str, start: datetime, end: datetime, feed: str = "iex") -> list:
    """Every `feed` quote of `symbol` in [start, end) through the read-only client's pages."""
    from hft.history import DATA_BASE, HistoryError

    params = {
        "start": start.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end": end.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feed": feed,
        "sort": "asc",
        "limit": 10000,
    }
    rows: list[dict] = []
    seen: set[str] = set()
    while True:
        payload = client.get(f"{DATA_BASE}/v2/stocks/{symbol}/quotes", params)
        if not isinstance(payload, dict):
            raise HistoryError("invalid quotes response")
        rows += payload.get("quotes") or []
        token = payload.get("next_page_token")
        if not token:
            return rows
        if token in seen or len(seen) > 1000:
            raise HistoryError("quote pagination did not end")
        seen.add(token)
        params = {**params, "page_token": token}


def _spread_stats(values: np.ndarray) -> dict:
    if not len(values):
        return {"quotes": 0}
    p25, p50, p75 = np.percentile(values, [25, 50, 75])
    return {
        "quotes": len(values),
        "median_bp": float(p50),
        "p25_bp": float(p25),
        "p75_bp": float(p75),
        "min_bp": float(values.min()),
    }


def cmd_spread(args: argparse.Namespace) -> int:
    """Measure SPY's quoted half-spread from 09:31:00 and 15:59:00 on the sample sessions.

    `--feed iex` is IEX's own top of book (Alpaca's free real-time feed); `--feed sip` is
    the consolidated quote. Each window lasts `--seconds` from the order time.
    """
    from hft.history import HistoryError, ReadOnlyClient

    calendar = it.load_tiingo(args.tiingo / "SPY.parquet", "SPY").dates
    sessions = it.spread_sessions(calendar)
    client = ReadOnlyClient()  # market-data keys from the environment; never printed
    windows, pooled = [], {name: [] for name in it.SPREAD_STARTS}
    try:
        for day in sessions:
            for name, (hour, minute) in it.SPREAD_STARTS.items():
                start = datetime.combine(day, time(hour, minute), NEW_YORK)
                end = start + timedelta(seconds=args.seconds)
                quotes = _quotes(client, "SPY", start, end, args.feed)
                values, dropped = it.half_spreads_bps(quotes)
                pooled[name].append(values)
                windows.append(
                    {"date": day.isoformat(), "window": name, "dropped": dropped}
                    | _spread_stats(values)
                )
    except HistoryError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 2
    by_year = {}
    for year in sorted({w["date"][:4] for w in windows}):
        by_year[year] = {
            name: _spread_stats(
                np.concatenate(
                    [v for v, d in zip(pooled[name], sessions, strict=True) if str(d)[:4] == year]
                )
            )
            for name in it.SPREAD_STARTS
        }
    medians = [w["median_bp"] for w in windows if w["quotes"]]
    result = {
        "symbol": "SPY",
        "feed": FEEDS[args.feed],
        "sessions": [d.isoformat() for d in sessions],
        "window_starts_new_york": {
            k: f"{h:02d}:{m:02d}:00" for k, (h, m) in it.SPREAD_STARTS.items()
        },
        "window_seconds": args.seconds,
        "rule": "first session on or after the 15th of Feb, May, Aug and Nov, 2016-2022",
        "weighting": "each quote update counts once (event-weighted)",
        "pooled": {name: _spread_stats(np.concatenate(v)) for name, v in pooled.items()},
        "median_of_window_medians_bp": float(np.median(medians)) if medians else None,
        "windows_without_two_sided_quotes": sum(1 for w in windows if not w["quotes"]),
        "by_year": by_year,
        "windows": windows,
        "measured_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_json_atomic(args.out / f"spread-{args.feed}.json", result, indent=1)
    print(json.dumps({k: result[k] for k in ("pooled", "median_of_window_medians_bp")}, indent=1))
    print(json.dumps(by_year, indent=1))
    return 0


# -- run ------------------------------------------------------------------------------------


def _config(rule: str, symbol: str, control: bool) -> dict:
    config = {
        "method": METHOD,
        "rule": rule,
        "symbol": symbol,
        "half_spread_bps": it.HALF_SPREAD_BPS,
        "floor": "half-cent",
    }
    if control:
        config["control"] = True
    return config


def _write_variant(out: Path, summary: dict, m: it.Market, net: np.ndarray, hold: np.ndarray):
    target = out / summary["variant"]
    target.mkdir(parents=True, exist_ok=True)
    write_json_atomic(target / "config.json", summary["config"], indent=2, sort_keys=True)
    np.save(target / "oos-daily.npy", net)
    np.save(target / "oos-dates.npy", m.dates.astype(str))
    np.save(target / "oos-holding.npy", hold)
    np.save(target / "oos-active.npy", np.ones(len(net), bool))
    write_json_atomic(target / "summary.json", summary, indent=2)


def masked_excess(e: np.ndarray, keep: np.ndarray, seed: int = 0) -> dict:
    """Mean excess and its 98.75% block interval (bp/day) over the sessions in `keep`."""
    part = np.asarray(e, float)[np.asarray(keep, bool)]
    low, high = block_bootstrap_ci(part, block=it.BLOCK, level=it.LEVEL, seed=seed)
    return {
        "days": len(part),
        "excess_bp": float(part.mean() * 1e4),
        "ci_low_bp": low * 1e4,
        "ci_high_bp": high * 1e4,
    }


def sub_period(dates, e: np.ndarray, first_year: int, seed: int = 0) -> dict:
    """Mean excess and its 98.75% block interval over the years from `first_year` on."""
    years = np.asarray(dates, "datetime64[Y]").astype(int) + 1970
    return {"from": first_year} | masked_excess(e, years >= first_year, seed)


def verdict(summary: dict, post: dict | None, stale: dict | None) -> str:
    """The family's reading of one trial under the spec plus the two pre-run tightenings.

    fail; pass-on-early-data-only (passes, but the 2002-2022 interval does not lie above
    zero); pass-on-suspect-opens (passes, but not once the carried-open sessions are
    dropped); candidate; pass below the gate. The two tightenings lead to no paper step.
    """
    if not summary["passed"]:
        return "fail"
    if post is None or not post["ci_low_bp"] > 0:
        return "pass-on-early-data-only"
    if stale is None or not stale["ci_low_bp"] > 0:
        return "pass-on-suspect-opens"
    return "candidate" if summary.get("candidate") else "pass below the gate"


def cmd_run(args: argparse.Namespace) -> int:
    """Score the five SPY trials and every control; write the artifacts and summary.json."""
    reserved_guard()
    days = fomc.load_dates(args.fomc)
    bars = _load(args)
    calendar = bars["SPY"].dates
    if str(calendar[-1]) != it.LAST.isoformat():
        raise SystemExit(f"SPY calendar ends {calendar[-1]}, not on {it.LAST}")
    trials = family_trials(LEDGER, [], args.expected)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    variants, controls, holding, excess, post, placebo, stale = {}, {}, {}, {}, {}, {}, {}
    for symbol in SYMBOLS:
        first = it.FIRST if symbol == "SPY" else date.fromisoformat(str(bars[symbol].dates[1]))
        m = it.market(bars[symbol], first)
        tom = it.turn_of_month(m.dates, calendar)
        a, b = it.fomc_windows(m.dates, days)
        never = np.zeros(len(m), bool)
        carried = it.stale_opens(m)
        bh = it.exposures("buy-and-hold", never, never, never)
        bh1, bh3 = it.daily(m, *bh, 1.0), it.daily(m, *bh, 3.0)
        holding[symbol] = {
            "days": len(m),
            "first_date": str(m.dates[0]),
            "last_date": str(m.dates[-1]),
            "net_bp": float(bh1.net.mean() * 1e4),
            "sharpe": float(it.sharpe(bh1.net)),
            "total_return": float(np.prod(1 + bh1.net) - 1),
            "carried_open_sessions": int(carried.sum()),
        }
        for rule in it.RULES + ("intraday-only",):
            control = symbol != "SPY" or rule not in it.RULES
            config = _config(rule, symbol, control)
            night, day = it.exposures(rule, tom, a, b)
            r1, r3 = it.daily(m, night, day, 1.0), it.daily(m, night, day, 3.0)
            trips = it.trades(m, night, day, 1.0)
            name = rule if symbol == "SPY" else f"{symbol.lower()}-{rule}"
            summary = it.score(name, config, m.dates, r1, r3, bh1, bh3, trips, trials)
            summary["variant"] = variant_id(config)
            summary["exposure"] = {"night": float(night.mean()), "day": float(day.mean())}
            summary["total_return"] = float(np.prod(1 + r1.net) - 1)
            _write_variant(out, summary, m, r1.net, bh1.net)
            (controls if control else variants)[summary["variant"]] = summary
            if not control:
                e = r1.net - bh1.net
                excess[rule] = e
                post[rule] = sub_period(m.dates, e, POST_DECIMAL_FROM)
                stale[rule] = masked_excess(e, ~carried)
            print(
                f"{name}: excess {summary['excess_bp']:+.2f} bp/day, "
                f"3x {summary['net_bp_3x']:+.2f}, pass {summary['passed']}",
                flush=True,
            )
        if symbol == "SPY":
            for k, rule in enumerate(it.PLACEBO_RULES):
                mask = {"turn-of-month": tom, "pre-fomc-a": a, "pre-fomc-b": b}[rule]
                rng = np.random.default_rng([args.seed, k])
                placebo[rule] = it.placebo(m, mask, bh1.net, rng, args.placebo_draws)
                print(f"placebo {rule}: {placebo[rule]['percentile']:.1f} pct", flush=True)
    matrix = np.column_stack([excess[r] for r in it.RULES])
    value = it.excess_pbo(matrix) if len(matrix) >= 16 else None
    result = {
        "method": METHOD,
        "spec": "docs/specs/2026-12-31-index-timing-preregistration.md",
        "trials": trials,
        "expected": args.expected,
        "complete": len(variants) == args.expected,
        "pbo": value,
        "pbo_basis": "CSCV (16 blocks) over the five SPY trials' daily excess over buy-and-hold",
        "variants": variants,
        "controls": controls,
        "placebo": placebo,
        "post_decimal": post,
        "without_carried_opens": stale,
        "holding": holding,
        "fomc_days": len(days),
        "seed": args.seed,
    }
    write_json_atomic(out / "summary.json", result, indent=2)
    return summarize(out, expected=args.expected)


# -- summarize ------------------------------------------------------------------------------


def family_trials(ledger: Path, trial_ids: list[str], expected: int) -> int:
    """`ledger_trials() + expected`, not counting this family's rows already recorded."""
    ledger = Path(ledger)
    text = ledger.read_text() if ledger.exists() else ""
    recorded = sum(1 for v in trial_ids if f"| {METHOD} {v} " in text)
    return ledger_trials(ledger) - recorded + expected


def _fmt(value: float | None, spec: str = "+.2f") -> str:
    return f"{value:{spec}}" if value is not None and np.isfinite(value) else "n/a"


def summarize(
    out: Path,
    *,
    expected: int,
    record: Path | None = None,
    ledger: Path = LEDGER,
    day: date | None = None,
) -> int:
    """Rescore DSRs at the current trial count, print the tables, optionally record rows."""
    out = Path(out)
    result = json.loads((out / "summary.json").read_text())
    variants = result["variants"]
    trials = family_trials(record or ledger, list(variants), expected)
    complete = len(variants) == expected
    value = result["pbo"] if complete else None
    for s in list(variants.values()) + list(result["controls"].values()):
        s["trials"] = trials
        s["deflated_sharpe"] = float(deflated_sharpe(s["mean_sharpe"], trials, s["days"]))
        s["strategy_dsr"] = float(deflated_sharpe(s["strategy_sharpe"], trials, s["days"]))
        s["candidate"] = bool(
            not s["config"].get("control")
            and s["passed"]
            and s["deflated_sharpe"] >= DSR_GATE
            and value is not None
            and value < PBO_LIMIT
        )
    posts, stales = result.get("post_decimal", {}), result.get("without_carried_opens", {})
    for s in variants.values():
        rule = s["config"]["rule"]
        s["verdict"] = verdict(s, posts.get(rule), stales.get(rule))
    result.update(trials=trials, complete=complete)
    write_json_atomic(out / "summary.json", result, indent=2)
    header = (
        "name | days | excess bp/day | 98.75% CI bp/day | 3x excess | IR | Sharpe | B&H Sharpe "
        "| Sharpe diff CI | DSR | pass | candidate"
    )
    print(f"trials {trials}; PBO {_fmt(value, '.2f')}; complete {complete}")
    for title, rows in (("trials", variants), ("controls", result["controls"])):
        print(f"\n{title}\n{header}")
        for s in rows.values():
            lo, hi = s["sharpe_difference_ci"]
            print(
                f"{s['name']} | {s['days']} | {_fmt(s['excess_bp'])} | "
                f"{_fmt(s['ci_low'] * 1e4)} .. {_fmt(s['ci_high'] * 1e4)} | "
                f"{_fmt(s['net_bp_3x'])} | {_fmt(s['mean_sharpe'])} | "
                f"{_fmt(s['strategy_sharpe'])} | {_fmt(s['holding_sharpe'])} | "
                f"{_fmt(lo)} .. {_fmt(hi)} | {s['deflated_sharpe']:.2f} | "
                f"{'pass' if s['passed'] else 'fail'} | {s['candidate']}"
            )
    for rule, p in result["placebo"].items():
        print(
            f"placebo {rule}: real {p['real_excess_bp']:+.2f} bp/day, percentile "
            f"{p['percentile']:.1f} of {p['draws']} (placebo mean {p['placebo_mean_bp']:+.2f})"
        )
    for rule, p in posts.items():
        print(
            f"{rule} from {p['from']}: excess {p['excess_bp']:+.2f} bp/day "
            f"({p['ci_low_bp']:+.2f} .. {p['ci_high_bp']:+.2f})"
        )
    for rule, p in stales.items():
        print(
            f"{rule} without carried opens ({p['days']} days): excess {p['excess_bp']:+.2f} "
            f"bp/day ({p['ci_low_bp']:+.2f} .. {p['ci_high_bp']:+.2f})"
        )
    for s in variants.values():
        print(f"verdict {s['name']}: {s['verdict']}")
    if record is not None:
        record = Path(record)
        stamp = day or datetime.now(UTC).date()
        for vid, s in variants.items():
            text = record.read_text() if record.exists() else ""
            if f"| {METHOD} {vid} " in text:
                continue
            append_ledger_row(record, ledger_row(METHOD, s, s["config"], trials, stamp))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fomc", help="fetch and cache the scheduled FOMC announcement days")
    f.add_argument("--out", type=Path, default=_default("data", "fomc"))
    f.add_argument("--refresh", action="store_true")
    f.set_defaults(func=cmd_fomc)
    for name, func, text in (
        ("check", cmd_check, "data checks (no returns)"),
        ("run", cmd_run, "score the trials and controls"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--tiingo", type=Path, default=_default("data", "tiingo"))
        p.add_argument("--fomc", type=Path, default=_default("data", "fomc", "dates.json"))
        p.add_argument("--out", type=Path, default=_default("artifacts", "index-timing"))
        p.add_argument("--expected", type=int, default=len(it.RULES))
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--placebo-draws", type=int, default=it.PLACEBO_DRAWS)
        p.set_defaults(func=func)
    q = sub.add_parser("spread", help="measure SPY's IEX half-spread (read-only market data)")
    q.add_argument("--tiingo", type=Path, default=_default("data", "tiingo"))
    q.add_argument("--out", type=Path, default=_default("artifacts", "index-timing"))
    q.add_argument("--feed", choices=sorted(FEEDS), default="iex")
    q.add_argument("--seconds", type=int, default=60, help="window length from the order time")
    q.set_defaults(func=cmd_spread)
    s = sub.add_parser("summarize", help="print the tables; --record appends ledger rows")
    s.add_argument("--out", type=Path, default=_default("artifacts", "index-timing"))
    s.add_argument("--expected", type=int, required=True)
    s.add_argument("--record", type=Path, default=None, help="ledger file to append to")
    s.set_defaults(func=lambda a: summarize(a.out, expected=a.expected, record=a.record))
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
