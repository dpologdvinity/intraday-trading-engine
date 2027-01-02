"""Family M: closed-end fund discount reversion, long-only (data, audit, run, summarize).

Pre-registration docs/specs/2027-01-02-cef-discount-preregistration.md; logic in
`hft.ml.cef`. Commands (all files under `data/cef/` stay local and are never committed):

* `universe`: candidates from the cached Tiingo supported-ticker list (`X<base>X` NMFQS NAV
  series with a US-listed base ticker), Tiingo metadata names of both symbols
  (`data/cef/meta.json`), name exclusions and name-pattern sectors -> `universe.json`.
* `download`: Tiingo daily rows of every kept base ticker (`data/cef/prices/`) and NAV
  symbol (`data/cef/nav/`), 2009-01-01..2022-12-30 only (no holdout row is ever stored);
  resumable through the Tiingo manifests; 2 requests per second.
* `audit`: the NAV mapping audit per fund (shared dates, discounts outside +-60%, NAV
  jumps, lag correlations), 30 seeded spot checks, exclusions and eligibility counts per
  year -> `artifacts/cef/audit.json`. No return is computed.
* `spreads`: SIP quoted half-spreads of 20 seeded funds in the last ten minutes before the
  close on three sample sessions (read-only Alpaca market data) -> `artifacts/cef/spreads.json`.
* `run`: the four trials and the controls -> `artifacts/cef/<variant>/` and `controls.json`.
* `summarize`: `wave2_summarize(method="cef", expected=4, dsr="full", pbo_per_session=True)`;
  `--record PATH` appends the trial rows once (controller only; never the real ledger from
  an agent run).

The Tiingo token is read from TIINGO_API_KEY and only ever sent in a request header.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ml import cef
from hft.ml.tiingo import (
    TiingoClient,
    download_daily,
    fetch_metadata,
    supported_index,
)
from hft.ml.wave2 import (
    controls_table,
    variant_id,
    wave2_summarize,
    write_json_atomic,
    write_variant,
)

NEW_YORK = ZoneInfo("America/New_York")
DATA = Path("data/cef")
OUT = Path("artifacts/cef")
SUPPORTED = Path("data/tiingo/supported_tickers.parquet")
OVERRIDES = Path("configs/cef-identity-overrides.json")
SPOT_CHECKS = 30
SPREAD_FUNDS = 20
SPREAD_SESSIONS = ("2019-06-12", "2021-03-10", "2022-09-14")


def _log(message: str) -> None:
    print(f"{datetime.now(UTC):%H:%M:%S} {message}", flush=True)


def _client() -> TiingoClient:
    return TiingoClient(os.environ.get("TIINGO_API_KEY", ""), rate_per_second=2.0)


# -- universe -------------------------------------------------------------------------------


def universe(args: argparse.Namespace) -> int:
    """Candidates, names, exclusions and sectors -> `data/cef/universe.json`."""
    rows = pq.read_table(args.supported).to_pylist()
    candidates, counts = cef.nav_candidates(rows)
    _log(f"candidates {counts}")
    known = supported_index(pq.read_table(args.supported))
    symbols = [c["base"] for c in candidates] + [c["nav"] for c in candidates]
    meta = fetch_metadata(_client(), symbols, args.data / "meta.json", supported=known, log=_log)[
        "symbols"
    ]
    funds, excluded = [], {}
    for c in candidates:
        name = (meta.get(c["base"]) or {}).get("name")
        nav_name = (meta.get(c["nav"]) or {}).get("name")
        reason = "no price-ticker name" if not name else cef.name_exclusion(name)
        entry = {
            "base": c["base"],
            "nav": c["nav"],
            "name": name,
            "nav_name": nav_name,
            "sector": cef.sector_of(nav_name or name),
            "asset_types": sorted({r["assetType"] for r in c["price_rows"]}),
            "exchanges": sorted({r["exchange"] for r in c["price_rows"]}),
            "price_window": [c["price_rows"][0]["startDate"], c["price_rows"][-1]["endDate"]],
            "nav_window": [c["nav_row"]["startDate"], c["nav_row"]["endDate"]],
        }
        if reason:
            excluded[c["base"]] = entry | {"reason": reason}
        else:
            funds.append(entry)
    result = {
        "rules": {
            "nav_symbol": "Tiingo supported row on NMFQS, ticker X<base>X, base 1-4 letters",
            "price_symbol": f"base listed on {sorted(cef.US_EXCHANGES)} as Stock or ETF",
            "window": f"both listings overlap {cef.DOWNLOAD_START}..{cef.DEV_END}",
            "names": {k: v.pattern for k, v in cef.EXCLUDE_PATTERNS.items()},
            "sectors": {k: v.pattern for k, v in cef.SECTOR_PATTERNS},
        },
        "counts": counts
        | {"kept": len(funds), "excluded_by_name": len(excluded)}
        | {"sectors": _tally(f["sector"] for f in funds)},
        "funds": funds,
        "excluded": excluded,
        "supported_sha256": json.loads(
            (args.supported.parent / "supported_tickers.json").read_text()
        )["parquet_sha256"],
    }
    write_json_atomic(args.data / "universe.json", result, indent=1, sort_keys=True)
    _log(
        f"kept {len(funds)}, excluded by name {len(excluded)}: {_tally(excluded[k]['reason'] for k in excluded)}"
    )
    return 0


def _tally(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def _universe(args: argparse.Namespace) -> dict:
    return json.loads((args.data / "universe.json").read_text())


def download(args: argparse.Namespace) -> int:
    """Price and NAV rows of every kept fund, 2009-01-01..2022-12-30 (resumable)."""
    funds = _universe(args)["funds"]
    known = supported_index(pq.read_table(args.supported))
    client = _client()
    for kind, key in (("prices", "base"), ("nav", "nav")):
        manifest = download_daily(
            client,
            [f[key] for f in funds],
            args.data / kind,
            start=cef.DOWNLOAD_START,
            end=cef.DEV_END,
            supported=known,
            log=lambda m, k=kind: _log(f"{k} {m}"),
        )
        _log(
            f"{kind}: {len(manifest['symbols'])} stored, {len(manifest['skipped'])} skipped, "
            f"{len(manifest['failed'])} failed"
        )
    return 0


# -- panel ----------------------------------------------------------------------------------


def _read(path: Path) -> dict[str, np.ndarray] | None:
    """date (ISO strings), close, adjClose and volume of one stored Tiingo file, or None."""
    if not path.exists():
        return None
    table = pq.read_table(path, columns=["date", "close", "adjClose", "volume"])
    if table.num_rows == 0:
        return None
    dates = np.array([d.isoformat() for d in table.column("date").to_pylist()])
    keep = dates <= cef.DEV_END
    return {
        "date": dates[keep],
        "close": table.column("close").to_numpy(zero_copy_only=False).astype(float)[keep],
        "adj": table.column("adjClose").to_numpy(zero_copy_only=False).astype(float)[keep],
        "volume": table.column("volume").to_numpy(zero_copy_only=False).astype(float)[keep],
    }


def _calendar(series: list[dict]) -> np.ndarray:
    """Sessions: dates on which at least 10 stored funds have a price row, through 2022-12-30."""
    counts: dict[str, int] = {}
    for s in series:
        for d in s["date"]:
            counts[d] = counts.get(d, 0) + 1
    return np.array(sorted(d for d, n in counts.items() if n >= 10 and d <= cef.DEV_END))


def _align(dates: np.ndarray, s: dict, key: str) -> np.ndarray:
    out = np.full(len(dates), np.nan)
    pos = np.searchsorted(dates, s["date"])
    ok = (pos < len(dates)) & (dates[np.minimum(pos, len(dates) - 1)] == s["date"])
    out[pos[ok]] = s[key][ok]
    return out


def load_raw(args: argparse.Namespace) -> tuple[np.ndarray, list[dict], list[dict]]:
    """Calendar, the kept funds with both files, and their aligned raw columns."""
    funds = _universe(args)["funds"]
    rows, kept = [], []
    for f in funds:
        price = _read(args.data / "prices" / f"{f['base']}.parquet")
        nav = _read(args.data / "nav" / f"{f['nav']}.parquet")
        kept.append(f | {"has_price": price is not None, "has_nav": nav is not None})
        if price is not None and nav is not None:
            rows.append((f, price, nav))
    dates = _calendar([p for _, p, _ in rows])
    aligned = [
        {
            "fund": f,
            "close": _align(dates, p, "close"),
            "adj": _align(dates, p, "adj"),
            "volume": _align(dates, p, "volume"),
            "nav": _align(dates, n, "close"),
            "nav_adj": _align(dates, n, "adj"),
        }
        for f, p, n in rows
    ]
    return dates, kept, aligned


def load_panel(args: argparse.Namespace) -> tuple[cef.Panel, dict]:
    """The panel of funds that pass the mapping audit (`artifacts/cef/audit.json`)."""
    audit = json.loads((args.out / "audit.json").read_text())
    passed = set(audit["passed"])
    dates, _, aligned = load_raw(args)
    use = [a for a in aligned if a["fund"]["base"] in passed]
    stack = {
        k: np.column_stack([a[k] for a in use])
        for k in ("close", "adj", "volume", "nav", "nav_adj")
    }
    panel = cef.Panel(
        dates=dates,
        symbols=[a["fund"]["base"] for a in use],
        sectors=[a["fund"]["sector"] for a in use],
        **stack,
    )
    return panel, audit


# -- audit ----------------------------------------------------------------------------------


def audit(args: argparse.Namespace) -> int:
    """NAV mapping audit, spot checks and eligibility counts -> `audit.json` (no returns)."""
    uni = _universe(args)
    dates, kept, aligned = load_raw(args)
    overrides = json.loads(args.overrides.read_text())["funds"]
    per_fund, passed, failed, undecided = {}, [], {}, []
    for f in kept:
        if not f["has_price"] or not f["has_nav"]:
            failed[f["base"]] = "no price rows" if not f["has_price"] else "no NAV rows"
    for a in aligned:
        f = a["fund"]
        result = cef.audit_fund(a["close"], a["nav"])
        distributions = np.isfinite(a["nav_adj"]) & np.isfinite(a["nav"]) & (a["nav"] > 0)
        ratio = a["nav_adj"][distributions] / a["nav"][distributions]
        result["nav_adj_differs"] = bool(len(ratio) and np.nanstd(ratio) > 1e-6)
        result["name_evidence"] = cef.name_evidence(f["name"], f["nav_name"])
        decision = overrides.get(f["base"])
        if result["name_evidence"] is False and decision is None:
            undecided.append(f["base"])
        result["first_shared"] = (
            str(dates[np.flatnonzero(np.isfinite(a["close"]) & np.isfinite(a["nav"]))[0]])
            if result["shared"]
            else None
        )
        per_fund[f["base"]] = result
        if decision and decision["decision"] == "exclude":
            result["passed"] = False
            failed[f["base"]] = f"identity override: {decision['reason']}"
        elif result["passed"]:
            passed.append(f["base"])
        else:
            if result["shared"] < cef.MIN_NAV_SESSIONS:
                reason = f"shared dates {result['shared']} < {cef.MIN_NAV_SESSIONS}"
            elif result["outside_share"] > cef.AUDIT_OUTSIDE_SHARE:
                reason = f"discount outside +-60% on {result['outside_share']:.1%} of shared dates"
            else:
                reason = f"NAV spikes on {result['nav_jumps']} of {result['shared']} shared dates"
            failed[f["base"]] = reason
    rng = np.random.default_rng(0)
    pool = sorted(per_fund)
    spot = sorted(rng.choice(pool, size=min(SPOT_CHECKS, len(pool)), replace=False).tolist())
    by_base = {f["base"]: f for f in uni["funds"]}
    spots = [
        {
            "base": b,
            "nav": by_base[b]["nav"],
            "name": by_base[b]["name"],
            "nav_name": by_base[b]["nav_name"],
            "sector": by_base[b]["sector"],
        }
        | {
            k: per_fund[b][k]
            for k in (
                "shared",
                "first_shared",
                "median_discount",
                "min_discount",
                "max_discount",
                "outside",
                "nav_jumps",
                "lag_corr",
                "nav_adj_differs",
                "stale_nav_days",
                "name_evidence",
                "passed",
            )
        }
        for b in spot
    ]
    # Eligibility per year on the audited panel (discounts and z-scores only, no returns).
    args_out = args.out
    args.out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args_out / "audit.json", {"passed": sorted(passed)}, indent=1)
    panel, _ = load_panel(args)
    sig = cef.panel_signals(panel)
    years = np.array([int(d[:4]) for d in panel.dates])
    per_year = {}
    for y in sorted(set(years.tolist())):
        rows = years == y
        listed = np.isfinite(panel.close[rows]) & (panel.close[rows] > 0)
        elig = sig.eligible[rows]
        small = (sig.half_spread_bp[rows] == cef.SMALL_HALF_SPREAD_BP) & elig
        per_year[str(y)] = {
            "funds_listed": int(listed.any(axis=0).sum()),
            "funds_eligible_any_day": int(elig.any(axis=0).sum()),
            "median_eligible_per_day": float(np.median(elig.sum(axis=1))),
            "eligible_fund_days": int(elig.sum()),
            "share_25bp_tier": float(small.sum() / elig.sum()) if elig.sum() else None,
            "funds_last_priced_this_year": int(
                (
                    (sig.last_row >= np.flatnonzero(rows)[0])
                    & (sig.last_row <= np.flatnonzero(rows)[-1])
                    & (sig.last_row < len(panel.dates) - 1)
                ).sum()
            ),
        }
    result = {
        "rules": {
            "shared_dates_min": cef.MIN_NAV_SESSIONS,
            "discount_bound": cef.DISCOUNT_BOUND,
            "outside_share_max": cef.AUDIT_OUTSIDE_SHARE,
            "nav_jump_day_rule": cef.NAV_JUMP,
            "calendar": "dates with >= 10 stored funds priced, 2009-01-02..2022-12-30",
        },
        "counts": {
            "candidates_after_names": len(kept),
            "with_price_rows": sum(f["has_price"] for f in kept),
            "with_nav_rows": sum(f["has_nav"] for f in kept),
            "with_both": len(aligned),
            "passed": len(passed),
            "failed": len(failed),
            "share_with_nav": sum(f["has_nav"] for f in kept) / len(kept) if kept else None,
            "nav_adj_differs": sum(r["nav_adj_differs"] for r in per_fund.values()),
            "peak_lag_zero": sum(
                1
                for r in per_fund.values()
                if r["lag_corr"].get("0") is not None
                and r["lag_corr"]["0"] >= max(v for v in r["lag_corr"].values() if v is not None)
            ),
            "sectors_passed": _tally(by_base[b]["sector"] for b in passed),
            "no_name_evidence": sum(r["name_evidence"] is False for r in per_fund.values()),
            "stale_nav_days": sum(r["stale_nav_days"] for r in per_fund.values()),
            "spike_days": sum(r["nav_jumps"] for r in per_fund.values()),
            "sessions": len(panel.dates),
        },
        "passed": sorted(passed),
        "failed": dict(sorted(failed.items())),
        "spot_checks": spots,
        "identity_overrides": overrides,
        "no_name_evidence_undecided": undecided,
        "per_year": per_year,
        "signal_counts": sig.counts,
        "per_fund": per_fund,
    }
    write_json_atomic(args_out / "audit.json", result, indent=1)
    print(json.dumps(result["counts"], indent=1))
    if undecided:
        print(f"decide these funds in {args.overrides}: {undecided}", file=sys.stderr)
        return 1
    return 0


# -- spreads --------------------------------------------------------------------------------


def spreads(args: argparse.Namespace) -> int:
    """SIP half-spreads of 20 seeded audited funds, 15:50-16:00 ET on three sessions."""
    from hft.history import DATA_BASE, HistoryError, ReadOnlyClient
    from hft.ml.index_timing import half_spreads_bps

    panel, _ = load_panel(args)
    rows = [int(np.searchsorted(panel.dates, d)) for d in SPREAD_SESSIONS]
    alive = [
        j
        for j in range(len(panel.symbols))
        if all(np.isfinite(panel.close[r, j]) and panel.close[r, j] > 0 for r in rows)
    ]
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(alive, size=min(SPREAD_FUNDS, len(alive)), replace=False).tolist())
    client = ReadOnlyClient()  # market-data keys from the environment; never printed
    out, medians = [], []
    try:
        for j in pick:
            symbol = panel.symbols[j]
            for day, r in zip(SPREAD_SESSIONS, rows, strict=True):
                start = datetime.combine(datetime.fromisoformat(day).date(), time(15, 50), NEW_YORK)
                params = {
                    "start": start.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "end": (start + timedelta(minutes=10))
                    .astimezone(UTC)
                    .strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "feed": "sip",
                    "sort": "asc",
                    "limit": 10000,
                }
                quotes, seen = [], 0
                while True:
                    payload = client.get(f"{DATA_BASE}/v2/stocks/{symbol}/quotes", params)
                    quotes += payload.get("quotes") or []
                    token = payload.get("next_page_token")
                    seen += 1
                    if not token or seen > 20:
                        break
                    params = {**params, "page_token": token}
                values, dropped = half_spreads_bps(quotes)
                median = float(np.median(values)) if len(values) else None
                if median is not None:
                    medians.append(median)
                out.append(
                    {
                        "symbol": symbol,
                        "sector": panel.sectors[j],
                        "date": day,
                        "quotes": len(values),
                        "dropped": dropped,
                        "median_half_spread_bp": median,
                        "close": float(panel.close[r, j]),
                        "tier_bp": None,
                    }
                )
    except HistoryError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 2
    sig = cef.panel_signals(panel)
    for o in out:
        j = panel.symbols.index(o["symbol"])
        r = int(np.searchsorted(panel.dates, o["date"]))
        o["tier_bp"] = float(sig.half_spread_bp[r, j])
    m = np.array(medians)
    result = {
        "feed": "sip",
        "window": "15:50:00-16:00:00 America/New_York, event-weighted quote updates",
        "sessions": list(SPREAD_SESSIONS),
        "funds": [panel.symbols[j] for j in pick],
        "median_of_medians_bp": float(np.median(m)) if len(m) else None,
        "p75_of_medians_bp": float(np.percentile(m, 75)) if len(m) else None,
        "share_above_tier": (
            sum(
                1
                for o in out
                if o["median_half_spread_bp"] is not None
                and o["median_half_spread_bp"] > o["tier_bp"]
            )
            / len(m)
            if len(m)
            else None
        ),
        "windows": out,
        "measured_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_json_atomic(args.out / "spreads.json", result, indent=1)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("median_of_medians_bp", "p75_of_medians_bp", "share_above_tier")
            }
        )
    )
    return 0


# -- run ------------------------------------------------------------------------------------

RANDOM_DRAWS = 20
BASE_CONFIG = {
    "method": cef.METHOD,
    "universe": "tiingo-nav-cef-2009-2022",
    "execution": "close of t+1",
    "costs": "15 bp, 25 bp under $20M 63-session dollar volume, half-cent floor",
    "z_window": cef.WINDOW,
    "years": "2011-2022",
}


def plan() -> list[tuple[str, dict]]:
    """The four pre-registered trials, in spec order."""
    threshold = {"rule": "threshold", "positions": cef.MAX_POSITIONS, "sector_cap": cef.SECTOR_CAP}
    return [
        ("cef-z2-h63", BASE_CONFIG | threshold | {"entry_z": -2.0, "max_hold": 63}),
        ("cef-z2-h126", BASE_CONFIG | threshold | {"entry_z": -2.0, "max_hold": 126}),
        ("cef-z15-h63", BASE_CONFIG | threshold | {"entry_z": -1.5, "max_hold": 63}),
        ("cef-rank-top10-h63", BASE_CONFIG | {"rule": "rank", "top": cef.TOP, "max_hold": 63}),
    ]


def _trades(panel: cef.Panel, sig: cef.Signals, config: dict, first_entry: int):
    if config["rule"] == "threshold":
        return cef.simulate_threshold(
            panel, sig, config["entry_z"], config["max_hold"], first_entry=first_entry
        )
    return cef.simulate_rank(
        panel, sig, config["max_hold"], first_entry=first_entry, top=config["top"]
    )


def _write(out: Path, name: str, config: dict, panel, sig, trades, late) -> dict:
    folds, daily, dates = cef.evaluate(panel, sig, trades, late=late)
    return write_variant(
        out,
        name,
        config | {"name": name},
        folds,
        daily,
        dates,
        hold=config["max_hold"],
        per_fold_3x=False,
    )


def _decomposition(panel, sig, trades) -> dict:
    """Mean per-trade returns (bp): price, own NAV, basket price and basket NAV, and the
    split of the excess into NAV excess and discount change."""
    gross = cef.trade_returns(panel, sig, trades, 0.0)
    net = cef.trade_returns(panel, sig, trades)
    own_nav = cef.nav_returns(panel, trades)
    basket = cef.basket_returns(panel, sig, trades)
    basket_nav = cef.basket_returns(panel, sig, trades, nav=True)
    ok = np.isfinite(gross) & np.isfinite(own_nav) & np.isfinite(basket) & np.isfinite(basket_nav)
    bp = lambda x: float(np.mean(x[ok]) * 1e4) if ok.any() else None
    excess_gross = gross - basket
    nav_part = own_nav - basket_nav
    return {
        "trades_with_nav": int(ok.sum()),
        "price_gross_bp": bp(gross),
        "price_net_bp": bp(net),
        "own_nav_bp": bp(own_nav),
        "basket_price_bp": bp(basket),
        "basket_nav_bp": bp(basket_nav),
        "excess_gross_bp": bp(excess_gross),
        "nav_excess_bp": bp(nav_part),
        "discount_change_bp": bp(excess_gross - nav_part),
    }


def _random(panel, sig, trades, value: float) -> dict:
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(RANDOM_DRAWS):
        fake = cef.random_matched(panel, sig, trades, rng)
        net = cef.trade_returns(panel, sig, fake)
        base = cef.basket_returns(panel, sig, fake)
        ok = np.isfinite(net) & np.isfinite(base)
        draws.append(float(np.mean(net[ok] - base[ok]) * 1e4))
    d = np.array(draws)
    return {
        "draws": RANDOM_DRAWS,
        "excess_bp_per_trade": {
            "mean": float(d.mean()),
            "min": float(d.min()),
            "max": float(d.max()),
        },
        "trial_excess_bp_per_trade": value,
        "trial_percentile": float((d < value).mean() * 100),
    }


def _one_year(folder: Path, year: int, hold: int) -> dict:
    from hft.ml.rule_tests import block_interval
    from hft.ml.wave2 import LEVEL

    daily = np.load(folder / "oos-daily.npy")
    holding = np.load(folder / "oos-holding.npy")
    active = np.load(folder / "oos-active.npy")
    dates = np.load(folder / "oos-dates.npy")
    rows = np.array([d.startswith(str(year)) for d in dates]) & active
    diff = (daily - holding)[rows]
    if diff.size < 9:
        return {"active_days": int(diff.size)}
    # A block of `hold` days does not fit one year's few entry days: use a third of them.
    block = max(3, min(hold, diff.size // 3))
    low, high = block_interval(diff, np.random.default_rng(0), block=block, level=LEVEL)
    return {
        "active_days": int(diff.size),
        "excess_bp": float(diff.mean() * 1e4),
        "ci_bp": [low * 1e4, high * 1e4],
        "block": block,
        "net_bp": float(daily[rows].mean() * 1e4),
    }


def run(args: argparse.Namespace) -> int:
    """Score the four trials and write the controls (never rescored unless --overwrite)."""
    panel, _ = load_panel(args)
    sig = cef.panel_signals(panel)
    first_entry = int(np.flatnonzero(np.char.startswith(panel.dates.astype(str), "2011"))[0])
    _log(
        f"{len(panel.symbols)} funds, {len(panel.dates)} sessions, first entry {panel.dates[first_entry]}"
    )
    controls: dict[str, dict] = {}
    for name, config in plan():
        folder = args.out / variant_id(config | {"name": name})
        trades, late = _trades(panel, sig, config, first_entry)
        if (folder / "summary.json").exists() and not args.overwrite:
            summary = json.loads((folder / "summary.json").read_text())
            _log(f"{name}: already scored ({folder.name}); controls recomputed")
        else:
            summary = _write(args.out, name, config, panel, sig, trades, late)
        net = cef.trade_returns(panel, sig, trades)
        base = cef.basket_returns(panel, sig, trades)
        ok = np.isfinite(net) & np.isfinite(base)
        per_trade_excess = float(np.mean(net[ok] - base[ok]) * 1e4) if ok.any() else None
        cfg = config | {"name": f"control-random-{name}", "control": True}
        fake = cef.random_matched(panel, sig, trades, np.random.default_rng(0))
        _write(args.out, cfg["name"], cfg, panel, sig, fake, 0)
        tiers = np.array([sig.half_spread_bp[t.signal, t.column] for t in trades])
        controls[name] = {
            "variant": summary["variant"],
            "trades": len(trades),
            "unresolved_late": late,
            "exits": _tally(t.reason for t in trades),
            "mean_hold_sessions": float(np.mean([t.exit - t.entry for t in trades]))
            if trades
            else None,
            "share_25bp_tier": float((tiers == cef.SMALL_HALF_SPREAD_BP).mean())
            if trades
            else None,
            "sectors": _tally(panel.sectors[t.column] for t in trades),
            "distinct_funds": len({t.column for t in trades}),
            "excess_bp_per_trade": per_trade_excess,
            "decomposition": _decomposition(panel, sig, trades),
            "random_matched": _random(panel, sig, trades, per_trade_excess or 0.0),
            "year_2022": _one_year(folder, 2022, config["max_hold"]),
        }
        _log(f"{name}: trades {len(trades)} late {late} excess/trade {per_trade_excess}")
    basket_cfg = BASE_CONFIG | {
        "rule": "rank",
        "top": 10**6,
        "max_hold": 63,
        "name": "control-basket-monthly-h63",
        "control": True,
    }
    trades, late = _trades(panel, sig, basket_cfg, first_entry)
    basket = _write(args.out, basket_cfg["name"], basket_cfg, panel, sig, trades, late)
    controls["basket"] = {
        "rule": "every eligible fund entered monthly, held 63 sessions, with costs",
        "net_bp_per_cohort": basket["net_bp"],
        "sharpe": basket["sharpe"],
        "trades": basket["trades"],
    }
    controls["activist_exclusion"] = (
        "not run: no free list of activist campaigns against closed-end funds was found "
        "(disclosed as the spec allows)"
    )
    write_json_atomic(args.out / "controls.json", controls, indent=1)
    return 0


# -- summarize ------------------------------------------------------------------------------


def verdict(s: dict, pbo_value: float | None) -> str:
    """The spec's rule: pass, then candidate at ledger-form DSR >= 0.9 and PBO < 0.5."""
    if not s["passed"]:
        return "fail"
    if s["deflated_sharpe"] >= 0.9 and pbo_value is not None and pbo_value < 0.5:
        return "candidate"
    return "pass below the gate"


def summarize(args: argparse.Namespace) -> int:
    """Score the trials at ledger trials + 4 (both DSR forms), PBO, verdicts; `--record`
    appends the four trial rows once (controller only)."""
    result = wave2_summarize(
        args.out,
        method=cef.METHOD,
        expected=args.expected,
        ledger=args.record,
        record=args.record is not None,
        pbo_per_session=True,
        dsr="full",
    )
    order = {name: i for i, (name, _) in enumerate(plan())}
    rows = []
    for v in sorted(result["variants"].values(), key=lambda v: order.get(v["name"], 99)):
        rows.append(
            {
                "name": v["name"],
                "id": v["variant"],
                "trades": v["trades"],
                "net_bp_trade": v["net_bp"],
                "excess_bp_trade": v["excess_bp"],
                "ci_bp": [v["ci_low"] * 1e4, v["ci_high"] * 1e4],
                "net_bp_3x": v["net_bp_3x"],
                "sharpe": v["mean_sharpe"],
                "dsr_ledger": v["deflated_sharpe"],
                "dsr_full": v.get("deflated_sharpe_full"),
                "fold_excess_bp": v["fold_excess_bp"],
                "passed": v["passed"],
                "verdict": verdict(v, result["pbo"]),
            }
        )
    write_json_atomic(
        args.out / "comparison.json",
        {"trials": result["trials"], "pbo": result["pbo"], "rows": rows},
        indent=2,
    )
    print(
        "| trial | trades | net bp/trade | excess bp/trade | 98.75% CI | 3x bp | Sharpe | DSR ledger | DSR full | verdict |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(
            f"| {r['name']} | {r['trades']} | {r['net_bp_trade']:+.1f} | {r['excess_bp_trade']:+.1f} "
            f"| {r['ci_bp'][0]:+.1f} to {r['ci_bp'][1]:+.1f} | {r['net_bp_3x']:+.1f} | {r['sharpe']:.2f} "
            f"| {r['dsr_ledger']:.2f} | {r['dsr_full']:.2f} | {r['verdict']} |"
        )
    print(f"trials={result['trials']} pbo={result['pbo']} complete={result['complete']}")
    for r in rows:
        cells = " ".join(f"{y}:{x:+.0f}" for y, x in sorted(r["fold_excess_bp"].items()))
        print(f"per-year excess bp {r['name']}: {cells}")
    text = controls_table(result)
    if text:
        print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of every subcommand."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    handlers = (
        ("universe", universe),
        ("download", download),
        ("audit", audit),
        ("spreads", spreads),
        ("run", run),
    )
    for name, handler in handlers:
        cmd = sub.add_parser(name)
        cmd.set_defaults(handler=handler)
        cmd.add_argument("--data", type=Path, default=DATA)
        cmd.add_argument("--supported", type=Path, default=SUPPORTED)
        cmd.add_argument("--out", type=Path, default=OUT)
        cmd.add_argument("--overrides", type=Path, default=OVERRIDES)
        cmd.add_argument(
            "--overwrite", action="store_true", help="rescore trials that already have a summary"
        )
    summ = sub.add_parser("summarize", help="print the tables; --record appends ledger rows")
    summ.set_defaults(handler=summarize)
    summ.add_argument("--out", type=Path, default=OUT)
    summ.add_argument("--expected", type=int, default=cef.EXPECTED)
    summ.add_argument("--record", type=Path, help="append ledger rows to this file (controller)")
    return parser


if __name__ == "__main__":
    sys.exit(main())
