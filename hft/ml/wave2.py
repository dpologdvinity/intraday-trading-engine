"""Common artifacts, scoring and ledger rows for research wave 2 (methods A-D).

Each variant is written in the sleeve layout (`hft.ml.sleeve_train`):
`<out>/<variant>/{config.json, fold-<year>-metrics.json, oos-daily.npy, oos-dates.npy,
oos-holding.npy, summary.json}`. `wave2_summarize` scores a method's variants with the
spec's rules (docs/specs/2026-12-27-research-wave-2-design.md):

Series convention (matches `hft.ideas.harness.run_idea`, which computed every ledger row so
far): a fold's `daily` value on day d is the mean net return of the cohort entered on d,
held `hold` sessions (21 for methods A, B, D; 1 for C, whose series is a true daily
return). Nothing is compounded day by day. The fold Sharpe is
`mean / std(ddof=1) * sqrt(252 / hold)` of the cohort net series; the 3x check is the mean
of the fold's cohort series at 3x costs, in bp per trade; the DSR uses the pooled cohort
days. Every statistic (Sharpe, mean difference, 3x mean, bootstrap, DSR days) uses only
ACTIVE days (at least one entry), exactly like the harness's `_daily_means` series.

- pass: moving-block bootstrap (blocks of `max(3, hold)` days) 98.75% CI low of the pooled
  difference to holding > 0, every validation year's 3x mean > 0, and mean difference
  > 0. Requiring EVERY fold positive at 3x is stricter than the listing rule's single
  pooled 3x net; it follows the sleeve rule convention (`hft.ml.sleeve_search.ledger_row`)
  so one strong year cannot carry a variant whose other years lose at 3x;
- candidate: pass, DSR >= 0.9 (trials = ledger trials + the method's variants) and CSCV
  PBO < 0.5 over the complete variant set.
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ..ideas.harness import append_ledger_row, ledger_trials
from .evaluate import TRADING_DAYS, deflated_sharpe
from .rl_train import pbo
from .rule_tests import block_interval
from .sleeve_search import LEDGER, oos_matrix

LEVEL = 98.75
DSR_GATE = 0.9
PBO_LIMIT = 0.5
PBO_BLOCKS = 16
HOLD = 21
BROAD_MARKER = " [broad:sp500-2026-12-26]"


@dataclass
class FoldResult:
    """One validation year: cohort net and holding series, trade returns, cohort net at 3x.

    `daily`, `holding`, `net_3x` and `active` share the fold's days; `trades` are per-trade
    nets. `active` marks days with at least one entry (None: every day). Statistics use
    the active days only, as the idea harness's entry-day series does; idle days stay in
    the full-length `oos-daily.npy` as zeros.
    """

    daily: np.ndarray
    holding: np.ndarray
    trades: np.ndarray
    net_3x: np.ndarray
    active: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


def cohort_sharpe(series: np.ndarray, hold: int = HOLD) -> float:
    """Sharpe of a cohort series annualised by holds per year, as the idea harness does."""
    series = np.asarray(series, float)
    if len(series) < 2 or not series.std(ddof=1) > 0:
        return 0.0
    return float(series.mean() / series.std(ddof=1) * np.sqrt(TRADING_DAYS / hold))


def variant_id(config: dict) -> str:
    """First 12 hex digits of the SHA-256 of the config's sorted-key JSON."""
    text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _active(fold: FoldResult) -> np.ndarray:
    """Boolean mask of the fold's entry days (every day when `active` is None)."""
    n = len(np.asarray(fold.daily))
    if fold.active is None:
        return np.ones(n, bool)
    on = np.asarray(fold.active, bool)
    if on.shape != (n,):
        raise ValueError("FoldResult.active must have one flag per fold day")
    return on


def write_variant(
    out: Path,
    name: str,
    config: dict,
    folds: dict[int, FoldResult],
    daily: np.ndarray,
    dates: np.ndarray,
    *,
    hold: int = HOLD,
) -> dict:
    """Write one variant's artifacts under `out/<variant_id>/` and return its summary.

    `hold` is the sessions each value spans (21 for cohort series, 1 for daily returns);
    it sets the Sharpe annualisation and the bootstrap block `max(3, hold)`.

    `daily`/`dates` are the pooled out-of-sample series (the folds' days in order); the
    pooled holding is the folds' holding series concatenated in year order.
    """
    vid = variant_id(config)
    target = Path(out) / vid
    target.mkdir(parents=True, exist_ok=True)
    (target / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True))
    fold_summary: dict[str, dict] = {}
    for year in sorted(folds):
        fold = folds[year]
        on = _active(fold)
        daily_f = np.asarray(fold.daily, float)[on]
        hold_f = np.asarray(fold.holding, float)[on]
        net3 = np.asarray(fold.net_3x, float)[on]
        trades_f = np.asarray(fold.trades, float)
        at_3x = {
            "mean_bp": float(net3.mean() * 1e4) if len(net3) else float("nan"),
            "trades": len(trades_f),
        }
        fold_out = {
            "daily_difference": float(np.mean(daily_f - hold_f)) if len(daily_f) else 0.0,
            "sharpe": cohort_sharpe(daily_f, hold),
            "net_bp": float(daily_f.mean() * 1e4) if len(daily_f) else 0.0,
            "trades": len(trades_f),
            "per_trade": float(trades_f.mean()) if len(trades_f) else 0.0,
            "hit_rate": float((trades_f > 0).mean()) if len(trades_f) else 0.0,
            "days": len(daily_f),
            "calendar_days": len(on),
            "at_3x": at_3x,
        }
        metrics = {**fold_out, "hold": hold, **fold.extra}
        (target / f"fold-{year}-metrics.json").write_text(json.dumps(metrics, indent=2))
        fold_summary[str(year)] = fold_out
    holding = np.concatenate([np.asarray(folds[y].holding, float) for y in sorted(folds)])
    daily = np.asarray(daily, float)
    joined = np.concatenate([np.asarray(folds[y].daily, float) for y in sorted(folds)])
    if joined.shape != daily.shape or not np.allclose(daily, joined, equal_nan=True):
        raise ValueError("pooled daily series must be the folds' days in year order")
    np.save(target / "oos-daily.npy", daily)
    np.save(target / "oos-dates.npy", np.asarray(dates).astype("U10"))
    np.save(target / "oos-holding.npy", holding)
    mask = np.concatenate([_active(folds[y]) for y in sorted(folds)])
    trades = np.concatenate([np.asarray(folds[y].trades, float) for y in sorted(folds)] or [[]])
    values = list(fold_summary.values())
    mean_diff = float(np.mean([f["daily_difference"] for f in values])) if values else 0.0
    ci_low, ci_high = block_interval(
        (daily - holding)[mask], np.random.default_rng(0), block=max(3, hold), level=LEVEL
    )
    summary = {
        "variant": vid,
        "name": name,
        "folds": fold_summary,
        "mean_daily_difference": mean_diff,
        "mean_sharpe": float(np.mean([f["sharpe"] for f in values])) if values else 0.0,
        "days": int(mask.sum()),
        "active_days": int(mask.sum()),
        "calendar_days": len(daily),
        "trades": int(sum(f["trades"] for f in values)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "hold": hold,
        "net_bp": float(daily[mask].mean() * 1e4) if mask.any() else 0.0,
        "excess_bp": mean_diff * 1e4,
        "net_bp_3x": float(np.mean([f["at_3x"]["mean_bp"] for f in values])) if values else 0.0,
        "per_trade": float(trades.mean()) if len(trades) else 0.0,
        "hit_rate": float((trades > 0).mean()) if len(trades) else 0.0,
        "passed": bool(
            values
            and ci_low > 0
            and mean_diff > 0
            and all(f["at_3x"]["mean_bp"] > 0 for f in values)
        ),
    }
    (target / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _variants(out: Path, method: str | None = None) -> list[str]:
    """Variant folders under `out`; with `method`, only configs whose `method` matches.

    Configs without a `method` key always count, so other methods are unaffected. A
    control written with a different method key (e.g. `volmom-control`) is skipped.
    """
    names = []
    for p in sorted(Path(out).iterdir()):
        if not (p.is_dir() and (p / "summary.json").exists() and (p / "config.json").exists()):
            continue
        if (
            method is not None
            and json.loads((p / "config.json").read_text()).get("method", method) != method
        ):
            continue
        names.append(p.name)
    return names


def ledger_row(method: str, summary: dict, config: dict, trials: int, day: date) -> str:
    """One idea-ledger row for a wave-2 variant, with the units written into each cell.

    The signal cell is always `sleeve` (so `hft.ideas.proposer.parse_ledger` accepts it;
    `meta`/`rank` are not idea-harness signals) and the idea cell starts with the method.
    Units match the idea harness rule rows: `net bp` is the mean cohort net (bp/trade);
    the CI cell is the pooled 98.75% block-bootstrap bound on the difference to holding;
    `3x net bp` is the mean of the folds' 3x cohort means (bp/trade); `excess bp` is the
    mean difference to holding (bp/trade); hold is the variant's `hold`.
    """
    broad = BROAD_MARKER if config.get("universe") == "broad" else ""
    params = ", ".join(f"{k}={config[k]}" for k in sorted(config)) or "-"
    cells = [
        day.isoformat(),
        f"{method} {summary['variant']} {summary['name']}{broad}",
        "sleeve",
        params,
        summary.get("hold", HOLD),
        summary["trades"],
        f"{summary['net_bp']:+.1f} bp/trade",
        f"{LEVEL:g}%: {summary['ci_low'] * 1e4:+.1f} .. {summary['ci_high'] * 1e4:+.1f} bp",
        f"{summary.get('hit_rate', 0.0):.2f}",
        f"{summary['net_bp_3x']:+.1f} bp/trade",
        f"{summary['excess_bp']:+.1f} bp/trade",
        f"{summary['mean_sharpe']:.2f}",
        f"{summary['deflated_sharpe']:.2f} ({trials} trials)",
        "pass (wave-2 rule)" if summary["passed"] else "fail (wave-2 rule)",
    ]
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def wave2_summarize(
    out: Path,
    *,
    method: str,
    expected: int,
    trials: int | None = None,
    ledger: Path | None = None,
    record: bool = False,
    blocks: int = PBO_BLOCKS,
    day: date | None = None,
) -> dict:
    """Score every variant under `out`, write `out/summary.json` and return it.

    Trials = max(`trials`, ledger trials + `expected`). PBO is computed only when all
    `expected` variants exist and the aligned matrix has at least `blocks` rows (else
    None, and no variant is a candidate). With `record`, appends one ledger row per
    variant whose `<method> <variant>` idea prefix is not in the ledger yet.
    """
    out = Path(out)
    ledger = LEDGER if ledger is None else Path(ledger)
    count = max(trials or 0, ledger_trials(ledger) + expected)
    names = _variants(out, method)
    summaries = {v: json.loads((out / v / "summary.json").read_text()) for v in names}
    configs = {v: json.loads((out / v / "config.json").read_text()) for v in names}
    value = None
    if names and len(names) == expected:
        matrix = oos_matrix(out, names)
        if len(matrix) >= blocks:
            value = float(pbo(matrix, blocks=blocks))
    for v, s in summaries.items():
        s["deflated_sharpe"] = deflated_sharpe(s["mean_sharpe"], count, s["days"])
        s["candidate"] = bool(
            s["passed"]
            and s["deflated_sharpe"] >= DSR_GATE
            and value is not None
            and value < PBO_LIMIT
        )
    result = {
        "method": method,
        "trials": count,
        "expected": expected,
        "complete": len(names) == expected,
        "pbo": value,
        "variants": summaries,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    if record:
        text = ledger.read_text() if ledger.exists() else ""
        for v in names:
            if f"| {method} {v} " in text:
                continue
            row = ledger_row(
                method, summaries[v], configs[v], count, day or datetime.now(UTC).date()
            )
            append_ledger_row(ledger, row)
    return result
