"""Common artifacts, scoring and ledger rows for research wave 2 (methods A-D).

Each variant is written in the sleeve layout (`hft.ml.sleeve_train`):
`<out>/<variant>/{config.json, fold-<year>-metrics.json, oos-daily.npy, oos-dates.npy,
oos-holding.npy, summary.json}`. `wave2_summarize` scores a method's variants with the
spec's rules (docs/specs/2026-12-27-research-wave-2-design.md):

- pass: moving-block (21-session blocks) bootstrap 98.75% CI low of the pooled daily difference to holding > 0, every
  validation year's total at 3x costs > 0, and mean daily difference > 0. Requiring EVERY
  fold positive at 3x is stricter than the listing rule's single pooled 3x net; it follows
  the sleeve rule convention (`hft.ml.sleeve_search.ledger_row`) so one strong year
  cannot carry a variant whose other years lose at 3x;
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
from .evaluate import deflated_sharpe, report
from .rl_train import pbo
from .rule_tests import block_interval
from .sleeve_search import LEDGER, oos_matrix

LEVEL = 98.75
DSR_GATE = 0.9
PBO_LIMIT = 0.5
PBO_BLOCKS = 16
BLOCK = 21  # hold-21 daily series overlap, so resample 21-session blocks
BROAD_MARKER = " [broad:sp500-2026-12-26]"


@dataclass
class FoldResult:
    """One validation year: daily strategy and holding series, trade returns, 3x total."""

    daily: np.ndarray
    holding: np.ndarray
    trades: np.ndarray
    at_3x_total: float
    extra: dict = field(default_factory=dict)


def variant_id(config: dict) -> str:
    """First 12 hex digits of the SHA-256 of the config's sorted-key JSON."""
    text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def write_variant(
    out: Path,
    name: str,
    config: dict,
    folds: dict[int, FoldResult],
    daily: np.ndarray,
    dates: np.ndarray,
) -> dict:
    """Write one variant's artifacts under `out/<variant_id>/` and return its summary.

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
        metrics = report(fold.daily, fold.holding, fold.trades)
        metrics["at_3x"] = {"total": float(fold.at_3x_total)}
        metrics.update(fold.extra)
        (target / f"fold-{year}-metrics.json").write_text(json.dumps(metrics, indent=2))
        fold_summary[str(year)] = {
            "daily_difference": metrics["daily_difference"],
            "sharpe": metrics["strategy"].get("sharpe", 0.0),
            "trades": metrics["trades"],
            "at_3x": {"total": float(fold.at_3x_total)},
        }
    holding = np.concatenate([np.asarray(folds[y].holding, float) for y in sorted(folds)])
    daily = np.asarray(daily, float)
    joined = np.concatenate([np.asarray(folds[y].daily, float) for y in sorted(folds)])
    if joined.shape != daily.shape or not np.allclose(daily, joined, equal_nan=True):
        raise ValueError("pooled daily series must be the folds' days in year order")
    np.save(target / "oos-daily.npy", daily)
    np.save(target / "oos-dates.npy", np.asarray(dates).astype("U10"))
    np.save(target / "oos-holding.npy", holding)
    trades = np.concatenate([np.asarray(folds[y].trades, float) for y in sorted(folds)] or [[]])
    pooled = report(daily, holding, trades, confidence=LEVEL)
    values = list(fold_summary.values())
    mean_diff = float(np.mean([f["daily_difference"] for f in values])) if values else 0.0
    ci_low, ci_high = block_interval(
        daily - holding, np.random.default_rng(0), block=BLOCK, level=LEVEL
    )
    summary = {
        "variant": vid,
        "name": name,
        "folds": fold_summary,
        "mean_daily_difference": mean_diff,
        "mean_sharpe": float(np.mean([f["sharpe"] for f in values])) if values else 0.0,
        "days": len(daily),
        "trades": int(sum(f["trades"] for f in values)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "per_trade": pooled["per_trade"],
        "hit_rate": pooled["hit_rate"],
        "passed": bool(
            values and ci_low > 0 and mean_diff > 0 and all(f["at_3x"]["total"] > 0 for f in values)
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
    `net bp` is the trade-weighted per-trade net; the CI cell is the pooled 98.75% bound
    on the daily difference to holding; `3x net bp` is the mean fold total at 3x (%/yr).
    """
    folds = list(summary["folds"].values())
    at_3x = float(np.mean([f["at_3x"]["total"] for f in folds])) * 100.0 if folds else 0.0
    broad = BROAD_MARKER if config.get("universe") == "broad" else ""
    params = ", ".join(f"{k}={config[k]}" for k in sorted(config)) or "-"
    cells = [
        day.isoformat(),
        f"{method} {summary['variant']} {summary['name']}{broad}",
        "sleeve",
        params,
        21,
        summary["trades"],
        f"{summary.get('per_trade', 0.0) * 1e4:+.1f} bp/trade",
        f"{LEVEL:g}%/day: {summary['ci_low'] * 1e4:+.1f} .. {summary['ci_high'] * 1e4:+.1f} bp",
        f"{summary.get('hit_rate', 0.0):.2f}",
        f"{at_3x:+.1f}%/yr",
        f"{summary['mean_daily_difference'] * 1e4:+.1f} bp/day",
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
