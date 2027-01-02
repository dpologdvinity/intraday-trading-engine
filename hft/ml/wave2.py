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
- the DSR uses ONE pooled Sharpe over all active days of all folds (as the harness feeds
  `deflated_sharpe`); `mean_fold_sharpe` is information only. The pooled block bootstrap
  runs over the concatenated active days and so spans year boundaries, as the harness's
  does;
- PBO basis: idle days are NaN, not 0, in the PBO matrix (`oos-active.npy` marks them) and
  the CSCV Sharpe is NaN-aware, so a variant that idles more (a higher meta tau) is ranked
  on the same active-day basis as its DSR rather than diluted by zeros;
- a fold with no active day (`zero_active_folds`) fails the pass rule;
- event rules (earnings drift) may score with `per_fold_3x=False`: the pass rule is then
  `ci_low > 0`, pooled 3x mean > 0 and mean difference > 0, with no per-year 3x
  requirement (the summary records `per_fold_3x`);
- `pbo_per_session=True` builds the PBO matrix on a per-session basis (each cohort value
  divided by the variant's `hold`, idle days NaN) so variants with different holds rank
  on comparable returns; the summary records `pbo_basis` (`per_session` or `cohort`);
- a config with a truthy `control` flag marks a control variant: it is scored and
  written but excluded from the trial count, the PBO matrix and the ledger rows, and is
  listed separately under the summary's `controls`;
- candidate: pass, DSR >= 0.9 (trials = ledger trials + the method's variants) and CSCV
  PBO < 0.5 over the complete variant set;
- `wave2_summarize(dsr="full")` (evaluation conventions v2, families pre-registered from
  2027-01-03): each variant also gets `skew`, `kurtosis` (Pearson) of its pooled active-day
  series and `deflated_sharpe_full` (`full_dsr`: per-cohort Sharpe and moments, periods per year
  252 / hold, effective observations days / hold for overlapping cohorts; the meta
  control's gain uses the same basis); the candidate gate and the ledger
  row's DSR cell use the full value, and the cell also prints the normal one. The default
  `dsr="normal"` writes exactly what earlier families wrote.
"""

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ..ideas.harness import append_ledger_row, ledger_trials
from ..ideas.signals import REGISTRY
from .evaluate import TRADING_DAYS, deflated_sharpe, deflated_sharpe_full, return_moments
from .rl_train import pbo
from .rule_tests import block_interval
from .sleeve_search import LEDGER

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


def write_json_atomic(path: Path, value, **dump) -> None:
    """Write `value` as JSON to `path` via a temp file in the same folder and `os.replace`.

    A crash (or a preempted VM) before the replace leaves any previous file intact, so a
    reader never sees a truncated summary or config. Missing parent folders are created.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temp.write_text(json.dumps(value, **dump))
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def write_variant(
    out: Path,
    name: str,
    config: dict,
    folds: dict[int, FoldResult],
    daily: np.ndarray,
    dates: np.ndarray,
    *,
    hold: int = HOLD,
    per_fold_3x: bool = True,
) -> dict:
    """Write one variant's artifacts under `out/<variant_id>/` and return its summary.

    `per_fold_3x` (default True) requires every validation year's 3x mean to be positive;
    False requires only the pooled 3x mean (`net_bp_3x`) to be positive.

    `hold` is the sessions each value spans (21 for cohort series, 1 for daily returns);
    it sets the Sharpe annualisation and the bootstrap block `max(3, hold)`.

    `daily`/`dates` are the pooled out-of-sample series (the folds' days in order); the
    pooled holding is the folds' holding series concatenated in year order.
    """
    vid = variant_id(config)
    target = Path(out) / vid
    target.mkdir(parents=True, exist_ok=True)
    write_json_atomic(target / "config.json", config, indent=2, sort_keys=True)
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
        write_json_atomic(target / f"fold-{year}-metrics.json", metrics, indent=2)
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
    np.save(target / "oos-active.npy", mask)
    trades = np.concatenate([np.asarray(folds[y].trades, float) for y in sorted(folds)] or [[]])
    values = list(fold_summary.values())
    zero = [y for y, f in fold_summary.items() if f["days"] == 0]
    used = [f for f in values if f["days"] > 0]
    # Pooled over all active days, as `run_idea`'s excess; per-fold means are information.
    diff = (daily - holding)[mask]
    mean_diff = float(diff.mean()) if diff.size else float("nan")
    fold_excess = {y: f["daily_difference"] * 1e4 for y, f in fold_summary.items() if f["days"]}
    pooled = cohort_sharpe(daily[mask], hold)
    ci_low, ci_high = block_interval(
        (daily - holding)[mask], np.random.default_rng(0), block=max(3, hold), level=LEVEL
    )
    summary = {
        "variant": vid,
        "name": name,
        "folds": fold_summary,
        "mean_daily_difference": mean_diff,
        "sharpe": pooled,
        "mean_sharpe": pooled,
        "mean_fold_sharpe": float(np.mean([f["sharpe"] for f in used])) if used else 0.0,
        "zero_active_folds": zero,
        "days": int(mask.sum()),
        "active_days": int(mask.sum()),
        "calendar_days": len(daily),
        "trades": int(sum(f["trades"] for f in values)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "hold": hold,
        "net_bp": float(daily[mask].mean() * 1e4) if mask.any() else 0.0,
        "excess_bp": mean_diff * 1e4,
        "fold_excess_bp": fold_excess,
        "net_bp_3x": (
            float(np.nanmean([f["at_3x"]["mean_bp"] for f in used])) if used else float("nan")
        ),
        "per_trade": float(trades.mean()) if len(trades) else 0.0,
        "hit_rate": float((trades > 0).mean()) if len(trades) else 0.0,
    }
    net_3x = summary["net_bp_3x"]
    cost_ok = all(f["at_3x"]["mean_bp"] > 0 for f in values) if per_fold_3x else bool(net_3x > 0)
    summary["per_fold_3x"] = per_fold_3x
    summary["passed"] = bool(values and not zero and ci_low > 0 and mean_diff > 0 and cost_ok)
    write_json_atomic(target / "summary.json", summary, indent=2)
    return summary


def _variants(out: Path, method: str | None = None, *, controls: bool = False) -> list[str]:
    """Variant folders under `out`; with `method`, only configs whose `method` matches.

    Configs with a truthy `control` flag are left out unless `controls` is True, in which
    case only those are returned.

    Configs without a `method` key always count, so other methods are unaffected. A
    control written with a different method key (e.g. `volmom-control`) is skipped.
    """
    names = []
    for p in sorted(Path(out).iterdir()):
        if not (p.is_dir() and (p / "summary.json").exists() and (p / "config.json").exists()):
            continue
        config = json.loads((p / "config.json").read_text())
        if method is not None and config.get("method", method) != method:
            continue
        if bool(config.get("control")) != controls:
            continue
        names.append(p.name)
    return names


# Methods scored on daily (or per-active-day) series: their ledger rows use per-day units.
# `timing` is family K (hft.ml.index_timing: daily SPY timing rules with cash at zero);
# `l2_all_us` is family L2 (hft.ml.l2_all_us: monthly banded books marked daily).
SLEEVE_METHODS = frozenset({"volmom", "xsec", "combo", "tranche", "timing", "l2_all_us"})


def _num(value: float, fmt: str, unit: str) -> str:
    """`value` formatted with its unit, or "n/a" when it is not finite."""
    value = float(value)
    return f"{value:{fmt}} {unit}" if np.isfinite(value) else "n/a"


def ledger_row(method: str, summary: dict, config: dict, trials: int, day: date) -> str:
    """One idea-ledger row for a wave-2 variant, with the units written into each cell.

    The signal cell is `sleeve` (so `hft.ideas.proposer.parse_ledger` accepts it;
    `meta`/`rank` are not idea-harness signals) and the idea cell starts with the method.
    Method `earnings` uses `earnings_drift` once that signal is in the idea registry.

    Series-based methods C and D (`volmom`, `xsec`) use the sleeve-row layout of existing
    `sleeve` rows: per-trade net (bp/trade), "<level>%/day: a .. b bp" interval, 3x and
    excess per active day (bp/day). Methods A and B (`meta`, `rank`) use the rule-row
    layout: cohort net, 3x and excess in bp/trade and an "a to b" interval; method
    `earnings` does too. Values that are not finite (a zero-active fold) print "n/a",
    never "+nan".
    """
    broad = BROAD_MARKER if config.get("universe") == "broad" else ""
    params = ", ".join(f"{k}={config[k]}" for k in sorted(config)) or "-"
    low, high = summary["ci_low"] * 1e4, summary["ci_high"] * 1e4
    finite_ci = np.isfinite(low) and np.isfinite(high)
    if method in SLEEVE_METHODS:
        net = _num(summary.get("per_trade", 0.0) * 1e4, "+.1f", "bp/trade")
        ci = f"{LEVEL:g}%/day: {low:+.1f} .. {high:+.1f} bp" if finite_ci else "n/a"
        net3 = _num(summary["net_bp_3x"], "+.1f", "bp/day")
        excess = _num(summary["excess_bp"], "+.1f", "bp/day")
    else:
        net = _num(summary["net_bp"], "+.1f", "bp/trade")
        ci = f"{low:+.1f} to {high:+.1f}" if finite_ci else "n/a"
        net3 = _num(summary["net_bp_3x"], "+.1f", "bp/trade")
        excess = _num(summary["excess_bp"], "+.1f", "bp/trade")
    signal = "earnings_drift" if method == "earnings" and "earnings_drift" in REGISTRY else "sleeve"
    cells = [
        day.isoformat(),
        f"{method} {summary['variant']} {summary['name']}{broad}",
        signal,
        params,
        summary.get("hold", HOLD),
        summary["trades"],
        net,
        ci,
        f"{summary.get('hit_rate', 0.0):.2f}",
        net3,
        excess,
        f"{summary['mean_sharpe']:.2f}",
        _dsr_cell(summary, trials),
        _verdict_cell(summary),
    ]
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def _dsr_cell(summary: dict, trials: int) -> str:
    """The ledger DSR cell: the gating value first (`parse_ledger` reads the first number).

    Under `dsr_basis == "full"` the cell is "<full> full, <normal> normal (N trials)".
    """
    if summary.get("dsr_basis") == "full":
        return (
            f"{summary['deflated_sharpe_full']:.2f} full, "
            f"{summary['deflated_sharpe']:.2f} normal ({trials} trials)"
        )
    return f"{summary['deflated_sharpe']:.2f} ({trials} trials)"


def full_dsr(sharpe: float, days: int, hold: int, skew: float, kurt: float, trials: int) -> float:
    """Full deflated Sharpe of a pooled cohort series, on the cohort's own period basis.

    `sharpe` is `cohort_sharpe` (annualised by `sqrt(252 / hold)`) and `skew`/`kurt` are
    moments of the same per-cohort values, so the per-period Sharpe is the per-cohort one
    (`periods_per_year = 252 / hold`). Cohorts entered on consecutive days overlap by
    `hold - 1` sessions, so the observation count is the effective `days / hold`
    (non-overlapping cohorts), not `days`. For `hold = 1` this is exactly
    `deflated_sharpe_full(sharpe, days, skew, kurt, trials)`; with normal moments and
    `hold > 1` it stays within about 0.01 of `deflated_sharpe` (which deflates the
    per-day Sharpe `sharpe / sqrt(252)` over `days`). 0.0 below two effective observations.
    """
    n_eff = days / max(hold, 1)
    if n_eff < 2:
        return 0.0
    return deflated_sharpe_full(sharpe, n_eff, skew, kurt, trials, TRADING_DAYS / max(hold, 1))


def _pooled_active(folder: Path) -> np.ndarray:
    """The variant's pooled out-of-sample values on active days (the DSR's series).

    Older artifacts without `oos-active.npy` fall back to every finite value: their idle
    days (value 0) then count as observations, which shrinks the moments' tails a little.
    """
    daily = np.load(folder / "oos-daily.npy")
    path = folder / "oos-active.npy"
    return daily[np.load(path)] if path.exists() else daily[np.isfinite(daily)]


def _verdict_cell(summary: dict) -> str:
    """The ledger verdict cell. A variant whose family forced its verdict to "IC gate fail"
    (family L2: the rank-IC gate failed, so the book's statistics do not count) says so."""
    if summary.get("verdict") == "IC gate fail":
        return "fail (IC gate)"
    return "pass (wave-2 rule)" if summary["passed"] else "fail (wave-2 rule)"


def _recorded_hold(folder: Path) -> int:
    """Sessions per value for a variant: summary.json's `hold`, else config.json's."""
    for name in ("summary.json", "config.json"):
        path = folder / name
        if path.exists():
            hold = json.loads(path.read_text()).get("hold")
            if hold:
                return int(hold)
    raise ValueError(f"variant {folder.name} records no hold; cannot score per session")


def pbo_matrix(out: Path, variants: list[str], *, per_session: bool = False) -> np.ndarray:
    """(days, variants) PBO matrix on the pooled calendar, idle and missing days NaN.

    With `per_session`, each variant's cohort series is divided by its recorded `hold`
    (summary.json, else config.json) before alignment; ValueError when neither has one.

    Uses `oos-active.npy` when present (older artifacts without it count every day).
    """
    dates = [np.load(out / v / "oos-dates.npy") for v in variants]
    calendar = np.unique(np.concatenate(dates))
    matrix = np.full((len(calendar), len(variants)), np.nan)
    for column, (v, day) in enumerate(zip(variants, dates, strict=True)):
        value = np.load(out / v / "oos-daily.npy").astype(float)
        if per_session:
            value = value / _recorded_hold(out / v)
        path = out / v / "oos-active.npy"
        if path.exists():
            value = np.where(np.load(path), value, np.nan)
        matrix[np.searchsorted(calendar, day), column] = value
    return matrix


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
    pbo_per_session: bool = False,
    dsr: str = "normal",
) -> dict:
    """Score every variant under `out`, write `out/summary.json` and return it.

    `dsr` is "normal" (default, every recorded family) or "full": with "full" each variant
    also reports `skew`, `kurtosis` and `deflated_sharpe_full`, the candidate gate uses
    the full value, the summary records `dsr: "full"` and ledger rows print both values.

    Control variants (config `control` true) are scored but kept out of the trials, PBO and
    ledger rows; they are listed under `controls`. `pbo_per_session` selects the per-session
    PBO basis (recorded as `pbo_basis`).

    Trials = max(`trials`, ledger trials + `expected`). PBO is computed only when all
    `expected` variants exist and the aligned matrix has at least `blocks` rows (else
    None, and no variant is a candidate). With `record`, appends one ledger row per
    variant whose `<method> <variant>` idea prefix is not in the ledger yet.
    """
    if dsr not in ("normal", "full"):
        raise ValueError(f"dsr must be 'normal' or 'full', not {dsr!r}")
    out = Path(out)
    ledger = LEDGER if ledger is None else Path(ledger)
    count = max(trials or 0, ledger_trials(ledger) + expected)
    names = _variants(out, method)
    summaries = {v: json.loads((out / v / "summary.json").read_text()) for v in names}
    configs = {v: json.loads((out / v / "config.json").read_text()) for v in names}
    value = None
    if names and len(names) == expected:
        matrix = pbo_matrix(out, names, per_session=pbo_per_session)
        if len(matrix) >= blocks:
            value = float(pbo(matrix, blocks=blocks, nan_aware=True))
    controls = []
    for v in _variants(out, method, controls=True):
        c = json.loads((out / v / "summary.json").read_text())
        controls.append(
            {k: c.get(k) for k in ("name", "passed", "net_bp", "excess_bp")} | {"id": v}
        )
    for v, s in summaries.items():
        s["deflated_sharpe"] = deflated_sharpe(s["mean_sharpe"], count, s["days"])
        gate_value = s["deflated_sharpe"]
        if dsr == "full":
            hold = int(s.get("hold", HOLD))
            skew, kurt = return_moments(_pooled_active(out / v))
            s["skew"], s["kurtosis"] = skew, kurt
            s["deflated_sharpe_full"] = full_dsr(
                s["mean_sharpe"], s["days"], hold, skew, kurt, count
            )
            s["dsr_basis"] = "full"
            gate_value = s["deflated_sharpe_full"]
        if "control_sharpe" in s:  # meta: the control gain at the final trial count
            if dsr == "full":
                # The control series is not stored; its moments default to the variant's.
                c_skew = s.get("control_skew", s["skew"])
                c_kurt = s.get("control_kurtosis", s["kurtosis"])
                s["control_moments"] = "control" if "control_skew" in s else "variant"
                control = full_dsr(
                    s["control_sharpe"], s["control_days"], hold, c_skew, c_kurt, count
                )
            else:
                control = deflated_sharpe(s["control_sharpe"], count, s["control_days"])
            s["control_dsr_gain"] = gate_value - control
            s["control_passed_gate"] = bool(s["control_dsr_gain"] > 0)
            s["passed"] = bool(s.get("base_passed", s["passed"]) and s["control_passed_gate"])
        s["candidate"] = bool(
            s["passed"] and gate_value >= DSR_GATE and value is not None and value < PBO_LIMIT
        )
    result = {
        "method": method,
        "trials": count,
        "expected": expected,
        "complete": len(names) == expected,
        "pbo": value,
        "pbo_basis": "per_session" if pbo_per_session else "cohort",
        "variants": summaries,
        "controls": controls,
    }
    if dsr == "full":
        result["dsr"] = "full"
    write_json_atomic(out / "summary.json", result, indent=2)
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


def _nan(value: float | None) -> float:
    """`value`, or NaN when it is missing."""
    return float("nan") if value is None else float(value)


def controls_table(result: dict) -> str:
    """Markdown table of a summary's control variants, or "" when it has none."""
    rows = result.get("controls") or []
    if not rows:
        return ""
    lines = ["", "Controls (not trials)", "", "| id | name | passed | net bp | excess bp |"]
    lines.append("| --- | --- | --- | --- | --- |")
    for c in rows:
        lines.append(
            f"| {c['id']} | {c['name']} | {c['passed']} | {_num(_nan(c.get('net_bp')), '+.1f', '')}"
            f" | {_num(_nan(c.get('excess_bp')), '+.1f', '')} |"
        )
    return "\n".join(lines)
