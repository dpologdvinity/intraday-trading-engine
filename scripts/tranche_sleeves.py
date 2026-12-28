"""Score the tranche (staggered-entry) momentum and accruals sleeves and their equal blend.

Pre-registration: docs/specs/2026-12-28-tranche-sleeves-preregistration.md.

`run` simulates the two tranche sleeves plus the fallback (1x and 3x costs) and, as controls,
the monthly momentum and accruals sleeves (1x) on the DEVELOPMENT split. All series start at
the first row where both tranche sleeves have a non-zero daily value; holding and controls
are cut at that same row. Saves `series.npz` and `summary.json`, then summarizes (never
records). `summarize --record LEDGER` appends one ledger row per variant, skipping ids whose
`tranche <id> ` prefix is already present.

    .venv/bin/python scripts/tranche_sleeves.py run --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/tranche_sleeves.py summarize --out artifacts/tranche
"""

import argparse
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import append_ledger_row, ledger_trials, load_bars
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import LEDGER, ledger_row, write_json_atomic
from hft.portfolio.backtest import BacktestConfig, simulate
from hft.portfolio.factors import FactorSource
from hft.portfolio.series_stats import equal_blend, per_year_bp, score_series, sharpe
from hft.portfolio.sleeves.accruals import EDGE_BPS, AccrualsSleeve
from hft.portfolio.sleeves.fallback import FallbackSleeve
from hft.portfolio.sleeves.momentum import MomentumSleeve
from hft.portfolio.sleeves.tranche import TrancheAccrualsSleeve, TrancheMomentumSleeve

SPLIT = "development"
VARIANT_TRIALS = 3
CONFIGS = {
    "tranche-momentum-h21": {
        "method": "tranche",
        "sleeve": "momentum",
        "hold": 21,
        "top": 10,
        "universe": "broad",
    },
    "tranche-accruals-h63": {
        "method": "tranche",
        "sleeve": "accruals",
        "hold": 63,
        "top": 25,
        "universe": "broad",
    },
    "tranche-combo-equal": {
        "method": "tranche",
        "sleeve": "combo-equal",
        "hold": None,
        "universe": "broad",
    },
}
TURNOVER_NOTE = (
    "target turnover per session (sum of absolute target-weight changes, percent); traded "
    "notional is slightly higher because held names are re-weighted daily; averaged over the "
    "sessions from the series start row onward, not the warm-up rows before it"
)
TRIALS_NOTE = (
    "trials = ledger_trials(LEDGER) + 3 counts the three tranche rows on top of any already "
    "recorded in the ledger, so it double counts them once they are recorded; the recorded "
    "ledger rows are authoritative"
)


def common_first_row(m, a) -> int | None:
    """First row where both daily series are non-zero, or None if there is none."""
    both = np.flatnonzero((np.asarray(m, float) != 0.0) & (np.asarray(a, float) != 0.0))
    return int(both[0]) if len(both) else None


def first_nonzero(x) -> int | None:
    """Index of the first non-zero entry of a daily series, or None."""
    hits = np.flatnonzero(np.asarray(x, float) != 0.0)
    return int(hits[0]) if len(hits) else None


def turnover_from(turnover: dict, first: int) -> dict:
    """Per-sleeve turnover lists cut to the sessions from row `first` onward."""
    return {k: list(v)[first:] for k, v in turnover.items()}


def aligned_block(dates, series: dict[str, np.ndarray], parts: dict, trials: int) -> dict:
    """Scores on one window that starts where the LAST of the variants and the two monthly
    controls first trades (the pre-registered window starts when both tranche sleeves do, so
    a control that starts later is compared over rows it was still in cash)."""
    dates = np.asarray(dates).astype(str)
    firsts = {name: first_nonzero(d1) for name, (d1, _) in parts.items()}
    firsts["monthly_momentum"] = first_nonzero(series["control_momentum"])
    firsts["monthly_accruals"] = first_nonzero(series["control_accruals"])
    known = [v for v in firsts.values() if v is not None]
    start = max(known) if len(known) == len(firsts) else None
    if start is None or start >= len(dates) - 1:
        return {"start_row": None, "first_dates": {}, "variants": {}, "controls": {}}
    cut = {k: np.asarray(v, float)[start:] for k, v in series.items()}
    window = dates[start:]
    hold = cut["holding"]
    out_variants = {}
    for name, (d1, d3) in parts.items():
        v = score_series(
            name,
            CONFIGS[name],
            window,
            np.asarray(d1, float)[start:],
            np.asarray(d3, float)[start:],
            hold,
            cut["holding_3x"],
            trials,
        )
        out_variants[name] = {
            k: v[k] for k in ("days", "first_date", "excess_bp", "mean_sharpe", "net_bp_3x")
        } | {"per_year_excess_bp": v["per_year_excess_bp"]}
    out_controls = {}
    for key, name in (
        ("control_momentum", "monthly_momentum"),
        ("control_accruals", "monthly_accruals"),
    ):
        e = cut[key] - hold
        out_controls[name] = {
            "days": len(e),
            "first_date": str(window[0]),
            "excess_bp": float(e.mean() * 1e4),
            "mean_sharpe": sharpe(e),
            "per_year_excess_bp": per_year_bp(window, e),
        }
    return {
        "start_row": int(start),
        "first_dates": {k: str(dates[v]) for k, v in firsts.items()},
        "variants": out_variants,
        "controls": out_controls,
    }


def build_summary(dates, series: dict[str, np.ndarray], trials: int, turnover: dict) -> dict:
    """Summary dict from aligned series.

    Keys: tranche_momentum, tranche_accruals (+ `_3x` of each), holding, holding_3x,
    control_momentum, control_accruals, fallback. `turnover` maps sleeve name to the
    per-decision-row target turnover list (fractions).
    """
    dates = np.asarray(dates).astype(str)
    hold, hold3 = series["holding"], series["holding_3x"]
    parts = {
        "tranche-momentum-h21": (series["tranche_momentum"], series["tranche_momentum_3x"]),
        "tranche-accruals-h63": (series["tranche_accruals"], series["tranche_accruals_3x"]),
        "tranche-combo-equal": (
            equal_blend(series["tranche_momentum"], series["tranche_accruals"]),
            equal_blend(series["tranche_momentum_3x"], series["tranche_accruals_3x"]),
        ),
    }
    variants = {}
    for name, (d1, d3) in parts.items():
        v = score_series(name, CONFIGS[name], dates, d1, d3, hold, hold3, trials)
        variants[v["variant"]] = v
    controls = {}
    for key, name in (
        ("control_momentum", "monthly_momentum"),
        ("control_accruals", "monthly_accruals"),
        ("fallback", "fallback"),
    ):
        e = series[key] - hold
        controls[name] = {
            "excess_bp": float(e.mean() * 1e4),
            "sharpe": sharpe(e),
            "per_year_excess_bp": per_year_bp(dates, e),
        }
    return {
        "variants": variants,
        "controls": controls,
        "aligned": aligned_block(dates, series, parts, trials),
        "turnover": {
            "mean_pct_per_session": {
                k: float(np.mean(v) * 100.0) if len(v) else 0.0 for k, v in turnover.items()
            },
            "note": TURNOVER_NOTE,
        },
        "trials": trials,
        "trials_note": TRIALS_NOTE,
        "pbo": None,
        "pbo_note": "not estimable from three variants; a missing PBO never funds",
        "harness_sharpe_reference": {"momentum": 1.30, "accruals": 1.37},
    }


def run(args: argparse.Namespace) -> int:
    """Simulate tranche sleeves (1x, 3x) and monthly controls (1x); save and summarize.

    `trials = ledger_trials(LEDGER) + 3` double counts the three tranche rows once they are
    recorded (re-running after `summarize --record` raises it by 3); the recorded rows are
    authoritative and `summary.json` carries `trials_note` saying so.
    """
    symbols = read_symbol_file(args.symbols_file)
    bars = load_bars(args.root, symbols, SPLIT)
    source = FactorSource.from_json(args.fiscal_tables)
    spreads = dict(
        zip(
            bars.symbols,
            universe_half_spreads(bars.symbols, args.half_spread_default).tolist(),
        )
    )
    fallback = FallbackSleeve(half_spreads=spreads)
    results, tranche_sleeves = [], []
    for multiple in (1.0, 3.0):
        sleeves = [TrancheMomentumSleeve(top=10), TrancheAccrualsSleeve(source, top=25)]
        results.append(
            simulate(bars, sleeves, fallback, spreads, BacktestConfig(cost_multiple=multiple))
        )
        tranche_sleeves.append(sleeves)
    control = simulate(
        bars,
        [MomentumSleeve(top=10), AccrualsSleeve(source, top=25, edge_bps=EDGE_BPS)],
        fallback,
        spreads,
        BacktestConfig(cost_multiple=1.0),
    )
    r1, r3 = results
    m = np.asarray(r1.sleeve_daily["tranche_momentum"], float)
    a = np.asarray(r1.sleeve_daily["tranche_accruals"], float)
    first = common_first_row(m, a)
    if first is None:
        print("error: the two tranche sleeves never both traded", file=sys.stderr)
        return 2

    def cut(x):
        return np.asarray(x, float)[first:]

    series = {
        "tranche_momentum": cut(m),
        "tranche_accruals": cut(a),
        "tranche_momentum_3x": cut(r3.sleeve_daily["tranche_momentum"]),
        "tranche_accruals_3x": cut(r3.sleeve_daily["tranche_accruals"]),
        "holding": cut(r1.holding_daily),
        "holding_3x": cut(r3.holding_daily),
        "fallback": cut(r1.fallback_daily),
        "control_momentum": cut(control.sleeve_daily["momentum"]),
        "control_accruals": cut(control.sleeve_daily["accruals"]),
    }
    dates = np.asarray(r1.dates[first:]).astype(str)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "series.npz", dates=dates, **series)
    # Mean turnover covers the sessions of the series window, not the warm-up rows before it.
    turnover = turnover_from({s.name: s.turnover for s in tranche_sleeves[0]}, first)
    # ledger_trials counts rows already recorded; once the three tranche rows are recorded the
    # "+ VARIANT_TRIALS" counts them twice. The recorded ledger rows are authoritative.
    trials = ledger_trials(LEDGER) + VARIANT_TRIALS
    write_json_atomic(
        args.out / "summary.json", build_summary(dates, series, trials, turnover), indent=2
    )
    print(f"tranche series: {len(dates)} sessions {dates[0]}..{dates[-1]}")
    return summarize(args.out)


def summarize(out: Path, record: Path | None = None, day: date | None = None) -> int:
    """Print the table; with `record`, append missing variants' ledger rows."""
    summary = json.loads((Path(out) / "summary.json").read_text())
    print(
        "name | days | net bp/day | 98.75% interval bp/day | 3x bp/day | excess | Sharpe | DSR | pass"
    )
    for v in summary["variants"].values():
        print(
            f"{v['name']} | {v['days']} | {v['net_bp']:+.2f} | "
            f"{v['ci_low'] * 1e4:+.2f} .. {v['ci_high'] * 1e4:+.2f} | {v['net_bp_3x']:+.2f} | "
            f"{v['excess_bp']:+.2f} | {v['mean_sharpe']:.2f} | {v['deflated_sharpe']:.2f} | "
            f"{'pass' if v['passed'] else 'fail'}"
        )
    for k, c in summary["controls"].items():
        print(f"control {k}: excess {c['excess_bp']:+.2f} bp/day Sharpe {c['sharpe']:.2f}")
    for k, t in summary["turnover"]["mean_pct_per_session"].items():
        print(f"turnover {k}: {t:.2f}% per session")
    print(summary["turnover"]["note"])
    aligned = summary.get("aligned") or {}
    if aligned.get("variants"):
        print(f"aligned window from row {aligned['start_row']} (latest first non-zero row):")
        print("name | days | first date | excess bp/day | Sharpe | 3x excess bp/day")
        for k, v in aligned["variants"].items():
            print(
                f"{k} | {v['days']} | {v['first_date']} | {v['excess_bp']:+.2f} | "
                f"{v['mean_sharpe']:.2f} | {v['net_bp_3x']:+.2f}"
            )
        for k, c in aligned["controls"].items():
            print(
                f"control {k} | {c['days']} | {c['first_date']} | {c['excess_bp']:+.2f} | "
                f"{c['mean_sharpe']:.2f} | n/a"
            )
    if record is not None:
        record = Path(record)
        for vid, v in summary["variants"].items():
            text = record.read_text() if record.exists() else ""
            if f"| tranche {vid} " in text:
                continue
            row = ledger_row(
                "tranche", v, v["config"], summary["trials"], day or datetime.now(UTC).date()
            )
            append_ledger_row(record, row)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="simulate and score")
    p.add_argument("--root", type=Path, default=ROOT / "data" / "ml-broad")
    p.add_argument("--symbols-file", type=Path, required=True)
    p.add_argument(
        "--fiscal-tables", type=Path, default=ROOT / "artifacts/fundamentals/fiscal-tables.json"
    )
    p.add_argument("--half-spread-default", type=float, default=5.0)
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "tranche")
    s = sub.add_parser("summarize", help="print the table, optionally record ledger rows")
    s.add_argument("--out", type=Path, default=ROOT / "artifacts" / "tranche")
    s.add_argument("--record", type=Path, default=None, help="ledger file to append to")
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            return run(args)
        except FileNotFoundError as error:
            parser.exit(2, f"error: {error}\n")
    return summarize(args.out, args.record)


if __name__ == "__main__":
    sys.exit(main())
