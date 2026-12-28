"""Score the equal-weight and inverse-volatility blends of the momentum and accruals sleeves.

Pre-registration: docs/specs/2026-12-28-two-sleeve-combination-preregistration.md.

`run` simulates both sleeves plus the fallback in one `hft.portfolio.backtest.simulate` call
per cost multiple (1x and 3x) on the DEVELOPMENT split, keeps the rows from the first one
where both sleeves have a non-zero daily value, saves `series.npz` and `summary.json`.
`summarize` prints the table and, with `--record LEDGER`, appends one ledger row per variant
(idempotent: a variant whose `combo <id>` idea prefix is already present is skipped).

Series semantics: daily open-to-open returns (see `hft/portfolio/backtest.py`). Excess is
blend minus the equal-weight gross holding series. Interval convention: two-sided moving
block bootstrap of the mean with quantiles (1 - level) / 2 and 1 - (1 - level) / 2, i.e.
`level=0.9875` is the same 98.75% interval `hft.ml.wave2` computes (`LEVEL = 98.75`
percent, percentiles (100 - level) / 2 and 100 - that). Interval bounds are stored in
return units per day (`ledger_row` multiplies by 1e4).

    .venv/bin/python scripts/sleeve_combination.py run --symbols-file configs/sp500-2026-12-26.txt
    .venv/bin/python scripts/sleeve_combination.py summarize --out artifacts/combo
"""

import argparse
import hashlib
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import append_ledger_row, ledger_trials, load_bars
from hft.ml.evaluate import deflated_sharpe
from hft.ml.sleeve_search import universe_half_spreads
from hft.ml.universe import read_symbol_file
from hft.ml.wave2 import LEDGER, ledger_row, write_json_atomic
from hft.portfolio.backtest import BacktestConfig, simulate
from hft.portfolio.factors import FactorSource
from hft.portfolio.sleeves.accruals import EDGE_BPS, AccrualsSleeve
from hft.portfolio.sleeves.fallback import FallbackSleeve
from hft.portfolio.sleeves.momentum import MomentumSleeve

SPLIT = "development"
WINDOW = 126
TRADING_DAYS = 252
LEVEL = 0.9875
CONTROLS = ("momentum", "accruals", "fallback")


def equal_blend(m: np.ndarray, a: np.ndarray) -> np.ndarray:
    """0.5 / 0.5 blend of two daily return series, rebalanced daily."""
    return 0.5 * np.asarray(m, float) + 0.5 * np.asarray(a, float)


def invvol_weights(m, a, dates, window: int = WINDOW) -> np.ndarray:
    """(rows, 2) inverse-volatility weights for (m, a); each row sums to 1.

    Weights are re-set on the first row of each calendar month from the standard
    deviation over rows [t - window, t - 1] (never row t or later) and held until the next
    month start. Equal weights until both series have `window` rows of history.
    """
    m, a = np.asarray(m, float), np.asarray(a, float)
    months = np.array([str(d)[:7] for d in dates])
    out = np.full((len(m), 2), 0.5)
    current = np.array([0.5, 0.5])
    for t in range(len(m)):
        if t == 0 or months[t] != months[t - 1]:
            if t >= window:
                inv = 1.0 / np.array([m[t - window : t].std(), a[t - window : t].std()])
                if np.all(np.isfinite(inv)):
                    current = inv / inv.sum()
                else:  # a zero-variance history: keep equal weights
                    current = np.array([0.5, 0.5])
            else:
                current = np.array([0.5, 0.5])
        out[t] = current
    return out


def invvol_blend(m, a, dates, window: int = WINDOW) -> np.ndarray:
    """Inverse-volatility blend of two daily series (see `invvol_weights`)."""
    w = invvol_weights(m, a, dates, window)
    return w[:, 0] * np.asarray(m, float) + w[:, 1] * np.asarray(a, float)


def sharpe(e) -> float:
    """Annualised Sharpe `mean / std * sqrt(252)` of a daily series (0 if std is 0)."""
    e = np.asarray(e, float)
    sd = float(e.std(ddof=1)) if len(e) > 1 else 0.0
    return float(e.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def block_bootstrap_ci(e, block: int = 21, level: float = LEVEL, n: int = 10000, seed: int = 0):
    """Two-sided moving-block bootstrap interval (low, high) of the mean of `e`.

    Quantiles are (1 - level) / 2 and 1 - (1 - level) / 2 of the resampled means, the same
    convention as `hft.ml.rule_tests.block_interval` with wave2's `LEVEL` (98.75 percent).
    """
    e = np.asarray(e, float)
    size = len(e)
    if size < block:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    count = -(-size // block)
    means = np.empty(n)
    step = 1000
    for lo in range(0, n, step):
        k = min(step, n - lo)
        starts = rng.integers(0, size - block + 1, size=(k, count))
        index = (starts[..., None] + np.arange(block)).reshape(k, -1)[:, :size]
        means[lo : lo + k] = e[index].mean(axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def per_year_bp(dates, e) -> dict[str, float]:
    """Sum of daily excess per calendar year, in bp."""
    years = np.array([str(d)[:4] for d in dates])
    return {y: float(np.asarray(e, float)[years == y].sum() * 1e4) for y in sorted(set(years))}


def _variant_id(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def score(dates, series: dict[str, np.ndarray], trials: int) -> dict:
    """The summary dict from the aligned series (keys as in `series.npz`)."""
    dates = np.asarray(dates).astype(str)
    hold, hold3 = series["holding"], series["holding_3x"]
    blends = {
        "combo-equal": (
            {"method": "combo", "rule": "equal", "universe": "broad"},
            equal_blend(series["momentum"], series["accruals"]),
            equal_blend(series["momentum_3x"], series["accruals_3x"]),
        ),
        "combo-invvol": (
            {"method": "combo", "rule": "invvol", "universe": "broad", "window": WINDOW},
            invvol_blend(series["momentum"], series["accruals"], dates),
            invvol_blend(series["momentum_3x"], series["accruals_3x"], dates),
        ),
    }
    variants = {}
    for name, (config, blend, blend3) in blends.items():
        e, e3 = blend - hold, blend3 - hold3
        s = sharpe(e)
        low, high = block_bootstrap_ci(e)
        net3 = float(e3.mean() * 1e4)
        vid = _variant_id(config)
        variants[vid] = {
            "variant": vid,
            "name": name,
            "config": config,
            "hold": 1,
            "trades": len(e),
            "per_trade": float(blend.mean()),
            "net_bp": float(blend.mean() * 1e4),
            "ci_low": low,
            "ci_high": high,
            "hit_rate": float((e > 0).mean()),
            "net_bp_3x": net3,
            "excess_bp": float(e.mean() * 1e4),
            "mean_sharpe": s,
            "deflated_sharpe": float(deflated_sharpe(s, trials, len(e))),
            "passed": bool(low > 0 and net3 > 0),
            "per_year_excess_bp": per_year_bp(dates, e),
            "days": len(e),
            "first_date": str(dates[0]),
            "last_date": str(dates[-1]),
        }
    controls = {}
    for key in CONTROLS:
        e = series[key] - hold
        controls[key] = {
            "excess_bp": float(e.mean() * 1e4),
            "sharpe": sharpe(e),
            "per_year_excess_bp": per_year_bp(dates, e),
        }
    corr = float(np.corrcoef(series["momentum"] - hold, series["accruals"] - hold)[0, 1])
    return {
        "variants": variants,
        "controls": controls,
        "correlation": corr,
        "trials": trials,
        "pbo": None,
        "pbo_note": "not estimable from two variants; a missing PBO never funds",
    }


def run(args: argparse.Namespace) -> int:
    """Simulate both sleeves at 1x and 3x costs, save the series and the summary."""
    symbols = read_symbol_file(args.symbols_file)
    bars = load_bars(args.root, symbols, SPLIT)
    source = FactorSource.from_json(args.fiscal_tables)
    spreads = dict(
        zip(
            bars.symbols,
            universe_half_spreads(bars.symbols, args.half_spread_default).tolist(),
        )
    )
    results = []
    for multiple in (1.0, 3.0):
        sleeves = [MomentumSleeve(top=10), AccrualsSleeve(source, top=25, edge_bps=EDGE_BPS)]
        results.append(
            simulate(
                bars,
                sleeves,
                FallbackSleeve(half_spreads=spreads),
                spreads,
                BacktestConfig(cost_multiple=multiple),
            )
        )
    r1, r3 = results
    m, a = (np.asarray(r1.sleeve_daily[k], float) for k in ("momentum", "accruals"))
    both = np.flatnonzero((m != 0.0) & (a != 0.0))
    if not len(both):
        print("error: the two sleeves never both traded", file=sys.stderr)
        return 2
    first = int(both[0])

    def cut(x):
        return np.asarray(x, float)[first:]

    series = {
        "momentum": cut(m),
        "accruals": cut(a),
        "holding": cut(r1.holding_daily),
        "fallback": cut(r1.fallback_daily),
        "momentum_3x": cut(r3.sleeve_daily["momentum"]),
        "accruals_3x": cut(r3.sleeve_daily["accruals"]),
        "holding_3x": cut(r3.holding_daily),
    }
    dates = np.asarray(r1.dates[first:]).astype(str)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "series.npz", dates=dates, **series)
    trials = ledger_trials(LEDGER) + 2
    write_json_atomic(args.out / "summary.json", score(dates, series, trials), indent=2)
    print(f"combination series: {len(dates)} sessions {dates[0]}..{dates[-1]}")
    return summarize(args.out)


def summarize(out: Path, record: Path | None = None, day: date | None = None) -> int:
    """Print the summary table; with `record`, append missing variants' ledger rows."""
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
    print(f"excess correlation (momentum, accruals): {summary['correlation']:+.3f}")
    if record is not None:
        record = Path(record)
        for vid, v in summary["variants"].items():
            text = record.read_text() if record.exists() else ""
            if f"| combo {vid} " in text:
                continue
            row = ledger_row(
                "combo", v, v["config"], summary["trials"], day or datetime.now(UTC).date()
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
    p.add_argument("--out", type=Path, default=ROOT / "artifacts" / "combo")
    s = sub.add_parser("summarize", help="print the table, optionally record ledger rows")
    s.add_argument("--out", type=Path, default=ROOT / "artifacts" / "combo")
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
