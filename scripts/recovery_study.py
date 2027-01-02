"""Drawdown recovery study: how deep can a curve fall before regaining its peak is unlikely?

Derives the multi-day drawdown guard limit from data instead of guessing it. Builds three
no-cost, open-to-open equity curves on the development years (equal-weight universe,
12-1 momentum top 10 rebalanced every 21 sessions, and a proxy for the fallback basket:
the five lowest half-spread names), tabulates for each drawdown depth how many episodes
reached it and how many regained the prior peak within 20, 60 and 120 sessions, and
applies the pre-registered rule in docs/specs/2026-12-21-recovery-study-preregistration.md.
The reserved test years and the holdout are never read.

    .venv/bin/python scripts/recovery_study.py --root data/ml --out docs/recovery-study-results.md
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import load_bars
from hft.ideas.signals import REGISTRY, Bars
from hft.ml.universe import UNIVERSE

DEPTHS = tuple(round(0.02 + 0.01 * i, 2) for i in range(19))  # 2% .. 20% in 1% steps
HORIZONS = (20, 60, 120)  # sessions
RULE_HORIZON = 60  # the horizon the decision rule reads
RULE_SHARE = 0.5  # limit = first depth where the recovered share falls below this
MAX_LIMIT_PCT = 20
MOMENTUM_PARAMS = {"lookback": 252, "skip": 21, "top": 10}
MOMENTUM_HOLD = 21
FALLBACK_NAMES = 5
_TOLERANCE = 1e-9  # float slack when comparing a drawdown to a depth

RecoveryTable = dict[tuple[float, int], tuple[int, int]]


def recovery_table(
    equity: np.ndarray, depths: Sequence[float], horizons: Sequence[int]
) -> RecoveryTable:
    """Count drawdown episodes per depth and how many regained the peak within each horizon.

    An episode starts when equity falls below its running peak and ends at the first row
    where equity is back at or above that peak. It counts once for a depth if it reached
    that depth at any row, and as recovered for a horizon if the peak was regained within
    that many rows of the first row at which the depth was reached. An episode still open
    at the end of the data counts as not recovered. Returns `(depth, horizon) ->
    (episodes, recovered)`.
    """
    table = {(d, h): (0, 0) for d in depths for h in horizons}
    peak = float(equity[0])
    start: int | None = None  # first row below the peak of the open episode

    def close(end: int | None, stop: int) -> None:
        """Book the episode in rows [start, stop); `end` is the recovery row or None."""
        drawdown = 1.0 - equity[start:stop] / peak
        for depth in depths:
            hit = np.flatnonzero(drawdown >= depth - _TOLERANCE)
            if hit.size == 0:
                continue
            first = start + int(hit[0])
            for horizon in horizons:
                episodes, recovered = table[(depth, horizon)]
                regained = end is not None and end - first <= horizon
                table[(depth, horizon)] = (episodes + 1, recovered + int(regained))

    for row in range(1, len(equity)):
        level = float(equity[row])
        if level >= peak:
            if start is not None:
                close(row, row)
                start = None
            peak = level
        elif start is None:
            start = row
    if start is not None:
        close(None, len(equity))
    return table


def portfolio_equity(bars: Bars, signal: np.ndarray, hold: int) -> np.ndarray:
    """Equal-weight open-to-open equity curve, no costs, starting at 1.0 on row 0.

    Every `hold` rows (0, hold, 2*hold, ...) the portfolio is rebuilt in equal weights
    from the names signalled on that row that have a finite open, and held without
    rebalancing until the next rebalance row. A name missing an open on a later row is
    left out of that row's average. With nothing signalled the curve stays flat (cash).
    """
    opens = bars.opens
    rows = len(opens)
    equity = np.ones(rows)
    for start in range(0, rows - 1, hold):
        chosen = np.flatnonzero(signal[start] & np.isfinite(opens[start]))
        stop = min(start + hold, rows - 1)
        if chosen.size == 0:
            equity[start + 1 : stop + 1] = equity[start]
            continue
        relative = opens[start + 1 : stop + 1, chosen] / opens[start, chosen]
        with np.errstate(all="ignore"):
            basket = np.nanmean(relative, axis=1)  # all-NaN row -> NaN, treated as cash
        equity[start + 1 : stop + 1] = equity[start] * np.where(np.isfinite(basket), basket, 1.0)
    return equity


def guard_limit(table: RecoveryTable, depths: Sequence[float]) -> int:
    """Pre-registered limit in whole percent: first depth whose 60-session share is below half.

    Depths with no episodes are skipped. The depth is rounded down to a whole percent;
    when no depth qualifies the limit is 20%.
    """
    for depth in sorted(depths):
        episodes, recovered = table.get((depth, RULE_HORIZON), (0, 0))
        if episodes and recovered / episodes < RULE_SHARE:
            return int(np.floor(depth * 100 + _TOLERANCE))
    return MAX_LIMIT_PCT


def universe_symbols() -> list[str]:
    """Tickers of the research universe that have enough history to evaluate."""
    return [s.ticker for s in UNIVERSE if not s.trade_only]


def universe_half_spreads(symbols: list[str]) -> np.ndarray:
    """Estimated half-spread in bp for each of `symbols`, in order."""
    spreads = {s.ticker: s.half_spread_bps for s in UNIVERSE}
    return np.array([spreads[name] for name in symbols], float)


def build_curves(bars: Bars, half_spreads: np.ndarray) -> dict[str, np.ndarray]:
    """The three equity curves of the study, keyed by display name."""
    everything = np.ones_like(bars.opens, dtype=bool)
    cheapest = np.argsort(half_spreads, kind="stable")[:FALLBACK_NAMES]
    proxy = np.zeros_like(everything)
    proxy[:, cheapest] = True
    return {
        "Equal-weight universe": portfolio_equity(bars, everything, 1),
        "Momentum top 10": portfolio_equity(
            bars, REGISTRY["momentum"](bars, MOMENTUM_PARAMS), MOMENTUM_HOLD
        ),
        "Lowest half-spread proxy": portfolio_equity(bars, proxy, 1),
    }


def max_drawdown(equity: np.ndarray) -> float:
    """Deepest fall below the running peak, as a positive fraction."""
    return float(np.max(1.0 - equity / np.maximum.accumulate(equity)))


def render_table(table: RecoveryTable) -> str:
    """Markdown table of episodes and recovered counts per depth; empty depths are omitted."""
    lines = [
        "| Depth | Episodes | Recovered in 20 | Recovered in 60 | Recovered in 120 | Share in 60 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for depth in sorted({d for d, _ in table}):
        episodes = table[(depth, RULE_HORIZON)][0]
        if episodes == 0:
            continue
        counts = [table[(depth, h)][1] for h in HORIZONS]
        share = table[(depth, RULE_HORIZON)][1] / episodes
        lines.append(
            f"| {depth:.0%} | {episodes} | {counts[0]} | {counts[1]} | {counts[2]} | {share:.0%} |"
        )
    return "\n".join(lines)


def render_report(
    bars: Bars, curves: dict[str, np.ndarray], tables: dict[str, RecoveryTable]
) -> str:
    """The results document: setup, one table and limit per curve, and the decision."""
    limits = {name: guard_limit(table, DEPTHS) for name, table in tables.items()}
    parts = [
        "# Drawdown recovery study: results\n",
        (
            "Evaluation of the [pre-registered study](specs/2026-12-21-recovery-study-preregistration.md). "
            f"Development years only ({bars.dates[0]} to {bars.dates[-1]}, {len(bars.dates)} sessions, "
            f"{len(bars.symbols)} symbols). Equity curves are open-to-open and compounded with no "
            "costs; costs shift a curve's level by a few basis points a month and do not change "
            "the shape of its drawdowns materially. The momentum curve is flat until its first "
            "252-session lookback exists.\n"
        ),
        (
            "```bash\n.venv/bin/python scripts/recovery_study.py --root data/ml "
            "--out docs/recovery-study-results.md\n```\n"
        ),
        (
            "An episode runs from the first session below the running peak until a new peak. It "
            "counts once for a depth it reached and is recovered if the peak returned within the "
            "horizon, in sessions, of first reaching that depth. Open episodes at the end count as "
            "not recovered. Depths with no episodes are omitted.\n"
        ),
    ]
    for name, table in tables.items():
        parts.append(f"## {name}\n")
        parts.append(f"Maximum drawdown {max_drawdown(curves[name]):.1%}.\n")
        parts.append(render_table(table) + "\n")
        parts.append(
            f"**Guard limit: {limits[name]}%** (rule: first depth with fewer than half "
            "recovered in 60 sessions, rounded down; 20% if none).\n"
        )
    summary = ", ".join(f"{name} {limit}%" for name, limit in limits.items())
    parts.append(
        "## Decision\n\n"
        f"Derived multi-day limits: {summary}. Deeper rows rest on few episodes (the counts "
        "are shown), and the curves overlap in time, so the three limits are one body of "
        "evidence, not three. The daily 2% halt and the intraday 5% latch are unchanged by "
        "this study.\n"
    )
    return "\n".join(parts)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "ml")
    parser.add_argument("--out", type=Path, required=True, help="results markdown to write")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the study on the development years, write the results, print the limits."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        bars = load_bars(args.root, universe_symbols(), "development")
    except FileNotFoundError as error:
        parser.exit(2, f"error: {error}\n")
    curves = build_curves(bars, universe_half_spreads(list(bars.symbols)))
    tables = {name: recovery_table(curve, DEPTHS, HORIZONS) for name, curve in curves.items()}
    args.out.write_text(render_report(bars, curves, tables))
    for name, table in tables.items():
        print(f"{name}: guard limit {guard_limit(table, DEPTHS)}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
