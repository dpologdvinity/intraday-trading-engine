"""Evaluate a daily-bar long-only idea on development years with the shared cost model.

`load_bars` assembles aligned daily bars and refuses the reserved test years. `run_idea`
buys at the open of every signalled row and sells `hold` rows later (the trade model of
`hft.ml.rule_tests.drift`), with the universe half-spread plus 1 bp slippage per side.
Trades are averaged per entry day; the interval is a moving-block bootstrap of those
daily means, so overlapping holds and cross-sectional correlation are not counted as
independent evidence. An idea passes only when the interval's lower end and the mean at
3x costs are both positive. The excess against the cost-free equal-weight benchmark is
reported, not gated. Because many ideas are tried, the Sharpe ratio is deflated by the
number of trials.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..ml.download import read_bars
from ..ml.evaluate import TRADING_DAYS, deflated_sharpe
from ..ml.features import _aligned, _day
from ..ml.fills import TICK
from ..ml.rule_tests import (
    LEVEL,
    SLIPPAGE_BPS,
    SPLITS,
    block_interval,
    drift,
    in_split,
    summarize,
)
from .signals import REGISTRY, Bars


@dataclass(frozen=True)
class IdeaSpec:
    """One idea: a registered signal with parameters, a holding period and a data split."""

    name: str
    signal: str
    params: dict = field(default_factory=dict)
    hold: int = 1
    split: str = "development"
    symbols: tuple[str, ...] | None = None


@dataclass(frozen=True)
class IdeaResult:
    """Per-idea outcome. Every statistic is on the entry-day cohort basis."""

    spec: IdeaSpec
    n_trades: int
    net_bp: float
    ci_low_bp: float
    ci_high_bp: float
    positive_share: float  # share of entry-day cohorts with a positive net return
    net_bp_3x: float
    excess_bp: float  # net_bp minus the cost-free equal-weight benchmark's mean
    sharpe: float
    deflated_sharpe: float
    trials: int
    passed: bool


def _guard(split: str) -> None:
    """Refuse the reserved test years and unknown split names."""
    if split == "test":
        raise ValueError("test split is reserved")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")


def _cut(bars: Bars, split: str) -> Bars:
    """Rows inside the split's years only; later prices never leave this function."""
    keep = in_split(bars.dates, split)
    return Bars(
        bars.dates[keep],
        bars.opens[keep],
        bars.highs[keep],
        bars.lows[keep],
        bars.closes[keep],
        bars.volumes[keep],
        bars.symbols,
    )


def load_bars(root: Path, symbols: Sequence[str], split: str) -> Bars:
    """Daily bars for `symbols` on their common calendar, cut to the split's years.

    Raises `ValueError` for the reserved test split before any parquet is read.
    """
    _guard(split)
    names = list(symbols)
    days: set[np.datetime64] = set()
    for name in names:
        days |= {_day(t) for t in read_bars(root, "1Day", name).column("t").to_numpy()}
    index = np.array(sorted(days), dtype="datetime64[D]")
    cube = np.stack([_aligned(root, name, index) for name in names], axis=-1)  # (5, D, S)
    dates = index.astype(str)
    keep = in_split(dates, split)
    o, h, low, c, v = (cube[k][keep].astype(np.float64) for k in range(5))
    return Bars(dates[keep], o, h, low, c, v, tuple(names))


def _subset(
    bars: Bars, half_spreads: np.ndarray, names: tuple[str, ...] | None
) -> tuple[Bars, np.ndarray]:
    """Columns of `bars` (and their spreads) for `names`, or everything when None."""
    if names is None:
        return bars, half_spreads
    missing = [n for n in names if n not in bars.symbols]
    if missing:
        raise ValueError(f"symbols not in bars: {missing}")
    cols = [bars.symbols.index(n) for n in names]
    sliced = Bars(
        bars.dates,
        bars.opens[:, cols],
        bars.highs[:, cols],
        bars.lows[:, cols],
        bars.closes[:, cols],
        bars.volumes[:, cols],
        tuple(names),
    )
    return sliced, half_spreads[cols]


def per_row_costs(bars: Bars, half_spreads: np.ndarray, multiple: float) -> np.ndarray:
    """Cost of one buy or sell as a fraction, shape (D, S), at each row's open price.

    The symbol's estimated half-spread is raised to half a cent at that row's price
    (`hft.ml.fills.TICK`), because quotes move in whole cents. The floor is per row
    since prices are split-adjusted, so one price per symbol would misstate it. Slippage
    is added, then the sum is scaled by `multiple`. NaN opens give NaN costs; those
    rows never trade.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        floor = TICK / 2 / bars.opens * 1e4
    spread = np.maximum(np.asarray(half_spreads, float)[None, :], floor)
    spread = np.where(np.isnan(bars.opens), np.nan, spread)
    return (spread + SLIPPAGE_BPS) * multiple / 1e4


def _daily_means(trades: list[dict], key: str) -> np.ndarray:
    """Mean of `key` over the trades entered on each date, in date order."""
    if not trades:
        return np.empty(0)
    entries = np.array([t["entry"] for t in trades])
    values = np.array([t[key] for t in trades], float)
    _, inverse = np.unique(entries, return_inverse=True)
    return np.bincount(inverse, weights=values) / np.bincount(inverse)


def run_idea(
    spec: IdeaSpec, bars: Bars, *, half_spreads: np.ndarray, trials: int, seed: int = 0
) -> IdeaResult:
    """Backtest `spec` on `bars` (cut again to the spec's split) and judge it.

    `half_spreads` are per-symbol estimates in bp, aligned with `bars.symbols`; the
    half-cent floor is applied per row (see `per_row_costs`). Net, excess, interval,
    positive share and Sharpe all use entry-day cohort means.
    `trials` is how many ideas were tried in total and deflates the Sharpe ratio.
    """
    _guard(spec.split)
    half_spreads = np.asarray(half_spreads, float)
    if half_spreads.shape != (len(bars.symbols),):
        raise ValueError("half_spreads must have one entry per bars symbol")
    if spec.signal not in REGISTRY:
        raise ValueError(f"unknown signal {spec.signal!r}")
    bars, half_spreads = _subset(_cut(bars, spec.split), half_spreads, spec.symbols)
    signal = REGISTRY[spec.signal](bars, spec.params)
    trades = drift(
        bars.dates, bars.opens, signal, per_row_costs(bars, half_spreads, 1.0), spec.hold
    )
    trades_3x = drift(
        bars.dates, bars.opens, signal, per_row_costs(bars, half_spreads, 3.0), spec.hold
    )

    # Every statistic below is on one basis: the mean over the trades entered each day.
    net = _daily_means(trades, "net")
    excess = _daily_means(trades, "excess")
    net_3x = _daily_means(trades_3x, "net")
    # Holds overlap, so neighbouring entry days are correlated: block over a full hold.
    interval = block_interval(net, np.random.default_rng(seed), block=max(3, spec.hold))
    stats = summarize("net return per entry day", net, interval)
    low, high = stats[f"ci{LEVEL}_bp"]
    sharpe = 0.0
    if len(net) > 1 and net.std(ddof=1) > 0:
        # Cohort returns span `hold` sessions, so annualize by sessions per hold.
        sharpe = float(net.mean() / net.std(ddof=1) * np.sqrt(TRADING_DAYS / spec.hold))
    nan = float("nan")
    net_bp_3x = float(net_3x.mean() * 1e4) if len(net_3x) else nan
    return IdeaResult(
        spec=spec,
        n_trades=len(trades),
        net_bp=stats["mean_bp"],
        ci_low_bp=float(low),
        ci_high_bp=float(high),
        positive_share=stats["positive_share"],
        net_bp_3x=net_bp_3x,
        excess_bp=float(excess.mean() * 1e4) if len(excess) else nan,
        sharpe=sharpe,
        deflated_sharpe=deflated_sharpe(sharpe, trials, len(net)),
        trials=trials,
        passed=bool(low > 0 and net_bp_3x > 0),
    )


def _cell(text: object) -> str:
    """Markdown-safe table cell: no pipes, no line breaks."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def result_row(result: IdeaResult, date: str) -> str:
    """One markdown table row for a results ledger."""
    spec = result.spec
    params = ", ".join(f"{k}={v}" for k, v in sorted(spec.params.items())) or "-"
    cells = [
        date,
        spec.name,
        spec.signal,
        params,
        spec.hold,
        result.n_trades,
        f"{result.net_bp:+.1f}",
        f"{result.ci_low_bp:+.1f} to {result.ci_high_bp:+.1f}",
        f"{result.positive_share:.2f}",
        f"{result.net_bp_3x:+.1f}",
        f"{result.excess_bp:+.1f}",
        f"{result.sharpe:.2f}",
        f"{result.deflated_sharpe:.2f} ({result.trials} trials)",
        "pass" if result.passed else "fail",
    ]
    return "| " + " | ".join(_cell(c) for c in cells) + " |"
