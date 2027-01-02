"""Shared hold-h labels, costs, folds and daily series for research wave 2 and later.

Every wave-2 method (docs/specs/2026-12-27-research-wave-2-design.md) scores the same
trade: enter at `opens[d]`, exit at `opens[d + hold]`, paying `per_row_costs` on both
sides. `HOLD` (21) is the wave-2 default; `hold_matrices` takes any hold (the
earnings-drift study uses 5, 21 and 42), and `hold21_matrices` is the hold-21 wrapper.
These are the matrix form of `hft.ml.rule_tests.drift`: a trade with a missing open at
either end, or whose exit falls past the last session, is not taken (NaN).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..ideas.harness import Bars, per_row_costs
from .folds import check_embargo

HOLD = 21
EMBARGO = 21
STOP_FRACTION = 0.85
BROAD_FIX = (
    "data/ml-broad lacks SPY/QQQ: run python -m hft.ml.download --timeframe 1Day "
    "--root data/ml-broad --symbols SPY QQQ"
)


@dataclass(frozen=True)
class Hold21:
    """(D, S) matrices of the hold-`hold` trade entered at each session's open.

    `gross` = opens[d+hold] / opens[d] - 1; `net` = gross - cost_entry - cost_exit, where
    the costs are per-side fractions (`cost_exit[d]` is the cost at row d+hold). All are NaN
    where `valid` is False.
    """

    gross: np.ndarray
    net: np.ndarray
    cost_entry: np.ndarray
    cost_exit: np.ndarray
    valid: np.ndarray
    hold: int = HOLD


def hold21_matrices(bars: Bars, half_spreads: np.ndarray, *, multiple: float = 1.0) -> Hold21:
    """Hold-21 gross and net returns for every (session, symbol) of `bars`."""
    return hold_matrices(bars, half_spreads, hold=HOLD, multiple=multiple)


def hold_matrices(
    bars: Bars, half_spreads: np.ndarray, *, hold: int, multiple: float = 1.0
) -> Hold21:
    """Hold-`hold` gross and net returns for every (session, symbol) of `bars`.

    `multiple` scales both sides' costs (3.0 for the 3x check). The label of row d reads
    only `opens[d]` and `opens[d+hold]`.
    """
    opens = np.asarray(bars.opens, float)
    days = opens.shape[0]
    costs = per_row_costs(bars, half_spreads, multiple)
    exit_open = np.full_like(opens, np.nan)
    cost_exit = np.full_like(opens, np.nan)
    if days > hold:
        exit_open[: days - hold] = opens[hold:]
        cost_exit[: days - hold] = costs[hold:]
    valid = np.isfinite(opens) & np.isfinite(exit_open) & (opens > 0)
    valid &= np.isfinite(costs) & np.isfinite(cost_exit)
    with np.errstate(divide="ignore", invalid="ignore"):
        gross = np.where(valid, exit_open / opens - 1.0, np.nan)
    entry = np.where(valid, costs, np.nan)
    exit_ = np.where(valid, cost_exit, np.nan)
    return Hold21(gross, gross - entry - exit_, entry, exit_, valid, hold)


def cohort_series(
    net: np.ndarray, picks: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """(D,) daily series: mean net return of each day's picked names with a finite net.

    `weights=None` is equal weight; otherwise weights (D, S) are renormalised per day over
    the picked finite names. A day with no such name is 0.0 (idle).
    """
    net = np.asarray(net, float)
    use = np.asarray(picks, bool) & np.isfinite(net)
    w = np.ones_like(net) if weights is None else np.asarray(weights, float)
    w = np.where(use & np.isfinite(w), w, 0.0)
    total = w.sum(axis=1)
    value = np.where(use, net, 0.0) * w
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, value.sum(axis=1) / total, 0.0)


def holding_series(h: Hold21) -> np.ndarray:
    """(D,) equal-weight hold-21 return of all valid names, BEFORE costs (0 when none).

    This is the spec's holding benchmark: the universe held over the same 21 sessions
    without trading costs, so beating it is a strict test.
    """
    return cohort_series(h.gross, h.valid)


def fold_rows(
    dates: np.ndarray,
    year: int,
    *,
    embargo: int = EMBARGO,
    stop_fraction: float = STOP_FRACTION,
    label_horizon: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row indices `(train, stop, valid)` of one walk-forward fold, by session.

    `train`: sessions before `year`, minus the last `embargo` sessions before the year's
    first session, so no training label (which reads opens up to 21 sessions ahead)
    overlaps validation prices. `stop`: the last `1 - stop_fraction` of those sessions by
    date, for early stopping. `train` excludes them and also the last `embargo` sessions
    before the first stop session, so no training label reads opens inside the stop set.
    `valid`: every session of `year`.
    Validation exits may read opens in `year + 1`, which is still development data for
    validation years before 2022; development bars end in 2022, so the last 21 sessions of
    2022 have no label (NaN) and are never traded.
    `label_horizon`, when given, must not exceed `embargo` (ValueError otherwise).
    """
    if label_horizon is not None:
        check_embargo(embargo, label_horizon)
    dates = np.asarray(dates).astype(str)
    years = np.array([int(d[:4]) for d in dates], int)
    valid = np.flatnonzero(years == year)
    before = np.flatnonzero(years < year)
    if valid.size and embargo:
        before = before[before < valid[0] - embargo]
    cut = int(np.floor(len(before) * stop_fraction))
    return before[: max(cut - embargo, 0)], before[cut:], valid


def broad_market_check(root: Path) -> None:
    """Raise `FileNotFoundError` naming the fix when `root/1Day` lacks SPY or QQQ."""
    for name in ("SPY", "QQQ"):
        if not (Path(root) / "1Day" / name).is_dir():
            raise FileNotFoundError(BROAD_FIX)
