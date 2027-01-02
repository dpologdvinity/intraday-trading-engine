"""Percentile ranks, composite and momentum combination for fundamentals factors.

Each factor is ranked over the names that have a finite value for it, so the ranking
set differs by factor. The composite averages the available factor percentiles per name
and re-ranks that mean over the names that have one, so it is again a percentile in
[0, 1]. Combined variants average the factor percentile with the 126/21 momentum
percentile and therefore exclude names without momentum history. Picks are the top
scores per row, with ties broken by column order.

Ranking floor: `rank_normalise` ranks a row only when at least 5 names have a finite value
(`MIN_NAMES`); a row with fewer is all NaN, so it yields no percentile and no picks.
"""

from __future__ import annotations

import numpy as np

from hft.ideas.signals import Bars, _lookback_return
from hft.ml.fundamentals import GOOD_HIGH
from hft.ml.xsec_features import rank_normalise


def _rank_rows(values: np.ndarray) -> np.ndarray:
    """Per-row percentiles over the finite cells of a (D, S) matrix (NaN elsewhere)."""
    values = np.asarray(values, float)
    finite = np.isfinite(values)
    return rank_normalise(values[:, :, None], finite)[:, :, 0]


def factor_percentile(matrix: np.ndarray, factor: str) -> np.ndarray:
    """(D, S) percentile of a factor matrix, 1 meaning best.

    Low-is-good factors (`GOOD_HIGH[factor]` False) are flipped to `1 - p`. NaN inputs
    and rows with fewer than 5 ranked names (the ranking floor) are all NaN, so they
    produce no picks.
    """
    pct = _rank_rows(matrix)
    return pct if GOOD_HIGH[factor] else 1.0 - pct


def composite_percentile(percentiles: dict[str, np.ndarray], *, minimum: int = 2) -> np.ndarray:
    """Re-ranked mean of the finite factor percentiles per cell.

    A cell needs at least `minimum` finite factor percentiles, otherwise it is NaN.
    """
    if not percentiles:
        raise ValueError("no factor percentiles given")
    stack = np.stack([np.asarray(p, float) for p in percentiles.values()])
    finite = np.isfinite(stack)
    counts = finite.sum(axis=0)
    total = np.where(finite, stack, 0.0).sum(axis=0)
    mean = np.full(counts.shape, np.nan)
    enough = counts >= minimum
    mean[enough] = total[enough] / counts[enough]
    return _rank_rows(mean)


def momentum_percentile(bars: Bars) -> np.ndarray:
    """(D, S) percentile of the 126-day return that skips the latest 21 days."""
    return _rank_rows(_lookback_return(bars.closes, 126, 21))


def combined_score(factor_p: np.ndarray, momentum_p: np.ndarray) -> np.ndarray:
    """Mean of factor and momentum percentiles where both are finite, else NaN."""
    factor_p = np.asarray(factor_p, float)
    momentum_p = np.asarray(momentum_p, float)
    both = np.isfinite(factor_p) & np.isfinite(momentum_p)
    out = np.full(factor_p.shape, np.nan)
    out[both] = (factor_p[both] + momentum_p[both]) / 2.0
    return out


def top_picks(score: np.ndarray, top: int = 25) -> np.ndarray:
    """(D, S) bool: the `top` largest finite scores per row, lower column first on ties.

    Raises ValueError for a negative `top`.
    """
    if top < 0:
        raise ValueError(f"top must be non-negative, got {top}")
    score = np.asarray(score, float)
    picks = np.zeros(score.shape, bool)
    for d in range(score.shape[0]):
        cols = np.flatnonzero(np.isfinite(score[d]))
        # stable sort on the negated score keeps lower columns first among ties
        order = cols[np.argsort(-score[d, cols], kind="stable")]
        picks[d, order[:top]] = True
    return picks
