"""Tests for fundamentals percentile ranks, the composite, momentum and picks."""

import numpy as np
import pytest

from hft.ideas.signals import Bars
from hft.ml.fundamentals_rank import (
    combined_score,
    composite_percentile,
    factor_percentile,
    momentum_percentile,
    top_picks,
)

NAN = np.nan


def test_factor_percentile_flips_low_good_factors():
    m = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, NAN]])
    up = factor_percentile(m, "gp_a")
    np.testing.assert_allclose(up[0, :5], [0, 0.25, 0.5, 0.75, 1.0])
    assert np.isnan(up[0, 5])
    down = factor_percentile(m, "accruals")
    np.testing.assert_allclose(down[0, :5], [1.0, 0.75, 0.5, 0.25, 0.0])
    assert np.isnan(down[0, 5])
    # asset_growth is also low-is-good: the smallest growth ranks best
    growth = factor_percentile(m, "asset_growth")
    np.testing.assert_allclose(growth[0, :5], [1.0, 0.75, 0.5, 0.25, 0.0])
    assert np.isnan(growth[0, 5])
    # below the 5-name floor a row is all NaN
    assert np.isnan(factor_percentile(np.array([[1.0, 2.0, 3.0, 4.0]]), "gp_a")).all()


def test_composite_needs_two_factors_and_reranks():
    a = np.array([[0.0, 0.25, 0.5, 0.75, 1.0, 0.5, NAN]])
    b = np.array([[1.0, 0.25, 0.5, 0.25, 0.0, 0.5, NAN]])
    c = np.array([[NAN, NAN, NAN, NAN, NAN, NAN, 0.9]])
    out = composite_percentile({"a": a, "b": b, "c": c})
    # means .5 .25 .5 .5 .5 .5; the last column has one finite factor -> NaN.
    assert np.isnan(out[0, 6])
    assert out[0, 1] == 0.0
    # five tied names share average rank 4 of 6 -> (4 - 1) / 5
    np.testing.assert_allclose(out[0, [0, 2, 3, 4, 5]], 0.6)
    # minimum is configurable: a single factor suffices at minimum=1
    one = composite_percentile({"a": a[:, :6]}, minimum=1)
    assert one[0, 4] == 1.0 and one[0, 0] == 0.0


def test_momentum_percentile_uses_126_21_lookback():
    growth = np.array([0.001, 0.002, 0.003, 0.004, 0.005])
    t = np.arange(150)[:, None]
    closes = 100.0 * (1.0 + growth) ** t
    n = closes.shape[1]
    bars = Bars(
        dates=np.array([f"d{i}" for i in range(150)]),
        opens=closes,
        highs=closes,
        lows=closes,
        closes=closes,
        volumes=np.ones_like(closes),
        symbols=tuple("ABCDE"[:n]),
    )
    out = momentum_percentile(bars)
    assert np.isnan(out[:148]).all()
    np.testing.assert_allclose(out[148], [0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(out[149], [0, 0.25, 0.5, 0.75, 1.0])


def test_combined_score_requires_both():
    f = np.array([[0.2, NAN, 0.6, 1.0]])
    m = np.array([[0.4, 0.5, NAN, 0.0]])
    out = combined_score(f, m)
    np.testing.assert_allclose(out[0, [0, 3]], [0.3, 0.5])
    assert np.isnan(out[0, 1]) and np.isnan(out[0, 2])


def test_top_picks_25_or_fewer():
    score = np.arange(40, dtype=float)[None, :]
    picks = top_picks(score)
    assert picks.dtype == bool and picks.sum() == 25
    assert picks[0, 15:].all() and not picks[0, :15].any()
    few = np.array([[NAN, 3.0, NAN, 1.0, 2.0]])
    assert top_picks(few, top=25).tolist() == [[False, True, False, True, True]]
    assert top_picks(few, top=2).tolist() == [[False, True, False, False, True]]
    ties = np.array([[1.0, 1.0, 1.0, 0.0]])
    assert top_picks(ties, top=2).tolist() == [[True, True, False, False]]


def test_top_picks_rejects_negative_top():
    with pytest.raises(ValueError, match="non-negative"):
        top_picks(np.array([[1.0, 2.0]]), top=-1)
    assert not top_picks(np.array([[1.0, 2.0]]), top=0).any()
