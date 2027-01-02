"""`hft.portfolio.series_stats.score_series`: the opt-in full deflated Sharpe."""

import numpy as np
import pytest

from hft.ml.evaluate import deflated_sharpe_full, return_moments
from hft.portfolio import series_stats as ss


def _series(n=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = np.array([f"2020-{1 + i // 28 % 12:02d}-{1 + i % 28:02d}" for i in range(n)])
    holding = rng.normal(0.0004, 0.01, n)
    daily = holding + 0.0005 + rng.normal(0, 0.003, n)
    return dates, daily, daily - 0.0001, holding, holding


def test_default_output_has_no_full_dsr_keys():
    s = ss.score_series("v", {"k": 1}, *_series(), trials=10)
    assert "deflated_sharpe_full" not in s and "skew" not in s and "dsr_basis" not in s


def test_full_dsr_uses_the_excess_series_moments():
    dates, daily, daily3, holding, holding3 = _series()
    s = ss.score_series("v", {"k": 1}, dates, daily, daily3, holding, holding3, 10, dsr="full")
    skew, kurt = return_moments(daily - holding)
    assert (s["skew"], s["kurtosis"]) == pytest.approx((skew, kurt))
    assert s["deflated_sharpe_full"] == pytest.approx(
        deflated_sharpe_full(s["mean_sharpe"], s["days"], skew, kurt, 10)
    )
    assert s["dsr_basis"] == "full"
    base = ss.score_series("v", {"k": 1}, dates, daily, daily3, holding, holding3, 10)
    assert s["deflated_sharpe"] == base["deflated_sharpe"]


def test_unknown_dsr_mode_raises():
    with pytest.raises(ValueError, match="dsr"):
        ss.score_series("v", {"k": 1}, *_series(), trials=10, dsr="x")
