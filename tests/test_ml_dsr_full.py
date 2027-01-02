"""Tests for the full deflated Sharpe ratio (Bailey and Lopez de Prado 2014).

The hand-computed case spells out every step of the paper's expression with the standard
library only (`statistics.NormalDist`), so it checks `deflated_sharpe_full` against an
independent implementation rather than against itself.
"""

import math
from statistics import NormalDist

import numpy as np
import pytest

from hft.ml.evaluate import (
    EULER_GAMMA,
    TRADING_DAYS,
    deflated_sharpe,
    deflated_sharpe_full,
    return_moments,
)

N = NormalDist()


def _by_hand(sharpe, n_obs, skew, kurt, trials, periods):
    """The paper's DSR, step by step (per-period Sharpe, Pearson kurtosis)."""
    sr = sharpe / math.sqrt(periods)
    sd_null = math.sqrt(1.0 / (n_obs - 1))
    sr0 = sd_null * (
        (1 - EULER_GAMMA) * N.inv_cdf(1 - 1 / trials)
        + EULER_GAMMA * N.inv_cdf(1 - 1 / (trials * math.e))
    )
    denominator = math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    return N.cdf((sr - sr0) * math.sqrt(n_obs - 1) / denominator)


def test_hand_computed_value():
    # Sharpe 1.5 a year over 1,000 days, skew -0.5, kurtosis 5, 100 trials.
    # sr = 1.5 / sqrt(252) = 0.094491; SR0 = 0.031639 * 2.5306 = 0.080067;
    # denominator sqrt(1 + 0.047246 + 0.008929) = 1.027704;
    # z = (0.094491 - 0.080067) * 31.6070 / 1.027704 = 0.44362 -> DSR 0.6713.
    value = deflated_sharpe_full(1.5, 1000, -0.5, 5.0, 100, TRADING_DAYS)
    assert value == pytest.approx(_by_hand(1.5, 1000, -0.5, 5.0, 100, TRADING_DAYS), abs=1e-9)
    assert value == pytest.approx(0.6713, abs=5e-4)


def test_single_trial_has_zero_benchmark():
    value = deflated_sharpe_full(1.0, 500, 0.0, 3.0, 1, TRADING_DAYS)
    z = (1.0 / math.sqrt(TRADING_DAYS)) * math.sqrt(499) / math.sqrt(1 + 0.5 / TRADING_DAYS)
    assert value == pytest.approx(N.cdf(z), abs=1e-9)


@pytest.mark.parametrize("sharpe", [-1.0, 0.0, 0.4, 1.03, 2.5])
@pytest.mark.parametrize("n_obs", [60, 756, 3276])
@pytest.mark.parametrize("trials", [1, 2, 100, 430])
def test_normal_moments_reduce_to_the_current_formula(sharpe, n_obs, trials):
    full = deflated_sharpe_full(sharpe, n_obs, 0.0, 3.0, trials, TRADING_DAYS)
    assert full == pytest.approx(deflated_sharpe(sharpe, trials, n_obs), abs=1e-12)


def test_negative_skew_and_fat_tails_lower_a_positive_sharpe():
    normal = deflated_sharpe_full(1.2, 2000, 0.0, 3.0, 430, TRADING_DAYS)
    tails = deflated_sharpe_full(1.2, 2000, -1.0, 9.0, 430, TRADING_DAYS)
    assert tails < normal


def test_periods_per_year_sets_the_per_period_sharpe():
    # A monthly series: Sharpe 1.0 a year over 120 months.
    value = deflated_sharpe_full(1.0, 120, 0.0, 3.0, 1, 12)
    z = (1.0 / math.sqrt(12)) * math.sqrt(119) / math.sqrt(1 + 0.5 / 12)
    assert value == pytest.approx(N.cdf(z), abs=1e-9)


def test_trial_sharpe_variance_override():
    # The paper's V[SR_n] is the variance of the trials' per-period Sharpes.
    value = deflated_sharpe_full(
        1.5, 1000, 0.0, 3.0, 100, TRADING_DAYS, trial_sharpe_variance=0.002
    )
    sr = 1.5 / math.sqrt(TRADING_DAYS)
    sr0 = math.sqrt(0.002) * (
        (1 - EULER_GAMMA) * N.inv_cdf(1 - 1 / 100) + EULER_GAMMA * N.inv_cdf(1 - 1 / (100 * math.e))
    )
    z = (sr - sr0) * math.sqrt(999) / math.sqrt(1 + 0.5 * sr**2)
    assert value == pytest.approx(N.cdf(z), abs=1e-9)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_obs": 1},
        {"trials": 0},
        {"periods_per_year": 0},
        {"kurt": 0.5},
        {"trial_sharpe_variance": -1.0},
        {"skew": float("nan")},
    ],
)
def test_invalid_inputs_raise(kwargs):
    args = {
        "sharpe": 1.0,
        "n_obs": 100,
        "skew": 0.0,
        "kurt": 3.0,
        "trials": 10,
        "periods_per_year": TRADING_DAYS,
    } | kwargs
    with pytest.raises(ValueError):
        deflated_sharpe_full(**args)


def test_non_positive_variance_term_raises():
    # 1 - skew * sr + (kurt - 1) / 4 * sr^2 <= 0 has no valid standard error.
    with pytest.raises(ValueError, match="variance"):
        deflated_sharpe_full(300.0, 100, 10.0, 1.0, 1, 1)


def test_return_moments_match_known_distributions():
    rng = np.random.default_rng(0)
    skew, kurt = return_moments(rng.normal(size=200_000))
    assert skew == pytest.approx(0.0, abs=0.02)
    assert kurt == pytest.approx(3.0, abs=0.05)  # Pearson, not excess
    skew, kurt = return_moments(rng.exponential(size=200_000))
    assert skew == pytest.approx(2.0, abs=0.1)
    assert kurt == pytest.approx(9.0, abs=0.6)


def test_return_moments_of_a_constant_series_are_normal():
    assert return_moments(np.full(10, 0.001)) == (0.0, 3.0)
    assert return_moments(np.array([0.01, np.nan, 0.01])) == (0.0, 3.0)
