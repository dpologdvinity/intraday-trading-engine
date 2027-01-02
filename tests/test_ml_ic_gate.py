"""Rank-IC gate (evaluation conventions v2): per-year rank IC and a year-block t-stat."""

import math

import numpy as np
import pytest
from scipy.stats import spearmanr

from hft.ml.ic_gate import (
    RankICReport,
    passes_ic_gate,
    rank_ic_by_date,
    rank_ic_report,
    year_block_t,
    yearly_rank_ic,
)


def _panel(strength, *, years=10, dates=24, names=80, seed=0):
    """Synthetic cross-sections: target = strength * prediction + noise."""
    rng = np.random.default_rng(seed)
    day = [
        f"{2010 + y}-{1 + d // 2:02d}-{1 + 14 * (d % 2):02d}"
        for y in range(years)
        for d in range(dates)
    ]
    all_dates = np.repeat(np.array(day), names)
    prediction = rng.normal(size=all_dates.size)
    target = strength * prediction + rng.normal(size=all_dates.size)
    return prediction, target, all_dates


def test_by_date_ic_matches_scipy_spearman():
    p, t, d = _panel(0.2, years=1, dates=3)
    ics = rank_ic_by_date(p, t, d)
    for day, ic in ics.items():
        on = d == day
        assert ic == pytest.approx(spearmanr(p[on], t[on]).statistic)


def test_demeaning_the_target_per_date_does_not_change_the_ic():
    p, t, d = _panel(0.1, years=2)
    shifted = t + np.repeat(np.arange(len(np.unique(d))), 80) * 0.5
    assert rank_ic_by_date(p, t, d) == pytest.approx(rank_ic_by_date(p, shifted, d))


def test_dates_with_too_few_names_or_constant_values_are_skipped():
    p = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 5.0, 5.0, 5.0, np.nan, 1.0])
    t = np.array([1.0, 2.0, 3.0, 2.0, 1.0, 1.0, 2.0, 3.0, 1.0, 2.0])
    d = np.array(["a", "a", "a", "b", "b", "c", "c", "c", "d", "d"])
    ics = rank_ic_by_date(p, t, d)
    assert set(ics) == {"a"}  # b has 2 names, c a constant prediction, d one finite row
    assert ics["a"] == pytest.approx(1.0)


def test_yearly_means_and_counts():
    p, t, d = _panel(0.3, years=3)
    by_year, counts = yearly_rank_ic(p, t, d)
    assert list(by_year) == ["2010", "2011", "2012"]
    assert counts == {"2010": 24, "2011": 24, "2012": 24}
    ics = rank_ic_by_date(p, t, d)
    assert by_year["2011"] == pytest.approx(np.mean([v for k, v in ics.items() if k[:4] == "2011"]))


def test_year_block_t_by_hand():
    t = year_block_t({"2019": 0.02, "2020": 0.04, "2021": 0.03})
    # mean 0.03, sd 0.01, 3 years: 0.03 / (0.01 / sqrt(3)) = 5.196
    assert t == pytest.approx(0.03 / (0.01 / math.sqrt(3)))
    assert math.isnan(year_block_t({"2019": 0.02}))
    assert year_block_t({"2019": 0.02, "2020": 0.02}) == math.inf
    assert year_block_t({"2019": -0.02, "2020": -0.02}) == -math.inf


def test_a_known_positive_signal_passes():
    report = rank_ic_report(*_panel(0.15))
    assert isinstance(report, RankICReport)
    assert report.years == 10 and report.mean > 0.1
    assert report.t_stat > 3.0 and report.passed
    assert passes_ic_gate(report) and passes_ic_gate(report.by_year)


@pytest.mark.parametrize("seed", range(5))
def test_noise_fails(seed):
    report = rank_ic_report(*_panel(0.0, seed=seed))
    assert abs(report.mean) < 0.03
    assert not report.passed and not passes_ic_gate(report.by_year)


def test_a_negative_signal_fails():
    assert not rank_ic_report(*_panel(-0.15)).passed


def test_too_few_years_fail_even_with_a_strong_signal():
    p, t, d = _panel(0.5, years=2)
    report = rank_ic_report(p, t, d)
    assert report.t_stat > 3.0 and not report.passed  # min_years 3
    assert rank_ic_report(p, t, d, min_years=2).passed


def test_threshold_is_configurable():
    report = rank_ic_report(*_panel(0.15))
    assert not passes_ic_gate(report, t_threshold=report.t_stat + 1)
    assert passes_ic_gate(report.by_year, t_threshold=report.t_stat - 1)


def test_report_as_dict_is_json_ready():
    import json

    out = rank_ic_report(*_panel(0.15, years=3)).as_dict()
    assert json.loads(json.dumps(out))["passed"] == out["passed"]


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        rank_ic_by_date(np.zeros(3), np.zeros(4), np.array(["a"] * 3))
