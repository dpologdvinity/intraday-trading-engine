"""Hold-21 labels, cohort and holding series, folds and the broad-data check (wave 2)."""

import numpy as np
import pytest

from hft.ideas.harness import Bars, per_row_costs
from hft.ml.hold21 import (
    BROAD_FIX,
    HOLD,
    broad_market_check,
    cohort_series,
    fold_rows,
    hold21_matrices,
    hold_matrices,
    holding_series,
)


def _bars(days: int = 300, names: int = 3) -> Bars:
    rng = np.random.default_rng(0)
    opens = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, (days, names)), axis=0))
    opens[10, 1] = np.nan
    opens[40, 2] = np.nan
    dates = np.datetime_as_string(np.datetime64("2018-01-01") + np.arange(days), "D")
    return Bars(dates, opens, opens, opens, opens, np.ones_like(opens), ("A", "B", "C"), None)


def test_hold21_net_uses_open_to_open_and_both_sides_costs():
    bars = _bars()
    spreads = np.array([2.0, 3.0, 4.0])
    h = hold21_matrices(bars, spreads)
    costs = per_row_costs(bars, spreads, 1.0)
    d, s = 5, 0
    gross = bars.opens[d + HOLD, s] / bars.opens[d, s] - 1
    assert h.gross[d, s] == pytest.approx(gross)
    assert h.net[d, s] == pytest.approx(gross - costs[d, s] - costs[d + HOLD, s])
    h3 = hold21_matrices(bars, spreads, multiple=3.0)
    assert h3.net[d, s] == pytest.approx(gross - 3 * (costs[d, s] + costs[d + HOLD, s]))


def test_hold21_is_nan_when_an_open_is_missing_or_past_the_end():
    h = hold21_matrices(_bars(), np.ones(3))
    assert not h.valid[10, 1] and np.isnan(h.net[10, 1])  # entry open missing
    assert not h.valid[40 - HOLD, 2] and np.isnan(h.net[40 - HOLD, 2])  # exit open missing
    assert not h.valid[-HOLD:].any() and np.isnan(h.net[-HOLD:]).all()
    assert h.valid[-HOLD - 1].all()


def test_hold21_label_ignores_prices_after_the_exit():
    bars = _bars()
    h = hold21_matrices(bars, np.ones(3))
    bars.opens[100 + HOLD + 1 :] *= 7.0
    assert hold21_matrices(bars, np.ones(3)).net[100] == pytest.approx(h.net[100])


def test_cohort_series_is_mean_of_picked_and_zero_when_idle():
    net = np.array([[0.01, 0.03, np.nan], [0.02, 0.0, 0.0], [0.05, 0.05, 0.05]])
    picks = np.array([[True, True, True], [False, False, False], [True, False, False]])
    assert np.allclose(cohort_series(net, picks), [0.02, 0.0, 0.05])
    w = np.array([[3.0, 1.0, 5.0], [1, 1, 1], [1, 1, 1]])
    assert cohort_series(net, picks, w)[0] == pytest.approx(0.015)


def test_holding_series_is_equal_weight_gross_over_valid_names():
    h = hold21_matrices(_bars(), np.full(3, 50.0))
    hold = holding_series(h)
    assert hold[0] == pytest.approx(np.nanmean(h.gross[0]))
    assert hold[-1] == 0.0


def test_fold_rows_embargo_and_stop_set_by_session():
    dates = np.array(
        [f"{y}-{m:02d}-{d:02d}" for y in (2017, 2018, 2019) for m in (1, 6) for d in range(1, 26)]
    )
    train, stop, valid = fold_rows(dates, 2019)
    years = dates.astype("U4").astype(int)
    assert (years[valid] == 2019).all() and len(valid) == 50
    first = valid[0]
    used = np.concatenate([train, stop])
    assert used.max() == first - 22 and len(used) == 100 - 21 - 21  # both embargoes
    pool = 100 - 21
    assert len(stop) == pool - int(np.floor(pool * 0.85))
    assert train.max() < stop.min()  # stop set is the latest training sessions
    assert stop.min() - train.max() == 22  # 21 sessions embargoed before the stop set
    assert not np.intersect1d(train, stop).size


def test_broad_market_check_names_the_fix(tmp_path):
    (tmp_path / "1Day" / "SPY").mkdir(parents=True)
    with pytest.raises(FileNotFoundError) as err:
        broad_market_check(tmp_path)
    assert str(err.value) == BROAD_FIX
    assert "python -m hft.ml.download --timeframe 1Day --root data/ml-broad" in BROAD_FIX
    (tmp_path / "1Day" / "QQQ").mkdir()
    broad_market_check(tmp_path)


def test_hold_matrices_hold5_reads_open_five_sessions_later():
    bars = _bars()
    h = hold_matrices(bars, np.full(3, 2.0), hold=5)
    d = 3
    assert h.hold == 5
    assert h.gross[d, 0] == pytest.approx(bars.opens[d + 5, 0] / bars.opens[d, 0] - 1)
    assert not h.valid[len(bars.dates) - 5 :].any()  # exit beyond the data is invalid


def test_hold21_wrapper_is_identical():
    bars = _bars()
    a = hold21_matrices(bars, np.full(3, 2.0))
    b = hold_matrices(bars, np.full(3, 2.0), hold=21)
    np.testing.assert_array_equal(a.net, b.net)
    assert a.hold == 21
