"""Synthetic checks of the family-G ranker (hft/ml/ranker.py, scripts/sprint_ranker.py).

Covers: no look-ahead in the panel features, per-date percentiles with missing
indicators, target demeaning, walk-forward split boundaries, picks restricted to eligible
month-start rows, and the script's pre-registered plan.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.signals import Bars
from hft.ml import ranker

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sprint_ranker.py"
spec = importlib.util.spec_from_file_location("sprint_ranker", SCRIPT)
sprint_ranker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sprint_ranker)


def _bars(days: int = 620, names: int = 8, seed: int = 0) -> Bars:
    """Random-walk daily bars on business days from 2016-01-04."""
    rng = np.random.default_rng(seed)
    dates = np.arange("2016-01-04", "2019-01-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:days].astype(str)
    closes = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(dates), names)), axis=0))
    opens = closes * np.exp(rng.normal(0, 0.005, closes.shape))
    highs = np.maximum(opens, closes) * 1.01
    lows = np.minimum(opens, closes) * 0.99
    volumes = rng.integers(1_000, 10_000, closes.shape).astype(float)
    symbols = tuple(f"S{i}" for i in range(names))
    return Bars(dates, opens, highs, lows, closes, volumes, symbols, None)


def _mutate_from(bars: Bars, d: int, seed: int = 1) -> Bars:
    """Bars with every value on rows >= d scaled by random positive factors."""
    rng = np.random.default_rng(seed)

    def scale(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        out[d:] *= rng.uniform(0.5, 1.5, out[d:].shape)
        return out

    return bars._replace(
        opens=scale(bars.opens),
        highs=scale(bars.highs),
        lows=scale(bars.lows),
        closes=scale(bars.closes),
        volumes=scale(bars.volumes),
    )


def _fundamentals(bars: Bars) -> dict[str, np.ndarray]:
    """Date-indexed fundamentals stand-ins (they never read prices)."""
    rng = np.random.default_rng(7)
    shape = bars.closes.shape
    return {f: rng.normal(size=shape) for f in ranker.FUNDAMENTAL_FEATURES}


def test_price_features_never_read_row_d_or_later():
    bars = _bars()
    base = ranker.price_features(bars)
    for d in (300, 400, 555):
        after = ranker.price_features(_mutate_from(bars, d))
        for name in ranker.PRICE_FEATURES:
            np.testing.assert_array_equal(base[name][: d + 1], after[name][: d + 1], err_msg=name)
    assert np.isfinite(base["high52"][300]).all()
    assert np.isnan(base["high52"][252 - 1]).all()  # 252-session window not complete yet


def test_panel_features_unchanged_when_rows_from_d_change():
    bars = _bars()
    fund = _fundamentals(bars)
    eligible = np.ones(bars.opens.shape, bool)
    rows = ranker.month_start_rows(bars.dates)
    panel = ranker.build_panel(bars, eligible, {**ranker.price_features(bars), **fund}, rows)
    d = int(rows[20])
    mutated = _mutate_from(bars, d)
    other = ranker.build_panel(mutated, eligible, {**ranker.price_features(mutated), **fund}, rows)
    at = panel.rows <= d
    np.testing.assert_array_equal(panel.x[at], other.x[at])
    np.testing.assert_array_equal(panel.raw[at], other.raw[at])
    assert not np.allclose(panel.forward[at], other.forward[at], equal_nan=True)  # labels move


def test_month_start_rows_are_first_sessions():
    dates = np.array(["2016-01-04", "2016-01-05", "2016-02-01", "2016-02-02", "2016-03-01"])
    assert ranker.month_start_rows(dates).tolist() == [0, 2, 4]


def test_percentile_with_missing_indicator_and_floor():
    values = np.array([3.0, 1.0, np.nan, 2.0, 5.0, 4.0, 1.0, np.nan, 2.0])
    dates = np.array(["a"] * 6 + ["b"] * 3)
    pct, missing = ranker.percentile_with_missing(values, dates)
    np.testing.assert_allclose(pct[:6], [0.5, 0.0, 0.5, 0.25, 1.0, 0.75])
    assert missing[:6].tolist() == [0, 0, 1, 0, 0, 0]
    # date "b" has only 2 finite values (< 5 names): every row is missing
    assert pct[6:].tolist() == [0.5, 0.5, 0.5] and missing[6:].tolist() == [1, 1, 1]


def test_target_is_forward_return_minus_date_mean():
    values = np.array([0.1, 0.3, np.nan, -0.2, 0.0])
    dates = np.array(["a", "a", "a", "b", "b"])
    out = ranker.demean_by_date(values, dates)
    np.testing.assert_allclose(out, [-0.1, 0.1, np.nan, -0.1, 0.1])
    opens = np.array([[10.0], [11.0], [12.0], [13.0]])
    np.testing.assert_allclose(
        ranker.forward_returns(opens, 2)[:, 0], [0.2, 2 / 11, np.nan, np.nan]
    )


def test_walk_forward_split_boundaries():
    bars = _bars(days=760)
    eligible = np.ones(bars.opens.shape, bool)
    rows = ranker.month_start_rows(bars.dates)
    matrices = {**ranker.price_features(bars), **_fundamentals(bars)}
    panel = ranker.build_panel(bars, eligible, matrices, rows)
    first = sprint_ranker.first_rows(bars.dates)
    splits = ranker.walk_forward_splits(panel, first, years=(2017, 2018))
    for year, train, test in splits:
        assert train.size and test.size
        assert (panel.rows[train] + ranker.HORIZON < first[year]).all()  # realised before Y
        assert np.isfinite(panel.target[train]).all()
        assert (panel.years[test] == year).all()
        assert (panel.years[train] < year).all()
        # the latest eligible training month is included (exit just before the first decision)
        later = np.isfinite(panel.target) & (panel.rows + ranker.HORIZON < first[year])
        assert later.sum() == train.size


def test_picks_only_on_eligible_month_start_rows():
    bars = _bars(days=300, names=6)
    eligible = np.ones(bars.opens.shape, bool)
    eligible[:, 0] = False  # never a member
    rows = ranker.month_start_rows(bars.dates)
    panel = ranker.build_panel(
        bars, eligible, {**ranker.price_features(bars), **_fundamentals(bars)}, rows
    )
    assert 0 not in set(panel.cols.tolist())
    values = panel.cols.astype(float)  # higher column, higher score
    picks = ranker.ranker_picks(panel, values, bars.opens.shape, 2)
    picked_rows = set(np.flatnonzero(picks.any(axis=1)).tolist())
    assert picked_rows == set(rows.tolist())
    assert not picks[:, 0].any()
    assert picks[rows][:, [4, 5]].all() and picks.sum() == 2 * len(rows)


def test_shuffle_within_date_and_rank_ic():
    values = np.array([1.0, 2.0, 3.0, np.nan, 4.0, 5.0])
    dates = np.array(["a", "a", "a", "a", "b", "b"])
    shuffled = ranker.shuffle_within_date(values, dates, seed=3)
    assert sorted(shuffled[:3]) == [1.0, 2.0, 3.0] and np.isnan(shuffled[3])
    assert sorted(shuffled[4:]) == [4.0, 5.0]
    bars = _bars(days=300, names=8)
    rows = ranker.month_start_rows(bars.dates)
    panel = ranker.build_panel(
        bars,
        np.ones(bars.opens.shape, bool),
        {**ranker.price_features(bars), **_fundamentals(bars)},
        rows,
    )
    ic = ranker.rank_ic_by_year(panel.target, panel)
    assert ic["all"] == pytest.approx(1.0)


def test_gbm_walk_forward_predicts_only_test_rows():
    pytest.importorskip("lightgbm")
    bars = _bars(days=760, names=12)
    rows = ranker.month_start_rows(bars.dates)
    panel = ranker.build_panel(
        bars,
        np.ones(bars.opens.shape, bool),
        {**ranker.price_features(bars), **_fundamentals(bars)},
        rows,
    )
    splits = ranker.walk_forward_splits(panel, sprint_ranker.first_rows(bars.dates), years=(2018,))
    preds, gains = ranker.gbm_walk_forward(panel, splits, panel.target, seeds=(1,), threads=1)
    assert np.isfinite(preds[panel.years == 2018]).all()
    assert np.isnan(preds[panel.years != 2018]).all()
    assert gains["2018"].shape == (2 * len(ranker.FEATURES),)


def test_plan_has_five_trials_and_flags_controls():
    plan = sprint_ranker.variant_plan()
    trials = [name for name, config in plan if not config.get("control")]
    assert trials == ["gbm-top10", "gbm-top25", "mlp-top10", "mlp-top25", "ensemble-top25"]
    assert len(trials) == sprint_ranker.EXPECTED
    assert all(c["method"] == "ranker" for _, c in plan)
    assert "control-features-shuffled-gbm-top25" in dict(plan)
    assert len({name for name, _ in plan}) == len(plan)
    args = sprint_ranker.build_parser().parse_args(["summarize"])
    assert args.record is None and args.expected == 5


def _split_panel():
    bars = _bars(days=760)
    eligible = np.ones(bars.opens.shape, bool)
    rows = ranker.month_start_rows(bars.dates)
    matrices = {**ranker.price_features(bars), **_fundamentals(bars)}
    return ranker.build_panel(bars, eligible, matrices, rows), sprint_ranker.first_rows(bars.dates)


def test_walk_forward_default_embargo_keeps_the_old_splits():
    panel, first = _split_panel()
    old = ranker.walk_forward_splits(panel, first, years=(2017, 2018))
    new = ranker.walk_forward_splits(panel, first, years=(2017, 2018), embargo_sessions=21)
    for (y1, tr1, te1), (y2, tr2, te2) in zip(old, new, strict=True):
        assert y1 == y2 and np.array_equal(tr1, tr2) and np.array_equal(te1, te2)


def test_walk_forward_longer_embargo_drops_more_rows_and_checks_the_horizon():
    panel, first = _split_panel()
    ((year, train, _),) = ranker.walk_forward_splits(
        panel, first, years=(2018,), embargo_sessions=63
    )
    assert (panel.rows[train] + 63 < first[year]).all()
    with pytest.raises(ValueError, match="label horizon"):
        ranker.walk_forward_splits(panel, first, years=(2018,), horizon=63, embargo_sessions=21)
    # The default embargo never checks, so existing calls with longer horizons still run.
    assert ranker.walk_forward_splits(panel, first, years=(2018,), horizon=63)
