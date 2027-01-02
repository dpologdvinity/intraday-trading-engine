"""Synthetic checks of the family-L1 ranker (hft/ml/ranker_ext.py, scripts/ml_ranker_extended.py).

Covers: walk-forward boundaries that never let a training target reach the test year,
the tradable-pool and member filters of the panel and the picks, target alignment with the
point-in-time holding, the within-date shuffled null, feature lags, parity of the factor
matrices with family J's accruals matrix, labels, the MLP input scaling and split, and
small end-to-end fits of both models.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.signals import Bars
from hft.ml import ranker_ext as rx
from hft.ml.fundamentals import FiscalYear

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load("ml_ranker_extended")
family_j = _load("accruals_extended")


def _bars(start: str = "2009-01-02", end: str = "2015-01-01", names: int = 12, seed: int = 0):
    """Random-walk business-day bars; symbol S0 has no bar on the first 300 rows."""
    rng = np.random.default_rng(seed)
    dates = np.arange(start, end, dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)].astype(str)
    closes = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(dates), names)), axis=0))
    opens = closes * np.exp(rng.normal(0, 0.005, closes.shape))
    highs = np.maximum(opens, closes) * 1.01
    lows = np.minimum(opens, closes) * 0.99
    volumes = rng.integers(1_000, 10_000, closes.shape).astype(float)
    for a in (opens, highs, lows, closes, volumes):
        a[:300, 0] = np.nan
    symbols = tuple(f"S{i}" for i in range(names))
    return Bars(dates, opens, highs, lows, closes, volumes, symbols, None)


def _mask(bars: Bars) -> np.ndarray:
    """Members: every name with a bar except S1 (never a member) and S2 before 2012."""
    mask = np.isfinite(bars.opens).copy()
    mask[:, 1] = False
    mask[np.asarray(bars.dates) < "2012-01-01", 2] = False
    return mask


def _panel(bars: Bars, mask: np.ndarray) -> tuple[rx.Panel, dict[int, int]]:
    rng = np.random.default_rng(3)
    matrices = {f: rng.normal(size=bars.opens.shape) for f in rx.FEATURES}
    spreads = np.full(len(bars.symbols), 5.0)
    excess = {h: rx.excess_returns(bars, spreads, mask, h) for h in rx.HOLDS}
    firsts = rx.first_rows(bars.dates)
    panel = rx.build_panel(
        bars, mask, matrices, excess, first_train=firsts[2010], first_score=firsts[2013]
    )
    return panel, firsts


# walk-forward -----------------------------------------------------------------------------


@pytest.mark.parametrize("hold", rx.HOLDS)
def test_walk_forward_never_trains_on_a_target_realised_in_the_test_year(hold):
    bars = _bars()
    mask = _mask(bars)
    panel, firsts = _panel(bars, mask)
    splits = rx.walk_forward_splits(panel, firsts, hold, years=(2013, 2014))
    assert [y for y, _, _ in splits] == [2013, 2014]
    for year, train, test in splits:
        assert train.size and test.size
        # every training exit lies strictly before the first session of the test year
        assert (panel.rows[train] + hold < firsts[year]).all()
        assert (panel.years[train] < year).all() and (panel.years[train] >= 2010).all()
        assert panel.member[train].all()
        assert np.isfinite(panel.excess[hold][train]).all()
        # the last `hold` sessions before the year are embargoed, earlier ones kept
        assert panel.rows[train].max() == firsts[year] - hold - 1
        np.testing.assert_array_equal(test, np.flatnonzero(panel.years == year))


def test_walk_forward_requires_three_training_years():
    bars = _bars()
    panel, firsts = _panel(bars, _mask(bars))
    with pytest.raises(ValueError, match="fewer than 3 training years"):
        rx.walk_forward_splits(panel, firsts, 63, years=(2012,))


def test_mlp_split_embargoes_the_fit_rows_before_the_validation_year():
    bars = _bars()
    panel, firsts = _panel(bars, _mask(bars))
    ((year, train, _),) = rx.walk_forward_splits(panel, firsts, 63, years=(2014,))
    fit, val = rx.mlp_split(panel, train, year, firsts, 63)
    assert (panel.years[val] == 2013).all() and val.size
    assert (panel.rows[fit] + 63 < firsts[2013]).all()
    assert not set(fit.tolist()) & set(val.tolist())


# panel and pool ---------------------------------------------------------------------------


def test_panel_keeps_member_training_rows_and_every_tradable_scored_cell():
    bars = _bars()
    mask = _mask(bars)
    panel, firsts = _panel(bars, mask)
    tradable = np.isfinite(bars.opens)
    assert tradable[panel.rows, panel.cols].all()  # no cell without a bar
    early = panel.rows < firsts[2013]
    assert panel.member[early].all()  # 2010-2012: training rows only
    assert (panel.rows >= firsts[2010]).all()
    # 2013 on: every tradable cell, members or not (S1 is never a member)
    late = np.zeros_like(tradable)
    late[firsts[2013] :] = tradable[firsts[2013] :]
    assert late.sum() == (~early).sum()
    assert ((panel.cols == 1) & ~early).any() and not ((panel.cols == 1) & early).any()
    np.testing.assert_array_equal(panel.member, mask[panel.rows, panel.cols])
    assert (np.diff(panel.rows) >= 0).all()


def test_pit_picks_rank_the_tradable_pool_then_apply_the_mask():
    score = np.array([[5.0, 4.0, 3.0, np.nan, 1.0], [1.0, 1.0, 1.0, 1.0, np.nan]])
    mask = np.array([[True, False, True, True, True], [True, True, True, True, True]])
    picks = rx.pit_picks(score, mask, top=2)
    # row 0: the pool's top 2 are columns 0 and 1; column 1 is not a member
    np.testing.assert_array_equal(picks[0], [True, False, False, False, False])
    # row 1: ties go to the lower columns; the missing score is never picked
    np.testing.assert_array_equal(picks[1], [True, True, False, False, False])


def test_pool_percentile_ranks_only_tradable_names():
    values = np.array([[3.0, 1.0, 2.0, 9.0, 5.0, 4.0]])
    pool = np.array([[True, True, True, False, True, True]])
    pct = rx.pool_percentile(values, pool)
    assert np.isnan(pct[0, 3])
    np.testing.assert_allclose(pct[0, [1, 2, 0, 5, 4]], [0.0, 0.25, 0.5, 0.75, 1.0])
    assert np.isnan(rx.pool_percentile(values[:, :4], pool[:, :4])).all()  # < 5 names


# targets ----------------------------------------------------------------------------------


@pytest.mark.parametrize("hold", rx.HOLDS)
def test_excess_return_is_the_open_to_open_return_minus_the_pit_holding(hold):
    bars = _bars()
    mask = _mask(bars)
    spreads = np.full(len(bars.symbols), 5.0)
    excess = rx.excess_returns(bars, spreads, mask, hold)
    d = 400
    gross = bars.opens[d + hold] / bars.opens[d] - 1
    valid = np.isfinite(gross) & mask[d]
    np.testing.assert_allclose(excess[d], gross - gross[valid].mean())
    assert np.isnan(excess[-hold:]).all()  # exits past the data
    assert np.isnan(excess[:300, 0]).all()  # no bar on entry


# features ---------------------------------------------------------------------------------


def test_price_features_read_only_rows_before_the_decision():
    bars = _bars()
    d = 700
    rng = np.random.default_rng(1)
    later = np.arange(len(bars.dates))[:, None] >= d
    changed = Bars(
        bars.dates,
        *(np.where(later, a * rng.uniform(0.5, 1.5, a.shape), a) for a in bars[1:6]),
        bars.symbols,
        None,
    )
    base, moved = rx.price_features(bars), rx.price_features(changed)
    for name in base:
        np.testing.assert_array_equal(base[name][: d + 1], moved[name][: d + 1], err_msg=name)
        assert not np.allclose(base[name][d + 30], moved[name][d + 30], equal_nan=True), name


def test_price_feature_definitions():
    bars = _bars()
    f = rx.price_features(bars)
    c, d = bars.closes, 500
    np.testing.assert_allclose(f["ret_21"][d], c[d - 1] / c[d - 22] - 1)
    np.testing.assert_allclose(f["ret_126"][d], c[d - 1] / c[d - 127] - 1)
    np.testing.assert_allclose(f["ret_21_skip5"][d], c[d - 6] / c[d - 27] - 1)
    ratio = bars.lows[d - 21 : d].min(axis=0) / bars.highs[d - 21 : d].max(axis=0)
    np.testing.assert_allclose(f["low_max_21"][d], ratio)
    returns = c[d - 63 : d] / c[d - 64 : d - 1] - 1
    np.testing.assert_allclose(f["vol_63"][d], returns.std(axis=0, ddof=1))
    dollar = (c[d - 63 : d] * bars.volumes[d - 63 : d]).mean(axis=0)
    np.testing.assert_allclose(f["dollar_volume_63"][d], dollar)


def test_factor_matrix_by_cik_matches_family_j_accruals():
    dates = np.array(["2011-03-01", "2011-03-02", "2011-03-03", "2012-03-05", "2012-03-06"])
    table = {
        100: [
            FiscalYear(
                "2010-12-31",
                "2011-02-25",
                "a1",
                {
                    "assets": 10.0,
                    "cfo": 1.0,
                    "net_income": 2.0,
                    "revenue": 8.0,
                    "cogs": 5.0,
                    "gross_profit": float("nan"),
                },
                8.0,
            )
        ],
        200: [
            FiscalYear(
                "2011-12-31",
                "2012-02-20",
                "b1",
                {
                    "assets": 20.0,
                    "cfo": 5.0,
                    "net_income": 1.0,
                    "revenue": float("nan"),
                    "cogs": float("nan"),
                    "gross_profit": 4.0,
                },
                25.0,
            )
        ],
    }
    year_cik = {"A": {"2011": 100, "2012": 200}, "B": {"2011": None, "2012": 100}}
    symbols = ("A", "B", "C")
    acc = rx.factor_matrix_by_cik(table, year_cik, symbols, dates, "accruals")
    reference = family_j.accruals_matrix(table, year_cik, symbols, dates)
    np.testing.assert_array_equal(acc, reference)
    # usable from the second session after filing; one CIK per (symbol, year)
    assert np.isnan(acc[0, 0]) and acc[1, 0] == pytest.approx(0.1)
    assert np.isnan(acc[3, 0]) and acc[4, 0] == pytest.approx(-0.2)
    assert np.isnan(acc[:3, 1]).all() and acc[3, 1] == pytest.approx(0.1)
    assert np.isnan(acc[:, 2]).all()
    gp = rx.factor_matrix_by_cik(table, year_cik, symbols, dates, "gp_a")
    assert gp[1, 0] == pytest.approx(0.3) and gp[4, 0] == pytest.approx(0.2)
    growth = rx.factor_matrix_by_cik(table, year_cik, symbols, dates, "asset_growth")
    assert growth[4, 0] == pytest.approx(20 / 25 - 1)
    roa = rx.factor_matrix_by_cik(table, year_cik, symbols, dates, "roa")
    assert roa[1, 0] == pytest.approx(0.2)


# labels and the null ----------------------------------------------------------------------


def test_quantile_grades_and_rank_targets_per_date():
    rows = np.repeat([0, 1], 10)
    values = np.r_[np.arange(10.0), np.arange(10.0)[::-1]]
    values[3] = np.nan
    grades = rx.quantile_grades(values, rows)
    assert grades[3] == -1
    assert set(grades[10:].tolist()) == {0, 1, 2, 3, 4}
    assert np.bincount(grades[10:]).tolist() == [2, 2, 2, 2, 2]
    assert grades[10] == 4 and grades[19] == 0  # largest value, top grade
    target = rx.rank_targets(values, rows)
    assert np.isnan(target[3])
    np.testing.assert_allclose(np.nanmean(target[10:]), 0.0, atol=1e-12)
    assert target[10] == pytest.approx(0.45)


def test_shuffle_within_dates_permutes_each_date_and_keeps_missing_rows():
    rows = np.repeat(np.arange(50), 20)
    values = np.random.default_rng(0).normal(size=rows.size)
    values[::7] = np.nan
    shuffled = rx.shuffle_within_dates(values, rows, seed=0)
    np.testing.assert_array_equal(np.isnan(shuffled), np.isnan(values))
    for g in rx.date_groups(rows):
        np.testing.assert_allclose(np.sort(values[g]), np.sort(shuffled[g]))
    assert not np.allclose(values, shuffled, equal_nan=True)
    np.testing.assert_array_equal(shuffled, rx.shuffle_within_dates(values, rows, seed=0))


def test_date_groups_reject_unsorted_rows():
    assert [(g.start, g.stop) for g in rx.date_groups(np.array([0, 0, 2, 5, 5]))] == [
        (0, 2),
        (2, 3),
        (3, 5),
    ]
    with pytest.raises(ValueError, match="non-decreasing"):
        rx.date_groups(np.array([1, 0]))


# mlp inputs -------------------------------------------------------------------------------


def test_scaler_uses_training_statistics_and_adds_missing_indicators():
    train = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan], [100.0, np.nan]])
    scaler = rx.fit_scaler(train)
    low, high = np.percentile([1.0, 2.0, 3.0, 100.0], rx.WINSOR)
    assert scaler.low[0] == pytest.approx(low) and scaler.high[0] == pytest.approx(high)
    out = rx.transform(scaler, np.array([[np.nan, 5.0], [1e9, np.nan]]))
    assert out.shape == (2, 4) and out.dtype == np.float32
    median = np.median(np.clip([1.0, 2.0, 3.0, 100.0], low, high))
    np.testing.assert_allclose(out[0, 0], (median - scaler.mean[0]) / scaler.std[0], rtol=1e-6)
    np.testing.assert_allclose(out[1, 0], (high - scaler.mean[0]) / scaler.std[0], rtol=1e-6)
    np.testing.assert_array_equal(out[:, 2:], [[1.0, 0.0], [0.0, 1.0]])
    assert out[0, 1] == 0.0  # an all-missing training column maps to 0


# small end-to-end fits --------------------------------------------------------------------


def _signal_panel(seed: int = 0, end: str = "2014-01-01") -> tuple[rx.Panel, dict[int, int]]:
    """A panel whose hold-1 target is driven by feature 0 (ranks should be learnable)."""
    rng = np.random.default_rng(seed)
    dates = np.arange("2010-01-04", end, dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][::2].astype(str)  # about 126 dates a year
    names = 60
    rows = np.repeat(np.arange(len(dates)), names)
    cols = np.tile(np.arange(names), len(dates))
    x = rng.normal(size=(rows.size, len(rx.FEATURES))).astype(np.float32)
    x[rng.random(x.shape) < 0.1] = np.nan
    signal = np.nan_to_num(x[:, 0].astype(float))
    target = signal + rng.normal(0, 0.5, rows.size)
    panel = rx.Panel(rows, cols, dates[rows], x, np.ones(rows.size, bool), {1: target})
    firsts = rx.first_rows(dates)
    return panel, firsts


def test_gbm_walk_forward_learns_a_ranking_signal():
    panel, firsts = _signal_panel()
    splits = rx.walk_forward_splits(panel, firsts, 1, years=(2013,))
    preds, gains = rx.gbm_walk_forward(panel, splits, panel.excess[1], threads=2)
    test = splits[0][2]
    assert np.isfinite(preds[test]).all() and np.isnan(np.delete(preds, test)).all()
    ic = rx.rank_ic_by_year(preds, panel.excess[1], panel.rows, panel.dates, panel.member)
    assert ic["2013"] > 0.5
    assert int(np.argmax(gains["2013"])) == 0


def test_mlp_walk_forward_learns_a_ranking_signal():
    pytest.importorskip("torch")
    panel, firsts = _signal_panel(1)
    splits = rx.walk_forward_splits(panel, firsts, 1, years=(2013,))
    preds, logs = rx.mlp_walk_forward(panel, splits, panel.excess[1], firsts, 1, seeds=(1,))
    test = splits[0][2]
    assert np.isfinite(preds[test]).all()
    ic = rx.rank_ic_by_year(preds, panel.excess[1], panel.rows, panel.dates, panel.member)
    assert ic["2013"] > 0.5
    assert logs["2013"][0]["fit_rows"] > 0 and logs["2013"][0]["val_rows"] > 0


def test_rank_ic_by_year_skips_thin_dates():
    rows = np.repeat([0, 1], 4)
    dates = np.repeat(["2013-01-02", "2014-01-02"], 4)
    scores = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0, np.nan, np.nan])
    target = np.array([1.0, 2.0, 3.0, 4.0, 2.0, 1.0, 0.0, 0.0])
    ic = rx.rank_ic_by_year(scores, target, rows, dates, np.ones(8, bool))
    assert ic == {"2013": pytest.approx(1.0), "all": pytest.approx(1.0)}


def test_panel_counts_report_coverage_and_walk_forward_sizes():
    bars = _bars()
    mask = _mask(bars)
    panel, firsts = _panel(bars, mask)
    splits = {h: rx.walk_forward_splits(panel, firsts, h, years=(2013, 2014)) for h in rx.HOLDS}
    counts = rx.panel_counts(panel, splits, bars.dates)
    assert counts["rows"] == len(panel.rows)
    assert counts["member_rows"] == int(panel.member.sum())
    y2013 = counts["per_year"]["2013"]
    assert y2013["names_max"] == 12 and y2013["members_max"] == 11  # S1 is never a member
    assert counts["per_year"]["2010"]["names_max"] == 10  # members only (no S1, S2)
    assert set(y2013["missing_share"]) == set(rx.FEATURES)
    wf = counts["walk_forward"]["63"]["2013"]
    assert wf["first_train_date"] == str(bars.dates[firsts[2010]])
    assert wf["last_train_exit"] < str(bars.dates[firsts[2013]])
    assert wf["first_test_date"] == str(bars.dates[firsts[2013]])
    assert wf["test_rows"] == int((panel.years == 2013).sum())


# script ------------------------------------------------------------------------------------


def test_variant_plan_holds_four_trials_and_unique_controls():
    plan = script.variant_plan()
    trials = [n for n, c in plan if not c.get("control")]
    assert trials == [
        "l1-gbm-top25-h63",
        "l1-gbm-top25-h21",
        "l1-mlp-top25-h63",
        "l1-ensemble-top25-h63",
    ]
    ids = {script.variant_id(c) for _, c in plan}
    assert len(ids) == len(plan)
    assert all(c["method"] == script.METHOD and c["pool"] == "tradable" for _, c in plan)
    holds = {n: c["hold"] for n, c in plan}
    assert holds["l1-gbm-top25-h21"] == 21 and holds["control-accruals-a1-top25-h21"] == 21


def test_panel_roundtrip(tmp_path):
    bars = _bars()
    panel, _ = _panel(bars, _mask(bars))
    script.write_panel(tmp_path / "panel.npz", panel)
    back = script.read_panel(tmp_path / "panel.npz")
    for a, b in zip(panel[:5], back[:5], strict=True):
        np.testing.assert_array_equal(a, b)
    for h in rx.HOLDS:
        np.testing.assert_array_equal(panel.excess[h], back.excess[h])


def test_mlp_parts_merge_to_the_single_process_walk_forward():
    """`train-mlp --years` parts joined by `merge-mlp` equal one full walk-forward."""
    pytest.importorskip("torch")
    panel, firsts = _signal_panel(2, end="2015-01-01")
    years = (2013, 2014)
    target = panel.excess[1]
    full, full_logs = rx.mlp_walk_forward(
        panel, rx.walk_forward_splits(panel, firsts, 1, years=years), target, firsts, 1, seeds=(1,)
    )
    parts = []
    for year in years:
        split = rx.walk_forward_splits(panel, firsts, 1, years=(year,))
        preds, logs = rx.mlp_walk_forward(panel, split, target, firsts, 1, seeds=(1,))
        meta = {"device": "cpu", "threads": 1, "panel_sha256": "abc"}
        parts.append((preds, meta | {"years": [year], "logs": logs, "seconds": 1.0, "hold": 1}))
    required = np.isin(panel.years, years)
    merged, report = script.merge_mlp_parts(parts[::-1], years, sha256="abc", required=required)
    np.testing.assert_array_equal(merged, full)
    assert report["years"] == [2013, 2014] and list(report["logs"]) == ["2013", "2014"]
    assert report["logs"] == full_logs and report["parts"] == [[2014, 2014], [2013, 2013]]


def test_mlp_merge_rejects_missing_or_overlapping_parts():
    one = np.array([1.0, np.nan, np.nan])
    two = np.array([np.nan, 2.0, np.nan])
    report = {"logs": {}, "seconds": 1.0, "device": "cpu", "threads": 1, "panel_sha256": "abc"}
    with pytest.raises(ValueError, match="cover years"):
        script.merge_mlp_parts([(one, report | {"years": [2013]})], (2013, 2014))
    with pytest.raises(ValueError, match="cover years"):
        script.merge_mlp_parts(
            [(one, report | {"years": [2013]}), (two, report | {"years": [2013, 2014]})],
            (2013, 2014),
        )
    with pytest.raises(ValueError, match="same rows"):
        script.merge_mlp_parts(
            [(one, report | {"years": [2013]}), (one, report | {"years": [2014]})], (2013, 2014)
        )
    merged, _ = script.merge_mlp_parts(
        [(one, report | {"years": [2013]}), (two, report | {"years": [2014]})], (2013, 2014)
    )
    np.testing.assert_array_equal(merged, [1.0, 2.0, np.nan])


def test_mlp_merge_rejects_mixed_threads_other_panels_and_missing_rows():
    one = np.array([1.0, np.nan, np.nan])
    two = np.array([np.nan, 2.0, np.nan])
    meta = {"logs": {}, "seconds": 1.0, "device": "cpu", "threads": 1, "panel_sha256": "abc"}
    a = (one, meta | {"years": [2013]})
    b = (two, meta | {"years": [2014]})
    with pytest.raises(ValueError, match="differ in threads"):
        script.merge_mlp_parts([a, (two, b[1] | {"threads": 2})], (2013, 2014))
    with pytest.raises(ValueError, match="differ in panel_sha256"):
        script.merge_mlp_parts([a, (two, b[1] | {"panel_sha256": "def"})], (2013, 2014))
    with pytest.raises(ValueError, match="different panel"):
        script.merge_mlp_parts([a, b], (2013, 2014), sha256="def")
    with pytest.raises(ValueError, match="miss 1 required rows"):
        script.merge_mlp_parts([a, b], (2013, 2014), required=np.array([True, True, True]))
    merged, _ = script.merge_mlp_parts(
        [a, b], (2013, 2014), sha256="abc", required=np.array([True, True, False])
    )
    np.testing.assert_array_equal(merged, [1.0, 2.0, np.nan])


def test_panel_sha256_reads_the_file(tmp_path):
    path = tmp_path / "panel.npz"
    path.write_bytes(b"abc")
    assert script.panel_sha256(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


@pytest.mark.parametrize("hold", rx.HOLDS)
def test_walk_forward_default_embargo_is_the_registered_purge(hold):
    bars = _bars()
    panel, firsts = _panel(bars, _mask(bars))
    old = rx.walk_forward_splits(panel, firsts, hold, years=(2013, 2014))
    same = rx.walk_forward_splits(
        panel, firsts, hold, years=(2013, 2014), embargo_sessions=hold, label_horizon=hold
    )
    for (y1, tr1, te1), (y2, tr2, te2) in zip(old, same, strict=True):
        assert y1 == y2 and np.array_equal(tr1, tr2) and np.array_equal(te1, te2)


def test_walk_forward_longer_embargo_and_short_embargo_refused():
    bars = _bars()
    panel, firsts = _panel(bars, _mask(bars))
    ((year, train, _),) = rx.walk_forward_splits(
        panel, firsts, 21, years=(2014,), embargo_sessions=63
    )
    assert panel.rows[train].max() == firsts[year] - 63 - 1
    with pytest.raises(ValueError, match="label horizon"):
        rx.walk_forward_splits(panel, firsts, 63, years=(2014,), embargo_sessions=21)
    with pytest.raises(ValueError, match="label horizon"):
        rx.walk_forward_splits(panel, firsts, 21, years=(2014,), label_horizon=63)
