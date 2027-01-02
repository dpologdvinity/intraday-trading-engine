"""Meta-labelled momentum (wave 2 method A) on synthetic bars and a synthetic frame."""

import json

import numpy as np
import pytest

from hft.ideas.harness import Bars
from hft.ideas.signals import momentum
from hft.ml import meta_label
from hft.ml.features import DailyFrame
from hft.ml.hold21 import cohort_series, fold_rows, hold21_matrices
from hft.ml.meta_label import (
    GRID,
    PRIMARY,
    MetaSpec,
    decide,
    entry_features,
    rank_auc,
    realised_vol,
    run_meta,
)

NAMES = 14


def _data(days: int = 1300, seed: int = 0):
    rng = np.random.default_rng(seed)
    closes = 40 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (days, NAMES)), axis=0))
    opens = closes * np.exp(rng.normal(0, 0.002, closes.shape))
    cal = np.busday_offset("2016-01-04", np.arange(days), roll="forward")
    dates = np.datetime_as_string(cal, "D")
    symbols = tuple(f"S{i}" for i in range(NAMES))
    bars = Bars(dates, opens, opens, opens, closes, np.ones_like(opens), symbols, None)
    x = rng.normal(size=(days, NAMES, 21)).astype(np.float32)
    frame = DailyFrame(
        cal.astype("datetime64[D]"),
        np.array(symbols),
        x,
        np.zeros((days, NAMES), np.float32),
        np.ones((days, NAMES), bool),
    )
    return bars, frame, np.full(NAMES, 2.0)


@pytest.fixture(autouse=True)
def tiny_trees(monkeypatch):
    monkeypatch.setattr(
        meta_label,
        "LGB_PARAMS",
        {"objective": "binary", "metric": "binary_logloss", "min_data_in_leaf": 5, "num_leaves": 4},
    )


def test_grid_order_and_names():
    assert [s.name for s in GRID] == [
        "meta-ml-tau0.55",
        "meta-ml-tau0.65",
        "meta-ml-sizep",
        "meta-broad-tau0.55",
        "meta-broad-tau0.65",
        "meta-broad-sizep",
    ]
    assert len({s.variant_id for s in GRID}) == 6


def test_entry_features_use_only_primary_entries_and_data_through_d_minus_1():
    bars, frame, spreads = _data()
    picks = momentum(bars, PRIMARY)
    h = hold21_matrices(bars, spreads)
    rows, x, y, days = entry_features(bars, frame, picks, h)
    assert picks[rows[:, 0], rows[:, 1]].all()
    assert len(rows) == int((picks & h.valid).sum())
    assert np.array_equal(y, h.net[rows[:, 0], rows[:, 1]] > 0)
    assert np.allclose(x[:, :21], frame.x[rows[:, 0], rows[:, 1]])
    # changing close d and later must not change row d's features
    d = int(days[len(days) // 2])
    later = Bars(
        bars.dates,
        bars.opens,
        bars.highs,
        bars.lows,
        bars.closes.copy(),
        bars.volumes,
        bars.symbols,
        None,
    )
    later.closes[d:] *= 3.0
    vol_a, vol_b = realised_vol(bars.closes), realised_vol(later.closes)
    assert np.allclose(vol_a[d], vol_b[d], equal_nan=True)
    _, x2, _, days2 = entry_features(later, frame, picks, h)
    assert np.allclose(x[days == d], x2[days2 == d], equal_nan=True)
    gaps = x[:, -1]
    assert gaps.max() <= 252 and gaps.min() >= 1


def test_classifier_trains_on_training_entries_only(monkeypatch, tmp_path):
    bars, frame, spreads = _data()
    seen = []
    real = meta_label._fit_predict

    def spy(x, y, xs, ys, xv, *rest):
        seen.append((len(x), len(xs), len(xv)))
        return real(x, y, xs, ys, xv, *rest)

    monkeypatch.setattr(meta_label, "_fit_predict", spy)
    *_, days = entry_features(bars, frame, momentum(bars, PRIMARY), hold21_matrices(bars, spreads))
    run_meta(GRID[0], bars, frame, spreads, out=tmp_path, years=(2020,), rounds=20)
    train, stop, valid = fold_rows(bars.dates, 2020)
    assert seen == [
        (
            int(np.isin(days, train).sum()),
            int(np.isin(days, stop).sum()),
            int(np.isin(days, valid).sum()),
        )
    ]
    assert train.max() < stop.min() and stop.max() + 21 < valid.min()


def test_filtered_and_control_series_come_from_the_same_entries(tmp_path):
    bars, frame, spreads = _data()
    s = run_meta(
        MetaSpec("ml", 0.0, False), bars, frame, spreads, out=tmp_path, years=(2020,), rounds=20
    )
    metrics = json.loads((tmp_path / s["variant"] / "fold-2020-metrics.json").read_text())
    assert metrics["taken"] == metrics["entries"] > 0  # tau 0 takes every entry
    assert metrics["daily_difference"] == pytest.approx(metrics["control_daily_difference"])
    h = hold21_matrices(bars, spreads)
    valid = fold_rows(bars.dates, 2020)[2]
    control = cohort_series(h.net, momentum(bars, PRIMARY) & h.valid)[valid]
    assert np.allclose(np.load(tmp_path / s["variant"] / "oos-daily.npy"), control)


def test_size_by_p_weights_sum_to_one_per_day():
    days = np.array([3, 3, 3, 7, 7])
    p = np.array([0.2, 0.5, 0.3, 0.9, 0.1])
    take, w = decide(MetaSpec("ml", None, True), p, days)
    assert take.all()
    assert w[:3].sum() == pytest.approx(1) and w[3:].sum() == pytest.approx(1)
    assert w[1] / w[0] == pytest.approx(2.5)
    take, w = decide(MetaSpec("ml", 0.55, False), p, days)
    assert take.tolist() == [False, False, False, True, False]


def test_rank_auc():
    assert rank_auc(np.array([0, 0, 1, 1], bool), np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert rank_auc(np.array([1, 0], bool), np.array([0.5, 0.5])) == 0.5


def test_run_meta_writes_sleeve_layout_and_control_gain(tmp_path):
    bars, frame, spreads = _data()
    spec = GRID[2]
    s = run_meta(spec, bars, frame, spreads, out=tmp_path, years=(2019, 2020), rounds=20)
    target = tmp_path / spec.variant_id
    for name in (
        "config.json",
        "fold-2019-metrics.json",
        "fold-2020-metrics.json",
        "oos-daily.npy",
        "oos-dates.npy",
        "oos-holding.npy",
        "summary.json",
    ):
        assert (target / name).exists()
    config = json.loads((target / "config.json").read_text())
    assert config["method"] == "meta" and config["primary"].startswith("momentum lookback=126")
    saved = json.loads((target / "summary.json").read_text())
    assert saved["name"] == "meta-ml-sizep" and "control_dsr_gain" in saved
    assert np.isfinite(s["control_dsr_gain"])
    m = json.loads((target / "fold-2019-metrics.json").read_text())
    assert {"control_sharpe", "control_daily_difference", "taken", "entries", "auc"} <= set(m)
    assert len(np.load(target / "oos-dates.npy")) == len(np.load(target / "oos-daily.npy"))


def test_control_gate_blocks_a_pass_without_dsr_gain(tmp_path, monkeypatch):
    bars, frame, spreads = _data()
    real = meta_label.write_variant

    def always_pass(*a, **k):
        summary = real(*a, **k)
        summary["passed"] = True
        return summary

    monkeypatch.setattr(meta_label, "write_variant", always_pass)
    # tau 0 takes every entry, so the filtered series is the control: gain 0
    s = run_meta(
        MetaSpec("ml", 0.0, False),
        bars,
        frame,
        spreads,
        out=tmp_path,
        years=(2020,),
        rounds=20,
        trials=40,
    )
    assert s["control_dsr_gain"] == pytest.approx(0.0, abs=1e-9)
    assert s["control_passed_gate"] is False and s["passed"] is False
    saved = json.loads((tmp_path / s["variant"] / "summary.json").read_text())
    assert saved["passed"] is False and saved["dsr_trials"] == 40


def test_empty_fold_raises_unless_allowed(tmp_path):
    bars, frame, spreads = _data()
    with pytest.raises(ValueError, match="fold 2016"):
        run_meta(GRID[0], bars, frame, spreads, out=tmp_path, years=(2016,), rounds=20)
    logs = []
    run_meta(
        GRID[0],
        bars,
        frame,
        spreads,
        out=tmp_path,
        years=(2016, 2020),
        rounds=20,
        allow_empty=True,
        log=logs.append,
    )
    assert any("2016" in line for line in logs)


def test_cli_guards(tmp_path):
    with pytest.raises(SystemExit):
        meta_label.main(["--universe", "broad", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        meta_label.main(["--universe", "ml", "--variants", "3", "--out", str(tmp_path)])


def test_half_spread_default_is_the_broad_five_bp():
    from hft.ml import meta_label

    assert meta_label.build_parser().parse_args(["--out", "x"]).half_spread_default == 5.0
