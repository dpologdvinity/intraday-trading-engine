"""Cross-sectional ranking (wave 2 method B) on synthetic bars and a synthetic frame."""

import json

import numpy as np
import pytest

from hft.ideas.harness import Bars
from hft.ml import rank_train
from hft.ml.features import DAILY_FEATURES, DailyFrame
from hft.ml.hold21 import HOLD, fold_rows, hold21_matrices
from hft.ml.rank_train import (
    GRID,
    RankSpec,
    build_day_groups,
    fit_predict,
    rank_features,
    run_rank,
    top_n_picks,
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
    x = rng.normal(size=(days, NAMES, len(DAILY_FEATURES))).astype(np.float32)
    x[:, :, DAILY_FEATURES.index("short_history")] = 0.0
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
        rank_train,
        "TREE_PARAMS",
        {**rank_train.TREE_PARAMS, "min_data_in_leaf": 5, "num_leaves": 4},
    )


def test_grid_order_and_names():
    assert [s.name for s in GRID] == [
        f"rank-{u}-{o}-top{n}"
        for u in ("ml", "broad")
        for o in ("lambdarank", "l2")
        for n in (10, 25)
    ]


def test_day_groups_are_contiguous_and_deciles_are_within_day():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 12, 3))
    net = rng.normal(size=(4, 12))
    net[1] += 100.0  # a day shifted far up must still span deciles 0-9 on its own
    valid = np.ones((4, 12), bool)
    valid[2, 3:] = False  # day 2 has 3 rows: dropped
    x_out, y, groups, day_of = build_day_groups(x, net, valid, np.array([0, 1, 2, 3]))
    assert groups == [12, 12, 12]
    assert list(day_of) == [0] * 12 + [1] * 12 + [3] * 12
    assert x_out.shape == (36, 3)
    for g in range(3):
        block = y[g * 12 : (g + 1) * 12]
        assert block.min() == 0 and block.max() == 9
    order = np.argsort(net[1])
    assert list(y[12:24][order]) == sorted(y[12:24])


def test_lambdarank_fit_predicts_and_top_n_picks_respect_valid():
    rng = np.random.default_rng(2)
    days, names = 120, 15
    x = rng.normal(size=(days, names, 2))
    net = x[:, :, 0] + 0.1 * rng.normal(size=(days, names))
    valid = np.ones((days, names), bool)
    tr = build_day_groups(x, net, valid, np.arange(0, 80))
    st = build_day_groups(x, net, valid, np.arange(80, 100))
    xv = x[100:].reshape(-1, 2)
    score = fit_predict("lambdarank", tr, st, xv, seed=0, rounds=30, threads=1)
    assert np.corrcoef(score, x[100:, :, 0].ravel())[0, 1] > 0.5
    scores = np.full((3, 5), np.nan)
    scores[0] = [5, 4, 3, 2, 1]
    scores[1] = [1, 2, 3, 4, 5]
    eligible = np.ones((3, 5), bool)
    eligible[0, 0] = False  # top score but no open: never picked
    picks = top_n_picks(scores, eligible, 2)
    assert list(np.flatnonzero(picks[0])) == [1, 2]
    assert list(np.flatnonzero(picks[1])) == [3, 4]
    assert not picks[2].any()


def test_training_labels_never_overlap_validation_prices():
    cal = np.busday_offset("2016-01-04", np.arange(1800), roll="forward")
    dates = np.datetime_as_string(cal, "D")
    for year in (2019, 2020, 2021, 2022):
        train, stop, valid = fold_rows(dates, year)
        last = max(train.max(), stop.max())
        assert last + HOLD < valid.min()


def test_rank_features_append_raw_short_history():
    bars, frame, _ = _data(days=60)
    k = DAILY_FEATURES.index("short_history")
    frame.x[:, 0, k] = 1.0
    feats = rank_features(bars, frame)
    assert feats.shape == (60, NAMES, len(DAILY_FEATURES) + 1)
    assert np.all(feats[:, 0, -1] == 1.0) and np.all(feats[:, 1:, -1] == 0.0)
    assert np.nanmin(feats[:, :, 0]) == 0.0 and np.nanmax(feats[:, :, 0]) == 1.0


def test_l2_twin_uses_the_same_features_and_folds(tmp_path, monkeypatch):
    bars, frame, spreads = _data()
    seen: list[tuple[str, int, int, float]] = []
    real = rank_train.fit_predict

    def spy(objective, tr, st, xv, **kw):
        seen.append((objective, len(tr[0]), len(xv), float(np.nansum(xv))))
        return real(objective, tr, st, xv, **kw)

    monkeypatch.setattr(rank_train, "fit_predict", spy)
    for objective in ("lambdarank", "l2"):
        run_rank(
            RankSpec("ml", objective, 10),
            bars,
            frame,
            spreads,
            out=tmp_path,
            years=(2019,),
            rounds=10,
            trials=8,
        )
    assert seen[0][0] == "lambdarank" and seen[1][0] == "l2"
    assert seen[0][1:] == seen[1][1:]


def test_run_rank_writes_sleeve_layout(tmp_path):
    bars, frame, spreads = _data()
    spec = RankSpec("ml", "lambdarank", 10)
    s = run_rank(spec, bars, frame, spreads, out=tmp_path, years=(2019, 2020), rounds=20, trials=8)
    target = tmp_path / s["variant"]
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
    assert config["method"] == "rank" and config["objective"] == "lambdarank"
    m = json.loads((target / "fold-2019-metrics.json").read_text())
    assert {"ndcg10", "rows_train", "rows_scored", "rows_eligible", "picks", "days_valid"} <= set(m)
    assert 0.0 <= m["ndcg10"] <= 1.0
    assert len(np.load(target / "oos-dates.npy")) == len(np.load(target / "oos-daily.npy"))


def test_label_is_hold21_net():
    bars, _, spreads = _data(days=60)
    h = hold21_matrices(bars, spreads)
    x = np.zeros((60, NAMES, 1))
    _, y, _, _ = build_day_groups(x, h.net, h.valid, np.arange(60), relevance=False)
    assert np.allclose(y, h.net[h.valid] * 1e4)


def test_both_objectives_share_the_tree_settings(monkeypatch):
    from hft.ml import models

    seen = []
    real = models.train_ranker

    def spy(*args, params, **kw):
        seen.append(params)
        return real(*args, params=params, **kw)

    monkeypatch.setattr(models, "train_ranker", spy)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 12, 2))
    net = rng.normal(size=(60, 12))
    valid = np.ones((60, 12), bool)
    for objective in ("lambdarank", "l2"):
        rel = objective == "lambdarank"
        tr = build_day_groups(x, net, valid, np.arange(40), relevance=rel)
        st = build_day_groups(x, net, valid, np.arange(40, 50), relevance=rel)
        fit_predict(objective, tr, st, x[50:].reshape(-1, 2), seed=0, rounds=5, threads=1)
    drop = {"objective", "metric", "eval_at", "label_gain"}
    a, b = ({k: v for k, v in p.items() if k not in drop} for p in seen)
    assert a == b and a["feature_fraction"] == 0.8 and a["lambda_l2"] == 1.0
    assert seen[0]["objective"] == "lambdarank" and seen[1]["objective"] == "regression"


def test_half_spread_default_is_the_broad_five_bp():
    args = rank_train.build_parser().parse_args(["--out", "x"])
    assert args.half_spread_default == 5.0
