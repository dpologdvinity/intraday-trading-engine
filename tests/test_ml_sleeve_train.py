"""Tests for hft.ml.sleeve_train: cost-aware selection, sleeve returns and the
walk-forward trainer's artifacts, fold isolation and holdout guard.

Everything is synthetic: business-day bars for 2016-2022 with a planted intraday signal
in feature 0, so a tiny LightGBM (4 leaves, 20 rounds) learns something in well under a
second per fold. No `data/ml` is needed.
"""

import hashlib
import json

import numpy as np
import pytest

from hft.ideas.signals import Bars
from hft.ml.features import DAILY_FEATURES, DailyFrame
from hft.ml.labels import SleeveHorizon, decision_cost
from hft.ml.sleeve_train import (
    SleeveSpec,
    run_sleeve,
    select,
    sleeve_daily_returns,
    variant_id,
)

SYMBOLS = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
TINY = {"num_leaves": 4, "min_data_in_leaf": 5}
ROUNDS = 20


def _synthetic(first="2016-01-01", last="2022-12-31", seed=0):
    """Bars and a matching DailyFrame; intraday gross return = 1% * x[..., 0] + noise."""
    rng = np.random.default_rng(seed)
    days = np.arange(np.datetime64(first), np.datetime64(last) + np.timedelta64(1, "D"))
    days = days[np.is_busday(days)]
    n, s = len(days), len(SYMBOLS)
    x = rng.standard_normal((n, s, len(DAILY_FEATURES))).astype(np.float32)
    gross = 0.01 * x[..., 0] + 0.002 * rng.standard_normal((n, s))
    opens = np.full((n, s), 100.0)
    closes = opens * (1.0 + gross)
    valid = rng.random((n, s)) > 0.05
    bars = Bars(
        dates=days.astype(str),
        opens=opens,
        highs=np.maximum(opens, closes),
        lows=np.minimum(opens, closes),
        closes=closes,
        volumes=np.full((n, s), 1e6),
        symbols=SYMBOLS,
    )
    label = np.log(closes / opens).astype(np.float32)  # gross log return; must be ignored
    frame = DailyFrame(days, np.array(SYMBOLS), x, label, valid)
    return bars, frame


def _spec(**kwargs):
    base = {"name": "test", "horizon": SleeveHorizon.INTRADAY, "params": TINY}
    return SleeveSpec(**{**base, **kwargs})


HALF_SPREADS = np.full(len(SYMBOLS), 1.0)  # bp


def test_select_requires_margin_and_respects_top():
    pred = np.array([[0.010, 0.002, 0.004, np.nan], [0.001, 0.001, 0.001, 0.001]])
    cost = np.full(pred.shape, 0.002)
    chosen = select(pred, cost, _spec())
    assert chosen.dtype == bool and chosen.shape == pred.shape
    assert chosen.tolist() == [[True, True, True, False], [False, False, False, False]]
    # a larger margin drops the borderline name; NaN cost never selects
    wide = select(pred, cost, _spec(margin_multiple=1.5))
    assert wide.tolist()[0] == [True, False, True, False]
    nan_cost = cost.copy()
    nan_cost[0, 0] = np.nan
    assert not select(pred, nan_cost, _spec())[0, 0]
    # top keeps the largest predictions among the selected names only
    top = select(pred, cost, _spec(top=2))
    assert top.tolist() == [[True, False, True, False], [False, False, False, False]]
    assert select(pred, cost, _spec(top=10)).tolist() == chosen.tolist()


def test_sleeve_daily_returns_zero_when_nothing_selected():
    net = np.array([[0.01, -0.02, 0.03], [0.04, np.nan, 0.02], [0.05, 0.05, 0.05]])
    valid = np.array([[True, True, True], [True, True, True], [True, True, False]])
    nothing = np.zeros(net.shape, dtype=bool)
    out = sleeve_daily_returns(nothing, net, valid)
    assert out.shape == (3,) and (out == 0.0).all()
    chosen = np.array([[True, True, False], [False, True, False], [False, False, True]])
    out = sleeve_daily_returns(chosen, net, valid)
    # row 0: mean of two; row 1: only a NaN net -> 0; row 2: only an invalid name -> 0
    np.testing.assert_allclose(out, [-0.005, 0.0, 0.0])
    # every prediction below the margin -> no trades and exactly zero returns
    pred = np.full(net.shape, -1.0)
    chosen = select(pred, np.full(net.shape, 0.001), _spec())
    assert not chosen.any()
    assert (sleeve_daily_returns(chosen, net, valid) == 0.0).all()


def test_variant_id_is_stable_and_spec_sensitive():
    a, b = _spec(), _spec()
    assert variant_id(a) == variant_id(b) and len(variant_id(a)) == 12
    assert variant_id(_spec(top=3)) != variant_id(a)
    assert variant_id(_spec(horizon=SleeveHorizon.OVERNIGHT)) != variant_id(a)


def test_run_sleeve_writes_fold_weights_and_oos_series(tmp_path):
    bars, frame = _synthetic()
    spec = _spec()
    summary = run_sleeve(
        spec, bars, frame, HALF_SPREADS, out=tmp_path, threads=1, trials=5, rounds=ROUNDS
    )
    folder = tmp_path / variant_id(spec)
    assert summary["variant"] == variant_id(spec)
    for key in (
        "folds",
        "mean_daily_difference",
        "mean_sharpe",
        "deflated_sharpe",
        "trades",
        "days_with_trades",
        "passed",
        "weights",
        "oos_sha256",
    ):
        assert key in summary
    assert sorted(summary["folds"]) == ["2019", "2020", "2021", "2022"]
    for year in (2019, 2020, 2021, 2022):
        weights = folder / f"fold-{year}.txt"
        assert weights.is_file()
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        assert summary["weights"][weights.name] == digest
        metrics = json.loads((folder / f"fold-{year}-metrics.json").read_text())
        assert {"total", "trades"} <= set(metrics["at_3x"])
        assert metrics == summary["folds"][str(year)]
    config = json.loads((folder / "config.json").read_text())
    assert config["horizon"] == "intraday" and config["variant"] == variant_id(spec)
    assert json.loads((folder / "summary.json").read_text()) == summary

    oos = np.load(folder / "oos-daily.npy")
    oos_dates = np.load(folder / "oos-dates.npy")
    expected = bars.dates[(bars.dates >= "2019-01-01") & (bars.dates <= "2022-12-31")]
    assert oos.shape == expected.shape and oos_dates.tolist() == expected.tolist()
    assert (np.diff(oos_dates.astype("datetime64[D]")).astype(int) > 0).all()
    assert (
        summary["oos_sha256"] == hashlib.sha256((folder / "oos-daily.npy").read_bytes()).hexdigest()
    )
    # the planted signal is learnable: the sleeve trades and beats equal-weight holding
    assert summary["trades"] > 0 and summary["days_with_trades"] > 0
    assert summary["mean_daily_difference"] > 0
    assert summary["passed"] == bool(
        summary["mean_daily_difference"] > 0
        and all(f["at_3x"]["total"] > 0 for f in summary["folds"].values())
        and summary["deflated_sharpe"] > 0.5
    )
    # 3x costs can only remove trades
    for fold in summary["folds"].values():
        assert fold["at_3x"]["trades"] <= fold["trades"]


def test_run_sleeve_is_deterministic(tmp_path):
    bars, frame = _synthetic()
    spec = _spec()
    one = run_sleeve(
        spec, bars, frame, HALF_SPREADS, out=tmp_path / "a", threads=1, trials=5, rounds=ROUNDS
    )
    two = run_sleeve(
        spec, bars, frame, HALF_SPREADS, out=tmp_path / "b", threads=1, trials=5, rounds=ROUNDS
    )
    assert one == two


def test_run_sleeve_never_fits_on_validation_year(tmp_path):
    bars, frame = _synthetic()
    spec = _spec()
    clean = run_sleeve(
        spec, bars, frame, HALF_SPREADS, out=tmp_path / "clean", threads=1, trials=5, rounds=ROUNDS
    )
    # poison every 2022 label and feature: fold 2022 must fit the same booster, and the
    # earlier folds (which never see 2022) must report identical metrics
    late = bars.dates >= "2022-01-01"
    closes = bars.closes.copy()
    closes[late] = bars.opens[late] * 1.5
    poisoned_bars = bars._replace(closes=closes)
    x = frame.x.copy()
    x[late] = 7.0
    poisoned_frame = DailyFrame(frame.dates, frame.symbols, x, frame.label, frame.valid)
    dirty = run_sleeve(
        spec,
        poisoned_bars,
        poisoned_frame,
        HALF_SPREADS,
        out=tmp_path / "dirty",
        threads=1,
        trials=5,
        rounds=ROUNDS,
    )
    assert dirty["weights"] == clean["weights"]  # no fold's booster saw 2022
    for year in ("2019", "2020", "2021"):
        assert dirty["folds"][year] == clean["folds"][year]
    assert dirty["folds"]["2022"] != clean["folds"]["2022"]  # the poison did reach scoring


def test_run_sleeve_refuses_holdout_bars(tmp_path):
    bars, frame = _synthetic(last="2023-03-31")
    with pytest.raises(ValueError, match="holdout"):
        run_sleeve(
            _spec(), bars, frame, HALF_SPREADS, out=tmp_path, threads=1, trials=5, rounds=ROUNDS
        )
    assert not any(tmp_path.iterdir())  # refused before anything was written


def test_run_sleeve_rejects_misaligned_frame(tmp_path):
    bars, frame = _synthetic()
    shifted = DailyFrame(
        frame.dates[1:], frame.symbols, frame.x[1:], frame.label[1:], frame.valid[1:]
    )
    with pytest.raises(ValueError, match="dates"):
        run_sleeve(
            _spec(), bars, shifted, HALF_SPREADS, out=tmp_path, threads=1, trials=5, rounds=ROUNDS
        )
    renamed = DailyFrame(frame.dates, frame.symbols[::-1], frame.x, frame.label, frame.valid)
    with pytest.raises(ValueError, match="symbols"):
        run_sleeve(
            _spec(), bars, renamed, HALF_SPREADS, out=tmp_path, threads=1, trials=5, rounds=ROUNDS
        )


def test_overnight_sleeve_runs(tmp_path):
    bars, frame = _synthetic()
    spec = _spec(horizon=SleeveHorizon.OVERNIGHT, top=2)
    summary = run_sleeve(
        spec, bars, frame, HALF_SPREADS, out=tmp_path, threads=1, trials=5, rounds=ROUNDS
    )
    config = json.loads((tmp_path / variant_id(spec) / "config.json").read_text())
    assert config["horizon"] == "overnight" and config["features"][-1] == "horizon_overnight"
    assert sorted(summary["folds"]) == ["2019", "2020", "2021", "2022"]


def test_overnight_selection_ignores_the_next_open():
    bars, _ = _synthetic()
    spec = _spec(horizon=SleeveHorizon.OVERNIGHT)
    d = 100
    opens = bars.opens.copy()
    opens[d + 1] = 0.5  # next open far below the close: its per-share fee is huge
    rng = np.random.default_rng(1)
    scrambled = opens.copy()
    scrambled[d + 1 :] = rng.uniform(0.01, 5000.0, scrambled[d + 1 :].shape)
    pred = np.full(bars.opens.shape, 0.0004)  # clears a close-priced margin of ~0.3 bp + 2 bp
    before = select(
        pred, decision_cost(bars._replace(opens=opens), HALF_SPREADS, spec.horizon), spec
    )
    after = select(
        pred, decision_cost(bars._replace(opens=scrambled), HALF_SPREADS, spec.horizon), spec
    )
    assert before[d].all()
    np.testing.assert_array_equal(before[: d + 1], after[: d + 1])


def test_run_sleeve_overnight_trades_ignore_validation_opens(tmp_path):
    """Fold 2022's model never sees 2022 opens, so poisoning them (a 10 bp per-share fee
    at a 5.0 open) must leave the selected trades unchanged; only realised returns move."""
    bars, frame = _synthetic()
    spec = _spec(horizon=SleeveHorizon.OVERNIGHT)
    clean = run_sleeve(
        spec, bars, frame, HALF_SPREADS, out=tmp_path / "clean", threads=1, trials=5, rounds=ROUNDS
    )
    opens = bars.opens.copy()
    opens[bars.dates >= "2022-01-01"] = 5.0
    dirty = run_sleeve(
        spec,
        bars._replace(opens=opens),
        frame,
        HALF_SPREADS,
        out=tmp_path / "dirty",
        threads=1,
        trials=5,
        rounds=ROUNDS,
    )
    assert dirty["weights"] == clean["weights"]
    assert clean["folds"]["2022"]["trades"] > 0
    for key in ("trades", "days_with_trades"):
        assert dirty["folds"]["2022"][key] == clean["folds"]["2022"][key]
    assert dirty["folds"]["2022"]["at_3x"]["trades"] == clean["folds"]["2022"]["at_3x"]["trades"]
    assert dirty["folds"]["2022"]["per_trade"] != clean["folds"]["2022"]["per_trade"]
