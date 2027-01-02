import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.compute
import pyarrow.parquet as pq
import pytest

from hft.calendar import SessionWindow
from hft.ml.download import SCHEMA, save_calendar
from hft.ml.evaluate import deflated_sharpe, report
from hft.ml.news import read_news
from hft.ml.train import run_variant, variant_id

NS = 1_000_000_000


def _days():
    days, d = [], date(2022, 7, 1)
    while d <= date(2023, 6, 30):
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _write(root, symbol, frame, timeframe, year):
    folder = root / timeframe / symbol
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(frame, schema=SCHEMA), folder / f"{year}.parquet")


@pytest.fixture(scope="module")
def market(tmp_path_factory):
    root = tmp_path_factory.mktemp("ml")
    days = _days()
    opens = [
        int(datetime(d.year, d.month, d.day, 13, 30, tzinfo=UTC).timestamp()) * NS for d in days
    ]
    save_calendar(
        root, [SessionWindow(d.isoformat(), o, o + 390 * 60 * NS) for d, o in zip(days, opens)]
    )
    rng = np.random.default_rng(0)
    for symbol in ("SPY", "QQQ", "AAA", "BBB"):
        minutes = 100 * np.exp(np.cumsum(rng.normal(0, 4e-4, (len(days), 390)), axis=None)).reshape(
            len(days), 390
        )
        t = (np.array(opens)[:, None] + np.arange(390) * 60 * NS).ravel()
        vol = rng.integers(100, 1000, minutes.size).astype(float)
        minute = {
            "t": t,
            "o": minutes.ravel(),
            "h": minutes.ravel(),
            "l": minutes.ravel(),
            "c": minutes.ravel(),
            "v": vol,
            "vw": minutes.ravel(),
            "n": np.ones(minutes.size, np.int64),
        }
        daily_t = np.array(
            [int(datetime(d.year, d.month, d.day, 4, tzinfo=UTC).timestamp()) * NS for d in days]
        )
        daily = {
            "t": daily_t,
            "o": minutes[:, 0],
            "h": minutes.max(1),
            "l": minutes.min(1),
            "c": minutes[:, -1],
            "v": vol.reshape(len(days), 390).sum(1),
            "vw": minutes.mean(1),
            "n": np.ones(len(days), np.int64),
        }
        for year in (2022, 2023):
            m = np.array([d.year == year for d in days])
            _write(root, symbol, {k: v[np.repeat(m, 390)] for k, v in minute.items()}, "1Min", year)
            _write(root, symbol, {k: v[m] for k, v in daily.items()}, "1Day", year)
    return root


CONFIG = {
    "symbols": ["AAA", "BBB"],
    "daily": {"k": 2, "gate": False},
    "minute": {"model": "cnn", "epochs": 1, "per_day": 2, "width": 8},
}


def test_a_tiny_variant_trains_and_scores_against_holding(market, tmp_path):
    metrics = run_variant(CONFIG, market, tmp_path)
    assert metrics["split"] == "validation" and metrics["first_day"].startswith("2023-01")
    assert metrics["strategy"]["days"] == metrics["holding"]["days"] > 100
    folder = tmp_path / metrics["variant"]
    assert {p.name for p in folder.iterdir()} >= {
        "config.json",
        "metrics-validation.json",
        "daily.txt",
        "minute.pt",
    }


def test_holding_is_an_equal_weight_buy_at_the_first_open(market, tmp_path):
    metrics = run_variant({**CONFIG, "minute": {"model": "none"}}, market, tmp_path)
    total = metrics["holding"]["total"]
    days = [d for d in _days() if d.year == 2023]
    import pyarrow.parquet as pq2

    values = []
    for symbol in ("AAA", "BBB"):
        table = pq2.read_table(market / "1Day" / symbol / "2023.parquet")
        values.append(table.column("c").to_numpy()[-1] / table.column("o").to_numpy()[0])
    assert len(days) == metrics["holding"]["days"]
    assert total == pytest.approx(np.mean(values) - 1)


def test_variant_ids_ignore_where_a_variant_runs():
    assert variant_id({**CONFIG, "device": "cuda", "threads": 4}) == variant_id(CONFIG)


def test_the_test_split_cannot_be_scored_directly(market, tmp_path):
    with pytest.raises(PermissionError):
        run_variant(CONFIG, market, tmp_path, split="test")


def test_report_and_deflated_sharpe():
    rng = np.random.default_rng(0)
    strategy = rng.normal(0.002, 0.01, 500)
    holding = rng.normal(0.0, 0.01, 500)
    out = report(strategy, holding, strategy, trials=1)
    assert out["beats_holding"] and out["daily_difference_ci95"][0] > 0
    assert not report(holding, strategy, holding)["beats_holding"]
    assert deflated_sharpe(1.0, 1, 500) > deflated_sharpe(1.0, 100, 500)


def test_a_search_logs_every_variant_and_freezes_the_best(market, tmp_path):
    from hft.ml.search import grid, run_search

    configs = [
        c
        for c in grid()
        if c["daily"]["model"] == "lgbm"
        and c["daily"]["target"] == "return"
        and c["minute"]["model"] in ("none", "cnn")
    ]
    configs = [
        {
            **c,
            "daily": {**c["daily"], "gate": False},
            "minute": {**c["minute"], "epochs": 1, "per_day": 2, "width": 8},
        }
        for c in configs[:3]
    ]
    summary = run_search(configs, market, tmp_path, symbols=["AAA", "BBB"], log=lambda _: None)
    rows = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and summary["trials"] == 3
    assert all(r["trials"] == 3 for r in rows)
    assert json.loads((tmp_path / "frozen.json").read_text()) == summary["frozen"]
    assert set(summary["frozen"]) <= {r["variant"] for r in rows}
    assert len(grid()) == 84


def test_selection_ranks_and_the_optional_gate_requires_beating_costs():
    from hft.ml.train import _select

    prediction = np.array([[0.0010, 0.0002, 0.0007]])  # 10, 2 and 7 bp
    valid = np.ones((1, 3), bool)
    costs = np.array([1.5, 1.5, 1.5])  # round trip 5 bp
    trainable = np.array([True, True, True])
    assert _select(prediction, valid, costs, 2, trainable) == [[0, 2]]
    assert _select(prediction, valid, costs, 3, trainable, gate=True) == [[0, 2]]
    assert _select(prediction, valid, costs, 3, trainable, gate=True, threshold_bp=4) == [[0]]


def test_a_range_target_picks_movers_and_trades(market, tmp_path):
    config = {**CONFIG, "daily": {"k": 2, "target": "range"}, "minute": {"model": "none"}}
    metrics = run_variant(config, market, tmp_path)
    assert metrics["trades"] > 100 and metrics["days_with_trades"] > 100


def test_holding_buys_late_listings_at_their_own_first_open(market, tmp_path):
    import shutil

    late = tmp_path / "late"
    shutil.copytree(market, late)
    for timeframe in ("1Day", "1Min"):
        path = late / timeframe / "BBB" / "2023.parquet"
        table = pq.read_table(path)
        cut = int(datetime(2023, 3, 1, tzinfo=UTC).timestamp()) * NS
        pq.write_table(table.filter(pa.compute.greater_equal(table.column("t"), cut)), path)
        (late / timeframe / "BBB" / "2022.parquet").unlink()
    metrics = run_variant({**CONFIG, "minute": {"model": "none"}}, late, tmp_path / "out")
    values = []
    for symbol, first in (("AAA", 0), ("BBB", 1)):  # a listing is tradable from its 2nd day
        table = pq.read_table(late / "1Day" / symbol / "2023.parquet")
        values.append(table.column("c").to_numpy()[-1] / table.column("o").to_numpy()[first])
    assert metrics["holding"]["total"] == pytest.approx(np.mean(values) - 1)


def test_results_are_also_reported_at_three_times_the_costs(market, tmp_path):
    metrics = run_variant({**CONFIG, "minute": {"model": "none"}}, market, tmp_path)
    triple = metrics["at_3x_cost"]
    assert triple["strategy"]["total"] < metrics["strategy"]["total"]
    assert triple["holding"] == metrics["holding"]


def test_the_final_test_runs_once_on_the_saved_frozen_models(market, tmp_path, monkeypatch):
    from hft.ml import datasets, train
    from hft.ml.search import run_final, run_search

    monkeypatch.setitem(datasets.SPLITS, "validation", (date(2023, 1, 1), date(2023, 3, 31)))
    monkeypatch.setitem(datasets.SPLITS, "test", (date(2023, 4, 1), date(2099, 12, 31)))
    configs = [{**CONFIG, "minute": {"model": "none"}}, CONFIG]
    run_search(configs, market, tmp_path / "search", symbols=["AAA", "BBB"], log=lambda _: None)

    def no_training(*args, **kwargs):
        raise AssertionError("frozen models must not be retrained")

    monkeypatch.setattr(train, "_fit_daily", no_training)
    monkeypatch.setattr(train, "_fit_minute", no_training)
    registry = tmp_path / "registry.json"
    final = run_final(
        tmp_path / "search", market, tmp_path / "final", registry=registry, log=lambda _: None
    )
    assert len(final["results"]) == 2 and final["confidence"] == 97.5
    assert all(r["split"] == "test" and r["first_day"] >= "2023-04" for r in final["results"])
    assert json.loads(registry.read_text())["frozen"] == final["frozen"]
    with pytest.raises(RuntimeError, match="already run"):
        run_final(tmp_path / "search", market, tmp_path / "final", registry=registry)
    frozen = final["frozen"][0]
    weights = next((tmp_path / "search" / frozen).glob("daily*"))
    weights.write_bytes(weights.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed"):
        run_final(tmp_path / "search", market, tmp_path / "final2", registry=tmp_path / "r2.json")


def test_the_daily_return_target_is_the_move_a_trade_can_capture(market):
    from hft.ml.train import _daily_target, load_inputs

    inputs = load_inputs(market, ["AAA", "BBB"])
    labels = _daily_target(inputs, "return")
    data = inputs.store["AAA"]
    row = 200
    day = list(inputs.frame.dates).index(data.dates[row])
    last = int(data.last_minute[row])
    expected = np.log(data.open[row, last] / data.open[row, 1])  # 9:31 open to 15:55 open
    assert labels[day, 0] == pytest.approx(expected, rel=1e-5)


def test_trials_count_every_variant_ever_tried_in_a_search_folder(market, tmp_path):
    from hft.ml.search import run_search

    configs = [{**CONFIG, "minute": {"model": "none"}}]
    run_search(configs, market, tmp_path, symbols=["AAA", "BBB"], log=lambda _: None)
    summary = run_search(configs, market, tmp_path, symbols=["AAA", "BBB"], log=lambda _: None)
    assert summary["trials"] == 2


def test_news_features_join_the_daily_model_when_asked(market, tmp_path):
    import shutil

    from hft.ml.news import SCHEMA as NEWS_SCHEMA
    from hft.ml.news_features import NEWS_FEATURES
    from hft.ml.search import news_grid, run_search

    root = tmp_path / "with-news"
    shutil.copytree(market, root)
    (root / "news").mkdir()
    stamps = [int(datetime(2022, 7, 5 + i, 12, tzinfo=UTC).timestamp()) * NS for i in range(3)]
    pq.write_table(
        pa.table(
            {
                "id": [1, 2, 3],
                "created_ns": stamps,
                "updated_ns": stamps,
                "headline": ["AAA upgraded to Buy", "BBB misses estimates", "AAA beats"],
                "summary": [""] * 3,
                "source": ["benzinga"] * 3,
                "symbols": [["AAA"], ["BBB"], ["AAA"]],
            },
            schema=NEWS_SCHEMA,
        ),
        root / "news" / "2022-07.parquet",
    )
    config = {**CONFIG, "daily": {"k": 2, "news": True}, "minute": {"model": "none"}}
    metrics = run_variant(config, root, tmp_path / "out")
    assert metrics["strategy"]["days"] > 100
    configs = news_grid()
    assert len(configs) == 16 and all(c["daily"]["news"] for c in configs)
    summary = run_search(
        [config],
        root,
        tmp_path / "search",
        symbols=["AAA", "BBB"],
        log=lambda _: None,
        prior_trials=84,
    )
    assert summary["trials"] == 85
    assert len(NEWS_FEATURES) == 9
    with pytest.raises(ValueError, match="news"):
        run_variant(config, market, tmp_path / "no-news")  # the shared fixture has no news


def test_sentiment_features_join_the_daily_model_when_scored(market, tmp_path):
    import shutil

    from hft.ml.news import SCHEMA as NEWS_SCHEMA
    from hft.ml.search import sentiment_grid

    root = tmp_path / "with-sentiment"
    shutil.copytree(market, root)
    (root / "news").mkdir()
    (root / "finbert").mkdir()
    stamp = int(datetime(2022, 7, 5, 12, tzinfo=UTC).timestamp()) * NS
    pq.write_table(
        pa.table(
            {
                "id": [1],
                "created_ns": [stamp],
                "updated_ns": [stamp],
                "headline": ["AAA upgraded"],
                "summary": [""],
                "source": ["benzinga"],
                "symbols": [["AAA"]],
            },
            schema=NEWS_SCHEMA,
        ),
        root / "news" / "2022-07.parquet",
    )
    pq.write_table(
        pa.table({"id": [1], "positive": [0.9], "negative": [0.05], "neutral": [0.05]}),
        root / "finbert" / "scores.parquet",
    )
    config = {
        **CONFIG,
        "daily": {"k": 2, "news": True, "sentiment": True},
        "minute": {"model": "none"},
    }
    assert run_variant(config, root, tmp_path / "out")["strategy"]["days"] > 100
    assert len(sentiment_grid()) == 8


def test_live_picks_match_the_backtest_picks_for_the_same_day(market, tmp_path):
    import shutil

    from hft.ml.download import load_calendar
    from hft.ml.features import daily_frame
    from hft.ml.live import NewsPicker
    from hft.ml.news import SCHEMA as NEWS_SCHEMA
    from hft.ml.news_features import news_features
    from hft.ml.train import DailyModel, _costs, _select

    root = tmp_path / "data"
    shutil.copytree(market, root)
    (root / "news").mkdir()
    stamps = [int(datetime(2023, 2, 1 + i, 12, tzinfo=UTC).timestamp()) * NS for i in range(20)]
    pq.write_table(
        pa.table(
            {
                "id": list(range(20)),
                "created_ns": stamps,
                "updated_ns": stamps,
                "headline": [
                    "AAA upgraded to Buy" if i % 2 else "BBB downgraded" for i in range(20)
                ],
                "summary": [""] * 20,
                "source": ["benzinga"] * 20,
                "symbols": [["AAA"] if i % 2 else ["BBB"] for i in range(20)],
            },
            schema=NEWS_SCHEMA,
        ),
        root / "news" / "2023-02.parquet",
    )
    config = {
        **CONFIG,
        "daily": {"k": 1, "news": True, "model": "mlp", "epochs": 2},
        "minute": {"model": "none"},
    }
    metrics = run_variant(config, root, tmp_path / "out")
    variant = tmp_path / "out" / metrics["variant"]
    calendar = load_calendar(root)
    frame = daily_frame(root, ["AAA", "BBB"])
    x = np.concatenate(
        [frame.x, news_features(read_news(root), ["AAA", "BBB"], frame.dates, calendar)], -1
    )
    model = DailyModel.load(
        variant, run_variant.__globals__["_merge"](run_variant.__globals__["DEFAULT"], config)
    )
    d = int(np.flatnonzero(frame.dates >= np.datetime64("2023-02-09"))[0])
    day = frame.dates[d].astype(object)
    expected = _select(
        model.predict(x[d]).reshape(1, -1),
        frame.valid[d : d + 1],
        _costs(["AAA", "BBB"]),
        1,
        np.ones(2, bool),
    )[0]
    live_root = tmp_path / "live"
    shutil.copytree(root, live_root)
    opens = {}
    from hft.ml.features import _day

    for symbol in ("SPY", "QQQ", "AAA", "BBB"):
        path = live_root / "1Day" / symbol / "2023.parquet"
        table = pq.read_table(path)
        days = np.array([_day(t) for t in table.column("t").to_numpy()])
        opens[symbol] = float(table.column("o").to_numpy()[days == frame.dates[d]][0])
        pq.write_table(table.filter(pa.array(days < frame.dates[d])), path)
    picker = NewsPicker(variant, live_root)
    picks = picker.pick(day, opens, calendar)
    assert picks == [["AAA", "BBB"][s] for s in expected]


def test_train_minute_floor_uses_the_minute_series_basis(market, tmp_path, monkeypatch, capsys):
    """As SNDK on real data: `1Day` was re-adjusted for a later 4:1 split while `1Min` was
    not, so the minute bars carry traded prices. The floor must be taken at the minute
    open itself, not at the minute open times the daily factor (4x too high a price)."""
    import shutil

    from hft.ml import train

    root = tmp_path / "split"
    shutil.copytree(market, root)
    split_day = np.datetime64("2023-03-01")
    first_opens = {}  # (symbol, session) -> the session's first minute open (traded)
    for symbol in ("SPY", "QQQ", "AAA", "BBB"):
        for year in (2022, 2023):
            table = pq.read_table(root / "1Day" / symbol / f"{year}.parquet")
            bars = {name: table.column(name).to_numpy() for name in table.column_names}
            # Restamp at 05:00 UTC so each daily bar's New York date is its minute session.
            sessions = [datetime.fromtimestamp(t / NS, UTC).date() for t in bars["t"]]
            bars["t"] = np.array(
                [
                    int(datetime(d.year, d.month, d.day, 5, tzinfo=UTC).timestamp()) * NS
                    for d in sessions
                ]
            )
            days = np.array(sessions, dtype="datetime64[D]")
            first_opens.update({(symbol, d): o for d, o in zip(days, bars["o"], strict=True)})
            if symbol == "AAA":  # BBB has no raw bars at all
                _write(root, symbol, bars, "1DayRaw", year)  # raw = traded = minute basis
                factor = np.where(days < split_day, 4.0, 1.0)
                bars = {**bars, **{k: bars[k] / factor for k in ("o", "h", "l", "c", "vw")}}
            _write(root, symbol, bars, "1Day", year)
    monkeypatch.setattr(train, "_costs", lambda symbols: np.zeros(len(symbols)))  # floor only
    calls = []

    def recording_simulate_day(opens, valid, signal, **kwargs):
        calls.append((float(opens[valid][0]), kwargs["half_spread_bps"]))

    monkeypatch.setattr(train, "simulate_day", recording_simulate_day)
    inputs = train.load_inputs(root, ["AAA", "BBB"])
    err = capsys.readouterr().err
    warnings = [line for line in err.splitlines() if "adjustment basis" in line]
    assert len(warnings) == 1 and "AAA" in warnings[0]  # once, and only for AAA
    assert "BBB" in err  # the fallback count is logged
    dates = inputs.frame.dates
    # Daily-basis factors (RL Track B) still see the split; minute-basis factors do not.
    np.testing.assert_allclose(inputs.factors[:, 0], np.where(dates < split_day, 4.0, 1.0))
    np.testing.assert_allclose(inputs.minute_factors["AAA"], 1.0)
    np.testing.assert_allclose(inputs.minute_factors["BBB"], 1.0)
    run_variant({**CONFIG, "minute": {"model": "none"}}, root, tmp_path / "out", inputs=inputs)
    seen = {"AAA": set(), "BBB": set()}
    for price, spread in calls:
        (symbol, day), traded = min(first_opens.items(), key=lambda kv: abs(kv[1] - price))
        assert spread == pytest.approx(0.005 / traded * 1e4, rel=1e-6)
        seen[symbol].add(bool(day < split_day))
    assert seen == {"AAA": {True, False}, "BBB": {True, False}}  # both sides were scored
