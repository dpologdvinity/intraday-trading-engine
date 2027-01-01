"""Family K timing rules: synthetic calendars and prices only (no data files, no network)."""

from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hft.ml import index_timing as it
from hft.ml import tiingo
from hft.ml.wave2 import ledger_row

# 2021-01..2021-03 business days without New Year's Day, MLK, Presidents' Day and, as a
# synthetic month-end holiday, 2021-03-31 (March then ends on Tuesday 2021-03-30).
HOLIDAYS = {"2021-01-01", "2021-01-18", "2021-02-15", "2021-03-31"}


def _calendar(first="2020-12-28", last="2021-03-31", holidays=HOLIDAYS) -> np.ndarray:
    days = np.arange(np.datetime64(first, "D"), np.datetime64(last, "D") + np.timedelta64(1, "D"))
    weekday = (days.astype("datetime64[D]").view("int64") - 4) % 7  # 0 = Monday
    keep = (weekday < 5) & ~np.isin(days.astype(str), sorted(holidays))
    return days[keep]


def _market(dates, overnight=None, intraday=None, price=100.0) -> it.Market:
    n = len(dates)
    zeros = np.zeros(n)
    prices = np.full(n, price, float)
    return it.Market(
        "TEST",
        np.asarray(dates, "datetime64[D]"),
        zeros if overnight is None else np.asarray(overnight, float),
        zeros if intraday is None else np.asarray(intraday, float),
        prices.copy(),
        prices.copy(),
        prices.copy(),
    )


def _on(dates, mask) -> list[str]:
    return [str(d) for d in np.asarray(dates)[mask]]


def test_month_positions_count_sessions_not_calendar_days():
    cal = _calendar()
    start, end = it.month_positions(cal)
    assert _on(cal, end == 1) == ["2020-12-31", "2021-01-29", "2021-02-26", "2021-03-30"]
    assert _on(cal, start == 1) == ["2020-12-28", "2021-01-04", "2021-02-01", "2021-03-01"]
    assert _on(cal, (start == 11) & (cal >= np.datetime64("2021-01-01"))) == [
        "2021-01-19",  # MLK Day skipped: the 11th session of January is the 19th
        "2021-02-16",
        "2021-03-15",
    ]


def test_turn_of_month_window_boundaries_with_holidays():
    cal = _calendar()
    series = cal[cal >= np.datetime64("2021-01-04")]
    tom = it.turn_of_month(series, cal)
    assert _on(series, tom) == [
        "2021-01-04",  # first three sessions of January (New Year's Day is a holiday)
        "2021-01-05",
        "2021-01-06",
        "2021-01-27",  # last three sessions of January
        "2021-01-28",
        "2021-01-29",
        "2021-02-01",
        "2021-02-02",
        "2021-02-03",
        "2021-02-24",
        "2021-02-25",
        "2021-02-26",
        "2021-03-01",
        "2021-03-02",
        "2021-03-03",
        "2021-03-26",  # March ends on the 30th: its last three sessions are 26, 29, 30
        "2021-03-29",
        "2021-03-30",
    ]
    # Long from the close of the 4th-to-last session through the close of the 3rd: the buy
    # at the close of 2021-01-26 is charged on 2021-01-27, the sale at the close of
    # 2021-02-03 on 2021-02-03; the series starts inside a window (bought at the prior
    # close) and ends inside one (marked at the final close, no sale).
    m = _market(series)
    never = np.zeros(len(series), bool)
    run = it.daily(m, *it.exposures("turn-of-month", tom, never, never))
    assert _on(series, run.costs > 0) == [
        "2021-01-04",
        "2021-01-06",
        "2021-01-27",
        "2021-02-03",
        "2021-02-24",
        "2021-03-03",
        "2021-03-26",
    ]
    assert run.costs.max() == pytest.approx(0.5e-4)
    with pytest.raises(ValueError):
        it.turn_of_month(np.array(["2021-01-18"], "datetime64[D]"), cal)  # a holiday


def test_fomc_windows_align_to_sessions():
    cal = _calendar()
    announcements = [date(2020, 6, 10), date(2021, 1, 27), date(2021, 3, 17)]
    a, b = it.fomc_windows(cal, announcements)
    assert _on(cal, a) == ["2021-01-27", "2021-03-17"]  # the 2020-06 day is before the series
    assert _on(cal, b) == ["2021-01-26", "2021-03-16"]
    with pytest.raises(ValueError):
        it.fomc_windows(cal, [date(2021, 1, 18)])  # not a session
    a, b = it.fomc_windows(cal, [date(2020, 12, 28)])  # first series session: no A-1
    assert a.sum() == 1 and b.sum() == 0


def test_exposures_of_each_rule():
    tom = np.array([1, 1, 0, 0, 0, 0], bool)
    a = np.array([0, 0, 0, 1, 0, 0], bool)
    b = np.array([0, 0, 1, 0, 0, 0], bool)
    night, day = it.exposures("overnight-plus-windows", tom, a, b)
    assert night.all() and day.tolist() == [True, True, False, True, False, False]
    assert it.exposures("pre-fomc-b", tom, a, b)[1].tolist() == b.tolist()
    night, day = it.exposures("intraday-only", tom, a, b)
    assert not night.any() and day.all()
    with pytest.raises(ValueError):
        it.exposures("nope", tom, a, b)


def test_side_cost_half_spread_and_half_cent_floor():
    cost = it.side_cost(np.array([20.0, 100.0, 200.0]), 1.0) * 1e4
    assert cost == pytest.approx([2.5, 0.5, 0.5])  # half a cent on $20 is 2.5 bp
    assert it.side_cost(np.array([200.0]), 3.0)[0] * 1e4 == pytest.approx(1.5)


def test_cost_accounting_on_position_changes():
    dates = _calendar("2021-01-04", "2021-01-15", set())
    m = _market(dates, price=20.0)  # floor binds: 2.5 bp per side
    side = 2.5e-4
    n = len(m)
    hold = it.daily(m, *it.exposures("buy-and-hold", *(np.zeros(n, bool),) * 3))
    assert hold.costs[0] == pytest.approx(side) and hold.costs[1:].sum() == 0
    assert hold.orders == 1  # one buy; the final close is a mark, not a sale
    over = it.daily(m, np.ones(n, bool), np.zeros(n, bool))
    assert over.costs == pytest.approx(np.full(n, 2 * side))  # buy at close, sell at open
    assert over.orders == 2 * n
    three = it.daily(m, np.ones(n, bool), np.zeros(n, bool), 3.0)
    assert three.costs == pytest.approx(3 * over.costs)
    intra = it.daily(m, np.zeros(n, bool), np.ones(n, bool))
    assert intra.costs[:-1] == pytest.approx(np.full(n - 1, 2 * side))
    assert intra.costs[-1] == pytest.approx(side)  # bought at the last open, marked at close
    window = np.zeros(n, bool)
    window[2:5] = True  # long from the close of session 1 to the close of session 4
    run = it.daily(m, window, window)
    assert run.costs.nonzero()[0].tolist() == [2, 4] and run.orders == 2
    for night, day in ((window, window), (np.ones(n, bool), window), (window, ~window)):
        r = it.daily(m, night, day)
        t = it.trades(m, night, day)
        assert r.net.sum() == pytest.approx(-r.costs.sum())  # flat prices: net is -costs
        assert t["net"].sum() == pytest.approx(-r.costs.sum())


def test_gross_compounds_night_and_day_and_trades_compound_runs():
    dates = _calendar("2021-01-04", "2021-01-08", set())
    on = np.array([0.01, -0.02, 0.0, 0.03, 0.01])
    intra = np.array([0.02, 0.01, -0.01, 0.0, 0.02])
    m = _market(dates, on, intra, price=200.0)
    night = np.array([1, 1, 0, 1, 1], bool)
    day = np.array([1, 0, 0, 1, 1], bool)
    run = it.daily(m, night, day)
    expected = (1 + night * on) * (1 + day * intra) - 1
    assert run.gross == pytest.approx(expected)
    t = it.trades(m, night, day)
    assert t["entry"].tolist() == [0, 3]
    side = 0.5e-4
    first = (1.01 * 1.02 * 0.98) - 1 - 2 * side  # night0 day0 night1, sold at the open of 1
    last = (1.03 * 1.0 * 1.01 * 1.02) - 1 - side  # open at the final close: no exit charge
    assert t["net"] == pytest.approx([first, last])


def test_placebo_draws_keep_run_lengths_per_year():
    rng = np.random.default_rng(7)
    mask = it.draw_runs([6, 6, 3], 40, rng)
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    assert mask.sum() == 15 and sorted((ends - starts).tolist()) == [3, 6, 6]
    assert (starts[1:] - ends[:-1] >= 1).all()  # never touching
    with pytest.raises(ValueError):
        it.draw_runs([10, 10], 20, rng)  # no room for the gap
    dates = _calendar("2020-11-02", "2021-02-26", set())
    real = it.turn_of_month(dates, dates)
    years = np.asarray(dates, "datetime64[Y]").astype(int) + 1970
    runs = it.year_runs(real, years)
    assert runs[2021][0] == 3  # the window crossing New Year keeps its January part
    for _ in range(20):
        fake = it.placebo_masks(real, dates, rng)
        got = it.year_runs(fake, years)
        assert {y: sorted(v) for y, v in got.items()} == {y: sorted(v) for y, v in runs.items()}
    m = _market(dates, np.full(len(dates), 1e-4), np.zeros(len(dates)))
    holding = it.daily(m, np.ones(len(m), bool), np.ones(len(m), bool)).net
    a = it.placebo(m, real, holding, np.random.default_rng(1), draws=50)
    b = it.placebo(m, real, holding, np.random.default_rng(1), draws=50)
    assert a == b and a["draws"] == 50 and 0 <= a["percentile"] <= 100


def _tiingo_rows(days: list[str]) -> pa.Table:
    rows = [
        {
            "date": f"{d}T00:00:00.000Z",
            **{k: 100.0 + i for k in ("open", "high", "low", "close")},
            **{k: 50.0 + i for k in ("adjOpen", "adjHigh", "adjLow", "adjClose")},
            "volume": 1.0,
            "adjVolume": 1.0,
            "divCash": 0.0,
            "splitFactor": 1.0,
        }
        for i, d in enumerate(days)
    ]
    return tiingo.rows_to_table(rows)


def test_load_never_returns_rows_after_the_development_end(tmp_path):
    path = tmp_path / "SPY.parquet"
    days = ["2022-12-29", "2022-12-30", "2023-01-03", "2025-06-02"]
    pq.write_table(_tiingo_rows(days), path)
    bars = it.load_tiingo(path, "SPY")
    assert bars.dates.astype(str).tolist() == ["2022-12-29", "2022-12-30"]
    assert bars.close.tolist() == [100.0, 101.0] and bars.adj_open.tolist() == [50.0, 51.0]
    assert it.load_tiingo(path, "SPY", last=date(2022, 12, 29)).dates.size == 1
    m = it.market(bars, date(2022, 12, 1))
    assert m.dates.astype(str).tolist() == ["2022-12-30"]  # the first row only lends its close
    assert m.overnight == pytest.approx([51.0 / 50.0 - 1])
    assert m.prev_close.tolist() == [100.0]


def _score(net_excess: float, seed_noise: float = 1e-3):
    rng = np.random.default_rng(3)
    n = 600
    start = np.datetime64("2010-01-04", "D")
    dates = start + np.arange(n).astype("timedelta64[D]")
    holding = rng.normal(3e-4, seed_noise, n)
    excess = net_excess + rng.normal(0.0, 1e-5, n)  # noisy, so the excess Sharpe is finite
    bh = it.Daily(holding, np.zeros(n), holding, 1)
    rule = it.Daily(holding + excess, np.zeros(n), holding + excess, 2 * n)
    trips = {"entry": np.arange(n), "net": holding + excess}
    config = {"method": "timing", "rule": "overnight-only", "symbol": "SPY"}
    return it.score("overnight-only", config, dates, rule, rule, bh, bh, trips, trials=400)


def test_score_pass_rule_keys_and_ledger_row():
    good = _score(2e-4)
    assert good["passed"] and good["excess_bp"] == pytest.approx(2.0, abs=0.02)
    assert good["ci_low"] > 0 and good["net_bp_3x"] == pytest.approx(2.0, abs=0.02)
    bad = _score(-2e-4)
    assert not bad["passed"] and bad["excess_bp"] == pytest.approx(-2.0, abs=0.02)
    assert set(good["folds"]) == {"2010", "2011"} and good["hold"] == 1
    summary = {**good, "variant": "abc123def456"}
    row = ledger_row("timing", summary, good["config"], 405, date(2026, 12, 31))
    assert "| timing abc123def456 overnight-only |" in row
    assert "bp/day" in row and "98.75%/day" in row  # the daily-series layout
    low, high = it.sharpe_difference_interval(np.ones(50) * 1e-4, np.ones(50) * 1e-4)
    assert (low, high) == (0.0, 0.0)  # zero-variance rows score 0 on both sides


def test_excess_pbo_runs_on_a_small_matrix():
    rng = np.random.default_rng(0)
    matrix = rng.normal(0, 1e-3, (320, 5))
    value = it.excess_pbo(matrix)
    assert 0.0 <= value <= 1.0


def test_stale_opens_flag_an_open_equal_to_the_previous_close():
    dates = _calendar("2021-01-04", "2021-01-08", set())
    m = _market(dates, price=100.0)
    prices = np.array([100.0, 101.0, 102.0, 102.5, 103.0])
    m = it.Market(m.symbol, m.dates, m.overnight, m.intraday, prices, prices, prices)
    assert it.stale_opens(m).all()
    opens = prices + np.array([0.0, 0.5, 0.0, -0.2, 0.0])
    m = it.Market(m.symbol, m.dates, m.overnight, m.intraday, prices, opens, prices)
    assert it.stale_opens(m).tolist() == [True, False, True, False, True]
