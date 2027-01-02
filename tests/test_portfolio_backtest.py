"""Tests for the nested walk-forward portfolio backtester and its success report."""

import numpy as np
import pytest
from split_bars import ADJUSTED, floor_bp, split_bars

from hft.ideas.harness import per_row_costs
from hft.ideas.signals import Bars
from hft.ml.evaluate import TRADING_DAYS, deflated_sharpe
from hft.portfolio import backtest
from hft.portfolio.allocator import AllocatorConfig
from hft.portfolio.backtest import BacktestConfig, BacktestResult, simulate, success_report
from hft.portfolio.sleeve import (
    Horizon,
    SeriesSleeve,
    SleeveView,
    Target,
    edge_gate,
    round_trip_cost_bps,
)
from hft.portfolio.sleeves.fallback import FallbackSleeve


def _dates(rows: int, start: str) -> np.ndarray:
    """`rows` consecutive business days from `start` as `YYYY-MM-DD` strings."""
    first = np.datetime64(start)
    days = np.arange(first, first + np.timedelta64(rows * 2 + 7, "D"))
    return np.array([str(d) for d in days[np.is_busday(days)][:rows]])


def _bars(opens: np.ndarray, start: str = "2020-01-02", closes: np.ndarray | None = None) -> Bars:
    """Bars whose closes equal the opens unless given; symbols named S0, S1, ..."""
    rows, count = opens.shape
    closes = opens.copy() if closes is None else closes
    return Bars(
        dates=_dates(rows, start),
        opens=opens,
        highs=closes.copy(),
        lows=closes.copy(),
        closes=closes,
        volumes=np.ones_like(opens),
        symbols=tuple(f"S{i}" for i in range(count)),
    )


class _Always:
    """Test sleeve: the same targets after every close."""

    horizon = Horizon.DAYS
    hold = 1

    def __init__(self, weights: dict[str, float], edge: float = 1e6, name: str = "always"):
        self.weights = weights
        self.edge = edge
        self.name = name

    def targets(self, view: SleeveView) -> list[Target]:
        return [Target(s, w, self.edge) for s, w in self.weights.items()]


class _Exploding:
    """Test sleeve that fails if the backtester ever asks it for targets."""

    name = "exploding"
    horizon = Horizon.DAYS
    hold = 1

    def targets(self, view: SleeveView) -> list[Target]:
        raise AssertionError("the loop must not start")


def _cash_fallback(half_spreads: dict[str, float]) -> FallbackSleeve:
    """A fallback whose trend window is never filled, so it always stays in cash."""
    return FallbackSleeve(half_spreads, names=1, trend_window=100_000)


def _walk(rows: int, symbols: int, seed: int = 1) -> np.ndarray:
    """Positive random-walk prices around 50."""
    rng = np.random.default_rng(seed)
    steps = 1 + 0.01 * rng.standard_normal((rows, symbols))
    return 50.0 * np.cumprod(steps, axis=0)


def test_simulate_refuses_bars_reaching_2025():
    bars = _bars(np.full((10, 1), 50.0), start="2024-12-24")
    assert bars.dates[-1] >= "2025-01-01"
    with pytest.raises(ValueError, match="2025"):
        simulate(
            bars,
            [_Exploding()],
            _cash_fallback({"S0": 2.0}),
            {"S0": 2.0},
            BacktestConfig(first_allocation_rows=2),
        )


def test_simulate_single_always_sleeve_tracks_holding_minus_costs():
    opens = _walk(60, 1)
    bars = _bars(opens)
    spreads = {"S0": 2.0}
    result = simulate(
        bars,
        [_Always({"S0": 1.0})],
        _cash_fallback(spreads),
        spreads,
        BacktestConfig(first_allocation_rows=10),
    )
    costs = per_row_costs(bars, np.array([2.0]), 1.0)[:, 0]
    daily, holding = result.sleeve_daily["always"], result.holding_daily
    assert daily[0] == 0.0
    # Bought at the open of row 1 (decided after row 0's close): only the entry cost.
    assert daily[1] == pytest.approx(1 / (1 + costs[1]) - 1, abs=1e-12)
    # Fully invested afterwards: the stock's open-to-open return, no further trading.
    np.testing.assert_allclose(daily[2:-1], holding[2:-1], rtol=0, atol=1e-12)
    # The book is liquidated at the final open, which pays the exit cost.
    assert daily[-1] == pytest.approx((1 + holding[-1]) * (1 - costs[-1]) - 1, abs=1e-12)
    np.testing.assert_allclose(holding[1:], opens[1:, 0] / opens[:-1, 0] - 1)
    assert np.all(result.fallback_daily == 0.0)
    assert list(result.dates) == list(bars.dates)


def test_simulate_fallback_gets_remainder_weight():
    rows = 80
    opens = 50.0 * np.cumprod(np.full((rows, 2), 1.002), axis=0)
    opens[:, 1] *= 1 + 0.003 * np.sin(np.arange(rows))[:]  # S1 noisy, S0 a steady riser
    bars = _bars(opens)
    spreads = {"S0": 1.0, "S1": 3.0}
    fallback = FallbackSleeve(spreads, names=1, trend_window=2)  # in uptrend: hold S0
    first = 30
    result = simulate(
        bars,
        [_Always({"S0": 1.0}, name="riser")],
        fallback,
        spreads,
        BacktestConfig(first_allocation_rows=first, rebalance_every=5),
    )
    assert np.any(result.fallback_daily != 0.0)
    # Before the first allocation the portfolio is entirely the fallback.
    np.testing.assert_array_equal(
        result.portfolio_daily[: first + 1], result.fallback_daily[: first + 1]
    )
    date_row = {d: r for r, d in enumerate(result.dates)}
    allocated = [entry for entry in result.weights_by_date if date_row[entry[0]] >= first]
    assert [date_row[d] for d, _, _ in allocated] == list(range(first, rows - 1, 5))
    expected = result.fallback_daily.copy()
    for date, weights, fallback_weight in result.weights_by_date:
        assert fallback_weight == pytest.approx(1.0 - sum(weights.values()))
        start = date_row[date] + 1
        expected[start:] = (
            weights["riser"] * result.sleeve_daily["riser"][start:]
            + fallback_weight * result.fallback_daily[start:]
        )
    np.testing.assert_allclose(result.portfolio_daily, expected, rtol=0, atol=1e-15)
    # The riser earns probation, so the fallback holds the remainder, not everything.
    assert 0.0 < allocated[-1][1]["riser"] < 1.0
    assert allocated[-1][2] == pytest.approx(1.0 - allocated[-1][1]["riser"])


def test_simulate_edge_gate_blocks_low_edge_sleeve():
    bars = _bars(_walk(40, 2))
    spreads = {"S0": 2.0, "S1": 2.0}
    config = BacktestConfig(first_allocation_rows=10)
    low = _Always({"S0": 0.5, "S1": 0.5}, edge=1.0, name="low")
    high = _Always({"S0": 0.5, "S1": 0.5}, edge=1e6, name="high")
    result = simulate(bars, [low, high], _cash_fallback(spreads), spreads, config)
    assert np.all(result.sleeve_daily["low"] == 0.0)  # no trade: not even an entry cost
    assert np.any(result.sleeve_daily["high"] != 0.0)
    # An exempt sleeve skips the gate even with a 1 bp claim.
    low.exempt_from_edge_gate = True
    exempt = simulate(bars, [low], _cash_fallback(spreads), spreads, config)
    assert np.any(exempt.sleeve_daily["low"] != 0.0)


def test_allocator_only_sees_past_returns():
    rows, late = 120, 20
    opens = np.full((rows, 1), 50.0)
    opens[rows - late :, 0] = 50.0 * 1.02 ** np.arange(1, late + 1)  # great only at the end
    bars = _bars(opens)
    spreads = {"S0": 2.0}
    result = simulate(
        bars,
        [_Always({"S0": 1.0}, name="late")],
        _cash_fallback(spreads),
        spreads,
        BacktestConfig(first_allocation_rows=10, rebalance_every=1),
    )
    date_row = {d: r for r, d in enumerate(result.dates)}
    weight_at = {date_row[d]: w["late"] for d, w, _ in result.weights_by_date}
    first_gain = rows - late  # daily[first_gain] is the first positive realised return
    assert result.sleeve_daily["late"][first_gain] > 0
    assert all(weight_at[r] == 0.0 for r in weight_at if r < first_gain)
    assert weight_at[first_gain] > 0.0  # funded the moment the gain has been realised
    assert np.all(result.portfolio_daily[: first_gain + 1] == 0.0)


# NYSE full-day closures on weekdays: drops the synthetic calendar to a real-sized year.
_HOLIDAYS = {
    2022: ["01-17", "02-21", "04-15", "05-30", "06-20", "07-04", "09-05", "11-24", "12-26"],
    2023: [
        "01-02",
        "01-16",
        "02-20",
        "04-07",
        "05-29",
        "06-19",
        "07-04",
        "09-04",
        "11-23",
        "12-25",
    ],
    2024: [
        "01-01",
        "01-15",
        "02-19",
        "03-29",
        "05-27",
        "06-19",
        "07-04",
        "09-02",
        "11-28",
        "12-25",
    ],
}


def _sessions(year: int) -> list[str]:
    """Weekdays of `year` without its exchange holidays (250-252 sessions)."""
    days = np.arange(np.datetime64(f"{year}-01-01"), np.datetime64(f"{year + 1}-01-01"))
    holidays = [np.datetime64(f"{year}-{d}") for d in _HOLIDAYS[year]]
    return [str(d) for d in days[np.is_busday(days, holidays=holidays)]]


def _report_result(daily_by_year: dict[int, np.ndarray]) -> BacktestResult:
    """A hand-made result on the holiday-realistic sessions of each year, in order."""
    dates, daily = [], []
    for year, values in daily_by_year.items():
        sessions = _sessions(year)
        assert len(values) == len(sessions)
        dates.extend(sessions)
        daily.extend(values)
    daily_array = np.asarray(daily, float)
    count = len(daily_array)
    return BacktestResult(
        dates=np.array(dates),
        portfolio_daily=daily_array,
        sleeve_daily={},
        fallback_daily=np.zeros(count),
        holding_daily=np.full(count, 0.0005),
        weights_by_date=[],
    )


def test_success_report_month_blocks_and_pass_rule():
    def steady(n: int) -> np.ndarray:
        return 0.001 + 0.0005 * (-1.0) ** np.arange(n)  # all positive, non-constant

    sessions = _sessions(2023) + _sessions(2024)
    days_2023 = len(_sessions(2023))
    assert len(sessions) == 502  # a real two-year length: 21-row blocks would give 23
    good = steady(len(sessions))
    good[50] = -0.10  # one losing calendar month (March 2023) and a 10% drawdown
    stress = steady(len(_sessions(2022)))
    result = _report_result({2022: stress, 2023: good[:days_2023], 2024: good[days_2023:]})
    report = success_report(result, trials=125)

    assert report["months_total"] == 24  # calendar months
    assert report["months_positive"] == 23
    assert report["total_pct"] == pytest.approx((np.prod(1 + good) - 1) * 100)
    years = len(sessions) / TRADING_DAYS
    assert report["annualized_pct"] == pytest.approx((np.prod(1 + good) ** (1 / years) - 1) * 100)
    assert report["stress_year_pct"] == pytest.approx((np.prod(1 + stress) - 1) * 100)
    sharpe = good.mean() / good.std(ddof=1) * np.sqrt(TRADING_DAYS)
    assert report["sharpe"] == pytest.approx(sharpe)
    assert report["deflated_sharpe"] == pytest.approx(deflated_sharpe(sharpe, 125, len(good)))
    assert report["max_drawdown_pct"] == pytest.approx(10.0)
    assert report["holding_total_pct"] == pytest.approx((1.0005 ** len(good) - 1) * 100)
    assert report["fallback_total_pct"] == 0.0
    assert report["unresolved_positions"] == 0
    assert report["deflated_sharpe"] > 0.5
    assert report["passed"] is True

    losing_stress = _report_result({2022: -stress, 2023: good[:days_2023], 2024: good[days_2023:]})
    assert success_report(losing_stress, trials=125)["passed"] is False

    few_months = good.copy()
    month_starts = [
        r for r in range(len(sessions)) if r == 0 or sessions[r][:7] != sessions[r - 1][:7]
    ]
    for start in month_starts[3:8]:  # five more losing months leave 18 positive
        few_months[start] = -0.10
    choppy = _report_result(
        {2022: stress, 2023: few_months[:days_2023], 2024: few_months[days_2023:]}
    )
    assert success_report(choppy, trials=125)["months_positive"] == 18
    assert success_report(choppy, trials=125)["passed"] is False

    with pytest.raises(ValueError):
        success_report(result, years=(2030, 2031), trials=125)


def test_nan_symbol_is_never_traded():
    rows = 50
    opens = _walk(rows, 2)
    opens[:, 1] = np.nan  # S1 never has an open to trade at...
    closes = opens.copy()
    closes[:, 1] = 40.0  # ...although its closes look tradable to the sleeve and the gate
    bars = _bars(opens, closes=closes)
    spreads = {"S0": 2.0, "S1": 2.0}
    config = BacktestConfig(first_allocation_rows=10)
    both = simulate(
        bars,
        [_Always({"S0": 0.5, "S1": 0.5})],
        _cash_fallback(spreads),
        spreads,
        config,
    )
    alone_bars = Bars(bars.dates, *(a[:, :1] for a in bars[1:6]), symbols=("S0",))
    alone = simulate(
        alone_bars,
        [_Always({"S0": 0.5})],
        _cash_fallback({"S0": 2.0}),
        {"S0": 2.0},
        config,
    )
    # S1's half stays in cash: identical to a book that never targeted S1.
    np.testing.assert_allclose(
        both.sleeve_daily["always"], alone.sleeve_daily["always"], rtol=0, atol=1e-15
    )
    assert np.all(np.isfinite(both.holding_daily))
    assert np.all(np.isfinite(both.portfolio_daily))


def test_backtest_config_rejects_bad_values():
    with pytest.raises(ValueError):
        BacktestConfig(rebalance_every=0)
    with pytest.raises(ValueError):
        BacktestConfig(cost_multiple=0.0)
    with pytest.raises(ValueError):
        BacktestConfig(first_allocation_rows=-1)
    assert BacktestConfig().allocator == AllocatorConfig()


class _Once:
    """Test sleeve: all-in on S0 after the first close, `[]` afterwards."""

    name = "once"
    horizon = Horizon.WEEKS
    hold = 21

    def targets(self, view: SleeveView) -> list[Target]:
        return [Target("S0", 1.0, 1e6)] if view.row == 0 else []


def _once_run(opens: np.ndarray) -> tuple[BacktestResult, np.ndarray, int]:
    """Run `_Once` on one symbol; returns the result, per-row costs and the first
    row of February (where its `[]` means cash)."""
    bars = _bars(opens)
    spreads = {"S0": 2.0}
    result = simulate(
        bars, [_Once()], _cash_fallback(spreads), spreads, BacktestConfig(first_allocation_rows=5)
    )
    costs = per_row_costs(bars, np.array([2.0]), 1.0)[:, 0]
    february = next(r for r, d in enumerate(bars.dates) if d.startswith("2020-02"))
    return result, costs, february


def test_empty_targets_hold_within_month_and_mean_cash_on_month_start():
    opens = 50.0 * 1.01 ** np.arange(60)[:, None]
    result, costs, february = _once_run(opens)
    daily, holding = result.sleeve_daily["once"], result.holding_daily
    np.testing.assert_allclose(daily[2 : february + 1], holding[2 : february + 1], atol=1e-12)
    sold = february + 1  # `[]` after February's first close: sell at the next open
    assert daily[sold] == pytest.approx((1 + holding[sold]) * (1 - costs[sold]) - 1, abs=1e-12)
    assert np.all(daily[sold + 1 :] == 0.0)


def test_unfilled_sell_is_retried_at_the_next_valid_open():
    opens = 50.0 * 1.01 ** np.arange(60)[:, None]
    _, _, february = _once_run(opens)
    opens[february + 1, 0] = np.nan  # no open where the exit should fill
    result, costs, _ = _once_run(opens)
    daily = result.sleeve_daily["once"]
    assert daily[february + 1] == 0.0  # still held, marked at the last valid open
    retry = february + 2
    moved = opens[retry, 0] / opens[february, 0]
    assert daily[retry] == pytest.approx(moved * (1 - costs[retry]) - 1, abs=1e-12)
    assert np.all(daily[retry + 1 :] == 0.0)


class _Fading:
    """Test sleeve: S0 always; its claimed edge collapses after row 10, when it also
    starts asking for S1 with the same low edge."""

    horizon = Horizon.DAYS
    hold = 1

    def __init__(self, name: str, add_s1: bool) -> None:
        self.name = name
        self.add_s1 = add_s1

    def targets(self, view: SleeveView) -> list[Target]:
        edge = 1e6 if view.row < 10 else 1.0
        targets = [Target("S0", 0.5, edge)]
        if self.add_s1 and view.row >= 10:
            targets.append(Target("S1", 0.5, edge))
        return targets


def test_edge_gate_applies_to_entries_only():
    bars = _bars(_walk(40, 2))
    spreads = {"S0": 2.0, "S1": 2.0}
    config = BacktestConfig(first_allocation_rows=10)
    fading, steady = _Fading("fading", add_s1=True), _Always({"S0": 0.5}, name="steady")
    result = simulate(bars, [fading, steady], _cash_fallback(spreads), spreads, config)
    # S0 is held, so its collapsed edge does not force an exit; S1 is a new name, so the
    # gate keeps it out. The book stays exactly the always-invested half in S0.
    np.testing.assert_allclose(
        result.sleeve_daily["fading"], result.sleeve_daily["steady"], rtol=0, atol=1e-15
    )


def test_position_that_never_prices_again_stays_unresolved():
    rows, gone = 50, 30
    opens = _walk(rows, 2)
    opens[gone:, 0] = np.nan  # S0 stops trading while held and never returns
    bars = _bars(opens)
    spreads = {"S0": 2.0, "S1": 2.0}
    result = simulate(
        bars,
        [_Always({"S0": 0.5, "S1": 0.5})],
        _cash_fallback(spreads),
        spreads,
        BacktestConfig(first_allocation_rows=10),
    )
    assert result.unresolved_positions == {"always": ["S0"]}
    daily = result.sleeve_daily["always"]
    assert np.all(np.isfinite(daily))
    report = success_report(result, years=(2020, 2020), trials=125)
    assert report["unresolved_positions"] == 1


def test_success_report_stress_year_is_independent_of_the_criteria_window():
    """A holdout-style report (2023-2024) still measures 2022 from the full series."""
    sizes = {year: len(_sessions(year)) for year in (2022, 2023, 2024)}
    stress = np.full(sizes[2022], -0.001)
    result = _report_result(
        {
            2022: stress,
            2023: np.full(sizes[2023], 0.001),
            2024: np.full(sizes[2024], 0.001),
        }
    )
    report = success_report(result, years=(2023, 2024), stress_year=2022, trials=125)
    assert report["stress_year_pct"] == pytest.approx((np.prod(1 + stress) - 1) * 100)
    assert report["stress_year_pct"] < 0 < report["total_pct"]
    assert report["months_total"] == 24
    missing = success_report(result, years=(2023, 2024), stress_year=2021, trials=125)
    assert np.isnan(missing["stress_year_pct"])  # a year with no rows is not a number


def test_series_sleeve_returns_zero_for_missing_dates():
    sleeve = SeriesSleeve(
        "model",
        Horizon.DAYS,
        np.array(["2020-01-02", "2020-01-03", "2020-01-06"]),
        np.array([0.001, -0.002, 0.003]),
    )
    assert sleeve.daily_return("2020-01-03") == pytest.approx(-0.002)
    assert sleeve.daily_return("2020-01-04") == 0.0
    assert sleeve.daily_return("1999-01-01") == 0.0
    assert sleeve.exempt_from_edge_gate is True
    assert sleeve.hold == 1
    assert sleeve.targets(SleeveView(_bars(np.full((3, 1), 50.0)), 1)) == []
    with pytest.raises(ValueError, match="length"):
        SeriesSleeve("m", Horizon.DAYS, np.array(["2020-01-02"]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match="finite"):
        SeriesSleeve("m", Horizon.DAYS, np.array(["2020-01-02"]), np.array([np.nan]))
    with pytest.raises(ValueError, match="increasing"):
        SeriesSleeve(
            "m", Horizon.DAYS, np.array(["2020-01-03", "2020-01-02"]), np.array([0.1, 0.2])
        )


def test_simulate_blends_series_sleeve_by_weight():
    rows = 120
    bars = _bars(np.full((rows, 1), 50.0))
    rng = np.random.default_rng(3)
    series = 0.001 + 0.0005 * rng.standard_normal(rows)  # about 10 bp a day, mild noise
    sleeve = SeriesSleeve("model", Horizon.DAYS, bars.dates, series)
    spreads = {"S0": 2.0}
    result = simulate(
        bars,
        [sleeve],
        _cash_fallback(spreads),
        spreads,
        BacktestConfig(first_allocation_rows=30, rebalance_every=5),
    )
    booked = np.concatenate([[0.0], series[:-1]])  # each value lands on the next row
    np.testing.assert_array_equal(result.sleeve_daily["model"], booked)
    date_row = {d: r for r, d in enumerate(result.dates)}
    weight = np.zeros(rows)  # weight applied at each row, as decided on an earlier date
    for date, weights, _ in result.weights_by_date:
        weight[date_row[date] + 1 :] = weights["model"]
    assert weight[-1] > 0.0  # the allocator did fund the sleeve
    # The cash fallback earns nothing, so the portfolio is exactly weight * series: the
    # backtester adds no cost or book accounting of its own to a series sleeve.
    np.testing.assert_allclose(result.portfolio_daily, weight * booked, atol=1e-15)
    assert result.unresolved_positions == {}


def test_series_sleeve_allocator_sees_only_past():
    rows, late = 120, 20
    bars = _bars(np.full((rows, 1), 50.0))
    series = np.zeros(rows)
    series[rows - late :] = 0.02  # positive only in the final rows
    sleeve = SeriesSleeve("late", Horizon.DAYS, bars.dates, series)
    spreads = {"S0": 2.0}
    result = simulate(
        bars,
        [sleeve],
        _cash_fallback(spreads),
        spreads,
        BacktestConfig(first_allocation_rows=10, rebalance_every=1),
    )
    date_row = {d: r for r, d in enumerate(result.dates)}
    weight_at = {date_row[d]: w["late"] for d, w, _ in result.weights_by_date}
    first_gain = rows - late + 1  # the value dated row `rows - late` lands on the next row
    assert all(weight_at[r] == 0.0 for r in weight_at if r < first_gain)
    assert weight_at[first_gain] > 0.0  # funded the moment the gain has been realised
    assert np.all(result.portfolio_daily[: first_gain + 1] == 0.0)


def test_series_sleeve_evidence_starts_at_first_covered_date(monkeypatch):
    rows, start = 120, 60
    bars = _bars(np.full((rows, 1), 50.0))
    rng = np.random.default_rng(5)
    series = 0.001 + 0.0005 * rng.standard_normal(rows - start)
    sleeve = SeriesSleeve("short", Horizon.DAYS, bars.dates[start:], series)
    seen: list[np.ndarray] = []
    real_allocate = backtest.allocate

    def spy(evidence, config, seed):
        seen.append(np.array(evidence["short"].validation_daily))
        return real_allocate(evidence, config, seed=seed)

    monkeypatch.setattr(backtest, "allocate", spy)
    spreads = {"S0": 2.0}
    result = simulate(
        bars,
        [sleeve],
        _cash_fallback(spreads),
        spreads,
        BacktestConfig(first_allocation_rows=10, rebalance_every=1),
    )
    assert np.all(result.sleeve_daily["short"][: start + 1] == 0.0)
    np.testing.assert_array_equal(result.sleeve_daily["short"][start + 1 :], series[:-1])
    for row, evidence in zip(range(10, rows - 1), seen, strict=True):
        # No zeros before the series exists; entries start where the first value lands.
        np.testing.assert_array_equal(evidence, series[: max(row - start, 0)])


def test_series_value_lands_on_the_row_after_its_date(monkeypatch):
    """A value dated d is realised after open row(d) (close d or open d+1), so it is the
    return of row(d) + 1 and the allocator deciding at row(d) must not see it."""
    rows, at = 40, 20
    bars = _bars(np.full((rows, 1), 50.0))
    series = np.zeros(rows)
    series[at] = 0.05  # one overnight-style value dated bars.dates[at]
    sleeve = SeriesSleeve("night", Horizon.OVERNIGHT, bars.dates, series)
    seen: dict[int, np.ndarray] = {}
    real_allocate = backtest.allocate
    calls = iter(range(5, rows - 1))

    def spy(evidence, config, seed):
        seen[next(calls)] = np.array(evidence["night"].validation_daily)
        return real_allocate(evidence, config, seed=seed)

    monkeypatch.setattr(backtest, "allocate", spy)
    spreads = {"S0": 2.0}
    result = simulate(
        bars,
        [sleeve],
        _cash_fallback(spreads),
        spreads,
        BacktestConfig(first_allocation_rows=5, rebalance_every=1),
    )
    daily = result.sleeve_daily["night"]
    assert daily[at + 1] == pytest.approx(0.05)
    assert np.count_nonzero(daily) == 1
    # Evidence starts at the shifted row of the first value (dates[0] maps to row 1).
    assert len(seen[5]) == 5  # rows 1..5
    assert not np.any(seen[at])  # deciding at row(d): the value is not yet realised
    assert seen[at + 1][-1] == pytest.approx(0.05)


def test_series_shift_drops_values_outside_the_bar_rows():
    dates = _dates(5, "2020-01-02")
    sleeve = SeriesSleeve(
        "m",
        Horizon.INTRADAY,
        np.array(["2019-12-31", dates[1], dates[4]]),
        np.array([0.3, 0.01, 0.2]),
    )
    shifted = sleeve.shift_to_next_row(dates)
    # Before the first row: no interval to land in. The final row's value has no next row.
    np.testing.assert_array_equal(np.isnan(shifted), [True, True, False, True, True])
    assert shifted[2] == pytest.approx(0.01)


class _RoundTrips:
    """Test sleeve: buy S0 after the closes in `buys`, sell it after the closes in `sells`."""

    name = "trips"
    horizon = Horizon.DAYS
    hold = 1

    def __init__(self, buys: set[int], sells: set[int]):
        self.buys, self.sells = buys, sells

    def targets(self, view: SleeveView) -> list[Target]:
        if view.row in self.buys:
            return [Target("S0", 1.0, 1e6)]
        if view.row in self.sells:
            return [Target("S0", 0.0, 1e6)]
        return []


def test_backtest_costs_match_harness_on_split_bars(monkeypatch):
    bars = split_bars(rows=9, split_row=4)  # traded 100 on rows 0-3, 25 from row 4
    spreads = {"S0": 0.0}  # the half-cent floor sets the whole spread
    gated: list[dict[str, float]] = []  # the prices of every gate call, in order

    def recording_gate(targets, prices, half_spreads, k):
        gated.append(dict(prices))
        return edge_gate(targets, prices, half_spreads, k)

    monkeypatch.setattr(backtest, "edge_gate", recording_gate)
    # Decide after rows 0 and 4, fill at rows 1 and 5; sell after rows 1 and 5.
    sleeve = _RoundTrips(buys={0, 4}, sells={1, 5})
    config = BacktestConfig(first_allocation_rows=2)
    result = simulate(bars, [sleeve], _cash_fallback(spreads), spreads, config)
    costs = per_row_costs(bars, np.array([0.0]), 1.0)[:, 0]
    assert costs[1] == pytest.approx((floor_bp(100.0) + 1.0) / 1e4)  # traded, not adjusted
    assert costs[5] == pytest.approx((floor_bp(25.0) + 1.0) / 1e4)
    daily = result.sleeve_daily["trips"]
    for buy, sell in ((1, 2), (5, 6)):
        realised = 1 - (1 + daily[buy]) * (1 + daily[sell])  # flat prices: all of it is cost
        assert realised == pytest.approx(1 - (1 - costs[sell]) / (1 + costs[buy]), abs=1e-15)
        assert realised == pytest.approx(2 * costs[buy], rel=1e-3)  # 2c / (1 + c)
    # The gate's estimate at each decision equals two harness sides at that session.
    rows = [0, 1, 4, 5]  # the rows whose targets reached the gate
    assert len(gated) == len(rows)
    for row, prices in zip(rows, gated, strict=True):
        assert prices["S0"] == pytest.approx(ADJUSTED * bars.factors[row, 0])
        gate_cost = round_trip_cost_bps(0.0, prices["S0"]) / 1e4
        assert gate_cost == pytest.approx(2 * costs[row])


def test_round_trip_held_across_the_split_costs_each_leg_at_its_own_factor():
    bars = split_bars(rows=9, split_row=4)  # factor 4 (traded 100) on rows 0-3, 1 from row 4
    spreads = {"S0": 0.0}  # the half-cent floor sets the whole spread
    # Decide after row 2 (fill at row 3, before the split) and sell after row 3 (fill at row
    # 4, the split session): the position is held across the split.
    sleeve = _RoundTrips(buys={2}, sells={3})
    config = BacktestConfig(first_allocation_rows=2)
    result = simulate(bars, [sleeve], _cash_fallback(spreads), spreads, config)
    entry = (floor_bp(100.0) + 1.0) / 1e4  # row 3: factor 4
    exit_ = (floor_bp(25.0) + 1.0) / 1e4  # row 4: factor 1
    assert bars.factors[3, 0] == 4.0 and bars.factors[4, 0] == 1.0
    daily = result.sleeve_daily["trips"]
    realised = 1 - (1 + daily[3]) * (1 + daily[4])  # flat adjusted prices: all of it is cost
    assert realised == pytest.approx(1 - (1 - exit_) / (1 + entry), abs=1e-15)
    # Neither the entry's factor nor the exit's priced both legs.
    assert realised != pytest.approx(1 - (1 - entry) / (1 + entry), abs=1e-9)
    assert realised != pytest.approx(1 - (1 - exit_) / (1 + exit_), abs=1e-9)
