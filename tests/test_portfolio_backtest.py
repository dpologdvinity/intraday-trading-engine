"""Tests for the nested walk-forward portfolio backtester and its success report."""

import numpy as np
import pytest

from hft.ideas.harness import per_row_costs
from hft.ideas.signals import Bars
from hft.ml.evaluate import TRADING_DAYS, deflated_sharpe
from hft.portfolio.allocator import AllocatorConfig
from hft.portfolio.backtest import BacktestConfig, BacktestResult, simulate, success_report
from hft.portfolio.sleeve import Horizon, SleeveView, Target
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


def _report_result(daily_by_year: dict[int, np.ndarray]) -> BacktestResult:
    """A hand-made result: business days of each year, in order."""
    dates, daily = [], []
    for year, values in daily_by_year.items():
        year_dates = [d for d in _dates(270, f"{year}-01-01") if d.startswith(str(year))]
        dates.extend(year_dates[: len(values)])
        daily.extend(values[: len(year_dates)])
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

    days_2023 = len([d for d in _dates(270, "2023-01-01") if d.startswith("2023")])
    days_2024 = len([d for d in _dates(270, "2024-01-01") if d.startswith("2024")])
    good = steady(days_2023 + days_2024)
    good[50] = -0.10  # inside block 2 (rows 42..62): one losing month, a 10% drawdown
    stress = steady(260)
    result = _report_result({2022: stress, 2023: good[:days_2023], 2024: good[days_2023:]})
    report = success_report(result, trials=125)

    total_blocks = (days_2023 + days_2024) // 21
    assert report["months_total"] == total_blocks
    assert report["months_positive"] == total_blocks - 1
    assert report["total_pct"] == pytest.approx((np.prod(1 + good) - 1) * 100)
    years = (days_2023 + days_2024) / TRADING_DAYS
    assert report["annualized_pct"] == pytest.approx((np.prod(1 + good) ** (1 / years) - 1) * 100)
    assert report["stress_year_pct"] == pytest.approx((np.prod(1 + stress) - 1) * 100)
    sharpe = good.mean() / good.std(ddof=1) * np.sqrt(TRADING_DAYS)
    assert report["sharpe"] == pytest.approx(sharpe)
    assert report["deflated_sharpe"] == pytest.approx(deflated_sharpe(sharpe, 125, len(good)))
    assert report["max_drawdown_pct"] == pytest.approx(10.0)
    assert report["holding_total_pct"] == pytest.approx((1.0005 ** len(good) - 1) * 100)
    assert report["fallback_total_pct"] == 0.0
    assert report["deflated_sharpe"] > 0.5
    assert report["passed"] is True

    losing_stress = _report_result({2022: -stress, 2023: good[:days_2023], 2024: good[days_2023:]})
    assert success_report(losing_stress, trials=125)["passed"] is False

    few_months = good.copy()
    for block in range(5):  # five losing months leave fewer than 20 positive
        few_months[block * 21 + 3] = -0.10
    choppy = _report_result(
        {2022: stress, 2023: few_months[:days_2023], 2024: few_months[days_2023:]}
    )
    assert success_report(choppy, trials=125)["months_positive"] < 20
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
