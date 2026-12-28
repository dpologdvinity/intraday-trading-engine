"""Tests for the daily-tranche momentum and accruals sleeves (synthetic data)."""

import math

import numpy as np
import pytest

from hft.ideas.signals import Bars, _lookback_return
from hft.ml.fundamentals import FiscalYear
from hft.portfolio.backtest import BacktestConfig, simulate
from hft.portfolio.factors import FactorSource
from hft.portfolio.sleeve import SleeveView
from hft.portfolio.sleeves.accruals import AccrualsSleeve
from hft.portfolio.sleeves.fallback import FallbackSleeve
from hft.portfolio.sleeves.tranche import TrancheAccrualsSleeve, TrancheMomentumSleeve


def _bars(closes: np.ndarray, start: str = "2023-01-02") -> Bars:
    rows, count = closes.shape
    first = np.datetime64(start)
    days = np.arange(first, first + np.timedelta64(rows * 2 + 7, "D"))
    dates = np.array([str(d) for d in days[np.is_busday(days)][:rows]])
    return Bars(
        dates=dates,
        opens=closes.copy(),
        highs=closes.copy(),
        lows=closes.copy(),
        closes=closes,
        volumes=np.ones_like(closes),
        symbols=tuple(f"S{i}" for i in range(count)),
    )


def _drift(rows: int, count: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    drift = np.linspace(-0.002, 0.003, count)
    return 100.0 * np.exp(np.cumsum(rng.normal(drift, 0.01, (rows, count)), axis=0))


def _weights(targets) -> dict[str, float]:
    return {t.symbol: t.weight for t in targets}


def test_tranche_enters_next_open_and_exits_after_hold_sessions():
    bars = _bars(_drift(30, 4))
    sleeve = TrancheMomentumSleeve(top=2, lookback=4, skip=1, hold=3)
    sets = [set(_weights(sleeve.targets(SleeveView(bars, r)))) for r in range(30)]
    first = next(r for r, s in enumerate(sets) if s)
    assert first == 5  # needs row r - skip - lookback >= 0
    assert all(not s for s in sets[:first])
    # Tranche decided at `first` is in the targets for first .. first + hold - 1; nothing
    # about it is visible before `first`, and fills at opens[first + 1] by backtester timing.
    # It leaves the list at first + hold: the single-tranche weight 1/(hold*top) disappears.
    solo = sleeve.turnover[first]
    assert solo == pytest.approx(1 / 3)  # first row: sum of new weights = 1/hold
    fresh = TrancheMomentumSleeve(top=2, lookback=4, skip=1, hold=3)
    for r in range(first + 3 + 1):
        out = fresh.targets(SleeveView(bars, r))
    # four live-or-expired rows later the first tranche is gone: only 3 tranches remain
    assert sum(_weights(out).values()) == pytest.approx(1.0)
    ages = fresh._book._tranches
    assert [t[0] for t in ages] == [first + 1, first + 2, first + 3]


def test_weights_sum_to_live_tranches_over_hold():
    closes = (1.0 + 0.01 * np.arange(1, 5))[None, :] ** np.arange(30)[:, None]
    bars = _bars(closes)  # same ranking every day: the same two names in every tranche
    sleeve = TrancheMomentumSleeve(top=2, lookback=4, skip=1, hold=4)
    totals = []
    for r in range(30):
        targets = sleeve.targets(SleeveView(bars, r))
        totals.append(sum(t.weight for t in targets))
        if targets:
            assert max(t.weight for t in targets) <= 1.0
    for r in range(5, 9):
        assert totals[r] == pytest.approx((r - 4) / 4)  # k live tranches -> k / hold
    assert totals[9] == pytest.approx(1.0) and totals[29] == pytest.approx(1.0)
    final = _weights(sleeve.targets(SleeveView(bars, 29)))
    assert final == {"S3": pytest.approx(0.5), "S2": pytest.approx(0.5)}  # summed over tranches


def test_momentum_score_matches_harness_lookback_return():
    closes = _drift(160, 12, seed=3)
    bars = _bars(closes)
    score = _lookback_return(closes, 126, 21)
    sleeve = TrancheMomentumSleeve(top=3, hold=1)  # hold 1: targets are exactly today's tranche
    for r in (147, 150, 159):
        picks = _weights(sleeve.targets(SleeveView(bars, r)))
        expected = np.argsort(-score[r + 1 if r + 1 < 160 else r], kind="stable")[:3]
        if r + 1 < 160:
            assert set(picks) == {f"S{i}" for i in expected}
    # Row 159 has no row 160 in the array: compare with a padded copy instead.
    padded = np.vstack([closes, closes[-1:]])
    score = _lookback_return(padded, 126, 21)
    expected = np.argsort(-score[160], kind="stable")[:3]
    assert set(picks) == {f"S{i}" for i in expected}


def test_no_tranche_without_enough_scored_names():
    closes = _drift(40, 4)
    closes[:, 2:] = np.nan  # only 2 scored names
    bars = _bars(closes)
    sleeve = TrancheMomentumSleeve(top=3, lookback=4, skip=1, hold=3)
    for r in range(40):
        assert sleeve.targets(SleeveView(bars, r)) == []
    assert sleeve.turnover == [0.0] * 40


def _fiscal(accrual: float) -> FiscalYear:
    nan = math.nan
    values = {"revenue": nan, "cogs": nan, "gross_profit": nan, "assets": 100.0,
              "net_income": accrual, "cfo": 0.0}  # fmt: skip
    return FiscalYear("2022-09-30", "2022-12-01", "0001", values, 90.0)


def test_accruals_ranking_matches_monthly_sleeve_on_month_start():
    bars = _bars(np.full((60, 30), 100.0))
    source = FactorSource({f"S{i}": [_fiscal(float(i))] for i in range(30)})
    monthly = AccrualsSleeve(source)
    start = next(r for r in range(1, 60) if bars.dates[r][:7] != bars.dates[r - 1][:7])
    expected = monthly.targets(SleeveView(bars, start))
    tranche = TrancheAccrualsSleeve(source, hold=63)
    got = tranche.targets(SleeveView(bars, start))
    assert {t.symbol for t in got} == {t.symbol for t in expected}
    assert len(got) == 25
    assert all(t.weight == pytest.approx(1 / (63 * 25)) for t in got)
    # Fewer than 5 ranked names: no new tranche, the live ones continue.
    sparse = TrancheAccrualsSleeve(FactorSource({"S0": [_fiscal(1.0)]}), hold=3)
    assert sparse.targets(SleeveView(bars, 5)) == []


def test_accruals_live_tranches_continue_when_unranked():
    bars = _bars(np.full((40, 30), 100.0))
    source = FactorSource({f"S{i}": [_fiscal(float(i))] for i in range(30)})
    sleeve = TrancheAccrualsSleeve(source, hold=5)
    assert sleeve.targets(SleeveView(bars, 20))
    sleeve.replace_source(FactorSource({}))  # nothing ranked from now on
    assert sum(t.weight for t in sleeve.targets(SleeveView(bars, 21))) == pytest.approx(1 / 5)
    assert sleeve.targets(SleeveView(bars, 25)) == []  # tranche decided at 20 expired at 25


def test_turnover_recorded():
    bars = _bars((1.0 + 0.01 * np.arange(1, 5))[None, :] ** np.arange(30)[:, None])
    sleeve = TrancheMomentumSleeve(top=2, lookback=4, skip=1, hold=2)
    for r in range(12):
        sleeve.targets(SleeveView(bars, r))
    assert len(sleeve.turnover) == 12
    assert sleeve.turnover[:5] == [0.0] * 5
    assert sleeve.turnover[5] == pytest.approx(0.5)  # first tranche: sum of new weights
    assert sleeve.turnover[6] == pytest.approx(0.5)  # second tranche adds 1/hold
    assert sleeve.turnover[7] == pytest.approx(0.0)  # first leaves, third joins: same names
    with pytest.raises(ValueError):
        sleeve.targets(SleeveView(bars, 3))


def test_backtest_integration():
    bars = _bars(_drift(120, 6, seed=1), start="2022-01-03")
    spreads = {s: 2.0 for s in bars.symbols}
    sleeve = TrancheMomentumSleeve(top=2, lookback=10, skip=2, hold=3)
    result = simulate(
        bars,
        [sleeve],
        FallbackSleeve(spreads, names=2, trend_window=5),
        spreads,
        BacktestConfig(first_allocation_rows=20, rebalance_every=5),
    )
    daily = result.sleeve_daily["tranche_momentum"]
    assert np.isfinite(daily).all() and np.any(daily != 0.0)
