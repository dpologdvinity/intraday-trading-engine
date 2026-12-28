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
    totals = []
    for r in range(first + 3 + 1):
        out = fresh.targets(SleeveView(bars, r))
        totals.append(sum(t.weight for t in out))
    # Live tranches: 1, 2, 3 then the first expires at first + hold and a new one joins, so
    # the total stays at 3 / hold (public behaviour: the aggregate weight sequence).
    assert totals[first : first + 4] == pytest.approx([1 / 3, 2 / 3, 1.0, 1.0])
    assert sum(_weights(out).values()) == pytest.approx(1.0)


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
    expired = sleeve.targets(SleeveView(bars, 25))  # tranche decided at 20 expired at 25
    assert len(expired) == 25 and all(t.weight == 0.0 for t in expired)  # sell, not keep
    assert sleeve.targets(SleeveView(bars, 26)) == []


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


def _bt(bars, sleeves, spreads=None, k=2.0):
    spreads = spreads or {s: 1.0 for s in bars.symbols}
    return simulate(
        bars,
        sleeves,
        FallbackSleeve(spreads, names=2, trend_window=5),
        spreads,
        BacktestConfig(k=k),
    )


def test_backtest_integration():
    bars = _bars(_drift(120, 6, seed=1), start="2022-01-03")
    sleeve = TrancheMomentumSleeve(top=2, lookback=10, skip=2, hold=3)
    result = _bt(bars, [sleeve])
    daily = result.sleeve_daily["tranche_momentum"]
    assert np.isfinite(daily).all()
    # First tranche is decided at row 12 (needs row r - skip - lookback >= 0) and fills at
    # opens[13], so the first non-zero day is the fill row.
    assert int(np.flatnonzero(daily)[0]) == 13


def _single_tranche_bars(rows: int = 14) -> Bars:
    """S0/S1 have a close only at rows 0 and 2, so exactly one tranche forms (decided at
    row 2); opens exist everywhere so the fills work. S0/S1 rise 1% a day, S2 is flat."""
    t = np.arange(rows)
    opens = np.column_stack([100.0 * 1.01**t, 100.0 * 1.01**t, np.full(rows, 100.0)])
    closes = opens.copy()
    closes[:, :2] = np.nan
    closes[[0, 2], :2] = opens[[0, 2], :2]
    return _bars(opens)._replace(closes=closes)


def test_single_tranche_exit_timing_and_book_is_emptied():
    bars = _single_tranche_bars()
    sleeve = TrancheMomentumSleeve(top=2, hold=3, lookback=2, skip=0)
    daily = _bt(bars, [sleeve]).sleeve_daily["tranche_momentum"]
    # Decided at row 2, bought at opens[3], held while the weight 1/hold = 1/3 is invested,
    # sold at opens[2 + 3 + 1] = opens[6].
    assert daily[:3].tolist() == [0.0, 0.0, 0.0]
    assert -1e-3 < daily[3] < 0  # the entry cost only
    for row in (4, 5, 6):
        assert daily[row] == pytest.approx(0.01 / 3, abs=2e-4)
    assert daily[6] < daily[5]  # the exit cost lands on the sell row
    # Nothing is held after the sell: the empty list on the next row must not keep a book.
    assert daily[7:].tolist() == [0.0] * 7


def test_expired_tranche_is_sold_even_when_no_tranche_is_live():
    sleeve = TrancheMomentumSleeve(top=2, hold=3, lookback=2, skip=0)
    bars = _single_tranche_bars()
    rows = [sleeve.targets(SleeveView(bars, r)) for r in range(8)]
    assert [bool(x) for x in rows] == [False, False, True, True, True, True, False, False]
    assert {t.symbol for t in rows[5]} == {"S0", "S1"}
    assert all(t.weight == 0.0 for t in rows[5])
    assert rows[6] == []  # afterwards the empty list is just "nothing to do"


def test_gated_name_stays_out_until_it_passes_and_others_keep_their_weights():
    rows = 24
    t = np.arange(rows)
    prices = np.column_stack([1.1**t, 100.0 * 1.05**t, np.full(rows, 100.0), np.full(rows, 100.0)])
    bars = _bars(prices)
    spreads = {"S0": 10.0, "S1": 1.0, "S2": 1.0, "S3": 1.0}
    kwargs = {"top": 2, "hold": 3, "lookback": 2, "skip": 0}
    daily = _bt(bars, [TrancheMomentumSleeve(**kwargs)], spreads).sleeve_daily["tranche_momentum"]
    ungated = TrancheMomentumSleeve(**kwargs)
    w1 = [_weights(ungated.targets(SleeveView(bars, r))).get("S1", 0.0) for r in range(rows)]
    # Gate at k=2: S0 (10 bp half-spread, half-cent floor above that below $3.17) is out until its
    # close reaches about $3.17 at row 13; its entry is then decided at row 13, filled at 14.
    first_pass = int(np.flatnonzero(bars.closes[:, 0] >= 3.2)[0])
    assert first_pass == 13
    for row in range(4, first_pass + 1):  # positions after the fill at row - 1 = tranche r - 2
        assert daily[row] == pytest.approx(0.05 * w1[row - 2], abs=3e-4), row
    # Once S0 passes, its 10% a day rise adds to the sleeve.
    # Its first fill is at first_pass + 1 (day 14, entry cost); day 15 holds it.
    assert daily[first_pass + 2] > 0.05 * w1[first_pass] + 0.003


def test_accruals_day_without_a_tranche_keeps_live_tranches_in_the_backtest(monkeypatch):
    rows = 14
    prices = np.repeat(100.0 * 1.01 ** np.arange(rows)[:, None], 30, axis=1)
    bars = _bars(prices)

    def picks(self, view):  # ranked only on rows 2 and 3
        return np.arange(25) if view.row in (2, 3) else np.array([], dtype=int)

    monkeypatch.setattr(AccrualsSleeve, "picks", picks)
    sleeve = TrancheAccrualsSleeve(FactorSource({}), top=25, hold=3)
    daily = _bt(bars, [sleeve]).sleeve_daily["tranche_accruals"]
    # Tranches r=2 (rows 2-4) and r=3 (rows 3-5). Invested after the fill at row f: the
    # weight of the targets decided at row f - 1. Rows 4 and 5 decide nothing; nothing sells.
    expected = {4: 1 / 3, 5: 2 / 3, 6: 2 / 3, 7: 1 / 3, 8: 0.0}
    for row, weight in expected.items():
        assert daily[row] == pytest.approx(0.01 * weight, abs=3e-4), row
    assert daily[9:].tolist() == [0.0] * 5
