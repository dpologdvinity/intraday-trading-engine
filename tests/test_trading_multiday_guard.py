"""Tests for the multi-day drawdown guard and its use by the portfolio runner.

The guard tests are pure. The runner tests use the synthetic fake exchange of
`tests/test_trading_portfolio_runner.py` and take the shared account lock, so run them one
file at a time (about 10 s each).
"""

from collections import deque
from decimal import Decimal

import pytest
from test_trading_overnight import DAY1, DAY2, Clock, Exchange
from test_trading_portfolio_runner import (
    CONFIG,
    MINUTE,
    PRE_OPEN,
    PROBATION_SERIES,
    _bought_on_day_one,
    make,
    quotes,
    rows,
    run,
    write_series,
)

from hft.trading.budget import AccountGuard
from hft.trading.multiday_guard import HALT, MultiDayGuard

HIGH_PEAK = {
    "equities": ["1.20"],
    "halted": None,
    "halt_peak": None,
    "last_session": "2025-01-03",
}


def feed(guard, equities, start=1):
    return [guard.observe(f"s{start + i}", Decimal(str(e))) for i, e in enumerate(equities)]


def test_halts_at_the_limit_inclusive():
    guard = MultiDayGuard(0.08)
    assert feed(guard, [100, 100, 93, 92]) == [None, None, None, HALT]
    assert guard.halted == HALT


def test_never_halts_above_the_limit_or_on_a_rising_curve():
    guard = MultiDayGuard(0.08)
    assert feed(guard, [100, 101, 110, 102.5, 111]) == [None] * 5


def test_releases_only_on_a_strict_new_high_above_the_halt_peak():
    guard = MultiDayGuard(0.10)
    results = feed(guard, [100, 90, 95, 99, 100, 101])
    assert results == [None, HALT, HALT, HALT, HALT, None]  # 100 only ties the halt peak
    assert guard.halt_peak is None


def test_ageing_alone_never_releases_a_flat_halted_sleeve():
    guard = MultiDayGuard(0.10)
    assert guard.observe("s0", Decimal(100)) is None
    for n in range(1, 200):  # flat at 85 long after the 100 left the 60-session window
        assert guard.observe(f"s{n}", Decimal(85)) == HALT
    assert max(guard.equities) == Decimal(85)
    assert guard.observe("s200", Decimal(100)) == HALT  # back to the old peak: still not above
    assert guard.observe("s201", Decimal("100.01")) is None


def test_a_halt_peak_survives_restore_and_a_non_positive_index_halts():
    guard = MultiDayGuard(0.10)
    feed(guard, [100, 85])
    again = MultiDayGuard(0.10)
    again.restore(guard.to_state())
    assert again.halt_peak == Decimal(100)
    assert again.observe("s9", Decimal(100)) == HALT
    ruined = MultiDayGuard(0.10)
    assert feed(ruined, [1, 0, -0.5, 2]) == [None, HALT, HALT, None]  # never raises


def test_the_same_session_is_never_counted_twice():
    guard = MultiDayGuard(0.10)
    assert guard.observe("a", Decimal(100)) is None
    assert guard.observe("a", Decimal(50)) is None  # a restart re-observing: ignored
    assert list(guard.equities) == [Decimal(100)]
    assert guard.observe("b", Decimal(90)) == HALT
    assert guard.observe("b", Decimal(200)) == HALT


def test_restores_across_a_restart():
    guard = MultiDayGuard(0.10)
    feed(guard, [100, 95, 89])
    state = guard.to_state()
    assert state["halted"] == HALT and state["last_session"] == "s3"
    again = MultiDayGuard(0.10)
    again.restore(state)
    assert again.halted == HALT and again.equities == deque(guard.equities)
    assert again.observe("s3", Decimal(1000)) == HALT  # the saved session is not re-counted
    assert again.observe("s4", Decimal(101)) is None  # a strict new high clears it


def test_to_state_is_plain_json():
    import json

    guard = MultiDayGuard(0.1, window=5)
    feed(guard, [1, 2])
    state = json.loads(json.dumps(guard.to_state()))
    assert state["equities"] == ["1", "2"] and state["halt_peak"] is None


def test_invalid_settings_are_rejected():
    for limit in (0, 1, -0.1, 1.5):
        with pytest.raises(ValueError):
            MultiDayGuard(limit)
    with pytest.raises(ValueError):
        MultiDayGuard(0.1, window=0)


def test_account_guard_can_leave_the_drawdown_latch_off():
    guard = AccountGuard(1000, daily_loss=0.02, max_drawdown=0.05, latch_drawdown=False)
    guard.start_session(Decimal(1000))
    assert guard.observe(Decimal(1000)) is None
    guard.start_session(Decimal(940))  # a new day after a 6% fall: only the daily loss counts
    assert guard.observe(Decimal(935)) is None
    assert guard.observe(Decimal(920)) == "account_daily_loss"
    guard.start_session(Decimal(920))
    assert guard.halted is None and guard.latched is None
    stale = {
        "day_start": "1000",
        "peak": "1000",
        "latched": "account_drawdown",
        "halted": "account_drawdown",
    }
    guard.restore(stale)
    assert guard.latched is None and guard.halted is None


# --- through the portfolio runner -----------------------------------------------------------


def test_a_halted_sleeve_buys_nothing_and_another_sleeve_is_unaffected(tmp_path):
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange)
    assert set(runner.multiday) == {"momentum", "fallback"}
    assert runner.guard.latch_drawdown is False  # every traded sleeve is multi-day
    assert runner.multiday["momentum"].limit == Decimal("0.08")
    assert runner.multiday["fallback"].limit == Decimal("0.10")
    runner.multiday["momentum"].restore(HIGH_PEAK)  # the index starts at 1, 17% under 1.20
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert exchange.posts == []  # momentum would buy AAPL: its entry is blocked
    assert runner.multiday["momentum"].halted == HALT
    assert runner.multiday["fallback"].halted is None
    saved = broker.extra["portfolio"]["multiday"]
    assert saved["momentum"]["guard"]["halted"] == HALT
    assert saved["fallback"]["guard"]["halted"] is None
    halts = [r for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "halt"]
    assert [r["reason"] for r in halts] == [HALT]
    assert not [r for r in rows(tmp_path, "fallback", "AAPL") if r["event"] == "halt"]


def test_an_unhalted_sleeve_still_buys(tmp_path):
    _, exchange = _bought_on_day_one(tmp_path)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]


def test_a_halt_never_blocks_exits(tmp_path):
    clock, exchange = _bought_on_day_one(tmp_path)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.multiday["momentum"].restore(HIGH_PEAK)
    runner.state["weights"]["momentum"] = 0.0  # defunded: the holding must be sold
    summary = run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert runner.multiday["momentum"].halted == HALT
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy"), ("AAPL", "sell")]
    assert Decimal(summary["momentum/AAPL"]["position"]) == 0


def test_the_halt_and_history_survive_a_restart(tmp_path):
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.multiday["momentum"].restore(HIGH_PEAK)
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    clock.now = DAY1.open_ns + 31 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange)  # restart in the same session
    guard = runner.multiday["momentum"]
    assert guard.halted == HALT and guard.last_session == "2025-01-06"
    assert list(guard.equities) == [Decimal("1.20"), Decimal(1)]
    run(broker, runner, DAY1.open_ns + 40 * MINUTE)
    assert list(runner.multiday["momentum"].equities) == [Decimal("1.20"), Decimal(1)]  # once
    assert exchange.posts == []
    clock.now = DAY2.open_ns - 90 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange)
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert len(runner.multiday["momentum"].equities) == 3
    assert exchange.posts == []  # still halted: the index never rose back to a new high


def test_the_index_follows_profit_over_the_capital_of_the_last_mark(tmp_path):
    clock, exchange = _bought_on_day_one(tmp_path)

    def fallen(symbol, at):  # AAPL gaps from 75 to 60 before the next session
        return Decimal(60) if symbol == "AAPL" else quotes(symbol, at)

    broker, runner, _ = make(tmp_path, clock, exchange, prices=fallen)
    first = runner.state["multiday"]["momentum"]
    assert Decimal(first["index"]) == 1 and Decimal(first["profit"]) == 0
    capital = Decimal(first["capital"])
    runner.state["weights"]["momentum"] = 0.2  # a resize between marks must not count
    run(broker, runner, DAY2.open_ns + 5 * MINUTE)
    second = runner.state["multiday"]["momentum"]
    profit = Decimal(second["profit"])
    assert profit < 0
    assert Decimal(second["index"]) == 1 + profit / capital
    assert list(runner.multiday["momentum"].equities) == [Decimal(1), Decimal(second["index"])]


def test_a_strict_new_high_releases_the_halt_and_journals_it(tmp_path):
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.multiday["momentum"].restore(
        {"equities": ["0.9"], "halted": HALT, "halt_peak": "0.95", "last_session": "2025-01-03"}
    )
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)  # the index 1 is above the halt peak
    assert runner.multiday["momentum"].halted is None
    released = [r for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "release"]
    assert len(released) == 1 and released[0]["reason"] == HALT
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]  # entries resume


def test_a_non_positive_index_halts_with_a_quality_row_and_does_not_raise(tmp_path):
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.state["multiday"]["momentum"] = {
        "guard": runner.multiday["momentum"].to_state(),
        "index": "0",
        "profit": "0",
        "capital": "100",
    }
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert runner.multiday["momentum"].halted == HALT
    assert runner.state["marked"] == "2025-01-06"  # the mark was saved
    assert exchange.posts == []
    notes = [r for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "quality"]
    assert any("multi-day index of momentum" in r["reason"] for r in notes)


def test_the_denominator_is_the_larger_of_capital_and_held_value(tmp_path):
    clock, exchange = _bought_on_day_one(tmp_path)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.state["weights"]["momentum"] = 0.0  # capital 0, yet AAPL is still held
    run(broker, runner, DAY2.open_ns + 5 * MINUTE)
    saved = runner.state["multiday"]["momentum"]
    assert Decimal(saved["capital"]) > 0  # the held AAPL, not the zero capital


def test_a_config_without_a_limit_for_a_traded_sleeve_is_rejected(tmp_path):
    from hft.trading.portfolio_config import load_config

    path = tmp_path / "missing.toml"
    path.write_text(CONFIG.replace("fallback = 0.10\n", ""))
    with pytest.raises(ValueError, match="needs a limit for the traded sleeve 'fallback'"):
        load_config(path, root=tmp_path)
