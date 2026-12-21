"""Tests for scripts/recovery_study.py: episode counting, equity curves, the guard rule."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.signals import Bars

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "recovery_study.py"


def _module():
    spec = importlib.util.spec_from_file_location("recovery_study", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _curve(*segments: tuple[float, int]) -> np.ndarray:
    """Piecewise-linear curve: start at 1.0, then move to each (level, rows) in turn."""
    out = [1.0]
    for level, rows in segments:
        out.extend(np.linspace(out[-1], level, rows + 1)[1:])
    return np.array(out)


def _bars(opens: np.ndarray) -> Bars:
    days, names = opens.shape
    dates = np.arange(
        np.datetime64("2016-01-04"), np.datetime64("2016-01-04") + np.timedelta64(days, "D")
    ).astype(str)
    return Bars(
        dates, opens, opens, opens, opens, np.ones_like(opens), tuple(f"S{i}" for i in range(names))
    )


def test_recovery_table_counts_episode_once():
    module = _module()
    # 10% dip reached at row 10 (1.0 -> 0.9 over 10 rows), back at the peak 30 rows later.
    equity = _curve((0.9, 10), (1.0, 30), (1.0, 5))
    table = module.recovery_table(equity, [0.10], [20, 60])
    assert table[(0.10, 60)] == (1, 1)
    assert table[(0.10, 20)] == (1, 0)  # 30 rows from first reaching 10% is beyond 20


def test_recovery_table_ignores_shallower_depths():
    module = _module()
    equity = _curve((0.95, 5), (1.0, 5), (1.0, 3))  # only a 5% dip
    table = module.recovery_table(equity, [0.05, 0.10], [60])
    assert table[(0.05, 60)] == (1, 1)
    assert table[(0.10, 60)] == (0, 0)


def test_recovery_table_open_episode_is_not_recovered():
    module = _module()
    equity = _curve((0.85, 10), (0.9, 10))  # never regains the peak
    table = module.recovery_table(equity, [0.10, 0.15], [120])
    assert table[(0.10, 120)] == (1, 0)
    assert table[(0.15, 120)] == (1, 0)


def test_recovery_table_measures_from_first_row_at_depth():
    module = _module()
    # slow slide: 5% down at row 20, 10% at row 40, then straight back by row 70.
    equity = _curve((0.95, 20), (0.90, 20), (1.0, 30))
    table = module.recovery_table(equity, [0.10], [30, 29])
    assert table[(0.10, 30)] == (1, 1)  # row 40 to row 70 is exactly 30 rows
    assert table[(0.10, 29)] == (1, 0)


def test_recovery_table_separate_episodes_and_equal_peak_recovers():
    module = _module()
    equity = _curve((0.9, 5), (1.0, 5), (0.9, 5), (1.0, 100), (1.0, 3))
    table = module.recovery_table(equity, [0.10], [20, 120])
    assert table[(0.10, 120)] == (2, 2)
    assert table[(0.10, 20)] == (2, 1)  # the second takes 100 rows to regain the peak


def test_portfolio_equity_equal_weight_compounds():
    module = _module()
    opens = np.array([[100.0, 50.0], [110.0, 50.0], [110.0, 55.0], [121.0, 55.0]])
    signal = np.ones_like(opens, dtype=bool)
    equity = module.portfolio_equity(_bars(opens), signal, 1)
    # daily rebalanced: mean of the two names' open-to-open returns, compounded.
    assert equity == pytest.approx([1.0, 1.05, 1.05 * 1.05, 1.05 * 1.05 * 1.05])


def test_portfolio_equity_holds_without_rebalancing_and_goes_to_cash():
    module = _module()
    opens = np.array([[100.0, 50.0], [110.0, 50.0], [121.0, 25.0], [121.0, 25.0], [130.0, 30.0]])
    signal = np.zeros_like(opens, dtype=bool)
    signal[0, 0] = signal[0, 1] = True  # rebalance rows are 0, 2, 4; row 2 holds nothing
    equity = module.portfolio_equity(_bars(opens), signal, 2)
    # held two rows without rebalancing: mean of price relatives; then cash.
    assert equity == pytest.approx([1.0, 1.05, 0.5 * (1.21 + 0.5), 0.855, 0.855])


def test_portfolio_equity_skips_names_without_an_open():
    module = _module()
    opens = np.array([[100.0, np.nan], [110.0, 20.0], [121.0, 22.0]])
    signal = np.ones_like(opens, dtype=bool)
    equity = module.portfolio_equity(_bars(opens), signal, 1)
    assert equity == pytest.approx([1.0, 1.1, 1.21])  # second name has no open to enter at row 0


def test_guard_limit_is_first_depth_below_half_rounded_down():
    module = _module()
    table = {(0.02, 60): (10, 9), (0.03, 60): (8, 5), (0.04, 60): (6, 2), (0.05, 60): (2, 0)}
    assert module.guard_limit(table, [0.02, 0.03, 0.04, 0.05]) == 4
    # depths with no episodes are not eligible, and none below half falls back to 20.
    assert module.guard_limit({(0.02, 60): (4, 4), (0.03, 60): (0, 0)}, [0.02, 0.03]) == 20


def test_guard_limit_rounds_down_to_a_whole_percent():
    module = _module()
    assert module.guard_limit({(0.075, 60): (4, 1)}, [0.075]) == 7


def test_main_writes_three_tables_and_limits(tmp_path, monkeypatch, capsys):
    module = _module()
    rng = np.random.default_rng(5)
    days, names = 700, 12
    opens = 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.012, (days, names)), axis=0)
    bars = _bars(opens)
    monkeypatch.setattr(module, "load_bars", lambda root, symbols, split: bars)
    monkeypatch.setattr(module, "universe_symbols", lambda: list(bars.symbols))
    monkeypatch.setattr(
        module, "universe_half_spreads", lambda symbols: np.arange(len(symbols), dtype=float)
    )
    monkeypatch.setattr(module, "MOMENTUM_PARAMS", {"lookback": 60, "skip": 5, "top": 3})
    out = tmp_path / "results.md"
    assert module.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    text = out.read_text()
    for title in ("Equal-weight universe", "Momentum top 10", "Lowest half-spread proxy"):
        assert title in text
    assert text.count("Guard limit") == 3
    assert "daily 2% halt and the intraday 5% latch are unchanged" in text
    assert "/home/" not in text
    assert "limit" in capsys.readouterr().out


def test_main_without_data_exits_with_one_line_error(tmp_path, capsys):
    module = _module()
    out = tmp_path / "r.md"
    with pytest.raises(SystemExit) as exit_info:
        module.main(["--root", str(tmp_path / "empty"), "--out", str(out)])
    assert exit_info.value.code != 0
    message = str(exit_info.value.code) + capsys.readouterr().err
    assert "error:" in message and "1Day" in message
    assert not out.exists()
