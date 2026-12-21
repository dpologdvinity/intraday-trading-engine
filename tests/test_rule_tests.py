"""Tests for the shared daily rule helpers in `hft.ml.rule_tests`."""

import numpy as np
import pytest

from hft.ml.rule_tests import drift


def _prices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dates = np.array([f"2020-01-{d:02d}" for d in range(1, 9)])
    rng = np.random.default_rng(3)
    opens = 50.0 * np.cumprod(1 + rng.normal(0, 0.01, (8, 3)), axis=0)
    signal = np.zeros((8, 3), dtype=bool)
    signal[[0, 2, 3], [0, 1, 2]] = True
    return dates, opens, signal


def test_drift_accepts_per_row_costs_and_matches_1d_when_constant():
    dates, opens, signal = _prices()
    per_symbol = np.array([0.0002, 0.0003, 0.0005])
    flat = drift(dates, opens, signal, per_symbol, 2)
    rows = drift(dates, opens, signal, np.tile(per_symbol, (8, 1)), 2)
    assert flat and rows == flat  # exact, not approximate


def test_drift_per_row_costs_charge_entry_row_on_buy_and_exit_row_on_sell():
    dates, opens, signal = _prices()
    costs = np.zeros((8, 3))
    costs[0, 0], costs[2, 0] = 0.001, 0.004  # symbol 0 enters on row 0, exits on row 2
    trade = next(t for t in drift(dates, opens, signal, costs, 2) if t["symbol"] == 0)
    gross = opens[2, 0] / opens[0, 0] - 1.0
    assert trade["net"] == pytest.approx(gross - 0.005)
