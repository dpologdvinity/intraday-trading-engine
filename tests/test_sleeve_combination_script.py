"""Tests for scripts/sleeve_combination.py scoring (synthetic arrays only)."""

import importlib.util
import json
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np

from hft.ml.rule_tests import block_interval
from hft.portfolio import series_stats as ss

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "sleeve_combination", ROOT / "scripts" / "sleeve_combination.py"
)
sc = importlib.util.module_from_spec(_spec)
sys.modules["sleeve_combination"] = sc
_spec.loader.exec_module(sc)


def _dates(n: int) -> np.ndarray:
    return (np.datetime64("2020-01-01") + np.arange(n)).astype(str)


def test_invvol_weights_use_only_past_rows():
    rng = np.random.default_rng(1)
    n, window = 120, 20
    dates = _dates(n)
    m = rng.normal(0, 0.01, n)
    a = rng.normal(0, 0.03, n)
    w = ss.invvol_weights(m, a, dates, window=window)
    assert w.shape == (n, 2) and np.allclose(w.sum(axis=1), 1.0)
    # equal weights until both have `window` rows of history
    assert np.allclose(w[:window], 0.5)
    # the less volatile series gets the larger weight once history exists
    assert w[-1, 0] > 0.5
    # changing row t or later never changes the weight applied at t
    t = 60  # 2020-03-01, a month start at or after the window
    assert dates[t].startswith("2020-03-01")
    m2, a2 = m.copy(), a.copy()
    m2[t:] *= 50
    a2[t:] *= 0.01
    w2 = ss.invvol_weights(m2, a2, dates, window=window)
    assert np.allclose(w[: t + 1], w2[: t + 1])
    assert dates[91] == "2020-04-01"
    assert not np.allclose(w[91], w2[91])  # the mutation is visible after row t
    # weights are only re-set on the first row of a month
    month = np.array([d[:7] for d in dates])
    for i in range(1, n):
        if month[i] == month[i - 1]:
            assert np.allclose(w[i], w[i - 1])
    # blend uses these weights
    blend = ss.invvol_blend(m, a, dates, window=window)
    assert np.allclose(blend, w[:, 0] * m + w[:, 1] * a)


def test_equal_blend_excess_and_sharpe():
    m = np.array([0.02, 0.00, 0.01, 0.03])
    a = np.array([0.00, 0.02, 0.01, 0.01])
    h = np.array([0.005, 0.005, 0.005, 0.005])
    blend = ss.equal_blend(m, a)
    assert np.allclose(blend, [0.01, 0.01, 0.01, 0.02])
    e = blend - h
    assert np.allclose(e, [0.005, 0.005, 0.005, 0.015])
    expected = 0.00750 / np.std(e, ddof=1) * np.sqrt(252)
    assert np.isclose(ss.sharpe(e), expected)
    assert ss.sharpe(np.zeros(5)) == 0.0


def test_block_bootstrap_interval_contains_mean():
    rng = np.random.default_rng(3)
    small = rng.normal(0.001, 0.01, 250)
    low, high = ss.block_bootstrap_ci(small)
    assert low < small.mean() < high
    assert (low, high) == ss.block_bootstrap_ci(small)  # seed determinism
    shared = block_interval(small, np.random.default_rng(0), block=21, level=98.75)
    assert (low, high) == tuple(shared)
    big = rng.normal(0.001, 0.01, 2500)
    low2, high2 = ss.block_bootstrap_ci(big)
    assert low2 < big.mean() < high2
    assert (high2 - low2) < (high - low)


def test_sharpe_of_constant_series_is_zero_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ss.sharpe(np.full(50, 0.01)) == 0.0


def test_summarize_record_appends_two_rows_once(tmp_path, capsys):
    rng = np.random.default_rng(4)
    n = 300
    dates = _dates(n)
    series = {
        "momentum": rng.normal(0.001, 0.01, n),
        "accruals": rng.normal(0.001, 0.01, n),
        "holding": rng.normal(0.0005, 0.01, n),
        "fallback": rng.normal(0.0005, 0.01, n),
        "momentum_3x": rng.normal(0.0008, 0.01, n),
        "accruals_3x": rng.normal(0.0008, 0.01, n),
        "holding_3x": rng.normal(0.0005, 0.01, n),
    }
    summary = sc.score(dates, series, trials=400)
    assert {v["name"] for v in summary["variants"].values()} == {"combo-equal", "combo-invvol"}
    assert summary["pbo"] is None
    out = tmp_path / "combo"
    out.mkdir()
    (out / "summary.json").write_text(json.dumps(summary))
    ledger = tmp_path / "ledger.md"
    sc.summarize(out, record=ledger, day=date(2026, 12, 28))
    rows = [l for l in ledger.read_text().splitlines() if "| combo " in l]
    assert len(rows) == 2
    sc.summarize(out, record=ledger, day=date(2026, 12, 28))
    rows = [l for l in ledger.read_text().splitlines() if "| combo " in l]
    assert len(rows) == 2
    assert "combo-equal" in capsys.readouterr().out
