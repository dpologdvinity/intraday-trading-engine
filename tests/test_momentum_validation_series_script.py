"""Tests for scripts/momentum_validation_series.py (synthetic bars, no real data)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.signals import Bars
from hft.portfolio.backtest import BacktestConfig, simulate
from hft.portfolio.sleeves.fallback import FallbackSleeve
from hft.portfolio.sleeves.momentum import MomentumSleeve
from hft.trading.portfolio_runner import load_validation

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "momentum_validation_series.py"
SYMBOLS = 12


def _module():
    spec = importlib.util.spec_from_file_location("momentum_validation_series", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bars(seed: int = 5, symbols: tuple[str, ...] | None = None) -> Bars:
    """Two and a half years of business-day bars with drifting, dispersed symbols."""
    rng = np.random.default_rng(seed)
    days = np.arange(np.datetime64("2019-01-01"), np.datetime64("2021-07-01"))
    days = days[np.is_busday(days)]
    drift = np.linspace(-0.0005, 0.0015, SYMBOLS)
    closes = 100.0 * np.cumprod(1.0 + rng.normal(drift, 0.01, (len(days), SYMBOLS)), axis=0)
    opens = np.vstack([closes[:1], closes[:-1]])
    return Bars(
        days.astype(str),
        opens,
        np.maximum(opens, closes),
        np.minimum(opens, closes),
        closes,
        np.full_like(closes, 1e6),
        symbols or tuple(f"S{i}" for i in range(SYMBOLS)),
    )


def test_series_is_the_backtesters_momentum_returns_from_the_first_fill(tmp_path):
    script = _module()
    bars = _bars()
    spreads = {s: 1.5 for s in bars.symbols}
    dates, daily = script.momentum_series(bars, spreads)
    full = simulate(
        bars, [MomentumSleeve(top=10)], FallbackSleeve(spreads), spreads, BacktestConfig()
    ).sleeve_daily["momentum"]
    first = len(bars.dates) - len(daily)
    assert first > 252  # 13 months of history before the first decision
    assert np.all(full[:first] == 0.0) and daily[0] != 0.0  # the entry cost of the first fill
    assert np.array_equal(daily, full[first:])
    assert list(dates) == list(bars.dates[first:])
    script.write_series(tmp_path / "momentum-oos", dates, daily)
    loaded, pbo = load_validation(tmp_path / "momentum-oos")  # the runner's reader
    assert np.array_equal(loaded, daily) and pbo is None


def test_series_uses_only_the_development_split(monkeypatch, tmp_path):
    script = _module()
    seen = []

    def fake_load(root, symbols, split):
        seen.append(split)
        return _bars(symbols=tuple(symbols[:SYMBOLS]))  # universe tickers: their spreads apply

    monkeypatch.setattr(script, "load_bars", fake_load)
    assert script.main(["--root", str(tmp_path), "--out", str(tmp_path / "out")]) == 0
    assert seen == ["development"]
    assert (tmp_path / "out" / "config.json").is_file()


def test_a_sleeve_that_never_trades_is_refused():
    script = _module()
    bars = _bars()
    short = Bars(*(a[:200] if isinstance(a, np.ndarray) else a for a in bars))
    with pytest.raises(ValueError, match="never traded"):
        script.momentum_series(short, {s: 1.5 for s in bars.symbols})
