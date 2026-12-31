"""Tests for scripts/momentum_validation_series.py (synthetic bars, no real data)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.signals import Bars
from hft.ml.wave2 import wave2_summarize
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


def test_vol_targets_write_wave2_layout_with_control(monkeypatch, tmp_path):
    script = _module()
    days = np.arange(np.datetime64("2016-01-01"), np.datetime64("2023-01-01"))
    days = days[np.is_busday(days)]
    rng = np.random.default_rng(9)
    drift = np.linspace(-0.0005, 0.0015, SYMBOLS)
    closes = 100.0 * np.cumprod(1.0 + rng.normal(drift, 0.01, (len(days), SYMBOLS)), axis=0)
    opens = np.vstack([closes[:1], closes[:-1]])
    bars = Bars(
        days.astype(str), opens, np.maximum(opens, closes), np.minimum(opens, closes), closes,
        np.full_like(closes, 1e6), tuple(f"S{i}" for i in range(SYMBOLS)),
    )  # fmt: skip
    monkeypatch.setattr(script, "load_bars", lambda root, symbols, split: bars)
    spreads = {s: 1.5 for s in bars.symbols}
    root = tmp_path / "volmom"
    for target in (0.10, 0.15, None):
        summary = script.volmom_variant(bars, spreads, root, target)
        assert set(summary["folds"]) == {"2019", "2020", "2021", "2022"}
    names = sorted(json.loads((p / "summary.json").read_text())["name"] for p in root.iterdir())
    assert names == ["volmom-t10", "volmom-t15", "volmom-unscaled"]
    result = wave2_summarize(root, method="volmom", expected=2, ledger=tmp_path / "l.md")
    assert result["complete"] and sorted(v["name"] for v in result["variants"].values()) == [
        "volmom-t10",
        "volmom-t15",
    ]
    fold = json.loads(next(root.glob("*/fold-2019-metrics.json")).read_text())
    assert "scale_mean" in fold and fold["at_3x"]["mean_bp"] is not None and "total_3x" in fold


def test_main_without_vol_target_keeps_default_and_with_it_writes_wave2(monkeypatch, tmp_path):
    script = _module()
    seen = []
    monkeypatch.setattr(
        script,
        "volmom_variant",
        lambda bars, spreads, root, target: (
            seen.append((root, target)) or {"name": "x", "variant": "v", "passed": False}
        ),
    )
    monkeypatch.setattr(script, "load_bars", lambda *a: _bars())
    args = ["--root", str(tmp_path), "--vol-target", "0.1", "--out-root", str(tmp_path / "w")]
    assert script.main(args) == 0
    assert seen == [(tmp_path / "w", 0.1), (tmp_path / "w", None)]


def test_symbols_file_selects_universe_and_records_it(monkeypatch, tmp_path):
    script = _module()
    names = tuple(f"S{chr(65 + i)}" for i in range(SYMBOLS))  # letters only: file tickers
    symbols_file = tmp_path / "syms.txt"
    symbols_file.write_text("\n".join(names) + "\n")
    seen = []

    def fake_load(root, symbols, split):
        seen.append(tuple(symbols))
        return _bars(symbols=names)

    monkeypatch.setattr(script, "load_bars", fake_load)
    out = tmp_path / "out"
    args = ["--root", str(tmp_path), "--symbols-file", str(symbols_file), "--out", str(out)]
    assert script.main([*args, "--half-spread-default", "7.5"]) == 0
    assert seen == [names]
    config = json.loads((out / "config.json").read_text())
    assert config["symbols"] == SYMBOLS and config["symbols_file"] == str(symbols_file)
    assert config["root"] == str(tmp_path) and config["pbo"] is None


def test_default_path_still_uses_the_ml_universe(monkeypatch, tmp_path):
    from hft.ml.universe import UNIVERSE

    script = _module()
    seen = []

    def fake_load(root, symbols, split):
        seen.append(list(symbols))
        return _bars(symbols=tuple(symbols[:SYMBOLS]))

    monkeypatch.setattr(script, "load_bars", fake_load)
    assert script.main(["--root", str(tmp_path), "--out", str(tmp_path / "out")]) == 0
    assert seen == [[s.ticker for s in UNIVERSE if not s.trade_only]]
    config = json.loads((tmp_path / "out" / "config.json").read_text())
    assert "symbols_file" not in config


def test_lookback_mode_runs_the_126_21_sleeve_and_records_it(tmp_path):
    script = _module()
    bars = _bars()
    spreads = {s: 1.5 for s in bars.symbols}
    run = script.momentum_run(bars, spreads, lookback=126, skip=21)
    full = simulate(
        bars,
        [MomentumSleeve(top=10, lookback=126, skip=21)],
        FallbackSleeve(spreads),
        spreads,
        BacktestConfig(),
    )
    first = len(bars.dates) - len(run["daily"])
    assert first < 252  # 148 rows of history, not 13 months
    assert np.array_equal(run["daily"], full.sleeve_daily["momentum"][first:])
    assert np.array_equal(run["holding"], np.asarray(full.holding_daily)[first:])
    stress = simulate(
        bars,
        [MomentumSleeve(top=10, lookback=126, skip=21)],
        FallbackSleeve(spreads),
        spreads,
        BacktestConfig(cost_multiple=3.0),
    )
    assert np.array_equal(run["daily_3x"], stress.sleeve_daily["momentum"][first:])
    default = script.momentum_run(bars, spreads)
    assert not np.array_equal(default["daily"], run["daily"])  # a different rule
    out = tmp_path / "out"
    script.write_series(
        out,
        run["dates"],
        run["daily"],
        lookback=126,
        skip=21,
        holding=run["holding"],
        daily_3x=run["daily_3x"],
    )
    config = json.loads((out / "config.json").read_text())
    assert "126/21 daily lookback, monthly" in config["rule"]
    assert (config["lookback"], config["skip"]) == (126, 21)
    assert config["mean_3x_bp_per_day"] == pytest.approx(run["daily_3x"].mean() * 1e4)
    assert np.array_equal(np.load(out / "oos-holding.npy"), run["holding"])
    assert np.array_equal(np.load(out / "oos-daily-3x.npy"), run["daily_3x"])
    loaded, pbo = load_validation(out)  # still readable by the runner
    assert np.array_equal(loaded, run["daily"]) and pbo is None


def test_main_passes_lookback_and_skip_through(monkeypatch, tmp_path):
    script = _module()
    monkeypatch.setattr(
        script, "load_bars", lambda root, symbols, split: _bars(symbols=tuple(symbols[:SYMBOLS]))
    )
    out = tmp_path / "out"
    argv = ["--root", str(tmp_path), "--out", str(out), "--lookback", "126", "--skip", "21"]
    assert script.main(argv) == 0
    config = json.loads((out / "config.json").read_text())
    assert (config["lookback"], config["skip"]) == (126, 21)
    assert "126/21 daily lookback, monthly" in config["rule"]
    with pytest.raises(SystemExit):
        script.main(["--root", str(tmp_path), "--out", str(out), "--lookback", "126"])
