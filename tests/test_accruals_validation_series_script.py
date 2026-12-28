"""Tests for scripts/accruals_validation_series.py (synthetic bars, no real data)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.signals import Bars
from hft.trading.portfolio_runner import load_validation

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "accruals_validation_series.py"
SYMBOLS = 30
NAMES = tuple(f"ZZ{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(SYMBOLS))


def _module():
    spec = importlib.util.spec_from_file_location("accruals_validation_series", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bars(end: str = "2022-12-31") -> Bars:
    """Two years of business-day bars; low-index names drift up (low accruals win)."""
    rng = np.random.default_rng(3)
    days = np.arange(np.datetime64("2021-01-01"), np.datetime64(end))
    days = days[np.is_busday(days)]
    drift = np.linspace(0.001, -0.0005, SYMBOLS)
    closes = 100.0 * np.cumprod(1.0 + rng.normal(drift, 0.01, (len(days), SYMBOLS)), axis=0)
    opens = np.vstack([closes[:1], closes[:-1]])
    return Bars(
        days.astype(str),
        opens,
        np.maximum(opens, closes),
        np.minimum(opens, closes),
        closes,
        np.full_like(closes, 1e6),
        NAMES,
    )


def _fixtures(tmp_path):
    """A fake symbols file and a fiscal-tables JSON (accruals = index / 100)."""
    symbols = tmp_path / "symbols.txt"
    symbols.write_text("# test\n" + "\n".join(NAMES) + "\n")
    tables = {
        NAMES[i]: [
            {
                "end": "2020-09-30",
                "filed": "2020-12-01",
                "accession": "0001",
                "values": {
                    "revenue": float("nan"),
                    "cogs": float("nan"),
                    "gross_profit": float("nan"),
                    "assets": 100.0,
                    "net_income": float(i),
                    "cfo": 0.0,
                },
                "prior_assets": 90.0,
            }
        ]
        for i in range(SYMBOLS)
    }
    path = tmp_path / "fiscal-tables.json"
    path.write_text(json.dumps(tables))
    return symbols, path


def _run(script, monkeypatch, tmp_path, bars=None, capsys=None):
    symbols, tables = _fixtures(tmp_path)
    seen: list = []

    def fake_load(root, names, split):
        seen.append((split, tuple(names)))
        return bars if bars is not None else _bars()

    monkeypatch.setattr(script, "load_bars", fake_load)
    out = tmp_path / "accruals-oos"
    code = script.main(
        [
            "--root", str(tmp_path),
            "--symbols-file", str(symbols),
            "--half-spread-default", "5",
            "--fiscal-tables", str(tables),
            "--out", str(out),
        ]
    )  # fmt: skip
    return code, out, seen


def test_writes_sleeve_layout_with_pbo_and_edge(monkeypatch, tmp_path):
    script = _module()
    code, out, seen = _run(script, monkeypatch, tmp_path)
    assert code == 0 and seen[0][0] == "development"
    daily, pbo = load_validation(out)  # the runner's reader
    dates = np.load(out / "oos-dates.npy")
    assert len(daily) == len(dates) and pbo == 0.576
    config = json.loads((out / "config.json").read_text())
    assert config["variant"] == "f87cdb29608b" and config["horizon"] == "weeks"
    assert config["top"] == 25 and config["symbols"] == SYMBOLS
    assert config["source"] == "scripts/accruals_validation_series.py"
    assert config["root"] == str(tmp_path)
    assert config["edge_bps"] == 121.2 and "363.6" in config["edge_bps_source"]
    # realised excess: mean(sleeve - equal-weight gross open-to-open) * 21 * 1e4, same rows.
    bars = _bars()
    with np.errstate(invalid="ignore"):
        gross = np.zeros(len(bars.dates))
        gross[1:] = np.mean(bars.opens[1:] / bars.opens[:-1] - 1, axis=1)
    held = gross[len(gross) - len(daily) :]
    realised = float(np.mean(daily - held)) * 21 * 1e4
    assert config["realised_excess_bps_21"] == pytest.approx(realised)


def test_series_starts_at_first_position_and_stops_before_2025(monkeypatch, tmp_path):
    script = _module()
    _, out, seen = _run(script, monkeypatch, tmp_path)
    dates = np.load(out / "oos-dates.npy")
    daily = np.load(out / "oos-daily.npy")
    assert daily[0] != 0.0  # the entry-cost row of the first fill
    assert dates[0] > "2021-01-04" and dates[-1] < "2025-01-01"
    assert seen[0][0] == "development"
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="reserved"):  # the backtester refuses 2025+
        _run(script, monkeypatch, other, bars=_bars("2025-02-01"))


def test_prints_sign_verdict(monkeypatch, tmp_path, capsys):
    script = _module()
    _run(script, monkeypatch, tmp_path)
    line = capsys.readouterr().out
    assert "mean_bp_per_session=" in line and "mean_3x_bp_per_session=" in line
    mean = float(line.split("mean_bp_per_session=")[1].split()[0])
    verdict = line.split()[-1]
    assert verdict == ("POSITIVE" if mean > 0 else "NOT_POSITIVE")


def test_sleeve_claims_the_fixed_edge_in_both_runs(monkeypatch, tmp_path):
    script = _module()
    claimed = []
    real = script.AccrualsSleeve

    def spy(*args, **kwargs):
        sleeve = real(*args, **kwargs)
        claimed.append(sleeve.expected_edge_bps)
        return sleeve

    monkeypatch.setattr(script, "AccrualsSleeve", spy)
    _, out, _ = _run(script, monkeypatch, tmp_path)
    assert claimed == [121.2, 121.2]  # 1x and 3x runs
    assert len(np.load(out / "oos-daily.npy")) > 0  # the gate passes the default claim
