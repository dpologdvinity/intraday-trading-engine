"""Wave-2 artifacts, scoring and ledger rows; `load_development(default_bps=...)`."""

import json

import numpy as np

from hft.ideas.proposer import parse_ledger
from hft.ml import sleeve_search, wave2
from hft.ml.wave2 import FoldResult, variant_id, wave2_summarize, write_variant


def _write(out, name, config, edge, seed):
    rng = np.random.default_rng(seed)
    folds, daily, dates = {}, [], []
    for year in (2019, 2020):
        days = 120
        hold = rng.normal(0.0005, 0.01, days)
        series = hold + edge + rng.normal(0, 0.002, days)
        trades = series + 0.0001
        folds[year] = FoldResult(series, hold, trades, 0.05 if edge > 0 else -0.05)
        daily.append(series)
        dates += [f"{year}-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(days)]
    return write_variant(out, name, config, folds, np.concatenate(daily), np.array(dates))


def test_write_variant_uses_the_sleeve_layout(tmp_path):
    config = {"method": "meta", "universe": "ml", "tau": 0.55}
    summary = _write(tmp_path, "meta-ml-tau0.55", config, 0.002, 0)
    target = tmp_path / variant_id(config)
    for name in ("config.json", "fold-2019-metrics.json", "oos-daily.npy", "summary.json"):
        assert (target / name).exists()
    assert np.load(target / "oos-dates.npy").dtype == np.dtype("U10")
    assert set(summary["folds"]) == {"2019", "2020"} and summary["days"] == 240
    assert summary["passed"] and summary["ci_low"] > 0
    assert json.loads((target / "summary.json").read_text())["variant"] == variant_id(config)


def test_wave2_summarize_scores_dsr_pbo_pass_candidate_and_records_once(tmp_path):
    ledger = tmp_path / "ledger.md"
    out = tmp_path / "meta"
    out.mkdir()
    _write(out, "meta-ml-tau0.55", {"universe": "ml", "tau": 0.55}, 0.003, 1)
    partial = wave2_summarize(out, method="meta", expected=2, ledger=ledger)
    assert partial["pbo"] is None and not partial["complete"]
    assert not any(v["candidate"] for v in partial["variants"].values())
    _write(out, "meta-broad-tau0.55", {"universe": "broad", "tau": 0.55}, -0.001, 2)
    result = wave2_summarize(out, method="meta", expected=2, ledger=ledger, record=True)
    assert result["trials"] == wave2.ledger_trials(ledger) - 2 + 2  # read before recording
    assert result["pbo"] is not None and 0 <= result["pbo"] <= 1
    by_name = {v["name"]: v for v in result["variants"].values()}
    good, bad = by_name["meta-ml-tau0.55"], by_name["meta-broad-tau0.55"]
    assert good["passed"] and not bad["passed"] and not bad["candidate"]
    assert good["candidate"] == (good["deflated_sharpe"] >= 0.9 and result["pbo"] < 0.5)
    assert (out / "summary.json").exists()
    wave2_summarize(out, method="meta", expected=2, ledger=ledger, record=True)
    rows = parse_ledger(ledger)
    assert len(rows) == 2  # idempotent by variant id
    assert all(r.signal == "sleeve" and r.idea.startswith("meta ") for r in rows)
    assert [r.broad for r in rows].count(True) == 1
    assert any("pass (wave-2 rule)" == r.verdict for r in rows)


def test_wave2_trials_respects_an_explicit_floor(tmp_path):
    out = tmp_path / "x"
    out.mkdir()
    _write(out, "v", {"a": 1}, 0.001, 3)
    assert (
        wave2_summarize(out, method="xsec", expected=4, trials=10_000, ledger=tmp_path / "l.md")[
            "trials"
        ]
        == 10_000
    )


def test_load_development_accepts_a_default_half_spread(tmp_path, monkeypatch):
    frame = sleeve_search.DailyFrame(
        np.array(["2022-01-04"], "datetime64[D]"),
        np.array(["AAPL", "ZZZZ"]),
        np.zeros((1, 2, 3)),
        np.zeros((1, 2)),
        np.ones((1, 2), bool),
    )
    bars = type("B", (), {"symbols": ("AAPL", "ZZZZ"), "dates": np.array(["2022-01-04"])})()
    monkeypatch.setattr(sleeve_search, "load_bars", lambda root, symbols, split: bars)
    monkeypatch.setattr(sleeve_search, "daily_frame", lambda root, symbols, **kw: frame)
    _, _, spreads = sleeve_search.load_development(tmp_path, ["AAPL", "ZZZZ"], default_bps=5.0)
    assert spreads[1] == 5.0 and spreads[0] == sleeve_search.universe_half_spreads(["AAPL"])[0]
