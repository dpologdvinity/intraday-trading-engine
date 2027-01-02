"""Tests for scripts/tranche_sleeves.py and the shared series statistics (synthetic only)."""

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

from hft.portfolio import series_stats as ss

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ts = _load("tranche_sleeves")
sc = _load("sleeve_combination")


def _dates(n: int) -> np.ndarray:
    return (np.datetime64("2020-01-01") + np.arange(n)).astype(str)


def _series(n: int = 300, seed: int = 4) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    keys = [
        "tranche_momentum",
        "tranche_accruals",
        "tranche_momentum_3x",
        "tranche_accruals_3x",
        "holding",
        "holding_3x",
        "fallback",
        "control_momentum",
        "control_accruals",
    ]
    return {k: rng.normal(0.0008, 0.01, n) for k in keys}


def test_score_series_matches_combination_scorer_on_same_input():
    rng = np.random.default_rng(1)
    n = 300
    dates = _dates(n)
    series = {
        k: rng.normal(0.001, 0.01, n)
        for k in [
            "momentum",
            "accruals",
            "holding",
            "fallback",
            "momentum_3x",
            "accruals_3x",
            "holding_3x",
        ]
    }
    combo = sc.score(dates, series, trials=400)
    expected = next(v for v in combo["variants"].values() if v["name"] == "combo-equal")
    got = ss.score_series(
        "combo-equal",
        expected["config"],
        dates,
        ss.equal_blend(series["momentum"], series["accruals"]),
        ss.equal_blend(series["momentum_3x"], series["accruals_3x"]),
        series["holding"],
        series["holding_3x"],
        400,
    )
    assert got == expected


def test_summary_from_synthetic_series_has_three_variants_and_controls():
    n = 300
    turnover = {"tranche_momentum": [0.1, 0.2], "tranche_accruals": [0.05]}
    summary = ts.build_summary(_dates(n), _series(n), 400, turnover)
    assert {v["name"] for v in summary["variants"].values()} == set(ts.CONFIGS)
    assert all(v["hold"] == 1 and v["days"] == n for v in summary["variants"].values())
    assert set(summary["controls"]) == {"monthly_momentum", "monthly_accruals", "fallback"}
    assert np.isclose(summary["turnover"]["mean_pct_per_session"]["tranche_momentum"], 15.0)
    mean_pct = summary["turnover"]["mean_pct_per_session"]
    assert np.isclose(mean_pct["tranche_momentum"], 15.0)
    assert summary["pbo"] is None and summary["trials"] == 400
    assert summary["harness_sharpe_reference"] == {"momentum": 1.30, "accruals": 1.37}
    json.dumps(summary)  # serialisable


def test_record_is_idempotent(tmp_path, capsys):
    summary = ts.build_summary(_dates(300), _series(), 400, {"tranche_momentum": [0.1]})
    out = tmp_path / "t"
    out.mkdir()
    (out / "summary.json").write_text(json.dumps(summary))
    ledger = tmp_path / "ledger.md"
    for _ in range(2):
        ts.summarize(out, record=ledger, day=date(2026, 12, 28))
        rows = [x for x in ledger.read_text().splitlines() if "| tranche " in x]
        assert len(rows) == 3
    assert "tranche-combo-equal" in capsys.readouterr().out


def test_series_cut_at_common_first_row():
    m = np.array([0.0, 0.0, 0.01, 0.02, 0.0])
    a = np.array([0.0, 0.0, 0.0, 0.03, 0.01])
    first = ts.common_first_row(m, a)
    assert first == 3
    assert ts.common_first_row(m, np.zeros(5)) is None
    # every series, controls and holding included, is cut with the same index
    full = np.arange(5.0)
    assert full[first:].tolist() == [3.0, 4.0]


def test_aligned_window_starts_at_the_latest_first_nonzero_row():
    n = 300
    series = _series(n)
    series["control_accruals"][:40] = 0.0  # the accruals control trades late
    summary = ts.build_summary(_dates(n), series, 400, {})
    aligned = summary["aligned"]
    assert aligned["start_row"] == 40
    assert aligned["controls"]["monthly_accruals"]["first_date"] == str(_dates(n)[40])
    assert all(v["days"] == n - 40 for v in aligned["variants"].values())
    main = next(v for v in summary["variants"].values() if v["name"] == "tranche-momentum-h21")
    al = aligned["variants"]["tranche-momentum-h21"]
    assert main["days"] == n and al["days"] == n - 40  # variants block unchanged
    assert al["mean_sharpe"] != main["mean_sharpe"]
    assert set(al) >= {"days", "first_date", "excess_bp", "mean_sharpe", "net_bp_3x"}
    assert set(al["per_year_excess_bp"]) == {"2020"}
    assert set(aligned["controls"]) == {"monthly_momentum", "monthly_accruals"}
    assert "double counts" in summary["trials_note"]
    json.dumps(summary)


def test_turnover_averaged_from_the_series_start_row():
    cut = ts.turnover_from({"tranche_momentum": [0.0, 0.0, 0.2, 0.4]}, 2)
    assert cut == {"tranche_momentum": [0.2, 0.4]}


def test_summarize_prints_the_aligned_table(tmp_path, capsys):
    n = 300
    series = _series(n)
    series["control_momentum"][:10] = 0.0
    out = tmp_path / "t"
    out.mkdir()
    (out / "summary.json").write_text(json.dumps(ts.build_summary(_dates(n), series, 400, {})))
    ts.summarize(out)
    printed = capsys.readouterr().out
    assert "aligned window from row 10" in printed and "control monthly_momentum |" in printed
