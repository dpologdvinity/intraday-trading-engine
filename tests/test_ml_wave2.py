"""Wave-2 artifacts, scoring and ledger rows; `load_development(default_bps=...)`."""

import json

import numpy as np
import pytest

from hft.ideas.proposer import parse_ledger
from hft.ideas.signals import REGISTRY
from hft.ml import sleeve_search, wave2
from hft.ml.evaluate import report
from hft.ml.wave2 import FoldResult, variant_id, wave2_summarize, write_variant


def _write(out, name, config, edge, seed):
    rng = np.random.default_rng(seed)
    folds, daily, dates = {}, [], []
    for year in (2019, 2020):
        days = 120
        hold = rng.normal(0.0005, 0.01, days)
        series = hold + edge + rng.normal(0, 0.002, days)
        trades = series + 0.0001
        folds[year] = FoldResult(series, hold, trades, series - (0.0 if edge > 0 else 0.01))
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


def test_block_ci_is_wider_than_iid_for_an_autocorrelated_difference(tmp_path):
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 0.01, 260)
    diff = np.convolve(noise, np.ones(21), "same") / 21 + 0.0002  # overlapping holds
    folds = {
        2019: FoldResult(diff[:130], np.zeros(130), diff[:130], diff[:130]),
        2020: FoldResult(diff[130:], np.zeros(130), diff[130:], diff[130:]),
    }
    dates = np.array([f"{2019 + i // 130}-01-01" for i in range(260)])
    summary = write_variant(tmp_path, "v", {"a": 1}, folds, diff, dates)
    iid = report(diff, np.zeros(260), [], confidence=98.75)["daily_difference_ci95"]
    assert summary["ci_high"] - summary["ci_low"] > iid[1] - iid[0]
    assert "daily_difference_ci95" not in summary


def test_write_variant_rejects_a_daily_series_that_is_not_the_folds(tmp_path):
    fold = FoldResult(np.ones(30), np.zeros(30), np.ones(30), np.ones(30))
    with pytest.raises(ValueError):
        write_variant(tmp_path, "v", {"a": 1}, {2019: fold}, np.zeros(30), np.array(["x"] * 30))


def test_cohort_series_is_scored_per_hold_never_compounded(tmp_path):
    rng = np.random.default_rng(9)
    series = 0.01 + rng.normal(0, 0.02, 100)
    series = (series - series.mean()) / series.std(ddof=1) * 0.02 + 0.01  # mean 1%, std 2%
    fold = FoldResult(series, np.zeros(100), series, series - 0.004)
    dates = np.array([f"2019-01-{i:03d}" for i in range(100)])
    summary = write_variant(tmp_path, "v", {"a": 2}, {2019: fold}, series, dates)
    expected = 0.01 / 0.02 * np.sqrt(252 / 21)
    assert summary["folds"]["2019"]["sharpe"] == pytest.approx(expected)
    assert summary["mean_sharpe"] == pytest.approx(expected) and summary["days"] == 100
    at_3x = summary["folds"]["2019"]["at_3x"]
    assert at_3x["mean_bp"] == pytest.approx(60.0) and "total" not in at_3x
    assert summary["net_bp"] == pytest.approx(100.0) and summary["net_bp_3x"] == pytest.approx(60.0)
    daily = write_variant(tmp_path, "d", {"a": 3}, {2019: fold}, series, dates, hold=1)
    assert daily["mean_sharpe"] == pytest.approx(0.5 * np.sqrt(252))


def test_idle_days_do_not_change_fold_statistics(tmp_path):
    rng = np.random.default_rng(11)
    busy = 0.01 + rng.normal(0, 0.02, 60)
    hold = rng.normal(0.002, 0.01, 60)
    full = np.zeros(120)
    full_hold = rng.normal(0, 0.01, 120)  # idle-day holding must not count either
    on = np.zeros(120, bool)
    on[::2] = True
    full[on], full_hold[on] = busy, hold
    dates = np.array([f"2019-{i:04d}" for i in range(120)])
    with_idle = write_variant(
        tmp_path,
        "a",
        {"k": 1},
        {2019: FoldResult(full, full_hold, busy, full - 0.004, active=on)},
        full,
        dates,
    )
    dense = write_variant(
        tmp_path,
        "b",
        {"k": 2},
        {2019: FoldResult(busy, hold, busy, busy - 0.004)},
        busy,
        dates[on],
    )
    for key in ("sharpe", "daily_difference", "net_bp"):
        assert with_idle["folds"]["2019"][key] == pytest.approx(dense["folds"]["2019"][key])
    assert with_idle["folds"]["2019"]["at_3x"]["mean_bp"] == pytest.approx(
        dense["folds"]["2019"]["at_3x"]["mean_bp"]
    )
    assert with_idle["days"] == with_idle["active_days"] == 60 == dense["days"]
    assert with_idle["ci_low"] == pytest.approx(dense["ci_low"])
    assert len(np.load(tmp_path / with_idle["variant"] / "oos-daily.npy")) == 120


def test_pooled_sharpe_feeds_the_dsr_and_fold_mean_is_information(tmp_path):
    rng = np.random.default_rng(4)
    a, b = 0.01 + rng.normal(0, 0.02, 80), 0.002 + rng.normal(0, 0.005, 80)
    folds = {
        2019: FoldResult(a, np.zeros(80), a, a),
        2020: FoldResult(b, np.zeros(80), b, b),
    }
    dates = np.array([f"{2019 + i // 80}-{i:03d}" for i in range(160)])
    s = write_variant(tmp_path, "v", {"p": 1}, folds, np.concatenate([a, b]), dates)
    pooled = wave2.cohort_sharpe(np.concatenate([a, b]))
    assert s["sharpe"] == pytest.approx(pooled) == pytest.approx(s["mean_sharpe"])
    assert s["mean_fold_sharpe"] != pytest.approx(pooled)
    out = wave2_summarize(tmp_path, method="rank", expected=1, ledger=tmp_path / "l.md")
    v = out["variants"][s["variant"]]
    assert v["deflated_sharpe"] == pytest.approx(wave2.deflated_sharpe(pooled, out["trials"], 160))


def test_zero_active_fold_fails_and_prints_na(tmp_path):
    good = 0.01 + np.random.default_rng(1).normal(0, 0.002, 60)
    folds = {
        2019: FoldResult(good, np.zeros(60), good, good),
        2020: FoldResult(np.zeros(60), np.zeros(60), [], np.zeros(60), active=np.zeros(60, bool)),
    }
    dates = np.array([f"{2019 + i // 60}-{i:03d}" for i in range(120)])
    s = write_variant(tmp_path, "z", {"p": 2}, folds, np.concatenate([good, np.zeros(60)]), dates)
    assert s["zero_active_folds"] == ["2020"] and not s["passed"]
    assert np.isfinite(s["net_bp_3x"]) and np.isfinite(s["mean_daily_difference"])
    s["deflated_sharpe"] = 0.0
    s["net_bp_3x"] = float("nan")
    row = wave2.ledger_row("meta", s, {"p": 2}, 5, wave2.date(2026, 12, 27))
    assert "nan" not in row and "n/a" in row


def test_ledger_layouts_rule_rows_for_a_b_and_sleeve_rows_for_c_d(tmp_path):
    ledger = tmp_path / "l.md"
    summary = {
        "variant": "abc123abc123",
        "name": "n",
        "hold": 21,
        "trades": 10,
        "net_bp": 50.0,
        "per_trade": 0.004,
        "ci_low": 0.001,
        "ci_high": 0.003,
        "hit_rate": 0.6,
        "net_bp_3x": 20.0,
        "excess_bp": 5.0,
        "mean_sharpe": 1.0,
        "deflated_sharpe": 0.5,
        "passed": True,
    }
    rule = wave2.ledger_row("meta", summary, {}, 9, wave2.date(2026, 12, 27))
    assert "| +50.0 bp/trade | +10.0 to +30.0 |" in rule and "+20.0 bp/trade" in rule
    sleeve = wave2.ledger_row("volmom", {**summary, "hold": 1}, {}, 9, wave2.date(2026, 12, 27))
    assert "| +40.0 bp/trade | 98.75%/day: +10.0 .. +30.0 bp |" in sleeve
    assert "+20.0 bp/day" in sleeve and "+5.0 bp/day" in sleeve
    for row in (rule, sleeve):
        wave2.append_ledger_row(ledger, row)
    rows = parse_ledger(ledger)
    assert [r.ci_low_bp for r in rows] == [10.0, 10.0] and all(r.signal == "sleeve" for r in rows)


def test_pbo_matrix_marks_idle_days_nan(tmp_path):
    on = np.array([True, False] * 30)
    series = np.where(on, 0.01, 0.0)
    fold = FoldResult(series, np.zeros(60), series[on], series, active=on)
    s = write_variant(
        tmp_path,
        "m",
        {"q": 1},
        {2019: fold},
        series,
        np.array([f"2019-{i:03d}" for i in range(60)]),
    )
    matrix = wave2.pbo_matrix(tmp_path, [s["variant"]])
    assert np.isnan(matrix[~on, 0]).all() and (matrix[on, 0] == 0.01).all()


def test_summarize_recomputes_the_meta_control_gain_at_the_final_count(tmp_path):
    s = _write(tmp_path, "meta-ml-tau0.55", {"universe": "ml", "tau": 0.55}, 0.003, 1)
    path = tmp_path / s["variant"] / "summary.json"
    data = json.loads(path.read_text())
    data.update(
        control_sharpe=data["mean_sharpe"] + 5,
        control_days=data["days"],
        base_passed=True,
        control_dsr_gain=1.0,
    )
    path.write_text(json.dumps(data))
    out = wave2_summarize(tmp_path, method="meta", expected=1, ledger=tmp_path / "l.md")
    v = out["variants"][s["variant"]]
    assert v["control_dsr_gain"] <= 0 and not v["passed"] and not v["control_passed_gate"]


def test_json_writes_are_atomic(tmp_path, monkeypatch):
    """A crash between the temp write and the replace leaves the previous good file."""
    import json
    import os

    from hft.ml import wave2

    target = tmp_path / "summary.json"
    wave2.write_json_atomic(target, {"ok": 1})

    def crash(src, dst):
        raise OSError("preempted")

    monkeypatch.setattr(os, "replace", crash)
    import pytest

    with pytest.raises(OSError):
        wave2.write_json_atomic(target, {"ok": 2, "big": list(range(1000))})
    assert json.loads(target.read_text()) == {"ok": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]  # temp file removed


def test_excess_is_pooled_over_active_days_with_fold_means_as_information(tmp_path):
    a, b = np.full(30, 0.02), np.full(90, 0.01)
    folds = {
        2019: FoldResult(a, np.zeros(30), a, a),
        2020: FoldResult(b, np.zeros(90), b, b),
    }
    dates = np.array([f"{2019 + (i >= 30)}-{i:03d}" for i in range(120)])
    s = write_variant(tmp_path, "e", {"x": 1}, folds, np.concatenate([a, b]), dates)
    assert s["excess_bp"] == pytest.approx((30 * 200 + 90 * 100) / 120)
    assert s["mean_daily_difference"] == pytest.approx(s["excess_bp"] / 1e4)
    assert s["fold_excess_bp"] == pytest.approx({"2019": 200.0, "2020": 100.0})


def _fold(series, hold, net3):
    return FoldResult(series, hold, series, net3)


def test_pooled_3x_rule_when_per_fold_disabled(tmp_path):
    """One fold loses at 3x but the pool is positive: passes only without the per-fold rule."""
    rng = np.random.default_rng(3)
    folds, daily, dates = {}, [], []
    for year in (2019, 2020):
        hold = rng.normal(0.0, 0.002, 100)
        series = hold + 0.004 + rng.normal(0, 0.0005, 100)
        net3 = series - (0.006 if year == 2019 else 0.0)  # 2019 negative at 3x, pool positive
        folds[year] = _fold(series, hold, net3)
        daily.append(series)
        dates += [f"{year}-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(100)]
    args = (folds, np.concatenate(daily), np.array(dates))
    strict = write_variant(tmp_path, "s", {"k": 1}, *args)
    pooled = write_variant(tmp_path, "p", {"k": 2}, *args, per_fold_3x=False)
    assert strict["passed"] is False and strict["per_fold_3x"] is True
    assert pooled["passed"] is True and pooled["per_fold_3x"] is False
    assert pooled["excess_bp"] > 0 and pooled["ci_low"] > 0


def test_pbo_matrix_per_session_divides_by_hold(tmp_path):
    ids = []
    for hold, config in ((5, {"hold": 5}), (21, {"hold": 21})):
        on = np.array([True, False] * 30)
        series = np.where(on, 0.021, 0.0)
        fold = FoldResult(series, np.zeros(60), series[on], series, active=on)
        dates = np.array([f"2019-{i:03d}" for i in range(60)])
        ids.append(
            write_variant(tmp_path, "m", config, {2019: fold}, series, dates, hold=hold)["variant"]
        )
    cohort = wave2.pbo_matrix(tmp_path, ids)
    per = wave2.pbo_matrix(tmp_path, ids, per_session=True)
    assert np.isnan(per[1::2]).all()
    assert np.allclose(per[::2, 0], 0.021 / 5) and np.allclose(per[::2, 1], 0.021 / 21)
    assert (cohort[::2] == 0.021).all()


def test_earnings_ledger_row_parses_and_marks_broad(tmp_path):
    ledger = tmp_path / "l.md"
    summary = {
        "variant": "abc123abc123",
        "name": "pead",
        "hold": 5,
        "trades": 10,
        "net_bp": 50.0,
        "per_trade": 0.004,
        "ci_low": 0.001,
        "ci_high": 0.003,
        "hit_rate": 0.6,
        "net_bp_3x": 20.0,
        "excess_bp": 5.0,
        "mean_sharpe": 1.0,
        "deflated_sharpe": 0.5,
        "passed": True,
    }
    row = wave2.ledger_row(
        "earnings", summary, {"universe": "broad", "q": 1}, 9, wave2.date(2026, 12, 28)
    )
    assert "| earnings abc123abc123 pead [broad:sp500-2026-12-26] |" in row
    assert "| +50.0 bp/trade | +10.0 to +30.0 |" in row
    before = wave2.ledger_trials(ledger)
    wave2.append_ledger_row(ledger, row)
    (parsed,) = parse_ledger(ledger)
    assert (
        parsed.broad
        and parsed.signal == ("earnings_drift" if "earnings_drift" in REGISTRY else "sleeve")
        and parsed.ci_low_bp == 10.0
    )
    assert wave2.ledger_trials(ledger) == before + 1


def test_fundamentals_ledger_row_parses(tmp_path):
    summary = {
        "variant": "abc123abc123",
        "name": "fund-roa-solo-h63",
        "hold": 63,
        "trades": 10,
        "net_bp": 50.0,
        "per_trade": 0.004,
        "ci_low": 0.001,
        "ci_high": 0.003,
        "hit_rate": 0.6,
        "net_bp_3x": 20.0,
        "excess_bp": 5.0,
        "mean_sharpe": 1.0,
        "deflated_sharpe": 0.5,
        "passed": False,
    }
    row = wave2.ledger_row(
        "fundamentals", summary, {"universe": "broad", "q": 1}, 9, wave2.date(2026, 12, 28)
    )
    assert "| fundamentals abc123abc123 fund-roa-solo-h63 [broad:sp500-2026-12-26] |" in row
    assert "| +50.0 bp/trade | +10.0 to +30.0 |" in row
    ledger = tmp_path / "l.md"
    wave2.append_ledger_row(ledger, row)
    (parsed,) = parse_ledger(ledger)
    assert parsed.broad and parsed.signal == "sleeve" and parsed.ci_low_bp == 10.0


def test_controls_excluded_from_trials_and_pbo(tmp_path, capsys):
    for i, (edge, control) in enumerate(((0.002, False), (0.001, False), (0.003, True))):
        config = {"method": "earnings", "i": i, **({"control": True} if control else {})}
        _write(tmp_path, f"v{i}", config, edge, i)
    ledger = tmp_path / "l.md"
    result = wave2_summarize(
        tmp_path, method="earnings", expected=2, ledger=ledger, record=True, blocks=4
    )
    assert len(result["variants"]) == 2 and result["complete"]
    assert result["pbo"] is not None
    assert len(result["controls"]) == 1 and {"name", "id", "passed", "net_bp", "excess_bp"} <= set(
        result["controls"][0]
    )
    assert len(parse_ledger(ledger)) == 2
    assert result["trials"] == wave2.ledger_trials(tmp_path / "none.md") + 2


def test_per_session_pbo_reads_summary_hold_and_refuses_a_missing_one(tmp_path):
    on = np.array([True, False] * 30)
    series = np.where(on, 0.021, 0.0)
    fold = FoldResult(series, np.zeros(60), series[on], series, active=on)
    dates = np.array([f"2019-{i:03d}" for i in range(60)])
    s = write_variant(tmp_path, "m", {"q": 1}, {2019: fold}, series, dates, hold=7)
    matrix = wave2.pbo_matrix(tmp_path, [s["variant"]], per_session=True)
    assert np.allclose(matrix[on, 0], 0.021 / 7)  # the summary's hold, config has none
    path = tmp_path / s["variant"] / "summary.json"
    path.write_text(json.dumps({k: v for k, v in s.items() if k != "hold"}))
    with pytest.raises(ValueError, match="no hold"):
        wave2.pbo_matrix(tmp_path, [s["variant"]], per_session=True)


def test_controls_table_tolerates_missing_numbers():
    text = wave2.controls_table(
        {"controls": [{"id": "x", "name": "c", "passed": False, "net_bp": None}]}
    )
    assert "n/a" in text


def test_write_json_atomic_creates_missing_parent_folders(tmp_path):
    target = tmp_path / "a" / "b" / "x.json"
    wave2.write_json_atomic(target, {"k": 1})
    assert json.loads(target.read_text()) == {"k": 1}
    assert [p.name for p in target.parent.iterdir()] == ["x.json"]  # no temp file left


def test_summarize_default_dsr_is_unchanged_and_has_no_full_keys(tmp_path):
    _write(tmp_path, "rank-a", {"method": "rank", "k": 1}, 0.002, 3)
    result = wave2_summarize(tmp_path, method="rank", expected=1, ledger=tmp_path / "l.md")
    assert "dsr" not in result  # default output unchanged
    (s,) = result["variants"].values()
    assert "deflated_sharpe_full" not in s and "skew" not in s


def test_summarize_full_dsr_reports_both_numbers_and_gates_on_the_full_one(tmp_path, monkeypatch):
    from hft.ml.evaluate import deflated_sharpe, deflated_sharpe_full, return_moments

    _write(tmp_path, "rank-a", {"method": "rank", "k": 1}, 0.002, 3)
    ledger = tmp_path / "l.md"
    result = wave2_summarize(
        tmp_path, method="rank", expected=1, ledger=ledger, dsr="full", record=True
    )
    assert result["dsr"] == "full"
    vid, s = next(iter(result["variants"].items()))
    daily = np.load(tmp_path / vid / "oos-daily.npy")
    active = np.load(tmp_path / vid / "oos-active.npy")
    skew, kurt = return_moments(daily[active])
    assert (s["skew"], s["kurtosis"]) == pytest.approx((skew, kurt))
    count = result["trials"]
    assert s["deflated_sharpe"] == pytest.approx(
        deflated_sharpe(s["mean_sharpe"], count, s["days"])
    )
    # Hold 21: per-cohort Sharpe and moments, 252/21 periods a year, days/21 observations.
    assert s["hold"] == 21
    assert s["deflated_sharpe_full"] == pytest.approx(
        deflated_sharpe_full(s["mean_sharpe"], s["days"] / 21, skew, kurt, count, 252 / 21)
    )
    assert s["dsr_basis"] == "full"
    (row,) = parse_ledger(ledger)
    assert row.dsr == pytest.approx(round(s["deflated_sharpe_full"], 2))
    assert "normal" in ledger.read_text().splitlines()[-1]
    # The candidate gate reads the full DSR: put the gate between the two numbers. One
    # trial keeps the DSR above 0.5, where fat left tails lower it.
    monkeypatch.setattr(wave2, "ledger_trials", lambda path: 0)
    monkeypatch.setattr(wave2, "return_moments", lambda x: (-5.0, 60.0))
    monkeypatch.setattr(wave2, "pbo", lambda *a, **k: 0.0)
    probe = wave2_summarize(tmp_path, method="rank", expected=1, ledger=ledger, dsr="full")
    (p,) = probe["variants"].values()
    assert p["passed"] and p["deflated_sharpe_full"] < p["deflated_sharpe"]
    monkeypatch.setattr(wave2, "DSR_GATE", (p["deflated_sharpe_full"] + p["deflated_sharpe"]) / 2)
    full = wave2_summarize(tmp_path, method="rank", expected=1, ledger=ledger, dsr="full")
    normal = wave2_summarize(tmp_path, method="rank", expected=1, ledger=ledger)
    assert not next(iter(full["variants"].values()))["candidate"]
    assert next(iter(normal["variants"].values()))["candidate"]


def test_summarize_rejects_an_unknown_dsr_mode(tmp_path):
    with pytest.raises(ValueError, match="dsr"):
        wave2_summarize(tmp_path, method="rank", expected=1, ledger=tmp_path / "l.md", dsr="x")


def _shaped(out, name, values, hold):
    """One fold per year of `values` (already shaped), holding 0, trades = values."""
    folds, dates = {}, []
    for k, year in enumerate((2019, 2020)):
        part = values[k * len(values) // 2 : (k + 1) * len(values) // 2]
        folds[year] = FoldResult(part, np.zeros_like(part), part, part)
        dates += [f"{year}-{1 + i // 28 % 12:02d}-{1 + i % 28:02d}" for i in range(len(part))]
    config = {"method": "rank", "name": name}
    write_variant(out, name, config, folds, values, np.array(dates), hold=hold)


def test_full_dsr_penalises_fat_left_tails_on_a_hold_21_cohort_series(tmp_path, monkeypatch):
    from hft.ml.evaluate import deflated_sharpe_full

    monkeypatch.setattr(wave2, "ledger_trials", lambda path: 0)
    rng = np.random.default_rng(7)
    normal = rng.normal(size=1000)
    fat = -rng.standard_t(3, size=1000) - rng.exponential(1.0, 1000)  # left-skewed, fat
    full = {}
    for name, raw in (("normal", normal), ("fat", fat)):
        z = (raw - raw.mean()) / raw.std(ddof=1)
        values = 0.004 + 0.02 * z  # identical mean and sd -> identical Sharpe
        out = tmp_path / name
        _shaped(out, name, values, hold=21)
        (s,) = wave2_summarize(out, method="rank", expected=1, dsr="full")["variants"].values()
        full[name] = s
    assert full["normal"]["mean_sharpe"] == pytest.approx(full["fat"]["mean_sharpe"])
    assert full["fat"]["skew"] < -0.5 and full["fat"]["kurtosis"] > 6
    assert full["normal"]["deflated_sharpe_full"] > 0.5
    gap = full["normal"]["deflated_sharpe_full"] - full["fat"]["deflated_sharpe_full"]
    # The per-day basis (Sharpe / sqrt(252) over every overlapping day) hides most of it.
    f, n = full["fat"], full["normal"]
    per_day = deflated_sharpe_full(
        n["mean_sharpe"], n["days"], n["skew"], n["kurtosis"], 1
    ) - deflated_sharpe_full(f["mean_sharpe"], f["days"], f["skew"], f["kurtosis"], 1)
    assert gap > 0.02 and gap > 2 * per_day


def test_full_dsr_hold_1_is_the_plain_function_and_normal_moments_track_the_old_dsr():
    from hft.ml.evaluate import deflated_sharpe, deflated_sharpe_full

    assert wave2.full_dsr(1.2, 800, 1, -0.4, 6.0, 50) == pytest.approx(
        deflated_sharpe_full(1.2, 800, -0.4, 6.0, 50)
    )
    for sharpe, days, trials in ((1.0, 1000, 430), (1.3, 1500, 430), (0.8, 800, 100)):
        assert wave2.full_dsr(sharpe, days, 21, 0.0, 3.0, trials) == pytest.approx(
            deflated_sharpe(sharpe, trials, days), abs=0.02
        )
    assert wave2.full_dsr(1.0, 30, 21, 0.0, 3.0, 10) == 0.0  # < 2 effective observations


def test_full_dsr_meta_control_gain_uses_the_full_basis(tmp_path, monkeypatch):
    from hft.ml.evaluate import return_moments

    _write(tmp_path, "meta-a", {"method": "meta", "k": 1}, 0.002, 3)
    (vid,) = [d.name for d in tmp_path.iterdir() if d.is_dir()]
    path = tmp_path / vid / "summary.json"
    summary = json.loads(path.read_text())
    summary |= {"control_sharpe": 0.5, "control_days": 200, "base_passed": True}
    path.write_text(json.dumps(summary))
    result = wave2_summarize(
        tmp_path, method="meta", expected=1, ledger=tmp_path / "l.md", dsr="full"
    )
    s = result["variants"][vid]
    skew, kurt = return_moments(wave2._pooled_active(tmp_path / vid))
    control = wave2.full_dsr(0.5, 200, 21, skew, kurt, result["trials"])
    assert s["control_moments"] == "variant"
    assert s["control_dsr_gain"] == pytest.approx(s["deflated_sharpe_full"] - control)
