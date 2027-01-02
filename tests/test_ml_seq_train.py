"""Tests for `hft.ml.seq_train`: grid, fold fitting, trade simulation, series and summary.

All data is synthetic and the models are tiny, so each test runs in seconds on CPU.
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from hft.ideas.harness import ledger_trials
from hft.ml import seq_train
from hft.ml.seq_data import LOOKBACK, SymbolMinutes, decision_minutes
from hft.ml.seq_train import (
    GRID,
    SeqSpec,
    Trade,
    daily_series,
    fit_fold,
    fold_sessions,
    holding_series,
    passes,
    run_variant,
    simulate_session,
    summarize,
)

MINUTES = 390
TINY = {"width": 4, "epochs": 1, "batch": 256, "lookback": 16}


def _calendar(per_year=12, first=2016, last=2022):
    """`per_year` fake sessions in each year (dates only need to sort and carry the year)."""
    return np.array(
        [
            f"{y}-{1 + d // 28:02d}-{1 + d % 28:02d}"
            for y in range(first, last + 1)
            for d in range(per_year)
        ]
    )


def _symbol(name, dates, seed):
    """A random walk with slightly positive drift; channel 0 is the minute return."""
    rng = np.random.default_rng(seed)
    n = len(dates)
    steps = rng.normal(2e-5, 5e-4, (n, MINUTES))
    opens = (100 * np.exp(np.cumsum(steps, axis=1))).astype(np.float32)
    channels = rng.normal(0, 1, (n, MINUTES, 5)).astype(np.float32)
    channels[..., 0] = steps * 1e3
    return SymbolMinutes(name, dates, opens, channels, np.full(n, 385), np.full(n, 2.0, np.float32))


def _flat_session(rt=2.0):
    """One session whose open rises 1 bp per minute."""
    opens = (100 * np.exp(np.arange(MINUTES) * 1e-4))[None].astype(np.float32)
    return SymbolMinutes(
        "AAA",
        np.array(["2021-01-04"]),
        opens,
        np.zeros((1, MINUTES, 5), np.float32),
        np.array([385]),
        np.array([rt], np.float32),
    )


def test_grid_has_eight_variants_in_spec_order_with_stable_ids():
    assert len(GRID) == 8
    assert [(s.model, s.horizon, s.gate) for s in GRID] == [
        (m, h, k) for m in ("gru", "cnn") for h in (15, 60) for k in (1.0, 2.0)
    ]
    assert all(s.lookback == 120 and s.width == 64 and s.epochs == 8 for s in GRID)
    assert GRID[0].name == "seq-gru-h15-k1.0"
    assert len({s.variant_id for s in GRID}) == 8
    assert SeqSpec("gru", 15, 1.0).variant_id == GRID[0].variant_id  # stable
    assert len(GRID[0].variant_id) == 12
    assert seq_train.TRIALS_PRIOR == 292


def test_fit_fold_stops_by_session_and_never_sees_validation_or_embargo_rows(monkeypatch):
    dates = _calendar()
    data = [_symbol("AAA", dates, 0), _symbol("BBB", dates, 1)]
    train, stop, validate = fold_sessions(dates, 2021)
    before = [d for d in dates if d < "2021"]
    assert set(train) | set(stop) == set(before[:-21])  # embargo of 21 sessions
    assert max(stop) < before[-21] and min(stop) > max(train)  # stop = last 15% by date
    assert len(stop) == round(0.15 * len(before[:-21]))
    assert all(d.startswith("2021") for d in validate)

    seen = []
    real = seq_train.gather_windows

    def spy(channels, rows, minutes, lookback):
        owner = next(sm for sm in data if sm.channels is channels)
        seen.extend(owner.dates[rows].tolist())
        return real(channels, rows, minutes, lookback)

    monkeypatch.setattr(seq_train, "gather_windows", spy)
    spec = replace(SeqSpec("gru", 15, 1.0), **TINY)
    model = fit_fold(
        spec, data, train, stop, device="cpu", rng=np.random.default_rng(0), per_session=2
    )
    assert seen and set(seen) <= set(train) | set(stop)
    assert set(seen) & set(stop)  # the stop set was evaluated
    assert not set(seen) & (set(validate) | set(before[-21:]))
    assert model.training is False


def test_simulate_session_caps_two_round_trips_and_never_overlaps():
    sm = _flat_session()
    minutes = decision_minutes(385, 15)
    trades = simulate_session(np.full(len(minutes), 100.0), minutes, sm, 0, 15, 1.0)
    assert len(trades) == 2
    assert trades[0].entry_minute == 5 and trades[0].exit_minute == 20
    assert trades[1].entry_minute >= trades[0].exit_minute
    assert trades[0].net_bp == pytest.approx(15 - 2.0, abs=1e-3)
    assert simulate_session(np.zeros(len(minutes)), minutes, sm, 0, 15, 1.0) == []


def test_simulate_session_skips_entries_without_an_exit_open():
    sm = _flat_session()
    sm.open[0, 20] = np.nan  # the first trade's exit open is missing
    minutes = decision_minutes(385, 15)
    preds = np.zeros(len(minutes))
    preds[:2] = 100.0  # minutes 4 and 9 qualify
    stats = {}
    trades = simulate_session(preds, minutes, sm, 0, 15, 1.0, stats=stats)
    assert [t.entry_minute for t in trades] == [10]
    assert stats == {"skipped_no_exit": 1}
    late = np.array([380])  # exit 396 would be past last_minute
    assert simulate_session(np.array([100.0]), late, sm, 0, 15, 1.0) == []


def test_three_x_stress_reselects_with_the_tripled_gate():
    sm = _flat_session(rt=2.0)
    minutes = decision_minutes(385, 15)
    preds = np.zeros(len(minutes))
    preds[0], preds[10] = 3.0, 7.0  # 1x gate (2 bp) passes both; 3x gate (6 bp) only the second
    one = simulate_session(preds, minutes, sm, 0, 15, 1.0)
    three = simulate_session(preds, minutes, sm, 0, 15, 1.0, cost_multiple=3.0)
    assert [t.entry_minute for t in one] == [5, 55]
    assert [t.entry_minute for t in three] == [55]
    assert three[0].net_bp == pytest.approx(15 - 6.0, abs=1e-3)


def test_daily_series_is_mean_over_traded_symbols_and_zero_when_idle():
    sessions = np.array(["2021-01-04", "2021-01-05"])
    trades = {
        ("AAA", "2021-01-04"): [Trade(5, 20, 10.0), Trade(25, 40, 4.0)],
        ("BBB", "2021-01-04"): [Trade(5, 20, -2.0)],
        ("CCC", "2021-01-04"): [],
    }
    series = daily_series(trades, sessions)
    assert series.dtype == np.float64
    assert series[0] == pytest.approx((14.0 - 2.0) / 2 / 1e4)
    assert series[1] == 0.0

    sm = _flat_session()
    hold = holding_series([sm], np.array(["2021-01-04"]))
    assert hold[0] == pytest.approx(np.exp(385e-4) - 1, rel=1e-4)


def _fake_data(monkeypatch):
    dates = _calendar()
    return [_symbol("AAA", dates, 0), _symbol("BBB", dates, 1)]


def test_run_variant_writes_sleeve_layout_and_summarize_scores_dsr_and_pbo(tmp_path, monkeypatch):
    data = _fake_data(monkeypatch)
    data[0] = replace(data[0], factor_fallbacks=3)
    specs = [replace(SeqSpec("gru", 15, k), **TINY) for k in (1.0, 2.0)]
    for spec in specs:
        summary = run_variant(
            spec,
            data,
            out=tmp_path,
            device="cpu",
            trials=300,
            folds=(2021, 2022),
            per_session=2,
        )
        folder = tmp_path / spec.variant_id
        for name in (
            "config.json",
            "fold-2021-metrics.json",
            "fold-2022-metrics.json",
            "oos-daily.npy",
            "oos-dates.npy",
            "summary.json",
        ):
            assert (folder / name).exists(), name
        config = json.loads((folder / "config.json").read_text())
        assert config["factor_fallback_sessions"] == 3
        daily = np.load(folder / "oos-daily.npy")
        days = np.load(folder / "oos-dates.npy")
        assert daily.dtype == np.float64 and days.dtype == np.dtype("U10")
        assert list(days) == sorted(days) and all(d >= "2021" for d in days)
        fold = json.loads((folder / "fold-2021-metrics.json").read_text())
        for key in (
            "daily_difference",
            "sharpe",
            "trades",
            "random_matched",
            "torch_version",
            "device",
            "wall_seconds",
            "random_trades",
            "skipped_no_exit",
            "cudnn_deterministic",
        ):
            assert key in fold, key
        assert "total" in fold["at_3x"]
        assert summary["passed"] == passes(summary)
        assert len(summary["oos_sha256"]) == 64
    # The two gates share one fit per fold.
    assert len(list((tmp_path / "fits").glob("*.pt"))) == 2

    foreign = tmp_path / "foreign123456"  # e.g. a smoke run in the same directory
    foreign.mkdir()
    (foreign / "summary.json").write_text(json.dumps({"variant": "foreign123456"}))
    result = summarize(tmp_path, trials=300, expected=2, grid=specs)
    assert set(result["variants"]) == {s.variant_id for s in specs}
    assert 0.0 <= result["pbo"] <= 1.0
    assert result["complete"] is True
    assert result["frozen"] == [] or all(result["variants"][v]["passed"] for v in result["frozen"])
    assert (tmp_path / "summary.json").exists()

    partial = summarize(tmp_path, trials=300, expected=8, grid=specs)
    assert partial["complete"] is False and partial["frozen"] == [] and partial["pbo"] is None
    assert partial["frozen_blocked_by_pbo"] is True and "incomplete" in partial["blocked_reason"]


def test_training_and_prediction_windows_share_the_fixed_channel_scale(monkeypatch):
    from hft.ml.rl_env import CHANNEL_SCALE

    sm = _symbol("AAA", _calendar(per_year=1), 0)
    raw = seq_train.gather_windows(sm.channels, np.array([0]), np.array([40]), 16)
    train = seq_train._windows([sm], (np.array([0]), np.array([0]), np.array([40])), [0], 16)
    np.testing.assert_allclose(train, raw * CHANNEL_SCALE)
    seen = []

    def model(x):
        seen.append(x.numpy().copy())
        return x[:, -1, 0]

    seq_train.predict_session(model, sm, 0, 15, device="cpu")
    minutes = decision_minutes(385, 15)
    expected = seq_train.scaled_windows(sm.channels, np.zeros(1, int), minutes[7:8], LOOKBACK)
    np.testing.assert_allclose(seen[0][7], expected[0])
    assert np.abs(seen[0][7][..., 0]).max() > 0.05  # the return channel is no longer ~1e-3


def test_cached_fit_with_a_different_fingerprint_is_refit(tmp_path):
    dates = _calendar()
    data = [_symbol("AAA", dates, 0), _symbol("BBB", dates, 1)]
    spec = replace(SeqSpec("gru", 15, 1.0), **TINY)
    sessions = seq_train.all_sessions(data)
    _, first = seq_train._fold_model(spec, data, 2021, sessions, tmp_path, "cpu", 2)
    _, again = seq_train._fold_model(spec, data, 2021, sessions, tmp_path, "cpu", 2)
    assert first["fit_cached"] is False and again["fit_cached"] is True
    logs = []
    _, other = seq_train._fold_model(
        spec, data, 2021, sessions, tmp_path, "cpu", 3, log=logs.append
    )
    assert other["fit_cached"] is False and logs
    _, fewer = seq_train._fold_model(spec, data[:1], 2021, sessions, tmp_path, "cpu", 3)
    assert fewer["fit_cached"] is False


def test_passes_rule():
    good = {
        "mean_daily_difference": 1e-4,
        "deflated_sharpe": 0.6,
        "folds": {"2021": {"at_3x": {"total": 0.01}}, "2022": {"at_3x": {"total": 0.02}}},
    }
    assert passes(good)
    assert not passes({**good, "deflated_sharpe": 0.5})
    assert not passes({**good, "mean_daily_difference": 0.0})
    bad = {**good, "folds": {"2021": {"at_3x": {"total": 0.0}}}}
    assert not passes(bad)


def test_smoke_cli_runs_on_cpu(tmp_path, monkeypatch):
    data = _fake_data(monkeypatch)
    monkeypatch.setattr(seq_train, "load_universe", lambda root, symbols: data[: len(symbols)])
    monkeypatch.setattr(seq_train, "SMOKE_LOOKBACK", 16)
    monkeypatch.setattr(seq_train, "SMOKE_FOLDS", (2022,))
    seq_train.main(
        ["--root", str(tmp_path), "--out", str(tmp_path / "out"), "--smoke", "--variants", "0", "1"]
    )
    folders = [p for p in (tmp_path / "out").iterdir() if (p / "summary.json").exists()]
    assert len(folders) == 2
    assert all(not (p / "fold-2021-metrics.json").exists() for p in folders)
    assert all((p / "fold-2022-metrics.json").exists() for p in folders)
    seq_train.main(
        [
            "--out",
            str(tmp_path / "out"),
            "--summarize",
            "--smoke",
            "--trials",
            "300",
            "--expected",
            "2",
            "--record",
            str(tmp_path / "ledger.md"),
        ]
    )
    ledger = (tmp_path / "ledger.md").read_text()
    assert ledger.count("seq-gru-h15") == 2
    from hft.ideas.proposer import parse_ledger

    parsed = parse_ledger(tmp_path / "ledger.md")
    assert parsed and all(r.signal == "sleeve" and r.params == {} for r in parsed)
    assert all(r.idea.startswith("seq ") for r in parsed)
    seq_train.main(
        [
            "--out",
            str(tmp_path / "out"),
            "--summarize",
            "--smoke",
            "--trials",
            "300",
            "--expected",
            "2",
            "--record",
            str(tmp_path / "ledger.md"),
        ]
    )
    assert (tmp_path / "ledger.md").read_text().count("seq-gru-h15") == 2  # no duplicates


def test_random_matched_draws_the_same_non_overlapping_trade_count():
    sm = _flat_session()
    trades = {("AAA", "2021-01-04"): [Trade(5, 20, 1.0), Trade(25, 40, 1.0)]}
    daily, count = seq_train._random_matched(
        [sm], trades, 60, np.array(["2021-01-04"]), np.random.default_rng(0)
    )
    assert count == 2  # two 60-minute trades always fit without overlap
    assert daily[0] == pytest.approx(2 * (60 - 2.0) / 1e4, rel=1e-3)


def _ledger(path, ideas):
    rows = "".join(f"| 2026-12-2{i % 9} | {idea} | x |\n" for i, idea in enumerate(ideas))
    path.write_text("| date | idea | signal |\n| --- | --- | --- |\n" + rows)
    return path


def test_summary_trials_floor_ignores_explicit_lower_trials_and_own_rows(tmp_path):
    missing = tmp_path / "none.md"
    floor = seq_train.TRIALS_PRIOR + len(seq_train.GRID)
    assert seq_train.summary_trials(missing, 10) == max(floor, ledger_trials(missing) + 8)
    others = [f"idea {i}" for i in range(400)]
    plain = _ledger(tmp_path / "a.md", others)
    expected = ledger_trials(plain) + 8
    assert seq_train.summary_trials(plain, 300) == expected > 300  # --trials 300 cannot lower it
    recorded = _ledger(tmp_path / "b.md", others + [f"seq v{i} seq-gru-h15" for i in range(8)])
    assert seq_train.summary_trials(recorded) == expected  # re-summarising does not double count
    assert seq_train.summary_trials(plain, expected + 5) == expected + 5


def test_summarize_cli_prints_exactly_the_summary_file(tmp_path, monkeypatch, capsys):
    data = _fake_data(monkeypatch)
    monkeypatch.setattr(seq_train, "load_universe", lambda root, symbols: data[: len(symbols)])
    monkeypatch.setattr(seq_train, "SMOKE_LOOKBACK", 16)
    monkeypatch.setattr(seq_train, "SMOKE_FOLDS", (2022,))
    out = tmp_path / "out"
    seq_train.main(["--root", str(tmp_path), "--out", str(out), "--smoke", "--variants", "0"])
    capsys.readouterr()
    ledger = tmp_path / "ledger.md"
    seq_train.main(["--out", str(out), "--summarize", "--smoke", "--expected", "1", "--record",
                    str(ledger)])  # fmt: skip
    printed = capsys.readouterr().out
    assert printed == (out / "summary.json").read_text()
    result = json.loads(printed)
    assert result["variants"] and result["trials"] == seq_train.summary_trials(ledger)
