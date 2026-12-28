"""Cross-sectional daily net (wave 2 method D) on synthetic bars, CPU only."""

import json
import time

import numpy as np
import pytest
import torch

from hft.ideas.harness import Bars
from hft.ml import xsec_train
from hft.ml.features import DAILY_FEATURES, DailyFrame
from hft.ml.xsec_train import (
    COLAB_GRID,
    GRID,
    XsecNet,
    XsecSpec,
    bar_channels,
    build_batch,
    fit_fold,
    listmle_loss,
    prepare,
    run_variant,
    smoke_spec,
    top_picks,
)

NAMES = 12


def _inputs(days: int = 1300, names: int = NAMES, seed: int = 0):
    rng = np.random.default_rng(seed)
    closes = 40 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (days, names)), axis=0))
    opens = closes * np.exp(rng.normal(0, 0.002, closes.shape))
    highs, lows = np.maximum(opens, closes) * 1.01, np.minimum(opens, closes) * 0.99
    volumes = rng.uniform(1e5, 2e5, closes.shape)
    closes[:200, 0] = np.nan  # a late listing
    opens[:200, 0] = np.nan
    cal = np.busday_offset("2016-01-04", np.arange(days), roll="forward")
    dates = np.datetime_as_string(cal, "D")
    symbols = tuple(f"S{i}" for i in range(names))
    bars = Bars(dates, opens, highs, lows, closes, volumes, symbols, None)
    frame = DailyFrame(
        cal.astype("datetime64[D]"),
        np.array(symbols),
        rng.normal(size=(days, names, len(DAILY_FEATURES))).astype(np.float32),
        np.zeros((days, names), np.float32),
        np.ones((days, names), bool),
    )
    return bars, frame, np.full(names, 2.0)


def test_grids_order_and_names():
    assert [s.name for s in GRID] == [
        "xsec-listmle-top10-w64-s0",
        "xsec-listmle-top25-w64-s0",
        "xsec-l2-top10-w64-s0",
        "xsec-l2-top25-w64-s0",
    ]
    assert len(COLAB_GRID) == 8
    assert {(s.width, s.epochs) for s in COLAB_GRID} == {(128, 24)}
    assert [s.seed for s in COLAB_GRID] == [1] * 4 + [2] * 4
    assert len({s.variant_id for s in GRID + COLAB_GRID}) == 12
    config = GRID[0].config()
    assert config["method"] == "xsec" and config["universe"] == "broad"
    assert config["channel_scale"] == [100.0, 1.0, 100.0, 100.0, 100.0]


def test_channels_are_causal_and_scaled():
    bars, _, _ = _inputs(days=80)
    chans = bar_channels(bars)
    c, o = bars.closes, bars.opens
    assert np.isclose(chans[50, 3, 0], 100 * np.log(c[50, 3] / c[49, 3]), rtol=1e-5)
    assert np.isclose(chans[50, 3, 3], 100 * (o[50, 3] / c[49, 3] - 1), rtol=1e-4)
    assert np.isnan(chans[10, 3, 1])  # volume mean needs 20 bars
    # changing a future bar never changes an earlier bar's channels
    later = Bars(bars.dates, o, bars.highs, bars.lows, c.copy(), bars.volumes, bars.symbols, None)
    later.closes[60:] *= 2
    assert np.array_equal(bar_channels(later)[:60], chans[:60], equal_nan=True)


def test_day_batches_never_mix_days():
    bars, frame, spreads = _inputs(days=400)
    data, _, _ = prepare(bars, frame, spreads, lookback=10)
    days = np.array([150, 250, 300])  # 150: S0 not listed yet (fewer names)
    batch = build_batch(data, days)
    assert batch.seq.shape[:2] == (3, NAMES)
    for b, d in enumerate(days):
        present = batch.mask[b]
        assert list(batch.cols[b, present]) == list(np.flatnonzero(data.valid[d]))
        assert (batch.cols[b, ~present] == -1).all()
        for j, col in enumerate(batch.cols[b, present]):
            want = np.nan_to_num(data.channels[d - 10 : d, col])
            assert np.array_equal(batch.seq[b, j], want)
    assert batch.mask[0].sum() == NAMES - 1
    # attention never crosses days: a day's scores ignore another day in the batch
    model = XsecNet(8).eval()
    seq, feats, mask = (torch.as_tensor(a) for a in (batch.seq, batch.feats, batch.mask))
    together = model(seq, feats, mask)[0]
    alone = model(seq[:1], feats[:1], mask[:1])[0]
    other = seq.clone()
    other[1:] = torch.randn_like(other[1:])
    assert torch.allclose(together[mask[0]], alone[mask[0]], atol=1e-5)
    assert torch.allclose(model(other, feats, mask)[0][mask[0]], alone[mask[0]], atol=1e-5)


def test_listmle_ignores_masked_names_and_matches_hand_value():
    scores = torch.tensor([[2.0, 0.5, 9.0, 1.0]])
    net = torch.tensor([[0.1, 0.3, -5.0, -0.2]])
    mask = torch.tensor([[True, True, False, True]])
    # order by net: idx1 (0.5), idx0 (2.0), idx3 (1.0)
    s = [0.5, 2.0, 1.0]
    want = sum(np.log(np.sum(np.exp(s[i:]))) - s[i] for i in range(3)) / 3
    assert float(listmle_loss(scores, net, mask)) == pytest.approx(want, rel=1e-6)
    changed = scores.clone()
    changed[0, 2] = -100.0
    other_net = net.clone()
    other_net[0, 2] = 50.0
    assert float(listmle_loss(changed, other_net, mask)) == pytest.approx(want, rel=1e-6)
    # a day with fewer than 2 names is ignored; all-masked gives 0 without NaN
    empty = torch.zeros_like(mask)
    assert float(listmle_loss(scores, net, empty)) == 0.0


def test_fit_fold_gathers_only_train_and_stop_sessions(monkeypatch):
    bars, frame, spreads = _inputs(days=400)
    data, _, _ = prepare(bars, frame, spreads, lookback=10)
    seen: list[int] = []
    real = xsec_train.build_batch

    def spy(d, days):
        seen.extend(int(x) for x in days)
        return real(d, days)

    monkeypatch.setattr(xsec_train, "build_batch", spy)
    train, stop = np.arange(20, 200), np.arange(200, 240)
    spec = XsecSpec("listmle", 3, width=8, epochs=3, lookback=10)
    _, epochs = fit_fold(spec, data, train, stop, device="cpu", rng=np.random.default_rng(0))
    assert 1 <= epochs <= 3
    assert set(seen) <= set(range(20, 240))
    assert set(range(200, 240)) <= set(seen)  # the stop set was evaluated


def test_top_picks_need_enough_eligible_names():
    scores = np.array([[1.0, np.nan, 3.0, 2.0], [np.nan, np.nan, 1.0, np.nan]])
    picks = top_picks(scores, 2)
    assert picks[0].tolist() == [False, False, True, True]
    assert not picks[1].any()


def test_run_variant_smoke_writes_layout_quickly(tmp_path, monkeypatch):
    bars, frame, spreads = _inputs()
    monkeypatch.setattr(xsec_train, "load_inputs", lambda *a: (bars, frame, spreads))
    spec = smoke_spec(XsecSpec("listmle", 3))
    start = time.time()
    summary = run_variant(
        spec,
        tmp_path,
        list(bars.symbols),
        out=tmp_path / "out",
        device="cpu",
        trials=300,
        years=(2019, 2020),
    )
    assert time.time() - start < 60
    folder = tmp_path / "out" / xsec_train.variant_key(spec, "kaggle")
    for name in ("config.json", "oos-daily.npy", "oos-dates.npy", "summary.json"):
        assert (folder / name).exists()
    metrics = json.loads((folder / "fold-2019-metrics.json").read_text())
    for key in ("ndcg10", "days_picked", "picks", "wall_seconds", "epochs_run"):
        assert key in metrics
    assert metrics["picks"] > 0
    assert summary["dsr_trials"] == 300
    dates = np.load(folder / "oos-dates.npy")
    assert dates[0].startswith("2019") and dates[-1].startswith("2020")
    result = xsec_train.wave2_summarize(
        tmp_path / "out", method="xsec", expected=1, trials=300, ledger=tmp_path / "l.md"
    )
    assert xsec_train.variant_key(spec, "kaggle") in result["variants"]
    assert json.loads((folder / "config.json").read_text())["source"] == "kaggle"
    assert metrics["nonfinite_days"] == 0


def test_cli_rejects_bad_variant_index(tmp_path):
    with pytest.raises(SystemExit):
        xsec_train.main(["--out", str(tmp_path), "--variants", "4"])


def test_notebook_cells_compile():
    from pathlib import Path

    nb = json.loads(Path("notebooks/kaggle_xsec.ipynb").read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code
    text = "\n".join("".join(c["source"]) for c in code)
    for cell in code:
        compile("".join(cell["source"]), "cell", "exec")
    assert "xsec-results.zip" in text and "1DayRaw" in text and "SPY" in text
    assert '"--grid", "base"' in text
    assert "torch.cuda.is_available()" in text


def test_listmle_gradients_stay_finite_with_padding():
    scores = torch.randn(2, 5, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    listmle_loss(scores, torch.randn(2, 5), mask).backward()
    assert torch.isfinite(scores.grad).all()
    assert (scores.grad[~mask] == 0).all()


def test_nonfinite_scores_drop_the_day():
    scores = np.array([[1.0, np.nan, 2.0], [1.0, np.inf, 2.0], [3.0, 2.0, 1.0]], np.float32)
    eligible = np.array([[True, False, True], [True, True, True], [True, True, True]])
    cleaned, days = xsec_train.drop_nonfinite(scores, eligible)
    assert days == 1  # day 0's NaN is an ineligible name, day 1's inf is eligible
    assert np.isnan(cleaned[1]).all() and np.isfinite(cleaned[2]).all()
    assert not top_picks(cleaned, 2)[1].any()


def test_run_variant_counts_nonfinite_days(tmp_path, monkeypatch):
    bars, frame, spreads = _inputs()
    monkeypatch.setattr(xsec_train, "load_inputs", lambda *a: (bars, frame, spreads))
    real = xsec_train.predict_days

    def broken(model, data, rows, *, device):
        out = real(model, data, rows, device=device)
        out[:5] = np.where(np.isfinite(out[:5]), np.nan, out[:5])  # model emits NaN
        out[:5, 1] = np.nan
        return out

    monkeypatch.setattr(xsec_train, "predict_days", broken)
    spec = smoke_spec(XsecSpec("l2", 3))
    run_variant(
        spec, tmp_path, list(bars.symbols), out=tmp_path, device="cpu", trials=10, years=(2019,)
    )
    folder = tmp_path / xsec_train.variant_key(spec, "kaggle")
    metrics = json.loads((folder / "fold-2019-metrics.json").read_text())
    assert metrics["nonfinite_days"] >= 1


def test_sources_pool_in_one_summary(tmp_path, monkeypatch, capsys):
    bars, frame, spreads = _inputs()
    monkeypatch.setattr(xsec_train, "load_inputs", lambda *a: (bars, frame, spreads))
    spec = smoke_spec(XsecSpec("listmle", 3))
    for source in ("kaggle", "colab"):
        run_variant(
            spec,
            tmp_path,
            list(bars.symbols),
            out=tmp_path,
            device="cpu",
            trials=10,
            source=source,
            years=(2019,),
        )
    assert xsec_train.variant_key(spec, "kaggle") != xsec_train.variant_key(spec, "colab")
    with pytest.raises(ValueError):
        xsec_train.variant_config(spec, "laptop")
    xsec_train.main(["--out", str(tmp_path), "--summarize", "--trials", "10"])
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["expected"] == 12 and not result["complete"]
    assert sorted(v["source"] for v in result["variants"].values()) == ["colab", "kaggle"]
    out = capsys.readouterr().out
    assert "| colab |" in out and "| kaggle |" in out


def test_feature_width_matches_the_real_daily_frame():
    """Regression: the Kaggle/Colab grid failed with 'could not broadcast (N,23) into (N,21)'
    because the width was hard-coded; it must follow the feature builder."""
    from hft.ml.features import DAILY_FEATURES
    from hft.ml.xsec_train import FEATURES, XsecNet

    assert FEATURES == len(DAILY_FEATURES) == 23
    assert XsecNet(8).project.in_features == 8 + FEATURES
