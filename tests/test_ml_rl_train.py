import numpy as np
import pytest

from hft.ml.rl_train import Policy, grid, pbo


def test_grid_is_the_sixteen_preregistered_configurations():
    configs = grid()
    assert len(configs) == 16 and len({c["id"] for c in configs}) == 16
    assert {c["track"] for c in configs} == {"A", "B"}


def test_pbo_is_low_for_a_consistent_winner_and_high_for_noise():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, (480, 8))
    winner = noise.copy()
    winner[:, 3] += 0.01
    assert pbo(winner) < 0.05
    assert 0.2 < pbo(noise) < 0.8


def test_masked_actions_are_never_chosen():
    import torch

    policy = Policy(15, 5, "gru")
    mask = torch.tensor([[True, False], [False, True]])
    logits, value = policy(torch.zeros(2, 60, 15), torch.zeros(2, 5), mask)
    assert logits.argmax(-1).tolist() == [0, 1] and value.shape == (2,)


def test_daily_random_baseline_floor_uses_session_factor(monkeypatch):
    import torch

    from hft.ml import rl_train
    from hft.ml.rl_env import DailyData, DailyEnv

    days = 140
    start = np.datetime64("2016-01-04")
    data = DailyData(
        dates=np.arange(start, start + np.timedelta64(days, "D")),
        features=np.zeros((days, 1, 3), np.float32),
        gap=np.zeros((days, 1), np.float32),
        open=np.full((days, 1), 25.0, np.float32),  # adjusted, flat
        factor=np.full((days, 1), 4.0, np.float32),  # traded 100 throughout
        valid=np.ones((days, 1), bool),
        cost_bps=np.zeros(1, np.float32),  # the half-cent floor is the whole half-spread
        news=np.zeros((days, 1, 0), np.float32),
        market=(0, 0),
    )
    env = DailyEnv(data.to("cpu"))
    mask = np.arange(days) >= 60
    # The agent is long whenever allowed; the rules force a sale every MAX_HOLD_DAYS.
    monkeypatch.setattr(
        rl_train, "_act", lambda policies, w, e, m: torch.ones(len(w), dtype=torch.long)
    )
    out = rl_train._evaluate_daily(env, data, mask, 1.0, None, True, seed=0)
    side = (0.005 / 100.0 * 1e4 + 1.0) / 1e4  # at the traded price, not at 25
    trip = np.expm1(np.log1p(-side) - np.log1p(side))  # flat prices: only costs
    assert len(out["trades"]) > 1
    np.testing.assert_allclose(out["trades"], trip, rtol=1e-4)  # the env's own floor
    random = out["baselines"]["random_matched"]
    assert random.sum() == pytest.approx(len(out["trades"]) * trip, rel=1e-6)


def _write_config(out, config_id, daily, sharpe, deflated):
    """A minimal finished configuration directory, as `run_config` leaves it."""
    import json

    target = out / config_id
    target.mkdir(parents=True)
    side = {
        "strategy": {"total": 0.5, "sharpe": sharpe},
        "holding": {"total": 0.4},
        "beats_holding": True,
        "deflated_sharpe": deflated,
        "trades": 10,
        "per_trade": 0.01,
    }
    result = {
        "validation": side,
        "validation_3x": {"strategy": {"total": 0.4}},
        "baselines": {"buy_open_sell_close": 0.1},
    }
    (target / "result.json").write_text(json.dumps(result))
    np.save(target / "validation-daily.npy", daily)


def test_summary_redeflates_the_sharpe_and_scopes_the_pass_to_the_expected_configs(
    tmp_path, monkeypatch
):
    from hft.ml import rl_train
    from hft.ml.evaluate import deflated_sharpe

    monkeypatch.setattr(rl_train, "NEWS_VARIANT", tmp_path / "missing.json")
    rng = np.random.default_rng(1)
    for name, sharpe in (("B-conv-rich-dsr", 2.5), ("B-conv-rich-log", 1.0)):
        _write_config(tmp_path, name, rng.normal(0.002, 0.005, 480), sharpe, 0.99)
    default = rl_train.summarize(tmp_path)
    assert default["passes"] is False  # sixteen configurations are the default expectation
    assert default["trials"] is None
    scoped = rl_train.summarize(tmp_path, trials=238, expected=2)
    assert scoped["trials"] == 238 and scoped["expected"] == 2
    again = deflated_sharpe(2.5, 238, 480)
    assert scoped["deflated_sharpe"] == pytest.approx(again)
    assert scoped["deflated_sharpe_as_run"] == 0.99
    assert scoped["checks"]["deflated_sharpe_at_least_0.95"] == (again >= 0.95)
    assert scoped["passes"] == (all(scoped["checks"].values()))
    with pytest.raises(ValueError, match="expected"):
        rl_train.summarize(tmp_path, expected=0)


def test_pbo_nan_aware_matches_the_plain_path_without_nans():
    matrix = np.random.default_rng(3).normal(0, 0.01, (160, 4))
    assert pbo(matrix, blocks=8, nan_aware=True) == pbo(matrix, blocks=8)
