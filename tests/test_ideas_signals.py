"""Tests for the idea-loop signal families: planted structure, causality and NaN safety."""

import itertools

import numpy as np
import pytest

from hft.ideas.signals import (
    REGISTRY,
    REQUIRED_PARAMS,
    SPACES,
    SPRINT_FAMILIES,
    Bars,
    missing_params,
)

# One valid parameter set per family, used by the generic causality and NaN tests.
DEFAULTS: dict[str, dict] = {
    "momentum": {"lookback": 60, "skip": 5, "top": 2},
    "reversal": {"lookback": 10, "bottom": 2},
    "always": {},
    "dual_momentum": {"lookback": 60, "skip": 5, "top": 2},
    "breakout": {"window": 40},
    "low_vol": {"window": 20, "bottom": 2},
    "turn_of_month": {"days_before": 2, "days_after": 2},
    "regime": {
        "inner": "momentum",
        "inner_params": {"lookback": 60, "skip": 5, "top": 2},
        "window": 100,
    },
}


def _business_days(start: str, count: int) -> np.ndarray:
    days = np.arange(np.datetime64(start), np.datetime64(start) + np.timedelta64(count * 2, "D"))
    return days[np.is_busday(days)][:count]


def _bars_from_steps(steps: np.ndarray, start: str = "2016-01-04") -> Bars:
    """Bars whose close compounds `steps` (D, S) daily returns and whose open is the last close."""
    days = len(steps)
    closes = 100.0 * np.cumprod(1.0 + steps, axis=0)
    opens = np.vstack([closes[:1], closes[:-1]])
    return Bars(
        dates=_business_days(start, days).astype(str),
        opens=opens,
        highs=np.maximum(opens, closes),
        lows=np.minimum(opens, closes),
        closes=closes,
        volumes=np.full_like(closes, 1e6),
        symbols=tuple(f"S{i}" for i in range(steps.shape[1])),
    )


def _bars(drifts: list[float], days: int = 400, noise: float = 0.002, seed: int = 1) -> Bars:
    rng = np.random.default_rng(seed)
    steps = np.asarray(drifts)[None, :] + rng.normal(0, noise, (days, len(drifts)))
    return _bars_from_steps(steps)


def test_regime_blocks_inner_when_index_below_mean():
    # Every name rises for 250 sessions and then falls for 150: the index crosses below its
    # 100-session mean part-way down while the inner reversal rule keeps picking names.
    steps = np.vstack([np.full((250, 4), 0.002), np.full((150, 4), -0.005)])
    steps += np.random.default_rng(3).normal(0, 0.0005, steps.shape)
    steps[:, 1] *= 1.3  # break ties so the reversal ranking is stable
    bars = _bars_from_steps(steps)
    inner = {"lookback": 5, "bottom": 2}
    params = {"inner": "reversal", "inner_params": inner, "window": 100}
    base = REGISTRY["reversal"](bars, inner)
    gated = REGISTRY["regime"](bars, params)

    # Independent, loop-based reference for the index rule on closes up to row d - 1.
    index = (bars.closes / bars.closes[0]).mean(axis=1)
    expected = np.zeros(len(index), dtype=bool)
    for d in range(100, len(index)):
        window = index[d - 100 : d]  # the 100 sessions ending at row d - 1
        expected[d] = window[-1] > window.mean()

    assert (gated == (base & expected[:, None])).all()
    assert (gated & ~base).sum() == 0  # never adds a pick
    assert gated[150:240].sum() == base[150:240].sum() > 0  # uptrend: inner passes through
    assert base[390:].any() and not gated[390:].any()  # deep decline: blocked
    assert not gated[:100].any()  # fewer than `window` sessions of history


def test_regime_rejects_unusable_inner_signal():
    bars = _bars([0.001, 0.0, -0.001])
    for inner in ("regime", "always", "nonsense"):
        with pytest.raises(ValueError, match="inner"):
            REGISTRY["regime"](bars, {"inner": inner, "inner_params": {}, "window": 100})
    with pytest.raises(TypeError, match="inner_params"):
        REGISTRY["regime"](bars, {"inner": "momentum", "inner_params": [1], "window": 100})


def test_dual_momentum_requires_positive_own_return():
    # Three names trend up and two trend down; asking for four leaves only the three winners.
    bars = _bars([0.003, 0.002, 0.001, -0.001, -0.002], noise=0.0005)
    params = {"lookback": 60, "skip": 5, "top": 4}
    dual = REGISTRY["dual_momentum"](bars, params)
    plain = REGISTRY["momentum"](bars, params)
    late = slice(100, None)
    assert (dual[late].sum(axis=1) == 3).all()
    assert dual[late][:, :3].all() and not dual[late][:, 3:].any()
    assert plain[late][:, 3].any()  # plain momentum would have taken a loser
    # All names falling: nothing qualifies, nothing is bought.
    falling = _bars([-0.001, -0.002, -0.003], noise=0.0005)
    assert not REGISTRY["dual_momentum"](falling, {"lookback": 60, "skip": 0, "top": 2}).any()


def test_breakout_marks_new_highs_only():
    days = 300
    steps = np.zeros((days, 2))
    steps[:150, 0] = 0.004  # S0: rises, then falls, then recovers past its old high
    steps[150:200, 0] = -0.01
    steps[200:, 0] = 0.01
    steps[:, 1] = -0.001  # S1: never makes a new high
    bars = _bars_from_steps(steps)
    signal = REGISTRY["breakout"](bars, {"window": 40})
    closes = bars.closes
    for d in range(len(closes)):
        if d < 40:
            expected = False  # needs 40 closes ending at row d - 1
        else:
            expected = closes[d - 1, 0] >= closes[d - 40 : d, 0].max()
        assert signal[d, 0] == expected, d
    assert signal[40:150, 0].all()  # steady climb: a fresh high every session
    assert not signal[152:190, 0].any()  # in the decline
    assert signal[260:, 0].all()  # above the old high again
    assert not signal[:, 1][41:].any()


def test_low_vol_picks_bottom_n():
    rng = np.random.default_rng(7)
    scales = np.array([0.02, 0.001, 0.01, 0.0005, 0.005])
    steps = rng.normal(0, 1, (200, 5)) * scales
    bars = _bars_from_steps(steps)
    signal = REGISTRY["low_vol"](bars, {"window": 20, "bottom": 2})
    assert not signal[:21].any()  # 20 returns need 21 closes ending at row d - 1
    assert (signal[21:].sum(axis=1) == 2).all()
    assert signal[21:][:, [1, 3]].all()  # the two quietest names, every row
    assert not signal[21:][:, [0, 2, 4]].any()


def test_turn_of_month_uses_dates_only():
    bars = _bars([0.0, 0.001], days=140)
    params = {"days_before": 2, "days_after": 1}
    base = REGISTRY["turn_of_month"](bars, params)
    scrambled = bars._replace(
        closes=np.full_like(bars.closes, np.nan), highs=bars.highs * 0 + 7, lows=bars.lows * 0
    )
    assert (REGISTRY["turn_of_month"](scrambled, params) == base).all()  # opens still finite

    months = np.array([d[:7] for d in bars.dates])
    marked = base[:, 0]
    for d in range(len(months)):
        same = np.flatnonzero(months == months[d])
        from_end = same[-1] - d
        from_start = d - same[0]
        has_before = months[0] != months[d]
        has_after = months[-1] != months[d]
        expected = (from_end < 2 and has_after) or (from_start < 1 and has_before)
        assert marked[d] == expected, bars.dates[d]
    assert marked.sum() > 10
    # Sessions in the middle of a month are never marked.
    assert not marked[[i for i, d in enumerate(bars.dates) if d[8:] in ("14", "15", "16")]].any()


def test_turn_of_month_skips_symbols_without_an_open():
    bars = _bars([0.0, 0.001], days=100)
    opens = bars.opens.copy()
    opens[:, 1] = np.nan
    signal = REGISTRY["turn_of_month"](bars._replace(opens=opens), DEFAULTS["turn_of_month"])
    assert signal[:, 0].any() and not signal[:, 1].any()


def _poison_from(bars: Bars, d: int, rng: np.random.Generator) -> Bars:
    """Replace what a decision at row d must not see: closes from row d, opens after row d."""

    def junk(array: np.ndarray, start: int) -> np.ndarray:
        out = array.copy()
        out[start:] = rng.uniform(1.0, 1000.0, out[start:].shape)
        return out

    return bars._replace(
        opens=junk(bars.opens, d + 1),
        highs=junk(bars.highs, d),
        lows=junk(bars.lows, d),
        closes=junk(bars.closes, d),
        volumes=junk(bars.volumes, d),
    )


@pytest.mark.parametrize("name", sorted(set(REGISTRY) - set(SPRINT_FAMILIES)))
def test_every_family_is_causal_and_nan_safe(name):
    params = DEFAULTS[name]
    bars = _bars([0.003, 0.002, 0.001, 0.0, -0.001, -0.002], days=420, noise=0.01)
    base = REGISTRY[name](bars, params)
    assert base.dtype == bool and base.shape == bars.closes.shape
    assert base.any(), "the default parameters must produce signals to make this test meaningful"

    rng = np.random.default_rng(11)
    for d in (130, 260, 300, 419):
        poisoned = REGISTRY[name](_poison_from(bars, d, rng), params)
        assert (poisoned[: d + 1] == base[: d + 1]).all(), f"{name} reads rows >= {d}"

    # NaN safety: a symbol with no bars at all, a bar-less stretch, and NaN highs/volumes.
    opens, closes = bars.opens.copy(), bars.closes.copy()
    opens[:, 0] = closes[:, 0] = np.nan
    opens[200:210, 3] = closes[200:210, 3] = np.nan
    holes = bars._replace(opens=opens, closes=closes, highs=bars.highs * np.nan)
    signal = REGISTRY[name](holes, params)
    assert signal.dtype == bool and signal.shape == closes.shape
    assert not signal[:, 0].any()
    assert not signal[~np.isfinite(opens)].any()  # nothing without an entry open


def test_every_family_handles_short_history():
    bars = _bars([0.001, 0.0, -0.001], days=15)
    for name, params in DEFAULTS.items():
        signal = REGISTRY[name](bars, params)
        assert signal.shape == bars.closes.shape and signal.dtype == bool


def test_spaces_cover_every_registry_entry():
    assert set(SPACES) == set(REGISTRY) == set(REQUIRED_PARAMS)
    assert SPACES["always"] == {}
    assert SPACES["momentum"] == {"lookback": [126, 252], "skip": [0, 21], "top": [5, 10, 20]}
    assert SPACES["reversal"] == {"lookback": [5, 10, 21], "bottom": [5, 10]}
    assert SPACES["dual_momentum"] == {"lookback": [126, 252], "skip": [21], "top": [5, 10]}
    assert SPACES["breakout"] == {"window": [126, 252]}
    assert SPACES["low_vol"] == {"window": [20, 60], "bottom": [5, 10]}
    assert SPACES["turn_of_month"] == {"days_before": [1, 2], "days_after": [1, 2]}
    assert SPACES["regime"]["window"] == [100, 200]
    # The sprint families are not regime inners; their causality is tested in
    # tests/test_ideas_signals_sprint.py.
    assert set(SPACES["regime"]["inner"]) == (
        set(REGISTRY) - {"regime", "always"} - set(SPRINT_FAMILIES)
    )
    for name, space in SPACES.items():
        assert all(values for values in space.values()), name
        # Everything a family cannot run without is something the proposer can vary.
        required = set(REQUIRED_PARAMS[name]) - ({"inner_params"} if name == "regime" else set())
        assert required <= set(space), name


def test_every_declared_combination_runs():
    bars = _bars([0.003, 0.002, 0.001, 0.0, -0.001, -0.002] * 3, days=600, noise=0.01)
    for name, space in SPACES.items():
        if name == "regime":
            continue
        for values in itertools.product(*space.values()):
            params = dict(zip(space, values, strict=True))
            assert missing_params(name, params) == []
            signal = REGISTRY[name](bars, params)
            assert signal.shape == bars.closes.shape and signal.dtype == bool
    for inner in SPACES["regime"]["inner"]:
        inner_space = SPACES[inner]
        values = [v[0] for v in inner_space.values()]
        inner_params = dict(zip(inner_space, values, strict=True))
        for window in SPACES["regime"]["window"]:
            params = {"inner": inner, "inner_params": inner_params, "window": window}
            assert missing_params("regime", params) == []
            signal = REGISTRY["regime"](bars, params)
            assert signal.shape == bars.closes.shape


def test_missing_params_covers_the_new_families():
    assert missing_params("regime", {}) == ["inner", "inner_params", "window"]
    assert missing_params("regime", {"inner": "momentum", "window": 100}) == ["inner_params"]
    assert missing_params("dual_momentum", {"lookback": 126}) == ["top"]
    assert missing_params("breakout", {}) == ["window"]
    assert missing_params("low_vol", {"window": 20}) == ["bottom"]
    assert missing_params("turn_of_month", {"days_before": 1}) == ["days_after"]
    assert missing_params("always", {}) == []
