"""Tests for the idea sprint's Family A signals (docs/specs/2026-12-31-idea-sprint-preregistration.md).

Each signal gets a constructed case with a known answer, a boundary check on its window, the
minimum-history / NaN rules, and one shared causality test: replacing every row at or after
the entry row d with junk leaves the picks of rows up to d unchanged.
"""

import numpy as np
import pytest

from hft.ideas.signals import (
    REGISTRY,
    REQUIRED_PARAMS,
    SPACES,
    SPRINT_FAMILIES,
    SPRINT_VARIANTS,
    Bars,
    missing_params,
)


def _dates(start: str, count: int) -> np.ndarray:
    days = np.arange(np.datetime64(start), np.datetime64(start) + np.timedelta64(count * 2, "D"))
    return days[np.is_busday(days)][:count].astype(str)


def _bars(
    closes: np.ndarray,
    *,
    highs: np.ndarray | None = None,
    volumes: np.ndarray | float = 1e6,
    start: str = "2016-01-04",
) -> Bars:
    """Bars whose open is the previous close; high defaults to the close."""
    opens = np.vstack([closes[:1], closes[:-1]])
    return Bars(
        dates=_dates(start, len(closes)),
        opens=opens,
        highs=closes if highs is None else highs,
        lows=closes,
        closes=closes,
        volumes=np.broadcast_to(np.asarray(volumes, float), closes.shape).copy(),
        symbols=tuple(f"S{i}" for i in range(closes.shape[1])),
    )


def _from_returns(steps: np.ndarray) -> np.ndarray:
    return 100.0 * np.cumprod(1.0 + steps, axis=0)


def _picked(signal: np.ndarray, row: int) -> set[int]:
    return set(np.flatnonzero(signal[row]).tolist())


def test_registration_matches_the_preregistered_grid():
    assert set(SPRINT_FAMILIES) <= set(REGISTRY)
    assert len(SPRINT_VARIANTS) == 17
    assert len(set(SPRINT_VARIANTS)) == 17
    for name in SPRINT_FAMILIES:
        assert REQUIRED_PARAMS[name] == ("top",)
        assert missing_params(name, {"top": 10}) == []
        assert missing_params(name, {}) == ["top"]
    tops = {
        "high52": [10, 25],
        "intermediate_momentum": [10, 25],
        "residual_momentum": [10, 25],
        "seasonality": [10, 25],
        "low_max": [25, 50],
        "high_volume": [10, 25],
        "illiquidity": [25],
    }
    for name, values in tops.items():
        assert SPACES[name] == {"top": values}
    assert {(s, t) for s, t, _ in SPRINT_VARIANTS} == {(s, t) for s in tops for t in tops[s]}
    holds = {s: sorted({h for n, _, h in SPRINT_VARIANTS if n == s}) for s in tops}
    assert holds["high52"] == holds["intermediate_momentum"] == [21, 63]
    assert holds["illiquidity"] == [63]
    assert all(holds[s] == [21] for s in ("residual_momentum", "seasonality", "low_max"))
    assert holds["high_volume"] == [21]


def test_high52_picks_names_closest_to_their_peak():
    # Each name rises to 200 by row 250, then falls: name k ends k * 8% below its peak.
    days, names = 300, 5
    closes = np.empty((days, names))
    for k in range(names):
        up = np.linspace(100, 200, 251)
        down = np.linspace(200, 200 * (1 - 0.08 * k), days - 251 + 1)[1:]
        closes[:, k] = np.concatenate([up, down])
    bars = _bars(closes)
    signal = REGISTRY["high52"](bars, {"top": 2})
    assert _picked(signal, 299) == {0, 1}
    # The rule uses highs, not closes: a high spike at row 280 lifts the peak of name 0 only.
    highs = closes.copy()
    highs[280, 0] = 400.0
    spiked = REGISTRY["high52"](_bars(closes, highs=highs), {"top": 2})
    assert _picked(spiked, 299) == {1, 2}
    # Row 280 enters at its open and sees rows up to 279 only, so the spike is invisible there.
    assert 0 in _picked(spiked, 280)
    assert 0 not in _picked(spiked, 281)
    assert not signal[:252].any()  # needs 252 sessions of highs


def test_high52_window_boundary_and_missing_high():
    days = 400
    closes = np.full((days, 4), 100.0)
    highs = closes.copy()
    highs[100, 0] = 150.0  # in the window for rows d <= 352, out of it from d = 353
    highs[:, 3] = np.nan
    highs[300, 2] = np.nan  # a hole in the window blocks the score while it is inside it
    signal = REGISTRY["high52"](_bars(closes, highs=highs), {"top": 1})
    # At d = 352 the window is rows 100..351 and holds the spike: name 0 sits at 100/150.
    assert 0 not in _picked(signal, 352)
    # At d = 353 the window is rows 101..352: name 0 is back at its peak (ratio 1, tie -> first).
    assert _picked(signal, 353) == {0}
    # Names with a missing high anywhere in the window are never eligible there.
    assert 2 not in _picked(signal, 360)
    assert not signal[:, 3].any()


def test_intermediate_momentum_uses_months_seven_to_twelve_only():
    days, names = 330, 4
    steps = np.zeros((days, names))
    d = 300
    # Rows d-252..d-127 (returns of close[d-253] -> close[d-127]) rank names 0 > 1 > 2 > 3.
    steps[d - 252 : d - 126, :] = np.array([0.004, 0.003, 0.002, 0.001])
    # The recent 126 rows rank them the other way and must not matter.
    steps[d - 126 : d, :] = np.array([-0.004, -0.001, 0.002, 0.005])
    bars = _bars(_from_returns(steps))
    signal = REGISTRY["intermediate_momentum"](bars, {"top": 2})
    assert _picked(signal, d) == {0, 1}
    score_rows = np.flatnonzero(signal.any(axis=1))
    assert score_rows.min() == 253  # first row with close[d-253]


def test_residual_momentum_ranks_by_idiosyncratic_return():
    rng = np.random.default_rng(5)
    days, names = 420, 10
    d = 400
    market = rng.normal(0.0005, 0.01, days)
    market[d - 147 : d - 21] += 0.002  # a strong market over the summed rows
    beta = np.ones(names)
    beta[0] = 2.0  # high raw momentum from beta alone
    alpha = np.zeros((days, names))
    alpha[d - 147 : d - 21, 1] = 0.001  # genuine idiosyncratic drift over the summed rows
    steps = alpha + beta * market[:, None] + rng.normal(0, 0.002, (days, names))
    bars = _bars(_from_returns(steps))
    plain = REGISTRY["momentum"](bars, {"lookback": 126, "skip": 21, "top": 1})
    residual = REGISTRY["residual_momentum"](bars, {"top": 1})
    assert _picked(plain, d) == {0}  # beta carries plain momentum
    assert _picked(residual, d) == {1}
    # Not before d - 274 >= 0 rows of history exist.
    assert not residual[:274].any()


def test_residual_momentum_needs_200_valid_regression_rows():
    rng = np.random.default_rng(8)
    days, names = 420, 8
    market = rng.normal(0.0005, 0.01, days)
    steps = market[:, None] + rng.normal(0, 0.002, (days, names))
    d = 400
    steps[d - 147 : d - 21, 2] += 0.002  # name 2 is the clear winner when it is eligible
    closes = _from_returns(steps)
    # A run of L missing closes kills L + 1 returns, all before the summed rows d-147..d-22.
    for length, eligible in ((52, True), (53, False)):
        holed = closes.copy()
        holed[d - 270 : d - 270 + length, 2] = np.nan  # 252 - ... valid = 253 - (length + 1)
        signal = REGISTRY["residual_momentum"](_bars(holed), {"top": 1})
        assert (2 in _picked(signal, d)) is eligible, length
    # A hole inside the 126 summed rows blocks the name whatever the regression has.
    holed = closes.copy()
    holed[d - 100, 2] = np.nan
    assert 2 not in _picked(REGISTRY["residual_momentum"](_bars(holed), {"top": 1}), d)


def _years_of_bars(rows: int, seed: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dates = _dates("2016-01-04", rows)
    steps = rng.normal(0.0, 0.004, (rows, 6))
    month = np.array([int(d[5:7]) for d in dates])
    steps[month == 3, 0] += 0.004  # name 0 always rallies in March
    return dates, steps


def test_seasonality_needs_three_prior_years_and_picks_the_seasonal_name():
    dates, steps = _years_of_bars(1500)
    bars = _bars(_from_returns(steps))
    signal = REGISTRY["seasonality"](bars, {"top": 1})
    years = np.array([int(d[:4]) for d in dates])
    month = np.array([int(d[5:7]) for d in dates])

    def in_march(year: int) -> np.ndarray:
        return np.flatnonzero((years == year) & (month == 3))

    # March 2019 has three prior Marches; March 2018 has two; so 2018 and earlier are empty.
    assert not signal[years <= 2018].any()
    for row in in_march(2019):
        assert _picked(signal, row) == {0}
    for row in in_march(2020):
        assert _picked(signal, row) == {0}
    # The score is a constant over a month: the picks never change inside it.
    rows = in_march(2019)
    assert (signal[rows] == signal[rows[0]]).all()


def test_seasonality_score_is_the_mean_of_three_month_returns():
    dates = _dates("2016-01-04", 1500)
    month = np.array([int(d[5:7]) for d in dates])
    years = np.array([int(d[:4]) for d in dates])
    steps = np.zeros((1500, 3))
    # In each April the names return (2k+1)% over the month in 2016/2017/2018.
    for k, (a, b, c) in enumerate([(0.02, 0.0, 0.01), (0.0, 0.0, 0.0), (0.05, -0.03, -0.01)]):
        for year, value in zip((2016, 2017, 2018), (a, b, c), strict=True):
            rows = np.flatnonzero((years == year) & (month == 4))
            steps[rows, k] = (1 + value) ** (1 / len(rows)) - 1
    bars = _bars(_from_returns(steps))
    signal = REGISTRY["seasonality"](bars, {"top": 1})
    row = np.flatnonzero((years == 2019) & (month == 4))[3]
    # Means: name 0 = 1.0%, name 1 = 0%, name 2 = 0.33%: name 0 wins.
    assert _picked(signal, row) == {0}
    # With a missing close at the 2018 March month end, name 0 has no complete history.
    closes = bars.closes.copy()
    last_march = np.flatnonzero((years == 2018) & (month == 3))[-1]
    closes[last_march, 0] = np.nan
    gap = REGISTRY["seasonality"](_bars(closes), {"top": 1})
    assert 0 not in _picked(gap, row)


def test_low_max_prefers_names_without_a_recent_spike_and_has_exact_window():
    days, names = 120, 6
    steps = np.full((days, names), 0.001) + np.arange(names) * 1e-5
    d = 100
    steps[d - 10, 0] = 0.10  # spike inside the window
    steps[d - 21, 1] = 0.10  # return row d-21 is the oldest in the window: counts
    steps[d - 22, 2] = 0.10  # one row older: out of the window
    bars = _bars(_from_returns(steps))
    signal = REGISTRY["low_max"](bars, {"top": 3})
    assert _picked(signal, d) == {2, 3, 4}  # lowest MAX: names without a spike in d-21..d-1
    assert len(_picked(signal, d)) == 3
    # A missing close inside the window removes the name.
    closes = _from_returns(steps)
    closes[d - 5, 4] = np.nan
    assert 4 not in _picked(REGISTRY["low_max"](_bars(closes), {"top": 3}), d)


def test_high_volume_ratio_windows():
    days, names = 150, 6
    volumes = np.full((days, names), 1e6)
    d = 100
    volumes[d - 5, 0] = 6e6  # newest-5 window starts at d-5: counts
    volumes[d - 6, 1] = 6e6  # one row older: only in the 63-row mean
    bars = _bars(np.full((days, names), 100.0), volumes=volumes)
    signal = REGISTRY["high_volume"](bars, {"top": 1})
    assert _picked(signal, d) == {0}
    # Name 1 has the lowest ratio, so it is the only one a 5-of-6 pick leaves out.
    assert _picked(REGISTRY["high_volume"](bars, {"top": 5}), d) == {0, 2, 3, 4, 5}
    # The rule needs a full 63-row window and a positive mean.
    assert not signal[:63].any()
    holed = volumes.copy()
    holed[d - 40, 0] = np.nan
    again = REGISTRY["high_volume"](_bars(np.full((days, names), 100.0), volumes=holed), {"top": 1})
    assert 0 not in _picked(again, d)
    zero = np.zeros((days, names))
    nothing = REGISTRY["high_volume"](
        _bars(np.full((days, names), 100.0), volumes=zero), {"top": 1}
    )
    assert not nothing.any()


def test_illiquidity_picks_lowest_dollar_volume_over_63_rows():
    days, names = 150, 5
    closes = np.full((days, names), 50.0)
    volumes = np.tile((np.arange(names) + 1) * 1e5, (days, 1))
    d = 100
    bars = _bars(closes, volumes=volumes)
    assert _picked(REGISTRY["illiquidity"](bars, {"top": 2}), d) == {0, 1}
    # Dollar volume is price times volume: a cheap name with volume 5e5 is still liquid.
    cheap = closes.copy()
    cheap[:, 4] = 1.0  # 1 * 5e5 = 5e5, but name 0 trades 50 * 1e5 = 5e6
    assert 4 in _picked(REGISTRY["illiquidity"](_bars(cheap, volumes=volumes), {"top": 2}), d)
    # A burst of volume at d-64 is outside the window; at d-63 it is inside.
    burst = volumes.copy()
    burst[d - 64, 0] = 1e9
    assert 0 in _picked(REGISTRY["illiquidity"](_bars(closes, volumes=burst), {"top": 2}), d)
    burst = volumes.copy()
    burst[d - 63, 0] = 1e9
    assert 0 not in _picked(REGISTRY["illiquidity"](_bars(closes, volumes=burst), {"top": 2}), d)
    # A missing volume in the window removes the name; too little history gives nothing.
    burst = volumes.copy()
    burst[d - 3, 1] = np.nan
    assert 1 not in _picked(REGISTRY["illiquidity"](_bars(closes, volumes=burst), {"top": 2}), d)
    assert not REGISTRY["illiquidity"](bars, {"top": 2})[:63].any()


def _random_bars(rows: int, names: int = 12, seed: int = 4) -> Bars:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0003, 0.015, (rows, names))
    closes = _from_returns(steps)
    highs = closes * (1 + rng.uniform(0, 0.01, closes.shape))
    volumes = rng.uniform(1e5, 1e6, closes.shape)
    return _bars(closes, highs=highs, volumes=volumes)


def _junk_from(values: np.ndarray, row: int, rng: np.random.Generator) -> np.ndarray:
    """`values` with every row from `row` on replaced by unrelated positive numbers."""
    junk = rng.uniform(1.0, 500.0, values.shape)
    return np.where(np.arange(len(values))[:, None] >= row, junk, values)


@pytest.mark.parametrize("name", SPRINT_FAMILIES)
def test_sprint_signals_never_read_rows_from_the_entry_row_on(name):
    bars = _random_bars(1500)
    params = {"top": 3}
    base = REGISTRY[name](bars, params)
    assert base.dtype == bool and base.shape == bars.closes.shape
    assert base.any(), "the case must produce picks to be a meaningful test"
    assert (base.sum(axis=1)[base.any(axis=1)] == 3).all()
    rng = np.random.default_rng(9)
    for d in (300, 700, 1100, 1499):
        poisoned = bars._replace(
            closes=_junk_from(bars.closes, d, rng),
            highs=_junk_from(bars.highs, d, rng),
            lows=_junk_from(bars.lows, d, rng),
            volumes=_junk_from(bars.volumes, d, rng),
            opens=np.where(np.arange(len(bars.opens))[:, None] >= d, 77.0, bars.opens),
        )
        again = REGISTRY[name](poisoned, params)
        assert (again[: d + 1] == base[: d + 1]).all(), f"{name} reads rows >= {d}"
        # Rows after d may differ; that is the poisoned data, not a causal leak.


@pytest.mark.parametrize("name", SPRINT_FAMILIES)
def test_sprint_signals_survive_missing_data_and_short_history(name):
    bars = _random_bars(1500)
    opens, closes = bars.opens.copy(), bars.closes.copy()
    opens[:, 0] = closes[:, 0] = np.nan
    opens[700:720, 3] = closes[700:720, 3] = np.nan
    holes = bars._replace(opens=opens, closes=closes, highs=bars.highs * np.nan)
    signal = REGISTRY[name](holes, {"top": 3})
    assert signal.dtype == bool and signal.shape == closes.shape
    assert not signal[:, 0].any()
    assert not signal[~np.isfinite(opens)].any()  # nothing without an entry open
    short = _random_bars(20)
    assert not REGISTRY[name](short, {"top": 3}).any()
    empty = _random_bars(0)
    assert REGISTRY[name](empty, {"top": 3}).shape == (0, 12)


@pytest.mark.parametrize("name", SPRINT_FAMILIES)
def test_sprint_signals_pick_exactly_top_names_or_none(name):
    bars = _random_bars(1500, names=6)
    # More picks than names: no row can fill the cohort, so nothing is picked.
    assert not REGISTRY[name](bars, {"top": 7}).any()
    counts = REGISTRY[name](bars, {"top": 2}).sum(axis=1)
    assert set(counts.tolist()) <= {0, 2}
    with pytest.raises(ValueError):
        REGISTRY[name](bars, {})


def test_zero_volume_counts_as_missing_in_the_volume_signals():
    days, names = 150, 5
    closes = np.full((days, names), 50.0)
    volumes = np.tile((np.arange(names) + 1) * 1e5, (days, 1))
    d = 100
    volumes[d - 30, 4] = 0.0  # a dead bar in the window: name 4 has no usable volume history
    volumes[:, 0] = 0.0  # a name that never trades must not rank as the least liquid
    bars = _bars(closes, volumes=volumes)
    picked = _picked(REGISTRY["illiquidity"](bars, {"top": 2}), d)
    assert picked == {1, 2}
    # A zero-volume bar inside the 5-row window must not make a volume "spike" ratio either.
    spiky = np.full((days, names), 1e6)
    spiky[d - 3, 2] = 0.0
    spiky[d - 5 : d, 3] = 3e6
    got = _picked(REGISTRY["high_volume"](_bars(closes, volumes=spiky), {"top": 1}), d)
    assert got == {3}
    assert 2 not in _picked(REGISTRY["high_volume"](_bars(closes, volumes=spiky), {"top": 4}), d)
