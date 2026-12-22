"""Daily-bar entry signals for the idea harness.

A signal is a boolean `(D, S)` array. `signal[d, s]` means "buy symbol s at the open of
row d", the convention of `hft.ml.rule_tests.drift`. Every rule therefore decides from
closes up to row d - 1 only. NaN inputs never produce a True: a symbol without a usable
score or without an open on row d is not eligible.

Families (parameter candidates live in `SPACES`, which the idea loop proposes from):
`momentum`, `reversal`, `always` (the buy-and-hold reference), `dual_momentum` (momentum
restricted to names with a positive own return), `breakout` (new `window`-session closing
high), `low_vol` (lowest trailing volatility), `turn_of_month` (calendar only) and
`regime` (another family, gated by the universe index sitting above its moving average).
`earnings_drift` is deferred: the filing dates exist locally (`data/earnings`), but `Bars`
carries none and the loop must not fetch from the network, so it needs a harness change
and its own pre-registration (see docs/specs/2026-12-22-idea-loop-signals-preregistration.md).
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Bars(NamedTuple):
    """Daily bars on a common calendar; NaN where a symbol has no bar."""

    dates: np.ndarray  # (D,) 'YYYY-MM-DD' strings
    opens: np.ndarray  # (D, S) float64
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray
    symbols: tuple[str, ...]
    # (D, S) raw close / adjusted close per session (`hft.ml.prices`): multiplying an
    # adjusted price by it gives the price actually traded. None means unknown, in which
    # case the adjusted price stands in for it.
    factors: np.ndarray | None = None


SignalFn = Callable[[Bars, dict], np.ndarray]


def _lookback_return(closes: np.ndarray, lookback: int, skip: int) -> np.ndarray:
    """Score for row d: close[d-1-skip] / close[d-1-skip-lookback] - 1, NaN without history.

    Row d enters at its open, so the newest close used is row d - 1 (skip = 0) and the
    `skip` most recent closes before that are left out.
    """
    if lookback < 1 or skip < 0:
        raise ValueError("lookback must be at least 1 and skip not negative")
    out = np.full(closes.shape, np.nan)
    late, early = skip + 1, skip + 1 + lookback
    if len(closes) > early:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[early:] = closes[early - late : len(closes) - late] / closes[: len(closes) - early]
        out[early:] -= 1.0
    return out


def _pick(
    score: np.ndarray,
    opens: np.ndarray,
    count: int,
    *,
    largest: bool,
    allow_fewer: bool = False,
) -> np.ndarray:
    """Per row, mark the `count` highest (or lowest) scores among eligible symbols.

    Eligible means a finite score and a finite open. Rows with fewer than `count`
    eligible symbols mark nothing, so a marked row always holds exactly `count` names,
    unless `allow_fewer` is set: then such a row marks every eligible symbol.
    """
    if count < 1:
        raise ValueError("the number of picks must be at least 1")
    eligible = np.isfinite(score) & np.isfinite(opens)
    ranked = np.where(eligible, score if largest else -score, -np.inf)
    order = np.argsort(-ranked, axis=1, kind="stable")[:, :count]
    signal = np.zeros(score.shape, dtype=bool)
    np.put_along_axis(signal, order, True, axis=1)
    enough = np.ones(len(score), dtype=bool) if allow_fewer else eligible.sum(axis=1) >= count
    return signal & eligible & enough[:, None]


def _param(params: dict, signal: str, key: str) -> int:
    """`params[key]` as an int; a missing key is a `ValueError` that names it."""
    if key not in params:
        raise ValueError(f"signal {signal!r} needs param {key!r}")
    return int(params[key])


def momentum(bars: Bars, params: dict) -> np.ndarray:
    """Buy the `top` symbols with the best `lookback`-row return, skipping the last `skip` rows."""
    lookback, top = _param(params, "momentum", "lookback"), _param(params, "momentum", "top")
    score = _lookback_return(bars.closes, lookback, int(params.get("skip", 0)))
    return _pick(score, bars.opens, top, largest=True)


def reversal(bars: Bars, params: dict) -> np.ndarray:
    """Buy the `bottom` symbols with the worst `lookback`-row return."""
    lookback, bottom = _param(params, "reversal", "lookback"), _param(params, "reversal", "bottom")
    score = _lookback_return(bars.closes, lookback, 0)
    return _pick(score, bars.opens, bottom, largest=False)


def always(bars: Bars, params: dict) -> np.ndarray:
    """Hold everything with an open: the buy-and-hold reference."""
    return np.isfinite(bars.opens)


def dual_momentum(bars: Bars, params: dict) -> np.ndarray:
    """Momentum's best `top` names, but only among names whose own lookback return is > 0.

    With fewer than `top` positive names the row buys just those (possibly none), so the
    strategy moves to cash in a falling market instead of holding the least bad names.
    """
    lookback = _param(params, "dual_momentum", "lookback")
    top = _param(params, "dual_momentum", "top")
    score = _lookback_return(bars.closes, lookback, int(params.get("skip", 0)))
    score = np.where(score > 0, score, np.nan)  # NaN also fails the comparison
    return _pick(score, bars.opens, top, largest=True, allow_fewer=True)


def breakout(bars: Bars, params: dict) -> np.ndarray:
    """Buy names whose latest close (row d - 1) is a new high of the last `window` closes.

    The window ends at row d - 1 and includes it, so a True means "close[d-1] >= every close
    of the `window` sessions up to it". A window with any missing close, or fewer than
    `window` sessions of history, gives False.
    """
    window = _param(params, "breakout", "window")
    if window < 1:
        raise ValueError("window must be at least 1")
    days = len(bars.closes)
    signal = np.zeros(bars.closes.shape, dtype=bool)
    if days > window:
        windows = sliding_window_view(bars.closes, window, axis=0)  # (D-w+1, S, w)
        with np.errstate(invalid="ignore"):  # NaN compares False
            hit = bars.closes[window - 1 :] >= windows.max(axis=-1)
        signal[window:] = hit[: days - window]  # known after row i + w - 1, bought at the next
    return signal & np.isfinite(bars.opens)


def low_vol(bars: Bars, params: dict) -> np.ndarray:
    """Buy the `bottom` names with the lowest std of daily log returns over `window` sessions.

    The returns end at row d - 1 (the last close before the entry); a window with a missing
    or non-positive close has no score.
    """
    window, bottom = _param(params, "low_vol", "window"), _param(params, "low_vol", "bottom")
    if window < 2:
        raise ValueError("window must be at least 2")
    days = len(bars.closes)
    returns = np.full(bars.closes.shape, np.nan)
    if days > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            returns[1:] = np.log(bars.closes[1:] / bars.closes[:-1])
        returns[~np.isfinite(returns)] = np.nan
    score = np.full(bars.closes.shape, np.nan)
    if days > window:
        std = sliding_window_view(returns, window, axis=0).std(axis=-1, ddof=1)
        score[window:] = std[: days - window]  # the std of returns i..i+w-1 scores row i + w
    return _pick(score, bars.opens, bottom, largest=False)


def turn_of_month(bars: Bars, params: dict) -> np.ndarray:
    """Buy every name with an open in the last `days_before` and first `days_after` sessions.

    Uses the date strings only (no prices). Month boundaries are read from the sessions in
    `bars.dates`, so the first month (its start may be cut off) never counts as a month
    start and the last month (its end may be cut off) never counts as a month end.
    """
    before = _param(params, "turn_of_month", "days_before")
    after = _param(params, "turn_of_month", "days_after")
    if before < 0 or after < 0:
        raise ValueError("days_before and days_after must not be negative")
    months = np.array([str(date)[:7] for date in bars.dates])
    days = len(months)
    month_id = np.concatenate([[0], np.cumsum(months[1:] != months[:-1])]) if days else months
    rows = np.arange(days)
    first = np.zeros(days, dtype=int)
    last = np.zeros(days, dtype=int)
    for month in np.unique(month_id):
        members = np.flatnonzero(month_id == month)
        first[members], last[members] = members[0], members[-1]
    near_end = (last - rows < before) & (month_id < (month_id[-1] if days else 0))
    near_start = (rows - first < after) & (month_id > 0)
    return (near_end | near_start)[:, None] & np.isfinite(bars.opens)


def _index_above_mean(closes: np.ndarray, window: int) -> np.ndarray:
    """Per row d: the universe index at row d - 1 is above its mean over `window` sessions.

    The index is the NaN-aware mean over symbols of close / first finite close of that
    symbol (the construction of the fallback sleeve). Rows with fewer than `window`
    sessions of history, or an undefined index, are False.
    """
    days = len(closes)
    out = np.zeros(days, dtype=bool)
    finite = np.isfinite(closes)
    has_close = finite.any(axis=0)
    if days <= window or not has_close.any():
        return out
    first = closes[finite.argmax(axis=0), np.arange(closes.shape[1])]
    with np.errstate(divide="ignore", invalid="ignore"):
        rebased = closes[:, has_close] / first[has_close]
    rebased[~np.isfinite(rebased)] = np.nan
    seen = np.isfinite(rebased)
    index = np.where(
        seen.any(axis=1), np.nansum(rebased, axis=1) / np.maximum(seen.sum(axis=1), 1), np.nan
    )
    windows = sliding_window_view(index, window)  # (D-w+1, w)
    known = np.isfinite(windows)
    mean = np.where(
        known.any(axis=1), np.nansum(windows, axis=1) / np.maximum(known.sum(axis=1), 1), np.nan
    )
    with np.errstate(invalid="ignore"):
        above = index[window - 1 :] > mean
    out[window:] = above[: days - window]
    return out


# Signals `regime` may wrap: everything but itself and the buy-and-hold reference.
_REGIME_INNER = ("momentum", "reversal", "dual_momentum", "breakout", "low_vol", "turn_of_month")


def regime(bars: Bars, params: dict) -> np.ndarray:
    """The `inner` signal, kept only where the universe index is above its `window` mean.

    `params["inner"]` names a signal in `_REGIME_INNER` and `params["inner_params"]` is its
    parameter dict. The gate uses closes up to row d - 1, like every other rule.
    """
    inner = params.get("inner")
    if inner not in _REGIME_INNER:
        raise ValueError(f"regime inner must be one of {list(_REGIME_INNER)}, got {inner!r}")
    inner_params = params.get("inner_params")
    if not isinstance(inner_params, dict):
        raise TypeError("regime inner_params must be a dict")
    window = _param(params, "regime", "window")
    if window < 1:
        raise ValueError("window must be at least 1")
    signal = REGISTRY[inner](bars, inner_params)
    return signal & _index_above_mean(bars.closes, window)[:, None]


REGISTRY: dict[str, SignalFn] = {
    "momentum": momentum,
    "reversal": reversal,
    "always": always,
    "dual_momentum": dual_momentum,
    "breakout": breakout,
    "low_vol": low_vol,
    "turn_of_month": turn_of_month,
    "regime": regime,
}

# Parameters each signal cannot run without (optional ones, like momentum's `skip`, are
# not listed). Callers check these before loading any data.
REQUIRED_PARAMS: dict[str, tuple[str, ...]] = {
    "momentum": ("lookback", "top"),
    "reversal": ("lookback", "bottom"),
    "always": (),
    "dual_momentum": ("lookback", "top"),
    "breakout": ("window",),
    "low_vol": ("window", "bottom"),
    "turn_of_month": ("days_before", "days_after"),
    "regime": ("inner", "inner_params", "window"),
}

# Candidate values per parameter: the only specs the idea loop may propose (fixed in
# docs/specs/2026-12-22-idea-loop-signals-preregistration.md). `regime` lists only its
# own parameters; `inner_params` is chosen from the inner family's own space.
SPACES: dict[str, dict[str, list]] = {
    "momentum": {"lookback": [126, 252], "skip": [0, 21], "top": [5, 10, 20]},
    "reversal": {"lookback": [5, 10, 21], "bottom": [5, 10]},
    "always": {},
    "dual_momentum": {"lookback": [126, 252], "skip": [21], "top": [5, 10]},
    "breakout": {"window": [126, 252]},
    "low_vol": {"window": [20, 60], "bottom": [5, 10]},
    "turn_of_month": {"days_before": [1, 2], "days_after": [1, 2]},
    "regime": {"inner": list(_REGIME_INNER), "window": [100, 200]},
}


def missing_params(signal: str, params: dict) -> list[str]:
    """Required parameters of `signal` that `params` does not set, in declaration order."""
    return [key for key in REQUIRED_PARAMS.get(signal, ()) if key not in params]
