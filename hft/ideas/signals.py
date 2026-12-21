"""Daily-bar entry signals for the idea harness.

A signal is a boolean `(D, S)` array. `signal[d, s]` means "buy symbol s at the open of
row d", the convention of `hft.ml.rule_tests.drift`. Every rule therefore decides from
closes up to row d - 1 only. NaN inputs never produce a True: a symbol without a usable
score or without an open on row d is not eligible.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np


class Bars(NamedTuple):
    """Daily bars on a common calendar; NaN where a symbol has no bar."""

    dates: np.ndarray  # (D,) 'YYYY-MM-DD' strings
    opens: np.ndarray  # (D, S) float64
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray
    symbols: tuple[str, ...]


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


def _pick(score: np.ndarray, opens: np.ndarray, count: int, *, largest: bool) -> np.ndarray:
    """Per row, mark the `count` highest (or lowest) scores among eligible symbols.

    Eligible means a finite score and a finite open. Rows with fewer than `count`
    eligible symbols mark nothing, so a marked row always holds exactly `count` names.
    """
    if count < 1:
        raise ValueError("the number of picks must be at least 1")
    eligible = np.isfinite(score) & np.isfinite(opens)
    ranked = np.where(eligible, score if largest else -score, -np.inf)
    order = np.argsort(-ranked, axis=1, kind="stable")[:, :count]
    signal = np.zeros(score.shape, dtype=bool)
    np.put_along_axis(signal, order, True, axis=1)
    return signal & eligible & (eligible.sum(axis=1) >= count)[:, None]


def momentum(bars: Bars, params: dict) -> np.ndarray:
    """Buy the `top` symbols with the best `lookback`-row return, skipping the last `skip` rows."""
    score = _lookback_return(bars.closes, int(params["lookback"]), int(params.get("skip", 0)))
    return _pick(score, bars.opens, int(params["top"]), largest=True)


def reversal(bars: Bars, params: dict) -> np.ndarray:
    """Buy the `bottom` symbols with the worst `lookback`-row return."""
    score = _lookback_return(bars.closes, int(params["lookback"]), 0)
    return _pick(score, bars.opens, int(params["bottom"]), largest=False)


def always(bars: Bars, params: dict) -> np.ndarray:
    """Hold everything with an open: the buy-and-hold reference."""
    return np.isfinite(bars.opens)


REGISTRY: dict[str, SignalFn] = {"momentum": momentum, "reversal": reversal, "always": always}
