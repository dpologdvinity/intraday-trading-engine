"""Minute inputs, round-trip costs, net targets and causal windows for the sequence sleeve.

Pre-registered in `docs/specs/2026-12-25-minute-sequence-sleeve-design.md`. A decision at
minute `m` (grid 4, 9, 14, ... every `DECISION_STEP` minutes) is known at the end of
minute `m`; the long position enters at the open of minute `m + 1` and leaves at the open
of minute `m + 1 + H`. The target is that log return in bp minus one round-trip cost for
the session. Only development years are loaded; holdout and reserved sessions are refused.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..training import reserved_final_sessions
from .download import load_calendar
from .features import MINUTES, minute_store
from .fills import SLIPPAGE_BPS, half_spread_bps
from .folds import HOLDOUT_START
from .prices import minute_factor_fallbacks, minute_session_factors
from .sleeve_search import universe_half_spreads

DECISION_STEP = 5  # minutes between decisions (matches rl_env.STEP_MINUTES)
FIRST_DECISION = 4  # first decision minute (matches rl_env.FIRST_DECISION)
LOOKBACK = 120  # minutes of channel history fed to the model
TRAIN_SAMPLES_PER_SESSION = 20
MAX_TRADES_PER_SESSION = 2
EXIT_BUFFER = 5  # the position must be flat five minutes before the close


@dataclass(frozen=True)
class SymbolMinutes:
    """One symbol's development sessions on the minute grid.

    `open` is NaN where no bar printed; `channels` are the causal per-minute features
    (NaN possible); `last_minute` is the last minute a position may be held;
    `rt_cost_bp` is the round-trip cost in bp, one value per session;
    `factor_fallbacks` counts traded sessions without a `1DayRaw` factor (their cost uses
    an earlier session's factor or the minute price).
    """

    symbol: str
    dates: np.ndarray  # (n,) 'YYYY-MM-DD'
    open: np.ndarray  # (n, 390) float32
    channels: np.ndarray  # (n, 390, 5) float32
    last_minute: np.ndarray  # (n,) int
    rt_cost_bp: np.ndarray  # (n,) float32
    factor_fallbacks: int = 0


def load_symbol_minutes(root, symbol: str, *, last_year: int = 2022) -> SymbolMinutes:
    """Load `symbol`'s minute sessions through `last_year` and price their round trips.

    Year files after `last_year` are never opened. Raises ValueError if any loaded session
    is in the holdout (>= `HOLDOUT_START`) or is a reserved final-test session of `symbol`.
    The round-trip cost of a session is `2 * (half_spread_bps(estimate, p) + SLIPPAGE_BPS)`
    where `p` is the session's first real open times the session's traded-basis factor
    (`minute_session_factors`), a single reference price per session.
    """
    root = Path(root)
    if f"{last_year + 1}-01-01" > HOLDOUT_START:
        raise ValueError(f"{symbol}: last_year {last_year} reaches the holdout {HOLDOUT_START}")
    sessions = [w for w in load_calendar(root) if int(w.session_id[:4]) <= last_year]
    minute = minute_store(root, [symbol], sessions, until_year=last_year)[symbol]
    dates = np.asarray(minute.dates).astype("datetime64[D]").astype("U10")
    if len(dates) and max(dates.tolist()) >= HOLDOUT_START:
        raise ValueError(f"{symbol}: sessions on or after the holdout start {HOLDOUT_START}")
    reserved = {day for name, day in reserved_final_sessions() if name == symbol}
    if reserved & set(dates.tolist()):
        raise ValueError(f"{symbol}: reserved final-test sessions in the loaded range")
    factors = minute_session_factors(root, symbol, minute, until_year=last_year, log=None)
    fallbacks = minute_factor_fallbacks(root, symbol, minute, until_year=last_year)
    finite = np.isfinite(minute.open)
    first = np.where(
        finite.any(axis=1), minute.open[np.arange(len(dates)), finite.argmax(axis=1)], np.nan
    )
    estimate = float(universe_half_spreads([symbol])[0])
    reference = first.astype(float) * factors
    cost = np.array(
        [
            2 * (half_spread_bps(estimate, p) + SLIPPAGE_BPS)
            if np.isfinite(p) and p > 0
            else np.nan
            for p in reference
        ],
        dtype=np.float32,
    )
    return SymbolMinutes(
        symbol,
        dates,
        minute.open.astype(np.float32),
        minute.channels.astype(np.float32),
        np.asarray(minute.last_minute, dtype=np.int64),
        cost,
        fallbacks,
    )


def decision_minutes(last_minute: int, horizon: int) -> np.ndarray:
    """Decision minutes 4, 9, 14, ... that are at most `last_minute - horizon - 5`."""
    limit = last_minute - horizon - EXIT_BUFFER
    return np.arange(FIRST_DECISION, limit + 1, DECISION_STEP, dtype=np.int64)


def _targets(sm: SymbolMinutes, rows: np.ndarray, minutes: np.ndarray, horizon: int):
    """Vectorised net targets in bp (NaN where an open is missing or the exit is too late)."""
    rows, minutes = np.asarray(rows, np.int64), np.asarray(minutes, np.int64)
    entry, leave = minutes + 1, minutes + 1 + horizon
    ok = leave <= sm.last_minute[rows]
    a = sm.open[rows, np.clip(entry, 0, MINUTES - 1)].astype(np.float64)
    b = sm.open[rows, np.clip(leave, 0, MINUTES - 1)].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        gross = 1e4 * np.log(b / a)
    return np.where(ok & np.isfinite(gross), gross - sm.rt_cost_bp[rows], np.nan)


def net_target(sm: SymbolMinutes, row: int, minute: int, horizon: int) -> float:
    """bp log return from the open of `minute + 1` to the open `horizon` minutes later,
    minus the session's round-trip cost; NaN when either open is missing or the exit is
    after `last_minute`."""
    return float(_targets(sm, np.array([row]), np.array([minute]), horizon)[0])


def gather_windows(
    channels: np.ndarray, rows: np.ndarray, minutes: np.ndarray, lookback: int = LOOKBACK
) -> np.ndarray:
    """`(len(rows), lookback, C)` windows over minutes `m - lookback + 1 .. m` of one session.

    Positions before minute 0 are zeros (the previous session is never used) and NaN
    channel values become 0.
    """
    rows, minutes = np.asarray(rows, np.int64), np.asarray(minutes, np.int64)
    index = minutes[:, None] + np.arange(-lookback + 1, 1)[None, :]
    inside = index >= 0
    window = channels[rows[:, None], np.clip(index, 0, None)]
    window = np.where(inside[..., None], window, 0.0)
    return np.nan_to_num(window, nan=0.0).astype(np.float32)


def sample_training_points(
    sm: SymbolMinutes, rows, horizon: int, per_session: int, rng: np.random.Generator
):
    """Up to `per_session` random decision minutes per row, with NaN targets dropped.

    Returns `(rows, minutes, y)` as aligned arrays.
    """
    out_rows, out_minutes, out_y = [], [], []
    for row in np.asarray(rows, np.int64):
        grid = decision_minutes(int(sm.last_minute[row]), horizon)
        y = _targets(sm, np.full(len(grid), row), grid, horizon)
        good = np.flatnonzero(np.isfinite(y))
        if len(good) > per_session:
            good = rng.choice(good, per_session, replace=False)
        out_rows.append(np.full(len(good), row, np.int64))
        out_minutes.append(grid[good])
        out_y.append(y[good])
    if not out_rows:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0)
    return np.concatenate(out_rows), np.concatenate(out_minutes), np.concatenate(out_y)


def session_rows(dates: np.ndarray, first_year: int, last_year: int) -> np.ndarray:
    """Row indices of sessions whose year is within `first_year..last_year`."""
    years = np.array([int(str(d)[:4]) for d in dates])
    return np.flatnonzero((years >= first_year) & (years <= last_year))
