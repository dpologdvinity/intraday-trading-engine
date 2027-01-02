"""Yearly walk-forward folds for sleeve training.

Each fold validates on one calendar year and trains on every earlier year, except the
last `embargo` rows before the validation year starts. The embargo is counted in rows
(not calendar days) so forward-looking labels that straddle the year boundary cannot
leak validation information into training. Only development years (before 2023) are
allowed: the holdout and test years stay unread.

Evaluation conventions v2 (families pre-registered from 2027-01-03; see
docs/research/loop-playbook.md) use the session-based helpers below instead:

- `check_embargo(embargo_sessions, label_horizon)`: the embargo must be a non-negative
  integer number of sessions and, when a label horizon is given, at least that horizon
  (a 21-session embargo under a 63-session label lets training labels read prices inside
  the validation year);
- `purged_split(entry, start, end, label_horizon=h, embargo_sessions=e)`: rows are
  identified by their ENTRY SESSION index (a bar-row number, not a panel-row number), so a
  stock-day panel with hundreds of rows per session is purged by sessions. Test rows
  enter inside `[start, end]`. A training row before the block needs its exit
  `entry + h < start` (purge) and `entry + e < start` (embargo). With `train_after`, rows
  after the block also train when `entry > end + e` (embargo after the block, so no
  training row starts within reach of the test labels);
- `purged_yearly_splits` applies `purged_split` to calendar years, taking each block's
  bounds from the full session calendar (so sparse month-start panels are embargoed from
  the year's last session, not from their last row);
- `session_index(dates)` maps row dates of a panel that has rows on every session to
  entry-session indices and the session calendar.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

HOLDOUT_START = "2023-01-01"
EMBARGO_SESSIONS = 21  # the default every recorded family used


def check_embargo(embargo_sessions: int, label_horizon: int | None = None) -> int:
    """`embargo_sessions` after validation: a non-negative int, and at least
    `label_horizon` sessions when a horizon is given. Raises ValueError otherwise."""
    if (
        isinstance(embargo_sessions, bool)
        or not isinstance(embargo_sessions, int | np.integer)
        or embargo_sessions < 0
    ):
        raise ValueError(f"embargo must be a non-negative integer, not {embargo_sessions!r}")
    if label_horizon is not None:
        if isinstance(label_horizon, bool) or int(label_horizon) != label_horizon:
            raise ValueError(f"label horizon must be an integer, not {label_horizon!r}")
        if label_horizon < 0:
            raise ValueError("label horizon must be non-negative")
        if embargo_sessions < label_horizon:
            raise ValueError(
                f"embargo of {embargo_sessions} sessions is shorter than the label horizon "
                f"of {label_horizon} sessions; training labels would read test prices"
            )
    return int(embargo_sessions)


def purged_split(
    entry: np.ndarray,
    start: int,
    end: int,
    *,
    label_horizon: int,
    embargo_sessions: int = EMBARGO_SESSIONS,
    train_after: bool = False,
    eligible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """`(train index, test index)` for the test block of sessions `start..end` (inclusive).

    `entry[i]` is row i's entry-session index; its label exits at `entry[i] +
    label_horizon`. Test rows: `start <= entry <= end`. Training rows (also `eligible`,
    when given; test rows are never filtered): before the block with `entry +
    label_horizon < start` and `entry + embargo_sessions < start`; after it, only with
    `train_after`, with `entry > end + embargo_sessions`. Raises ValueError when the
    embargo is shorter than the label horizon or the block is empty.
    """
    check_embargo(embargo_sessions, label_horizon)
    if end < start:
        raise ValueError(f"test block {start}..{end} is empty")
    entry = np.asarray(entry)
    test = (entry >= start) & (entry <= end)
    before = (entry + label_horizon < start) & (entry + embargo_sessions < start)
    train = before | ((entry > end + embargo_sessions) if train_after else False)
    if eligible is not None:
        train &= np.asarray(eligible, bool)
    return np.flatnonzero(train), np.flatnonzero(test)


def purged_yearly_splits(
    entry: np.ndarray,
    calendar: Sequence[str],
    years: Sequence[int],
    *,
    label_horizon: int,
    embargo_sessions: int = EMBARGO_SESSIONS,
    train_after: bool = False,
    eligible: np.ndarray | None = None,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """`(year, train index, test index)` per test year, via `purged_split`.

    `calendar` is the ISO date of every session ('YYYY-MM-DD'); `entry` indexes into it.
    Each year's block runs from its first to its last calendar session. Raises
    ValueError when an entry index is outside the calendar, when a row enters or its
    label exits (`entry + label_horizon`, clipped to the calendar's last session) on or
    after 2023-01-01 (reserved holdout), when a year has no session in the calendar, or
    as `purged_split` does.
    """
    calendar = np.asarray(calendar).astype("U10")
    entry = np.asarray(entry)
    if entry.size:
        if not np.issubdtype(entry.dtype, np.integer):
            raise ValueError("entry must hold integer session indices")
        if entry.min() < 0 or entry.max() >= len(calendar):
            raise ValueError("entry session indices must lie inside the calendar")
        # The label's exit session (clipped to the calendar) must also be development data.
        exits = np.minimum(entry + label_horizon, len(calendar) - 1)
        if (calendar[entry] >= HOLDOUT_START).any() or (calendar[exits] >= HOLDOUT_START).any():
            raise ValueError(
                f"rows entering, or with labels exiting, on or after {HOLDOUT_START} read "
                "reserved holdout data; folds are development-only"
            )
    session_years = np.array([int(d[:4]) for d in calendar], dtype=int)
    out = []
    for year in years:
        block = np.flatnonzero(session_years == year)
        if not block.size:
            raise ValueError(f"no session of {year} in the calendar")
        train, test = purged_split(
            entry,
            int(block[0]),
            int(block[-1]),
            label_horizon=label_horizon,
            embargo_sessions=embargo_sessions,
            train_after=train_after,
            eligible=eligible,
        )
        out.append((int(year), train, test))
    return out


def session_index(dates: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """`(entry, calendar)` for rows dated `dates` in non-decreasing order.

    `calendar` is the sorted unique dates; `entry[i]` is row i's position in it. Use it
    only for panels with rows on every session (a stock-day panel); for sparse panels
    pass the bar calendar and bar-row indices to `purged_yearly_splits` directly.
    """
    dates = np.asarray(dates).astype("U10")
    if dates.size > 1 and (dates[1:] < dates[:-1]).any():
        raise ValueError("dates must be in non-decreasing date order")
    calendar, entry = np.unique(dates, return_inverse=True)
    return entry, calendar


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold: boolean row masks for training and validation."""

    year: int
    train: np.ndarray
    validate: np.ndarray


def yearly_folds(
    dates: np.ndarray,
    *,
    first: int = 2019,
    last: int = 2022,
    embargo: int = 21,
    label_horizon: int | None = None,
) -> list[Fold]:
    """Build one fold per year in `first..last` over rows with ISO `dates` ('YYYY-MM-DD').

    Rows must be in non-decreasing date order. Raises ValueError if they are not, if any
    date is on or after 2023-01-01, if `embargo` is negative, or if `label_horizon` is
    given and exceeds `embargo`. The embargo counts rows; with several rows per session
    use `purged_yearly_splits`.
    """
    if embargo < 0:
        raise ValueError("embargo must be non-negative")
    if label_horizon is not None:
        check_embargo(embargo, label_horizon)
    dates = np.asarray(dates).astype(str)
    if dates.size > 1 and (dates[1:] < dates[:-1]).any():
        raise ValueError("dates must be in non-decreasing date order")
    if dates.size and (dates >= HOLDOUT_START).any():
        raise ValueError(
            f"dates on or after {HOLDOUT_START} are reserved holdout data; "
            "folds are development-only"
        )
    years = np.array([int(d[:4]) for d in dates], dtype=int)
    folds: list[Fold] = []
    for year in range(first, last + 1):
        validate = years == year
        train = years < year
        if validate.any() and embargo:
            start = int(np.flatnonzero(validate)[0])
            train[max(start - embargo, 0) : start] = False
        folds.append(Fold(year=year, train=train, validate=validate))
    return folds
