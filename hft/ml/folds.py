"""Yearly walk-forward folds for sleeve training.

Each fold validates on one calendar year and trains on every earlier year, except the
last `embargo` rows before the validation year starts. The embargo is counted in rows
(not calendar days) so forward-looking labels that straddle the year boundary cannot
leak validation information into training. Only development years (before 2023) are
allowed: the holdout and test years stay unread.
"""

from dataclasses import dataclass

import numpy as np

HOLDOUT_START = "2023-01-01"


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold: boolean row masks for training and validation."""

    year: int
    train: np.ndarray
    validate: np.ndarray


def yearly_folds(
    dates: np.ndarray, *, first: int = 2019, last: int = 2022, embargo: int = 21
) -> list[Fold]:
    """Build one fold per year in `first..last` over rows with ISO `dates` ('YYYY-MM-DD').

    Rows must be in non-decreasing date order. Raises ValueError if they are not, if any
    date is on or after 2023-01-01, or if `embargo` is negative.
    """
    if embargo < 0:
        raise ValueError("embargo must be non-negative")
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
