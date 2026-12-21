"""Tests for hft.ml.folds: yearly walk-forward folds, embargo and the holdout guard."""

import numpy as np
import pytest

from hft.ml.folds import Fold, yearly_folds


def _dates(first="2016-01-01", last="2022-12-31"):
    """One ISO date string per calendar day (weekends included, which is fine for masks)."""
    return np.arange(np.datetime64(first), np.datetime64(last) + np.timedelta64(1, "D")).astype(str)


def _years(dates):
    return np.array([int(d[:4]) for d in dates])


def test_folds_cover_2019_to_2022():
    folds = yearly_folds(_dates())
    assert [f.year for f in folds] == [2019, 2020, 2021, 2022]
    assert all(isinstance(f, Fold) for f in folds)
    assert all(f.train.dtype == bool and f.validate.dtype == bool for f in folds)


def test_train_mask_excludes_embargo_and_future():
    dates = _dates()
    years = _years(dates)
    for fold in yearly_folds(dates, embargo=21):
        first_val = int(np.flatnonzero(fold.validate)[0])
        assert not fold.train[first_val - 21 : first_val].any()  # embargo rows are out
        assert fold.train[first_val - 22]  # and only those rows
        assert not fold.train[years >= fold.year].any()  # nothing from the fold year on
        assert fold.train[years < fold.year].sum() == (years < fold.year).sum() - 21
        assert not (fold.train & fold.validate).any()


def test_embargo_counts_rows_not_days():
    dates = np.repeat(_dates(), 3)  # three rows per date, like a panel
    fold = yearly_folds(dates, embargo=21)[0]
    first_val = int(np.flatnonzero(fold.validate)[0])
    assert not fold.train[first_val - 21 : first_val].any()
    assert fold.train[first_val - 22]


def test_validate_mask_is_exactly_the_fold_year():
    dates = _dates()
    years = _years(dates)
    for fold in yearly_folds(dates):
        assert np.array_equal(fold.validate, years == fold.year)


def test_folds_refuse_holdout_dates():
    with pytest.raises(ValueError, match="2023"):
        yearly_folds(_dates(last="2023-01-01"))


def test_unsorted_dates_raise():
    dates = _dates("2018-01-01", "2020-12-31")
    with pytest.raises(ValueError, match="date order"):
        yearly_folds(dates[::-1])
