"""Purged and embargoed walk-forward splits (evaluation conventions v2).

`hft.ml.folds.purged_split` / `purged_yearly_splits` count sessions, not rows, so a
stock-day panel with many rows per session is purged correctly. The properties checked:
no pre-block training row's exit (entry + label horizon) falls inside or after the test
block, the embargo holds on both sides of the block, and an embargo shorter than the
label horizon is refused. The existing fold helpers keep their defaults and only gain
an optional `label_horizon` check.
"""

import numpy as np
import pytest

from hft.ml.folds import (
    EMBARGO_SESSIONS,
    check_embargo,
    purged_split,
    purged_yearly_splits,
    session_index,
    yearly_folds,
)
from hft.ml.hold21 import fold_rows


def _calendar(first="2016-01-01", last="2022-12-31"):
    """Weekday ISO dates standing in for sessions."""
    days = np.arange(np.datetime64(first), np.datetime64(last) + np.timedelta64(1, "D"))
    return days[np.is_busday(days)].astype(str)


def _panel(calendar, names=5):
    """A stock-day panel: `names` rows on every session, in session order."""
    entry = np.repeat(np.arange(len(calendar)), names)
    return entry


def test_default_embargo_is_21_sessions():
    assert EMBARGO_SESSIONS == 21


@pytest.mark.parametrize(
    ("embargo", "horizon", "ok"),
    [(21, None, True), (21, 21, True), (63, 63, True), (70, 63, True), (21, 63, False)],
)
def test_check_embargo(embargo, horizon, ok):
    if ok:
        assert check_embargo(embargo, horizon) == embargo
    else:
        with pytest.raises(ValueError, match="label horizon"):
            check_embargo(embargo, horizon)


@pytest.mark.parametrize("bad", [-1, 2.5, True])
def test_check_embargo_rejects_non_integers_and_negatives(bad):
    with pytest.raises(ValueError):
        check_embargo(bad)


@pytest.mark.parametrize("horizon", [1, 21, 63])
@pytest.mark.parametrize("train_after", [False, True])
def test_no_training_label_reaches_the_test_block(horizon, train_after):
    calendar = _calendar()
    entry = _panel(calendar)
    for year, train, test in purged_yearly_splits(
        entry,
        calendar,
        (2019, 2020, 2021),
        label_horizon=horizon,
        embargo_sessions=max(horizon, 21),
        train_after=train_after,
    ):
        start, end = entry[test].min(), entry[test].max()
        assert {calendar[s][:4] for s in entry[test]} == {str(year)}
        before = train[entry[train] < start]
        after = train[entry[train] > end]
        assert len(before) + len(after) == len(train)  # nothing inside the block
        # Pre-block rows: the exit is strictly before the first test session.
        assert (entry[before] + horizon < start).all()
        # Embargo before the block.
        assert (entry[before] + max(horizon, 21) < start).all()
        if train_after:
            # Embargo after the block: no training entry within the test labels' reach.
            assert len(after) and (entry[after] > end + max(horizon, 21)).all()
        else:
            assert not len(after)


def test_embargo_is_exact_on_both_sides():
    entry = np.arange(100)
    train, test = purged_split(
        entry, 40, 59, label_horizon=5, embargo_sessions=10, train_after=True
    )
    assert entry[test].tolist() == list(range(40, 60))
    # Before: entries 0..29 (29 + 10 < 40); after: entries 70..99 (70 > 59 + 10).
    assert entry[train].tolist() == list(range(30)) + list(range(70, 100))


def test_eligible_rows_filter_training_only():
    entry = np.arange(100)
    eligible = entry % 2 == 0
    train, test = purged_split(entry, 40, 59, label_horizon=5, eligible=eligible)
    assert eligible[train].all()
    assert len(test) == 20  # test rows are never filtered


def test_purged_split_refuses_a_short_embargo():
    with pytest.raises(ValueError, match="label horizon"):
        purged_split(np.arange(100), 40, 59, label_horizon=63)  # default embargo 21


def test_purged_split_rejects_a_bad_block():
    with pytest.raises(ValueError, match="test block"):
        purged_split(np.arange(10), 5, 4, label_horizon=1)


def test_yearly_splits_refuse_holdout_years_and_missing_years():
    calendar = _calendar(last="2023-03-31")
    entry = _panel(calendar)
    with pytest.raises(ValueError, match="reserved"):
        purged_yearly_splits(entry, calendar, (2022,), label_horizon=21)
    # A label exiting into 2023 reads the holdout even when the row enters in 2022.
    late = int(np.flatnonzero(np.char.startswith(calendar, "2022-12"))[-1])
    with pytest.raises(ValueError, match="reserved"):
        purged_yearly_splits(np.array([late]), calendar, (2021,), label_horizon=21)
    calendar = _calendar()
    for bad in (np.array([-1]), np.array([len(calendar)]), np.array([0.0])):
        with pytest.raises(ValueError, match="entry"):
            purged_yearly_splits(bad, calendar, (2019,), label_horizon=21)
    with pytest.raises(ValueError, match="2015"):
        purged_yearly_splits(_panel(calendar), calendar, (2015,), label_horizon=21)


def test_yearly_splits_use_the_calendar_block_on_sparse_panels():
    # A month-start panel: the year's block ends on the calendar's last session, so the
    # after-block embargo is counted from 31 December, not from the last panel row.
    calendar = _calendar()
    months = np.array([d[:7] for d in calendar])
    starts = np.flatnonzero(np.r_[True, months[1:] != months[:-1]])
    entry = np.repeat(starts, 3)
    ((_, train, _),) = purged_yearly_splits(
        entry, calendar, (2019,), label_horizon=21, embargo_sessions=21, train_after=True
    )
    last_2019 = int(np.flatnonzero(np.char.startswith(calendar, "2019"))[-1])
    assert (entry[train][entry[train] > last_2019] > last_2019 + 21).all()
    first_2020 = int(np.flatnonzero(np.char.startswith(calendar, "2020"))[0])
    assert first_2020 <= last_2019 + 21  # January 2020 is inside the embargo
    assert not (entry[train] == first_2020).any()


def test_session_index_maps_rows_to_sessions():
    dates = np.array(["2020-01-02", "2020-01-02", "2020-01-03", "2020-01-06", "2020-01-06"])
    entry, calendar = session_index(dates)
    assert entry.tolist() == [0, 0, 1, 2, 2]
    assert calendar.tolist() == ["2020-01-02", "2020-01-03", "2020-01-06"]
    with pytest.raises(ValueError, match="order"):
        session_index(dates[::-1])


# Existing helpers: defaults unchanged, optional label-horizon check ---------------------


def test_yearly_folds_label_horizon_check():
    dates = _calendar()
    assert [f.year for f in yearly_folds(dates, label_horizon=21)] == [2019, 2020, 2021, 2022]
    with pytest.raises(ValueError, match="label horizon"):
        yearly_folds(dates, label_horizon=63)


def test_fold_rows_label_horizon_check():
    dates = _calendar()
    assert [len(x) for x in fold_rows(dates, 2019, label_horizon=21)] == [
        len(x) for x in fold_rows(dates, 2019)
    ]
    with pytest.raises(ValueError, match="label horizon"):
        fold_rows(dates, 2019, label_horizon=63)
