"""Chain-linked sleeve return: one definition for the dashboard and the paper report."""

from decimal import Decimal

import pytest

from hft.trading.sleeve_return import chained_return, sleeve_marks


def row(session, symbol, equity, cash, capital):
    return {
        "session": session,
        "symbol": symbol,
        "equity": equity,
        "cash": cash,
        "sleeve_capital": capital,
    }


# Two books. Mark 1: capital 1000, held (equity - cash) = 600. The weight then doubles, so
# mark 2 has capital 2000. Profit moves +30 between marks 1 and 2 and -40 between 2 and 3.
MARKS = [
    row("2025-10-01", "A", "1000", "400", "1000"),
    row("2025-10-01", "B", "1000", "1000", "1000"),
    row("2025-10-02", "A", "1030", "400", "2000"),
    row("2025-10-02", "B", "1000", "1000", "2000"),
    row("2025-10-03", "A", "990", "400", "2000"),
    row("2025-10-03", "B", "1000", "1000", "2000"),
]


def test_chain_links_each_mark_on_the_capital_of_the_previous_mark():
    # (1 + 30/1000) x (1 - 40/2000) - 1: the second link uses capital 2000, not 1000.
    assert chained_return(sleeve_marks(MARKS)) == Decimal("1.03") * Decimal("0.98") - 1
    # Neither "cumulative profit over the latest capital" (-10/2000) nor the mean capital.
    assert chained_return(sleeve_marks(MARKS)) != Decimal(-10) / 2000


def test_held_value_above_capital_is_the_denominator():
    rows = [
        row("2025-10-01", "A", "1500", "0", "1000"),  # holds 1500 against capital 1000
        row("2025-10-02", "A", "1470", "0", "1000"),
    ]
    assert chained_return(sleeve_marks(rows)) == Decimal(-30) / 1500


def test_rows_without_cash_fall_back_to_capital():
    rows = [
        {"session": "s1", "symbol": "A", "equity": "1500", "sleeve_capital": "1000"},
        {"session": "s2", "symbol": "A", "equity": "1470", "sleeve_capital": "1000"},
    ]
    assert chained_return(sleeve_marks(rows)) == Decimal(-30) / 1000


@pytest.mark.parametrize("count", [0, 1])
def test_fewer_than_two_marks_is_unavailable_not_zero(count):
    assert chained_return(sleeve_marks(MARKS[: 2 * count])) is None


def test_a_link_without_capital_or_holdings_does_not_move_the_index():
    rows = [
        row("s1", "A", "1000", "1000", "0"),  # unfunded and flat: no base
        row("s2", "A", "1000", "1000", "500"),
        row("s3", "A", "1010", "1000", "500"),  # base max(500, 10) = 500
    ]
    assert chained_return(sleeve_marks(rows)) == Decimal(10) / 500
    assert chained_return(sleeve_marks(rows[:2])) is None  # only an unfunded link: unknown


def test_a_changed_set_of_books_makes_the_link_unavailable():
    rows = [row("s1", "A", "1000", "1000", "1000"), row("s2", "B", "1000", "1000", "1000")]
    assert chained_return(sleeve_marks(rows)) is None


def test_a_restart_that_repeats_a_mark_row_counts_it_once():
    rows = [MARKS[0], MARKS[0], *MARKS[1:]]
    assert chained_return(sleeve_marks(rows)) == chained_return(sleeve_marks(MARKS))


def test_portfolio_links_end_in_the_session_of_their_later_mark():
    other = [
        row("2025-10-02", "C", "500", "500", "500"),
        row("2025-10-03", "C", "505", "500", "500"),
    ]
    both = chained_return(sleeve_marks(MARKS), sleeve_marks(other))
    # Link ending 10-02: sleeve one only (+30 on 1000). Link ending 10-03: +5 -40 on 2000 + 500.
    assert both == (1 + Decimal(30) / 1000) * (1 + Decimal(-35) / 2500) - 1
    only_march = chained_return(sleeve_marks(MARKS), month="2025-11")
    assert only_march is None
    assert chained_return(sleeve_marks(MARKS), month="2025-10") == chained_return(
        sleeve_marks(MARKS)
    )
