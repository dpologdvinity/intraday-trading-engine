"""Tests for annual 10-K facts and the fiscal-year table (no network, no market data)."""

import math

from hft.ml.fundamentals import annual_facts, extraction_counts, fiscal_table


def _row(end, val, filed, accn, start=None, form="10-K"):
    row = {"end": end, "val": val, "accn": accn, "form": form, "filed": filed}
    if start:
        row["start"] = start
    return row


def _payload(**concepts):
    return {"facts": {"us-gaap": {k: {"units": {"USD": rows}} for k, rows in concepts.items()}}}


def _facts(**concepts):
    return annual_facts(_payload(**concepts))


def test_annual_facts_filters_form_span_and_unit():
    rows = [
        _row("2020-12-31", 1, "2021-02-01", "a", "2020-01-01"),
        _row("2020-12-31", 2, "2021-02-01", "b", "2020-01-01", form="10-K/A"),
        _row("2020-09-30", 3, "2020-11-01", "c", "2020-07-01", form="10-Q"),
        _row("2020-06-30", 4, "2020-08-01", "d", "2020-01-01"),
    ]
    payload = _payload(Revenues=rows, Assets=[_row("2020-12-31", 9, "2021-02-01", "a")])
    payload["facts"]["us-gaap"]["Revenues"]["units"]["EUR"] = [
        _row("2020-12-31", 7, "2021-02-01", "a", "2020-01-01")
    ]
    got = annual_facts(payload)
    assert [(f.concept, f.val) for f in got] == [("revenue", 1.0), ("assets", 9.0)]


def test_alias_order_is_per_filing():
    new_tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
    got = _facts(
        Revenues=[_row("2018-12-31", 5, "2019-02-01", "b", "2018-01-01")],
        **{
            new_tag: [
                _row("2017-12-31", 4, "2018-02-01", "a", "2017-01-01"),
                _row("2018-12-31", 9, "2019-02-01", "b", "2018-01-01"),
                _row("2019-12-31", 6, "2020-02-01", "c", "2019-01-01"),
            ]
        },
    )
    table = fiscal_table(got)
    assert [y.values["revenue"] for y in table] == [4.0, 5.0, 6.0]


def test_rows_missing_filed_or_accn_are_skipped():
    rows = [
        {"start": "2019-01-01", "end": "2019-12-31", "val": 1, "form": "10-K", "filed": "x"},
        {"start": "2019-01-01", "end": "2019-12-31", "val": 1, "form": "10-K", "accn": "x"},
    ]
    assert _facts(Revenues=rows) == []


def test_prior_assets_fallback_requires_a_year_gap():
    facts = _facts(
        Assets=[
            _row("2015-12-31", 50, "2016-02-01", "a"),
            _row("2019-12-31", 60, "2020-02-01", "b"),
        ]
    )
    assert all(math.isnan(y.prior_assets) for y in fiscal_table(facts))


def test_fiscal_table_uses_the_first_10k_only():
    facts = _facts(
        Revenues=[
            _row("2019-12-31", 100, "2020-02-01", "a", "2019-01-01"),
            _row("2020-12-31", 120, "2021-02-01", "b", "2020-01-01"),
            _row("2019-12-31", 999, "2021-02-01", "b", "2019-01-01"),  # comparative
            _row("2020-12-31", 777, "2021-06-01", "c", "2020-01-01"),  # later restatement
        ]
    )
    table = fiscal_table(facts)
    assert [(y.end, y.accession, y.values["revenue"]) for y in table] == [
        ("2019-12-31", "a", 100.0),
        ("2020-12-31", "b", 120.0),
    ]
    assert math.isnan(table[0].values["cogs"])


def test_fiscal_year_change_keeps_each_end_once():
    facts = _facts(
        Revenues=[
            _row("2019-06-30", 10, "2019-09-01", "a", "2018-07-01"),
            _row("2019-12-31", 11, "2020-02-15", "b", "2019-01-01"),
        ]
    )
    assert [y.end for y in fiscal_table(facts)] == ["2019-06-30", "2019-12-31"]


def test_no_10k_means_no_fiscal_rows():
    facts = _facts(Revenues=[_row("2019-12-31", 1, "2020-02-01", "a", "2019-01-01", "10-Q")])
    assert fiscal_table(facts) == []
    assert extraction_counts({"X": []})["no_10k"] == ["X"]


def test_prior_assets_from_same_filing_then_previous_year():
    facts = _facts(
        Assets=[
            _row("2019-12-31", 50, "2020-02-01", "a"),
            _row("2020-12-31", 60, "2021-02-01", "b"),
            _row("2019-12-31", 55, "2021-02-01", "b"),  # comparative in b
            _row("2021-12-31", 70, "2022-02-01", "c"),  # no comparative
        ]
    )
    table = fiscal_table(facts)
    assert math.isnan(table[0].prior_assets)
    assert table[1].prior_assets == 55.0
    assert table[2].prior_assets == 60.0


def test_52_53_week_ends_merge_within_10_days():
    facts = _facts(
        Revenues=[
            _row("2019-12-28", 1, "2020-02-10", "a", "2018-12-30"),
            _row("2020-01-02", 2, "2020-03-10", "b", "2019-01-01"),
        ]
    )
    table = fiscal_table(facts)
    assert [(y.end, y.accession) for y in table] == [("2019-12-28", "a")]


def test_extraction_counts_threshold():
    facts = _facts(
        Revenues=[
            _row(f"{y}-12-31", 1, f"{y + 1}-02-01", f"a{y}", f"{y}-01-01")
            for y in range(2013, 2021)
        ]
    )
    counts = extraction_counts({"X": fiscal_table(facts), "Y": []})
    assert counts["counts"]["revenue"] == 1
    assert counts["counts"]["assets"] == 0
