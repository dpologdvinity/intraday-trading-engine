"""Tests for annual 10-K facts and the fiscal-year table (no network, no market data)."""

import math

import numpy as np

from hft.ml.fundamentals import (
    FiscalYear,
    annual_facts,
    extraction_counts,
    factor_matrix,
    factor_values,
    fiscal_table,
    usable_index,
)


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


NAN = float("nan")


def _year(end="2020-12-31", filed="2021-02-12", prior=100.0, **values):
    base = dict.fromkeys(("revenue", "cogs", "gross_profit", "assets", "net_income", "cfo"), NAN)
    base.update(values)
    return FiscalYear(end, filed, "acc-" + end, base, prior)


def test_factor_values_formulas_and_nan_rules():
    full = _year(revenue=500.0, cogs=300.0, assets=200.0, net_income=20.0, cfo=30.0, prior=100.0)
    got = factor_values(full)
    assert got["gp_a"] == 1.0
    assert got["roa"] == 0.1
    assert got["accruals"] == -0.05
    assert got["asset_growth"] == 1.0
    fallback = _year(gross_profit=80.0, assets=200.0)
    assert factor_values(fallback)["gp_a"] == 0.4
    assert math.isnan(factor_values(_year(revenue=5.0, assets=10.0))["gp_a"])
    bad = factor_values(_year(revenue=5.0, cogs=1.0, assets=0.0, net_income=1.0, cfo=1.0))
    assert all(math.isnan(v) for v in bad.values())
    no_cfo = factor_values(_year(assets=200.0, net_income=20.0))
    assert math.isnan(no_cfo["accruals"]) and no_cfo["roa"] == 0.1
    assert math.isnan(factor_values(_year(assets=200.0, prior=0.0))["asset_growth"])
    assert math.isnan(factor_values(_year(assets=200.0, prior=NAN))["asset_growth"])


def test_usable_from_second_session_after_filing_over_a_weekend():
    # Fri 2021-02-12 filing: next sessions Mon 15th (first after), Tue 16th (usable).
    dates = np.array(["2021-02-11", "2021-02-12", "2021-02-15", "2021-02-16", "2021-02-17"])
    assert usable_index("2021-02-12", dates) == 3
    assert usable_index("2021-02-13", dates) == 3  # Saturday filing: Mon is the first session
    assert usable_index("2021-02-16", dates) is None  # second session lies past the data
    assert usable_index("2021-03-01", dates) is None


def test_factor_matrix_switches_all_at_once_and_holds_previous():
    dates = np.array(["2021-02-10", "2021-02-11", "2021-02-12", "2021-02-15", "2021-02-16"])
    old = _year("2019-12-31", "2020-02-10", revenue=10.0, cogs=0.0, assets=100.0, net_income=5.0)
    new = _year("2020-12-31", "2021-02-11", revenue=30.0, cogs=0.0, assets=100.0, net_income=9.0)
    tables = {"AAA": [old, new]}
    gp = factor_matrix(tables, ("AAA",), dates, "gp_a")
    roa = factor_matrix(tables, ("AAA",), dates, "roa")
    assert gp.shape == (5, 1)
    # new filed Thu 11th: first session after is Fri 12th, usable Mon 15th (index 3).
    # old filed long before: usable from the second session (index 1); index 0 has no value.
    assert np.isnan(gp[0, 0]) and list(gp[1:, 0]) == [0.1, 0.1, 0.3, 0.3]
    assert np.isnan(roa[0, 0]) and list(roa[1:, 0]) == [0.05, 0.05, 0.09, 0.09]


def test_late_filed_older_year_never_overrides_a_newer_one():
    dates = np.array(["2021-02-10", "2021-02-11", "2021-02-12", "2021-02-15", "2021-02-16"])
    new = _year("2020-12-31", "2021-02-01", assets=100.0, net_income=9.0)
    old = _year("2019-12-31", "2021-02-11", assets=100.0, net_income=5.0)  # filed late
    roa = factor_matrix({"AAA": [old, new]}, ("AAA",), dates, "roa")[:, 0]
    assert np.isnan(roa[0]) and list(roa[1:]) == [0.09, 0.09, 0.09, 0.09]


def test_newer_year_with_nan_value_replaces_the_older_finite_value():
    dates = np.array(["2021-02-10", "2021-02-11", "2021-02-12", "2021-02-15", "2021-02-16"])
    old = _year("2019-12-31", "2020-02-10", assets=100.0, net_income=5.0)
    new = _year("2020-12-31", "2021-02-11", assets=100.0)  # net_income missing -> roa NaN
    roa = factor_matrix({"AAA": [old, new]}, ("AAA",), dates, "roa")[:, 0]
    assert list(roa[1:3]) == [0.05, 0.05]
    assert np.isnan(roa[3:]).all()


def test_stale_newer_year_does_not_fall_back_to_the_older_one():
    dates = np.array(["2021-02-10", "2021-02-11", "2022-08-01", "2022-08-02"])
    old = _year("2019-12-31", "2020-02-10", assets=100.0, net_income=5.0)
    new = _year("2020-12-31", "2021-02-01", assets=100.0, net_income=9.0)
    roa = factor_matrix({"AAA": [old, new]}, ("AAA",), dates, "roa")[:, 0]
    assert roa[1] == 0.09 and np.isnan(roa[2:]).all()  # 2022-08-01 is 578 days past the end


def test_stale_values_drop_out():
    dates = np.array(["2021-02-02", "2021-06-30", "2022-06-30", "2022-07-01", "2022-07-02"])
    year = _year("2020-12-31", "2021-02-01", assets=100.0, net_income=10.0)
    roa = factor_matrix({"AAA": [year]}, ("AAA",), dates, "roa")[:, 0]
    # 2020-12-31 -> 2022-07-01 is 547 days and 2022-07-02 is 548 (kept); 549 is stale.
    assert list(roa[1:]) == [0.1, 0.1, 0.1, 0.1]
    short = factor_matrix({"AAA": [year]}, ("AAA",), dates, "roa", max_age_days=365)[:, 0]
    assert short[1] == 0.1 and np.isnan(short[2:]).all()
    far = np.array(["2022-07-03", "2022-07-04"])
    assert np.isnan(factor_matrix({"AAA": [year]}, ("AAA",), far, "roa")).all()


def test_symbol_without_table_is_all_nan():
    dates = np.array(["2021-02-10", "2021-02-11"])
    out = factor_matrix({}, ("ZZZ",), dates, "roa")
    assert out.shape == (2, 1) and np.isnan(out).all()
