"""Tests for the family F value ratios (synthetic companyfacts and prices)."""

import math

import numpy as np

from hft.ml.fundamentals import GOOD_HIGH, FiscalYear
from hft.ml.fundamentals_rank import composite_percentile, factor_percentile
from hft.ml.value_ratios import value_matrices, value_table


def _row(end, val, filed, accn, start=None, form="10-K"):
    row = {"end": end, "val": val, "accn": accn, "form": form, "filed": filed}
    if start:
        row["start"] = start
    return row


def _payload(gaap, dei=None):
    facts = {"us-gaap": {k: {"units": {u: rows}} for k, (u, rows) in gaap.items()}}
    if dei:
        facts["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {"shares": dei}}}
    return {"facts": facts}


def _base(accn="a"):
    s, e, f = "2020-01-01", "2020-12-31", "2021-02-10"
    return {
        "Assets": ("USD", [_row(e, 9, f, accn)]),
        "NetIncomeLoss": ("USD", [_row(e, 5, f, accn, s)]),
        "NetCashProvidedByUsedInOperatingActivities": ("USD", [_row(e, 8, f, accn, s)]),
    }


def test_aliases_resolved_per_filing_and_cover_shares():
    gaap = _base()
    gaap["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"] = (
        "USD",
        [_row("2020-12-31", 40, "2021-02-10", "a")],
    )
    gaap["PaymentsToAcquirePropertyPlantAndEquipment"] = (
        "USD",
        [_row("2020-12-31", 3, "2021-02-10", "a", "2020-01-01")],
    )
    dei = [_row("2021-02-01", 100, "2021-02-10", "a"), _row("2021-02-01", 90, "2021-02-10", "z")]
    (year,) = value_table(_payload(gaap, dei))
    assert year.end == "2020-12-31"  # the cover date must not move the fiscal end
    assert year.values["equity"] == 40 and year.values["capex"] == 3
    assert year.values["shares"] == 100
    # preferred equity alias wins when present in the same filing
    gaap["StockholdersEquity"] = ("USD", [_row("2020-12-31", 35, "2021-02-10", "a")])
    assert value_table(_payload(gaap, dei))[0].values["equity"] == 35


def test_shares_fallback_and_missing_are_nan_not_imputed():
    gaap = _base()
    gaap["CommonStockSharesOutstanding"] = ("shares", [_row("2020-12-31", 77, "2021-02-10", "a")])
    assert value_table(_payload(gaap))[0].values["shares"] == 77
    gaap2 = _base()
    year = value_table(_payload(gaap2))[0]
    assert math.isnan(year.values["shares"]) and math.isnan(year.values["capex"])


def _years(shares=10.0):
    values = {"net_income": 50.0, "cfo": 80.0, "equity": 400.0, "capex": 30.0, "shares": shares}
    return {"X": [FiscalYear("2020-12-31", "2021-01-04", "a", values, math.nan)]}


def test_denominator_uses_previous_close_no_lookahead():
    dates = np.array(["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07", "2021-01-08"])
    close = np.array([[10.0], [10.0], [10.0], [20.0], [40.0]])
    m = value_matrices(_years(), ("X",), dates, close, close)
    # usable index 2 (second session after filing); value at d uses close[d-1]
    assert np.isnan(m["btm"][:2]).all()
    assert m["btm"][2, 0] == 400 / (10 * 10.0)
    assert m["btm"][3, 0] == 400 / (10 * 10.0)  # close[3]=20 must not leak into row 3
    assert m["btm"][4, 0] == 400 / (10 * 20.0)
    assert m["ep"][2, 0] == 50 / 100 and m["fcfp"][2, 0] == 50 / 100


def test_split_consistent_and_invalid_shares_nan():
    dates = np.array(["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07"])
    raw = np.array([[10.0], [10.0], [10.0], [5.0]])  # 2:1 split on the last row
    adj = np.array([[5.0], [5.0], [5.0], [5.0]])
    m = value_matrices(_years(), ("X",), dates, raw, adj)
    assert m["btm"][3, 0] == 400 / (10 * 10.0)
    assert np.isnan(value_matrices(_years(0.0), ("X",), dates, raw, adj)["btm"]).all()


def test_composite_needs_two_factors_and_good_high():
    assert all(GOOD_HIGH[k] for k in ("btm", "ep", "fcfp", "value_composite"))
    rng = np.random.default_rng(0)
    a, b, c = (rng.random((3, 8)) for _ in range(3))
    b[:, 0] = np.nan
    c[:, 0] = np.nan
    pa, pb, pc = (factor_percentile(x, "btm") for x in (a, b, c))
    comp = composite_percentile({"btm": pa, "ep": pb, "fcfp": pc}, minimum=2)
    assert np.isnan(comp[:, 0]).all() and np.isfinite(comp[:, 1:]).all()
