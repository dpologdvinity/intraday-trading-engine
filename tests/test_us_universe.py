"""Universe tests on small synthetic source lists: no network, no cached data."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hft.ml import alphavantage, us_universe
from hft.ml.us_universe import WINDOW, build_universe


def trow(ticker, exchange="NYSE", start="2005-01-03", end="2026-12-31", asset="Stock", cur="USD"):
    return {
        "ticker": ticker,
        "exchange": exchange,
        "assetType": asset,
        "priceCurrency": cur,
        "startDate": start,
        "endDate": end,
    }


def mrec(ticker, name="Acme Inc", type="CS", exch="XNYS", active=True, delisted=None, **extra):
    record = {"ticker": ticker, "name": name, "active": active, "primary_exchange": exch}
    if type:
        record["type"] = type
    if delisted:
        record["delisted_utc"] = f"{delisted}T05:00:00Z"
    return {**record, **extra}


def avrow(symbol, name="Acme Inc", exchange="NYSE", asset="Stock", ipo="2001-02-01", delisting=""):
    return {
        "symbol": symbol,
        "name": name,
        "exchange": exchange,
        "assetType": asset,
        "ipoDate": ipo,
        "delistingDate": delisting,
        "status": "Delisted" if delisting else "Active",
    }


def build(tiingo_rows, massive=(), snapshots=None, delisted=()):
    return build_universe(tiingo_rows, list(massive), snapshots or {}, list(delisted))


def test_names_compare_by_identity_words_not_formatting():
    assert not us_universe.names_differ("Agilent Technologies, Inc.", "AGILENT TECHNOLOGIES INC")
    assert not us_universe.names_differ("Alcoa Corporation When Issued", "Alcoa Corp")
    assert us_universe.names_differ(
        "Monsanto Company", "Monument Circle Acquisition Corp - Class A"
    )
    assert us_universe.names_differ("Arch Coal Inc", "Albertsons Companies Inc - Class A")
    assert not us_universe.names_differ("", "Anything Corp")  # no evidence either way
    assert not us_universe.names_differ("The Inc", "Company Ltd")  # only filler words


def test_massive_spellings_of_a_tiingo_ticker():
    assert us_universe.massive_keys("AAPL") == ["AAPL"]
    assert us_universe.massive_keys("BRK-B") == ["BRK-B", "BRK.B"]
    assert us_universe.massive_keys("AAC-WS") == ["AAC-WS", "AAC.WS"]
    assert us_universe.massive_keys("ABR-P-A") == ["ABR-P-A", "ABR.P.A", "ABRpA"]
    assert us_universe.massive_keys("AHL-P-B-CL")[-1] == "AHLpB.CL"


def test_find_massive_prefers_exact_then_dotted_and_never_merges_case_twins():
    records = [
        mrec("BRK.B"),
        mrec("ABRpA", type="PFD"),
        mrec("ADSW", name="Disposal"),
        mrec("ADSw", name="Other"),
        mrec("ACPrw", type="RIGHT"),
    ]
    exact, upper = us_universe.index_massive(records)
    assert us_universe.find_massive("BRK-B", exact, upper)[0]["ticker"] == "BRK.B"
    assert us_universe.find_massive("ABR-P-A", exact, upper)[0]["type"] == "PFD"
    assert us_universe.find_massive("ADSW", exact, upper)[0]["name"] == "Disposal"
    assert us_universe.find_massive("ACPRW", exact, upper)[0]["ticker"] == "ACPrw"
    assert us_universe.find_massive("ADSX", exact, upper) == []
    # the preferred spelling is matched exactly only, so APDN is not ABR-style `A-P-DN`
    exact2, upper2 = us_universe.index_massive([mrec("APDN", name="Applied DNA")])
    assert us_universe.find_massive("A-P-DN", exact2, upper2) == []


def test_pattern_type_only_for_unambiguous_spellings():
    assert us_universe.pattern_type("ABR-P-A") == "preferred"
    assert us_universe.pattern_type("AES-P-C-CL") == "preferred"
    assert us_universe.pattern_type("BC/PA") == "preferred"
    assert us_universe.pattern_type("AAC-WS") == "warrant"
    assert us_universe.pattern_type("OXY-WS-W") == "warrant"
    assert us_universe.pattern_type("AA-W") == "when_issued"
    assert us_universe.pattern_type("AAC-U") == "unit"
    assert us_universe.pattern_type("ACP-R") == "right"
    assert us_universe.pattern_type("ATEST-A") == "test"
    assert us_universe.pattern_type("CAM-RETIRED-514") == "retired"
    assert us_universe.pattern_type("CFX 5.75") == "note"
    assert us_universe.pattern_type("BRK-B") is None  # a share class is a common stock
    assert us_universe.pattern_type("AAPL") is None
    # a five-letter U/W/R ticker is a SPAC security only when its four-letter root exists
    assert us_universe.pattern_type("ADRAU", roots={"ADRA"}) == "unit"
    assert us_universe.pattern_type("ADRAW", roots={"ADRA"}) == "warrant"
    assert us_universe.pattern_type("ADRAU", roots=set()) is None


def test_name_pattern_type_ignores_real_company_names():
    assert us_universe.name_pattern_type("eBay Inc. 6.0% Notes Due 2050") == "note"
    assert (
        us_universe.name_pattern_type("LEHMAN BROTHERS CURRENCY BASKET WTS EXP 2/13/2008")
        == "warrant"
    )
    assert us_universe.name_pattern_type("MOKO SOCIAL MEDIA LTD SPONSORED ADR") == "ADRC"
    assert us_universe.name_pattern_type("Preferred Bank") is None
    assert us_universe.name_pattern_type("Unit Corp", "Rights Energy Inc") is None


def test_candidate_filter_window_exchange_currency_and_asset_type():
    rows = [
        trow("IN"),
        trow("OLD", end="2009-12-31"),
        trow("LATE", start="2023-01-03"),
        trow("EDGE", start="2022-12-31", end="2030-01-01"),
        trow("OTC", exchange="PINK"),
        trow("FUND1", asset="ETF"),
        trow("YUAN", cur="CNY", exchange="SHE"),
        trow("BLNK", exchange=""),
    ]
    universe = build(rows)
    assert sorted(universe["symbols"]) == ["BLNK", "EDGE", "IN"]
    assert "exchange_blank" in universe["symbols"]["BLNK"]["flags"]
    assert universe["counts"]["tiingo"]["tickers_not_us_listed"] == 1  # OTC only
    assert universe["window"] == list(WINDOW)


def test_otc_labelled_name_is_rescued_only_by_dated_us_listing_evidence():
    rows = [
        trow("AVX", exchange="PINK"),
        trow("MSD", exchange="PINK"),
        trow("MSA", exchange="PINK"),
    ]
    snapshots = {"2012-12-31": [avrow("AVX", exchange="NASDAQ")]}
    massive = [
        mrec("MSD", exch="XNAS", active=False, delisted="2015-06-01"),
        mrec("MSA", exch="XNAS", active=True),  # no listing date: could be a later listing
    ]
    symbols = build(rows, massive, snapshots)["symbols"]
    assert sorted(symbols) == ["AVX", "MSD"]
    assert symbols["AVX"]["listing_evidence"] == ["alphavantage"]
    assert symbols["AVX"]["exchange"] == "NASDAQ"  # the US listing, not Tiingo's OTC label
    assert "listing_via_reference_sources" in symbols["AVX"]["flags"]
    assert symbols["MSD"]["listing_evidence"] == ["massive"]


def test_type_comes_from_massive_then_spelling_then_av_etf_then_name_else_unknown():
    rows = [
        trow(t) for t in ("CSX", "PFDX", "AA-WS", "ETFX", "NOTE", "WHO", "UNTY", "MIXD", "CLSH")
    ]
    records = [
        mrec("CSX", type="CS"),
        mrec("PFDX", type="PFD"),
        mrec("UNTY", type=None),  # a Massive record without a type says nothing
        mrec("MIXD", type="CS"),
        mrec("MIXD", type="UNIT"),
    ]
    snapshots = {
        "2015-12-31": [
            avrow("ETFX", asset="ETF"),
            avrow("NOTE", name="Foo Inc 6.5% Notes Due 2030"),
        ]
    }
    symbols = build(rows, records, snapshots)["symbols"]
    assert symbols["CSX"]["type"] == "CS" and symbols["CSX"]["type_source"] == "massive"
    assert symbols["PFDX"]["type"] == "PFD" and not symbols["PFDX"]["in_panel"]
    assert symbols["PFDX"]["excluded"] == "type:PFD"
    assert (
        symbols["AA-WS"]["type"] == "warrant"
        and symbols["AA-WS"]["type_source"] == "ticker_pattern"
    )
    assert symbols["ETFX"]["type"] == "ETF" and symbols["ETFX"]["type_source"] == "alphavantage"
    assert symbols["NOTE"]["type"] == "note" and symbols["NOTE"]["type_source"] == "name_pattern"
    for unknown in ("WHO", "UNTY"):
        assert symbols[unknown]["type"] == "unknown" and symbols[unknown]["in_panel"]
        assert "type_unknown" in symbols[unknown]["flags"]
    assert symbols["MIXD"]["type"] == "CS"  # CS wins over another code for the same ticker
    assert symbols["MIXD"]["massive_types"] == ["CS", "UNIT"]
    assert "type_conflict" in symbols["MIXD"]["flags"]
    assert symbols["CLSH"]["type"] == "unknown"


def test_massive_cs_against_av_etf_is_a_type_conflict():
    snapshots = {"2015-12-31": [avrow("DUAL", asset="ETF")]}
    symbols = build([trow("DUAL")], [mrec("DUAL", type="CS")], snapshots)["symbols"]
    assert symbols["DUAL"]["type"] == "CS" and "type_conflict" in symbols["DUAL"]["flags"]


def test_delisting_date_prefers_massive_then_alphavantage_then_tiingo():
    rows = [
        trow("MAS", end="2015-03-10"),
        trow("AVS", end="2016-05-05"),
        trow("TGO", end="2017-08-09"),
        trow("ACT", end="2026-12-31"),
        trow("CNF", end="2014-12-31"),
    ]
    massive = [
        mrec("MAS", active=False, delisted="2015-03-09"),
        mrec("CNF", active=False, delisted="2014-02-03"),
    ]
    delisted = [avrow("AVS", delisting="2016-05-05"), avrow("MAS", delisting="2015-03-10")]
    symbols = build(rows, massive, {"2012-12-31": [avrow("TGO")]}, delisted)["symbols"]
    assert (
        symbols["MAS"]["delisted_date"] == "2015-03-09"
        and symbols["MAS"]["delisted_source"] == "massive"
    )
    assert (
        symbols["AVS"]["delisted_date"] == "2016-05-05"
        and symbols["AVS"]["delisted_source"] == "alphavantage"
    )
    assert (
        symbols["TGO"]["delisted_date"] == "2017-08-09"
        and symbols["TGO"]["delisted_source"] == "tiingo"
    )
    assert not symbols["ACT"]["delisted"] and symbols["ACT"]["delisted_date"] is None
    assert "delist_date_conflict" not in symbols["MAS"]["flags"]  # a day apart is not a conflict
    # Tiingo keeps a stale zero-volume tail after the real delisting: months apart is a conflict
    assert "delist_date_conflict" in symbols["CNF"]["flags"]
    assert symbols["CNF"]["delisting_candidates"] == {
        "massive": "2014-02-03",
        "tiingo": "2014-12-31",
    }


def test_ticker_reuse_flags_from_tiingo_rows_and_alphavantage():
    rows = [
        trow("TWO", start="2000-01-03", end="2018-06-08"),
        trow("TWO", start="2017-01-03", end="2026-12-31"),
        trow("REN"),
        trow("NEW"),
        trow("GAP", start="2000-01-03", end="2014-01-03"),
        trow("GAP", start="2019-01-02", end="2026-12-31"),
    ]
    snapshots = {
        "2010-01-04": [
            avrow("TWO", "Monsanto Company"),
            avrow("REN", "Facebook Inc"),
            avrow("NEW", "Acme Inc"),
            avrow("GAP", "Gap One Inc"),
        ],
        "2021-12-31": [
            avrow("TWO", "Monument Circle Acquisition Corp"),
            avrow("REN", "Meta Platforms Inc"),
            avrow("NEW", "Acme Incorporated"),
            avrow("GAP", "Gap Two Corp"),
        ],
    }
    delisted = [
        avrow("TWO", "Monsanto Company", delisting="2018-06-08"),
        avrow("GAP", "Gap One Inc", delisting="2014-01-03"),
    ]
    symbols = build(rows, snapshots=snapshots, delisted=delisted)["symbols"]
    two = symbols["TWO"]["flags"]
    assert {"tiingo_multi_row", "tiingo_rows_overlap", "av_name_change", "av_relisted"} <= set(two)
    assert {"ticker_reuse_likely", "ticker_reuse_suspected"} <= set(two)
    assert symbols["TWO"]["av_names"][0] == ["2010-01-04", "Monsanto Company"]
    assert "av_name_change" in symbols["REN"]["flags"]  # a rename looks like a new name
    assert "ticker_reuse_likely" not in symbols["REN"]["flags"]  # but not like a reused ticker
    assert not [f for f in symbols["NEW"]["flags"] if f.startswith(("av_", "ticker"))]
    assert "av_relisted" in symbols["GAP"]["flags"]
    assert "tiingo_rows_overlap" not in symbols["GAP"]["flags"]  # apart in time, still two holders


def test_massive_name_against_latest_alphavantage_name():
    rows = [trow("MSM"), trow("OKK")]
    massive = [mrec("MSM", name="NYIAX, Inc."), mrec("OKK", name="Acme Inc. Common Stock")]
    snapshots = {"2015-12-31": [avrow("MSM", "Vaneck Muni Ladder ETF"), avrow("OKK", "ACME INC")]}
    symbols = build(rows, massive, snapshots)["symbols"]
    assert "massive_name_mismatch" in symbols["MSM"]["flags"]
    assert "massive_name_mismatch" not in symbols["OKK"]["flags"]
    assert symbols["MSM"]["name"] == "NYIAX, Inc."


def test_served_row_and_hidden_history_follow_the_latest_ending_row():
    rows = [
        trow("MON", "NYSE", "2000-10-18", "2018-06-08"),
        trow("MON", "NASDAQ", "2021-03-16", "2022-12-23"),
        trow("AAC", "NYSE", "2014-10-02", "2021-04-19"),
        trow("AAC", "NYSE", "2026-08-27", "2026-12-31"),
        trow("DELL", "NASDAQ", "1988-08-17", "2015-03-04"),
        trow("DELL", "NYSE", "2018-12-21", "2026-12-31"),
        trow("SAME", "NYSE", "2000-01-03", "2014-01-03"),
        trow("SAME", "NYSE", "2014-01-06", "2026-12-31"),
    ]
    symbols = build(rows)["symbols"]
    assert symbols["MON"]["tiingo_served"]["start"] == "2021-03-16"
    assert symbols["MON"]["tiingo_shadowed"] == [
        {"exchange": "NYSE", "start": "2000-10-18", "end": "2018-06-08"}
    ]
    assert "tiingo_history_shadowed" in symbols["MON"]["flags"]
    assert "tiingo_served_outside_window" in symbols["AAC"]["flags"]
    assert len(symbols["AAC"]["tiingo_shadowed"]) == 1
    assert symbols["DELL"]["exchange"] == "NYSE"
    assert symbols["SAME"]["tiingo_shadowed"]  # the older row is hidden even if contiguous


def test_a_ticker_served_by_an_etf_row_is_not_in_the_panel():
    rows = [
        trow("CA", "NASDAQ", "1984-09-07", "2018-11-06"),
        trow("CA", "NASDAQ", "2023-12-14", "2026-05-07", asset="ETF"),
    ]
    symbols = build(rows, [mrec("CA", type="CS")])["symbols"]
    assert "tiingo_serves_other_asset" in symbols["CA"]["flags"]
    assert not symbols["CA"]["in_panel"] and symbols["CA"]["excluded"] == "served_other_asset"


def test_summary_counts_and_snapshot_coverage():
    rows = [
        trow("AAA", "NASDAQ", "1995-01-03", "2026-12-31"),
        trow("BBB", "NYSE", "2005-01-03", "2014-05-05"),
        trow("CCC", "NYSE", "2012-01-03", "2026-12-31"),
        trow("PPP", "NYSE", "2001-01-03", "2026-12-31"),
    ]
    massive = [
        mrec("AAA"),
        mrec("BBB", active=False, delisted="2014-05-05"),
        mrec("PPP", type="PFD"),
    ]
    snapshots = {
        "2010-01-04": [
            avrow("AAA", exchange="NASDAQ", ipo="1995-01-03"),
            avrow("BBB", ipo="2005-01-03"),
            avrow("PPP"),
            avrow("ZZZ"),
        ],
        "2013-12-31": [
            avrow("AAA", exchange="NASDAQ"),
            avrow("CCC", ipo="2012-01-03"),
            avrow("FUND", asset="ETF"),
        ],
    }
    universe = build(rows, massive, snapshots)
    counts = universe["counts"]
    assert counts["universe"] == 4 and counts["panel"] == 3
    assert counts["panel_by_exchange"] == {"NASDAQ": 1, "NYSE": 2}
    assert counts["panel_by_type"] == {"CS": 2, "unknown": 1}
    assert counts["panel_by_decade"] == {"1990s": 1, "2000s": 1, "2010s": 1}
    assert counts["excluded_by_reason"] == {"type:PFD": 1}
    delisted = counts["panel_delisted"]
    assert (
        delisted["delisted"] == 1
        and delisted["by_window_end"] == 1
        and delisted["after_window"] == 0
    )
    assert delisted["share"] == pytest.approx(1 / 3, abs=1e-4)
    coverage = counts["av_snapshot_coverage"]
    assert coverage["2010-01-04"] == {
        "stocks": 4,
        "in_panel": 2,
        "excluded": 1,
        "no_tiingo_ticker": 1,
        "no_universe_entry": 0,
    }
    assert coverage["2013-12-31"]["stocks"] == 2  # the ETF row is not a stock
    assert us_universe.panel_symbols(universe) == ["AAA", "BBB", "CCC"]


def test_decade_labels():
    assert us_universe.decade("1987-03-04") == "1980s"
    assert us_universe.decade("2020-01-01") == "2020s"
    assert us_universe.decade("") == "unknown" and us_universe.decade(None) == "unknown"


def test_build_is_deterministic_and_round_trips_through_json(tmp_path):
    rows = [trow("AAA"), trow("BBB", end="2016-01-04")]
    massive = [mrec("AAA", cik="0000001", composite_figi="BBG000AAA")]
    first, second = build(rows, massive), build(rows, massive)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["symbols"]["AAA"]["cik"] == "0000001"
    path = tmp_path / "universe.json"
    us_universe.write_universe(path, first)
    assert us_universe.read_universe(path) == first
    path.write_text(json.dumps({"version": 99}))
    with pytest.raises(ValueError, match="version 99"):
        us_universe.read_universe(path)


def test_build_from_caches_reads_all_three_sources_and_refuses_partial_ones(tmp_path):
    tiingo_dir, massive_dir, av_dir = tmp_path / "t", tmp_path / "m", tmp_path / "a"
    for folder in (tiingo_dir, massive_dir, av_dir):
        folder.mkdir()
    rows = [trow("AAA"), trow("BBB", end="2016-01-04")]
    names = ["ticker", "exchange", "assetType", "priceCurrency", "startDate", "endDate"]
    pq.write_table(
        pa.table({c: pa.array([r[c] for r in rows], pa.string()) for c in names}),
        tiingo_dir / "supported_tickers.parquet",
    )
    for name, recs in (
        ("tickers-active", [mrec("AAA")]),
        ("tickers-delisted", [mrec("BBB", active=False, delisted="2016-01-04")]),
    ):
        (massive_dir / f"{name}.json").write_text(json.dumps({"results": recs}))
    with pytest.raises(FileNotFoundError):  # no Alpha Vantage files yet
        us_universe.build_from_caches(tiingo_dir, massive_dir, av_dir)
    header = ",".join(alphavantage.LISTING_COLUMNS)
    (av_dir / "listing-active-2012-12-31.csv").write_text(
        f"{header}\nAAA,Acme Inc,NYSE,Stock,2001-02-01,null,Active\n"
    )
    (av_dir / "listing-delisted.csv").write_text(
        f"{header}\nBBB,Beta Inc,NYSE,Stock,2001-02-01,2016-01-04,Delisted\n"
    )
    universe = us_universe.build_from_caches(tiingo_dir, massive_dir, av_dir)
    assert sorted(universe["symbols"]) == ["AAA", "BBB"]
    assert universe["symbols"]["BBB"]["delisted_date"] == "2016-01-04"
    assert universe["built_at"].endswith("Z") and set(universe["sources"]) == {
        "tiingo",
        "massive",
        "alphavantage",
    }
    with pytest.raises(
        FileNotFoundError
    ):  # an unfinished Massive pull must not give a partial universe
        (massive_dir / "tickers-delisted.json").unlink()
        us_universe.build_from_caches(tiingo_dir, massive_dir, av_dir)


def test_invalid_symbols_never_enter_the_panel():
    rows = [trow("GOOD"), trow("bad ticker!")]
    symbols = build(rows)["symbols"]
    entry = symbols["BAD TICKER!"]
    assert not entry["in_panel"] and entry["excluded"] in {"invalid_symbol", "type:note"}
    assert symbols["GOOD"]["in_panel"]


def test_a_reused_ticker_with_an_active_holder_is_not_delisted_and_is_flagged():
    rows = [trow("RE", start="2019-01-02", end="2026-12-31")]
    records = [
        mrec("RE", name="New Co", active=True),
        mrec("RE", name="Old Co", active=False, delisted="2015-04-01"),
    ]
    entry = build(rows, records)["symbols"]["RE"]
    assert entry["delisted"] is False and entry["delisted_date"] is None
    assert {"delist_date_conflict", "ticker_reuse_suspected", "ticker_reuse_likely"} <= set(
        entry["flags"]
    )
    # a delisting dated before the served holder existed belongs to an earlier holder
    assert entry["delisting_earlier_holder"] == {"massive": "2015-04-01"}
    assert entry["delisting_candidates"] == {}


def test_an_alphavantage_delisting_inside_an_active_holders_span_is_a_conflict_not_a_delisting():
    rows = [trow("LAT", start="2001-01-03", end="2026-12-31")]
    snapshots = {"2012-12-31": [avrow("LAT")]}
    entry = build(rows, [], snapshots, [avrow("LAT", delisting="2024-05-01")])["symbols"]["LAT"]
    assert not entry["delisted"] and entry["delisted_date"] is None
    assert {"delist_date_conflict", "ticker_reuse_suspected"} <= set(entry["flags"])
    assert entry["delisting_candidates"] == {"alphavantage": "2024-05-01"}


def test_massive_delisting_wins_over_a_tiingo_tail_that_runs_to_the_end_of_the_list():
    rows = [trow("TAIL", start="2001-01-03", end="2026-12-31")]
    entry = build(rows, [mrec("TAIL", active=False, delisted="2012-05-03")])["symbols"]["TAIL"]
    assert entry["delisted"] and entry["delisted_date"] == "2012-05-03"
    assert entry["delisted_source"] == "massive"
    assert "delist_date_conflict" in entry["flags"]  # Tiingo's rows continue after the delisting
    assert "ticker_reuse_suspected" not in entry["flags"]  # a stale tail is the likelier reason


def test_a_delisted_holder_while_massive_lists_an_active_record_is_flagged_as_reuse():
    # the second row fixes the list's last date, so "GONE" ended long before it
    rows = [trow("GONE", start="2001-01-03", end="2015-05-05"), trow("LIVE")]
    entry = build(rows, [mrec("GONE", active=True)])["symbols"]["GONE"]
    assert entry["delisted"] and entry["delisted_date"] == "2015-05-05"
    assert entry["delisted_source"] == "tiingo"
    assert {"delist_date_conflict", "ticker_reuse_suspected"} <= set(entry["flags"])


def test_tiingo_rows_without_dates_are_ignored_and_counted_not_fatal():
    rows = [
        trow("GOOD"),
        trow("NOSTART", start=""),
        trow("NOEND", end=""),
        trow("MIXED"),
        trow("MIXED", start=""),  # the dated row of the same ticker still counts
    ]
    universe = build(rows)
    assert sorted(universe["symbols"]) == ["GOOD", "MIXED"]
    assert universe["counts"]["tiingo"]["rows_without_dates"] == 3
    assert len(universe["symbols"]["MIXED"]["tiingo_rows"]) == 1


def test_summary_uses_the_window_the_universe_was_built_with():
    rows = [trow("OLD", end="2014-03-03"), trow("LIVE")]
    massive = [mrec("OLD", active=False, delisted="2014-03-03")]
    inside = build_universe(rows, massive, {}, [], window=("2010-01-01", "2022-12-31"))
    narrow = build_universe(rows, massive, {}, [], window=("2010-01-01", "2012-12-31"))
    assert inside["counts"]["panel_delisted"]["by_window_end"] == 1
    assert narrow["counts"]["panel_delisted"]["by_window_end"] == 0  # 2014 is after that window
    assert narrow["counts"]["panel_delisted"]["after_window"] == 1


def test_ipo_date_is_the_served_holders_not_an_earlier_holders():
    rows = [
        trow("MON", "NYSE", "2000-10-18", "2018-06-08"),
        trow("MON", "NASDAQ", "2021-03-16", "2022-12-23"),
        trow("ONE", "NYSE", "1995-05-02", "2026-12-31"),
    ]
    snapshots = {
        "2010-01-04": [avrow("MON", "Monsanto Company", ipo="2000-10-18")],
        "2021-12-31": [avrow("MON", "Monument Circle Acquisition Corp", ipo="2021-03-17")],
        "2012-12-31": [avrow("ONE", ipo="1995-05-02")],
    }
    symbols = build(rows, snapshots=snapshots)["symbols"]
    assert (
        symbols["MON"]["ipo_date"] == "2021-03-17"
        and symbols["MON"]["ipo_source"] == "alphavantage"
    )
    assert symbols["ONE"]["ipo_date"] == "1995-05-02"
    # without Alpha Vantage the served row's own start is used
    assert (
        build([trow("NOAV", "NYSE", "2003-04-07", "2026-12-31")])["symbols"]["NOAV"]["ipo_date"]
        == "2003-04-07"
    )


def test_massive_delisted_coverage_counts_records_tiingo_cannot_supply():
    rows = [trow("HAVE", end="2013-05-06"), trow("PFDX", end="2014-01-02"), trow("LIVE")]
    massive = [
        mrec("HAVE", active=False, delisted="2013-05-06"),
        mrec("PFDX", type="PFD", active=False, delisted="2014-01-02"),
        mrec("LOST", active=False, delisted="2013-08-09"),
        mrec("DOT.B", active=False, delisted="2013-09-09"),  # Tiingo spells it DOT-B
        mrec("OLD", active=False, delisted="2009-05-05"),  # before the window
        mrec("LATE", active=False, delisted="2023-05-05"),  # after the window
        mrec("OTCX", active=False, delisted="2013-09-09", exch="OTCM"),  # not a US exchange
        mrec("LIVE"),
    ]
    rows.append(trow("DOT-B", end="2013-09-09"))
    coverage = build(rows, massive)["counts"]["massive_delisted_coverage"]
    assert coverage == {"2013": {"records": 3, "with_tiingo_ticker": 2, "in_panel": 2}}


def test_a_delisting_in_the_lists_final_weeks_counts_when_tiingos_last_row_agrees():
    rows = [trow("NEWDEL", end="2026-12-28"), trow("AHTR", end="2026-12-31"), trow("LIVE")]
    delisted = [avrow("NEWDEL", delisting="2026-12-28"), avrow("AHTR", delisting="2026-12-04")]
    symbols = build(rows, [], {"2020-12-31": [avrow("NEWDEL"), avrow("AHTR")]}, delisted)["symbols"]
    assert symbols["NEWDEL"]["delisted"] and symbols["NEWDEL"]["delisted_date"] == "2026-12-28"
    assert "delist_date_conflict" not in symbols["NEWDEL"]["flags"]
    # Tiingo's rows run 27 days past Alpha Vantage's date: not delisted, and flagged
    assert not symbols["AHTR"]["delisted"] and "delist_date_conflict" in symbols["AHTR"]["flags"]
