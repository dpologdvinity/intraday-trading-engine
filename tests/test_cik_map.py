"""Tests for `hft.ml.cik_map`: the name rule, identity checks and CIK selection (synthetic)."""

import json

import pytest

from hft.ml import cik_map
from hft.ml.cik_map import FilerIndex, MemberYear, Overrides, same_entity
from hft.ml.long_history import same_company
from hft.ml.membership import Interval

# (member name, name behind the ticker's bars): acquirers filing under the reused ticker,
# from the family-I review.
ACQUIRER_CASES = [
    ("QLogic Corp.", "Marvell Technology Inc"),
    ("QEP Resources Inc", "Diamondback Energy Inc"),
    ("Barr Pharmaceuticals Inc", "Teva Pharmaceutical Industries Ltd"),
    ("Thermo Electron Corp", "Avnet Inc"),
    ("Tribune Media Co", "Nexstar Media Group Inc"),
    ("Solectron Corp", "Flex Ltd"),
    ("Supervalu Inc", "United Natural Foods Inc"),
    ("MedImmune Inc", "AstraZeneca PLC"),
    ("Reynolds American Inc", "British American Tobacco PLC"),
    ("Symbol Technologies Inc", "Zebra Technologies Corp"),
    ("American Standard Cos", "Trane Technologies plc"),
]
SAME = [
    ("Wal-Mart Stores Inc", "Walmart Inc"),
    ("Exxon Mobil Corp.", "Exxon Mobil Corp"),
    ("Apple, Inc.", "Apple Inc"),
    ("International Business Machines Corp.", "International Business Machines Corp"),
    ("E. I. du Pont de Nemours & Co.", "DuPont de Nemours Inc"),
    ("Bank of America Corp.", "Bank of America Corp"),
    ("General Electric Co.", "General Electric Co"),
    ("Dominion Resources Inc", "Dominion Energy Inc"),
    ("3M Co.", "3M Company"),
    ("Berkshire Hathaway Inc. Cl B", "Berkshire Hathaway Inc"),
    ("TheCoca-ColaCo.", "Coca-Cola Company"),
]


@pytest.mark.parametrize(("member", "bars"), ACQUIRER_CASES)
def test_acquirer_cases_are_different_entities(member, bars):
    assert not same_entity(member, bars)


@pytest.mark.parametrize(("a", "b"), SAME)
def test_cosmetic_differences_are_the_same_entity(a, b):
    assert same_entity(a, b)


def test_same_company_accepts_three_review_cases_that_same_entity_rejects():
    loose = [(a, b) for a, b in ACQUIRER_CASES if same_company(a, b)]
    assert {a for a, _ in loose} >= {
        "Symbol Technologies Inc",
        "Reynolds American Inc",
        "Tribune Media Co",
    }
    assert not any(same_entity(a, b) for a, b in loose)


def test_unrelated_names_with_a_common_first_word():
    assert not same_entity("American Express Co", "American Electric Power Co")
    assert not same_entity("General Mills Inc", "General Motors Co")
    assert not same_entity("United Parcel Service", "United Technologies Corp")


NAMES = {
    1466258: [
        ("2012-02-15", "INGERSOLL-RAND PLC", ""),
        ("2021-02-10", "TRANE TECHNOLOGIES PLC", "INGERSOLL-RAND PLC"),
    ],
    1288776: [("2012-01-26", "GOOGLE INC.", "")],
    1652044: [("2016-02-11", "ALPHABET INC.", "")],
    5: [("2012-03-01", "ACME HOLDINGS INC", "")],
    6: [("2012-03-02", "ACME HOLDINGS CORP", "")],
    7: [("2011-03-01", "ACME HOLDINGS LTD", ""), ("2012-05-01", "OTHER NAME INC", "")],
}


def test_filer_index_matches_within_years_and_former_names():
    index = FilerIndex(NAMES)
    assert index.matches("Ingersoll-Rand PLC", 2011, 2013) == {1466258}
    assert index.matches("Ingersoll-Rand PLC", 2014, 2015) == set()
    assert index.matches("Trane Technologies plc", 2020, 2022) == {1466258}
    assert index.names_match(1466258, "Trane Technologies plc")
    assert index.filed_years(1466258) == {2012, 2021}


def test_identity_by_name_registrant_override_and_failure():
    index = FilerIndex(NAMES)
    none = Overrides()
    member = MemberYear("TT", 2012, ("Ingersoll-Rand PLC",), "snapshot", 0.2)
    assert cik_map.check_identity(member, "Trane Technologies plc", index, none) == (
        True,
        "registrant 1466258",
    )
    google = MemberYear("GOOGL", 2012, ("Google Inc.",), "snapshot", 1.5)
    assert cik_map.check_identity(google, "Alphabet Inc", index, none) == (False, "names differ")
    override = Overrides(identity={("GOOGL", 2012): "holding-company reorganisation"})
    ok, why = cik_map.check_identity(google, "Alphabet Inc", index, override)
    assert ok and why.startswith("override")
    same = MemberYear("AAPL", 2012, ("Apple, Inc.",), "snapshot", 4.0)
    assert cik_map.check_identity(same, "Apple Inc", index, none) == (True, "name")
    assert cik_map.check_identity(same, None, index, none) == (False, "no Tiingo name")
    excluded = Overrides(exclude={("AAPL", 2012): "test"})
    assert not cik_map.check_identity(same, "Apple Inc", index, excluded)[0]


def test_assign_cik_order_and_ambiguity():
    index = FilerIndex(NAMES)
    none = Overrides()
    google = MemberYear("GOOGL", 2012, ("Google Inc.",), "snapshot")
    assert cik_map.assign_cik(google, [1652044], index, none) == (1288776, "best name match")
    assert cik_map.assign_cik(google, [1288776], index, none)[1] == "ticker candidate, name matches"
    acme = MemberYear("ACME", 2012, ("Acme Holdings Inc",), "snapshot")
    # 5 and 6 filed inside 2012 under matching names, 7 only in 2011: still two inside.
    cik, why = cik_map.assign_cik(acme, [], index, none)
    assert cik is None and why.startswith("ambiguous")
    assert cik_map.assign_cik(acme, [6], index, none) == (6, "ticker candidate, name matches")
    forced = Overrides(cik={("ACME", 2012): (5, "checked by hand")})
    assert cik_map.assign_cik(acme, [], index, forced) == (5, "override: checked by hand")
    nobody = MemberYear("ZZZ", 2012, ("Nobody Corp",), "snapshot")
    assert cik_map.assign_cik(nobody, [], index, none) == (
        None,
        "no registrant with a matching 10-K name",
    )


def test_assign_cik_tie_break_by_filing_inside_the_year():
    names = {8: [("2012-03-01", "ZETA CORP", "")], 9: [("2011-03-01", "ZETA CORP", "")]}
    member = MemberYear("ZETA", 2012, ("Zeta Corp",), "snapshot")
    assert cik_map.assign_cik(member, [], FilerIndex(names), Overrides()) == (
        8,
        "best name match filing inside the year",
    )


HISTORY = """<table id="changes"><tr><th>Date</th><th colspan="2">Added</th>
<th colspan="2">Removed</th><th>Reason</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>
<tr><td>March 19, 2019</td><td>FOXA</td><td>Fox Corporation</td><td>XX</td>
<td>Old Co</td><td>merger</td></tr>
<tr><td>June 1, 2020</td><td></td><td></td><td>FOXA</td><td>Fox Corp</td><td>cut</td></tr>
</table>"""


def test_parse_change_names_and_wikipedia_members():
    changes = cik_map.parse_change_names(HISTORY)
    assert [(c.date, c.added, c.added_name, c.removed) for c in changes] == [
        ("2019-03-19", "FOXA", "Fox Corporation", "XX"),
        ("2020-06-01", None, "", "FOXA"),
    ]
    intervals = {
        "FOXA": [Interval("2019-03-19", "2020-06-01")],
        "NEW": [Interval("2021-01-04", None)],
    }
    members = cik_map.wikipedia_members(intervals, changes, {"NEW": "New Co"}, [2019, 2020, 2021])
    got = {(m.ticker, m.year): m.names for m in members}
    assert got[("FOXA", 2019)] == ("Fox Corporation", "Fox Corp")
    assert ("FOXA", 2021) not in got
    assert got[("NEW", 2021)] == ("New Co",)


def test_snapshot_members_keep_accepted_years_and_weights():
    snapshots = {2012: [("Apple Inc.", "AAPL"), ("Google Inc.", "GOOG")]}
    weights = {2012: {("Apple Inc.", "AAPL"): 4.0, ("Google Inc.", "GOOG"): 2.0}}
    snapshots[2011] = [("Motorola Mobility Holdings, Inc.", "GOOG"), ("Google Inc.", "GOOG")]
    weights[2011] = {
        ("Motorola Mobility Holdings, Inc.", "GOOG"): 0.1,
        ("Google Inc.", "GOOG"): 1.0,
    }
    snapshots[2013] = [("Apple Inc.", "AAPL"), ("Google Inc.", "GOOG"), ("Delisted Co", "DELISTED")]
    members = cik_map.snapshot_members(snapshots, weights, [2011, 2012], anchors=[2013])
    got = {(m.ticker, m.year): (m.names, m.weight) for m in members}
    assert got[("GOOG", 2011)] == (("Google Inc.",), 1.0)  # the successor row is left out
    assert got[("AAPL", 2012)] == (("Apple Inc.",), 4.0)
    assert all(m.ticker != "DELISTED" for m in members)


def test_load_overrides_requires_reasons(tmp_path):
    path = tmp_path / "o.json"
    path.write_text(json.dumps({"identity": [{"ticker": "googl", "years": [2010, 2011]}]}))
    with pytest.raises(ValueError):
        cik_map.load_overrides(path)
    path.write_text(
        json.dumps(
            {
                "identity": [{"ticker": "googl", "years": [2010, 2011], "reason": "r"}],
                "cik": [{"ticker": "GOOGL", "years": [2012, 2012], "cik": 1288776, "reason": "c"}],
            }
        )
    )
    loaded = cik_map.load_overrides(path)
    assert set(loaded.identity) == {("GOOGL", 2010), ("GOOGL", 2011)}
    assert loaded.cik[("GOOGL", 2012)] == (1288776, "c")
    assert cik_map.load_overrides(tmp_path / "missing.json") == Overrides()


def test_ticker_ciks_merge_and_sec_file(tmp_path):
    path = tmp_path / "company_tickers.json"
    path.write_text(json.dumps({"0": {"cik_str": 1, "ticker": "BRK-B", "title": "B"}}))
    sec = cik_map.read_sec_tickers(path)
    assert sec == {"BRK-B": 1}
    merged = cik_map.ticker_ciks_from({"BRK.B": [2]}, sec)
    assert merged == {"BRK.B": [2, 1]}


def test_best_registrant_prefers_the_closest_name():
    names = {
        320193: [("2012-10-31", "APPLE INC", "")],
        1418121: [("2012-03-01", "APPLE HOSPITALITY REIT INC", "")],
    }
    index = FilerIndex(names)
    winners, scores = cik_map.best_registrants(index, ["Apple, Inc."], 2011, 2012)
    assert winners == {320193} and set(scores) == {320193, 1418121}
    member = MemberYear("AAPL", 2012, ("Apple, Inc.",), "snapshot")
    assert cik_map.assign_cik(member, [], index, Overrides()) == (320193, "best name match")


def test_wikipedia_current_name_matches_a_later_filing():
    index = FilerIndex(NAMES)
    member = MemberYear("TT", 2017, ("Trane Technologies",), "wikipedia")
    assert index.matches("Trane Technologies", 2016, 2017) == set()
    names = dict(NAMES)
    names[1466258] = [*NAMES[1466258], ("2017-02-15", "INGERSOLL-RAND PLC", "")]
    index = FilerIndex(names)
    assert cik_map.assign_cik(member, [1466258], index, Overrides()) == (
        1466258,
        "ticker candidate, name on another filing (rename)",
    )
    ibm = MemberYear("IBM", 2017, ("IBM",), "wikipedia")
    names[51143] = [("2017-02-28", "INTERNATIONAL BUSINESS MACHINES CORP", "")]
    index = FilerIndex(names)
    assert cik_map.assign_cik(ibm, [51143], index, Overrides()) == (
        51143,
        "ticker candidate with a 10-K in the window (current name)",
    )
    snapshot = MemberYear("IBM", 2017, ("IBM",), "snapshot")
    assert cik_map.assign_cik(snapshot, [51143], index, Overrides())[0] is None


def test_several_member_names_narrow_to_the_entity_behind_the_bars():
    names = {
        34088: [("2011-02-25", "EXXON MOBIL CORP", "EXXON CORP")],
        1038357: [("2011-02-24", "PIONEER NATURAL RESOURCES CO", "")],
    }
    index = FilerIndex(names)
    member = MemberYear(
        "XOM", 2011, ("Exxon Mobil Corp.", "Pioneer Natural Resources Co."), "snapshot"
    )
    cik, why = cik_map.assign_cik(member, [2115436], index, Overrides())
    assert cik is None and why.startswith("ambiguous")
    assert cik_map.assign_cik(member, [2115436], index, Overrides(), "Exxon Mobil Corp") == (
        34088,
        "best name match",
    )


def test_name_score_ignores_legal_words_and_glued_the():
    assert cik_map.name_score("Patterson Cos., Inc.", "PATTERSON COMPANIES, INC.") == 1.0
    assert cik_map.name_score("Patterson Cos., Inc.", "PATTERSON UTI ENERGY INC") < 0.9
    index = FilerIndex({21344: [("2011-02-28", "COCA COLA CO", "")]})
    assert index.matches("TheCoca-ColaCo.", 2010, 2011) == {21344}


def test_weak_name_matches_are_not_assigned():
    index = FilerIndex({315853: [("2012-03-01", "RANGER GOLD CORP.", "")]})
    member = MemberYear("RRC", 2012, ("Range Resources Corp.",), "snapshot")
    winners, scores = cik_map.best_registrants(index, member.names, 2011, 2012)
    assert winners == set() and 0 < scores[315853] < cik_map.MIN_SCORE
    cik, why = cik_map.assign_cik(member, [], index, Overrides())
    assert cik is None and why.startswith("weak name match")


AMENDMENT_NAMES = {
    34408: [("2011-10-26", "FAMILY DOLLAR STORES INC", "")],
    935703: [("2011-03-17", "DOLLAR TREE INC", ""), ("2016-03-15", "DOLLAR TREE, INC.", "")],
    104169: [("2011-03-30", "WAL-MART STORES INC", ""), ("2019-03-20", "WALMART INC.", "")],
}


def test_amendment_overrules_a_shared_word_between_two_registrants():
    index = FilerIndex(AMENDMENT_NAMES)
    family = MemberYear("DLTR", 2011, ("Family Dollar Stores, Inc.",), "snapshot", 0.05)
    assert same_entity("Family Dollar Stores, Inc.", "Dollar Tree Inc")  # the loose match
    assert cik_map.check_identity(family, "Dollar Tree Inc", index, Overrides()) == (
        False,
        "names resolve to different registrants",
    )
    # The "name matches" branch no longer accepts Dollar Tree on a weak score in a snapshot
    # year; the unchanged rename branch still names it, and the failed identity above is what
    # removes the CIK from the accruals matrix (scripts/accruals_extended.py identity).
    assert cik_map.assign_cik(family, [935703], index, Overrides()) == (
        935703,
        "ticker candidate, name on another filing (rename)",
    )
    strong = MemberYear("DLTR", 2011, ("Dollar Tree, Inc.",), "snapshot")
    assert cik_map.assign_cik(strong, [935703], index, Overrides()) == (
        935703,
        "ticker candidate, name matches",
    )


def test_amendment_keeps_renames_of_one_registrant():
    index = FilerIndex(AMENDMENT_NAMES)
    walmart = MemberYear("WMT", 2011, ("Wal-Mart Stores Inc",), "snapshot", 2.0)
    assert cik_map.check_identity(walmart, "Walmart Inc", index, Overrides()) == (True, "name")
    assert not cik_map.different_registrants(index, "Wal-Mart Stores Inc", "SLB", 2011)


def test_wikipedia_years_keep_the_loose_ticker_rule():
    index = FilerIndex(AMENDMENT_NAMES)
    member = MemberYear("DLTR", 2016, ("Dollar Tree",), "wikipedia")
    assert cik_map.assign_cik(member, [935703], index, Overrides())[0] == 935703
