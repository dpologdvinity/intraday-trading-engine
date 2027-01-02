"""Tests for XBRL EPS facts and standardized unexpected earnings (no network)."""

import json
import statistics
from datetime import UTC, date, datetime

import pytest

from hft.ml.earnings import TICKERS_URL, EdgarClient
from hft.ml.earnings_sue import (
    SeasonalDiff,
    download_companyfacts,
    quarter_facts,
    read_companyfacts,
    seasonal_differences,
    sue_events,
)

AGENT = "test test@example.com"


def _fact(start, end, val, filed, accn, form="10-Q"):
    return {"start": start, "end": end, "val": val, "accn": accn, "form": form, "filed": filed}


def _payload(facts):
    eps = {"units": {"USD/shares": facts}}
    return {"facts": {"us-gaap": {"EarningsPerShareDiluted": eps}}}


def _ns(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp()) * 10**9


def test_quarter_facts_filters_ytd_and_annual():
    payload = _payload(
        [
            _fact("2020-10-01", "2020-12-31", 1.0, "2021-01-30", "a1"),
            _fact("2020-07-01", "2020-12-31", 2.0, "2021-01-30", "a1"),  # 6 months
            _fact("2020-01-01", "2020-12-31", 4.0, "2021-02-20", "a2", "10-K"),  # annual
            _fact("2011-10-01", "2011-12-31", 0.5, "2012-01-30", "a0"),  # before since
        ]
    )
    facts = quarter_facts(payload, date(2012, 1, 1))
    assert [(f.end, f.val, f.accession) for f in facts] == [("2020-12-31", 1.0, "a1")]
    assert facts[0].filed_ns == _ns("2021-01-30")


def test_quarter_facts_tolerates_missing_concept():
    assert quarter_facts({"facts": {"us-gaap": {}}}, date(2012, 1, 1)) == []
    assert quarter_facts({}, date(2012, 1, 1)) == []


def test_first_filing_represents_quarter_and_restatements_ignored():
    payload = _payload(
        [
            _fact("2020-10-01", "2020-12-31", 4.99, "2021-01-28", "a1"),
            _fact("2019-10-01", "2019-12-31", 4.18, "2021-01-28", "a1"),
            # later 10-Q restates the quarter and its year-ago value
            _fact("2020-10-01", "2020-12-31", 1.25, "2021-04-29", "a2"),
            _fact("2019-10-01", "2019-12-31", 1.0, "2021-04-29", "a2"),
            _fact("2021-01-01", "2021-03-31", 1.4, "2021-04-29", "a2"),
            _fact("2020-01-01", "2020-03-31", 1.1, "2021-04-29", "a2"),
        ]
    )
    diffs = {d.end: d for d in seasonal_differences(quarter_facts(payload, date(2012, 1, 1)))}
    assert diffs["2020-12-31"].accession == "a1"
    assert abs(diffs["2020-12-31"].pct - (4.99 - 4.18) / 4.18) < 1e-12
    # 2019-12-31 is never the latest quarter in a filing with a year-ago fact
    assert "2019-12-31" not in diffs
    assert abs(diffs["2021-03-31"].pct - (1.4 - 1.1) / 1.1) < 1e-12


def test_year_ago_fact_selected_by_end():
    payload = _payload(
        [
            _fact("2021-04-01", "2021-06-30", 2.0, "2021-07-30", "a"),
            _fact("2021-01-01", "2021-03-31", 9.0, "2021-07-30", "a"),  # not year-ago
            _fact("2020-04-04", "2020-07-03", 1.0, "2021-07-30", "a"),  # 362 days earlier
        ]
    )
    # the 2020-07-03 quarter is latest of nothing, and 2021-06-30 is the latest quarter end
    (d,) = seasonal_differences(quarter_facts(payload, date(2012, 1, 1)))
    assert d.end == "2021-06-30" and abs(d.pct - 1.0) < 1e-12


def test_pct_floor_and_no_year_ago():
    payload = _payload(
        [
            _fact("2021-04-01", "2021-06-30", 0.10, "2021-07-30", "a"),
            _fact("2020-04-01", "2020-06-30", 0.01, "2021-07-30", "a"),
            _fact("2021-07-01", "2021-09-30", 3.0, "2021-10-30", "b"),
        ]
    )
    diffs = seasonal_differences(quarter_facts(payload, date(2012, 1, 1)))
    assert [(d.end, round(d.pct, 9)) for d in diffs] == [("2021-06-30", round(0.09 / 0.05, 9))]


def _diffs(pcts):
    return [
        SeasonalDiff(
            f"{2015 + i // 3}-{(i % 3) * 3 + 3:02d}-28", _ns("2016-01-01") + i, f"acc{i}", p
        )
        for i, p in enumerate(pcts)
    ]


def test_sue_skips_q4_gaps_and_needs_six():
    # a list with Q4 absent: nine entries spanning more than two calendar years
    pcts = [0.1, 0.2, 0.15, 0.3, 0.25, 0.05, 0.4, 0.1, 0.2]
    diffs = _diffs(pcts)
    events = sue_events(diffs)
    assert [e.accession for e in events] == ["acc6", "acc7", "acc8"]
    first = events[0]
    assert abs(first.z - 0.4 / statistics.stdev(pcts[:6])) < 1e-12
    # window of 8: the ninth uses entries 0..7 only for acc8
    assert abs(events[2].z - 0.2 / statistics.stdev(pcts[0:8])) < 1e-12
    # five previous -> no event
    assert sue_events(diffs[:6]) == []


def test_sue_zero_std_no_event():
    assert sue_events(_diffs([0.1] * 8)) == []


def test_manifest_lists_skipped_cik(tmp_path):
    class Fake:
        def __init__(self):
            self.calls = []

        def get(self, url):
            self.calls.append(url)
            if url == TICKERS_URL:
                return {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"}}
            if url.endswith("CIK0000320193.json"):
                return _payload([_fact("2020-10-01", "2020-12-31", 1.0, "2021-01-30", "a")])
            raise AssertionError(url)

    client = Fake()
    path = download_companyfacts(["AAPL", "ZZZZ"], tmp_path, client)
    assert path == tmp_path / "companyfacts"
    assert (path / "CIK0000320193.json.gz").exists()
    manifest = json.loads((tmp_path / "companyfacts.manifest.json").read_text())
    assert manifest["skipped"] == ["ZZZZ"]
    assert len(manifest["sha256"]["CIK0000320193.json.gz"]) == 64
    assert read_companyfacts(tmp_path, 320193)["facts"]
    before = len(client.calls)
    download_companyfacts(["AAPL"], tmp_path, client)  # cached file kept
    assert client.calls[before:] == [TICKERS_URL]


def test_http_error_is_skipped(tmp_path):
    import urllib.error

    def transport(url, headers):
        if url == TICKERS_URL:
            return b'{"0": {"cik_str": 1, "ticker": "AAA", "title": "x"}}'
        raise urllib.error.HTTPError(url, 404, "nf", None, None)

    client = EdgarClient(AGENT, transport=transport, sleep=lambda s: None)
    download_companyfacts(["AAA"], tmp_path, client)
    manifest = json.loads((tmp_path / "companyfacts.manifest.json").read_text())
    assert manifest["skipped"] == ["AAA"]


class FakeClient:
    """Serves the ticker map and one companyfacts document (AAPL)."""

    def get(self, url):
        if url == TICKERS_URL:
            return {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"}}
        if url.endswith("CIK0000320193.json"):
            return _payload([_fact("2020-10-01", "2020-12-31", 1.0, "2021-01-30", "a")])
        raise AssertionError(url)


def test_read_companyfacts_verifies_the_manifest_checksum(tmp_path):
    client = FakeClient()
    download_companyfacts(["AAPL"], tmp_path, client)
    assert read_companyfacts(tmp_path, 320193)["facts"]
    file = tmp_path / "companyfacts" / "CIK0000320193.json.gz"
    file.write_bytes(file.read_bytes() + b"x")
    with pytest.raises(ValueError, match="checksum"):
        read_companyfacts(tmp_path, 320193)
    manifest = tmp_path / "companyfacts.manifest.json"
    data = json.loads(manifest.read_text())
    data["sha256"] = {}
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not listed"):
        read_companyfacts(tmp_path, 320193)
    manifest.unlink()
    with pytest.raises(ValueError, match="manifest"):
        read_companyfacts(tmp_path, 320193)
    with pytest.raises(FileNotFoundError):
        read_companyfacts(tmp_path, 999)


def test_download_merges_the_manifest_with_an_existing_one(tmp_path):
    client = FakeClient()
    download_companyfacts(["AAPL"], tmp_path, client)
    download_companyfacts(["ZZZZ"], tmp_path, client)  # a partial call must not drop AAPL
    manifest = json.loads((tmp_path / "companyfacts.manifest.json").read_text())
    assert "CIK0000320193.json.gz" in manifest["sha256"] and manifest["skipped"] == ["ZZZZ"]
    assert read_companyfacts(tmp_path, 320193)["facts"]
