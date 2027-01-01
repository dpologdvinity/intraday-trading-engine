"""Alpha Vantage adapter tests: fake transports only, no network, no real keys."""

import json
import urllib.error
from datetime import UTC, datetime, timedelta

import pytest

from hft.ml import alphavantage as av

KEY = "SECRET-AV-KEY"
HEADER = ",".join(av.LISTING_COLUMNS)


def _csv(*rows: str) -> bytes:
    return ("\n".join([HEADER, *rows]) + "\n").encode()


ROW_A = "AAA,Alpha Inc,NYSE,Stock,1999-01-04,null,Active"
ROW_B = "BBB,Beta Corp,NASDAQ,Stock,2005-06-01,2012-03-02,Delisted"


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[str] = []

    def __call__(self, url, headers):
        self.calls.append(url)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class Wall:
    """A settable wall clock for the ledger."""

    def __init__(self):
        self.now = datetime(2026, 12, 31, 12, 0, tzinfo=UTC)

    def __call__(self):
        return self.now


def _client(tmp_path, responses, cap=20, interval=15.0):
    wall, clock = Wall(), Clock()
    ledger = av.RequestLedger(tmp_path / "requests.json", cap=cap, now=wall)
    transport = FakeTransport(responses)
    client = av.AlphaVantageClient(
        KEY, ledger, interval, transport=transport, clock=clock.time, sleep=clock.sleep
    )
    return client, ledger, transport, clock, wall


def test_csv_is_returned_and_the_key_is_only_in_the_query_never_in_messages(tmp_path):
    client, ledger, transport, _, _ = _client(tmp_path, [_csv(ROW_A)])
    text = client.get_csv("active", "2010-12-31")
    assert text.startswith(HEADER)
    url = transport.calls[0]
    assert "function=LISTING_STATUS" in url and "state=active" in url and "date=2010-12-31" in url
    assert f"apikey={KEY}" in url
    assert KEY not in repr(client)
    assert ledger.used() == 1
    assert json.loads((tmp_path / "requests.json").read_text())[0]["what"] == (
        "state=active date=2010-12-31"
    )


def test_parse_listing_turns_null_into_empty_and_checks_columns():
    rows = av.parse_listing(_csv(ROW_A, ROW_B).decode())
    assert rows[0]["delistingDate"] == "" and rows[1]["delistingDate"] == "2012-03-02"
    with pytest.raises(av.AlphaVantageError, match="lacks columns"):
        av.parse_listing("symbol,name\nA,B\n")


def test_requests_are_spaced(tmp_path):
    client, _, _, clock, _ = _client(tmp_path, [_csv(ROW_A), _csv(ROW_A)])
    client.get_csv("active", "2010-12-31")
    client.get_csv("active", "2011-12-31")
    assert clock.sleeps == [15.0]


def test_cap_is_enforced_from_the_persisted_ledger_before_any_request(tmp_path):
    client, _, transport, _, wall = _client(tmp_path, [_csv(ROW_A)] * 5, cap=2)
    client.get_csv("delisted")
    client.get_csv("active", "2010-12-31")
    with pytest.raises(av.BudgetExhausted):
        client.get_csv("active", "2011-12-31")
    assert len(transport.calls) == 2
    # a new process sees the same ledger, and the window rolls after 24 hours
    again = av.RequestLedger(tmp_path / "requests.json", cap=2, now=wall)
    assert again.remaining() == 0 and again.total() == 2
    wall.now += timedelta(hours=24, minutes=1)
    assert again.remaining() == 2


def test_a_request_is_ledgered_even_when_the_transport_fails(tmp_path):
    error = urllib.error.HTTPError("u", 500, "err", {}, None)
    client, ledger, _, _, _ = _client(tmp_path, [error])
    with pytest.raises(av.AlphaVantageError, match="HTTP 500"):
        client.get_csv("delisted")
    assert ledger.used() == 1


def test_connection_error_retries_once_and_each_attempt_counts(tmp_path):
    boom = urllib.error.URLError(f"reset {KEY}")
    client, ledger, _, _, _ = _client(tmp_path, [boom, _csv(ROW_A)])
    assert client.get_csv("delisted").startswith(HEADER)
    assert ledger.used() == 2
    client2, _, _, _, _ = _client(tmp_path / "other", [boom, boom])
    with pytest.raises(av.AlphaVantageError) as caught:
        client2.get_csv("delisted")
    assert "URLError" in str(caught.value) and KEY not in str(caught.value)


def test_json_messages_are_classified_and_scrubbed(tmp_path):
    limit = json.dumps({"Information": f"Our standard API rate limit is 25 requests {KEY}"})
    bad = json.dumps({"Error Message": "Invalid API call."})
    client, _, _, _, _ = _client(tmp_path, [limit.encode(), bad.encode(), b"<html>oops</html>"])
    with pytest.raises(av.AlphaVantageError) as limited:
        client.get_csv("active", "2010-12-31")
    assert limited.value.limited and not limited.value.rejected
    assert KEY not in str(limited.value)
    with pytest.raises(av.AlphaVantageError) as rejected:
        client.get_csv("active", "2009-12-31")
    assert rejected.value.rejected and not rejected.value.limited
    with pytest.raises(av.AlphaVantageError) as other:
        client.get_csv("active", "2011-12-31")
    assert not other.value.rejected and not other.value.limited


def test_plain_text_invalid_date_line_is_a_rejection(tmp_path):
    line = b"Invalid data parameter: please make sure the date parameter is set to 2010-01-01 or later.\r\n"
    client, _, _, _, _ = _client(tmp_path, [line])
    with pytest.raises(av.AlphaVantageError) as caught:
        client.get_csv("active", "2009-12-31")
    assert caught.value.rejected and not caught.value.limited


def test_fetch_listings_caches_skips_cached_and_records_a_manifest(tmp_path):
    client, _, transport, _, _ = _client(tmp_path, [_csv(ROW_B), _csv(ROW_A), _csv(ROW_A)])
    cache = tmp_path / "av"
    outcomes = av.fetch_listings(client, cache, ["2010-12-31", "2011-12-31"])
    assert outcomes == {
        "listing-delisted.csv": "fetched",
        "listing-active-2010-12-31.csv": "fetched",
        "listing-active-2011-12-31.csv": "fetched",
    }
    manifest = json.loads((cache / "manifest.json").read_text())
    assert manifest["listing-delisted.csv"]["rows"] == 1
    assert len(manifest["listing-active-2010-12-31.csv"]["sha256"]) == 64
    sent = len(transport.calls)
    again = av.fetch_listings(client, cache, ["2010-12-31", "2011-12-31"])
    assert set(again.values()) == {"cached"} and len(transport.calls) == sent
    snapshots, delisted = av.load_snapshots(cache)
    assert sorted(snapshots) == ["2010-12-31", "2011-12-31"]
    assert delisted[0]["symbol"] == "BBB"


def test_a_limit_message_stops_the_run_and_a_rejection_is_remembered(tmp_path):
    bad = json.dumps({"Error Message": "Invalid API call."}).encode()
    limit = json.dumps({"Information": "rate limit reached"}).encode()
    client, _, transport, _, _ = _client(tmp_path, [_csv(ROW_B), bad, limit])
    cache = tmp_path / "av"
    outcomes = av.fetch_listings(client, cache, ["2009-12-31", "2010-12-31", "2011-12-31"])
    assert outcomes["listing-delisted.csv"] == "fetched"
    assert outcomes["listing-active-2009-12-31.csv"].startswith("rejected")
    assert outcomes["listing-active-2010-12-31.csv"].startswith("stopped")
    assert "listing-active-2011-12-31.csv" not in outcomes  # never attempted
    assert len(transport.calls) == 3
    # the rejected date is not requested again
    client2, _, transport2, _, _ = _client(tmp_path / "x", [_csv(ROW_A)])
    later = av.fetch_listings(client2, cache, ["2009-12-31", "2011-12-31"])
    assert later["listing-active-2009-12-31.csv"].startswith("rejected")
    assert later["listing-active-2011-12-31.csv"] == "fetched"
    assert len(transport2.calls) == 1


def test_a_snapshot_that_ignores_its_date_is_kept_aside_not_cached(tmp_path):
    today = "NEW,New Inc,NYSE,Stock,2024-01-02,null,Active"
    client, _, _, _, _ = _client(tmp_path, [_csv(today, today, ROW_A)])
    cache = tmp_path / "av"
    outcomes = av.fetch_listings(client, cache, ["2010-12-31"], include_delisted=False)
    assert outcomes["listing-active-2010-12-31.csv"].startswith("rejected")
    assert not (cache / "listing-active-2010-12-31.csv").exists()
    assert (cache / "listing-active-2010-12-31.csv.ignored-date").exists()
    assert av.load_snapshots(cache)[0] == {}


def test_a_few_late_ipo_rows_are_tolerated_and_counted(tmp_path):
    rows = [ROW_A] * 40 + ["NEW,New Inc,NYSE,Stock,2011-03-01,null,Active"]
    client, _, _, _, _ = _client(tmp_path, [_csv(*rows)])
    cache = tmp_path / "av"
    av.fetch_listings(client, cache, ["2010-12-31"], include_delisted=False)
    manifest = json.loads((cache / "manifest.json").read_text())
    assert manifest["listing-active-2010-12-31.csv"]["ipo_after_date"] == 1


def test_a_key_straddling_the_truncation_point_is_masked_before_cutting(tmp_path):
    body = ("x" * 110 + KEY + " trailing").encode()  # the old 120-character cut split the key
    client, _, _, _, _ = _client(tmp_path, [body])
    with pytest.raises(av.AlphaVantageError) as caught:
        client.get_csv("active", "2010-12-31")
    assert "SECRET" not in str(caught.value) and "***" in str(caught.value)


def test_a_header_only_csv_is_not_cached_and_ends_the_run(tmp_path):
    client, _, transport, _, _ = _client(tmp_path, [_csv(), _csv(ROW_A)])
    cache = tmp_path / "av"
    outcomes = av.fetch_listings(client, cache, ["2010-12-31", "2011-12-31"])
    assert outcomes == {"listing-delisted.csv": "stopped: the CSV has a header and no rows"}
    assert not list(cache.glob("listing-*")) and len(transport.calls) == 1


def test_listing_files_are_written_through_a_temp_file(tmp_path):
    client, _, _, _, _ = _client(tmp_path, [_csv(ROW_A)])
    cache = tmp_path / "av"
    av.fetch_listings(client, cache, ["2010-12-31"], include_delisted=False)
    assert sorted(p.name for p in cache.iterdir()) == [
        "listing-active-2010-12-31.csv",
        "manifest.json",
    ]
