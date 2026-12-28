"""Weekly fundamentals refresh: 10-K detection, manifest merge, cursor, lock and thread."""

import fcntl
import json
import threading

import pytest

from hft.ml.earnings import TICKERS_URL, EdgarError
from hft.ml.earnings_sue import MANIFEST, download_companyfacts, read_companyfacts
from hft.portfolio.fundamentals_refresh import (
    FundamentalsRefresher,
    RefreshStopped,
    read_cursor,
    refresh_fundamentals,
)

CIKS = {"AAPL": 320193, "MSFT": 789019}
TICKERS = {"0": {"cik_str": 320193, "ticker": "AAPL"}, "1": {"cik_str": 789019, "ticker": "MSFT"}}


class FakeEdgar:
    """GET-only fake: tickers, submissions (`recent` 10-K dates) and companyfacts docs."""

    def __init__(self, filed, version=1, fail=()):
        self.filed, self.version, self.fail, self.urls = filed, version, set(fail), []

    def get(self, url):
        self.urls.append(url)
        if url == TICKERS_URL:
            return TICKERS
        cik = int(url.rsplit("CIK", 1)[1][:10])
        symbol = next(s for s, c in CIKS.items() if c == cik)
        if "submissions" in url:
            if symbol in self.fail:
                raise EdgarError("503")
            dates = self.filed[symbol]
            return {"filings": {"recent": {"form": ["10-K"] * len(dates), "filingDate": dates}}}
        return {"cik": cik, "version": self.version}


def _seed(root):
    download_companyfacts(list(CIKS), root, FakeEdgar({}, version=1))


def test_refresh_downloads_only_names_with_new_10k(tmp_path):
    _seed(tmp_path)
    client = FakeEdgar({"AAPL": ["2024-11-01"], "MSFT": ["2024-07-30"]}, version=2)
    report = refresh_fundamentals(
        tmp_path, ["AAPL", "MSFT", "NOCIK"], CIKS, client, since="2024-10-01"
    )
    assert report.checked == 2 and report.refreshed == ["AAPL"] and report.failures == []
    assert read_companyfacts(tmp_path, 320193)["version"] == 2  # sha256 re-verified
    assert read_companyfacts(tmp_path, 789019)["version"] == 1
    assert not any("companyfacts/CIK0000789019" in u for u in client.urls)


def test_cursor_written_and_manifest_merged(tmp_path):
    _seed(tmp_path)
    before = json.loads((tmp_path / MANIFEST).read_text())
    client = FakeEdgar({"AAPL": [], "MSFT": ["2024-07-30"]})
    report = refresh_fundamentals(tmp_path, list(CIKS), CIKS, client, since=None)
    assert report.failures == [] and report.refreshed == ["MSFT"]
    after = json.loads((tmp_path / MANIFEST).read_text())
    assert read_cursor(tmp_path) == report.cursor == after["refresh_cursor"]
    assert set(after["sha256"]) == set(before["sha256"])
    _seed(tmp_path)  # a later full download keeps the cursor
    assert read_cursor(tmp_path) == report.cursor


def _set_cursor(root, value):
    path = root / MANIFEST
    manifest = json.loads(path.read_text())
    manifest["refresh_cursor"] = value
    path.write_text(json.dumps(manifest))


def test_failed_submissions_get_keeps_the_old_cursor(tmp_path):
    _seed(tmp_path)
    _set_cursor(tmp_path, "2024-10-01")
    client = FakeEdgar({"AAPL": [], "MSFT": ["2024-11-01"]}, version=2, fail={"AAPL"})
    report = refresh_fundamentals(tmp_path, list(CIKS), CIKS, client, since="2024-10-01")
    assert report.failures == ["AAPL"] and report.refreshed == ["MSFT"]
    assert report.cursor == read_cursor(tmp_path) == "2024-10-01"


class RefetchFails(FakeEdgar):
    def get(self, url):
        if "companyfacts" in url:
            raise EdgarError("503")
        return super().get(url)


def test_failed_refetch_is_a_failure_and_keeps_the_cursor(tmp_path):
    _seed(tmp_path)
    _set_cursor(tmp_path, "2024-10-01")
    client = RefetchFails({"AAPL": ["2024-11-01"], "MSFT": []})
    report = refresh_fundamentals(tmp_path, list(CIKS), CIKS, client, since="2024-10-01")
    assert report.failures == ["AAPL"] and report.refreshed == []
    assert read_cursor(tmp_path) == "2024-10-01"
    assert read_companyfacts(tmp_path, 320193)["version"] == 1  # old document kept


def test_filing_on_the_cursor_day_is_refetched(tmp_path):
    _seed(tmp_path)
    client = FakeEdgar({"AAPL": ["2024-10-01"], "MSFT": ["2024-09-30"]}, version=2)
    report = refresh_fundamentals(tmp_path, list(CIKS), CIKS, client, since="2024-10-01")
    assert report.refreshed == ["AAPL"]


def test_download_companyfacts_waits_for_the_lock(tmp_path):
    with open(tmp_path / ".refresh.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(TimeoutError):
            download_companyfacts(["AAPL"], tmp_path, FakeEdgar({}), lock_timeout=0)
    assert not (tmp_path / MANIFEST).exists()


def test_lock_timeout_reports_failure(tmp_path):
    _seed(tmp_path)
    with open(tmp_path / ".refresh.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(TimeoutError):
            refresh_fundamentals(
                tmp_path, list(CIKS), CIKS, FakeEdgar({}), since=None, lock_timeout=0
            )
    assert read_cursor(tmp_path) is None


def test_refresher_thread_returns_result_or_exception():
    ok = FundamentalsRefresher(lambda x, *, stop: x + 1, 1)
    ok.start()
    ok.join(5)
    assert ok.done and ok.result == 2

    def boom(*, stop):
        raise ValueError("bad")

    bad = FundamentalsRefresher(boom)
    bad.start()
    bad.join(5)
    assert bad.done and isinstance(bad.result, ValueError)


def test_failed_first_download_of_a_due_name_is_a_failure(tmp_path):
    download_companyfacts(["MSFT"], tmp_path, FakeEdgar({}))  # AAPL never cached
    _set_cursor(tmp_path, "2024-10-01")
    client = RefetchFails({"AAPL": ["2024-11-01"], "MSFT": []})
    report = refresh_fundamentals(tmp_path, list(CIKS), CIKS, client, since="2024-10-01")
    assert report.failures == ["AAPL"] and read_cursor(tmp_path) == "2024-10-01"


def test_due_name_without_a_ticker_cik_is_a_failure(tmp_path):
    failed = []
    download_companyfacts(["NOPE"], tmp_path, FakeEdgar({}), refetch=["NOPE"], failed=failed)
    assert failed == ["NOPE"]


def test_stop_request_ends_before_the_next_symbol(tmp_path):
    _seed(tmp_path)
    stop = threading.Event()

    class StopAfterFirst(FakeEdgar):
        def get(self, url):
            stop.set()
            return super().get(url)

    client = StopAfterFirst({"AAPL": [], "MSFT": []})
    with pytest.raises(RefreshStopped):
        refresh_fundamentals(tmp_path, list(CIKS), CIKS, client, since=None, stop=stop)
    assert len([u for u in client.urls if "submissions" in u]) == 1
    assert read_cursor(tmp_path) is None


def test_refresher_thread_is_a_daemon_and_passes_the_stop_event():
    seen = []
    worker = FundamentalsRefresher(lambda *, stop: seen.append(stop) or 3)
    assert worker.thread.daemon
    worker.start()
    worker.stop()
    worker.join(5)
    assert worker.done and worker.result == 3 and isinstance(seen[0], threading.Event)
