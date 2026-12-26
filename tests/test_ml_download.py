from datetime import UTC, date, datetime

import pytest

from hft.calendar import SessionWindow
from hft.ml.download import download_bars, read_bars

NS = 1_000_000_000


def _ns(text):
    return int(datetime.fromisoformat(text).timestamp()) * NS


def _stamp(text):
    return datetime.fromisoformat(text).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _bar(text, price=100.0):
    return {
        "t": _stamp(text),
        "o": price,
        "h": price,
        "l": price,
        "c": price,
        "v": 10,
        "vw": price,
        "n": 3,
    }


WINDOWS = [
    SessionWindow("2016-11-25", _ns("2016-11-25T09:30:00-05:00"), _ns("2016-11-25T13:00:00-05:00")),
    SessionWindow("2016-11-28", _ns("2016-11-28T09:30:00-05:00"), _ns("2016-11-28T16:00:00-05:00")),
    SessionWindow("2017-01-03", _ns("2017-01-03T09:30:00-05:00"), _ns("2017-01-03T16:00:00-05:00")),
]


class FakeClient:
    def __init__(self, pages, fail_years=()):
        self.pages, self.fail_years, self.calls = pages, set(fail_years), []

    def get(self, url, params):
        year = int(params["start"][:4])
        self.calls.append((url, year, params.get("page_token"), params["start"]))
        if year in self.fail_years:
            self.fail_years.discard(year)
            raise RuntimeError("network down")
        if params["start"][:4] != params["end"][:4]:  # a request across a year boundary
            rows = [b for pages in self.pages.values() for page in pages for b in page]
            rows = [b for b in rows if params["start"] <= b["t"] <= params["end"]]
            return {"bars": rows, "next_page_token": None}
        pages = self.pages.get(year, [[]])
        index = int(params.get("page_token") or 0)
        token = str(index + 1) if index + 1 < len(pages) else None
        rows = [b for b in pages[index] if params["start"] <= b["t"] <= params["end"]]
        return {"bars": rows, "next_page_token": token}


MINUTES = {
    2016: [
        [_bar("2016-11-25T08:00:00-05:00"), _bar("2016-11-25T09:30:00-05:00")],  # pre-market
        [
            _bar("2016-11-25T12:59:00-05:00"),
            _bar("2016-11-25T13:30:00-05:00"),  # after 13:00
            _bar("2016-11-28T15:59:00-05:00"),
            _bar("2016-11-28T16:30:00-05:00"),
        ],
    ],
    2017: [[_bar("2017-01-03T09:30:00-05:00"), _bar("2017-01-03T09:31:00-05:00")]],
}


def _download(client, root):
    return download_bars(
        "NVDA", "1Min", date(2016, 1, 4), date(2017, 1, 3), root, client=client, windows=WINDOWS
    )


def test_minute_bars_keep_regular_session_minutes_across_pages(tmp_path):
    _download(FakeClient(MINUTES), tmp_path)
    table = read_bars(tmp_path, "1Min", "NVDA")
    times = table.column("t").to_pylist()
    assert times == sorted(times) and len(set(times)) == len(times)
    expected = [
        "2016-11-25T09:30:00-05:00",
        "2016-11-25T12:59:00-05:00",
        "2016-11-28T15:59:00-05:00",
        "2017-01-03T09:30:00-05:00",
        "2017-01-03T09:31:00-05:00",
    ]
    assert times == [_ns(t) for t in expected]  # extended hours and the half-day's 13:30 dropped


def test_an_interrupted_download_resumes_without_refetching_finished_years(tmp_path):
    client = FakeClient(MINUTES, fail_years={2017})
    with pytest.raises(RuntimeError):
        _download(client, tmp_path)
    assert (tmp_path / "1Min" / "NVDA" / "2016.parquet").exists()
    assert not (tmp_path / "1Min" / "NVDA" / "2017.parquet").exists()
    client.calls.clear()
    _download(client, tmp_path)
    refetched = {
        year
        for _, year, _, start in client.calls
        if start.endswith("01-01T05:00:00Z") or start.startswith("2016-01-04")
    }
    assert refetched == {2017}  # 2016 was complete; only its last week was probed
    assert len(read_bars(tmp_path, "1Min", "NVDA")) == 5


def test_daily_bars_are_kept_whole(tmp_path):
    pages = {
        2016: [[_bar("2016-11-25T00:00:00-05:00")]],
        2017: [[_bar("2017-01-03T00:00:00-05:00")]],
    }
    download_bars(
        "SPY",
        "1Day",
        date(2016, 1, 4),
        date(2017, 1, 3),
        tmp_path,
        client=FakeClient(pages),
        windows=WINDOWS,
    )
    assert len(read_bars(tmp_path, "1Day", "SPY")) == 2


def test_a_year_downloaded_only_partway_is_completed_on_the_next_run(tmp_path):
    client = FakeClient(MINUTES)
    download_bars(
        "NVDA",
        "1Min",
        date(2016, 1, 4),
        date(2016, 11, 25),
        tmp_path,
        client=client,
        windows=WINDOWS,
    )
    _download(FakeClient(MINUTES), tmp_path)  # now through 2017-01-03
    assert len(read_bars(tmp_path, "1Min", "NVDA")) == 5


def test_changed_adjustments_trigger_a_full_redownload(tmp_path):
    _download(FakeClient(MINUTES), tmp_path)
    halved = {
        year: [
            [{**bar, "o": 50.0, "h": 50.0, "l": 50.0, "c": 50.0, "vw": 50.0} for bar in page]
            for page in pages
        ]
        for year, pages in MINUTES.items()
    }
    client = FakeClient(halved)  # a new split or dividend re-adjusted all history
    _download(client, tmp_path)
    assert any(start.startswith("2016-01") for _, _, _, start in client.calls)
    assert set(read_bars(tmp_path, "1Min", "NVDA").column("c").to_pylist()) == {50.0}


def test_the_live_calendar_refresh_keeps_earlier_sessions(tmp_path):
    """The live picker's morning refresh replaced the 2016-2026 calendar with its
    84 recent sessions, which emptied every news feature before them."""
    from hft.ml.download import load_calendar, save_calendar, update_calendar

    old = [SessionWindow(f"2016-01-0{d}", d, d + 1) for d in (4, 5)]
    save_calendar(tmp_path, old)
    update_calendar(
        tmp_path, [SessionWindow("2016-01-05", 50, 60), SessionWindow("2026-10-19", 7, 8)]
    )
    assert [(w.session_id, w.open_ns) for w in load_calendar(tmp_path)] == [
        ("2016-01-04", 4),
        ("2016-01-05", 50),
        ("2026-10-19", 7),
    ]


# --- unadjusted (raw) daily bars for the cost floor -------------------------------------


class RecordingClient(FakeClient):
    """FakeClient that also keeps every query's parameters."""

    def __init__(self, pages, fail_years=()):
        super().__init__(pages, fail_years)
        self.params = []

    def get(self, url, params):
        self.params.append(dict(params))
        return super().get(url, params)


RAW_PAGES = {
    2016: [[_bar("2016-11-25T00:00:00-05:00", 400.0), _bar("2016-11-28T00:00:00-05:00", 404.0)]],
    2017: [[_bar("2017-01-03T00:00:00-05:00", 410.0)]],
}


def _raw(root, client, symbols=("ZZZZ",), **kwargs):
    from hft.ml.download import download_raw_daily

    return download_raw_daily(
        root, symbols, client=client, log=lambda *_: None, end=date(2017, 1, 3), **kwargs
    )


def test_raw_daily_writes_same_schema_under_1DayRaw(tmp_path):
    from hft.ml.download import RAW_TIMEFRAME_DIR, SCHEMA

    assert RAW_TIMEFRAME_DIR == "1DayRaw"
    rows = _raw(tmp_path, RecordingClient(RAW_PAGES))
    assert rows == {"ZZZZ": 3}
    folder = tmp_path / "1DayRaw" / "ZZZZ"
    assert sorted(p.name for p in folder.iterdir()) == [
        "2016.json",
        "2016.parquet",
        "2017.json",
        "2017.parquet",
    ]
    table = read_bars(tmp_path, "1DayRaw", "ZZZZ")
    assert table.schema == SCHEMA
    assert table.column("c").to_pylist() == [400.0, 404.0, 410.0]
    assert not (tmp_path / "1Day").exists()


def test_raw_daily_requests_adjustment_raw(tmp_path):
    client = RecordingClient(RAW_PAGES)
    _raw(tmp_path, client)
    assert client.params and {p["adjustment"] for p in client.params} == {"raw"}
    assert {p["timeframe"] for p in client.params} == {"1Day"}


def test_adjusted_downloads_still_request_adjustment_all(tmp_path):
    client = RecordingClient(RAW_PAGES)
    download_bars(
        "SPY", "1Day", date(2016, 1, 4), date(2017, 1, 3), tmp_path, client=client, windows=WINDOWS
    )
    assert {p["adjustment"] for p in client.params} == {"all"}


def test_raw_daily_refreshes_only_last_year(tmp_path):
    _raw(tmp_path, RecordingClient(RAW_PAGES))
    second = RecordingClient(RAW_PAGES)
    assert _raw(tmp_path, second) == {"ZZZZ": 3}
    assert {int(p["start"][:4]) for p in second.params} == {2017}  # 2016 was complete
    assert len(read_bars(tmp_path, "1DayRaw", "ZZZZ")) == 3


def test_raw_daily_regenerates_manifest_when_present(tmp_path, monkeypatch):
    from hft.ml import download as module
    from hft.ml.datasets import data_fingerprint, write_data_manifest

    module.save_calendar(tmp_path, WINDOWS)
    write_data_manifest(tmp_path)
    client = RecordingClient(RAW_PAGES)
    monkeypatch.setattr(module, "ReadOnlyClient", lambda: client)
    monkeypatch.setattr("hft.cli._read_credentials", lambda: None)
    argv = ["--raw-daily", "--root", str(tmp_path), "--symbols", "AAPL", "--end", "2017-01-03"]
    assert module.main(argv) == 0
    assert (tmp_path / "1DayRaw" / "AAPL" / "2017.parquet").exists()
    assert len(data_fingerprint(tmp_path)) == 64  # raises if the manifest were stale


def test_raw_daily_reports_symbols_outside_the_universe(tmp_path, monkeypatch, capsys):
    from hft.ml import download as module

    client = RecordingClient(RAW_PAGES)
    monkeypatch.setattr(module, "ReadOnlyClient", lambda: client)
    monkeypatch.setattr("hft.cli._read_credentials", lambda: None)
    argv = ["--raw-daily", "--root", str(tmp_path), "--symbols", "AAPL", "NOPE", "ZZ"]
    assert module.main([*argv, "--end", "2017-01-03"]) == 0
    out = capsys.readouterr().out
    assert "skipped 2 tickers outside the universe: NOPE, ZZ" in out
    assert (tmp_path / "1DayRaw" / "AAPL" / "2017.parquet").exists()  # the rest still runs
    assert not (tmp_path / "1DayRaw" / "NOPE").exists()


def test_temporary_files_are_unique_to_the_process(tmp_path):
    import os

    from hft.ml.download import temporary_path

    path = tmp_path / "1Day" / "AAPL" / "2024.parquet"
    assert temporary_path(path) == path.with_name(f"2024.parquet.{os.getpid()}.tmp")
    assert temporary_path(path).parent == path.parent  # same filesystem: os.replace is atomic


def test_a_second_refresher_waits_for_the_refresh_lock(tmp_path):
    import threading
    import time

    from hft.ml.download import refresh_lock

    order, first_in = [], threading.Event()

    def first():
        with refresh_lock(tmp_path):
            first_in.set()
            time.sleep(0.3)
            order.append("first done")

    def second():
        first_in.wait()
        with refresh_lock(tmp_path):
            order.append("second in")

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert order == ["first done", "second in"]


def test_a_refresher_gives_up_on_a_busy_lock_after_its_bound(tmp_path):
    from hft.ml.download import refresh_lock

    now = [0.0]
    with refresh_lock(tmp_path) as first:
        assert first
        waits = []

        def sleep(seconds):
            waits.append(seconds)
            now[0] += seconds

        with refresh_lock(tmp_path, 5.0, clock=lambda: now[0], sleep=sleep) as second:
            assert second is False
        assert sum(waits) == 5.0  # waited the whole bound, then gave up
    with refresh_lock(tmp_path, 0.0) as again:
        assert again  # released: the next refresher gets it at once


class BroadClient(RecordingClient):
    """Serves daily bars for some tickers, 404 for GONE and an empty answer for EMPTY."""

    def get(self, url, params):
        from hft.history import HistoryError

        if "/stocks/GONE/" in url:
            raise HistoryError("history HTTP 404; access unavailable")
        if "/stocks/DENIED/" in url:
            raise HistoryError("history HTTP 403; access unavailable")
        if "/stocks/EMPTY/" in url:
            return {"bars": [], "next_page_token": None}
        return super().get(url, params)


def _broad_argv(tmp_path, *extra, raw=False):
    names = tmp_path / "names.txt"
    names.write_text("# broad\nNEWCO\nGONE\nEMPTY\nAAPL\n" + "".join(f"NEW{c}\n" for c in "ABCDEF"))
    head = ["--raw-daily"] if raw else ["--timeframe", "1Day"]
    return [
        *head,
        "--root",
        str(tmp_path / "root"),
        "--symbols-file",
        str(names),
        "--end",
        "2017-01-03",
        *extra,
    ]


@pytest.mark.parametrize("raw", [False, True])
def test_outside_universe_tickers_download_and_dead_ones_are_skipped(
    tmp_path, monkeypatch, capsys, raw
):
    from hft.ml import download as module

    client = BroadClient(RAW_PAGES)
    monkeypatch.setattr(module, "ReadOnlyClient", lambda: client)
    monkeypatch.setattr("hft.cli._read_credentials", lambda: None)
    monkeypatch.setattr(module, "_calendar", lambda *_: (WINDOWS, None))
    calls = []
    monkeypatch.setattr(module, "_refresh_manifest", lambda root: calls.append(root))
    folder = "1DayRaw" if raw else "1Day"
    argv = _broad_argv(tmp_path, "--allow-outside-universe", raw=raw)
    assert module.main(argv) == 0  # 2 of 8 outside tickers skipped is tolerated
    out = capsys.readouterr().out
    root = tmp_path / "root" / folder
    assert (root / "NEWCO" / "2017.parquet").exists()
    assert (root / "AAPL" / "2017.parquet").exists()
    assert out.count("GONE   skipped") == 1 and out.count("EMPTY  skipped: no data") == 1
    assert len(calls) == 1  # manifest refreshed once, at the end
    assert not (root / "GONE").exists() and not (root / "EMPTY").exists()  # no trace


def test_without_the_flag_outside_tickers_are_still_skipped(tmp_path, monkeypatch, capsys):
    from hft.ml import download as module

    monkeypatch.setattr(module, "ReadOnlyClient", lambda: BroadClient(RAW_PAGES))
    monkeypatch.setattr("hft.cli._read_credentials", lambda: None)
    monkeypatch.setattr(module, "_calendar", lambda *_: (WINDOWS, None))
    assert module.main(_broad_argv(tmp_path)) == 0
    assert "skipped 9 tickers outside the universe" in capsys.readouterr().out
    assert not (tmp_path / "root" / "1Day" / "NEWCO").exists()


def test_symbol_options_are_exclusive_and_the_flag_needs_a_list(tmp_path, monkeypatch):
    from hft.ml import download as module

    monkeypatch.setattr("hft.cli._read_credentials", lambda: None)
    with pytest.raises(SystemExit):
        module.main(["--timeframe", "1Day", "--symbols", "AAPL", "--symbols-file", "x.txt"])
    with pytest.raises(SystemExit):
        module.main(["--timeframe", "1Day", "--allow-outside-universe"])


def _setup(module, monkeypatch, client):
    monkeypatch.setattr(module, "ReadOnlyClient", lambda: client)
    monkeypatch.setattr("hft.cli._read_credentials", lambda: None)
    monkeypatch.setattr(module, "_calendar", lambda *_: (WINDOWS, None))


@pytest.mark.parametrize("raw", [False, True])
def test_an_auth_error_aborts_instead_of_skipping(tmp_path, monkeypatch, raw):
    from hft.history import HistoryError
    from hft.ml import download as module

    _setup(module, monkeypatch, BroadClient(RAW_PAGES))
    names = tmp_path / "n.txt"
    names.write_text("DENIED\n")
    head = ["--raw-daily"] if raw else ["--timeframe", "1Day"]
    argv = [
        *head,
        "--root",
        str(tmp_path / "r"),
        "--symbols-file",
        str(names),
        "--end",
        "2017-01-03",
    ]
    with pytest.raises(HistoryError, match="403"):
        module.main([*argv, "--allow-outside-universe"])


@pytest.mark.parametrize("raw", [False, True])
def test_a_run_that_skips_most_outside_tickers_exits_nonzero(tmp_path, monkeypatch, capsys, raw):
    from hft.ml import download as module

    _setup(module, monkeypatch, BroadClient(RAW_PAGES))
    refreshed = []
    monkeypatch.setattr(module, "_refresh_manifest", lambda root: refreshed.append(root))
    names = tmp_path / "n.txt"
    names.write_text("GONE\nEMPTY\n")
    head = ["--raw-daily"] if raw else ["--timeframe", "1Day"]
    argv = [
        *head,
        "--root",
        str(tmp_path / "r"),
        "--symbols-file",
        str(names),
        "--end",
        "2017-01-03",
    ]
    assert module.main([*argv, "--allow-outside-universe"]) == 1
    assert "2 of 2 tickers outside the universe had no data" in capsys.readouterr().out
    assert len(refreshed) == 1
