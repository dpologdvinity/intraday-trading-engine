"""Panel download, verification, audit and summary tests: fake Tiingo transport, no network."""

import io
import json
import urllib.error
from datetime import date, timedelta

import pyarrow.parquet as pq
import pytest

from hft.ml import tiingo, us_panel

TOKEN = "SECRET-TOKEN-VALUE"


def _days(first: str, count: int) -> list[str]:
    start = date.fromisoformat(first)
    return [(start + timedelta(days=i)).isoformat() for i in range(count)]


def _prices(days: list[str], volumes: list[float] | None = None) -> list[dict]:
    volumes = volumes or [1000.0] * len(days)
    return [
        {
            "date": f"{d}T00:00:00.000Z",
            "open": 10.0,
            "high": 11.0,
            "low": 9.0,
            "close": 10.0 + i * 0.01,
            "volume": volumes[i],
            "adjOpen": 5.0,
            "adjHigh": 5.5,
            "adjLow": 4.5,
            "adjClose": 5.0,
            "adjVolume": 2000.0,
            "divCash": 0.0,
            "splitFactor": 1.0,
        }
        for i, d in enumerate(days)
    ]


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.tiingo.com/x", code, "err", {}, io.BytesIO(b"slow"))


class Router:
    """Answers `/tiingo/daily/<TICKER>/prices` from a dict; records the tickers requested.

    A value that is an exception is raised once per listed count (`fail_first[ticker]`).
    """

    def __init__(self, series: dict[str, list[dict]], fail_first: dict[str, int] | None = None):
        self.series = series
        self.fail_first = dict(fail_first or {})
        self.requested: list[str] = []

    def __call__(self, url, headers):
        ticker = url.split("/tiingo/daily/")[1].split("/")[0]
        self.requested.append(ticker)
        if self.fail_first.get(ticker, 0) > 0:
            self.fail_first[ticker] -= 1
            raise _http_error(429)
        return json.dumps(self.series.get(ticker, [])).encode()


class Clock:
    def __init__(self):
        self.sleeps: list[float] = []

    def time(self):
        return 0.0

    def sleep(self, seconds):
        self.sleeps.append(seconds)


def _client(router: Router, clock: Clock) -> tiingo.TiingoClient:
    return tiingo.TiingoClient(TOKEN, 2.0, transport=router, clock=clock.time, sleep=clock.sleep)


def _universe(*tickers: str, excluded: tuple[str, ...] = (), **overrides: dict) -> dict:
    """A hand-made universe; `overrides` maps a ticker to entry fields that replace the defaults."""

    def entry(ticker: str, in_panel: bool) -> dict:
        return {
            "in_panel": in_panel,
            "exchange": "NYSE",
            "type": "CS",
            "ipo_date": "1999-01-04",
            "delisted": ticker == "DEL",
            "delisted_date": "2015-01-05" if ticker == "DEL" else None,
            "flags": [],
            "av_snapshots": [],
            "tiingo_served": {"start": "1999-01-04", "end": "2026-12-31"},
            "tiingo_shadowed": [],
        } | overrides.get(ticker, {})

    symbols = {t: entry(t, True) for t in tickers} | {t: entry(t, False) for t in excluded}
    return {"window": ["2010-01-01", "2022-12-31"], "symbols": symbols}


def _download(root, universe, router, clock, **options):
    return us_panel.download_panel(
        _client(router, clock), universe, root, sleep=clock.sleep, clock=clock.time, **options
    )


def test_download_stores_files_records_the_window_and_resumes(tmp_path):
    days = _days("2010-01-04", 30)
    router = Router({"AAA": _prices(days), "BBB": _prices(days), "EXC": _prices(days)})
    clock = Clock()
    universe = _universe("AAA", "BBB", excluded=("EXC",))
    manifest = _download(tmp_path, universe, router, clock)
    assert sorted(manifest["symbols"]) == ["AAA", "BBB"]
    assert (manifest["start"], manifest["end"]) == (us_panel.DEFAULT_START, us_panel.DEFAULT_END)
    assert "EXC" not in router.requested  # names outside the panel are never requested
    assert pq.read_table(tmp_path / "AAA.parquet").schema.equals(tiingo.PRICE_SCHEMA)
    assert us_panel.remaining(universe, tmp_path) == []
    again = _download(tmp_path, universe, router, clock)
    assert router.requested == ["AAA", "BBB"] and sorted(again["symbols"]) == ["AAA", "BBB"]


def test_a_new_name_is_the_only_request_on_resume_and_a_new_window_is_refused(tmp_path):
    days = _days("2010-01-04", 10)
    router = Router({t: _prices(days) for t in ("AAA", "BBB", "CCC")})
    clock = Clock()
    _download(tmp_path, _universe("AAA", "BBB"), router, clock)
    router.requested.clear()
    _download(tmp_path, _universe("AAA", "BBB", "CCC"), router, clock)
    assert router.requested == ["CCC"]
    with pytest.raises(ValueError, match="pass refresh"):
        _download(tmp_path, _universe("AAA"), router, clock, end="2024-12-31")
    _download(tmp_path, _universe("AAA"), router, clock, end="2024-12-31", refresh=True)
    assert tiingo.load_manifest(tmp_path)["end"] == "2024-12-31"


def test_limit_requests_only_that_many_names(tmp_path):
    days = _days("2010-01-04", 10)
    router = Router({t: _prices(days) for t in ("AAA", "BBB", "CCC")})
    manifest = _download(tmp_path, _universe("AAA", "BBB", "CCC"), router, Clock(), limit=2)
    assert sorted(manifest["symbols"]) == ["AAA", "BBB"]


def test_names_without_rows_are_recorded_as_skipped_not_failed(tmp_path):
    router = Router({"AAA": _prices(_days("2010-01-04", 10))})
    manifest = _download(tmp_path, _universe("AAA", "GONE"), router, Clock())
    assert manifest["skipped"]["GONE"]["reason"] == "no rows" and not manifest["failed"]


def test_a_burst_of_rate_limit_errors_pauses_then_retries_the_failures(tmp_path):
    days = _days("2010-01-04", 10)
    tickers = tuple(f"T{i:02d}" for i in range(8))
    # the client retries 5 times per request, so 5 failures use up the first attempt of a name
    router = Router(
        {t: _prices(days) for t in tickers}, fail_first={t: tiingo.ATTEMPTS for t in tickers}
    )
    clock = Clock()
    manifest = _download(tmp_path, _universe(*tickers), router, clock, cooldown=600.0, batch=4)
    assert sorted(manifest["symbols"]) == list(tickers) and not manifest["failed"]
    # one pause between the two bad batches, one before the retry round; none after the last batch
    assert clock.sleeps.count(600.0) == 2


def test_no_cooldown_is_slept_when_nothing_follows(tmp_path):
    router = Router({"AAA": _prices(_days("2010-01-04", 10))}, fail_first={"AAA": 10**6})
    clock = Clock()
    _download(tmp_path, _universe("AAA"), router, clock, rounds=1, cooldown=600.0)
    assert 600.0 not in clock.sleeps


def test_persistent_failures_are_reported_after_the_rounds(tmp_path):
    router = Router({"AAA": _prices(_days("2010-01-04", 10))}, fail_first={"AAA": 10**6})
    manifest = _download(tmp_path, _universe("AAA"), router, Clock(), rounds=2, cooldown=1.0)
    assert manifest["failed"]["AAA"]["status"] == 429 and not manifest["symbols"]
    assert us_panel.remaining(_universe("AAA"), tmp_path) == ["AAA"]


def test_verify_finds_tampering_missing_files_and_strays(tmp_path):
    days = _days("2010-01-04", 10)
    router = Router({t: _prices(days) for t in ("AAA", "BBB", "CCC")})
    _download(tmp_path, _universe("AAA", "BBB", "CCC"), router, Clock())
    assert us_panel.verify_panel(tmp_path)["problems"] == []
    (tmp_path / "BBB.parquet").write_bytes(b"not parquet")
    (tmp_path / "CCC.parquet").unlink()
    (tmp_path / "ZZZ.parquet").write_bytes(b"x")
    (tmp_path / ".AAA.parquet.tmp").write_bytes(b"x")
    verdict = us_panel.verify_panel(tmp_path)
    assert {p.split(":")[0] for p in verdict["problems"]} == {"BBB", "CCC"}
    assert verdict["orphans"] == ["ZZZ.parquet"] and verdict["temporary"] == [".AAA.parquet.tmp"]


def _stored(tmp_path, days, volumes):
    table = tiingo.rows_to_table(_prices(days, volumes))
    path = tmp_path / "X.parquet"
    pq.write_table(table, path)
    return path


def test_audit_finds_the_stale_zero_volume_tail_gaps_and_bad_closes(tmp_path):
    days = _days("2012-01-02", 40)
    volumes = [500.0] * 30 + [0.0] * 10  # the last ten rows repeat the last close, no trading
    path = _stored(tmp_path, days, volumes)
    facts = us_panel.audit_file(path, None, ("2010-01-01", "2022-12-31"))
    assert facts["rows"] == 40 and facts["rows_in_window"] == 40
    assert facts["last_volume_date"] == days[29] and facts["stale_tail_rows"] == 10
    assert facts["zero_volume_rows"] == 10 and facts["max_gap_days"] == 1
    assert facts["nonpositive_close_rows"] == 0 and facts["hidden_history_present"] is None
    gapped = _stored(tmp_path, days[:10] + _days("2013-01-01", 5), [1.0] * 15)
    assert us_panel.audit_file(gapped, None, ("2010-01-01", "2022-12-31"))["gaps_over_30_days"] == 1


def test_audit_reports_rows_inside_the_window_only_and_handles_empty_files(tmp_path):
    days = _days("2009-06-01", 20) + _days("2011-03-01", 5)
    facts = us_panel.audit_file(_stored(tmp_path, days, None), None, ("2010-01-01", "2022-12-31"))
    assert facts["rows"] == 25 and facts["rows_in_window"] == 5
    empty = tmp_path / "E.parquet"
    pq.write_table(tiingo.rows_to_table([]), empty)
    assert us_panel.audit_file(empty, None, ("2010-01-01", "2022-12-31")) == {
        "rows": 0,
        "rows_in_window": 0,
    }


def test_audit_checks_whether_the_hidden_holders_history_is_in_the_file(tmp_path):
    entry = {
        "tiingo_served": {"start": "2021-03-16", "end": "2022-12-23"},
        "tiingo_shadowed": [{"exchange": "NYSE", "start": "2010-01-01", "end": "2018-06-08"}],
    }
    served_only = _stored(tmp_path, _days("2021-03-16", 60), None)
    assert (
        us_panel.audit_file(served_only, entry, ("2010-01-01", "2022-12-31"))[
            "hidden_history_present"
        ]
        is False
    )
    both = _stored(tmp_path, _days("2014-01-02", 60) + _days("2021-03-16", 60), None)
    assert (
        us_panel.audit_file(both, entry, ("2010-01-01", "2022-12-31"))["hidden_history_present"]
        is True
    )


def test_summary_counts_by_exchange_type_decade_delisting_and_failures(tmp_path):
    days = _days("2010-01-04", 30)
    router = Router({"AAA": _prices(days), "DEL": _prices(days, [10.0] * 20 + [0.0] * 10)})
    clock = Clock()
    universe = _universe("AAA", "DEL", "GONE", "BAD")
    router.fail_first["BAD"] = 10**6
    _download(tmp_path, universe, router, clock, rounds=1, cooldown=1.0)
    audit = us_panel.audit_panel(tmp_path, universe)
    summary = us_panel.panel_summary(tmp_path, universe, audit)
    assert (
        summary["panel_names"] == 4
        and summary["stored"] == 2
        and summary["not_yet_downloaded"] == 1  # BAD; GONE is settled as skipped
    )
    assert summary["skipped"] == {"no rows": 1}
    assert summary["failed"]["count"] == 1 and summary["failed"]["by_status"] == {"429": 1}
    assert summary["stored_by_exchange"] == {"NYSE": 2} and summary["stored_by_type"] == {"CS": 2}
    assert summary["stored_by_decade"] == {"1990s": 2}
    assert summary["stored_delisted"] == {
        "delisted": 1,
        "share": 0.5,
        "by_window_end": 1,
        "after_window": 0,
    }
    assert summary["rows"] == 60 and summary["audit"]["stale_tail_names"] == 1
    assert summary["audit"]["stale_tail_rows"] == 10 and summary["audit"]["no_rows_in_window"] == 0
    us_panel.write_reports(tmp_path, audit=audit, summary=summary)
    assert json.loads((tmp_path / "summary.json").read_text())["stored"] == 2
    assert (
        json.loads((tmp_path / "audit.json").read_text())["symbols"]["DEL"]["stale_tail_rows"] == 10
    )


def test_the_token_never_reaches_the_manifest_or_the_reports(tmp_path):
    router = Router({"AAA": _prices(_days("2010-01-04", 10))}, fail_first={"BBB": 10**6})
    universe = _universe("AAA", "BBB")
    _download(tmp_path, universe, router, Clock(), rounds=1, cooldown=1.0)
    audit = us_panel.audit_panel(tmp_path, universe)
    us_panel.write_reports(
        tmp_path, audit=audit, summary=us_panel.panel_summary(tmp_path, universe, audit)
    )
    for path in tmp_path.glob("*.json"):
        assert TOKEN not in path.read_text()


def test_a_refresh_into_a_new_window_leaves_no_old_window_entry_behind(tmp_path):
    days = _days("2010-01-04", 10)
    router = Router({t: _prices(days) for t in ("AAA", "BBB", "CCC")})
    clock = Clock()
    universe = _universe("AAA", "BBB", "CCC")
    _download(tmp_path, universe, router, clock)  # the default window
    router.fail_first = {"BBB": 10**6}  # BBB cannot be refreshed
    _download(
        tmp_path, universe, router, clock, end="2024-12-31", refresh=True, rounds=2, cooldown=1.0
    )
    manifest = tiingo.load_manifest(tmp_path)
    assert manifest["end"] == "2024-12-31" and sorted(manifest["symbols"]) == ["AAA", "CCC"]
    assert us_panel.remaining(universe, tmp_path) == ["BBB"]  # never treated as done
    router.fail_first, router.requested = {}, []
    _download(tmp_path, universe, router, clock, end="2024-12-31")  # the next plain run
    assert router.requested == ["BBB"]
    with pytest.raises(ValueError, match="pass refresh"):  # the old window is now refused
        _download(tmp_path, universe, router, clock)


def test_transient_failures_are_retried_under_refresh_too(tmp_path):
    days = _days("2010-01-04", 10)
    router = Router({t: _prices(days) for t in ("AAA", "BBB")})
    clock = Clock()
    universe = _universe("AAA", "BBB")
    _download(tmp_path, universe, router, clock)
    router.fail_first = {"BBB": tiingo.ATTEMPTS}  # fails once, then answers
    manifest = _download(tmp_path, universe, router, clock, refresh=True, cooldown=5.0)
    assert sorted(manifest["symbols"]) == ["AAA", "BBB"] and not manifest["failed"]


def test_an_interrupted_refresh_resumes_in_the_new_window_only(tmp_path):
    days = _days("2010-01-04", 10)
    router = Router({t: _prices(days) for t in ("AAA", "BBB", "CCC")})
    clock = Clock()
    universe = _universe("AAA", "BBB", "CCC")
    _download(tmp_path, universe, router, clock)
    _download(tmp_path, universe, router, clock, end="2024-12-31", refresh=True, limit=1)
    assert sorted(tiingo.load_manifest(tmp_path)["symbols"]) == ["AAA"]
    router.requested.clear()
    _download(tmp_path, universe, router, clock, end="2024-12-31")
    assert router.requested == ["BBB", "CCC"]
    with pytest.raises(ValueError, match="pass refresh"):
        _download(tmp_path, universe, router, clock)


def test_skipped_names_are_settled_until_retry_skipped_is_asked_for(tmp_path):
    days = _days("2010-01-04", 10)
    router = Router({"AAA": _prices(days)})
    clock = Clock()
    universe = _universe("AAA", "GONE")
    _download(tmp_path, universe, router, clock)
    assert us_panel.remaining(universe, tmp_path) == []  # GONE answered "no rows": settled
    assert us_panel.remaining(universe, tmp_path, retry_skipped=True) == ["GONE"]
    router.requested.clear()
    _download(tmp_path, universe, router, clock)
    assert router.requested == []
    router.series["GONE"] = _prices(days)  # the answer changed
    _download(tmp_path, universe, router, clock, retry_skipped=True)
    manifest = tiingo.load_manifest(tmp_path)
    assert (
        router.requested == ["GONE"] and "GONE" in manifest["symbols"] and not manifest["skipped"]
    )


def test_failures_and_skips_of_a_batch_without_any_success_still_reach_the_manifest(tmp_path):
    days = _days("2010-01-04", 10)
    router = Router({"AAA": _prices(days)}, fail_first={"BBB": 10**6})
    clock = Clock()
    _download(tmp_path, _universe("AAA"), router, clock)  # the manifest file exists now
    _download(tmp_path, _universe("AAA", "BBB", "GONE"), router, clock, rounds=1, cooldown=1.0)
    saved = json.loads((tmp_path / "manifest.json").read_text())  # read from disk, not memory
    assert "BBB" in saved["failed"] and "GONE" in saved["skipped"]


def test_audit_counts_trading_after_the_delisting_date(tmp_path):
    days = _days("2012-01-02", 40)
    volumes = [500.0] * 30 + [0.0] * 5 + [300.0] * 5  # trading resumes after a quiet stretch
    path = _stored(tmp_path, days, volumes)
    facts = us_panel.audit_file(path, {"delisted_date": days[20]}, ("2010-01-01", "2022-12-31"))
    # bars after days[20] + 7 days start at index 28; traded rows there: 28, 29 and 35..39
    assert facts["traded_after_delisting_rows"] == 2 + 5
    assert "traded_after_delisting_rows" not in us_panel.audit_file(
        path, {}, ("2010-01-01", "2022-12-31")
    )


def test_snapshot_bar_coverage_counts_listed_names_with_bars_near_the_date(tmp_path):
    days = _days("2010-01-04", 30)
    router = Router({"AAA": _prices(days), "BBB": _prices(_days("2014-03-03", 30))})
    universe = _universe(
        "AAA",
        "BBB",
        "MISS",
        AAA={"av_snapshots": ["2010-01-04", "2013-12-31"]},
        BBB={"av_snapshots": ["2010-01-04", "2014-03-05"]},
        MISS={"av_snapshots": ["2010-01-04"]},
    )
    _download(tmp_path, universe, router, Clock())
    coverage = us_panel.snapshot_bar_coverage(tmp_path, universe)
    # 2010-01-04: AAA has bars, BBB (starts 2014) and MISS (no file) do not
    assert coverage["2010-01-04"] == {"listed": 3, "with_bars": 1, "share": round(1 / 3, 4)}
    assert coverage["2013-12-31"] == {"listed": 1, "with_bars": 0, "share": 0.0}
    assert coverage["2014-03-05"] == {"listed": 1, "with_bars": 1, "share": 1.0}


def test_summary_separates_names_the_served_row_explains_from_the_rest(tmp_path):
    router = Router({"AAA": _prices(_days("2010-01-04", 10))})
    universe = _universe(
        "AAA",
        "SHDW",
        "DEL",
        SHDW={"flags": ["tiingo_served_outside_window"]},
    )
    _download(tmp_path, universe, router, Clock())
    block = us_panel.panel_summary(tmp_path, universe)["no_rows"]
    assert block["total"] == 2 and block["served_row_outside_window"] == 1
    assert block["no_prices_at_tiingo"] == 1 and block["no_prices_delisted"] == 1
    assert block["no_prices_examples"] == ["DEL"]


def test_audit_marks_names_that_stopped_trading_before_the_window_end(tmp_path):
    window = ("2010-01-01", "2022-12-31")
    early = _stored(tmp_path, _days("2012-01-02", 40), None)
    assert us_panel.audit_file(early, None, window)["stopped_before_window_end"] is True
    late = _stored(tmp_path, _days("2022-12-01", 30), None)  # bars until 2022-12-30
    assert us_panel.audit_file(late, None, window)["stopped_before_window_end"] is False
    silent = _stored(tmp_path, _days("2022-12-01", 5), [0.0] * 5)  # never traded
    assert us_panel.audit_file(silent, None, window)["stopped_before_window_end"] is None
