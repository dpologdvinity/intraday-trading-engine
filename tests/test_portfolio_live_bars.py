"""Live daily bars: loader through yesterday, today's open row and the morning refresh."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hft.ideas.signals import Bars
from hft.ml.download import SCHEMA
from hft.portfolio.live_bars import load_live_bars, refresh_daily, with_today_open
from hft.portfolio.sleeve import SleeveView

NS = 1_000_000_000


def _ns(day: str) -> int:
    """Midnight New York time is 05:00 UTC in January; the loader maps it back to `day`."""
    return int(datetime.fromisoformat(f"{day}T05:00:00").replace(tzinfo=UTC).timestamp()) * NS


def _write(root: Path, folder: str, symbol: str, rows: list[tuple[str, float]]) -> None:
    """One `<YEAR>.parquet` per year in the layout `read_bars` expects (o=h=l=c=price)."""
    by_year: dict[str, list[tuple[str, float]]] = {}
    for day, price in rows:
        by_year.setdefault(day[:4], []).append((day, price))
    target = root / folder / symbol
    target.mkdir(parents=True, exist_ok=True)
    for year, items in by_year.items():
        table = pa.table(
            {
                "t": [_ns(d) for d, _ in items],
                **{k: [p for _, p in items] for k in "ohlc"},
                "v": [1000.0] * len(items),
                "vw": [p for _, p in items],
                "n": [5] * len(items),
            },
            schema=SCHEMA,
        )
        pq.write_table(table, target / f"{year}.parquet")


def test_load_live_bars_reads_through_date_and_fills_factors(tmp_path):
    days = ["2024-01-02", "2024-01-03", "2024-01-04"]
    _write(tmp_path, "1Day", "AAA", [(d, 50.0 + i) for i, d in enumerate(days)])
    _write(tmp_path, "1Day", "BBB", [(d, 20.0) for d in days[1:]])  # listed a day later
    _write(tmp_path, "1DayRaw", "AAA", [(d, 100.0 + 2 * i) for i, d in enumerate(days)])
    bars = load_live_bars(tmp_path, ["AAA", "BBB"], through="2024-01-03")
    assert list(bars.dates) == ["2024-01-02", "2024-01-03"]  # 2024-01-04 is after `through`
    assert bars.symbols == ("AAA", "BBB")
    assert bars.closes[:, 0].tolist() == [50.0, 51.0]
    assert np.isnan(bars.closes[0, 1]) and bars.closes[1, 1] == 20.0
    assert bars.factors is not None and bars.factors.shape == bars.closes.shape
    assert bars.factors[:, 0].tolist() == [2.0, 102.0 / 51.0]  # raw close / adjusted close
    assert np.isfinite(bars.factors).all()


def test_load_live_bars_without_raw_has_no_factors_and_missing_root_raises(tmp_path):
    _write(tmp_path, "1Day", "AAA", [("2024-01-02", 50.0)])
    assert load_live_bars(tmp_path, ["AAA"], through="2024-01-02").factors is None
    with pytest.raises(FileNotFoundError):
        load_live_bars(tmp_path / "elsewhere", ["AAA"], through="2024-01-02")
    with pytest.raises(FileNotFoundError):
        load_live_bars(tmp_path, ["AAA"], through="2023-12-31")


def test_load_live_bars_is_not_split_guarded_but_documented(tmp_path):
    _write(tmp_path, "1Day", "AAA", [("2024-12-31", 50.0), ("2025-06-02", 55.0)])
    bars = load_live_bars(tmp_path, ["AAA"], through="2025-06-02")
    assert bars.dates[-1] == "2025-06-02" and bars.closes[-1, 0] == 55.0  # a reserved-era row
    import hft.portfolio.live_bars as module

    assert "LIVE-ONLY" in module.__doc__ and "load_bars" in module.__doc__
    assert "NOT split-guarded" in load_live_bars.__doc__
    assert "hft.ideas.harness.load_bars" in load_live_bars.__doc__


def _bars(with_factors: bool = True) -> Bars:
    c = np.array([[10.0, 20.0], [11.0, 21.0]])
    return Bars(
        np.array(["2024-01-02", "2024-01-03"]),
        c - 0.5,
        c + 1,
        c - 1,
        c,
        np.full((2, 2), 100.0),
        ("AAA", "BBB"),
        np.array([[1.0, 2.0], [1.5, 2.5]]) if with_factors else None,
    )


def test_with_today_open_appends_causal_row():
    bars = with_today_open(_bars(), {"AAA": 12.0, "ZZZ": 1.0}, "2024-01-04")
    assert list(bars.dates) == ["2024-01-02", "2024-01-03", "2024-01-04"]
    assert bars.opens[-1].tolist()[0] == 12.0 and np.isnan(bars.opens[-1, 1])  # BBB missing
    for field in (bars.closes, bars.highs, bars.lows, bars.volumes):
        assert np.isnan(field[-1]).all()
        assert np.isfinite(field[:-1]).all()
    assert bars.factors is not None and bars.factors[-1].tolist() == [1.5, 2.5]
    view = SleeveView(bars, len(bars.dates) - 1)
    assert view.opens[-1, 0] == 12.0 and np.isnan(view.closes[-1]).all()  # today's open only
    assert view.closes[-2].tolist() == [11.0, 21.0]  # closes run through yesterday
    with pytest.raises(ValueError):
        with_today_open(_bars(), {}, "2024-01-03")
    assert with_today_open(_bars(False), {"AAA": 1.0}, "2024-01-04").factors is None


class _Client:
    """Fake read-only client: two sessions per symbol, raw prices are 2x the adjusted ones."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def get(self, url: str, params: dict) -> dict:
        symbol = url.split("/stocks/")[1].split("/")[0]
        self.calls.append((symbol, params["timeframe"] + ":" + params["adjustment"]))
        price = 100.0 * (2 if params["adjustment"] == "raw" else 1)
        stamps = ["2024-01-03T05:00:00Z", "2024-01-04T05:00:00Z"]
        bars = [
            {"t": s, "o": price, "h": price, "l": price, "c": price, "v": 10, "vw": price, "n": 1}
            for s in stamps
            if params["start"] <= s <= params["end"]
        ]
        return {"bars": bars, "next_page_token": None}


def test_refresh_daily_downloads_both_series_and_rewrites_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text("{}\n")
    client = _Client()
    refresh_daily(tmp_path, ["AAA"], end=date(2024, 1, 4), client=client, log=lambda *a: None)
    for symbol in ("AAA", "SPY", "QQQ"):  # benchmarks are added when absent
        for folder in ("1Day", "1DayRaw"):
            assert (tmp_path / folder / symbol / "2024.parquet").exists(), (folder, symbol)
    assert not (tmp_path / "1Min").exists()
    assert {kind for _, kind in client.calls} == {"1Day:all", "1Day:raw"}
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert "1Day/AAA/2024.parquet" in manifest and "1DayRaw/SPY/2024.parquet" in manifest
    bars = load_live_bars(tmp_path, ["AAA", "SPY"], through="2024-01-04")
    assert bars.factors is not None and bars.factors[-1].tolist() == [2.0, 2.0]


def test_refresh_daily_holds_the_shared_refresh_lock(tmp_path, monkeypatch):
    """The news-picks bot refreshes the same files: refresh_daily downloads under the lock."""
    import fcntl

    from hft.portfolio import live_bars

    held = []

    def probe(*args, **kwargs):
        with open(tmp_path / ".refresh.lock", "a") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
            else:
                held.append(False)
                fcntl.flock(other, fcntl.LOCK_UN)

    monkeypatch.setattr(live_bars, "download_bars", probe)
    monkeypatch.setattr(live_bars, "download_raw_daily", probe)
    monkeypatch.setattr(live_bars, "_refresh_manifest", probe)
    refresh_daily(tmp_path, ["AAA"], end=date(2024, 1, 4), client=None, log=lambda *a: None)
    assert held and all(held)


def test_news_picker_refresh_holds_the_shared_refresh_lock(tmp_path, monkeypatch):
    import fcntl

    from hft.ml import live

    held = []

    def probe(*args, **kwargs):
        with open(tmp_path / ".refresh.lock", "a") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
            else:
                held.append(False)
                fcntl.flock(other, fcntl.LOCK_UN)

    monkeypatch.setattr(live, "update_calendar", probe)
    monkeypatch.setattr(live, "download_bars", probe)
    picker = object.__new__(live.NewsPicker)  # no model needed to refresh
    picker.root, picker.symbols = tmp_path, ("AAA",)
    picker.config = {"daily": {"news": False}}
    picker.refresh(date(2024, 1, 5), [])
    assert held == [True, True, True, True]  # calendar, AAA, SPY, QQQ


def test_refreshers_skip_the_refresh_when_the_lock_stays_busy(tmp_path, monkeypatch, capsys):
    """A refresh stuck on a degraded API must not block the other bot's trading loop."""
    from hft.ml import live
    from hft.portfolio import live_bars

    calls = []
    for module, name in [
        (live_bars, "download_bars"),
        (live_bars, "download_raw_daily"),
        (live_bars, "_refresh_manifest"),
        (live, "download_bars"),
        (live, "update_calendar"),
    ]:
        monkeypatch.setattr(module, name, lambda *a, _n=name, **k: calls.append(_n))
    import fcntl

    logged = []
    with open(tmp_path / ".refresh.lock", "a") as holder:  # another refresh holds the lock
        fcntl.flock(holder, fcntl.LOCK_EX)
        refresh_daily(tmp_path, ["AAA"], end=date(2024, 1, 4), log=logged.append, lock_timeout=0.2)
        picker = object.__new__(live.NewsPicker)
        picker.root, picker.symbols = tmp_path, ("AAA",)
        picker.config = {"daily": {"news": False}}
        picker.refresh(date(2024, 1, 5), [], lock_timeout=0.2)
    assert calls == []  # nothing downloaded: both use the data on disk
    assert len(logged) == 1 and "refresh lock busy" in logged[0]
    assert capsys.readouterr().out.count("refresh lock busy") == 1


class _FailingClient(_Client):
    """`_Client` whose requests for one symbol exhaust their retries."""

    def __init__(self, bad: str) -> None:
        super().__init__()
        self.bad = bad

    def get(self, url: str, params: dict) -> dict:
        if f"/stocks/{self.bad}/" in url:
            from hft.history import HistoryError

            raise HistoryError("history GET failed after bounded retries")
        return super().get(url, params)


def test_one_failing_symbol_does_not_stop_the_others(tmp_path):
    from hft.history import HistoryError

    (tmp_path / "manifest.json").write_text("{}\n")
    logged: list[str] = []
    from hft.portfolio.live_bars import PartialRefreshError

    with pytest.raises(PartialRefreshError, match="BBB") as caught:
        refresh_daily(
            tmp_path,
            ["AAA", "BBB", "CCC"],
            end=date(2024, 1, 4),
            client=_FailingClient("BBB"),
            log=logged.append,
        )
    for symbol in ("AAA", "CCC", "SPY", "QQQ"):
        for folder in ("1Day", "1DayRaw"):
            assert (tmp_path / folder / symbol / "2024.parquet").exists(), (folder, symbol)
    assert any("BBB" in line and "refresh failed" in line for line in logged)
    assert isinstance(caught.value, HistoryError)
    assert caught.value.failed == ["BBB"] and caught.value.succeeded == 4
    assert "1Day/CCC/2024.parquet" in json.loads((tmp_path / "manifest.json").read_text())


class _FakeTime:
    def __init__(self) -> None:
        self.now, self.slept = 0.0, []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


@pytest.mark.parametrize(("count", "paced"), [(98, False), (101, True)])
def test_pacing_only_above_100_symbols(tmp_path, monkeypatch, count, paced):
    from hft.portfolio import live_bars

    calls = []
    monkeypatch.setattr(live_bars, "download_bars", lambda *a, **k: calls.append(a[0]))
    monkeypatch.setattr(live_bars, "download_raw_daily", lambda *a, **k: None)
    monkeypatch.setattr(live_bars, "_refresh_manifest", lambda root: None)
    fake = _FakeTime()
    symbols = [f"S{i:03d}" for i in range(count)]  # plus SPY and QQQ
    refresh_daily(
        tmp_path,
        symbols,
        end=date(2024, 1, 4),
        log=lambda *a: None,
        clock=fake.clock,
        sleep=fake.sleep,
    )
    assert len(calls) == count + 2
    if paced:
        assert len(fake.slept) == 2 * (count + 2) - 1
        assert all(abs(s - live_bars.PACE_SECONDS) < 1e-9 for s in fake.slept)
    else:
        assert fake.slept == []


def test_load_live_bars_tolerates_a_raw_file_one_session_stale(tmp_path):
    days = ["2024-01-02", "2024-01-03", "2024-01-04"]
    for symbol in ("AAA", "BBB"):
        _write(tmp_path, "1Day", symbol, [(d, 50.0) for d in days])
    _write(tmp_path, "1DayRaw", "AAA", [(d, 100.0) for d in days])
    _write(tmp_path, "1DayRaw", "BBB", [(d, 100.0) for d in days[:2]])  # one session stale
    bars = load_live_bars(tmp_path, ["AAA", "BBB"], through="2024-01-04")
    assert bars.factors is not None and bars.factors[-1, 0] == 2.0
    assert bars.factors[:, 1].tolist() == [2.0, 2.0, 2.0]  # last known factor carried


class _DeadClient(_Client):
    def get(self, url: str, params: dict) -> dict:
        from hft.history import HistoryError

        raise HistoryError("history GET failed after bounded retries")


def test_a_total_failure_raises_plain_history_error(tmp_path):
    from hft.history import HistoryError
    from hft.portfolio.live_bars import PartialRefreshError

    with pytest.raises(HistoryError) as caught:
        refresh_daily(tmp_path, ["AAA"], end=date(2024, 1, 4), client=_DeadClient(), log=print)
    assert not isinstance(caught.value, PartialRefreshError)


def test_a_stop_request_ends_the_refresh_before_the_next_symbol(tmp_path, monkeypatch):
    """2026-12-31: SIGTERM waited out a 495-name refresh; the refresh now checks `stop`."""
    from hft.portfolio import live_bars
    from hft.portfolio.live_bars import RefreshStoppedError

    calls, manifests = [], []
    monkeypatch.setattr(live_bars, "download_bars", lambda *a, **k: calls.append(a[0]))
    monkeypatch.setattr(live_bars, "download_raw_daily", lambda *a, **k: None)
    monkeypatch.setattr(live_bars, "_refresh_manifest", manifests.append)
    with pytest.raises(RefreshStoppedError, match="stopped after 2 of"):
        refresh_daily(
            tmp_path,
            ["AAA", "BBB", "CCC", "DDD"],
            end=date(2024, 1, 4),
            log=lambda *a: None,
            stop=lambda: len(calls) >= 2,
        )
    assert len(calls) == 2
    assert manifests == [tmp_path]  # the names already written keep a current manifest


def test_a_stop_request_ends_the_refresh_lock_wait(tmp_path):
    import time

    from hft.ml.download import refresh_lock
    from hft.portfolio.live_bars import RefreshStoppedError

    started = time.monotonic()
    busy = pytest.raises(RefreshStoppedError, match="waiting for the refresh lock")
    with refresh_lock(tmp_path), busy:  # another bot holds the lock for minutes
        refresh_daily(
            tmp_path,
            ["AAA"],
            end=date(2024, 1, 4),
            log=lambda *a: None,
            stop=lambda: True,
            lock_timeout=600.0,
        )
    assert time.monotonic() - started < 5  # not the 600 s lock timeout
