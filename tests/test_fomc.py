"""FOMC calendar parser and fetcher tests: synthetic pages and fake transports, no network."""

import io
import json
import urllib.error
from datetime import date

import pytest

from hft.ml import fomc

STAFF = '<p><a href="/x/gb.pdf">Greenbook</a></p>'


def _panel(heading: str, body: str = STAFF) -> str:
    return f'<h5 class="panel-heading">{heading}</h5>\n<div>{body}</div>\n'


def _historical(year: int, events: list[tuple[str, str]]) -> str:
    panels = "".join(_panel(h, b) for h, b in events)
    return f"<html><body><h3>{year}</h3>{panels}<h6>Footer</h6></body></html>"


@pytest.mark.parametrize(
    ("heading", "first", "last", "kind", "qualifier"),
    [
        ("January 28-29 Meeting - 2020", date(2020, 1, 28), date(2020, 1, 29), "meeting", None),
        ("May 17 Meeting - 1994", date(1994, 5, 17), date(1994, 5, 17), "meeting", None),
        (
            "January 31-February 1 Meeting - 1995",
            date(1995, 1, 31),
            date(1995, 2, 1),
            "meeting",
            None,
        ),
        ("Jan/Feb 31-1 Meeting - 2017", date(2017, 1, 31), date(2017, 2, 1), "meeting", None),
        ("April/May 30-1 Meeting - 2013", date(2013, 4, 30), date(2013, 5, 1), "meeting", None),
        (
            "July 31-August 1  Meeting - 2012",
            date(2012, 7, 31),
            date(2012, 8, 1),
            "meeting",
            None,
        ),
        (
            "March  4 (unscheduled) - 2014",
            date(2014, 3, 4),
            date(2014, 3, 4),
            "meeting",
            "unscheduled",
        ),
        (
            "March 17-18 (cancelled) Meeting - 2020",
            date(2020, 3, 17),
            date(2020, 3, 18),
            "meeting",
            "cancelled",
        ),
        (
            "March 19 (notation vote) - 2020",
            date(2020, 3, 19),
            date(2020, 3, 19),
            "notation vote",
            "notation vote",
        ),
        (
            "February 28 Conference Call - 1994",
            date(1994, 2, 28),
            date(1994, 2, 28),
            "conference call",
            None,
        ),
    ],
)
def test_heading_shapes(heading, first, last, kind, qualifier):
    meeting = fomc.parse_heading(heading)
    assert (meeting.first, meeting.last, meeting.kind, meeting.qualifier) == (
        first,
        last,
        kind,
        qualifier,
    )


@pytest.mark.parametrize(
    "heading",
    [
        "March 4 (emergency) Meeting - 2014",  # unknown qualifier
        "Sometime Meeting - 2014",  # no day
        "March 4 - 2014",  # no kind and no qualifier
        "Smarch 4 Meeting - 2014",  # unknown month
        "March 29-3 Meeting - 2014",  # ends before it starts
    ],
)
def test_unknown_heading_shapes_raise(heading):
    with pytest.raises(fomc.FomcError):
        fomc.parse_heading(heading)


def test_historical_page_staff_forecast_marks_scheduled_meetings():
    html = _historical(
        2003,
        [
            ("January 28-29 Meeting - 2003", STAFF + "<p>Statement</p>"),
            ("March 25 Conference Call - 2003", "<p>Transcript</p>"),
            ("September 15 Meeting - 2003", "<p>Agenda</p><p>Transcript</p>"),
            ("September 16 Meeting - 2003", '<p><a href="/b.pdf">Bluebook</a></p>'),
            ("October 28 Meeting - 2003", "<p>Tealbook A</p>"),
        ],
    )
    meetings = fomc.parse_historical(html, 2003, "https://example/2003")
    assert [m.staff_forecast for m in meetings] == [True, False, False, True, True]
    reasons = [fomc.exclusion(m) for m in meetings]
    assert reasons == [None, "conference call", "no staff forecast (special meeting)", None, None]
    assert {m.source for m in meetings} == {"https://example/2003"}
    with pytest.raises(fomc.FomcError):  # a page of another year is not the one requested
        fomc.parse_historical(html, 2004)


CALENDAR = """
<div class="panel-heading"><h4><a id="1">2022 FOMC Meetings</a></h4></div>
<div class="fomc-meeting__month col-xs-5"><strong>January</strong></div>
<div class="fomc-meeting__date col-xs-4">25-26</div>
<div class="fomc-meeting--shaded fomc-meeting__month col-xs-5"><strong>March</strong></div>
<div class="fomc-meeting__date col-xs-4">15-16*</div>
<div class="fomc-meeting__month col-xs-5"><strong>Apr/May</strong></div>
<div class="fomc-meeting__date col-xs-4">30-1</div>
<div class="panel-heading"><h4><a id="2">2021 FOMC Meetings</a></h4></div>
<div class="fomc-meeting__month col-xs-5"><strong>January</strong></div>
<div class="fomc-meeting__date col-xs-4">26-27</div>
<div class="fomc-meeting__month col-xs-5"><strong>July</strong></div>
<div class="fomc-meeting__date col-xs-4">22 (notation vote)</div>
<div class="fomc-meeting__month col-xs-5"><strong>August</strong></div>
<div class="fomc-meeting__date col-xs-4">5 (unscheduled)</div>
"""


def test_calendar_page_years_months_and_markers():
    events = fomc.parse_calendar(CALENDAR, "https://example/cal")
    assert sorted(events) == [2021, 2022]
    y22 = events[2022]
    assert [m.last for m in y22] == [date(2022, 1, 26), date(2022, 3, 16), date(2022, 5, 1)]
    assert y22[2].first == date(2022, 4, 30)
    assert all(m.staff_forecast is None and fomc.exclusion(m) is None for m in y22)
    y21 = events[2021]
    assert [fomc.exclusion(m) for m in y21] == [None, "notation vote", "unscheduled"]
    broken = CALENDAR.replace('<div class="fomc-meeting__date col-xs-4">25-26</div>', "")
    with pytest.raises(fomc.FomcError):  # unequal cells: pairing would be a guess
        fomc.parse_calendar(broken)


def test_build_dates_counts_and_exclusions():
    meetings = [
        fomc.parse_heading("January 28-29 Meeting - 2020", panel=STAFF),
        fomc.parse_heading("March 15 (unscheduled) Meeting - 2020", panel=STAFF),
        fomc.parse_heading("March 17-18 (cancelled) Meeting - 2020", panel=""),
        fomc.parse_heading("March 19 (notation vote) - 2020"),
        fomc.parse_heading("April 28-29 Meeting - 2020", panel=STAFF),
        fomc.parse_heading("December 20 Meeting - 1994", panel=STAFF),  # outside the years
    ]
    result = fomc.build_dates(meetings, 2020, 2020)
    assert result["announcement_dates"] == ["2020-01-29", "2020-04-29"]
    assert result["counts"]["scheduled_per_year"] == {"2020": 2}
    assert result["counts"]["years_not_8"] == {"2020": 2}
    assert result["counts"]["excluded_by_reason"] == {
        "cancelled": 1,
        "notation vote": 1,
        "unscheduled": 1,
    }
    with pytest.raises(fomc.FomcError):  # a year without any event
        fomc.build_dates(meetings, 2020, 2021)
    with pytest.raises(fomc.FomcError):  # one announcement day twice
        fomc.build_dates(meetings + [meetings[0]], 2020, 2020)


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://x", code, "err", {}, io.BytesIO(b""))


class FakeTransport:
    """Answers by URL path from a dict; values are bytes or a list of bytes/exceptions."""

    def __init__(self, pages):
        self.pages = {k: list(v) if isinstance(v, list) else [v] for k, v in pages.items()}
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        item = self.pages[url.split(fomc.HOST, 1)[1]].pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _client(pages):
    transport = FakeTransport(pages)
    clock = {"now": 0.0}

    def sleep(seconds):
        clock["now"] += seconds

    client = fomc.FedClient(transport=transport, clock=lambda: clock["now"], sleep=sleep)
    return client, transport


def _index(years) -> bytes:
    links = "".join(f'<a href="/monetarypolicy/fomchistorical{y}.htm">{y}</a>' for y in years)
    return f"<html>{links}</html>".encode()


def test_collect_uses_year_pages_then_calendar_and_caches(tmp_path):
    page_2020 = _historical(2020, [("January 28-29 Meeting - 2020", STAFF)]).encode()
    client, transport = _client(
        {
            fomc.INDEX_PATH: _index([2019, 2020]),
            fomc.HISTORICAL_PATH.format(year=2020): [_http_error(503), page_2020],
            fomc.CALENDAR_PATH: CALENDAR.encode(),
        }
    )
    meetings, pages = fomc.collect(2020, 2022, tmp_path, client=client)
    assert [m.year for m in meetings] == [2020, 2021, 2021, 2021, 2022, 2022, 2022]
    assert all(h["User-Agent"] == fomc.USER_AGENT for _, h in transport.calls)
    assert len(transport.calls) == 4  # index, 503, 2020 page, calendar
    saved = json.loads((tmp_path / "pages.json").read_text())
    assert set(saved) == set(pages) and all(len(p["sha256"]) == 64 for p in saved.values())
    again, _ = fomc.collect(2020, 2022, tmp_path, client=_client({})[0])  # cache only
    assert again == meetings
    out = fomc.write_dates(tmp_path / "dates.json", meetings, pages, 2020, 2022)
    assert out["counts"]["scheduled"] == 5 and fomc.load_dates(tmp_path / "dates.json")[0] == (
        date(2020, 1, 29)
    )
    assert set(out["sources"]) == {
        fomc.BASE + fomc.HISTORICAL_PATH.format(year=2020),
        fomc.BASE + fomc.CALENDAR_PATH,
    }


def test_blocked_page_stops_without_retry(tmp_path):
    client, transport = _client({fomc.INDEX_PATH: [_http_error(403), b"never"]})
    with pytest.raises(fomc.FomcError) as raised:
        fomc.collect(2020, 2020, tmp_path, client=client)
    assert raised.value.status == 403 and len(transport.calls) == 1
    with pytest.raises(fomc.FomcError):
        client.get("https://example.com/monetarypolicy/x.htm")  # outside the Fed's host


def test_year_on_neither_source_raises(tmp_path):
    client, _ = _client({fomc.INDEX_PATH: _index([]), fomc.CALENDAR_PATH: CALENDAR.encode()})
    with pytest.raises(fomc.FomcError):
        fomc.collect(2023, 2023, tmp_path, client=client)


def test_tampered_cache_is_refused(tmp_path):
    client, _ = _client({fomc.INDEX_PATH: _index([]), fomc.CALENDAR_PATH: CALENDAR.encode()})
    fomc.collect(2021, 2022, tmp_path, client=client)
    (tmp_path / "fomccalendars.htm").write_text("changed")
    with pytest.raises(fomc.FomcError):
        fomc.collect(2021, 2022, tmp_path, client=_client({})[0])
