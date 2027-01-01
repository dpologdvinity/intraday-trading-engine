"""Massive adapter tests: fake transports only, no network, no real keys."""

import io
import json
import urllib.error

import pytest

from hft.ml import massive

KEY = "SECRET-MASSIVE-KEY"


def _page(records, next_url=None) -> bytes:
    body = {"results": records, "status": "OK", "count": len(records)}
    if next_url:
        body["next_url"] = next_url
    return json.dumps(body).encode()


def _http_error(code: int, body: bytes = b"slow down") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.massive.com/x", code, "err", {}, io.BytesIO(body))


class FakeTransport:
    """Records (url, headers); answers from a queue of bytes or exceptions."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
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


def _client(transport, interval=12.0):
    clock = Clock()
    client = massive.MassiveClient(
        KEY, interval, transport=transport, clock=clock.time, sleep=clock.sleep
    )
    return client, clock


def test_bearer_header_only_and_key_never_in_reprs_or_errors():
    transport = FakeTransport([_http_error(403, f"bad key {KEY}".encode())])
    client, _ = _client(transport)
    assert KEY not in repr(client)
    with pytest.raises(massive.MassiveError) as caught:
        client.get_json("https://api.massive.com/v3/reference/tickers?market=stocks")
    assert caught.value.status == 403
    assert KEY not in str(caught.value) and KEY not in caught.value.body
    (url, headers) = transport.calls[0]
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert KEY not in url


def test_next_url_must_stay_on_the_massive_host_and_alias_is_rewritten():
    transport = FakeTransport([_page([]), _page([])])
    client, _ = _client(transport)
    with pytest.raises(massive.MassiveError, match="outside Massive"):
        client.get_json("https://evil.example.com/v3/reference/tickers?cursor=abc")
    with pytest.raises(massive.MassiveError, match="outside Massive"):
        client.get_json("http://api.massive.com/v3/reference/tickers")
    assert transport.calls == []  # nothing was sent, so the key never left
    client.get_json("https://api.polygon.io/v3/reference/tickers?cursor=abc")
    assert transport.calls[0][0] == "https://api.massive.com/v3/reference/tickers?cursor=abc"


def test_requests_are_spaced_by_the_minimum_interval():
    transport = FakeTransport([_page([]), _page([]), _page([])])
    client, clock = _client(transport, interval=12.0)
    for _ in range(3):
        client.get_json("https://api.massive.com/v3/reference/tickers")
    assert clock.sleeps[:2] == [12.0, 12.0]


def test_429_waits_out_the_minute_then_succeeds_and_5xx_backs_off():
    transport = FakeTransport([_http_error(429), _http_error(503), _page([{"ticker": "A"}])])
    client, clock = _client(transport, interval=0.0)
    body = client.get_json("https://api.massive.com/v3/reference/tickers")
    assert body["results"] == [{"ticker": "A"}]
    assert massive.RATE_WAIT in clock.sleeps
    assert massive.BACKOFF_FIRST * 2 in clock.sleeps  # second attempt's back-off


def test_gives_up_after_the_attempt_limit_without_leaking_the_key():
    transport = FakeTransport([_http_error(429, KEY.encode())] * massive.ATTEMPTS)
    client, _ = _client(transport, interval=0.0)
    with pytest.raises(massive.MassiveError) as caught:
        client.get_json("https://api.massive.com/v3/reference/tickers")
    assert caught.value.status == 429 and KEY not in str(caught.value)
    assert len(transport.calls) == massive.ATTEMPTS


def test_connection_errors_retry_then_fail_with_the_class_name_only():
    errors = [urllib.error.URLError(f"dns failure {KEY}")] * massive.ATTEMPTS
    client, _ = _client(FakeTransport(errors), interval=0.0)
    with pytest.raises(massive.MassiveError) as caught:
        client.get_json("https://api.massive.com/v3/reference/tickers")
    assert "URLError" in str(caught.value) and KEY not in str(caught.value)


def test_fetch_tickers_pages_checkpoints_caches_and_reuses(tmp_path):
    next1 = "https://api.massive.com/v3/reference/tickers?cursor=page2"
    records = [{"ticker": "A", "type": "CS", "active": True}]
    transport = FakeTransport(
        [_page(records, next1), _page([{"ticker": "B", "type": "ETF", "active": True}])]
    )
    client, _ = _client(transport, interval=0.0)
    logs: list[str] = []
    document = massive.fetch_tickers(client, tmp_path, active=True, log=logs.append)
    assert [r["ticker"] for r in document["results"]] == ["A", "B"]
    assert document["pages"] == 2 and document["count"] == 2
    assert "active=true" in transport.calls[0][0] and "limit=1000" in transport.calls[0][0]
    assert transport.calls[1][0] == next1
    assert not (tmp_path / "tickers-active.partial.json").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["tickers-active.json"]["count"] == 2
    assert len(manifest["tickers-active.json"]["sha256"]) == 64
    # a second call reads the cache and sends nothing
    again = massive.fetch_tickers(client, tmp_path, active=True)
    assert again["count"] == 2 and len(transport.calls) == 2


def test_interrupted_pull_resumes_from_the_saved_cursor(tmp_path):
    next1 = "https://api.massive.com/v3/reference/tickers?cursor=page2"
    transport = FakeTransport([_page([{"ticker": "A"}], next1), _http_error(403, b"no")])
    client, _ = _client(transport, interval=0.0)
    with pytest.raises(massive.MassiveError):
        massive.fetch_tickers(client, tmp_path, active=False)
    saved = json.loads((tmp_path / "tickers-delisted.partial.json").read_text())
    assert saved["pages"] == 1 and saved["next_url"] == next1
    resumed = FakeTransport([_page([{"ticker": "B"}])])
    client2, _ = _client(resumed, interval=0.0)
    logs: list[str] = []
    document = massive.fetch_tickers(client2, tmp_path, active=False, log=logs.append)
    assert [r["ticker"] for r in document["results"]] == ["A", "B"]
    assert resumed.calls[0][0] == next1  # continued, not restarted
    assert any("resuming" in line for line in logs)


def test_max_pages_stops_early_without_a_final_file(tmp_path):
    next1 = "https://api.massive.com/v3/reference/tickers?cursor=page2"
    transport = FakeTransport([_page([{"ticker": "A"}], next1)])
    client, _ = _client(transport, interval=0.0)
    state = massive.fetch_tickers(client, tmp_path, active=True, max_pages=1)
    assert state["pages"] == 1 and not (tmp_path / "tickers-active.json").exists()


def test_fetch_types_and_load_records(tmp_path):
    transport = FakeTransport(
        [json.dumps({"results": [{"code": "CS", "description": "Common Stock"}]}).encode()]
    )
    client, _ = _client(transport, interval=0.0)
    assert massive.fetch_types(client, tmp_path)[0]["code"] == "CS"
    assert massive.fetch_types(client, tmp_path)[0]["code"] == "CS"  # cached
    assert len(transport.calls) == 1
    for name, ticker in (("tickers-active", "A"), ("tickers-delisted", "Z")):
        (tmp_path / f"{name}.json").write_text(json.dumps({"results": [{"ticker": ticker}]}))
    assert [r["ticker"] for r in massive.load_records(tmp_path)] == ["A", "Z"]
    (tmp_path / "tickers-delisted.json").unlink()
    with pytest.raises(FileNotFoundError):
        massive.load_records(tmp_path)


def test_a_non_object_or_undecodable_answer_is_an_error():
    client, _ = _client(FakeTransport([b"<html>", b"[1, 2]"]), interval=0.0)
    with pytest.raises(massive.MassiveError, match="undecodable"):
        client.get_json("https://api.massive.com/v3/reference/tickers")
    with pytest.raises(massive.MassiveError, match="unexpected JSON shape"):
        client.get_json("https://api.massive.com/v3/reference/tickers")


def test_a_key_straddling_the_truncation_point_is_masked_before_cutting():
    body = b"x" * 150 + KEY.encode() + b" trailing"  # the 160-character cut falls inside the key
    client, _ = _client(FakeTransport([_http_error(403, body)]))
    with pytest.raises(massive.MassiveError) as caught:
        client.get_json("https://api.massive.com/v3/reference/tickers")
    assert "SECRET" not in str(caught.value) and "SECRET" not in caught.value.body
    assert "***" in caught.value.body
