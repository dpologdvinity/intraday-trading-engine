"""FRED series adapter: daily/monthly macro series cached as parquet.

Data acquisition only. `FredClient` fetches `series/observations` from the St. Louis Fed
API; the key travels in the query string (that is how FRED authenticates), so URLs are
built here and never printed or put in an exception: errors and logs carry the series id
and HTTP status only.

Stored per series: `root/<SERIES>.parquet` with `date` (date32) and `value` (float64,
null where FRED reports "." for a missing observation), plus `root/manifest.json` (rows,
first/last date, sha256, fetched_at, realtime window, per series).
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from hft.ml.wave2 import write_json_atomic

HOST = "api.stlouisfed.org"
OBSERVATIONS_PATH = "/fred/series/observations"
DEFAULT_SERIES = (
    "DGS10",
    "DGS2",
    "DGS3MO",
    "T10Y2Y",
    "BAA10Y",
    "VIXCLS",
    "DFF",
    "UNRATE",
    "USREC",
    "CPIAUCSL",
)
ATTEMPTS = 5
BACKOFF_FIRST = 5.0
BACKOFF_MAX = 60.0
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
SCHEMA = pa.schema([pa.field("date", pa.date32()), pa.field("value", pa.float64())])

Transport = Callable[[str], bytes]


class FredError(RuntimeError):
    """A failed FRED request: the series id and HTTP status (0 for connection errors)."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so the key in the query string is never re-sent to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # the 3xx then surfaces as an HTTPError


_OPENER = urllib.request.build_opener(_NoRedirect)


def _transport(url: str) -> bytes:
    """GET `url` (no redirects); raises `urllib.error.HTTPError` on a non-2xx status."""
    request = urllib.request.Request(url, headers={"User-Agent": "hft-research"})
    with _OPENER.open(request, timeout=60) as response:
        return response.read()


class FredClient:
    """GET-only FRED client; the key is held privately and only used to build request URLs."""

    def __init__(
        self,
        key: str,
        *,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not key:
            raise FredError("a FRED key is required (set FRED_API_KEY)")
        self._key = key
        self._transport = transport or _transport
        self._sleep = sleep

    def __repr__(self) -> str:  # never expose the key through a repr or a traceback
        return "FredClient()"

    def observations(self, series_id: str) -> list[dict]:
        """The `observations` list of one series (all dates, current vintage)."""
        query = urllib.parse.urlencode(
            {"series_id": series_id, "api_key": self._key, "file_type": "json"}
        )
        url = f"https://{HOST}{OBSERVATIONS_PATH}?{query}"
        for attempt in range(ATTEMPTS):
            last = attempt == ATTEMPTS - 1
            try:
                payload = json.loads(self._transport(url))
                return payload["observations"]
            except urllib.error.HTTPError as error:
                if error.code not in RETRY_STATUS or last:
                    raise FredError(
                        f"FRED answered {error.code} for {series_id}", error.code
                    ) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if last:
                    raise FredError(
                        f"network error for {series_id}: {type(error).__name__}"
                    ) from None
            except (ValueError, KeyError):
                raise FredError(f"unexpected FRED response for {series_id}", 200) from None
            self._sleep(min(BACKOFF_FIRST * 2**attempt, BACKOFF_MAX))
        raise FredError(f"no answer for {series_id}")  # pragma: no cover


def observations_to_table(observations: Iterable[dict]):
    """FRED observations as a (date, value) table; "." (no observation) becomes null."""
    days, values = [], []
    for obs in observations:
        days.append(date.fromisoformat(obs["date"]))
        raw = obs["value"]
        values.append(None if raw in (".", "", None) else float(raw))
    return pa.table(
        {"date": pa.array(days, pa.date32()), "value": pa.array(values, pa.float64())},
        schema=SCHEMA,
    )


def download_series(
    client: FredClient,
    series_ids: Iterable[str],
    root: Path,
    *,
    refresh: bool = True,
    log: Callable[[str], None] = lambda message: None,
) -> dict:
    """Download each series to `root/<ID>.parquet` and write `root/manifest.json`.

    A failing series is recorded under `failed` (id and status) and does not stop the
    others. With `refresh=False`, series already in the manifest with a file are skipped.
    """
    root = Path(root)
    manifest_path = root / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {"series": {}, "failed": {}}
    )
    for series_id in dict.fromkeys(series_ids):
        path = root / f"{series_id}.parquet"
        if not refresh and series_id in manifest["series"] and path.exists():
            continue
        try:
            table = observations_to_table(client.observations(series_id))
        except FredError as error:
            manifest["failed"][series_id] = {"status": error.status}
            log(f"{series_id}: failed ({error.status})")
            continue
        root.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{path.name}.tmp")
        pq.write_table(table, temp)
        temp.replace(path)
        dated = [
            d
            for d, v in zip(table["date"].to_pylist(), table["value"].to_pylist())
            if v is not None
        ]
        manifest["series"][series_id] = {
            "file": path.name,
            "rows": table.num_rows,
            "non_null_rows": len(dated),
            "first_date": dated[0].isoformat() if dated else None,
            "last_date": dated[-1].isoformat() if dated else None,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "fetched_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        manifest["failed"].pop(series_id, None)
        log(f"{series_id}: {table.num_rows} rows")
    write_json_atomic(manifest_path, manifest, indent=1, sort_keys=True)
    return manifest
