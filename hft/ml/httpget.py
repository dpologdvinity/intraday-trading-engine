"""Shared GET-only HTTP transport for the reference-data adapters (Massive, Alpha Vantage).

One function, `get`, so each adapter only supplies its own URL, headers, retry policy and
secret scrubbing. Redirects are refused (an `Authorization` header must never be re-sent to
another host) and gzip bodies are decoded. Non-2xx answers raise `urllib.error.HTTPError`.
"""

from __future__ import annotations

import gzip
import urllib.request


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: the 3xx then surfaces as an HTTPError instead of a second request."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def get(url: str, headers: dict[str, str], timeout: float = 60.0) -> bytes:
    """Body of `GET url` (no redirects, gzip decoded); raises `HTTPError` on non-2xx."""
    request = urllib.request.Request(url, headers=headers)
    with _OPENER.open(request, timeout=timeout) as response:
        body = response.read()
        if response.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        return body
