"""Weekly point-in-time refresh of the companyfacts cache behind the accruals sleeve.

Spec: docs/specs/2026-12-28-accruals-sleeve-design.md ("Weekly fundamentals refresh
step"). Once per ISO week the portfolio runner asks EDGAR which names filed a 10-K since
the last refresh (`refresh_cursor` in `companyfacts.manifest.json`), downloads fresh
companyfacts for those names only, and moves the cursor to today. The work runs on a
worker thread (`FundamentalsRefresher`) so a slow EDGAR never blocks the trading loop;
when it fails the cached documents keep serving under the sleeve's 548-day staleness rule.

Point in time: the accruals factor dates each fiscal year by its filing date, so a newer
companyfacts document only adds years filed after the cursor; earlier rows do not move.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from hft.ml.download import refresh_lock
from hft.ml.earnings import SUBMISSIONS_URL, EdgarClient, EdgarError
from hft.ml.earnings_sue import MANIFEST, download_companyfacts

CURSOR_KEY = "refresh_cursor"


class RefreshReport(NamedTuple):
    """Outcome of one refresh: names checked, names re-downloaded, failed GETs, new cursor."""

    checked: int
    refreshed: list[str]
    failures: list[str]
    cursor: str


def read_cursor(earnings_root: Path) -> str | None:
    """The ISO date of the last successful refresh, or None before the first one."""
    path = Path(earnings_root) / MANIFEST
    if not path.is_file():
        return None
    value = json.loads(path.read_text()).get(CURSOR_KEY)
    return value if isinstance(value, str) else None


def _new_10k(payload: Mapping[str, Any], since: str | None) -> bool:
    """True when the submissions `recent` block lists a 10-K filed on or after `since`.

    Inclusive: a 10-K filed on the cursor day after that refresh ran is caught next week;
    re-downloading an unchanged document is harmless.
    """
    recent = payload.get("filings", {}).get("recent", {})
    forms, dates = recent.get("form", []), recent.get("filingDate", [])
    return any(
        form == "10-K" and (since is None or filed >= since)
        for form, filed in zip(forms, dates, strict=False)
    )


def refresh_fundamentals(
    earnings_root: Path,
    symbols: Sequence[str],
    ciks: Mapping[str, int],
    client: EdgarClient,
    *,
    since: str | None,
    lock_timeout: float = 600.0,
) -> RefreshReport:
    """Re-download companyfacts for names with a 10-K filed after `since`; move the cursor.

    Holds `earnings_root/.refresh.lock` throughout and raises `TimeoutError` when it cannot
    be taken within `lock_timeout` seconds. Symbols without a CIK are skipped; a symbol
    whose submissions GET or companyfacts refetch fails goes to `failures` and the rest
    continue; with any failure the cursor stays where it was (empty before the first
    refresh) so the next run rechecks those filings. With `since`
    None every symbol with any 10-K is refreshed. The manifest is merged, never replaced.
    """
    root = Path(earnings_root)
    with refresh_lock(root, lock_timeout) as locked:
        if not locked:
            raise TimeoutError(f"{root}/.refresh.lock not acquired in {lock_timeout:.0f} s")
        checked, due, failures = 0, [], []
        for symbol in symbols:
            cik = ciks.get(symbol)
            if cik is None:
                continue
            checked += 1
            try:
                payload = client.get(SUBMISSIONS_URL.format(name=f"CIK{cik:010d}.json"))
            except (EdgarError, OSError, ValueError):
                failures.append(symbol)
                continue
            if _new_10k(payload, since):
                due.append(symbol)
        refetch_failed: list[str] = []
        if due:
            download_companyfacts(
                due, root, client, refetch=due, locked=True, failed=refetch_failed
            )
        failures += refetch_failed
        refreshed = [s for s in due if s not in refetch_failed]
        path = root / MANIFEST
        manifest = json.loads(path.read_text()) if path.is_file() else {}
        if failures:  # keep the old cursor so next week rechecks the failed names
            cursor = manifest.get(CURSOR_KEY) or ""
        else:
            cursor = datetime.now(UTC).date().isoformat()
            manifest[CURSOR_KEY] = cursor
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
            temporary.replace(path)
    return RefreshReport(checked, refreshed, failures, cursor)


class FundamentalsRefresher:
    """Runs `fn(*args, **kwargs)` on one worker thread; `result` is its return or exception.

    A single-worker `ThreadPoolExecutor` carries the outcome in a `Future`, so an exception
    raised on the worker reaches the runner instead of dying with the thread.
    """

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        self._call = (fn, args, kwargs)
        self._future: Future[Any] | None = None

    def start(self) -> None:
        """Submit the call to a fresh worker thread (non-blocking)."""
        fn, args, kwargs = self._call
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fundamentals-refresh")
        self._future = executor.submit(fn, *args, **kwargs)
        executor.shutdown(wait=False)  # the thread exits once the call finishes

    @property
    def done(self) -> bool:
        """True once the call returned or raised."""
        return self._future is not None and self._future.done()

    @property
    def result(self) -> Any:
        """The call's return value or the exception it raised (None while running)."""
        if not self.done:
            return None
        return self._future.exception() or self._future.result()

    def join(self, timeout: float | None = None) -> None:
        """Wait for the worker (tests only; the runner never waits)."""
        if self._future is not None:
            wait([self._future], timeout)
