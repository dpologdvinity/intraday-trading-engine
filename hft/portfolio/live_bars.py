"""Daily bars for the live portfolio runner: load through yesterday, add today's open.

LIVE-ONLY. A live decision is not an evaluation, so `load_live_bars` has no split guard
and may read 2025 and later rows. Research code (idea loop, sleeve training, backtests)
must keep using `hft.ideas.harness.load_bars`, which refuses the reserved test years.

Three pieces:

- `load_live_bars`: every stored session up to and including `through` (yesterday) on the
  common calendar, with per-session adjustment factors when `1DayRaw` exists.
- `with_today_open`: one more row dated today that carries only the opening prices, so a
  `SleeveView` on the last row sees today's open and closes through yesterday, never
  today's close.
- `refresh_daily`: the morning download of the adjusted `1Day` and the unadjusted
  `1DayRaw` series, reusing `hft.ml.download` (no new HTTP code). It never touches `1Min`.
"""

import time
from collections.abc import Callable, Sequence
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from ..history import HistoryError
from ..ideas.signals import Bars
from ..ml.download import (
    REFRESH_LOCK_TIMEOUT,
    _refresh_manifest,
    download_bars,
    download_raw_daily,
    read_bars,
    refresh_lock,
)
from ..ml.features import _day
from ..ml.prices import adjustment_factors
from ..ml.universe import DATA_START, UNIVERSE


class RefreshStoppedError(HistoryError):
    """The refresh ended early because its runner is shutting down (`stop()` was True)."""


class PartialRefreshError(HistoryError):
    """Some symbols failed while `succeeded` others were written; the bars are loadable.

    `load_live_bars` carries each failed symbol's last stored values, so the runner keeps
    deciding on them and retries the refresh. A total failure raises plain `HistoryError`.
    """

    def __init__(self, message: str, failed: list[str], succeeded: int) -> None:
        super().__init__(message)
        self.failed, self.succeeded = list(failed), succeeded


PACED_ABOVE = 100  # symbol sets up to this size keep the unpaced behaviour
PACE_SECONDS = 0.35  # about 170 requests a minute, under the 200/min data limit
BENCHMARKS = ("SPY", "QQQ")  # the sleeves use these as benchmarks, so they are always kept


def load_live_bars(root: Path, symbols: Sequence[str], *, through: str) -> Bars:
    """Daily bars for `symbols` on their common calendar, all sessions up to `through`.

    `through` is an ISO date (yesterday, when called before the open); later rows are
    dropped. `Bars.factors` holds the raw-over-adjusted close per session from
    `hft.ml.prices` when `<root>/1DayRaw` exists, otherwise it is None.

    Live-only: this is NOT split-guarded and may read 2025+ rows. Research code keeps
    using `hft.ideas.harness.load_bars`. Raises `FileNotFoundError` when `root` has no
    `1Day` directory or no rows for the symbols through `through`.
    """
    root = Path(root)
    if not (root / "1Day").is_dir():
        raise FileNotFoundError(f"no 1Day directory under {root}; check --root")
    last = np.datetime64(through, "D")
    names = list(symbols)
    tables = {name: read_bars(root, "1Day", name) for name in names}
    days = {
        name: np.array([_day(t) for t in table.column("t").to_numpy()], dtype="datetime64[D]")
        for name, table in tables.items()
    }
    index = np.array(sorted(set().union(*map(set, days.values()))), dtype="datetime64[D]")
    index = index[index <= last]
    if not len(index):
        raise FileNotFoundError(
            f"no daily bars under {root / '1Day'} for {len(names)} symbols through {through}"
        )
    cube = np.full((5, len(index), len(names)), np.nan)  # o, h, l, c, v by day and symbol
    for col, name in enumerate(names):
        inside = days[name] <= last
        rows = np.searchsorted(index, days[name][inside])
        for k, field_name in enumerate("ohlcv"):
            cube[k, rows, col] = tables[name].column(field_name).to_numpy()[inside]
    o, h, low, c, v = cube
    factors = None
    if (root / "1DayRaw").is_dir():
        factors, _ = adjustment_factors(root, names, index.astype(str), c, until_year=None)
    return Bars(index.astype(str), o, h, low, c, v, tuple(names), factors)


def with_today_open(bars: Bars, opens: dict[str, float], date: str) -> Bars:
    """`bars` plus one row dated `date` holding only today's opening prices.

    Close, high, low and volume of the new row are NaN, so a `SleeveView` on the last row
    sees today's open and closes through yesterday. Symbols missing from `opens` get NaN;
    keys that are not in `bars.symbols` are ignored. The new row's adjustment factor is
    the previous row's (a split on the day itself is not known before the close).
    Raises `ValueError` when `date` is not after the last date of `bars`.
    """
    if len(bars.dates) and str(date) <= str(bars.dates[-1]):
        raise ValueError(f"date {date} is not after the last bar {bars.dates[-1]}")
    nan = np.full((1, len(bars.symbols)), np.nan)
    row = np.array([[float(opens.get(name, np.nan)) for name in bars.symbols]])
    factors = None
    if bars.factors is not None:
        previous = bars.factors[-1:] if len(bars.factors) else np.ones_like(nan)
        factors = np.vstack([bars.factors, previous])
    return Bars(
        np.append(bars.dates, str(date)).astype(str),
        np.vstack([bars.opens, row]),
        np.vstack([bars.highs, nan]),
        np.vstack([bars.lows, nan]),
        np.vstack([bars.closes, nan]),
        np.vstack([bars.volumes, nan]),
        bars.symbols,
        factors,
    )


def refresh_daily(
    root: Path,
    symbols: Sequence[str],
    *,
    end: date,
    client: Any = None,
    log: Callable[..., Any] = print,
    lock_timeout: float = REFRESH_LOCK_TIMEOUT,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = time.sleep,
    stop: Callable[[], bool] | None = None,
) -> None:
    """Download `1Day` and `1DayRaw` through `end` for `symbols` plus SPY and QQQ.

    Uses `hft.ml.download` (`download_bars`, `download_raw_daily`), so completed years
    are skipped, the last stored year is refetched and a re-adjusted history (split or
    dividend) is fetched again in full. Rewrites the manifest once at the end when one
    exists. Never touches `1Min`. Holds `hft.ml.download.refresh_lock` throughout; when
    another refresh holds it longer than `lock_timeout` seconds, one warning is logged and
    the refresh is skipped, so the runner trades on the data already on disk.

    A `HistoryError` for one symbol (retries exhausted) is logged and the remaining
    symbols are still refreshed; one error naming every failed symbol is raised at the end
    (`PartialRefreshError` when any symbol succeeded, plain `HistoryError` otherwise), after the manifest rewrite, so the runner's retry still triggers while the
    other files are current. Above `PACED_ABOVE` symbols, download calls start at least
    `PACE_SECONDS` apart (a refresh fetches about one request per call: only the last
    stored year), keeping a 493-name refresh under Alpaca's 200 requests a minute.

    `stop()` is checked before each symbol and while waiting for the lock; when it
    returns True the refresh rewrites the manifest for the names already written and
    raises `RefreshStoppedError`, so a runner's shutdown never waits out the whole refresh.
    """
    root = Path(root)
    wanted = sorted({*symbols, *BENCHMARKS})
    starts = {s.ticker: s.first_date for s in UNIVERSE}
    # Other bots refresh the same files at the same time (`refresh_lock`): one at a time.
    stopping = stop if stop is not None else (lambda: False)
    with refresh_lock(root, lock_timeout, stop=stopping) as locked:
        if not locked and stopping():
            raise RefreshStoppedError("refresh stopped while waiting for the refresh lock")
        if not locked:
            log(f"warning: refresh lock busy for {lock_timeout:.0f} s; using the data on disk")
            return
        paced = len(wanted) > PACED_ABOVE
        last_call = [None]

        def pace() -> None:
            if paced and last_call[0] is not None:
                wait = PACE_SECONDS - (clock() - last_call[0])
                if wait > 0:
                    sleep(wait)
            last_call[0] = clock()

        failed: list[str] = []
        for done, symbol in enumerate(wanted):
            if stopping():
                _refresh_manifest(root)
                raise RefreshStoppedError(
                    f"refresh stopped after {done} of {len(wanted)} symbols for shutdown"
                )
            try:
                pace()
                # An empty window list is enough: only minute bars are cut at session closes.
                download_bars(
                    symbol,
                    "1Day",
                    starts.get(symbol, DATA_START),
                    end,
                    root,
                    client=client,
                    windows=[],
                )
                pace()
                download_raw_daily(root, [symbol], client=client, log=partial(log), end=end)
            except HistoryError as error:
                log(f"{symbol:<6} refresh failed: {error}; continuing with the others")
                failed.append(symbol)
        _refresh_manifest(root)
        if failed:
            message = f"daily refresh failed for {len(failed)} symbols: {failed}"
            succeeded = len(wanted) - len(failed)
            if succeeded:
                raise PartialRefreshError(message, failed, succeeded)
            raise HistoryError(message)
