"""Fallback sleeve: cheap index exposure when the market trend is up, cash otherwise.

At each month's first row, if the equal-weight index of the universe closes above its
`trend_window`-row simple moving average, hold the `names` lowest-half-spread symbols that
have a valid close, equal weight. Otherwise return `[]`, which the backtester treats as
cash. It claims no edge (`expected_edge_bps = 0`) and so is exempt from the edge gate.

Trailing rows without any close are ignored: the live runner decides on a row that holds
only today's open (`hft.portfolio.live_bars.with_today_open`), so the trend and the
valid-close check use closes through yesterday. In a backtest this changes nothing as
long as no row has every close missing; the bars loaders build the calendar from the
symbols' own sessions, so each row carries at least one close.
"""

import numpy as np

from ..sleeve import Horizon, SleeveView, Target


class FallbackSleeve:
    """Monthly trend-filtered, lowest-spread equal-weight basket."""

    name = "fallback"
    horizon = Horizon.WEEKS
    hold = 21
    expected_edge_bps = 0.0
    exempt_from_edge_gate = True

    def __init__(
        self,
        half_spreads: dict[str, float],
        names: int = 5,
        trend_window: int = 200,
    ) -> None:
        if names < 1 or trend_window < 1:
            raise ValueError("names and trend_window must be at least 1")
        self.half_spreads = dict(half_spreads)
        self.names = names
        self.trend_window = trend_window

    def _trend_up(self, closes: np.ndarray) -> bool:
        """True when the equal-weight index sits above its `trend_window` SMA at the last row."""
        if len(closes) < self.trend_window:
            return False
        finite = np.isfinite(closes)
        has_close = finite.any(axis=0)
        if not has_close.any():
            return False
        first = closes[finite.argmax(axis=0), np.arange(closes.shape[1])]
        rebased = closes[:, has_close] / first[has_close]
        index = np.nanmean(rebased, axis=1)  # NaN-aware mean over symbols per row
        window = index[-self.trend_window :]
        if not np.isfinite(window[-1]):
            return False
        return bool(window[-1] > np.nanmean(window))

    def targets(self, view: SleeveView) -> list[Target]:
        """Targets on a month's first row; `[]` (hold or cash) elsewhere or in a downtrend."""
        if not view.is_month_start:
            return []
        closes = view.closes
        known = np.flatnonzero(np.isfinite(closes).any(axis=1))
        if not len(known):
            return []
        closes = closes[: known[-1] + 1]  # drop a live row that has only today's open
        if not self._trend_up(closes):
            return []
        last = closes[-1]
        ranked = sorted(
            (self.half_spreads[s], i)
            for i, s in enumerate(view.symbols)
            if s in self.half_spreads and np.isfinite(last[i])
        )
        picks = ranked[: self.names]
        if not picks:
            return []
        weight = 1.0 / len(picks)
        return [Target(view.symbols[i], weight, self.expected_edge_bps) for _, i in picks]
