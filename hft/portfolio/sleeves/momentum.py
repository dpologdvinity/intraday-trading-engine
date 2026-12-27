"""Momentum sleeve: hold the top-`top` 12-1 month momentum names, rebalanced monthly.

Picks come from `hft.trading.momentum.choose`, the same rule the paper bot runs.
"""

import numpy as np

from ...trading.momentum import choose
from ..sleeve import Horizon, SleeveView, Target

# Claimed gross edge per round trip before costs, in the units of
# `Target.expected_edge_bps`. Source: experiment 19, docs/longer-horizons-results.md,
# rule 1, DEVELOPMENT years 2017-2022 only (the 2023-2024 holdout figure is not used):
# +61 bp a month net excess over the equal-weight benchmark. Each monthly holding is one
# round trip, and that study charged each symbol's half-spread plus 1 bp slippage per
# side with no half-cent floor; the mean half-spread over its 68 symbols is 2.0 bp, so
# the mean round trip costs 2 * (2.0 + 1.0) = 6.0 bp. Gross edge = 61 + 6 = 67 bp.
# The development interval (-48 to +166 bp) includes zero, so the edge gate treats this
# as a claim to be tested, not a proven edge.
MOMENTUM_EDGE_BPS = 67.0


class MomentumSleeve:
    """Equal-weight `1/top` on the top momentum names at each month's first row.

    With `vol_target` set (annualised, e.g. 0.10) the sleeve is volatility-managed (wave 2
    method C): every weight is `s / top` with `s = min(1, vol_target / sigma)`, where
    `sigma` is the annualised (sqrt(252)) std of the equal-weight daily close-to-close
    returns of the CURRENT picks over the last `vol_window` rows ending at `view.row`
    (closes through the decision row only; the order fills at the next open). Proxy
    choice: the sleeve cannot see its own realised return series, so the picks' own
    trailing returns stand in for it. `s = 1` when sigma is zero or NaN or fewer than
    `vol_window` returns exist. The scale is never above 1 (no leverage); the rest is cash.
    `vol_target=None` reproduces the unscaled sleeve exactly. `scales` records `s` by
    decision date for reporting.
    """

    name = "momentum"
    horizon = Horizon.WEEKS
    hold = 21

    def __init__(self, top: int = 10, vol_target: float | None = None, vol_window: int = 63):
        if top < 1:
            raise ValueError("top must be at least 1")
        if vol_target is not None and vol_target <= 0:
            raise ValueError("vol_target must be positive")
        if vol_window < 2:
            raise ValueError("vol_window must be at least 2")
        self.top = top
        self.vol_target = vol_target
        self.vol_window = vol_window
        self.scales: dict[str, float] = {}
        self.expected_edge_bps = MOMENTUM_EDGE_BPS

    def targets(self, view: SleeveView) -> list[Target]:
        """Targets on a month's first row; `[]` (hold) elsewhere or without enough history."""
        if not view.is_month_start:
            return []
        month = str(view.dates[view.row])[:7]
        picks = choose(view.dates, view.closes, month, self.top)
        if picks is None:
            return []
        scale = self._scale(view, picks)
        if self.vol_target is not None:
            self.scales[str(view.dates[view.row])[:10]] = scale
        weight = scale / self.top
        return [Target(view.symbols[i], weight, self.expected_edge_bps) for i in picks]

    def _scale(self, view: SleeveView, picks: list[int]) -> float:
        """`s` for the picks at `view.row`; 1.0 when unscaled or history is too short."""
        if self.vol_target is None:
            return 1.0
        window = np.asarray(view.closes[: view.row + 1][-(self.vol_window + 1) :, picks], float)
        if len(window) < self.vol_window + 1:
            return 1.0
        returns = window[1:] / window[:-1] - 1.0
        portfolio = returns.mean(axis=1)  # equal-weight picks
        sigma = (
            float(np.std(portfolio, ddof=1)) * np.sqrt(252.0)
            if np.isfinite(portfolio).all()
            else np.nan
        )
        if not np.isfinite(sigma) or sigma <= 0.0:
            return 1.0
        return float(min(1.0, self.vol_target / sigma))
