"""Momentum sleeve: hold the top-`top` 12-1 month momentum names, rebalanced monthly.

Picks come from `hft.trading.momentum.choose`, the same rule the paper bot runs.
"""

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
    """Equal-weight `1/top` on the top momentum names at each month's first row."""

    name = "momentum"
    horizon = Horizon.WEEKS
    hold = 21

    def __init__(self, top: int = 10) -> None:
        if top < 1:
            raise ValueError("top must be at least 1")
        self.top = top
        self.expected_edge_bps = MOMENTUM_EDGE_BPS

    def targets(self, view: SleeveView) -> list[Target]:
        """Targets on a month's first row; `[]` (hold) elsewhere or without enough history."""
        if not view.is_month_start:
            return []
        month = str(view.dates[view.row])[:7]
        picks = choose(view.dates, view.closes, month, self.top)
        if picks is None:
            return []
        weight = 1.0 / self.top
        return [Target(view.symbols[i], weight, self.expected_edge_bps) for i in picks]
