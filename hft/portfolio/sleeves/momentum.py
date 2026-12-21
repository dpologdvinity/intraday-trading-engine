"""Momentum sleeve: hold the top-`top` 12-1 month momentum names, rebalanced monthly.

Picks come from `hft.trading.momentum.choose`, the same rule the paper bot runs.
"""

from ...trading.momentum import choose
from ..sleeve import Horizon, SleeveView, Target

# Validation-period lead of the momentum rule, bp per month, from
# docs/longer-horizons-results.md (+75 bp/mo). It failed its confidence interval, so the
# edge gate treats it as a claim to be tested, not a proven edge.
MOMENTUM_EDGE_BPS = 75.0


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
