"""Low-accruals sleeve: hold the lowest-accruals names, rebalanced monthly.

The factor evidence (docs/broad-universe fundamentals results) is a hold-63 rule; the
sleeve protocol rebalances on each month's first row with `hold = 21`, so this is a
monthly-rebalance approximation of that evidence. The series the allocator sees for this
sleeve therefore comes from the backtester run on this exact rule, not from the published
hold-63 numbers.
"""

import numpy as np

from ...ml.fundamentals_rank import factor_percentile
from ..factors import FactorSource
from ..sleeve import Horizon, SleeveView, Target

# Claimed edge per 21 sessions, in bp: the pre-registered accruals-solo hold-63 result of
# +363.6 bp per 63-session trade divided by 3. Source: docs/fundamentals-factors-results.md.
EDGE_BPS = 121.2


class AccrualsSleeve:
    """Equal-weight `1/len(picks)` on the `top` best-ranked (lowest accruals) names.

    Ranking is row-wise over names with a finite point-in-time accruals value (at least 5,
    else nothing is ranked). When nothing is ranked on a month start, the previous month's
    targets are repeated, or `[]` if there never were any.
    """

    name = "accruals"
    horizon = Horizon.WEEKS
    hold = 21

    def __init__(self, source: FactorSource, top: int = 25, edge_bps: float = EDGE_BPS):
        if top < 1:
            raise ValueError("top must be at least 1")
        self.source = source
        self.top = top
        self.expected_edge_bps = edge_bps
        self._previous: list[Target] = []
        self._cache: tuple[tuple, np.ndarray] | None = None

    def replace_source(self, source: FactorSource) -> None:
        """Swap the factor source and drop the cached matrix."""
        self.source = source
        self._cache = None

    def _matrix(self, view: SleeveView) -> np.ndarray:
        """Accruals matrix for the view's dates, cached per (rows, last date, symbols)."""
        key = (len(view.dates), str(view.dates[-1]), view.symbols)
        if self._cache is None or self._cache[0] != key:
            self._cache = (key, self.source.matrix(view.dates, view.symbols, "accruals"))
        return self._cache[1]

    def targets(self, view: SleeveView) -> list[Target]:
        """Targets on a month's first row; `[]` elsewhere.

        Fewer than 5 names with a finite accruals value is below the ranking floor of
        `factor_percentile`, so nothing is ranked and the previous month's targets are
        repeated (`[]` when there are none).
        """
        if not view.is_month_start:
            return []
        picks = self.picks(view)
        if len(picks) == 0:
            return list(self._previous)
        weight = 1.0 / len(picks)
        self._previous = [Target(view.symbols[i], weight, self.expected_edge_bps) for i in picks]
        return list(self._previous)

    def picks(self, view: SleeveView) -> np.ndarray:
        """Column indices of the `top` lowest-accruals names at `view.row`, best first.

        Empty when fewer than 5 names have a finite accruals value (the ranking floor of
        `factor_percentile`). Stable sort on -percentile keeps column order among ties.
        Shared with the daily-tranche accruals sleeve so both rank identically.
        """
        row = self._matrix(view)[view.row].reshape(1, -1)
        pct = factor_percentile(row, "accruals")[0]
        ranked = np.flatnonzero(np.isfinite(pct))
        if len(ranked) == 0:
            return ranked
        return ranked[np.argsort(-pct[ranked], kind="stable")][: self.top]
