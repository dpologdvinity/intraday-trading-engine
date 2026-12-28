"""Daily-tranche momentum and low-accruals sleeves (overlapping entry cohorts).

A tranche sleeve decides on EVERY row instead of once a month. The tranche decided after
the close of row `r` fills at `opens[r + 1]` (the idea harness's entry row `d = r + 1`).
It stays in the target list for rows `r .. r + hold - 1` and drops out at row `r + hold`,
so it is sold at `opens[r + hold + 1] = opens[d + hold]`, exactly the harness exit. Each
live tranche holds `1 / hold` of the sleeve's capital, split equally over its names; the
target list is the per-symbol sum over live tranches, so total weight is `live / hold <= 1`.
The list is empty only while no tranche is live and nothing was held the row before. On the
row the last live tranche expires the sleeve returns the names it held with weight 0.0: the
backtester treats a non-empty list as the new book (so they are sold), whereas `[]` keeps
the book except on a month start. See
docs/specs/2026-12-28-tranche-sleeves-preregistration.md.

Rows must be visited in non-decreasing order (the backtester does); going backwards raises.
Each sleeve records `turnover`: per decision row, the sum over symbols of the absolute
change of the aggregated target weights (first row: the sum of the new weights).
"""

import numpy as np

from ..factors import FactorSource
from ..sleeve import Horizon, SleeveView, Target
from .accruals import EDGE_BPS, AccrualsSleeve
from .momentum import MOMENTUM_EDGE_BPS


class _TrancheBook:
    """Live tranches `(decision_row, {symbol: weight})` and their aggregated targets."""

    def __init__(self, hold: int, edge_bps: float):
        if hold < 1:
            raise ValueError("hold must be at least 1")
        self.hold = hold
        self.edge_bps = edge_bps
        self.turnover: list[float] = []
        self._tranches: list[tuple[int, dict[str, float]]] = []
        self._last_row = -1
        self._weights: dict[str, float] = {}
        self._cached: list[Target] = []

    def advance(self, row: int, new: dict[str, float] | None) -> list[Target]:
        """Expire old tranches, add `new` (names -> tranche-relative weights summing to 1)
        decided at `row`, and return the aggregated targets. Repeating a row returns the
        cached list without recording turnover again."""
        if row < self._last_row:
            raise ValueError(f"row {row} is before the last visited row {self._last_row}")
        if row == self._last_row:
            return list(self._cached)
        self._last_row = row
        self._tranches = [t for t in self._tranches if t[0] > row - self.hold]
        if new:
            self._tranches.append((row, {s: w / self.hold for s, w in new.items()}))
        total: dict[str, float] = {}
        for _, weights in self._tranches:
            for symbol, weight in weights.items():
                total[symbol] = total.get(symbol, 0.0) + weight
        names = set(total) | set(self._weights)
        self.turnover.append(sum(abs(total.get(n, 0.0) - self._weights.get(n, 0.0)) for n in names))
        if total:
            self._cached = [Target(s, w, self.edge_bps) for s, w in total.items()]
        elif self._weights:
            # The last live tranche just expired. `[]` would keep the backtester's book (and
            # the live runner's), so say "sell these" with zero-weight targets for one row.
            self._cached = [Target(s, 0.0, self.edge_bps) for s in sorted(self._weights)]
        else:
            self._cached = []
        self._weights = total
        return list(self._cached)


class TrancheMomentumSleeve:
    """Daily tranches of the top-`top` `lookback`/`skip` momentum names, held `hold` rows.

    The score at decision row `r` is `closes[r - skip] / closes[r - skip - lookback] - 1`,
    the harness `_lookback_return` score of entry row `r + 1`. A tranche forms only when at
    least `top` names have a finite score; ties break by column order (stable sort).
    """

    name = "tranche_momentum"
    horizon = Horizon.WEEKS

    def __init__(self, top: int = 10, lookback: int = 126, skip: int = 21, hold: int = 21):
        if top < 1 or lookback < 1 or skip < 0:
            raise ValueError("top and lookback must be at least 1 and skip not negative")
        self.top, self.lookback, self.skip, self.hold = top, lookback, skip, hold
        self.expected_edge_bps = MOMENTUM_EDGE_BPS
        self._book = _TrancheBook(hold, MOMENTUM_EDGE_BPS)

    @property
    def turnover(self) -> list[float]:
        """Per-decision-row sum of absolute target-weight changes."""
        return self._book.turnover

    def targets(self, view: SleeveView) -> list[Target]:
        """Aggregated targets of the live tranches after adding today's, if any."""
        row = view.row
        late = row - self.skip
        early = late - self.lookback
        new: dict[str, float] | None = None
        if early >= 0:
            closes = view.closes
            with np.errstate(divide="ignore", invalid="ignore"):
                score = closes[late] / closes[early] - 1.0
            ranked = np.flatnonzero(np.isfinite(score))
            if len(ranked) >= self.top:
                picks = ranked[np.argsort(-score[ranked], kind="stable")][: self.top]
                new = {view.symbols[i]: 1.0 / self.top for i in picks}
        return self._book.advance(row, new)


class TrancheAccrualsSleeve:
    """Daily tranches of the `top` lowest-accruals names, held `hold` rows.

    Ranking is `AccrualsSleeve.picks` (same percentile call and tie order). With fewer than 5
    ranked names there is no tranche that day; live tranches simply continue.
    """

    name = "tranche_accruals"
    horizon = Horizon.WEEKS

    def __init__(
        self, source: FactorSource, top: int = 25, hold: int = 63, edge_bps: float = EDGE_BPS
    ):
        self.hold = hold
        self.expected_edge_bps = edge_bps
        self._ranker = AccrualsSleeve(source, top=top, edge_bps=edge_bps)
        self._book = _TrancheBook(hold, edge_bps)

    @property
    def turnover(self) -> list[float]:
        """Per-decision-row sum of absolute target-weight changes."""
        return self._book.turnover

    def replace_source(self, source: FactorSource) -> None:
        """Swap the factor source (drops the cached matrix)."""
        self._ranker.replace_source(source)

    def targets(self, view: SleeveView) -> list[Target]:
        """Aggregated targets of the live tranches after adding today's, if any."""
        picks = self._ranker.picks(view)
        new = {view.symbols[i]: 1.0 / len(picks) for i in picks} if len(picks) else None
        return self._book.advance(view.row, new)
