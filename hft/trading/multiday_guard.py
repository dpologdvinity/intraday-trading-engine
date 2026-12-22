"""Rolling drawdown guard for multi-day portfolio sleeves.

The pre-registration is `docs/specs/2026-12-22-multiday-guard-preregistration.md`; the
limits (momentum 8%, fallback 10%) come from `docs/recovery-study-results.md`. A sleeve that
holds names for weeks cannot use the intraday run's 5% peak-drawdown latch, which would
halt the whole account for the rest of the run after a normal dip. This guard instead
watches one sleeve's equity index once per session:

- it keeps the last `window` (60) session equities, the current one included;
- it halts the sleeve's NEW ENTRIES when `equity <= peak x (1 - limit)`, where `peak` is the
  largest equity in that window;
- the halt stays until the sleeve sets a new window high (`equity >= peak`), the recovery
  event the study measured, and not merely because an old peak aged out;
- the same session id observed twice (a restart after the mark) changes nothing.

The guard decides nothing about exits: the runner sells on every tick whatever this says.
Equities are `Decimal`s and the state is a plain JSON-able dict, like `AccountGuard`.
"""

from collections import deque
from decimal import Decimal

from ..account import decimal

HALT = "multiday_drawdown"
DEFAULT_WINDOW = 60

# Traded sleeve kinds that hold names for days or weeks. Intraday sleeves (none exist in the
# portfolio runner yet) would be the only ones under the account's 5% peak-drawdown latch.
MULTIDAY_KINDS = frozenset({"momentum", "fallback"})


class MultiDayGuard:
    """One sleeve's rolling drawdown halt (see the module docstring)."""

    def __init__(self, limit: float, window: int = DEFAULT_WINDOW) -> None:
        if not 0 < limit < 1 or window < 1:
            raise ValueError("invalid multi-day guard")
        self.limit = decimal(limit)
        self.window = window
        self.equities: deque[Decimal] = deque(maxlen=window)
        self.halted: str | None = None
        self.last_session: str | None = None

    def observe(self, session_id: str, equity: Decimal) -> str | None:
        """Record this session's equity once; return the halt reason or None."""
        if session_id == self.last_session:
            return self.halted
        equity = decimal(equity)
        if not equity.is_finite() or equity <= 0:
            raise ValueError(f"multi-day guard needs a positive equity, got {equity}")
        self.equities.append(equity)
        self.last_session = session_id
        peak = max(self.equities)
        if equity >= peak:
            self.halted = None  # a new window high: recovered
        elif equity <= peak * (1 - self.limit):
            self.halted = HALT
        return self.halted

    def to_state(self) -> dict:
        return {
            "equities": [str(e) for e in self.equities],
            "halted": self.halted,
            "last_session": self.last_session,
        }

    def restore(self, state: dict) -> None:
        self.equities = deque((decimal(e) for e in state["equities"]), maxlen=self.window)
        self.halted = state["halted"]
        self.last_session = state["last_session"]
