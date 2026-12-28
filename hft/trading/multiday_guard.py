"""Rolling drawdown guard for multi-day portfolio sleeves.

The pre-registration is `docs/specs/2026-12-22-multiday-guard-preregistration.md`; the
limits (momentum 8%, fallback 10%) come from `docs/recovery-study-results.md`. A sleeve that
holds names for weeks cannot use the intraday run's 5% peak-drawdown latch, which would
halt the whole account for the rest of the run after a normal dip. This guard instead
watches one sleeve's equity index once per session:

- it keeps the last `window` (60) session equities, the current one included;
- it halts the sleeve's NEW ENTRIES when `equity <= peak x (1 - limit)`, where `peak` is the
  largest equity in that window;
- the halt is released ONLY by a strict new high above the peak in force when the halt
  began (`halt_peak`), the recovery event the study measured. Ageing never releases it:
  a halted sleeve cannot enter, so its index is often flat, and once the old peak left the
  window the flat value would tie the window maximum and look like a recovery. A sleeve
  that stays flat stays halted until an operator clears its saved guard state (see the
  "Multi-day sleeves" subsection of `docs/trading-spec.md`);
- the same session id observed twice (a restart after the mark) changes nothing.

A non-positive equity (a ruined index) halts and never raises; it can only be released
by the operator. The guard decides nothing about exits: the runner sells on every tick
whatever this says.
Equities are `Decimal`s and the state is a plain JSON-able dict, like `AccountGuard`.
"""

from collections import deque
from decimal import Decimal

from ..account import decimal

HALT = "multiday_drawdown"
DEFAULT_WINDOW = 60

# Traded sleeve kinds that hold names for days or weeks. Intraday sleeves (none exist in the
# portfolio runner yet) would be the only ones under the account's 5% peak-drawdown latch.
MULTIDAY_KINDS = frozenset({"momentum", "fallback", "accruals"})


class MultiDayGuard:
    """One sleeve's rolling drawdown halt (see the module docstring)."""

    def __init__(self, limit: float, window: int = DEFAULT_WINDOW) -> None:
        if not 0 < limit < 1 or window < 1:
            raise ValueError("invalid multi-day guard")
        self.limit = decimal(limit)
        self.window = window
        self.equities: deque[Decimal] = deque(maxlen=window)
        self.halted: str | None = None
        self.halt_peak: Decimal | None = None  # the window peak when the current halt began
        self.last_session: str | None = None

    def observe(self, session_id: str, equity: Decimal) -> str | None:
        """Record this session's equity once; return the halt reason or None."""
        if session_id == self.last_session:
            return self.halted
        equity = decimal(equity)
        if not equity.is_finite():
            raise ValueError(f"multi-day guard needs a finite equity, got {equity}")
        self.equities.append(equity)
        self.last_session = session_id
        peak = max(self.equities)
        if self.halted is not None:
            if self.halt_peak is not None and equity > self.halt_peak:
                self.halted = self.halt_peak = None  # a strict new high: recovered
        elif equity <= peak * (1 - self.limit):
            self.halted, self.halt_peak = HALT, peak
        return self.halted

    def to_state(self) -> dict:
        return {
            "equities": [str(e) for e in self.equities],
            "halted": self.halted,
            "halt_peak": None if self.halt_peak is None else str(self.halt_peak),
            "last_session": self.last_session,
        }

    def restore(self, state: dict) -> None:
        self.equities = deque((decimal(e) for e in state["equities"]), maxlen=self.window)
        self.halted = state["halted"]
        peak = state.get("halt_peak")
        self.halt_peak = None if peak is None else decimal(peak)
        self.last_session = state["last_session"]
