"""Evidence-based allocator: how much paper capital each strategy sleeve gets.

Every sleeve is placed in exactly one tier from its out-of-sample evidence (daily
returns as fractions, 0.001 = 10 bp). Tiers are evaluated in this order:

* ``defunded``: a paper (or tracked) record of at least ``defund_window`` sessions whose last
  ``defund_window`` mean is negative and whose block-bootstrap interval reaches below
  zero. Weight 0.
* ``funded``: the validation series is at least ``MIN_DSR_DAYS`` long, its deflated
  Sharpe ratio is at least ``dsr_min`` and its probability of backtest overfitting is
  known and below ``pbo_max``; or the paper record has at least ``paper_sessions_min``
  sessions with a positive sum. Weight is a fractional Kelly weight clipped to
  ``[0, cap]``.
* ``probation``: validation mean is positive but the evidence above is missing. Weight
  ``probation``.
* ``unfunded``: everything else. Weight 0.

The defund check reads ``tracked_daily`` when it is given: the sleeve's record over
paper sessions and shadow sessions (sessions at weight 0, evaluated on paper prices
without capital). Shadow sessions decide only whether a sleeve is defunded or has
recovered; they never fund it, because the paper route of the funded tier reads
``paper_daily`` alone.

Whatever is not allocated goes to the fallback sleeve. Nothing here reads prices; it
only sees return series, so it cannot touch reserved final-test data.

Known limitations (no logic change yet):

* A "funded" sleeve can get weight 0: its Kelly weight is 0 when the pooled
  validation-plus-paper mean is not positive, while every probation sleeve still gets
  ``probation`` (5%). Funded is a tier, not a promise of capital.
* The defund rule reduces in practice to "the last ``defund_window`` (40) sessions have a
  negative mean": when the sample mean is negative, the bootstrap interval's lower end is
  below zero too. Without ``tracked_daily`` a sleeve at weight 0 builds no record and so
  can never recover; the portfolio paper runner passes its shadow record for that reason.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hft.ml.evaluate import TRADING_DAYS, deflated_sharpe
from hft.ml.rule_tests import block_interval

MIN_DSR_DAYS = 20  # a shorter validation series cannot earn funding through the DSR
DEFUND_BLOCK = 5  # moving-block length for the defund bootstrap
SUM_TOLERANCE = 1e-9


@dataclass(frozen=True)
class AllocatorConfig:
    """Allocation policy.

    ``trials_prior`` is the number of variants already tried by the research programme;
    a sleeve's deflated Sharpe is computed against ``max(evidence.trials, trials_prior)``.
    """

    probation: float = 0.05
    cap: float = 0.40
    dsr_min: float = 0.9
    pbo_max: float = 0.5
    paper_sessions_min: int = 20
    defund_window: int = 40
    kelly_fraction: float = 0.5
    trials_prior: int = 124


DEFAULT_CONFIG = AllocatorConfig()  # frozen, so safe as a shared default argument


def _finite_array(name: str, values: object) -> np.ndarray:
    """Return ``values`` as a 1-D float array, rejecting NaN/inf and other shapes."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


@dataclass(frozen=True)
class SleeveEvidence:
    """Out-of-sample evidence for one sleeve (daily returns as fractions).

    ``paper_daily`` may be empty. ``pbo`` is the probability of backtest overfitting, or
    ``None`` when it has not been estimated (then the deflated Sharpe cannot fund the
    sleeve). ``tracked_daily`` is the record over paper and shadow sessions in session
    order, used only by the defund (and recovery) check; ``None`` means the paper record.
    """

    validation_daily: np.ndarray
    paper_daily: np.ndarray
    trials: int
    pbo: float | None = None
    tracked_daily: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "validation_daily", _finite_array("validation_daily", self.validation_daily)
        )
        object.__setattr__(self, "paper_daily", _finite_array("paper_daily", self.paper_daily))
        if self.tracked_daily is not None:
            object.__setattr__(
                self, "tracked_daily", _finite_array("tracked_daily", self.tracked_daily)
            )


@dataclass(frozen=True)
class Allocation:
    """Weights per sleeve plus the fallback remainder; they always sum to 1."""

    weights: dict[str, float]
    fallback: float
    reasons: dict[str, str]

    def __post_init__(self) -> None:
        if any(w < 0 for w in self.weights.values()) or self.fallback < -SUM_TOLERANCE:
            raise ValueError("allocation weights must be non-negative")
        total = sum(self.weights.values()) + self.fallback
        if abs(total - 1.0) >= SUM_TOLERANCE:
            raise ValueError(f"allocation must sum to 1, got {total!r}")


def _is_flat(values: np.ndarray) -> bool:
    """True for an empty or exactly constant series.

    Float rounding leaves a constant series with a tiny non-zero std/variance, so an
    ``std <= 0`` test is not exact; the range is.
    """
    return len(values) == 0 or bool(np.ptp(values) == 0.0)


def _kelly_weight(evidence: SleeveEvidence, config: AllocatorConfig) -> float:
    """Fractional Kelly weight from validation+paper returns, clipped to ``[0, cap]``."""
    returns = np.concatenate([evidence.validation_daily, evidence.paper_daily])
    if _is_flat(returns):
        return 0.0
    mean, var = float(returns.mean()), float(returns.var())  # population variance
    if var <= 0.0 or mean <= 0.0:
        return 0.0
    return float(np.clip(config.kelly_fraction * mean / var, 0.0, config.cap))


def _is_defunded(evidence: SleeveEvidence, config: AllocatorConfig, seed: int) -> bool:
    """Recent record (paper plus shadow sessions when tracked) is negative on average and
    not clearly positive on any resample."""
    record = evidence.paper_daily if evidence.tracked_daily is None else evidence.tracked_daily
    if len(record) < config.defund_window:
        return False
    recent = record[-config.defund_window :]
    if float(recent.mean()) >= 0.0:
        return False
    low, _high = block_interval(recent, np.random.default_rng(seed), block=DEFUND_BLOCK)
    return bool(low < 0.0)


def _passes_dsr(evidence: SleeveEvidence, config: AllocatorConfig) -> bool:
    """Deflated Sharpe of the validation series (annualised) clears ``dsr_min``."""
    validation = evidence.validation_daily
    days = len(validation)
    if days < MIN_DSR_DAYS:
        return False
    if _is_flat(validation):
        return False
    std = float(validation.std(ddof=1))
    sharpe = float(validation.mean()) / std * np.sqrt(TRADING_DAYS)
    trials = max(evidence.trials, config.trials_prior)
    return deflated_sharpe(sharpe, trials, days) >= config.dsr_min


def _is_funded(evidence: SleeveEvidence, config: AllocatorConfig) -> bool:
    """Funded by validation (DSR and a known PBO) or by a long enough positive paper record.

    A missing PBO (``None``) fails the validation route: overfitting that was never
    measured is not evidence against it.
    """
    pbo_ok = evidence.pbo is not None and evidence.pbo < config.pbo_max
    if pbo_ok and _passes_dsr(evidence, config):
        return True
    paper = evidence.paper_daily
    return len(paper) >= config.paper_sessions_min and float(paper.sum()) > 0.0


def allocate(
    evidence: dict[str, SleeveEvidence],
    config: AllocatorConfig = DEFAULT_CONFIG,
    *,
    seed: int = 0,
) -> Allocation:
    """Assign each sleeve a tier and weight; the unallocated remainder is the fallback.

    Funded weights are scaled down proportionally when funded plus probation exceed 1
    (probation never scales). If probation alone exceeds 1, probation is scaled to sum
    to 1 and funded sleeves get 0.
    """
    reasons: dict[str, str] = {}
    funded: dict[str, float] = {}
    probation: dict[str, float] = {}
    for name in sorted(evidence):
        item = evidence[name]
        if _is_defunded(item, config, seed):
            reasons[name] = "defunded"
        elif _is_funded(item, config):
            reasons[name] = "funded"
            funded[name] = _kelly_weight(item, config)
        elif len(item.validation_daily) and float(item.validation_daily.mean()) > 0.0:
            reasons[name] = "probation"
            probation[name] = config.probation
        else:
            reasons[name] = "unfunded"

    probation_total = sum(probation.values())
    funded_total = sum(funded.values())
    if probation_total > 1.0:
        probation = {k: v / probation_total for k, v in probation.items()}
        funded = {k: 0.0 for k in funded}
    elif funded_total + probation_total > 1.0:
        scale = (1.0 - probation_total) / funded_total
        funded = {k: v * scale for k, v in funded.items()}

    weights = {name: 0.0 for name in evidence}
    weights.update(funded)
    weights.update(probation)
    fallback = max(0.0, 1.0 - sum(weights.values()))
    return Allocation(weights=weights, fallback=fallback, reasons=reasons)


class AllocatorLog:
    """Append-only JSON-lines record of every allocation decision."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def sessions(self) -> set[str]:
        """Session ids of the rows already written; torn or foreign lines are skipped."""
        if not self.path.is_file():
            return set()
        found = set()
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("session"), str):
                found.add(row["session"])
        return found

    def append(
        self, session_id: str, allocation: Allocation, evidence_summary: dict[str, object]
    ) -> None:
        """Write one line: session, weights, fallback, reasons and the evidence summary."""
        record = {
            "session": session_id,
            "weights": allocation.weights,
            "fallback": allocation.fallback,
            "reasons": allocation.reasons,
            "evidence": evidence_summary,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A line torn by a crash mid-write must not swallow this row: start a new line.
        torn = False
        if self.path.is_file() and self.path.stat().st_size:
            with self.path.open("rb") as existing:
                existing.seek(-1, 2)
                torn = existing.read(1) != b"\n"
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(("\n" if torn else "") + json.dumps(record, sort_keys=True) + "\n")
