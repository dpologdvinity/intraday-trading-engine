# Pre-registration: twelve-month momentum on the test years

Written and committed before the test years were read by any rule.

## Why this is allowed

The [longer-horizons pre-registration](2026-10-25-longer-horizons-preregistration.md)
says the test years are run only for a rule that passed the holdout. Momentum did not:
its holdout mean was +75 bp a month but the interval (-100 to +277 bp) included zero.
This document is a deliberate, disclosed change of that plan, made after seeing the
development and holdout results, so the choice of rule is not blind. The reason is
that momentum is the only tested rule that beat its benchmark in both periods, at
three times the costs, with turnover small enough that costs barely matter, and the
holdout alone has too few months to decide. The analyst-drift rule is not run: it
stays failed.

## Rule

Unchanged from rule 1 of the earlier pre-registration: monthly 12-1 momentum, top 10 of
the 68 tradable symbols, equal weights, daily opens, half-spread plus 1 bp slippage per
side, benchmark equal-weight of all scored symbols. No parameter is changed or tuned.

## Run

`scripts/longer_horizons.py --final` once (registry `.state/longer-horizons-final.json`),
test years 2025-01-01 onward. It reports both rules; only momentum is judged.

## Pass rule

Passes only if on the test years the mean monthly excess is above zero, the lower
bound of its 98.75% block-bootstrap interval (the level already coded, kept so no
threshold is relaxed after the fact) is above zero, and the mean at three times the
costs is above zero. Also reported: the pooled holdout and test months.

## Expected outcome and limits

About 23 months give an interval of roughly +/-190 bp a month, so only an effect above
that passes; the likely outcome is "not shown". The 68 symbols were partly chosen in
2026 because they had risen, which flatters momentum. A pass would justify only a
forward paper test, never real money. A failure ends momentum as a candidate. The
result is recorded either way in `docs/longer-horizons-results.md`.
