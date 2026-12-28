# Pre-registration: multi-day drawdown guard for portfolio sleeves

Written and committed before any code for the guard exists and before any portfolio
paper session has run. It changes risk behavior, so the rule and the limits are fixed
here.

## Problem

The portfolio paper runner (`--strategy portfolio:<config>`) holds multi-day sleeves
(momentum, fallback) for weeks. The only loss bounds it has today are the account-wide
2% daily loss halt and the 5% peak-drawdown latch of `AccountGuard`. The 5% latch was
designed for intraday runs that flatten every day. On a multi-week sleeve it would
latch the whole account for the rest of the run after an ordinary drawdown, because a
5% dip is normal for a momentum book and takes weeks to recover. The recovery study
([results](../recovery-study-results.md), [pre-registration](2026-12-21-recovery-study-preregistration.md))
measured how deep a curve falls before a recovery within 60 sessions becomes unlikely
and derived multi-day limits.

## Rule

Each multi-day sleeve gets one `MultiDayGuard(limit, window=60)`.

1. Once per session the runner computes the sleeve's equity index at its session mark
   (below) and passes it to the guard with the session id.
2. The guard keeps the last 60 session equities, including the current one. Let `peak`
   be their maximum.
3. The sleeve halts when `equity <= peak x (1 - limit)` (inclusive).
4. The halt is released only by a strict new high: an equity above the peak in force when
   the halt began (`halt_peak`, saved with the guard), the recovery event of the study.
   Ageing never releases it. A halted sleeve cannot enter, so its index is often flat, and
   once the old peak left the window a flat value would tie the window maximum and look
   like a recovery. A sleeve that stays flat stays halted until the operator clears its
   saved guard state after review (see `docs/trading-spec.md`, "Multi-day sleeves").
   (Amended 2026-12-22 before any session ran: the first draft released on `equity >= peak`
   of the rolling window, which let a flat halt expire by ageing.)
5. A halt blocks that sleeve's new entries only. Exits, trims and the exit pass keep
   running every tick, and other sleeves are unaffected.
6. Observing the same session id twice (a restart after the mark) changes nothing.

Equity index: a sleeve's capital moves weekly with the allocator, so the guard is fed a
return index rather than dollars. At each mark the index is multiplied by
`1 + (profit now - profit at the last mark) / D`, where `D` is the larger of the sleeve's
allocator capital and the marked value of its holdings at the last mark (a sleeve whose
trims failed is measured against what it really held), and profit is
the sum over the sleeve's books of marked equity minus initial cash (fees included) and
the index does not move while `D` is zero. A non-positive index halts the sleeve. Resizing a sleeve therefore never
looks like a loss.

## Limits

| Sleeve | Limit | Source (recovery study, development years) |
| --- | --- | --- |
| momentum | 8% | Momentum top 10 curve |
| fallback | 10% | Equal-weight universe curve |

The study's third curve, the five lowest half-spread names, gave 16%. The fallback
basket is the five trend-filtered names with the lowest estimated costs, which makes its
shape closer to the diversified universe curve than to the spread proxy (which is five
names chosen by cost alone and has a much deeper tail). The tighter 10% is chosen on
that argument. It was not tuned on any outcome: no portfolio paper session has run, and
the holdout and test years are untouched.

Every traded multi-day sleeve must have an entry in `[multiday_drawdown]`; the config
fails to load without one, because with the account latch off this limit is the sleeve's
only drawdown bound. Momentum and fallback are multi-day by kind. A `series` sleeve never
trades or holds anything, so it has no guard to apply.

## What changes and what stays

- New: the per-sleeve rolling guard above, persisted with the run state and restored on
  start.
- Changed: in a portfolio run the account-wide 5% peak-drawdown latch is not applied,
  because every traded sleeve is multi-day and the latch would override the rolling
  guards with a permanent halt. The `AccountGuard` class and its intraday behavior are
  unchanged; the portfolio run turns its latch off only when no traded sleeve is
  intraday.
- Unchanged: the 2% account daily loss halt (peak tracking and daily reset), the
  broker's cash check on every buy, reconciliation, exit-first ordering, the
  `PortfolioBroker` activation and live guards, and all intraday fraction-based limits.

## Validation

Unit tests with synthetic equity (halts at the limit, never blocks exits, clears on a
new high, survives a restart, applies to the right sleeve only). No performance claim is
made: the guard bounds loss, and forward paper sessions will report how often it fires.

## Limits of this evidence

Seven development years hold few deep episodes (mostly 2018 and 2020), and the three
curves overlap in time, so the 8% and 10% limits rest on roughly one body of evidence.
The limits may be revised only by a new pre-registration after paper sessions exist.

## Amendment (2026-12-28): accruals sleeve

Added before the `accruals` sleeve kind ran any session. The guard's limit for the
`accruals` kind is 10% on the rolling 60-session window, the same as the fallback.
Annual-factor turnover is lower than momentum's (the sleeve rebalances monthly to
approximate a 63-session hold), so the tighter 8% momentum limit is not needed. The rule
is unchanged: entries only (exits are never blocked) and the same strict-new-high
release. No limit above this amendment changes, and the evidence-limits paragraph above
applies to the new limit as well.
