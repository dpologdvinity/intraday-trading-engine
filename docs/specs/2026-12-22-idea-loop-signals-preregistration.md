# Pre-registration: idea-loop signal families

Written and committed before any of the new families runs on real data. Part of plan 4
of the [multi-horizon profit system](2026-12-21-multi-horizon-profit-system-design.md).
The idea loop only proposes specs from the parameter spaces fixed here
(`hft.ideas.signals.SPACES`); nothing is added to a space after results are seen.

## Common rules

- **Entry convention.** A signal is a boolean `(days, symbols)` array. A True at row d
  means buy at the open of row d, so every rule decides from closes up to row d - 1
  (the exception is `turn_of_month`, which uses only the calendar dates). A NaN input
  never gives a True. No row reads a later row; a test poisons all rows after d and
  checks the signal at d does not change.
- **Hold values.** Each parameter combination is run at hold 1, 5 and 21 sessions.
- **Split.** Development years only (2016-2022). The holdout is not touched by this plan;
  `test` stays reserved.
- **Costs.** The harness traded-price model (`hft.ideas.harness`): universe half-spread
  plus 1 bp slippage per side, prices multiplied by the adjustment factors so the traded
  price is the raw price. The 3x-cost mean is reported alongside.
- **Pass rule.** The harness rule: the lower end of the moving-block bootstrap interval
  of the entry-day cohort means is above 0, and the mean at 3x costs is above 0. The
  excess over the cost-free equal-weight benchmark is reported, not gated.
- **Trial counting.** Every spec the loop runs is appended to the idea ledger and counts
  as one trial in the deflated Sharpe ratio, whether it passes or not. The trial count at
  run time is the ledger row count plus the prior trials, as `ledger_trials` computes.
  A spec that crashes is rerun unchanged; a spec is never dropped from the ledger.
- **Universe.** The 68-name universe of `data/ml/1Day`, as in earlier experiments.

## Families

### momentum (existing)

Buy the `top` names with the best `lookback`-session return, leaving out the last `skip`
sessions. Space: lookback {126, 252}, skip {0, 21}, top {5, 10, 20}. 12 combinations,
36 specs with the holds.

### reversal (existing)

Buy the `bottom` names with the worst `lookback`-session return. Space: lookback
{5, 10, 21}, bottom {5, 10}. 6 combinations, 18 specs.

### always (existing)

Hold everything with an open. It is the buy-and-hold reference with no parameters, not a
candidate, and is not counted in the grid.

### dual_momentum

Among names whose own `lookback`-session return (skipping the last `skip` sessions) is
above 0, buy the `top` with the best return. With fewer than `top` such names, buy only
those that qualify (possibly none). Space: lookback {126, 252}, skip {21}, top {5, 10}.
4 combinations, 12 specs.

### breakout

True on row d when the close of row d - 1 is at least the maximum close of the `window`
sessions ending at row d - 1 (that window includes row d - 1; it needs `window` closes).
Space: window {126, 252}. 2 combinations, 6 specs. The number of names per day is not
fixed.

### low_vol

Buy the `bottom` names with the lowest standard deviation of daily log returns over the
`window` sessions ending at row d - 1. Space: window {20, 60}, bottom {5, 10}.
4 combinations, 12 specs.

### turn_of_month

True on the last `days_before` sessions of a calendar month and the first `days_after`
sessions of the next, for every name with an open. Month boundaries come from the date
strings only. Space: days_before {1, 2}, days_after {1, 2}. 4 combinations, 12 specs.

### regime

Wraps another family (`inner`, one of momentum, reversal, dual_momentum, breakout,
low_vol, turn_of_month, with `inner_params` taken from that family's space above). True
only where the inner signal is True and the equal-weight universe index, as of the close
of row d - 1, is above its mean over the last `window` sessions. The index is the
NaN-aware mean over symbols of close divided by the symbol's first finite close, the same
construction as the fallback sleeve. Rows with fewer than `window` sessions are False.
Space: window {100, 200}; inner combinations total 32 (12 + 6 + 4 + 2 + 4 + 4), so 64
combinations and 192 specs with the holds.

### earnings_drift (deferred)

Not implemented in this task. A local table of 8-K filing dates exists
(`data/earnings/edgar-8k.parquet`, from `hft.ml.earnings`), but the signal interface
receives only `Bars`, which carries no filing dates, and a causal rule needs the
reaction session identified from the filing time. Adding that means extending
`load_bars` and `Bars` and fixing a reaction-session rule, which is a harness change.
The loop must not fetch from the network, so the family waits for that change and its
own pre-registration. It is not counted in the trial budget.

## Size of the space

| Group | Specs |
| --- | --- |
| momentum, reversal | 54 |
| dual_momentum, breakout, low_vol, turn_of_month | 42 |
| regime | 192 |
| Total | 288 |

The loop may run fewer specs but never one outside these spaces. With the deflated Sharpe
using the ledger count, running all 288 raises the bar for every later idea.

## Limits

- Daily bars give 7 development years, a short and regime-specific sample; a regime
  filter such as the 200-session mean is fitted to a few market cycles.
- Specs with the same signal and different holds, or neighbouring parameters, are highly
  correlated, so the trial count overstates independent tests but understates nothing.
- The universe is today's 68 names (survivorship); all families inherit that.
- Passing development is not a result. A candidate still needs a pre-registered holdout.
- Results go to the idea ledger and the loop's report either way.
