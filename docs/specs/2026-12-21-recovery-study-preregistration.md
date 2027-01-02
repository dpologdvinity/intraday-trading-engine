# Pre-registration: drawdown recovery study

Written and committed before `scripts/recovery_study.py` is run on real data.

## Question

A multi-week strategy needs a drawdown stop. Instead of guessing one, ask the data:
how far below its peak can an equity curve fall before getting back to the peak within
a useful time becomes unlikely? The answer sets the multi-day guard limit.

## Data and curves

Development years only (2016-2022, `load_bars(..., "development")`); the holdout and
test years are not read. Three equity curves, each open-to-open and compounded:

1. Equal-weight universe: every tradable symbol with an open, rebalanced daily.
2. Momentum top 10: the registered `momentum` signal (lookback 252, skip 21, top 10),
   rebalanced every 21 sessions, equal weight, each position held 21 sessions.
3. Fallback proxy: the 5 universe names with the lowest estimated half-spread, equal
   weight, rebalanced daily.

No costs are applied. Costs shift the level of a curve by a few basis points a month and
do not change the shape of its drawdowns materially; the study measures shape.

## Measurement

Walk each curve with a running peak. A drawdown episode starts when equity falls below
the peak and ends when a new peak (at or above the prior one) is set. For each depth
from 2% to 20% in 1% steps, an episode counts once if it reached that depth at any
point. It counts as recovered for a horizon if a new peak occurred within that many
sessions of the first session at which the depth was reached. Horizons are 20, 60 and
120 sessions. An episode still open when the data ends counts as not recovered.

## Decision rule

The multi-day guard limit for a curve is the smallest depth at which the share
recovered within 60 sessions (recovered over episodes) is below 0.5, rounded down to a
whole percent. If no depth up to 20% has a share below 0.5, the limit is 20%. Depths
with no episodes are not eligible.

## Limits

Seven years contain few deep episodes, mostly the 2018 and 2020 selloffs, so deeper
rows rest on very few episodes and the counts are reported beside every share. The
curves overlap in time, so the three limits are not independent evidence. The daily 2%
halt and the intraday 5% latch are not changed by this study. Results go to
`docs/recovery-study-results.md` either way.
