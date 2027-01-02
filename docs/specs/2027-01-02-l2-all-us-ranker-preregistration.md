# Pre-registration: rankers on the survivorship-reduced all-US panel (family L2, 2027-01-02)

L2 of the committed program (docs/specs/2026-12-31-ml-program-2027.md), designed from the
methods review (docs/research/2027-01-02-quant-methods-review.md) and the L1 result (models did
not beat the accruals rule on the S&P panel). Written before any return on the all-US panel is
computed. The review's prior probability of a candidate at the gate is about 7%; recorded here.

## Data

`data/us-all` (8,249 US common stocks 2009-01-02..2022-12-30 incl. delisted, PR #92) with
`data/us-all/universe.json` identity and delisting flags; fundamentals from `data/fsds` (SEC
Financial Statement Data Sets, 10-K facts, usable from the second session after filing, 548-day
staleness) joined by CIK through the universe map; FINRA consolidated short interest dated by its
publication date (only if the API history reaches 2015; otherwise the feature is dropped and the
drop disclosed). Names with `ticker_reuse_suspected` or `type_unknown` flags are excluded and
counted. Holdout 2023-2024 and test years never read.

## Liquidity tiers (pre-declared, reported separately)

Tier A: the 2,000 names with the highest trailing 63-day median dollar volume on each decision
date, cost model 5 bp half-spread (10 bp for names below $10 of price) plus the half-cent floor.
Tier B: the next 3,000 names, cost model 20 bp half-spread plus the floor. Names below $3, below
$5 million median daily dollar volume or within 63 sessions of their delisting date are excluded.
Delisting inside a hold is charged the panel's last available price minus 30% (terminal-return
sensitivity at -55% and -100% as controls).

## Features (at most 40, all rank-normalised per date within tier)

Fundamentals: accruals, gross profits over assets, return on assets, asset growth, book to
market, net share issuance (12 months), their one-year changes. Price and volume: returns over
21, 63, 126 and 252 sessions (126 and 252 skipping the last 21), 63-day volatility, 21-day
low-to-max, 63-day dollar-volume rank, 252-day maximum drawdown, idiosyncratic volatility
residual to the tier equal-weight index, Amihud illiquidity. Short interest: days to cover and
its 3-month change (if available). Target: 63- and 21-session forward return minus the tier
equal-weight holding return, rank-transformed per date.

## Gate before any portfolio

Rank IC per date, averaged per year and tier, with a year-block t-statistic (evaluation
conventions v2, issue #103). A model variant proceeds to portfolio scoring only if t >= 3 in the
tier; otherwise it is recorded as "IC gate fail" and counts as a trial.

## Models and trials (12 trials)

Walk-forward by calendar year 2015-2022 (train from 2010, minimum five years, purge and embargo
of 63 sessions, never refit inside a year), fixed hyperparameters: ridge regression on the
rank-normalised features; LightGBM (300 trees, depth 4, learning rate 0.05, feature fraction 0.7).
Trials = {ridge, lightgbm} x {tier A, tier B} x {hold 63, hold 21}, plus the accruals rule in each
tier at hold 63 as the named baseline (4 rule trials: accruals-top-decile-hold63 tier A/B and
accruals-top25 tier A/B). Portfolio: buy the top 10% of the tier by prediction, hold until the
name leaves the top 30% (band) or the hold ends, monthly rebalance, equal weight. Controls:
shuffled-target null per model and tier; tier equal-weight holding; momentum 126/21 top 10%;
terminal-return sensitivity; a variant with the short-interest feature dropped.

## Statistics and pass rule

Entry-day cohort series per tier; 98.75% block bootstrap; 3x costs; deflated Sharpe reported in
both the ledger convention and the full Bailey-Lopez de Prado form (conventions v2) at
`ledger_trials() + 12`; CSCV PBO across the 8 model variants. Pass: interval low > 0, 3x > 0,
excess over tier holding > 0. Candidate: DSR >= 0.9 (ledger form) and PBO < 0.5. `--record`
once by the controller; all 12 trial rows recorded whatever the result. Compute: CPU for ridge and
LightGBM; no GPU needed; wall cap 6 hours.

## What a result means

Candidate in tier A: an ML sleeve spec follows (holdout step, probation). Candidate in tier B only:
a paper feasibility study of small-cap execution costs precedes any sleeve. Pass below the gate: the
accruals rule remains the baseline; the tier-B accruals result decides whether a small-cap accruals
sleeve is pre-registered. Fail: L5 pretraining proceeds only if any model's rank IC gate passed;
otherwise the model lever is closed for daily data and the program moves to the Kalshi and
closed-end fund studies.

## Amendment 1 (2027-01-02): causal universe and series unit

*Timing, stated plainly.* The controller made this ruling with the owner's delegation and
intended it to apply before any return was computed. It reached the implementer after a first
full run (2027-01-02 08:10 ET), which scored the pre-registered look-ahead universe as the
trial set and this causal universe as a control. The plan defined both before any return
(commit 16c552c, 08:03 ET), so no variant is new. This amendment reclassifies a pre-declared
control as the trial, and the first run's results were seen before the reclassification.
The ledger entry carries that disclosure.

1. **Causal universe.** The rule "within 63 sessions of their delisting date are excluded"
   reads the future delisting date at decision time, so it is look-ahead and is removed from
   the trial universe. No delisting-date exclusion applies at decision time. A delisting
   inside a hold is charged the last available price minus 30%, with -55% and -100% as the
   sensitivity controls. The look-ahead universe is kept only as a disclosed control.
2. **Series unit.** "Entry-day cohort series" is replaced by the banded book as specified:
   monthly rebalance, equal weight, buy the top 10%, hold while in the top 30%. After 3
   monthly periods (hold 63) or 1 period (hold 21), a name stays only if it re-qualifies in
   the top 10%. The book is simulated as a daily-marked NAV, open to open, with costs
   charged on rebalance turnover. The excess is measured against the tier equal-weight
   holding, marked daily and cost-free. Statistics use `hft.ml.wave2.write_variant(hold=1)`
   on the daily returns (the tranche and combination sleeve convention). Per-trade
   statistics come from the book's round trips.

## Amendment 2 (2027-01-02): tier-B liquidity floor

Written before any tier-B return was computed; its counts come from the coverage step, which
computes no returns. Tier B as pre-registered is empty before 2020. The names passing the $3
price floor and the $5 million 63-session median dollar-volume floor number 1,377
(2012-06-01), 1,772 (2016-06-01), 1,983 (2020-06-01) and 2,240 (2022-06-01), so tier A takes
every one of them until 2020. Tier B averages 0 names per session in 2010-2019, 2 in 2020,
281 in 2021 and 170 in 2022.

Tier A stays exactly as pre-registered, apart from Amendment 1. Tier B becomes the names
after tier A, up to 3,000, that pass the $3 floor and a $1 million 63-session median
dollar-volume floor, at the same 20 bp cost model. Nothing else changes. The tier-B trials
run only under this definition: the pre-registered tier B has no data and is not a result.
The trial count stays 12.

*Disclosure.* The first run (08:10 ET) also scored tier-B variants under this floor, and
their results were seen before this amendment was committed.
