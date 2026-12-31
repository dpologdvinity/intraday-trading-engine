# Pre-registration: extended-history re-test on a survivorship-reduced panel (family I, 2026-12-31)

Owner instruction (2026-12-31): get to profitable faster. Agent's diagnosis: the bottleneck is
statistical power (seven development years cannot separate a Sharpe-1.2 rule from the best of 400
trials), not the supply of ideas. This test raises power by extending the sample backwards with
free, survivorship-reduced data, without adding new rules. Written before any long-history return is
computed. Owner delegated all decisions.

## Data ($0, downloaded with the Kaggle CLI already in place; nothing committed)

- Prices 2000-2017: Kaggle `borismarjanovic/price-volume-data-for-all-us-stocks-etfs` ("Huge Stock
  Market Dataset", CC0, ~8,500 US stocks and ETFs, daily OHLCV through 2017-11-10, includes names
  delisted before then). Stored under `data/kaggle-history/` (git-ignored) with a manifest (sha256,
  download date). Prices 2016-2022: the existing `data/ml-broad` SIP bars. Stitching: for each
  symbol the Kaggle series is used through 2015-12-31 and the SIP series from 2016-01-04; the
  overlap 2016-01..2017-11 is used only to CHECK the two sources (close ratio within 1% on 95% of
  overlapping sessions after split alignment; names failing the check are excluded and listed).
  The Kaggle series are split-adjusted but not dividend-adjusted; returns in 2000-2015 are therefore
  price returns for both the strategy and the holding benchmark (same bias on both sides; disclosed).
- Membership 2000-2022: Kaggle `devaangbarthwal/s-and-p-500-holdings-and-weights-spy-2000-2024`
  (yearly SPY holdings snapshots, September 30 of each year) for 2000-2015, the Wikipedia-derived
  `data/ml-broad/membership.json` for 2016-2022. A name is a member for a year when it appears in
  that year's snapshot; membership changes inside a year are therefore up to twelve months late
  (disclosed; this biases AGAINST momentum, which profits from new entrants).
- Coverage recorded before any return: per year 2000-2022, members in the snapshot, members with
  usable bars, share; names excluded by the overlap check; names excluded by the sprint-2
  ticker-identity rules.
- Costs: half-spread 5 bp default plus the half-cent floor plus 1 bp per side, 3x stress, as
  the harness; for 2000-2015 the half-cent floor uses the (split-adjusted) Kaggle close. Real
  spreads before decimalisation (2001) were wider; 2000 is kept but flagged.
- Holdout 2023-2024 and the test years are never read. Fundamentals are NOT part of this family
  (accruals needs filings for delisted companies; that is family J, separate pre-registration).

## Rules (2 trials) and controls

Both rules are the ledger's existing definitions, evaluated under the point-in-time membership
mask over 2001-01-02..2022-12-30 (2000 is warm-up for the 252-row lookbacks):

1. `momentum-126-21-top10-h21-pit-long`: momentum lookback 126 skip 21, top 10, hold 21.
2. `momentum-126-21-top25-h63-pit-long`: top 25, hold 63 (the sprint-1 intermediate-horizon
   analogue, so the result does not hinge on one parameter pair).

Controls (not trials): equal-weight PIT holding; the same two rules on 2001-2015 only and on
2016-2022 only (so the reader sees whether the extension changes the picture); the same two rules
without the mask on current constituents (the survivorship comparison).

## Statistics and pass rule

Harness conventions, with folds by calendar year 2001-2022 (22 folds), deflated Sharpe at
`ledger_trials() + 2`, bootstrap 98.75%, 3x per trade (`per_fold_3x=False`), PBO not estimable from
two variants (None). Pass: CI low > 0, 3x > 0, excess over PIT holding > 0. Candidate: DSR >= 0.9.
`--record` once.

## What a result means

Candidate: the first research-funded sleeve; the live momentum sleeve moves to the cap through the
allocator's own rules after the holdout registry step. Pass below the gate: momentum stays on
probation; family J (accruals on the extended panel) decides whether the longer sample is worth
building fundamentals for. Fail on the longer sample: momentum is retired from the live run.
