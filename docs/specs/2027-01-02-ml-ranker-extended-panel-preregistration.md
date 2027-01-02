# Pre-registration: ML ranker on the extended survivorship-reduced S&P panel (family L1, 2027-01-02)

Owner instruction (2026-12-31): use machine learning; if it can be trained, test it. This is L1 of
the committed program (docs/specs/2026-12-31-ml-program-2027.md). Written before any model is
trained on the family J panel. Owner delegated all decisions.

## Data

The family J panel as merged in PR #90: prices `data/tiingo-long` (2010-2015 Tiingo, 2016-2022
SIP), point-in-time membership and identity verdicts, FSDS fundamentals for delisted filers joined
with companyfacts, the Amendment 1 tradable pool (names with a bar on the entry day). Nothing after
2022-12-30 is read; holdout 2023-2024 and the test years stay unread. Fundamentals are usable from
the second session after the filing date with the 548-day staleness rule (as in family J).

## Features (computed only from data available on the decision date)

Fundamentals: accruals, gross profits over assets, return on assets, asset growth (the four
factors of `hft/ml/fundamentals.py`) plus their cross-sectional percentile ranks on the date.
Price and volume: 21- and 126-day returns, 21-day return skipping the last 5 sessions, 63-day
realized volatility, 21-day low-to-max ratio, 63-day dollar-volume rank. Missing values are kept
as NaN for the tree model and median-imputed with missing indicators for the neural model. Target:
63-session forward return of the name minus the point-in-time equal-weight holding return over the
same window (rank-transformed per date for the ranker).

## Models and trials (4 trials)

Walk-forward by calendar year 2013-2022: train on all prior years from 2010 (minimum three
years), predict the next year, never refit inside a year. Fixed hyperparameters, no tuning on
the evaluation years.
1. `l1-gbm-top25-h63`: LightGBM ranker (lambdarank, 400 trees, depth 6, learning rate 0.03),
   daily entries, top 25 predicted names of the tradable pool, hold 63.
2. `l1-gbm-top25-h21`: the same model, hold 21 (target recomputed for 21 sessions).
3. `l1-mlp-top25-h63`: two-layer MLP (128, 64, dropout 0.2, Adam 1e-3, 30 epochs, early stop on
   the last training year), pointwise rank regression, hold 63.
4. `l1-ensemble-top25-h63`: mean of the two models' per-date ranks, hold 63.

Controls (not trials): the family J Amendment 1 accruals rule on the same dates (the rule the model
must beat), shuffled-target null for the GBM (labels permuted within date), point-in-time
equal-weight holding, rank IC per year for each model.

## Statistics and pass rule

Harness conventions: entry-day cohort series, 3x costs with the half-cent floor on raw prices,
block bootstrap 98.75% interval, folds by calendar year 2013-2022, deflated Sharpe at
`ledger_trials() + 4`, CSCV PBO across the four variants. Pass: interval low > 0, 3x > 0, excess
over holding > 0. Candidate: DSR >= 0.9 and PBO < 0.5. `--record` once by the controller.

## What a result means

Candidate: an ML sleeve spec follows (holdout step, probation). Pass below the gate with rank IC
above the accruals rule's implied IC: the model is a documented improvement and may be pre-registered
as an accruals replacement on the all-US panel (L2). Fail: the model lever on this data tier stays
closed and L2 uses the rule, not a learner, as its baseline.
