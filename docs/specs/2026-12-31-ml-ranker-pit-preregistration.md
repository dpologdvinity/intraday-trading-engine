# Pre-registration: cross-sectional ML ranker on the point-in-time universe (family G, 2026-12-31)

Owner instruction (2026-12-31): use Kaggle/Colab; keep trying. Owner delegated all decisions. Written
before any model is trained. Earlier model-based tests (ML day trader, RL, minute sequences, cross-
sectional nets) failed the gate on price features alone and on the survivorship-biased current-
constituent universe. This test changes the inputs, not the training budget: point-in-time
fundamentals and the point-in-time S&P membership mask (sprint 2 family H).

## Data

- `data/ml-broad` daily bars, development years 2016-2022; `--point-in-time` mask (members only,
  exclusions, date-added overrides) from `data/ml-broad/membership.json`; holdout 2023-2024 and the
  test years never read.
- Monthly cross-sections: one row per (month-start session d, member symbol) with features
  computed from information available before the open of d (closes through d-1; filings usable
  from the second session after filing; 548-day staleness):
  price/volume: momentum 126/21, 21-session return, 63-session volatility, 52-week-high proximity,
  63-session mean dollar volume (log), low-max 21; fundamentals (fundamentals and sprint-2
  pipelines): accruals, return on assets, gross profitability, asset growth, net issuance (12 m),
  book-to-market, earnings yield, free-cash-flow yield. Every feature is cross-sectionally
  percentile-ranked per date (missing -> 0.5 plus a missing indicator). Target: the 21-session
  forward return from the open of d to the open of d+21 minus the cross-sectional mean that date.

## Models and protocol

- Walk-forward by calendar year: train on all months with targets fully realised before the first
  decision of year Y (Y in 2018..2022; training starts with 2016-2017), predict every month of Y.
  Two models: `gbm` (LightGBM regressor on the demeaned target: 400 trees, depth 4, learning rate
  0.03, min 50 leaves, feature fraction 0.8, fixed seed set {1..5} averaged) on CPU; `mlp` (two
  hidden layers of 64, dropout 0.2, Adam 1e-3, 30 epochs, early stop on the last training year,
  seeds {1..5} averaged) on Kaggle GPU via the existing code/data datasets (fall back to CPU if the
  GPU quota is exhausted; disclosed). No hyperparameter search: these settings are fixed here.
- Picks: top {10, 25} by predicted score among members that date, equal weight, entry at the open
  of d, hold 21 (month-start cohorts only; the harness scores them as cohorts). Variants (5 trials):
  `gbm-top10`, `gbm-top25`, `mlp-top10`, `mlp-top25`, `ensemble-top25` (mean of the two models'
  per-date ranks).
- Controls (not trials): PIT accruals top 25 hold 63 and PIT momentum 126/21 top 10 hold 21 (the
  family-H rows); equal-weight PIT holding; a `features-shuffled` model (targets permuted within
  date) to show the pipeline's null.
- Statistics and pass rule as sprint 1 (`write_variant(hold=21, per_fold_3x=False)`, bootstrap,
  3x, DSR at `ledger_trials() + 5`, PBO per session over the 5). Feature importances and per-year
  rank IC are reported. `--record` once.

## Prior and what a result means

About 60 out-of-sample months on ~450 names is thin for a learned ranker; a fail is expected. A
candidate (DSR >= 0.9, PBO < 0.5) would go to the holdout registry; a pass below the gate joins
the probation candidates for forward paper evidence. Results: `docs/ml-ranker-pit-results.md`.
