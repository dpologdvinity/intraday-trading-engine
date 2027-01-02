# Point-in-time ML ranker (family G): results

Evaluation of the [pre-registered ML ranker](specs/2026-12-31-ml-ranker-pit-preregistration.md) on
the point-in-time universe built in [idea sprint 2](idea-sprint-2-results.md) (family H). Earlier
model-based tests (ML day trader, RL, minute sequences, cross-sectional nets) failed on price
features and on a survivor-biased universe. This test changed the inputs, not the training budget:
point-in-time fundamentals and a point-in-time membership mask. Five trials; development years only,
holdout and test years not read.

## Method

- Panel (`artifacts/sprint-g/counts.json`): 32,308 rows over 84 month-start dates, 339 to 423 members
  per date, 14 features (price/volume and fundamentals), each cross-sectionally percentile-ranked per
  date, plus missing indicators (missing values set to 0.5). Target: the 21-session forward return
  minus the cross-sectional mean that date.
- Walk-forward by calendar year, 2018 to 2022, training on months whose targets were fully realised
  before the first decision of the test year (2018 trains on 7,986 rows, 2022 on 27,230).
- Fixed hyperparameters, no search. GBM: LightGBM, 400 trees, depth 4, learning rate 0.03, minimum 50
  in a leaf, feature fraction 0.8, seeds 1 to 5 averaged. MLP: run on CPU, not on the Kaggle GPU as
  the pre-registration allowed (fallback, disclosed; `mlp.json` records `cpu_fallback: true`).
- Picks: top 10 or 25 by predicted score, equal weight, hold 21. Statistics and pass rule as in the
  sprint: 98.75% block-bootstrap interval, 3x costs, DSR at the running ledger count, CSCV PBO.

## Results

415 trials in the summary, PBO 0.90 (the family PBO is driven by how the five variants rank across
the CSCV splits). All five fail the ledger rule. Net is bp per trade; interval
and excess are over holding the same point-in-time names.

| Variant | Trades | Net bp | Interval (excess) | 3x bp | Excess bp | Sharpe | DSR | Ledger rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| gbm-top10 | 590 | +162.2 | -107 to +269 | +137.7 | +37.4 | 0.56 | 0.00 | fail |
| gbm-top25 | 1,475 | +158.1 | -24 to +146 | +133.8 | +33.4 | 0.62 | 0.00 | fail |
| mlp-top10 | 590 | +114.4 | -106 to +171 | +88.3 | -10.3 | 0.47 | 0.00 | fail |
| mlp-top25 | 1,475 | +122.5 | -64 to +130 | +98.0 | -2.2 | 0.58 | 0.00 | fail |
| ensemble-top25 | 1,475 | +128.3 | -91 to +152 | +103.8 | +3.6 | 0.56 | 0.00 | fail |

Rank information coefficient (`models.json`, mean over the walk-forward years): GBM +0.006, MLP
-0.002, ensemble +0.001; the shuffled-target model -0.012. By year the GBM reads -0.000 (2018), +0.052
(2019), +0.005 (2020), +0.011 (2021) and -0.044 (2022); the MLP and ensemble are also negative in
2022 (-0.060 and -0.057).

## Controls (not trials)

| Control | Net bp | Excess bp | Result |
| --- | ---: | ---: | --- |
| Shuffled-target GBM top 25 (null model) | +108.1 | -16.6 (interval -52 to -4) | fail |
| Point-in-time holding | +113.5 | -11.2 | fail |
| PIT accruals top 25 hold 63 (same window) | +653.6 | +342.6 | pass (DSR 0.25, prompt-only figure) |
| PIT momentum 126/21 top 10 hold 21 | +86.4 | -23.1 | fail |

The shuffled-target null sits below holding (-16.6 bp, interval -52 to -4), so an uninformed model
loses to holding here. The GBM variants are above it on the point estimate (+33 to +37 bp) without
an interval that excludes zero. The accruals control, computed on
the same 2018-2022 window, passes the ledger rule, so the rule that works is the simple one already
known; the models did not find anything additional, and momentum on this window is -23 bp.

Top features by GBM gain share: `vol_63` (0.099), `ret_21` (0.091), `low_max_21` (0.083),
`mom_126_21` (0.080), `high52` (0.078). Fundamental features (`btm`, `accruals`, `ep`) follow at
0.06 to 0.07 each. The model leans on volatility and short-term price features.

## What this means / Decision

- The model lever is closed for this data tier (daily bars, filings-based fundamentals, about 340
  members per date). None of 5 variants clears the ledger rule; the mean rank IC is near zero and
  negative in 2022 for all three models.
- The signal that does exist in the window is simple (accruals) and already known, and the
  ML models did not improve on it.
- Nothing is frozen; holdout and test years stay unopened.

## Disclosures

- The MLP trained on CPU (fallback), with the fixed pre-registered settings.
- Trials: 415 at summary time; PBO 0.90 is over the five variants.
- The accruals control DSR of 0.25 is a prompt-only figure, not read from a committed summary; the
  excess (+342.6 bp) is from `summary.json`.
