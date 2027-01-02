# Plan: ML ranker on the extended survivorship-reduced panel (family L1)

Implements [the pre-registration](../specs/2027-01-02-ml-ranker-extended-panel-preregistration.md)
(issue #102). Written before any code and before any model is trained. Every choice the spec
leaves open is fixed here; later changes are bug fixes only and are logged in the progress
ledger (`.superpowers/sdd/2027-01-02-ml-ranker-extended-panel/`). Data and artifacts stay
local (`data/`, `artifacts/l1-ranker/`); nothing after 2022-12-30 is read.

## Task 1: panel inputs (reuse family J unchanged)

- Bars: `load_bars(data/tiingo-long, build.json symbols, "development")` (611 names, the
  development split stops at 2022-12-30; the script asserts the last date). Identity verdicts,
  the CIK per (symbol, year) and the FSDS fiscal tables come from the corrected Amendment 1
  data in `artifacts/accruals-ext/amendment-1/`. The point-in-time mask is
  `scripts/accruals_extended.py` `masks` (membership, identity, SIP exclusions, dead bars,
  sub-$1 member sessions). Half spreads: `universe_half_spreads(symbols, 5.0)`.
- Tradable pool on session d: panel names with a finite open on d (Amendment 1).
- Training rows: mask names in the tradable pool (point-in-time members only). The panel's
  non-members are mostly future index entrants, so training on them would teach
  survivorship. Scored rows: every tradable cell of 2013-2022, member or not.
- Picks: per session, the 25 highest scores of the tradable pool (ties to the lower column,
  `top_picks`), then `& mask`. This is Amendment 1's trial construction with the model
  score in place of the accruals percentile, so the accruals control and the four trials
  differ only in the score.

## Task 2: features (`hft/ml/ranker_ext.py`), 14 columns

Row d reads bars through d - 1 and filings usable on d (second session after filing,
548-day staleness, one CIK per (symbol, year) as in family J).

- `accruals`, `gp_a`, `roa`, `asset_growth`: `factor_matrix` on the fiscal table of the
  assigned CIK (family J's `accruals_matrix` generalised to the four factors; parity-tested).
- `<factor>_pct`: per-date percentile (average ties, (rank - 1) / (n - 1)) among tradable
  names with a finite value, at least 5 names, else missing; not direction-flipped.
- `ret_21` = close[d-1] / close[d-22] - 1; `ret_126` = close[d-1] / close[d-127] - 1;
  `ret_21_skip5` = close[d-6] / close[d-27] - 1; `vol_63` = std (ddof 1) of close-to-close
  returns on rows d-63..d-1.
- `low_max_21` = min(low[d-21..d-1]) / max(high[d-21..d-1]), the literal "21-day low-to-max
  ratio". Family G's `low_max_21` was the maximum daily return; L1 follows its own text.
- `dollar_volume_rank_63`: per-date percentile among tradable names of mean(close x volume)
  over rows d-63..d-1 (volume <= 0 missing; family G's dollar-volume definition).
- GBM input: the 14 raw columns with NaN kept. MLP input (not named by the spec, fixed
  here): per column, winsorise at the fold's training 1st/99th percentiles, impute the
  training median, z-score with the training mean and std, plus 14 missing indicators
  (28 inputs). All statistics come from the fold's training rows only.

## Task 3: targets and walk-forward

- `excess_h[d, s]` = open[d+h] / open[d] - 1 minus the equal-weight mean of the same over
  mask names with a valid hold-h trade on d (the harness's point-in-time holding), for
  h in {63, 21}; missing when the trade is invalid or exits after 2022-12-30.
- Ranker label (not named, fixed): per-date quintile grade of `excess_h` among the date's
  training rows, `floor(5 * (rank - 0.5) / n)` in 0..4, LightGBM's default label gains.
  MLP label: per-date `(rank - 0.5) / n - 0.5`, mean squared error.
- Test years 2013-2022. Year Y trains once on training rows dated from 2010-01-04 with a
  finite target whose exit row `d + h` is before the first session of Y; it predicts every
  scored row of Y. MLP early stopping: validation = those rows dated in Y - 1; fit = rows
  whose exit row is before the first session of Y - 1.

## Task 4: models (fixed, no search)

- GBM: LightGBM 4.7.0 native API, `lambdarank`, 400 rounds, `max_depth` 6, learning rate
  0.03; every other parameter at its LightGBM default (31 leaves, 20 rows per leaf,
  truncation level 30, normalised lambdas, no bagging or feature subsampling);
  deterministic, seed 1, 8 threads. Query groups are dates. Without subsampling the booster
  does not depend on the seed, so one fit per (model, year).
- `l1-gbm-top25-h21`: the same on the 21-session target and walk-forward.
- Null: the h63 GBM on labels permuted within date (`shuffle_within_date`, seed 0).
- MLP: 28 -> 128 -> 64 -> 1, ReLU, dropout 0.2 after both hidden layers, Adam 1e-3, up to
  30 epochs, the epoch with the lowest validation MSE kept. Batch 1024 and seeds 1-3
  averaged (not named, fixed here). CPU.
- Ensemble: mean of the per-date percentiles of the GBM h63 and MLP scores over the scored
  rows of the date.

## Task 5: evaluation and controls

- `evaluate_variant(bars, spreads, picks, hold=h, universe=mask, years=2013..2022)`,
  `write_variant(..., per_fold_3x=False)`, `wave2_summarize(method="ranker_ext",
  expected=4, pbo_per_session=True)`: DSR at ledger trials + 4, CSCV PBO over the 4 trials.
- Controls (`control: true`, not trials): the Amendment 1 accruals rule (trial 3 and 4
  construction) at holds 63 and 21 on 2013-2022; the shuffled null top 25 hold 63;
  point-in-time holding at holds 63 and 21. Before the trials, the Amendment 1 hold-63 rule
  on 2010-2022 must reproduce its recorded summary (51,961 trades, +183.8 bp excess).
- Rank IC per year: mean per-date Spearman of the score with `excess_h` over training
  rows of the test year, for each model, the null and the accruals rule (score = 1 -
  accruals percentile, rows with a value), and the models on the accruals rule's rows.
- Verdict under the spec: pass = CI low > 0, pooled 3x > 0, excess > 0; candidate = pass,
  DSR >= 0.9 and PBO < 0.5. `--record` is the controller's, never run here.

## Order

1. Plan and ledger. 2. Module and synthetic tests (`tests/test_ml_ranker_extended.py`).
3. `features`: panel, `features.json`, `counts.json`; the results doc with coverage and a
pending table is committed before any model is trained. 4. `train-gbm`, `train-mlp`
(`taskset -c 0-3,6-9`). 5. `run`, `summarize`. 6. Results, project history, README, PR.
