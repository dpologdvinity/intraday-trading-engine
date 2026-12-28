# Research wave 2: pre-registered methods on daily bars (2026-12-27)

Owner instruction (2026-12-27): keep working until the system is profitable; use Kaggle and
Google Colab Pro. Owner delegated all design decisions (2026-12-25). Every choice below is the
agent's call, recorded before any run. The ledger stands at 312 trials; each method adds its
variants to the count at run time (`ledger_trials() + variants`).

## Why these four

Everything tried so far fails under realistic costs: per-name regression trees on raw daily
features, minute-bar nets, RL, rule families, and more breadth for momentum. Three structural
gaps remain cheap to test on CPU, and one needs a GPU:

| Method | What is new | Compute |
| --- | --- | --- |
| A. Meta-labelled momentum | A second model decides WHICH momentum entries to take; the primary signal is unchanged | CPU |
| B. Cross-sectional ranking | Features rank-normalised per day across names; a learning-to-rank objective instead of per-name regression | CPU |
| C. Volatility-managed momentum | Scale the momentum sleeve's exposure by realised volatility toward a target | CPU |
| D. Cross-sectional daily net | A transformer attends ACROSS names within a day over their last 60 daily bars; listwise loss | GPU (Kaggle base, Colab Pro heavy) |

## Shared conventions (all methods)

- Data: `data/ml` (68 names) and `data/ml-broad` (493 S&P 500 names plus SPY and QQQ for the
  market features; survivorship disclosed as in the broad pre-registration). Development
  years 2016-2022 only; folds validate 2019-2022, train on all earlier sessions minus a
  21-session embargo (`hft.ml.folds`); holdout 2023-2024 and the test years are never read.
- Hold-21 label and costs: enter at `opens[d]`, exit at `opens[d+21]`; cost per side
  `max(half_spread_bp, half-cent floor on the traded open) + 1 bp`; broad names outside the
  ML universe use the 5 bp default half-spread; 3x stress multiplies both sides. Daily series
  = mean over that day's entries (cohort) of net trade returns, as the idea harness does;
  holding = equal-weight universe return over the same 21-session hold.
  Clarification (2026-12-27, implementation): holding = equal-weight universe return over
  the same 21-session hold, before costs (gross; stricter).
- Statistics: moving-block bootstrap CI (98.75%), deflated Sharpe at the trial count at run
  time, CSCV PBO (16 blocks) over each method's variant set. Listing rule: CI low > 0 and
  3x net > 0 and excess over holding > 0 ("pass"). Allocator candidate: DSR >= 0.9 and
  PBO < 0.5. A candidate then gets a seed re-run (seeds 1, 2) before any holdout.
- Controls: equal-weight holding; the unfiltered momentum (for A and C); an L2-regression
  twin of every ranking model (for B and D) so the ranking objective's contribution is visible.
- Ledger: one row per variant (sleeve-row convention for series-based methods C and D;
  rule-row convention for A and B, with the signal cell naming the method), marker
  ` [broad:sp500-2026-12-26]` where the broad universe is used.
  Implementation note (Task 1): A and B rows also use the signal cell `sleeve` (the ledger
  parser accepts only harness signals or `sleeve`); the idea cell starts with the method
  (`meta <variant> <name>`, `rank ...`).

## A. Meta-labelled momentum

- Primary: `momentum lookback=126 skip=21 top=10 hold=21` entries on each universe.
- Secondary features at entry day d (all from data through d-1 plus the day's open):
  the 21 daily features of `hft.ml.features`, the momentum score and its cross-sectional
  percentile, the 63-session realised volatility percentile, days since the last entry of the
  same name. Label: net trade return > 0.
- Model: LightGBM binary classifier (31 leaves, min 200 rows per leaf, lr 0.03, early stopping
  on the last 15% of training sessions by date), refit per fold.
- Decision variants: take entries with p >= tau, tau in {0.55, 0.65}; and "size by p"
  (weight proportional to p among the day's taken entries). Universes {68, 493}.
  6 variants. Pass additionally requires a higher DSR than the unfiltered momentum on the
  same universe (otherwise the filter adds nothing).

## B. Cross-sectional ranking (LightGBM)

- Features: the 21 daily features rank-normalised per day across valid names (percentile in
  [0, 1]); the raw `short_history` flag kept.
- Label: hold-21 net return; relevance for `lambdarank` = decile of the day's net returns
  (0-9); group = one day.
- Models: `lambdarank` (31 leaves, min 200, lr 0.03, early stopping as above) and the L2
  regression twin on the same rank-normalised features.
- Portfolio: each day enter the top-N by predicted score, N in {10, 25}, hold 21, equal
  weight. Universes {68, 493}. 2 objectives x 2 N x 2 universes = 8 variants.

## C. Volatility-managed momentum

- Sleeve: `MomentumSleeve(top=10)` with exposure scale `s = min(1, sigma_target / sigma_63)`
  where `sigma_63` is the annualised volatility of the equal-weight momentum portfolio's own
  daily returns over the last 63 sessions, computed at each month-start decision; weights
  `s / top` each, remainder cash. Targets in {10%, 15%} annualised. 2 series from the plan-1
  backtester (development years), scored by the sleeve rule next to the unscaled series.

## D. Cross-sectional daily net (GPU)

- Input per name and day: the last 60 daily bars as 5 channels (log return, log volume
  ratio to its 20-day mean, high-low range, open gap, close-open) plus the 21 daily
  features; names of a day form one set. Model: per-name GRU encoder (width 64) over the 60
  bars, concatenated with the features, then 2 transformer layers attending across the names
  of the day (set attention), a linear head to one score per name.
- Loss: ListMLE on the hold-21 net return within each day (plus an L2 twin control on the
  same architecture). AdamW lr 1e-3, wd 1e-4, batch = 8 days, <= 12 epochs, early stopping on
  the last 15% of training sessions, AMP on CUDA, seed 0, fixed input scaling.
- Portfolio: top-N by score daily, N in {10, 25}, hold 21. Universe 493 (the cross-section
  is the point). Kaggle base grid: {ListMLE, L2} x {10, 25} = 4 variants, 6 h cap.
- Colab Pro heavy run (owner starts it; notebook needs only "Run all" and the Kaggle token
  in Colab secrets): the same 4 variants with seeds {1, 2}, width 128 and <= 24 epochs
  (8 runs); results uploaded as a new version of the private Kaggle dataset
  `kaitlynbassford/hft-colab-results` so they are collected from here. Scored together
  with the Kaggle runs; a seed-stable pass is required for a candidate.
- Correction (2026-12-27): the Colab heavy run is executed by the agent through the official
  `colab` CLI (`colab run`/`colab exec` of `scripts/xsec_colab.py`, then `colab download`;
  see `docs/research/colab-runbook.md`), not by the owner with "Run all". Its variants land
  directly in `artifacts/wave2/xsec/` next to the Kaggle base grid (config field `source`:
  `kaggle` or `colab`) and are scored in one pooled summary and PBO matrix of 12 variants. No
  `kaitlynbassford/hft-colab-results` Kaggle dataset is used. Parameters and trial count are
  unchanged.

## Trials and order

A (6), B (8), C (2), D (4 Kaggle + 8 Colab) = 28 variants over the current 312. CPU methods
run first (A, B, C), then D on Kaggle while the Colab notebook is handed to the owner.

## Artifacts

`artifacts/wave2/{meta,rank,volmom,xsec}/...` in the sleeve layout (`oos-daily.npy`,
`oos-dates.npy`, `config.json`, `summary.json`), results in `docs/research-wave-2-results.md`,
ledger rows, project-history entries. Nothing is frozen or deployed by this spec.

## Cost and risk

$0 (local CPU, Kaggle quota, the owner's Colab Pro). Risk: more negative results, each
raising the deflated-Sharpe bar slightly for what follows; accepted by the owner.

## Correction recorded after the first GPU run (2026-12-27)

Sections A, B and D say "the 21 daily features of `hft.ml.features`". `DAILY_FEATURES` has 23
columns (the five weekday one-hots were miscounted). Methods A and B read the width from the
frame and were unaffected; the cross-sectional net hard-coded 21 and every Kaggle and Colab
variant failed before training (`could not broadcast (N,23) into (N,21)`). The width now
follows `DAILY_FEATURES`; no parameter, loss, grid or trial count changed, and no result was
produced by the failed runs.
