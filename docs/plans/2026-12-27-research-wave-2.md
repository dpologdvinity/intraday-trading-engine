# Research Wave 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run the four pre-registered methods of research wave 2 (meta-labelled
momentum, cross-sectional ranking, volatility-managed momentum, cross-sectional daily net on
GPU) with shared hold-21 labels, costs and scoring, and record every result.

**Architecture:** `hft/ml/hold21.py` provides the shared hold-21 label/cost matrices and the
cohort daily series on either universe; `hft/ml/xsec_features.py` provides per-day rank
normalisation. Methods A and B are CPU LightGBM modules with walk-forward folds reusing
`hft.ml.folds`; C extends `MomentumSleeve` and the validation-series script; D is a torch
module with a Kaggle notebook and a Colab notebook that uploads results to a private Kaggle
dataset. All write sleeve-layout artifacts and are scored by one `wave2_summarize` entry.

**Tech Stack:** Python 3.12, numpy, lightgbm 4.7 (`lambdarank`), torch, existing `hft.ml`,
`hft.ideas`, `hft.portfolio`; Kaggle CLI; Colab (owner-run).

**Spec:** `docs/specs/2026-12-27-research-wave-2-design.md` (binding constants).

## Global Constraints

- Development 2016-2022 only; folds validate 2019-2022 with a 21-session embargo
  (`hft.ml.folds.yearly_folds` semantics by SESSION); no code path reads dates
  `>= folds.HOLDOUT_START`; reserved sessions refused.
- Hold-21: enter `opens[d]`, exit `opens[d+21]`; per-side cost `per_row_costs` (half-spread
  or half-cent floor on the traded open, plus 1 bp); broad names outside `UNIVERSE` use 5 bp;
  3x multiplies both sides; a trade with a missing open at either end is not taken.
- Daily series = mean net return of the day's entry cohort (0 when none); holding =
  equal-weight universe hold-21 return of the same day; artifacts in the sleeve layout
  (`oos-daily.npy` float64, `oos-dates.npy` 'U10', `config.json`, `summary.json` with
  `folds`, `at_3x`, `mean_daily_difference`, `mean_sharpe`, `trades`).
- Scoring: `wave2_summarize(out, method, trials, expected)` computes per-variant DSR (mean fold
  Sharpe, pooled days, trials = `ledger_trials() + expected` at run time), CSCV PBO over the
  method's variants (16 blocks, only on a complete set), pass (CI low > 0, 3x > 0, excess > 0),
  candidate (DSR >= 0.9 and PBO < 0.5); ledger rows with the conventions in the spec.
- Spec constants verbatim: A tau {0.55, 0.65} + size-by-p, LightGBM 31 leaves/min 200/lr
  0.03/early stop last 15% sessions; B deciles 0-9, group = day, N {10, 25}; C sigma_63,
  targets {10%, 15%}, `s = min(1, target / sigma_63)`; D GRU width 64 over 60 bars + 21
  features, 2 set-attention layers, ListMLE and L2 twin, AdamW 1e-3/1e-4, batch 8 days,
  <= 12 epochs, seed 0, N {10, 25}; Colab: seeds {1, 2}, width 128, <= 24 epochs.
- `data/ml-broad` must contain SPY and QQQ before any broad feature frame is built
  (controller downloads them; code asserts their presence and names the fix).
- Python 3.12, ruff 100, docstrings, Conventional Commits, no `Co-Authored-By`, no absolute
  home paths, never print environment values or the Kaggle token; tests synthetic, seconds;
  heavy local runs on cores 0-3,6-9 (4-5 are live bots).

## Review Focus

1. A rank-normalised feature must use only the day's own cross-section (no future days) and
   exclude invalid names from the percentile; test in Task 1.
2. The hold-21 label for day d must never be computable from data after `opens[d+21]`, and
   the fold's training set must exclude the 21 sessions before the validation year so no
   training label overlaps validation prices; test in Tasks 1 and 3.
3. Meta-labelling must train only on PRIMARY entries from training sessions and score only
   primary entries in the validation year; the unfiltered control must be computed from the
   same entries; test in Task 2.
4. The volatility scale must use the portfolio's returns through the decision row only; test
   in Task 4.
5. The set-attention model must not leak across days (a batch of days attends within each
   day only) and the ListMLE loss must ignore names without a label; test in Task 5.

---

### Task 1: Shared hold-21 labels, rank features, broad data check, scoring

**Files:**
- Create: `hft/ml/hold21.py`, `hft/ml/xsec_features.py`, `hft/ml/wave2.py`
- Modify: `hft/ml/sleeve_search.py` (`load_development(root, symbols, split, *, default_bps=None)`)
- Test: `tests/test_ml_hold21.py`, `tests/test_ml_xsec_features.py`, `tests/test_ml_wave2.py`

**Interfaces:**
- Consumes: `hft.ideas.harness.load_bars`, `per_row_costs`, `Bars`; `hft.ml.features.daily_frame`; `hft.ml.folds.yearly_folds`, `HOLDOUT_START`; `hft.ml.evaluate.deflated_sharpe`, `report`; `hft.ml.rl_train.pbo`; `hft.ideas.harness.ledger_trials`, `append_ledger_row`, `LEDGER_COLUMNS`; `hft.ml.sleeve_search.ledger_row` style.
- Produces: `HOLD = 21`; `hold21_matrices(bars, half_spreads, *, multiple=1.0) -> Hold21(gross (D,S), net (D,S), cost_entry (D,S), valid (D,S))` (NaN where either open is missing or `d+21 >= D`); `cohort_series(net, picks (D,S) bool) -> np.ndarray (D,)` (mean over picked names with finite net, 0 when none); `holding_series(hold21) -> np.ndarray (D,)` (equal-weight over valid names); `fold_rows(dates, year, embargo=21) -> (train_idx, stop_idx, valid_idx)` (train sessions `< year` minus the last 21 before the year, stop = last 15% of train by date, valid = sessions in `year` whose exit `d+21` also lies `<= last session of year`? NO: validation entries are all sessions of the year; their exits may run into the next year's prices, which are still development data; state this); `rank_normalise(x (D,S,F), valid (D,S)) -> (D,S,F)` (per-day percentile in [0,1] over valid names, NaN elsewhere; a day with < 5 valid names -> NaN); `broad_market_check(root)` raising `FileNotFoundError("data/ml-broad lacks SPY/QQQ: run python -m hft.ml.download --timeframe 1Day --root data/ml-broad --symbols SPY QQQ")` when missing; `wave2.write_variant(out, name, config, folds: dict[year, FoldResult], daily, dates)` and `wave2_summarize(out, *, method, trials=None, expected, ledger=None, record=False) -> dict` (DSR/PBO/pass/candidate per the spec; ledger rows with signal `sleeve` for C/D and the method name `meta`/`rank` for A/B; rows idempotent by variant id); `load_development(..., default_bps=None)` passes the default to `universe_half_spreads`.

- [ ] **Step 1: Failing tests** (synthetic bars, 3 symbols, 300 sessions, NaN gaps)

```python
def test_hold21_net_uses_open_to_open_and_both_sides_costs(): ...
def test_hold21_is_nan_when_an_open_is_missing_or_past_the_end(): ...
def test_cohort_series_is_mean_of_picked_and_zero_when_idle(): ...
def test_fold_rows_embargo_and_stop_set_by_session(): ...
def test_rank_normalise_uses_only_the_days_valid_names(): ...
def test_broad_market_check_names_the_fix(tmp_path): ...
def test_wave2_summarize_scores_dsr_pbo_pass_candidate_and_records_once(tmp_path): ...
def test_load_development_accepts_a_default_half_spread(tmp_path): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; ruff**
- [ ] **Step 3: Commit** `feat(ml): shared hold-21 labels, per-day rank features and wave-2 scoring`

---

### Task 2: Method A, meta-labelled momentum

**Files:**
- Create: `hft/ml/meta_label.py`, `scripts/meta_label.py`
- Test: `tests/test_ml_meta_label.py`

**Interfaces:**
- Consumes: Task 1; `hft.ideas.signals.momentum` (bool (D,S) picks for `lookback=126, skip=21, top=10`) and `_lookback_return`; `hft.ml.features.daily_frame` (21 features aligned to the bars' calendar: implementer must align frame dates to `bars.dates`); `hft.ml.models.train_lightgbm` (binary objective via params).
- Produces: `MetaSpec(universe: str, tau: float | None, size_by_p: bool, seed: int = 0)` with `variant_id`, `name` (`meta-<universe>-tau0.55` / `meta-<universe>-sizep`); `GRID` (6: {ml, broad} x {tau 0.55, tau 0.65, size-by-p}); `entry_features(bars, frame, picks, hold21) -> (rows, X (n,F), y (n,) bool, day_index (n,))` with the spec's extra features (momentum score percentile, vol-63 percentile, days since last entry); `run_meta(spec, bars, frame, half_spreads, *, out) -> dict` (per fold: classifier fit on training entries, stop set by session, `p` for validation entries; series for the taken entries (weights by p when `size_by_p`), the unfiltered control series from the same entries, holding; artifacts via `wave2.write_variant`, summary includes `control_dsr_gain` = DSR(filtered) - DSR(unfiltered)); CLI `python -m hft.ml.meta_label --root data/ml|data/ml-broad --universe ml|broad [--symbols-file ...] --out artifacts/wave2/meta [--variants ...] [--smoke]` and `--summarize`.

- [ ] **Step 1: Failing tests** (synthetic; monkeypatched tiny LightGBM params)

```python
def test_entry_features_use_only_primary_entries_and_data_through_d_minus_1(): ...
def test_classifier_trains_on_training_entries_only(): ...
def test_filtered_and_control_series_come_from_the_same_entries(): ...
def test_size_by_p_weights_sum_to_one_per_day(): ...
def test_run_meta_writes_sleeve_layout_and_control_gain(tmp_path): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; ruff**
- [ ] **Step 3: Commit** `feat(ml): meta-labelled momentum (wave 2 method A)`

---

### Task 3: Method B, cross-sectional ranking with LightGBM

**Files:**
- Create: `hft/ml/rank_train.py`, `scripts/rank_train.py`
- Test: `tests/test_ml_rank_train.py`

**Interfaces:**
- Consumes: Task 1 (`rank_normalise`, `hold21_matrices`, `fold_rows`, `cohort_series`, `wave2.*`); lightgbm `Dataset(..., group=[...])` with `objective="lambdarank"`, `label_gain` for deciles 0-9, and the L2 twin.
- Produces: `RankSpec(universe, objective: Literal["lambdarank", "l2"], top: int, seed=0)`, `GRID` (8); `build_day_groups(X_rank, net, valid, rows) -> (X (n,F), y_rel (n,) int, groups list[int], day_of (n,))` (deciles per day; days with < 10 valid names dropped); `run_rank(spec, bars, frame, half_spreads, *, out)` (fit per fold, predict validation days, top-N picks, cohort series, holding, artifacts); CLI like Task 2 under `artifacts/wave2/rank`.

- [ ] **Step 1: Failing tests**

```python
def test_day_groups_are_contiguous_and_deciles_are_within_day(): ...
def test_lambdarank_fit_predicts_and_top_n_picks_respect_valid(): ...
def test_training_labels_never_overlap_validation_prices(): ...   # Review Focus 2
def test_l2_twin_uses_the_same_features_and_folds(): ...
def test_run_rank_writes_sleeve_layout(tmp_path): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; ruff**
- [ ] **Step 3: Commit** `feat(ml): cross-sectional ranking sleeve search (wave 2 method B)`

---

### Task 4: Method C, volatility-managed momentum

**Files:**
- Modify: `hft/portfolio/sleeves/momentum.py` (`MomentumSleeve(top=10, vol_target: float | None = None, vol_window: int = 63)`), `scripts/momentum_validation_series.py` (`--vol-target`, output dir name `momentum-vol<target>`), `hft/portfolio/backtest.py` only if the sleeve needs its own past returns from the simulator (prefer computing the scale inside the sleeve from `SleeveView` closes of its current picks' equal-weight portfolio proxy: document the choice)
- Test: `tests/test_portfolio_sleeves.py` (or the momentum sleeve test file), `tests/test_momentum_validation_series.py`

**Interfaces:**
- Produces: `MomentumSleeve.targets` returns weights `s / top` with `s = min(1, vol_target / sigma_63)`, where `sigma_63` is the annualised std of the equal-weight daily returns of the CURRENT month's picks over the last 63 rows through `view.row` (implementation call: the picks' own trailing returns stand in for the portfolio's, since the backtester's realised series is not visible to the sleeve; state in docstring); `vol_target=None` reproduces today's behaviour exactly (existing tests unchanged); the series script writes `artifacts/wave2/volmom/<variant>/` in the sleeve layout with `config.json` naming the target and `summary.json` compatible with `wave2_summarize` (treat the single dev series as one "fold" per validation year 2019-2022 by slicing).

- [ ] **Step 1: Failing tests** (`scale uses returns through the decision row only`; `vol_target None is byte-identical`; `weights sum to s`; series script writes the layout)
- [ ] **Step 2: Run to fail; implement; run to pass; ruff**
- [ ] **Step 3: Commit** `feat(portfolio): volatility-managed momentum sleeve (wave 2 method C)`

---

### Task 5: Method D, cross-sectional daily net (GPU) with Kaggle and Colab notebooks

**Files:**
- Create: `hft/ml/xsec_train.py`, `notebooks/kaggle_xsec.ipynb`, `notebooks/colab_xsec.ipynb`
- Modify: `scripts/collect_kaggle.sh` only if the zip/summariser conventions need it (`--summarizer hft.ml.xsec_train`)
- Test: `tests/test_ml_xsec_train.py`

**Interfaces:**
- Consumes: Task 1; `hft.ml.features.daily_frame`; torch.
- Produces: `XsecSpec(objective: Literal["listmle", "l2"], top: int, width: int = 64, epochs: int = 12, seed: int = 0)`, `GRID` (4 base) and `COLAB_GRID` (8: seeds {1,2} x width 128 x epochs 24); `DayBatch` builder (per day: names x (60 bars x 5 channels) + 21 features, label net, mask valid); `XsecNet(width, layers=2)` (GRU encoder per name, concat features, 2 transformer encoder layers over the set of names with the key padding mask, linear head); `listmle_loss(scores, net, mask)`; `fit_fold`, `predict_days`, `run_variant(spec, root, symbols, *, out, device)` (artifacts via `wave2.write_variant`), `--summarize` via `wave2_summarize(method="xsec")`, `--smoke`; `notebooks/kaggle_xsec.ipynb` mirrors `kaggle_seq.ipynb` (6 h cap, per-variant timeout, always zips `xsec-results.zip`, asserts `1DayRaw` and SPY/QQQ in the broad data: NOTE the Kaggle data dataset must include `data/ml-broad`, so `hft.ml.package` gains `--extra-root data/ml-broad` packaging it under `hft-ml-data/ml-broad/`); `notebooks/colab_xsec.ipynb`: installs deps, reads the Kaggle token from Colab secrets (`google.colab.userdata.get("KAGGLE_KEY")`, `KAGGLE_USERNAME`), downloads both datasets with the kaggle CLI, runs `COLAB_GRID` under a 10 h cap with the same skip/timeout logic, writes `xsec-colab-results.zip`, and uploads it as a new version of `kaitlynbassford/hft-colab-results` (creating the dataset on first run with a `dataset-metadata.json`); never prints the token.

- [ ] **Step 1: Failing tests** (`day batches never mix days`; `listmle ignores masked names`; `fit_fold stops by session`; `run_variant --smoke writes the layout on CPU in < 60 s`; notebook JSON cells compile)
- [ ] **Step 2: Run to fail; implement; run to pass; ruff**
- [ ] **Step 3: Commit** `feat(ml): cross-sectional daily net with Kaggle and Colab notebooks (wave 2 method D)`

---

### Task 6 (controller): run, collect, record

- [ ] Download SPY/QQQ into `data/ml-broad`; run A, B, C on CPU (`taskset -c 0-3,6-9`), summarise, ledger rows; package data (with `ml-broad`) and code (v7), push Kaggle kernel `hft-xsec-search`; hand the Colab notebook to the owner (Drive upload if a Drive tool is authorised, else the file path and steps); collect both; `docs/research-wave-2-results.md`, project history, memory.

## Self-review notes

- Spec coverage: A (T2), B (T3), C (T4), D + notebooks (T5), shared conventions and scoring (T1), run/record (T6).
- Names consistent: `hold21_matrices`, `cohort_series`, `holding_series`, `fold_rows`, `rank_normalise`, `broad_market_check`, `wave2.write_variant`, `wave2_summarize`, `MetaSpec`, `RankSpec`, `XsecSpec`, `MomentumSleeve(vol_target=)`.
- Review Focus 1-5 map to T1, T1/T3, T2, T4, T5.
