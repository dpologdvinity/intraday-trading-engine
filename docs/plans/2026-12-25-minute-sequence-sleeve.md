# Minute-Bar Sequence Sleeve Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train and evaluate, on one Kaggle T4 session, the pre-registered 8-variant grid of
minute-bar sequence models with a cost-inclusive target, emitting the sleeve-compatible
out-of-sample series so the existing DSR/PBO/3x plumbing scores them; record the result.

**Architecture:** `hft/ml/seq_data.py` builds session-capped minute inputs with traded-price
costs and net targets from `features.minute_store` and `prices.minute_session_factors`, and
gathers windows on the fly (no materialised window tensor). `hft/ml/seq_train.py` owns
`SeqSpec`, per-fold training with early stopping by session, the 5-minute decision simulation
with the trade cap, the daily series, artifacts in the `sleeve_train` layout, and a
`--summarize` entry (DSR, PBO via `rl_train.pbo`, ledger rows). `notebooks/kaggle_seq.ipynb`
runs the grid under a wall cap; `scripts/collect_kaggle.sh` learns a `--summarizer` flag.

**Tech Stack:** Python 3.12, numpy, pyarrow, torch (CPU locally, CUDA on Kaggle), existing
`hft.ml` modules, pytest; Kaggle CLI in `tmp/kaggle-venv`.

**Spec:** `docs/specs/2026-12-25-minute-sequence-sleeve-design.md` (committed before any run).

## Global Constraints

- Inputs scaled by the fixed `CHANNEL_SCALE` of `rl_env` ([1e3, 1, 1e2, 1, 1e2], not fitted)
  at window-gather time for training and prediction; decided before any run.
- Development years only in code paths that train or score: rows dated `>= 2023-01-01` are
  never read (`folds.HOLDOUT_START`); reserved final-test sessions are refused via
  `hft.training.reserved_final_sessions()`; tests cover both refusals.
- Costs: per side `max(half_spread_bp, 0.005 / traded_price * 1e4) + SLIPPAGE_BPS (1.0)`;
  traded price = adjusted minute price x `minute_session_factors` (minute basis, not 1Day);
  round trip = 2 sides; target in basis points net; 3x stress re-selects at `k * 3 * cost` and
  realises at 3x.
- Spec constants verbatim: L = 120, decision minutes 4, 9, 14, ..., no entry after
  `last_minute - H - 5`, T = 2 round trips per symbol-session, 20 sampled decision minutes per
  symbol-session for training, width 64, Huber delta 50 bp, AdamW lr 1e-3 wd 1e-4, batch 2048,
  <= 8 epochs, early stopping on the last 15% of training SESSIONS, embargo 21 sessions, folds
  2019-2022, grid {GRU, CNN} x {15, 60} x k {1.0, 2.0}, trials 300, seed 0, wall cap 6 h.
- Daily series: mean over traded symbols of summed net trade returns, 0 when none; holding =
  equal-weight universe open-to-close before costs; artifacts in the `sleeve_train` layout
  (`oos-daily.npy` float64, `oos-dates.npy` 'U10', `config.json`, `summary.json`).
- Pass rule: mean fold daily difference > 0, every fold 3x total > 0, DSR > 0.5 at 300 trials;
  freeze needs PBO < 0.5 (16 blocks). Nothing is frozen or deployed by this plan.
- Python 3.12, ruff 100 columns, module docstrings, Conventional Commits, no `Co-Authored-By`,
  no absolute home paths, never print environment values; tests use synthetic minute arrays
  (never the real `data/`), run on CPU in seconds.
- Live bots (news-picks, momentum, portfolio-shadow) run on cores 4-5 from the main checkout:
  heavy local runs use `taskset -c 0-3,6-9`; never touch `~/git/hft/.state` or `logs/`.

## Review Focus

1. A window at the first decision minute of a session must contain no bars from the previous
   session (zero padding only); test in Task 1.
2. The exit open `open[m+1+H]` must exist and be inside the same session, else the trade is
   not taken (never a carried price); test in Task 2.
3. The trade cap T = 2 and "no position while one is open" must hold under a signal that is
   positive every decision minute; test in Task 2.
4. Early stopping must select by SESSION date, so no validation-year row and no embargo row
   influences training; test in Task 2.
5. The 3x stress must re-select with the tripled gate, not only reprice; test in Task 2.

---

### Task 1: Minute inputs, costs and windows

**Files:**
- Create: `hft/ml/seq_data.py`
- Test: `tests/test_ml_seq_data.py`

**Interfaces:**
- Consumes: `hft.ml.features.minute_store(root, symbols, sessions)` -> `MinuteData` (dates, open (n,390), valid, last_minute, channels (n,390,5)); `hft.ml.prices.minute_session_factors(root, symbol, minute, until_year=)`; `hft.ml.fills.half_spread_bps(estimate, price)`, `SLIPPAGE_BPS`; `hft.ml.sleeve_search.universe_symbols`, `universe_half_spreads`; `hft.ml.folds.HOLDOUT_START`; `hft.training.reserved_final_sessions`.
- Produces: `DECISION_STEP = 5`, `FIRST_DECISION = 4`, `LOOKBACK = 120`, `TRAIN_SAMPLES_PER_SESSION = 20`, `MAX_TRADES_PER_SESSION = 2`; `@dataclass(frozen=True) SymbolMinutes(symbol, dates: np.ndarray['U10'], open: np.ndarray (n,390) f32, channels: np.ndarray (n,390,5) f32, last_minute: np.ndarray (n,) int, rt_cost_bp: np.ndarray (n,) f32)`; `load_symbol_minutes(root, symbol, *, last_year: int = 2022) -> SymbolMinutes` (raises on any session >= HOLDOUT_START or reserved); `decision_minutes(last_minute: int, horizon: int) -> np.ndarray` (4, 9, ... <= last_minute - horizon - 5); `net_target(sm, row, minute, horizon) -> float | nan` (1e4 * log(open[m+1+H]/open[m+1]) - rt_cost_bp[row]; nan when either open is missing or m+1+H > last_minute); `gather_windows(channels: np.ndarray (n,390,5), rows: np.ndarray, minutes: np.ndarray, lookback: int = LOOKBACK) -> np.ndarray (len(rows), lookback, 5)` (zero padding before minute 0, never previous-session bars; vectorised); `sample_training_points(sm, rows, horizon, per_session, rng) -> (rows, minutes, y)` dropping nan targets; `session_rows(dates, first_year, last_year) -> np.ndarray`.

- [ ] **Step 1: Failing tests** (synthetic `SymbolMinutes` with 3 sessions x 390 minutes, NaN gaps)

```python
def test_load_symbol_minutes_refuses_holdout_and_reserved_sessions(tmp_path, monkeypatch): ...
def test_decision_minutes_stop_before_last_minute_minus_horizon(): ...
def test_net_target_subtracts_round_trip_cost_on_traded_price(): ...
def test_net_target_is_nan_when_exit_open_is_missing_or_past_the_session(): ...
def test_gather_windows_zero_pads_and_never_crosses_sessions(): ...
def test_sample_training_points_drops_nan_targets_and_respects_per_session(): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; ruff**
- [ ] **Step 3: Commit** `feat(ml): minute sequence inputs with traded-price costs and net targets`

---

### Task 2: SeqSpec, training, simulation, artifacts and summary

**Files:**
- Create: `hft/ml/seq_train.py`
- Modify: `hft/ml/models.py` (only if `MinuteGRU`/`MinuteCNN` need `channels=5`/`width` parameters they lack)
- Test: `tests/test_ml_seq_train.py`

**Interfaces:**
- Consumes: Task 1; `hft.ml.models.MinuteGRU/MinuteCNN`; `hft.ml.evaluate.deflated_sharpe(sharpe, trials, days)`, `report`; `hft.ml.rl_train.pbo(matrix, blocks)`; `hft.ml.sleeve_train` constants `STOP_FRACTION`, `STRESS_MULTIPLE`, `RESAMPLES` and its artifact layout; `hft.ideas.harness.append_ledger_row`, `ledger_trials`, `LEDGER_COLUMNS`; `hft.ml.sleeve_search.ledger_row` style.
- Produces: `@dataclass(frozen=True) SeqSpec(model: str, horizon: int, gate: float, lookback: int = 120, width: int = 64, epochs: int = 8, batch: int = 2048, seed: int = 0)` with `variant_id` (sha256[:12] of the spec JSON) and `name` (e.g. `seq-gru-h15-k1.0`); `GRID: tuple[SeqSpec, ...]` (8, spec order); `TRIALS_PRIOR = 292`; `fit_fold(spec, data: list[SymbolMinutes], train_sessions, stop_sessions, *, device, rng) -> torch.nn.Module` (Huber delta 50, AdamW, AMP on CUDA, early stopping by session set); `predict_session(model, sm, row, horizon, *, device) -> np.ndarray (len(decision_minutes),)`; `simulate_session(preds, minutes, sm, row, horizon, gate, cost_multiple=1.0) -> list[Trade]` (`Trade(entry_minute, exit_minute, net_bp)`; cap T=2; no overlapping positions; exit open must exist); `daily_series(trades_by_symbol_session, sessions) -> np.ndarray` and `holding_series(data, sessions) -> np.ndarray` (equal-weight open-to-close); `run_variant(spec, data, *, out: Path, device, trials, seed) -> dict` writing `out/<variant_id>/{config.json, fold-<year>-metrics.json, oos-daily.npy, oos-dates.npy, summary.json}` with per-fold `daily_difference`, `sharpe`, `trades`, `at_3x.total`, `random_matched`; `passes(summary) -> bool` (spec rule); `summarize(out, *, trials, expected, blocks=16) -> dict` (pooled DSR per variant, PBO over the matrix, passes, frozen candidates, writes `out/summary.json`); CLI `python -m hft.ml.seq_train --root data/ml --out DIR [--variants N..] [--device cuda] [--smoke]` and `--summarize --trials 300 --expected 8 [--record LEDGER]`; `--smoke` = 2 symbols, folds 2021-2022, 1 epoch, 2 samples per session (CPU, < 60 s on synthetic data in tests).
- Fold definition: `train_sessions` = all sessions from 2016 through `year - 1` minus the last 21 sessions before the validation year; `stop_sessions` = the last 15% of `train_sessions` (by date) used only for early stopping; the validation year is scored once.

- [ ] **Step 1: Failing tests** (synthetic data from Task 1 fixtures; monkeypatched tiny models)

```python
def test_grid_has_eight_variants_in_spec_order_with_stable_ids(): ...
def test_fit_fold_stops_by_session_and_never_sees_validation_or_embargo_rows(): ...
def test_simulate_session_caps_two_round_trips_and_never_overlaps(): ...
def test_simulate_session_skips_entries_without_an_exit_open(): ...
def test_three_x_stress_reselects_with_the_tripled_gate(): ...
def test_daily_series_is_mean_over_traded_symbols_and_zero_when_idle(): ...
def test_run_variant_writes_sleeve_layout_and_summarize_scores_dsr_and_pbo(tmp_path): ...
def test_smoke_cli_runs_on_cpu(tmp_path): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; ruff**
- [ ] **Step 3: Commit** `feat(ml): minute sequence sleeve training, simulation and summary`

---

### Task 3: Kaggle notebook, packaging, collection flag, docs skeleton

**Files:**
- Create: `notebooks/kaggle_seq.ipynb`, `docs/minute-sequence-results.md` (skeleton: method, grid, "pending" table)
- Modify: `scripts/collect_kaggle.sh` (`--summarizer MODULE` default `hft.ml.rl_train`; zip name pattern argument or detection of `*-results.zip`), `hft/ml/package.py` only if the code zip needs anything new, `README.md` (one sentence under the research workflow), `docs/project-history.md` (entry: pre-registered, kernel pushed)
- Test: `tests/test_collect_kaggle.py` (if a script test exists, extend; else a `--dry-run` test of the new flag)

**Interfaces:**
- Consumes: Task 2 CLI; `notebooks/kaggle_rl.ipynb` structure (input discovery, unzip, `sys.path`, GPU print, wall cap with `not-run.json`, results zip `seq-search-results.zip` with single top-level dir `seq-search`).
- Produces: notebook cells: setup; `python -m hft.ml.seq_train --root <data> --out /kaggle/working/seq-search --device cuda` with `CAP_SECONDS = 6*3600` and per-variant expected seconds (estimate from the first fit's wall time, skip what will not fit); `summarize --trials 300 --expected 8`; zip. `scripts/collect_kaggle.sh --summarizer hft.ml.seq_train --trials 300 --expected 8 kaitlynbassford/hft-seq-search artifacts/seq-search`.

- [ ] **Step 1: Failing test for the collect flag; implement; docs skeleton**
- [ ] **Step 2: Local notebook dry run** with `--smoke` on 2 real symbols' development years (CPU, `taskset -c 0-3,6-9`, a few minutes) to prove the pipeline end to end; record the wall time per fit to set `EXPECTED_SECONDS`.
- [ ] **Step 3: Commit** `feat(ml): Kaggle notebook and collection for the minute sequence grid`
- [ ] **Step 4 (controller, after merge):** package code zip (v6) with `hft.ml.package`, upload, push kernel `kaitlynbassford/hft-seq-search` (GPU T4, private datasets `hft-ml-data` v4 + `hft-ml-code` v6), record the push in project-history; collect when complete; write results, ledger rows, history; nothing frozen without PBO < 0.5 and a seed re-run.

---

## Self-review notes

- Spec coverage: inputs/costs/target (T1), model/training/trading rule/series/3x/pass rule/summary (T2), grid run on Kaggle + controls + artifacts + docs (T3 and controller step). Holdout path reuses `scripts/sleeve_holdout.py` only if something passes (not built here; the artifact layout is compatible).
- Names consistent across tasks: `SymbolMinutes`, `load_symbol_minutes`, `decision_minutes`, `net_target`, `gather_windows`, `sample_training_points`, `SeqSpec`, `GRID`, `fit_fold`, `predict_session`, `simulate_session`, `daily_series`, `holding_series`, `run_variant`, `summarize`.
- Review Focus 1-5 map to T1 (1) and T2 (2-5).
