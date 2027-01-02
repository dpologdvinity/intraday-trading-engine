# Sleeve Training Pipeline Implementation Plan (plan 2 of the multi-horizon profit system)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train cost-aware tree models for an intraday (open-to-close) sleeve and an
overnight (close-to-open) sleeve with yearly walk-forward refits, evaluate them with the
same honest statistics as the idea harness, plug their out-of-sample return series into
the portfolio backtester, and run the pre-registered holdout once on the frozen set.

**Architecture:** New `hft/ml/folds.py` (yearly expanding folds with an embargo),
`hft/ml/labels.py` (net-of-cost labels), `hft/ml/sleeve_train.py` (LightGBM on the
existing 21 daily features + a horizon flag, trade-when-predicted-net-edge-clears-cost
selection, per-fold artifacts) and `hft/ml/sleeve_search.py` (small grid, ledger-aware
trial count, results summary). `hft/portfolio/backtest.py` gains `SeriesSleeve`, a sleeve
whose daily returns are a precomputed out-of-sample series, so the nested allocator can
blend model sleeves with the rule sleeves. One notebook runs on Kaggle and Colab for the
GPU variants of plan 4; the tree grid runs on local CPU (daily data is small).

**Tech Stack:** Python 3.12, numpy, pyarrow, lightgbm 4.7.0 (CPU), existing `hft.ml`
features/fills/evaluate, pytest, ruff. No new dependencies.

**Spec:** `docs/specs/2026-12-21-multi-horizon-profit-system-design.md` (sections 2, 3, 8)

## Global Constraints

- Development years 2016-2022 only for fitting and fold validation (folds validate
  2019, 2020, 2021, 2022; each fold trains on years <= fold year - 1 minus a `21`-session
  embargo before the fold's first session). Holdout 2023-2024 is read only by Task 7
  after its pre-registration is committed. Test 2025+ raises before any read.
- Cost model unchanged: per side `(half_spread_bps + SLIPPAGE_BPS) / 1e4` with the
  half-cent floor at the row's price (adjusted-price bias documented, issue #21), stress
  `3.0x`. Overnight auction legs use `OVERNIGHT_HALF_SPREAD_BPS = 0.0` plus
  `SLIPPAGE_BPS` per side (auction orders cross no spread; the convention of
  `scripts/overnight_auction.py` is the reference, copy its per-side figure if it differs
  and say so in the results doc).
- Net label: `net = gross_return - round_trip_cost` per symbol-row; a trade is selected
  when `predicted_net_bp >= margin_bp` with `margin_bp = round_trip_cost_bp` (equivalent
  to the spec's gross edge >= `2.0` x cost). "Do nothing" is the default.
- Statistics: per-fold `hft.ml.evaluate.report`; the development score is the MEAN of
  fold `daily_difference` and the mean fold Sharpe; trials for deflated Sharpe =
  `ledger_trials(docs/research/idea-ledger.md) + grid size`; PBO via
  `hft.ml.rl_train.pbo` over the grid's (days x configs) fold-concatenated returns.
- Every grid run appends one row per config to `docs/research/idea-ledger.md`.
- Artifacts under `artifacts/sleeves/<variant_id>/` (git-ignored): `config.json`,
  `fold-<year>.txt` LightGBM weights, `fold-<year>-metrics.json`, `oos-daily.npy`
  (out-of-sample daily returns 2019-2022), `summary.json`.
- Python 3.12, ruff 100 columns, `tests/test_<module>.py`, Conventional Commits, no
  `Co-Authored-By`, no absolute home paths. Paper bots on cores 4-5 are never touched.
- Tests run without `data/ml`; real-data runs are explicit script steps.

## Review Focus

1. A fold must never train on a session within the embargo or after its validation
   year; test in Task 1 with dates spanning a year boundary.
2. The net label must use the same per-row cost as the harness (`per_row_costs`) so a
   model cannot "learn" an inconsistency; test in Task 2 by equality with
   `hft.ideas.harness.per_row_costs`.
3. Selection must produce zero trades when every prediction is below the margin, and
   the sleeve's daily return must then be exactly 0; test in Task 3.
4. `SeriesSleeve` in the backtester must not let the allocator see a return before its
   date (series aligned by date string, missing dates -> 0); test in Task 4.
5. The holdout script must refuse to run unless the pre-registration file exists and the
   frozen set's weight hashes match `summary.json`; test in Task 7.

---

### Task 1: Walk-forward folds (and plan-1 parked cosmetics)

**Files:**
- Create: `hft/ml/folds.py`
- Modify: `scripts/portfolio_backtest.py` (wrap the 123-column line), `scripts/try_idea.py` (write the ledger header when the file exists but is empty)
- Test: `tests/test_ml_folds.py`, `tests/test_try_idea_script.py`

**Interfaces:**
- Consumes: `hft.ml.rule_tests.in_split` style year masks; date strings 'YYYY-MM-DD'.
- Produces: `@dataclass(frozen=True) Fold(year: int, train: np.ndarray, validate: np.ndarray)` (boolean row masks);
  `yearly_folds(dates: np.ndarray, *, first: int = 2019, last: int = 2022, embargo: int = 21) -> list[Fold]`;
  raises `ValueError` if any date >= "2023-01-01" is present (development only).

- [ ] **Step 1: Failing tests**

```python
def test_folds_cover_2019_to_2022(): ...            # four folds, years ascending
def test_train_mask_excludes_embargo_and_future(): ...  # last 21 rows before the fold's first session are False; nothing >= fold year
def test_validate_mask_is_exactly_the_fold_year(): ...
def test_folds_refuse_holdout_dates(): ...          # a 2023 date -> ValueError
def test_record_writes_header_into_empty_ledger(tmp_path): ...  # try_idea cosmetic
```

- [ ] **Step 2: Run to verify fail; implement; run to pass**

Run: `.venv/bin/python -m pytest -q tests/test_ml_folds.py tests/test_try_idea_script.py && .venv/bin/ruff check hft tests scripts && .venv/bin/ruff format --check hft tests scripts`

- [ ] **Step 3: Commit**

```bash
git add hft/ml/folds.py tests/test_ml_folds.py scripts/portfolio_backtest.py scripts/try_idea.py tests/test_try_idea_script.py
git commit -m "feat(ml): yearly walk-forward folds with embargo"
```

---

### Task 2: Net-of-cost labels for two horizons

**Files:**
- Create: `hft/ml/labels.py`
- Test: `tests/test_ml_labels.py`

**Interfaces:**
- Consumes: `hft.ideas.signals.Bars`, `hft.ideas.harness.per_row_costs(bars, half_spreads, multiple)`, `hft.ml.fills.SLIPPAGE_BPS`.
- Produces: `class SleeveHorizon(StrEnum): INTRADAY = "intraday"; OVERNIGHT = "overnight"`;
  `OVERNIGHT_HALF_SPREAD_BPS: float = 0.0`;
  `gross_return(bars: Bars, horizon: SleeveHorizon) -> np.ndarray` (D, S): intraday = `closes[d]/opens[d] - 1`; overnight = `opens[d+1]/closes[d] - 1` (last row NaN);
  `round_trip_cost(bars: Bars, half_spreads: np.ndarray, horizon: SleeveHorizon, multiple: float = 1.0) -> np.ndarray` (D, S) fractions: intraday = entry-row cost + same-row cost from `per_row_costs`; overnight = `2 * SLIPPAGE_BPS / 1e4` broadcast (no spread, floor not applied, documented);
  `net_label(bars, half_spreads, horizon) -> np.ndarray` = gross - cost, NaN where either is NaN.

- [ ] **Step 1: Failing tests**

```python
def test_intraday_gross_is_open_to_close(): ...
def test_overnight_gross_is_close_to_next_open_with_nan_last_row(): ...
def test_intraday_cost_equals_two_harness_sides(): ...   # equality with per_row_costs * 2 at the row
def test_overnight_cost_is_slippage_only(): ...
def test_net_label_nan_propagates(): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; lint**

- [ ] **Step 3: Commit** `feat(ml): net-of-cost labels for intraday and overnight sleeves`

---

### Task 3: Sleeve trainer with selection and per-fold artifacts

**Files:**
- Create: `hft/ml/sleeve_train.py`
- Test: `tests/test_ml_sleeve_train.py`

**Interfaces:**
- Consumes: Task 1 `yearly_folds`, Task 2 `net_label`, `round_trip_cost`, `SleeveHorizon`; `hft.ml.features.daily_frame(root, symbols)` (x (D, S, F), dates, symbols, valid) and `DAILY_FEATURES`; `hft.ml.models.train_lightgbm(x, y, x_stop, y_stop, *, seed, threads, params=None, rounds=2000)`; `hft.ml.evaluate.report`; `hft.ideas.harness.load_bars`.
- Produces:
  - `@dataclass(frozen=True) SleeveSpec(name: str, horizon: SleeveHorizon, margin_multiple: float = 1.0, top: int | None = None, params: dict | None = None, seed: int = 0)` where `top` caps the number of names traded per day (highest predicted net first) and `margin_multiple` scales the cost margin.
  - `variant_id(spec) -> str` sha256[:12] of the spec.
  - `fit_fold(spec, x_train, y_train, *, threads) -> lightgbm.Booster` (last 15% of training rows by date are the early-stopping set, as in `train.py`).
  - `select(pred_net: np.ndarray, cost: np.ndarray, spec) -> np.ndarray` boolean (D, S): `pred_net >= spec.margin_multiple * cost`, then keep the `top` largest per row if set.
  - `sleeve_daily_returns(selected, net, valid) -> np.ndarray` (D,): mean net over selected names per day, 0.0 on days with none.
  - `run_sleeve(spec, bars, frame, half_spreads, *, out: Path, threads: int = 4, trials: int) -> dict` : runs all folds, writes the artifacts listed in Global Constraints, returns `summary` with keys `variant`, `folds` (per-year report dicts incl. `at_3x`), `mean_daily_difference`, `mean_sharpe`, `deflated_sharpe`, `trades`, `days_with_trades`, `passed` (`mean_daily_difference > 0 and every fold 3x total > 0 and deflated_sharpe > 0.5`).

- [ ] **Step 1: Failing tests** (synthetic bars + synthetic frame; LightGBM on tiny data with `rounds=20`)

```python
def test_select_requires_margin_and_respects_top(): ...
def test_sleeve_daily_returns_zero_when_nothing_selected(): ...
def test_run_sleeve_writes_fold_weights_and_oos_series(tmp_path): ...
def test_run_sleeve_never_fits_on_validation_year(tmp_path): ...   # poison validation-year labels; fold metrics unchanged on training-year features
def test_run_sleeve_refuses_holdout_bars(tmp_path): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; lint**

- [ ] **Step 3: Commit** `feat(ml): cost-aware sleeve trainer with walk-forward folds`

---

### Task 4: SeriesSleeve in the portfolio backtester

**Files:**
- Modify: `hft/portfolio/backtest.py`, `hft/portfolio/sleeve.py`
- Test: `tests/test_portfolio_backtest.py`

**Interfaces:**
- Consumes: existing `simulate`, `Sleeve`, `SleeveView`.
- Produces: `class SeriesSleeve` in `hft/portfolio/sleeve.py`: `__init__(name: str, horizon: Horizon, dates: np.ndarray, daily: np.ndarray)`, `targets(view) -> []` always, `exempt_from_edge_gate = True`, and `daily_return(date: str) -> float` (0.0 when the date is absent). In `backtest.simulate`, a sleeve with a `daily_return` attribute contributes `daily_return(dates[r])` as its sub-portfolio return for row r instead of book accounting (its allocator evidence is that series up to row r; it holds no book). Document in the module docstring that a series sleeve's costs are those baked into the series.

- [ ] **Step 1: Failing tests**

```python
def test_series_sleeve_returns_zero_for_missing_dates(): ...
def test_simulate_blends_series_sleeve_by_weight(): ...     # constant series 10 bp/day at weight w -> portfolio gains w*10bp beyond fallback
def test_series_sleeve_allocator_sees_only_past(): ...      # a series that turns positive only in the final rows gets no weight before them
```

- [ ] **Step 2: Run to fail; implement; run to pass; lint**

Run: `.venv/bin/python -m pytest -q tests/test_portfolio_backtest.py tests/test_portfolio_sleeves.py`

- [ ] **Step 3: Commit** `feat(portfolio): series sleeves blend precomputed out-of-sample returns`

---

### Task 5: Sleeve search grid, ledger rows, notebook

**Files:**
- Create: `hft/ml/sleeve_search.py`, `scripts/sleeve_search.py`, `notebooks/train.ipynb`
- Test: `tests/test_ml_sleeve_search.py`
- Modify: `hft/ml/package.py` only if the code zip misses new files (it uses `git archive HEAD`, so normally no change)

**Interfaces:**
- Consumes: Task 3 `SleeveSpec`, `run_sleeve`, `variant_id`; `hft.ideas.harness.ledger_trials`, `result_row`-style ledger append (reuse `scripts/try_idea.py` helpers by moving `append_row(path, row)` into `hft/ideas/harness.py` if not already there); `hft.ml.rl_train.pbo`.
- Produces: `GRID: list[SleeveSpec]` = horizons {intraday, overnight} x margin_multiple {1.0, 1.5, 2.0} x top {None, 5, 10} x params {default, {"num_leaves": 15, "min_data_in_leaf": 400}} = 36 specs;
  `run_grid(specs, root, out, *, threads, log) -> dict` writing `out/runs.jsonl` (one summary per spec), `out/summary.json` (`trials`, `pbo`, `best` by `mean_daily_difference`, `frozen`: the top 3 by mean daily difference that also `passed`, possibly empty) and appending one ledger row per spec (`idea = "sleeve <variant>"`, split development, n = trades, net bp = mean per-trade net, CI from `report`, 3x = mean fold 3x total, DSR);
  CLI `python scripts/sleeve_search.py --root data/ml --out artifacts/sleeves [--limit N] [--threads 4]`;
  `notebooks/train.ipynb`: cell 1 detects Kaggle (`/kaggle/input`) or Colab (`google.colab` importable, data under `/content/drive/MyDrive/hft-ml/` or an uploaded zip) and unzips code + data; cell 2 runs `run_grid` (CPU is fine; GPU detection printed for plan 4); cell 3 zips results to `search-results.zip`.

- [ ] **Step 1: Failing tests**

```python
def test_grid_has_36_unique_variants(): ...
def test_run_grid_appends_one_ledger_row_per_spec(tmp_path, monkeypatch): ...  # run_sleeve patched to return a tiny summary
def test_frozen_contains_only_passed_specs(tmp_path, monkeypatch): ...
def test_notebook_has_platform_detection_cell(): ...   # json-load the ipynb; first code cell mentions both "/kaggle/input" and "google.colab"
```

- [ ] **Step 2: Run to fail; implement; run to pass; lint**

- [ ] **Step 3: Commit** `feat(ml): sleeve search grid with ledger rows and a Kaggle/Colab notebook`

---

### Task 6: Pre-registration, development run, results doc

**Files:**
- Create: `docs/specs/2026-12-22-sleeve-search-preregistration.md`, `docs/sleeve-search-results.md`
- Modify: `docs/project-history.md`, `README.md`

- [ ] **Step 1: Pre-registration, committed before any run**

Rule set = Task 5 GRID; data = development 2016-2022, folds 2019-2022 with 21-session embargo; costs as Global Constraints; pass = `mean_daily_difference > 0`, every fold positive at 3x, deflated Sharpe > 0.5 (trials = ledger + 36), PBO of the grid < 0.5 for any freeze; holdout (Task 7) runs once on the frozen set only. Commit: `docs(specs): pre-register the sleeve search`.

- [ ] **Step 2: Run on real data**

Run: `.venv/bin/python scripts/sleeve_search.py --root data/ml --out artifacts/sleeves --threads 4`
Expected: under 30 minutes on one core (69 symbols x ~1760 rows x 36 specs x 4 folds). Use `nohup ... > tmp/sleeve-search.log 2>&1 &` and check the tail.

- [ ] **Step 3: Portfolio dry run with the new sleeves**

Extend `scripts/portfolio_backtest.py` with `--series artifacts/sleeves/<variant>/oos-daily.npy` (repeatable; each becomes a `SeriesSleeve` named after the variant) and re-run the development dry run into `docs/portfolio-backtest-results.md`.

- [ ] **Step 4: Results doc, history, README**

`docs/sleeve-search-results.md`: scope, grid, per-horizon best with fold table (year, trades, net bp/trade, daily difference, 3x), PBO, frozen set (or "none"), portfolio dry run with and without the series sleeves, limitations (adjusted-price floor #21, overnight cost convention, trees only). project-history dated entry. README one paragraph.

- [ ] **Step 5: Commit** `feat(research): sleeve search development results`

---

### Task 7: Holdout run on the frozen set (once)

**Files:**
- Create: `scripts/sleeve_holdout.py`
- Test: `tests/test_sleeve_holdout_script.py`
- Modify: `docs/sleeve-search-results.md`, `docs/project-history.md`

**Interfaces:**
- Consumes: `artifacts/sleeves/summary.json` (`frozen`, weight sha256 per fold file), Task 3 `select`, `sleeve_daily_returns`, `hft.ideas.harness.load_bars(root, symbols, "holdout")`, `hft.ml.evaluate.report`.
- Produces: CLI `python scripts/sleeve_holdout.py --root data/ml --artifacts artifacts/sleeves --prereg docs/specs/2026-12-22-sleeve-search-preregistration.md` that: refuses unless the pre-registration file exists and is committed (`git log -1 -- <file>` non-empty), refuses if `artifacts/sleeves/holdout.json` already exists (spent once), verifies weight hashes, refits each frozen spec on 2016-2022 with the 2022 fold's early-stopping convention, scores 2023-2024, applies `select`, writes `holdout.json` and prints a percent-first table; exits 0 with "frozen set is empty; nothing to run" when `frozen` is empty.

- [ ] **Step 1: Failing tests** (synthetic artifacts in tmp_path)

```python
def test_holdout_refuses_without_committed_prereg(tmp_path, monkeypatch): ...
def test_holdout_refuses_when_already_spent(tmp_path): ...
def test_holdout_refuses_on_weight_hash_mismatch(tmp_path): ...
def test_holdout_empty_frozen_exits_cleanly(tmp_path): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; lint**

- [ ] **Step 3: Run once on real data (only if `frozen` is non-empty)**

Run: `.venv/bin/python scripts/sleeve_holdout.py --root data/ml --artifacts artifacts/sleeves --prereg docs/specs/2026-12-22-sleeve-search-preregistration.md`
Record the result in `docs/sleeve-search-results.md` ("Holdout (spent 2026-12-xx)") and project-history, including the note that momentum's holdout was already observed (experiment 19), so any portfolio holdout combining it is not fresh for that sleeve.

- [ ] **Step 4: Full verification and commit**

Run: `.venv/bin/python -m pytest -q tests/test_ml_folds.py tests/test_ml_labels.py tests/test_ml_sleeve_train.py tests/test_ml_sleeve_search.py tests/test_sleeve_holdout_script.py tests/test_portfolio_backtest.py tests/test_portfolio_backtest_script.py tests/test_try_idea_script.py tests/test_ideas_harness.py && .venv/bin/ruff check hft tests scripts && .venv/bin/ruff format --check hft tests scripts`
Commit: `feat(research): one-time sleeve holdout run`

---

## Self-review notes

- Spec coverage: section 3 objective (Task 2-3), walk-forward (Task 1, 3), methods trees-first (Task 3; sequence/RL deferred to plan 4 per spec phase 4), compute notebook (Task 5), final test on 2025+ is spec phase 5 and stays out of this plan; section 2 intraday-ml and overnight-auction sleeves (Tasks 3, 6); section 8 development criteria reuse (Task 6 step 3).
- Names consistent across tasks: `Fold`, `yearly_folds`, `SleeveHorizon`, `net_label`, `round_trip_cost`, `SleeveSpec`, `variant_id`, `select`, `sleeve_daily_returns`, `run_sleeve`, `SeriesSleeve`, `run_grid`, `GRID`.
- Review Focus 1-5 map to tests in Tasks 1, 2, 3, 4, 7.
- The intraday sleeve here is an open-to-close daily-bar model (one decision at the open on the day's features), not a 5 s streaming model; the minute-bar sequence models are plan 4.
