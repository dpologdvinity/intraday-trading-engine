# Unadjusted Cost Floor Implementation Plan (issue #21; plan 3 of the multi-horizon profit system)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evaluate every per-share cost (the half-cent half-spread floor and the $0.005
per-share fee) on the price that actually traded, not on the split-adjusted series, and
re-run the idea ledger row, the 36-variant sleeve grid and the portfolio dry runs under the
corrected costs so later ideas are judged fairly.

**Architecture:** A second daily series `data/ml/1DayRaw/<SYM>/<YEAR>.parquet` is
downloaded with Alpaca `adjustment=raw` (same schema as `1Day`). `hft/ml/prices.py`
derives a per-session adjustment factor `raw_close / adjusted_close` and exposes
`traded_price(adjusted, factor)`. `Bars` gains an optional `factors` field filled by
`load_bars`; `per_row_costs`, the overnight fee, `round_trip_cost_bps` callers, and the two
minute-bar training paths apply the floor on the traded price. Results are recomputed
into new artifact directories and the docs state the before/after.

**Tech Stack:** Python 3.12, numpy, pyarrow, Alpaca market-data REST (existing
`hft/ml/download.py` client), LightGBM, pytest, ruff. No new dependencies.

**Spec:** `docs/specs/2026-12-21-multi-horizon-profit-system-design.md` (Constraints:
cost model; Anti-goals: honest costs) and GitHub issue #21.

## Global Constraints

- Download is read-only market data with the existing `ALPACA_API_KEY`/secret from `.env`
  (never printed); it must not touch the paper accounts or the running bots (pin to cores
  `0-3,6-9`). Alpaca free plan: verify with ONE request that `adjustment=raw` is accepted
  before looping.
- `data/ml/manifest.json` covers every parquet under the root; regenerate it with
  `write_data_manifest` after the download (as `hft.ml.download` does) or training refuses
  the data.
- Factor semantics: `factor[d] = raw_close[d] / adjusted_close[d]` per session; forward-fill
  over sessions where raw is missing; `1.0` when a symbol has no raw file at all, counted
  and reported. Traded price = `adjusted_price * factor`. The floor is
  `TICK / 2 / traded_price * 1e4` bp; the per-share fee is `0.005 / traded_price * 1e4` bp.
- Reserved sessions: the raw download may fetch 2025+ files (they are data, like `1Day`),
  but every reader keeps the existing `until_year` / split guards; nothing in this plan
  reads holdout or test rows for evaluation.
- Recomputed results go to NEW directories (`artifacts/sleeves-rawfloor/`,
  `docs/sleeve-search-results.md` gains a "Corrected costs" section) and the ledger gains
  new rows (never edit old rows); the old numbers remain as the record.
- Python 3.12, ruff 100 columns, `tests/test_<module>.py`, Conventional Commits, no
  `Co-Authored-By`, no absolute home paths. Tests run without `data/ml`.

## Review Focus

1. A symbol with a 4:1 split in 2020 must get a 2016 floor four times SMALLER than the
   adjusted-price floor and an unchanged floor after the split; test in Task 2 and Task 3.
2. Factors must never be looked up from a later session (no look-ahead through
   forward-fill into the past); test in Task 2 (a missing raw row borrows the PREVIOUS
   session's factor, never the next).
3. Readers must not open `1DayRaw` files beyond `until_year`; test in Task 2.
4. Every per-share cost site must change together or the cost model is inconsistent
   between the harness, labels, sleeves and minute paths; Task 3's test compares the
   harness floor and the label fee on the same synthetic bars.
5. The manifest must validate after the download or training refuses the data; Task 1
   runs `data_fingerprint` after writing.

---

### Task 1: Raw daily download

**Files:**
- Modify: `hft/ml/download.py`
- Test: `tests/test_ml_download.py`

**Interfaces:**
- Consumes: `_fetch(symbol, timeframe, start, end, adjustment)` (download.py:55-62), `download_bars`, `write_data_manifest`.
- Produces: `RAW_TIMEFRAME_DIR = "1DayRaw"`; `download_raw_daily(root: Path, symbols: Sequence[str], *, client=None, log=print) -> dict[str, int]` (symbol -> rows written) using `adjustment="raw"` and the same per-year parquet schema and `<year>.json` sidecar as `1Day`; refresh rule: refetch the last stored year each run (splits do not change raw history, so no full refetch); CLI flag `python -m hft.ml.download --raw-daily` that runs only this step and then `write_data_manifest(root)` when a manifest exists.

- [ ] **Step 1: Failing tests** (fake client returning canned bars; no network)

```python
def test_raw_daily_writes_same_schema_under_1DayRaw(tmp_path): ...
def test_raw_daily_requests_adjustment_raw(tmp_path): ...     # the fake client records the query
def test_raw_daily_refreshes_only_last_year(tmp_path): ...
def test_raw_daily_regenerates_manifest_when_present(tmp_path): ...  # data_fingerprint succeeds after
```

- [ ] **Step 2: Run to fail; implement; run to pass; lint**

Run: `.venv/bin/python -m pytest -q tests/test_ml_download.py && .venv/bin/ruff check hft tests && .venv/bin/ruff format --check hft tests`

- [ ] **Step 3: Real download (one probe, then the loop)**

Run: `set -a; . ./.env; set +a; taskset -c 0-3,6-9 .venv/bin/python -m hft.ml.download --raw-daily --root data/ml` (probe one symbol first if the CLI supports `--symbols`). Expected: 69 symbol folders under `data/ml/1DayRaw`, ~14 MB, manifest regenerated, `data_fingerprint(root)` returns without error. Record the wall time and any symbol without raw data.

- [ ] **Step 4: Commit** `feat(ml): download unadjusted daily bars for the cost floor`

---

### Task 2: Adjustment factors and traded prices

**Files:**
- Create: `hft/ml/prices.py`
- Modify: `hft/ideas/signals.py` (`Bars` gains `factors: np.ndarray | None = None` as the LAST field), `hft/ideas/harness.py` (`load_bars` fills `factors`)
- Test: `tests/test_ml_prices.py`, `tests/test_ideas_harness.py`

**Interfaces:**
- Consumes: `hft.ml.download.read_bars(root, timeframe, symbol, until_year)`, `hft.ml.features._aligned`-style alignment by session.
- Produces: `adjustment_factors(root: Path, symbols: Sequence[str], dates: np.ndarray, *, until_year: int | None) -> tuple[np.ndarray, dict[str, int]]` returning a `(D, S)` float64 factor array and a per-symbol count of sessions that fell back (missing raw -> previous session's factor; none before -> 1.0); `traded_price(adjusted: np.ndarray, factors: np.ndarray | None) -> np.ndarray` (identity when factors is None); `load_bars` sets `bars.factors` when `1DayRaw` exists for at least one symbol, else None, and `run_idea`/`per_row_costs` use `traded_price(bars.opens, bars.factors)` for the floor.

- [ ] **Step 1: Failing tests**

```python
def test_factor_is_raw_over_adjusted_close(tmp_path): ...            # 4:1 split: 4.0 before, 1.0 after
def test_missing_raw_row_borrows_previous_session_only(tmp_path): ... # never the next
def test_symbol_without_raw_file_gets_one_and_is_counted(tmp_path): ...
def test_factors_never_open_files_after_until_year(tmp_path): ...     # corrupt 2025 raw file untouched
def test_traded_price_identity_without_factors(): ...
def test_load_bars_fills_factors_and_floor_uses_traded_price(tmp_path): ...  # 2016 floor 4x smaller
```

- [ ] **Step 2: Run to fail; implement; run to pass; lint**

Run: `.venv/bin/python -m pytest -q tests/test_ml_prices.py tests/test_ideas_harness.py tests/test_try_idea_script.py`

- [ ] **Step 3: Commit** `feat(ml): adjustment factors and traded prices for per-share costs`

---

### Task 3: Apply the traded price at every per-share cost site

**Files:**
- Modify: `hft/ml/labels.py` (overnight fee and `decision_cost` on traded close/open), `hft/portfolio/sleeve.py` (`round_trip_cost_bps` callers in `edge_gate` receive traded prices: `edge_gate(..., prices=traded)`; backtester passes `traded_price(bars.closes[r], bars.factors[r])`), `hft/portfolio/backtest.py`, `hft/ml/sleeve_train.py` (`build_inputs` passes factors through), `hft/ml/train.py:468`, `hft/ml/rl_env.py:131,460`, `scripts/analyst_upgrade.py:89` (minute paths: session factor from `adjustment_factors` for the day's symbol; fall back to 1.0 with a logged count when `1DayRaw` is absent)
- Test: `tests/test_ml_labels.py`, `tests/test_portfolio_sleeves.py`, `tests/test_portfolio_backtest.py`, `tests/test_ml_sleeve_train.py`, `tests/test_ml_train.py`, `tests/test_ml_rl_env.py`

**Interfaces:**
- Consumes: Task 2 `traded_price`, `adjustment_factors`, `Bars.factors`.
- Produces: no new public names; every listed site computes `floor`/`fee` from the traded price. `hft/ml/fills.py` `half_spread_bps(estimate, price)` is unchanged (callers pass the traded price).

- [ ] **Step 1: Failing tests** (synthetic 4:1 split bars shared by the tests)

```python
def test_overnight_fee_uses_traded_close_and_open(): ...
def test_decision_cost_uses_traded_close(): ...
def test_edge_gate_floor_uses_traded_price(): ...
def test_backtest_costs_match_harness_on_split_bars(): ...   # Review Focus 4: same floor as per_row_costs
def test_sleeve_train_labels_use_traded_price(): ...
def test_train_minute_floor_uses_session_factor(): ...
def test_rl_env_fee_uses_session_factor(): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; lint**

Run: `.venv/bin/python -m pytest -q tests/test_ml_labels.py tests/test_portfolio_sleeves.py tests/test_portfolio_backtest.py tests/test_ml_sleeve_train.py tests/test_ml_train.py tests/test_ml_rl_env.py tests/test_analyst_upgrade_script.py`

- [ ] **Step 3: Commit** `fix(ml): per-share costs use the traded price at every site (#21)`

---

### Task 4: Pre-registered re-run under corrected costs

**Files:**
- Create: `docs/specs/2026-12-22-corrected-costs-rerun-preregistration.md`
- Modify: `docs/sleeve-search-results.md`, `docs/portfolio-backtest-results.md`, `docs/portfolio-backtest-series-results.md`, `docs/research/idea-ledger.md` (new rows only), `docs/project-history.md`, `README.md`, `hft/ideas/harness.py` (ledger header sentence noting rows before 2026-12-22 used adjusted-price floors)

- [ ] **Step 1: Pre-registration, committed before any run**

Same 36-spec grid, same folds, same pass rule and PBO rule as `docs/specs/2026-12-22-sleeve-search-preregistration.md`; the only change is the cost floor on traded prices; the old results stay as the record; trials = ledger rows + 36. Commit: `docs(specs): pre-register the corrected-cost sleeve re-run`.

- [ ] **Step 2: Re-run**

Run (sequentially, `taskset -c 0-3,6-9`): `scripts/try_idea.py --signal momentum --param lookback=252 --param skip=21 --param top=10 --hold 21 --record`; `scripts/sleeve_search.py --root data/ml --out artifacts/sleeves-rawfloor --threads 4`; `scripts/portfolio_backtest.py --root data/ml --split development` (main doc); the series run with the best variant of the new grid into the series doc. Expected under 10 minutes total.

- [ ] **Step 3: Docs**

`docs/sleeve-search-results.md` "Corrected costs (2026-12-22)" section: side-by-side table old vs new for the two best variants (daily difference bp/day, DSR, 3x folds positive, trades), the new PBO and frozen set (or "none"), and how many symbol-sessions had a factor != 1. Ledger header sentence. project-history dated entry. README cost-model sentence. If a variant now passes, state that the holdout remains unspent and requires the owner's go-ahead (spec phase 5).

- [ ] **Step 4: Full verification and commit**

Run: `.venv/bin/python -m pytest -q tests/test_ml_download.py tests/test_ml_prices.py tests/test_ideas_harness.py tests/test_try_idea_script.py tests/test_ml_labels.py tests/test_portfolio_sleeves.py tests/test_portfolio_backtest.py tests/test_portfolio_backtest_script.py tests/test_ml_sleeve_train.py tests/test_ml_sleeve_search.py tests/test_ml_train.py tests/test_ml_rl_env.py && .venv/bin/ruff check hft tests scripts && .venv/bin/ruff format --check hft tests scripts`
Commit: `feat(research): sleeve grid and dry runs under traded-price costs`

---

## Self-review notes

- Issue #21 scope: all nine floor/fee sites found in recon are in Task 3 except the three
  standalone historical scripts (`intraday_momentum.py`, `overnight_auction.py`,
  `multiday_rules.py`) which read `data/daily-bars/*.json`; their published results stand
  and the results doc says so (documented limitation, not changed here).
- Names consistent: `RAW_TIMEFRAME_DIR`, `download_raw_daily`, `adjustment_factors`,
  `traded_price`, `Bars.factors`.
- Review Focus 1-5 map to Tasks 2/3, 2, 2, 3, 1.
- Live and paper trading paths use real prices and are untouched.
