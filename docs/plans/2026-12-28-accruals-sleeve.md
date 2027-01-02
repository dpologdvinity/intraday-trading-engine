# Low-accruals sleeve: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the portfolio runner an `accruals` sleeve kind with its validation series, live point-in-time fundamentals and the broad data root, and launch it as the shadow-only run `portfolio-accruals` beside the real run.

**Architecture:** A `FactorSource` wraps `hft.ml.fundamentals` to hand the sleeve a point-in-time accruals matrix aligned to its bars; `AccrualsSleeve` ranks monthly and returns top-25 targets; the plan-1 backtester produces its validation series; the runner gains a `data_root`/`half_spread_default_bps`/`symbols_file` config, REST batching beyond 100 symbols, kind registration and a weekly fundamentals refresh step in a worker thread. No change to the real run's config.

**Tech Stack:** Python 3.12, numpy, pyarrow, tomllib; `hft.portfolio` (sleeve protocol, backtest, live_bars, allocator), `hft.trading.portfolio_runner`/`portfolio_config`/`command`, `hft.ml.fundamentals`/`fundamentals_rank`/`earnings`/`earnings_sue`; pytest with fake clients.

**Spec:** `docs/specs/2026-12-28-accruals-sleeve-design.md` (read it first, including the builder-check answers).

## Global Constraints

- Real run untouched: no edit to `configs/portfolio-paper.toml`; every runner change defaults to today's behaviour; a test parses `configs/portfolio-paper.toml` and asserts it still loads with the same sleeves and budgets.
- Point in time: factors usable from the SECOND session strictly after `filed`; stale after 548 days; per-filing aliases, first-filed only (`hft.ml.fundamentals.factor_matrix`, `usable_index`); never read bars dated 2025+ for validation (`simulate` refuses them).
- Sleeve contract: `name`, `horizon = Horizon.WEEKS`, `hold = 21`, `targets(view) -> list[Target]`; non-empty on every month-start row when any name is ranked; `[]` on other rows (hold).
- Validation layout: `artifacts/portfolio/accruals-oos/{oos-daily.npy, oos-dates.npy, config.json}` with `config.json` keys `pbo = 0.576`, `variant = "f87cdb29608b"`, `horizon = "weeks"`, `top = 25`, `edge_bps` (mean excess per 21 sessions in bp).
- Runner config keys (new, optional): `data_root` (default `data/ml`), `half_spread_default_bps` (default none → error for names outside the ML universe, as today), `symbols_file` (mutually exclusive with `symbols`/`universe`); `[multiday_drawdown] accruals = 0.10` required when the kind is used; `KINDS`/`TRADED_KINDS`/`KIND_PARAMS["accruals"] = {"top": 25}`/`MULTIDAY_KINDS` all gain `accruals`; `_make_sleeve` raises `ValueError` on an unknown kind.
- Symbols: REST snapshot/quote/asset calls batch at 100 symbols per request; hard cap 600 distinct symbols for portfolio runs; no websocket subscription in the portfolio runner (verify; if a streaming path exists for scheduled runs, it must stay disabled for this config).
- Fundamentals refresh: first session seen in an ISO week, after the bars refresh, in a worker thread; EDGAR via `hft.ml.earnings.EdgarClient` (5 req/s, `SEC_EDGAR_USER_AGENT`); submissions per symbol → names with a `10-K` filed after the manifest cursor → `download_companyfacts` for those; cursor and merge in `data/earnings/companyfacts.manifest.json` under lock `data/earnings/.refresh.lock`; failure → `retry_after` one session, stale data keeps serving; journal row `fundamentals_refresh` (checked, refreshed, failures, cursor).
- Guard amendment: dated line in `docs/specs/2026-12-22-multiday-guard-preregistration.md` setting `accruals` to 10% rolling-60-session, before the run starts.
- Repo rules: ruff 100 columns, docstrings, no secrets, no absolute home paths, Conventional Commits, no Co-Authored-By; tests need no network/market data; `taskset -c 0-3,6-9`; never touch the live bots (`pgrep -af "[h]ft trade"`), their `.state/` or `logs/`.

## Review Focus

1. A month-start row where the factor matrix has fewer than 5 ranked names must still return targets (the previous month's or the few ranked), never `[]` (which the runner reads as "go to cash"); pinned in Task 1 (`test_month_start_never_empty_when_names_exist`).
2. The validation series must start at the sleeve's first non-zero session and contain no 2025+ dates; pinned in Task 2 (`test_series_starts_at_first_position_and_stops_before_2025`).
3. `symbols_file` with 493 names must pass config validation, hash into the run identity, and produce 493 accruals books plus the fallback's own names; pinned in Task 3 (`test_symbols_file_books_and_identity`).
4. A refresh failure (HTTP error, lock timeout) must not stop the runner or block the trade step; pinned in Task 4 (`test_refresh_failure_sets_retry_and_keeps_running`).
5. The real run's config must load unchanged; pinned in Task 3 (`test_real_run_config_unchanged`).

---

### Task 1: `FactorSource` and `AccrualsSleeve`

**Files:**
- Create: `hft/portfolio/factors.py`, `hft/portfolio/sleeves/accruals.py`
- Test: `tests/test_portfolio_accruals_sleeve.py`

**Interfaces:**
- Consumes: `hft.ml.fundamentals` (`annual_facts`, `fiscal_table`, `factor_matrix`, `FiscalYear`), `hft.ml.fundamentals_rank.factor_percentile`, `hft.ml.earnings_sue.read_companyfacts`, `hft.portfolio.sleeve` (`Sleeve`, `SleeveView`, `Target`, `Horizon`).
- Produces:
  - `FactorSource(tables: dict[str, list[FiscalYear]])` with `matrix(dates: np.ndarray, symbols: tuple[str, ...], factor: str) -> np.ndarray` (D, S) via `factor_matrix`; `FactorSource.from_cache(earnings_root: Path, symbols: Sequence[str], ciks: dict[str, int]) -> FactorSource` (reads companyfacts, builds tables; symbols without facts get no table); `FactorSource.from_json(path) -> FactorSource` (the `fiscal-tables.json` layout written by `scripts/fundamentals_factors.py extract`).
  - `AccrualsSleeve(source: FactorSource, top: int = 25, edge_bps: float = 0.0)`: `name = "accruals"`, `horizon = Horizon.WEEKS`, `hold = 21`; `targets(view)` returns `[]` unless `view.is_month_start`; on a month start computes `factor_percentile(source.matrix(view.dates, view.symbols, "accruals")[view.row], "accruals")` over the current row only (row-wise ranking over names with finite values), picks the `top` highest percentiles (ties by column order), equal weight `1/len(picks)`, `expected_edge_bps = edge_bps`; if no name is ranked, returns the previous month's targets (kept on the instance) or `[]` when there has never been one.

- [ ] **Step 1: Failing tests** — `test_targets_only_on_month_start`, `test_top_25_equal_weight_low_accruals_first`, `test_month_start_never_empty_when_names_exist` (3 ranked names → 3 targets), `test_falls_back_to_previous_month_when_nothing_ranked`, `test_point_in_time_second_session_rule_through_source` (a filing on day d is first visible at row d+2), `test_from_json_roundtrip`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** (docstrings: the monthly-rebalance approximation of the hold-63 evidence and why the series the allocator sees comes from the backtester).
- [ ] **Step 4: Run** `tests/test_portfolio_accruals_sleeve.py tests/test_ml_fundamentals.py` → pass; ruff.
- [ ] **Step 5: Commit** `feat(portfolio): low-accruals sleeve with a point-in-time factor source`.

### Task 2: validation series

**Files:**
- Create: `scripts/accruals_validation_series.py`
- Test: `tests/test_accruals_validation_series_script.py`

**Interfaces:**
- Consumes: Task 1; `hft.portfolio.backtest.simulate(bars, sleeves, fallback, half_spreads: dict[str, float], config: BacktestConfig) -> BacktestResult` and the series extraction pattern in `scripts/momentum_validation_series.py` (first non-zero value onward); `hft.ideas.harness.load_bars(root, symbols, "development")`; `hft.ml.sleeve_search.universe_half_spreads(symbols, default_bps)`; `hft.ml.universe.read_symbol_file`.
- Produces: CLI `--root data/ml-broad --symbols-file configs/sp500-2026-12-26.txt --half-spread-default 5 --fiscal-tables artifacts/fundamentals/fiscal-tables.json --out artifacts/portfolio/accruals-oos` writing the three files with `config.json = {"pbo": 0.576, "variant": "f87cdb29608b", "horizon": "weeks", "top": 25, "edge_bps": <mean excess per 21 sessions, bp>, "source": "scripts/accruals_validation_series.py", "root": ..., "symbols": <count>}`; prints the series mean per session (bp), the 3x-cost mean, and `POSITIVE`/`NOT_POSITIVE` for the validation mean.

- [ ] **Step 1: Failing tests** — `test_writes_sleeve_layout_with_pbo_and_edge` (synthetic bars + fiscal tables, monkeypatched `load_bars`), `test_series_starts_at_first_position_and_stops_before_2025`, `test_prints_sign_verdict`.
- [ ] **Step 2: Run to verify they fail.** · **Step 3: Implement.** · **Step 4: Run** the test file + `tests/test_momentum_validation_series_script.py`; ruff. · **Step 5: Commit** `feat(portfolio): accruals validation series for the allocator`.

### Task 3: runner config, kind registration, data root, symbol batching

**Files:**
- Modify: `hft/trading/portfolio_config.py` (`KINDS`, `TRADED_KINDS`, `KIND_PARAMS`, `TOP_LEVEL` + `data_root`, `half_spread_default_bps`, `symbols_file`), `hft/trading/multiday_guard.py` (`MULTIDAY_KINDS`), `hft/trading/portfolio_runner.py` (`_make_sleeve` builds `AccrualsSleeve` from a `FactorSource` loaded from `data/earnings` for the run's symbols; raises on unknown kinds; spread table uses the default for non-universe names; `data_root` from config), `hft/trading/command.py` (data root from config; `SCHEDULED_SYMBOLS` → batch size 100 and `PORTFOLIO_MAX_SYMBOLS = 600`; batched REST helpers), `hft/portfolio/live_bars.py` only if the refresh needs the default spread or a root parameter it lacks.
- Create: `configs/portfolio-accruals.toml` (per the spec's Config section).
- Test: `tests/test_trading_portfolio_config.py`, `tests/test_trading_portfolio_runner.py` (existing files; add cases), `tests/test_trading_command.py`.

**Interfaces:**
- Produces: `PortfolioConfig.data_root: Path`, `.half_spread_default_bps: float | None`, symbols from `symbols_file` (read via `read_symbol_file`, validated with `SYMBOL`, part of the identity hash through the file BYTES of the TOML plus the symbol list); `batched(items, size=100)` helper used by the snapshot/quote/asset calls; `_make_sleeve` for `accruals`: `AccrualsSleeve(FactorSource.from_cache(ROOT/"data"/"earnings", symbols, ciks), top=params["top"], edge_bps=<from validation config.json>)`, where `ciks` comes from `hft.ml.earnings.read_filings(root, "edgar-8k-broad.parquet")` (most frequent CIK per symbol) with a clear error when the cache is missing.

- [ ] **Step 1: Failing tests** — `test_accruals_kind_registered_everywhere`, `test_unknown_kind_raises`, `test_symbols_file_books_and_identity` (493-name file → 493 accruals books + fallback names; identity changes when the file content changes), `test_data_root_and_default_spread_flow_to_runner`, `test_real_run_config_unchanged` (parse `configs/portfolio-paper.toml`: same sleeve names, kinds, budgets, data_root `data/ml`), `test_portfolio_symbol_cap_600_and_batching`, `test_no_stream_subscription_for_portfolio_runs` (assert the scheduled portfolio path never opens the quote stream; if it does today, this test documents and pins the disabled behaviour for this config).
- [ ] **Step 2: Run to verify they fail.** · **Step 3: Implement.** · **Step 4: Run** `tests/test_trading_portfolio_config.py tests/test_trading_portfolio_runner.py tests/test_trading_command.py tests/test_portfolio_accruals_sleeve.py`; ruff. · **Step 5: Commit** `feat(trading): accruals sleeve kind, broad data root, symbols file and REST batching for portfolio runs`.

### Task 4: weekly fundamentals refresh step

**Files:**
- Create: `hft/portfolio/fundamentals_refresh.py`
- Modify: `hft/trading/portfolio_runner.py` (`_fundamentals_step` in `_tick` after `_refresh_step`; state keys `fundamentals_week`, `fundamentals_retry_after`), `hft/ml/earnings_sue.py` only if `download_companyfacts` needs a `symbols→cik` override or cursor support.
- Test: `tests/test_portfolio_fundamentals_refresh.py`, `tests/test_trading_portfolio_runner.py`

**Interfaces:**
- Produces: `refresh_fundamentals(earnings_root: Path, symbols: Sequence[str], ciks: dict[str, int], client: EdgarClient, *, since: str | None, lock_timeout: float = 600.0) -> RefreshReport(checked: int, refreshed: list[str], failures: list[str], cursor: str)`: lock `earnings_root/.refresh.lock`; for each symbol GET the submissions page, collect `10-K` filings with `filingDate > since`; download companyfacts for those names (`download_companyfacts` merge semantics); write `cursor` (today's ISO date) into the manifest; `FundamentalsRefresher` runs it in a `threading.Thread` and exposes `start()`, `done`, `result`; the runner step: due when the ISO-week key differs from `state["fundamentals_week"]` and now ≥ `fundamentals_retry_after`; on completion journals `fundamentals_refresh` and rebuilds the accruals sleeve's `FactorSource` before the next decision; on failure sets `retry_after` = next session and journals the error.

- [ ] **Step 1: Failing tests** — `test_refresh_downloads_only_names_with_new_10k` (fake client: two symbols, one with a new 10-K after the cursor), `test_cursor_written_and_manifest_merged`, `test_lock_timeout_reports_failure`, `test_refresh_failure_sets_retry_and_keeps_running` (runner step with a failing refresher: trade step still runs; retry next session), `test_step_due_once_per_iso_week`.
- [ ] **Step 2: Run to verify they fail.** · **Step 3: Implement.** · **Step 4: Run** the two test files + `tests/test_earnings_sue.py`; ruff. · **Step 5: Commit** `feat(trading): weekly point-in-time fundamentals refresh for the accruals sleeve`.

### Task 5: docs and guard amendment

**Files:**
- Modify: `docs/specs/2026-12-22-multiday-guard-preregistration.md` (dated amendment: `accruals` 10%), `docs/operations.md` (sleeve kinds, config keys, refresh step, the shadow run), `docs/architecture.md` (one paragraph: factors source and refresh), `docs/project-history.md` (entry), `README.md` if it lists sleeve kinds.
- [ ] Write, run `typos`, commit `docs: accruals sleeve operations, guard amendment and history`.

### Task 6: execution (controller, in order)

- [ ] Build the validation series: `scripts/accruals_validation_series.py ...` → record mean/3x/sign in the ledger file; if NOT_POSITIVE, stop here and record (no run).
- [ ] Bootstrap refresh of `data/ml-broad` through yesterday (`hft.ml.download --root data/ml-broad --timeframe 1Day` for the symbol file plus SPY/QQQ, and `1DayRaw`), then `SHADOW=1 CONFIG=configs/portfolio-accruals.toml RUN=portfolio-accruals tmp/start-portfolio.sh` after merge; verify `--status`, journals, no orders; record pid/log in `CLAUDE.local.md`.
