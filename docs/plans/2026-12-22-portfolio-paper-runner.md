# Portfolio Paper Runner Implementation Plan (plan 5 of the multi-horizon profit system)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the portfolio (fallback basket + sleeves under the evidence-based allocator) on
ONE Alpaca paper account in one process, with per-sleeve ledgers and journals, a
data-derived multi-day drawdown guard, shadow tracking for unfunded sleeves so paper
evidence accrues without orders, per-sleeve reporting, a dashboard panel, and the daily
record. Real money stays behind the trading-spec gates.

**Architecture:** `PortfolioBroker` books become keyed by `(sleeve, symbol)` with
reconciliation summed per symbol and journals under `logs/trade/<run>/<sleeve>/`.
`hft/trading/portfolio_runner.py` subclasses `OvernightRunner`: 08:55 data refresh,
daily-horizon sleeve rebalances in the 09:31-10:30 window, a weekly allocator step
(Monday pre-open) reading validation series from artifacts and paper returns from the
journals, `AllocatorLog` for every weight change, and shadow rows for sleeves at weight 0.
A `MultiDayGuard` (rolling 60-session drawdown at the recovery-study limits) replaces the
5% latch for multi-day sleeves only, pre-registered as a risk change. Reporting, the
record script and `/api/trading` gain sleeve awareness. The live start is an owner gate.

**Tech Stack:** Python 3.12, existing `hft.trading` (OvernightRunner, PortfolioBroker,
SymbolBook, AccountGuard, EventLog), `hft.portfolio` (sleeves, allocator), `tomllib`,
pytest; React/Vite frontend for the panel; Playwright MCP for browser verification.

**Spec:** `docs/specs/2026-12-21-multi-horizon-profit-system-design.md` (sections 4, 5, 6,
7, 8, owner decision 1, "Design" fallback) and `docs/trading-spec.md`.

## Global Constraints

- Paper orders only on the account the owner designates, only after Task 6's owner
  go-ahead; until then every real-account step is a dry start (`--shadow-only`: compute,
  journal, no orders). Live trading is out of scope; `LIVE_REFUSAL` unchanged.
- One process, one paper account, one `AccountStateStore` lock as today. Books keyed by
  `(sleeve, symbol)`; broker positions reconciled as the SUM over sleeves per symbol;
  open orders mapped by `client_order_id` to a `(sleeve, symbol)` book.
- Sizing budget `5000.0` total (config), split by allocator weights; per-sleeve budgets are
  fractions of the total; `SCHEDULED_SYMBOLS=100` applies to DISTINCT symbols.
- Allocator as merged: probation `0.05`, cap `0.40`, funding needs DSR `>= 0.9` AND PBO
  `< 0.5` (a missing PBO is NOT funded: plan-1 limitation closed here) or `>= 20` positive
  paper sessions; defund on a negative `40`-session paper window; weekly rebalance.
  Evidence: `validation_daily` from `artifacts/sleeves*/<variant>/oos-daily.npy` or the
  rule sleeves' backtest series; `paper_daily` from the run's own journals (completed
  sessions only); shadow rows count as paper evidence ONLY for the "recovers" check, never
  for funding.
- Multi-day guard (pre-registered in Task 4 before any real session): rolling 60-session
  drawdown limit `8%` for the momentum sleeve and `10%` for the fallback and any other
  multi-day sleeve (docs/recovery-study-results.md); the account-wide `2%` daily-loss halt
  and the intraday sleeves' `5%` latch are unchanged. Exits are never blocked.
- Edge gate `k = 2.0` on traded prices (plan 3 factors); the fallback is exempt.
- Causality: decisions at row d use closes through d-1 and the day's open; the live bars
  loader reads `data/ml/1Day` through yesterday plus today's open from the broker quote.
  Reading 2025+ daily files for LIVE decisions is permitted (not evaluation); every research
  path keeps its guards.
- Journals keep the hash chain; `scripts/paper_report.py`, `status.py` and the dashboard
  read the new layout; `docs/portfolio-forward.md` is the record file; percent first.
- Python 3.12, ruff 100 columns, `tests/test_<module>.py`, Conventional Commits, no
  `Co-Authored-By`, no absolute home paths, never print environment values. Paper bots on
  cores 4-5 untouched until Task 6.

## Review Focus

1. Two sleeves holding the same symbol must reconcile against ONE broker position without
   a false mismatch, and a fill must land in the right sleeve's book; test in Task 2.
2. A sleeve at weight 0 must place NO orders but still journal shadow rows; test in Task 3.
3. The allocator must see paper returns only from COMPLETED sessions and never from the
   current one; test in Task 3.
4. The multi-day guard must never block an exit and must halt entries for the right sleeve
   only; test in Task 4.
5. A restart mid-session must not re-send entries already attempted (the `attempted` keys
   include the sleeve); test in Task 3.

---

### Task 1: Live daily bars and the daily refresh

**Files:**
- Create: `hft/portfolio/live_bars.py`
- Test: `tests/test_portfolio_live_bars.py`

**Interfaces:**
- Consumes: `hft.ml.download.read_bars(root, "1Day"/"1DayRaw", symbol)`, `hft.ml.features._day`, `_aligned`-style alignment, `hft.ml.prices.adjustment_factors`, `hft.ml.live.NewsPicker.refresh` pattern (`hft/ml/live.py:41-54`) or `download_bars`.
- Produces: `load_live_bars(root: Path, symbols: Sequence[str], *, through: str) -> Bars` (all sessions through `through` (YYYY-MM-DD, yesterday), with `factors` when `1DayRaw` exists; NOT split-guarded; module docstring states live-only use and that research code must keep using `harness.load_bars`); `refresh_daily(root: Path, symbols: Sequence[str], *, end: date, client=None, log=print) -> None` downloading `1Day` and `1DayRaw` through `end` for `symbols` + SPY/QQQ and rewriting the manifest (reuse `download_bars`/`download_raw_daily`); `with_today_open(bars: Bars, opens: dict[str, float], date: str) -> Bars` appending one row for today with opens only (closes/highs/lows NaN) so `SleeveView(bars, last_row)` is causal for today's decision.

- [ ] **Step 1: Failing tests** (`tmp_path` parquet fixtures; a fake client for refresh)

```python
def test_load_live_bars_reads_through_date_and_fills_factors(tmp_path): ...
def test_load_live_bars_is_not_split_guarded_but_documented(tmp_path): ...  # loads a 2025 row
def test_with_today_open_appends_causal_row(): ...
def test_refresh_daily_downloads_both_series_and_rewrites_manifest(tmp_path): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; lint**
- [ ] **Step 3: Commit** `feat(portfolio): live daily bars loader and daily refresh`

---

### Task 2: Sleeve-keyed books in the broker

**Files:**
- Modify: `hft/trading/broker.py`, `hft/trading/status.py`, `scripts/paper_report.py`, `hft/logs.py` (only if needed)
- Test: `tests/test_trading_broker.py`, `tests/test_paper_report.py`

**Interfaces:**
- Consumes: `PortfolioBroker.__init__(client, budgets, costs, risk_factory, *, run_dir, identity, clock, book_class)`, `reconcile`, `poll`, `save`, `_book_income`, `_split_activities`.
- Produces: `BookKey = tuple[str, str]` (sleeve, symbol); `budgets` may be keyed by `str` (legacy: sleeve `"default"`) or `BookKey`; `books: dict[BookKey, SymbolBook]`; `book(sleeve, symbol)`; `positions_by_symbol() -> dict[str, Decimal]` used by `reconcile` (sum over sleeves); `pending` orders mapped `client_order_id -> BookKey`; `save()` state keyed `"sleeve/symbol"` with a legacy loader for plain `symbol` keys (existing runs must restore unchanged: test with a saved plain-key state); journals: legacy runs keep `logs/trade/<run>/<SYMBOL>-<ns>.jsonl`; sleeve runs use `logs/trade/<run>/<sleeve>/<SYMBOL>-<ns>.jsonl` and `start` metadata gains `"sleeve"`; `paper_report.load_trades/load_open_lots/load_sessions` and `status.stock_rows` glob both layouts and carry `sleeve` in their rows; `paper_report --markdown` adds a per-sleeve section and a portfolio total.

- [ ] **Step 1: Failing tests**

```python
def test_legacy_state_with_plain_symbol_keys_restores_unchanged(tmp_path): ...
def test_two_sleeves_same_symbol_reconcile_against_summed_position(tmp_path): ...
def test_fill_lands_in_the_submitting_sleeves_book(tmp_path): ...
def test_split_and_income_booking_cover_every_sleeve_book(tmp_path): ...
def test_paper_report_reads_sleeve_layout_and_totals_per_sleeve(tmp_path): ...
def test_status_rows_carry_sleeve(tmp_path): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; lint** (`tests/test_trading_broker.py tests/test_trading_overnight.py tests/test_paper_report.py`; these share a lock file: never in parallel)
- [ ] **Step 3: Commit** `feat(trading): sleeve-keyed books with summed reconciliation and sleeve journals`

---

### Task 3: PortfolioRunner with allocator, shadow rows and config

**Files:**
- Create: `hft/trading/portfolio_runner.py`, `hft/trading/portfolio_config.py`, `configs/portfolio-paper.toml`
- Modify: `hft/strategies.py` (`portfolio:<path>` prefix; `"portfolio"` in `SCHEDULED_STRATEGIES`), `hft/trading/command.py` (`run_identity` hashes the TOML; `_run_overnight` dispatches `portfolio`), `hft/portfolio/allocator.py` (`_is_funded`: PBO `None` -> not funded)
- Test: `tests/test_trading_portfolio_runner.py`, `tests/test_portfolio_allocator.py`, `tests/test_strategies.py`

**Interfaces:**
- Consumes: Task 1 loader/refresh; Task 2 `BookKey` books; `hft.portfolio.sleeve` (`Sleeve`, `SleeveView`, `Target`, `edge_gate`, `MomentumSleeve`, `FallbackSleeve`, `SeriesSleeve` for validation evidence); `allocate`, `AllocatorConfig`, `SleeveEvidence`, `AllocatorLog`; `OvernightRunner` hooks (`_tick`, `_entries`, `_exits`, `_submit`, `_check_guard`, `attempted` keys, `extra`).
- Produces:
  - `portfolio_config.py`: `@dataclass(frozen=True) PortfolioConfig(total_budget: Decimal, k: float, sleeves: tuple[SleeveConfig, ...], allocator: AllocatorConfig, refresh_time: str = "08:55", trade_window: tuple[str, str] = ("09:31", "10:30"), allocate_weekday: int = 0, multiday_drawdown: dict[str, float])`; `SleeveConfig(name: str, kind: Literal["momentum", "fallback", "series"], params: dict, validation_series: Path | None, shadow_when_unfunded: bool = True)`; `load_config(path) -> PortfolioConfig` (tomllib) with validation (fractions sum <= 1, known kinds).
  - `portfolio_runner.py`: `PortfolioRunner(OvernightRunner)`: `__init__(config: OvernightConfig, broker, windows, *, portfolio: PortfolioConfig, data_root: Path, log_dir: Path, clock, sleep, prices, calendar_source, refresh=refresh_daily)`; per sleeve a `Sleeve` instance from `kind`; `_tick` adds: at `refresh_time` once per session call `refresh` then rebuild bars; on `allocate_weekday` pre-open run `_allocate()` (evidence from `validation_series` and `paper_daily()`; writes `AllocatorLog` to `log_dir/allocator.jsonl`, persists weights in `extra["portfolio"]["weights"]`); inside the trade window on each sleeve's rebalance day compute `targets(SleeveView(with_today_open(...)))`, apply `edge_gate` with traded prices (except exempt), and submit day-limit buys/sells per `(sleeve, symbol)` book to reach `weight * budget_fraction * total_budget`; sleeves with weight 0 journal `shadow` rows (`{"event": "shadow", "sleeve", "symbol", "target_weight", "open"}`) and place no orders; `paper_daily(sleeve) -> np.ndarray` from `equity` rows of COMPLETED sessions in the sleeve's journals (shadow sleeves: from shadow marks); `attempted` keys are `(sleeve, symbol, session_id, step)`.
  - `allocator._is_funded`: `pbo is None` -> False on the DSR route (paper route unchanged); test updated.
  - CLI: `python -m hft trade --paper --strategy portfolio:configs/portfolio-paper.toml --name portfolio [--shadow-only]`; `--shadow-only` journals everything and sends no orders (used for the dry start).
  - `configs/portfolio-paper.toml`: total_budget 5000, sleeves: fallback (names 5, trend 200, fraction 1.0 remainder), momentum (top 10, validation series from `artifacts/sleeves-rawfloor` is NOT a momentum series: use the plan-1 backtester's momentum daily returns written to `artifacts/portfolio/momentum-oos.npy` by a small script step in this task), multiday_drawdown {momentum: 0.08, fallback: 0.10}.

- [ ] **Step 1: Failing tests** (fake clock/exchange from `tests/test_trading_overnight.py`, synthetic bars, patched refresh)

```python
def test_parse_strategy_portfolio_prefix_and_identity_hashes_config(tmp_path): ...
def test_runner_refreshes_once_per_session_then_rebuilds_bars(tmp_path): ...
def test_weight_zero_sleeve_journals_shadow_rows_and_sends_no_orders(tmp_path): ...
def test_allocator_sees_only_completed_sessions(tmp_path): ...
def test_restart_mid_session_does_not_resend_attempted_entries(tmp_path): ...
def test_shadow_only_flag_sends_nothing(tmp_path): ...
def test_missing_pbo_is_not_funded(): ...
def test_targets_sized_by_weight_times_budget_and_gated_on_traded_price(tmp_path): ...
```

- [ ] **Step 2: Run to fail; implement; run to pass; lint**
- [ ] **Step 3: Commit** `feat(trading): portfolio paper runner with allocator, shadow rows and TOML config`

---

### Task 4: Multi-day drawdown guard (pre-registered risk change)

**Files:**
- Create: `docs/specs/2026-12-22-multiday-guard-preregistration.md`, `hft/trading/multiday_guard.py`
- Modify: `hft/trading/portfolio_runner.py` (use it per sleeve), `docs/trading-spec.md` (new subsection), `AGENTS.md` invariants line (clarify: fraction-based limits unchanged for intraday; multi-day sleeves use the pre-registered rolling guard)
- Test: `tests/test_trading_multiday_guard.py`

**Interfaces:**
- Produces: `MultiDayGuard(limit: float, window: int = 60)` with `observe(session_id: str, equity: Decimal) -> str | None` (keeps a deque of session-end equities; halts entries with `"multiday_drawdown"` when `equity <= max(window) * (1 - limit)`; clears when a new window high is set), `to_state()/restore()`; the runner keeps one per multi-day sleeve and the account-wide `AccountGuard(daily_loss=0.02)` for the daily halt; `AccountGuard.max_drawdown` is NOT applied to multi-day sleeves (documented); exits never blocked.

- [ ] **Step 1: Pre-registration** (rule, limits 8%/10% from the recovery study, window 60, what changes vs the 5% latch, what stays) committed alone: `docs(specs): pre-register the multi-day drawdown guard`.
- [ ] **Step 2: Failing tests** (`halts at the limit`, `never blocks exits`, `clears on new high`, `restores across restart`, `applies to the right sleeve only`)
- [ ] **Step 3: Run to fail; implement; run to pass; lint**
- [ ] **Step 4: Docs** (trading-spec subsection "Multi-day sleeves"; AGENTS.md one-line clarification; project-history)
- [ ] **Step 5: Commit** `feat(trading): rolling multi-day drawdown guard for portfolio sleeves`

---

### Task 5: Reporting, record and dashboard panel

**Files:**
- Modify: `scripts/paper_report.py` (portfolio markdown: per-sleeve table, allocator weights history from `allocator.jsonl`, win-day share, monthly percent), `scripts/record_paper_day.sh` (works for `portfolio`), `hft/dashboard.py` (`/api/trading` run entries gain `sleeves: [{name, weight, budget, equity_pct, positions}]` and `allocator: {last_session, reasons}`), `frontend/src/` (a read-only "Sleeves" table in the trading panel; truthful empty state)
- Test: `tests/test_paper_report.py`, `tests/test_dashboard.py`, frontend tests

- [ ] **Step 1: Failing tests** (synthetic sleeve journals + allocator.jsonl; dashboard JSON shape; frontend render with and without sleeves)
- [ ] **Step 2: Run to fail; implement; run to pass; lint; `npm --prefix frontend test && npm --prefix frontend run build && npm --prefix frontend run format:check`**
- [ ] **Step 3: Browser verification** with the Playwright MCP against `python -m hft dashboard --port 8765` on a synthetic `.state/trade/portfolio-demo` fixture (screenshot saved under `docs/img/`, referenced in the PR); no real account access.
- [ ] **Step 4: Commit** `feat(dashboard): sleeve and allocator panel; portfolio paper report and record`

---

### Task 6: Dry start, owner gate, operations

**Files:**
- Create: `tmp/start-portfolio.sh` (git-ignored; documented in `docs/operations.md`), `docs/agents/STEPS-FOR-OWNER.md` entry (git-excluded)
- Modify: `docs/operations.md`, `README.md`, `docs/architecture.md`, `docs/project-history.md`

- [ ] **Step 1: Shadow-only dry start** on the account the owner designates (recommendation: account 2 after the momentum bot's next monthly rebalance; the momentum sleeve becomes part of the portfolio): `--shadow-only` for one full session; verify journals, allocator.jsonl, report, dashboard; no orders placed (check the account's order list is empty for the run).
- [ ] **Step 2: Owner gate**: write `docs/agents/STEPS-FOR-OWNER.md` items: (a) confirm the account and the stop date for the current momentum bot (liquidation at its rebalance), (b) approve removing `--shadow-only`, (c) install the cron watchdog/record lines (crontab edits are the owner's; provide the exact lines), (d) note that the initial allocation will be fallback-heavy because no sleeve is funded.
- [ ] **Step 3: Docs** (operations: start/stop/report commands; README portfolio paragraph with the honest state; architecture entries; project-history).
- [ ] **Step 4: Commit** `docs(ops): portfolio paper runner dry start and owner steps`

---

## Self-review notes

- Spec coverage: section 4 allocator in live use (Task 3, incl. the PBO fix), section 5 runner (Tasks 2-3), section 6 learning from paper (paper_daily evidence; fill calibration deferred: note in Task 5 docs), section 7 explanations (deferred: feature attribution for tree sleeves only matters once a model sleeve is funded; note), section 8 paper criteria (Task 5 report), owner decision 1 (Task 4), live gate unchanged (Task 6).
- Names consistent: `load_live_bars`, `refresh_daily`, `with_today_open`, `BookKey`, `book(sleeve, symbol)`, `positions_by_symbol`, `PortfolioConfig`, `SleeveConfig`, `load_config`, `PortfolioRunner`, `paper_daily`, `MultiDayGuard`.
- Review Focus 1-5 map to Tasks 2, 3, 3, 4, 3.
- Honest expectation: with no funded sleeve, the first paper weeks will be fallback plus a 5% probation momentum sleeve; that is the design working as intended, and the record will say so.
