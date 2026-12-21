# Portfolio Core Implementation Plan (plan 1 of the multi-horizon profit system)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver the research harness, the drawdown-recovery study, the sleeve and
allocator core, and a daily-bar portfolio backtester that reports the development
success criteria, plus the fix for the momentum bot that has recorded no fills.

**Architecture:** New package `hft/portfolio/` holds the `Sleeve` interface, the
fallback sleeve, a momentum sleeve adapter, the evidence-based allocator and a
nested walk-forward backtester over daily bars using the shared cost model. New
package `hft/ideas/` holds the idea-testing harness (`try_idea`) that reuses
`hft/ml/rule_tests.py` statistics and appends to `docs/research/idea-ledger.md`.
Scripts wrap both for the CLI. Everything here reads development data only
(years <= 2022 by default, holdout 2023-2024 only when explicitly requested, test
2025+ never).

**Tech Stack:** Python 3.12, numpy, pyarrow, existing `hft.ml` statistics
(`rule_tests`, `evaluate.deflated_sharpe`, `rl_train.pbo`), pytest, ruff.

**Spec:** `docs/specs/2026-12-21-multi-horizon-profit-system-design.md`

Later plans: plan 2 training pipeline (Kaggle + Colab notebook, cost-aware
models, RL), plan 3 live portfolio paper runner in one account, record script and
dashboard, plan 4 the self-improvement loop.

## Global Constraints

- Stocks only, long-only, fractional. Sizing budget default `5000.0` dollars;
  every report leads with percent return.
- Never read reserved sessions: default split is development (2016-2022);
  `--split holdout` (2023-2024) requires an explicit flag; `test` (2025+) raises.
- Cost model: per side `(half_spread_bps + SLIPPAGE_BPS) / 1e4`, half-spread
  floored at half a cent (`hft.ml.fills.half_spread_bps`), stress at `3.0x`.
- Edge gate: an entry needs `expected_edge_bps >= k * round_trip_cost_bps`,
  `k = 2.0` default. The fallback sleeve is exempt (it parks capital) but obeys
  its trend filter.
- Allocator: probation budget `0.05`, per-sleeve cap `0.40`, full funding needs
  deflated Sharpe `>= 0.9` and PBO `< 0.5` or `>= 20` paper sessions with positive
  net; defund when rolling `40`-session paper net `< 0` and its lower CI `< 0`;
  weekly rebalance; fractional Kelly `0.5`; trial count includes `124` prior
  repo variants.
- Development success: net percent return positive in `>= 20` of the 24 rolling
  21-session months of 2023-2024 (nested allocator), positive in the 2022 stress
  fold, positive at 3x costs, deflated Sharpe `> 0.5`; holding and fallback-alone
  reported alongside, never gating.
- Python 3.12, ruff 100 columns, `tests/test_<module>.py`, Conventional Commits,
  no `Co-Authored-By`, no absolute home paths in files.
- Paper bots on cores 4-5 are running; never restart them except in Task 1 after
  the fix is verified.

## Review Focus

1. Asking any harness or backtest for the `test` split, or a date range reaching
   2025, must raise before any parquet is read. Test in Task 2 and Task 7.
2. Symbols with NaN gaps (late listings, missing bars) must produce no trade, not
   a crash or a phantom fill. Test in Task 2 (`drift` sees NaN opens) and Task 5
   (fallback skips NaN names).
3. Allocator with no qualifying sleeves, or with every sleeve negative, must hand
   100% to fallback with weights summing to 1. Test in Task 6.
4. Allocator with fewer than 40 paper sessions must treat a sleeve as on
   probation, not defunded. Test in Task 6.
5. Fallback trend filter with fewer than 200 sessions of history must choose cash.
   Test in Task 5.

---

### Task 1: Momentum bot has recorded picks but zero fills

**Files:**
- Modify: `hft/trading/momentum.py` (where the diagnosis points)
- Test: `tests/test_trading_overnight.py`

**Interfaces:**
- Consumes: `MomentumRunner._entries(window, now)`, `_target`, `OvernightBook.submit_order`
  refusal reasons (`overnight.py:88-128`), journal events `order`, `quality`, `halt`.
- Produces: nothing new; behaviour fix only.

- [ ] **Step 1: Diagnose from the journal (read-only)**

Run:
```bash
.venv/bin/python scripts/paper_report.py --run momentum | tail -20
for f in logs/trade/momentum/*.jsonl; do jq -c 'select(.event=="order" or .event=="halt" or .event=="quality") | {event, wall_ns, reason: (.reason // .decision.reason // null), step}' "$f"; done | sort | uniq -c | sort -rn | head
```
Expected: a dominant refusal reason or an absent `order` event. Follow
superpowers:systematic-debugging; the fix must address the root cause named by
the evidence (candidates from the code: `_target` returning None because
`data/ml/1Day` was not refreshed for the month, `stale_broker_snapshot`,
`cash_limit`, `qty*limit < 1`, or `attempted` persisting across restarts).

- [ ] **Step 2: Write the failing regression test**

In `tests/test_trading_overnight.py`, add `test_momentum_enters_when_<root cause>`
using `Clock`, `Exchange`, `_run` and the `closes=lambda root, symbols: ...`
injection as in `test_momentum_buys_this_months_choice_after_the_open` (:529),
reproducing the exact condition found in Step 1 and asserting a `buy` order is
submitted and filled.

- [ ] **Step 3: Run it to verify it fails**

Run: `.venv/bin/python -m pytest -q tests/test_trading_overnight.py -k momentum`
Expected: the new test FAILS, the existing momentum tests pass.

- [ ] **Step 4: Fix the root cause in `hft/trading/momentum.py` (or `overnight.py` if shared)**

- [ ] **Step 5: Run the file, lint, format**

Run: `.venv/bin/python -m pytest -q tests/test_trading_overnight.py && .venv/bin/ruff check hft tests && .venv/bin/ruff format --check hft tests`
Expected: all pass.

- [ ] **Step 6: Record and commit**

Add a dated line to `docs/project-history.md` and to `docs/paper-acceptance-results.md`
(operations log) naming the cause. Commit:
```bash
git add hft/trading/momentum.py tests/test_trading_overnight.py docs/project-history.md docs/paper-acceptance-results.md
git commit -m "fix(trading): momentum entries <root cause>"
```
Then restart only the momentum bot: `kill -TERM $(cat tmp/momentum.pid)`, wait for
exit, run `tmp/start-momentum.sh`, confirm `pgrep -af "[h]ft trade"` shows both bots.

---

### Task 2: Idea harness library

**Files:**
- Create: `hft/ideas/__init__.py`, `hft/ideas/signals.py`, `hft/ideas/harness.py`
- Test: `tests/test_ideas_harness.py`

**Interfaces:**
- Consumes: `hft.ml.rule_tests.drift(dates, opens, signal, costs, hold)`,
  `side_costs(half_spreads, multiple)`, `block_interval`, `cluster_interval`,
  `summarize`, `SPLITS`; `hft.ml.evaluate.deflated_sharpe(sharpe, trials, days)`;
  `hft.ml.features._aligned(root, symbol, index)`; `hft.ml.download.read_bars`;
  `hft.ml.universe.UNIVERSE` (`symbol`, `half_spread_bps`).
- Produces:
  - `signals.py`: `SignalFn = Callable[[Bars, dict], np.ndarray]` where
    `Bars = NamedTuple(dates: np.ndarray[str], opens, highs, lows, closes, volumes: np.ndarray[float64] shape (D, S), symbols: tuple[str, ...])`;
    `REGISTRY: dict[str, SignalFn]` with `momentum` (params `lookback`, `skip`, `top`),
    `reversal` (params `lookback`, `bottom`), `always` (all True; the holding reference).
    Signals return a boolean `(D, S)` array, True on rows where a position is
    entered at the next open; NaN inputs give False.
  - `harness.py`:
    - `@dataclass(frozen=True) IdeaSpec(name: str, signal: str, params: dict, hold: int, split: str = "development", symbols: tuple[str, ...] | None = None)`
    - `load_bars(root: Path, symbols: Sequence[str], split: str) -> Bars`; raises
      `ValueError("test split is reserved")` for `split == "test"` and cuts rows to
      the split's years before returning.
    - `run_idea(spec: IdeaSpec, bars: Bars, *, half_spreads: np.ndarray, trials: int, seed: int = 0) -> IdeaResult`
    - `@dataclass(frozen=True) IdeaResult(spec, n_trades: int, net_bp: float, ci_low_bp: float, ci_high_bp: float, positive_share: float, net_bp_3x: float, excess_bp: float, sharpe: float, deflated_sharpe: float, trials: int, passed: bool)`
      with `passed = ci_low_bp > 0 and net_bp_3x > 0`.
    - `result_row(result: IdeaResult, date: str) -> str` (one markdown table row).

- [ ] **Step 1: Write failing tests**

```python
def test_momentum_signal_marks_top_names_only(): ...  # synthetic 400x5 bars, top=2 -> exactly 2 True per eligible row
def test_signal_nan_rows_are_false(): ...
def test_load_bars_refuses_test_split(tmp_path): ...  # ValueError before reading parquet (no files needed)
def test_load_bars_cuts_rows_to_development_years(tmp_path): ...  # write small parquet via pyarrow, assert max year 2022
def test_run_idea_always_signal_has_zero_excess(): ...  # 'always' with hold 1 equals benchmark: excess ~0, net < 0 by costs
def test_run_idea_passes_only_when_ci_low_positive_and_3x_positive(): ...  # synthetic trending bars
def test_result_row_is_single_line(): ...
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest -q tests/test_ideas_harness.py`
Expected: FAIL with import errors.

- [ ] **Step 3: Implement `signals.py` then `harness.py`**

`run_idea` builds costs with `side_costs(half_spreads, 1.0)` and `3.0`, calls
`drift`, derives `net` and `excess` arrays, `block_interval` on daily-aggregated
net returns for the CI, Sharpe from daily aggregated returns (`annualized`), and
`deflated_sharpe(sharpe, trials, days)`.

- [ ] **Step 4: Run tests, lint**

Run: `.venv/bin/python -m pytest -q tests/test_ideas_harness.py && .venv/bin/ruff check hft tests && .venv/bin/ruff format --check hft tests`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add hft/ideas tests/test_ideas_harness.py
git commit -m "feat(ideas): daily-bar idea harness with shared costs and deflated Sharpe"
```

---

### Task 3: `try_idea` CLI and the idea ledger

**Files:**
- Create: `scripts/try_idea.py`, `docs/research/idea-ledger.md`
- Test: `tests/test_try_idea_script.py`
- Modify: `README.md` (research section, 5 lines), `docs/project-history.md`

**Interfaces:**
- Consumes: Task 2 `IdeaSpec`, `load_bars`, `run_idea`, `result_row`;
  `hft.training.reserved_final_sessions`.
- Produces: CLI `python scripts/try_idea.py --signal momentum --param lookback=252 --param skip=21 --param top=10 --hold 21 [--split development|holdout] [--root data/ml] [--record]`.
  `--record` appends the row to `docs/research/idea-ledger.md` and sets `trials`
  to `PRIOR_TRIALS (124) + rows already in the ledger + 1`. `--split holdout`
  prints a warning that holdout is spent for this idea. Function
  `ledger_trials(path: Path) -> int` counts table rows.

- [ ] **Step 1: Create `docs/research/idea-ledger.md`**

Header: purpose paragraph (every attempt counts toward multiple-testing
corrections; 124 prior variants from `docs/ml-daytrader-results.md`), then table
`| date | idea | signal | params | hold | split | n | net bp | CI low | 3x net | DSR | verdict |`.

- [ ] **Step 2: Write failing tests**

```python
def test_ledger_trials_counts_rows_plus_prior(tmp_path): ...
def test_cli_rejects_test_split(tmp_path, capsys): ...  # SystemExit, message contains "reserved"
def test_cli_record_appends_one_row(tmp_path, monkeypatch): ...  # patch load_bars with synthetic Bars
```

- [ ] **Step 3: Run to verify fail, implement, run to verify pass**

Run: `.venv/bin/python -m pytest -q tests/test_try_idea_script.py`

- [ ] **Step 4: Smoke on real development data**

Run: `.venv/bin/python scripts/try_idea.py --signal momentum --param lookback=252 --param skip=21 --param top=10 --hold 21 --record`
Expected: one row appended, numbers printed, run time under 2 minutes.

- [ ] **Step 5: Docs and commit**

README: short "Idea harness" paragraph with the command. project-history: dated
entry "idea harness + ledger created; first row". Commit:
```bash
git add scripts/try_idea.py tests/test_try_idea_script.py docs/research/idea-ledger.md README.md docs/project-history.md
git commit -m "feat(ideas): try_idea CLI and idea ledger"
```

---

### Task 4: Drawdown-recovery study

**Files:**
- Create: `docs/specs/2026-12-21-recovery-study-preregistration.md`, `scripts/recovery_study.py`, `docs/recovery-study-results.md`
- Test: `tests/test_recovery_study_script.py`
- Modify: `docs/project-history.md`

**Interfaces:**
- Consumes: Task 2 `load_bars` (development split), `signals.REGISTRY["momentum"]`.
- Produces: `recovery_table(equity: np.ndarray, depths: Sequence[float], horizons: Sequence[int]) -> dict[tuple[float, int], tuple[int, int]]`
  mapping `(depth, horizon_sessions)` to `(episodes, recovered)`; `episodes`
  counts distinct drawdown episodes that reached `depth` below the running peak,
  `recovered` those back at the prior peak within `horizon_sessions` of first
  reaching the depth. `portfolio_equity(bars: Bars, signal: np.ndarray, hold: int) -> np.ndarray`
  equal-weight open-to-open compounding, no costs (costs do not change recovery
  shape materially; stated in the doc).

- [ ] **Step 1: Pre-registration doc, committed before running**

Rule: equity curves for (a) equal-weight universe, (b) momentum top-10 monthly,
(c) fallback basket proxy (5 lowest half-spread names, equal weight), on
2016-2022. Depths 2% to 20% in 1% steps; horizons 20, 60, 120 sessions. Decision
rule: multi-day guard limit = smallest depth where recovered/episodes within 60
sessions < 0.5, rounded down to a whole percent; if none below 20%, limit is 20%.
Commit: `git commit -m "docs(specs): pre-register drawdown recovery study"`.

- [ ] **Step 2: Failing tests**

```python
def test_recovery_table_counts_episode_once(): ...  # synthetic curve: one 10% dip recovering in 30 sessions -> (0.10,60):(1,1), (0.10,20):(1,0)
def test_recovery_table_ignores_shallower_depths(): ...
def test_portfolio_equity_equal_weight_compounds(): ...
```

- [ ] **Step 3: Run to fail, implement, run to pass**

Run: `.venv/bin/python -m pytest -q tests/test_recovery_study_script.py`

- [ ] **Step 4: Run the study and write results**

Run: `.venv/bin/python scripts/recovery_study.py --root data/ml --out docs/recovery-study-results.md`
The results doc gets the three tables and the derived limit per curve, plus the
sentence that the daily 2% halt and the intraday 5% latch are unchanged.

- [ ] **Step 5: Record and commit**

project-history entry with the derived limit. Commit:
```bash
git add scripts/recovery_study.py tests/test_recovery_study_script.py docs/recovery-study-results.md docs/project-history.md
git commit -m "feat(research): drawdown recovery study and derived multi-day guard limit"
```

---

### Task 5: Sleeve interface, momentum sleeve, fallback sleeve

**Files:**
- Create: `hft/portfolio/__init__.py`, `hft/portfolio/sleeve.py`, `hft/portfolio/sleeves/__init__.py`, `hft/portfolio/sleeves/momentum.py`, `hft/portfolio/sleeves/fallback.py`
- Test: `tests/test_portfolio_sleeves.py`

**Interfaces:**
- Consumes: `hft.trading.momentum.choose(dates, closes, month, top)`; Task 2 `Bars`;
  `hft.ml.fills.half_spread_bps`, `hft.ml.fills.SLIPPAGE_BPS`.
- Produces (`sleeve.py`):
  - `class Horizon(StrEnum): INTRADAY, OVERNIGHT, DAYS, WEEKS`
  - `@dataclass(frozen=True) Target(symbol: str, weight: float, expected_edge_bps: float)` weights within a sleeve sum to <= 1.
  - `@dataclass(frozen=True) SleeveView(bars: Bars, row: int)`: history up to and including `row` (the sleeve may read `bars.*[: row + 1]` only; `closes[row]` is the last known close, decisions execute at `opens[row + 1]`).
  - `class Sleeve(Protocol)`: `name: str`, `horizon: Horizon`, `hold: int` (sessions between rebalances), `def targets(self, view: SleeveView) -> list[Target]`.
  - `round_trip_cost_bps(half_spread_bps_estimate: float, price: float) -> float = 2 * (half_spread_bps(estimate, price) + SLIPPAGE_BPS)`
  - `edge_gate(targets: list[Target], prices: dict[str, float], half_spreads: dict[str, float], k: float = 2.0) -> list[Target]`
- Produces (`sleeves/momentum.py`): `MomentumSleeve(top: int = 10)`, `horizon=WEEKS`, `hold=21`, `expected_edge_bps` = `75.0` (the validation lead, constant, documented) ; targets equal-weight `1/top` on the first row of each month, else `[]` (hold).
- Produces (`sleeves/fallback.py`): `FallbackSleeve(names: int = 5, trend_window: int = 200, half_spreads: dict[str, float])`, `horizon=WEEKS`, `hold=21`; monthly: equal-weight universe index close above its `trend_window` SMA selects the `names` lowest-half-spread symbols with a valid close (NaN excluded), equal weight; otherwise `[]` meaning cash. Fewer than `trend_window` rows -> `[]`. `expected_edge_bps = 0.0` and the sleeve sets `exempt_from_edge_gate = True`.

- [ ] **Step 1: Failing tests**

```python
def test_edge_gate_drops_targets_below_k_times_cost(): ...  # half-spread 4 bp, price 100 -> rt cost 10 bp; edge 15 dropped at k=2, 25 kept
def test_round_trip_cost_applies_half_cent_floor(): ...  # price 2.0, estimate 0.5 bp -> floor 25 bp per side
def test_momentum_sleeve_targets_on_first_row_of_month_only(): ...
def test_momentum_sleeve_weights_sum_to_one(): ...
def test_fallback_picks_lowest_spread_names_when_trend_up(): ...
def test_fallback_returns_cash_when_trend_down(): ...
def test_fallback_returns_cash_with_short_history(): ...  # 150 rows, window 200
def test_fallback_skips_nan_symbols(): ...
```

- [ ] **Step 2: Run to fail, implement, run to pass**

Run: `.venv/bin/python -m pytest -q tests/test_portfolio_sleeves.py && .venv/bin/ruff check hft tests && .venv/bin/ruff format --check hft tests`

- [ ] **Step 3: Commit**

```bash
git add hft/portfolio tests/test_portfolio_sleeves.py
git commit -m "feat(portfolio): sleeve interface, edge gate, momentum and fallback sleeves"
```

---

### Task 6: Allocator

**Files:**
- Create: `hft/portfolio/allocator.py`
- Test: `tests/test_portfolio_allocator.py`

**Interfaces:**
- Consumes: `hft.ml.evaluate.deflated_sharpe(sharpe, trials, days)`, `hft.ml.rule_tests.block_interval`.
- Produces:
  - `@dataclass(frozen=True) AllocatorConfig(probation: float = 0.05, cap: float = 0.40, dsr_min: float = 0.9, pbo_max: float = 0.5, paper_sessions_min: int = 20, defund_window: int = 40, kelly_fraction: float = 0.5, trials_prior: int = 124)`
  - `@dataclass(frozen=True) SleeveEvidence(validation_daily: np.ndarray, paper_daily: np.ndarray, trials: int, pbo: float | None = None)` daily returns as fractions; `paper_daily` may be empty.
  - `@dataclass(frozen=True) Allocation(weights: dict[str, float], fallback: float, reasons: dict[str, str])` with `sum(weights.values()) + fallback == 1.0` (within 1e-9).
  - `allocate(evidence: dict[str, SleeveEvidence], config: AllocatorConfig = AllocatorConfig(), *, seed: int = 0) -> Allocation`
    Tiers per sleeve, reasons as strings: `"defunded"` (paper length >= defund_window and last `defund_window` paper mean < 0 and block-bootstrap lower bound < 0) -> 0; `"funded"` (DSR of validation >= dsr_min and (pbo is None or pbo < pbo_max), or paper length >= paper_sessions_min and paper sum > 0) -> Kelly weight; `"probation"` (validation mean > 0, otherwise) -> probation; `"unfunded"` (validation mean <= 0) -> 0. Kelly weight = `kelly_fraction * mean / var` of the concatenated validation+paper daily returns, clipped to `[0, cap]`; if funded weights plus probation exceed 1, scale funded weights down proportionally. Fallback = remainder.
  - `class AllocatorLog`: `__init__(path: Path)`, `append(session_id: str, allocation: Allocation, evidence_summary: dict) -> None` writing one JSON line.

- [ ] **Step 1: Failing tests**

```python
def test_no_sleeves_gives_all_fallback(): ...
def test_all_negative_sleeves_give_all_fallback_and_sum_to_one(): ...
def test_positive_but_weak_validation_gets_probation(): ...
def test_strong_validation_is_funded_and_capped_at_040(): ...
def test_twenty_positive_paper_sessions_fund_without_dsr(): ...
def test_short_paper_record_is_not_defunded(): ...  # 30 negative paper days, window 40 -> probation, not defunded
def test_negative_forty_paper_sessions_defund(): ...
def test_high_pbo_blocks_full_funding(): ...
def test_funded_weights_scale_down_when_over_one(): ...
def test_log_appends_json_lines(tmp_path): ...
```

- [ ] **Step 2: Run to fail, implement, run to pass, lint**

Run: `.venv/bin/python -m pytest -q tests/test_portfolio_allocator.py && .venv/bin/ruff check hft tests && .venv/bin/ruff format --check hft tests`

- [ ] **Step 3: Commit**

```bash
git add hft/portfolio/allocator.py tests/test_portfolio_allocator.py
git commit -m "feat(portfolio): evidence-based allocator with probation, funding and defunding tiers"
```

---

### Task 7: Nested walk-forward portfolio backtester

**Files:**
- Create: `hft/portfolio/backtest.py`
- Test: `tests/test_portfolio_backtest.py`

**Interfaces:**
- Consumes: Task 5 `Sleeve`, `SleeveView`, `Target`, `edge_gate`, `FallbackSleeve`; Task 6 `allocate`, `SleeveEvidence`, `AllocatorConfig`; Task 2 `Bars`, `load_bars`; `hft.ml.rule_tests.side_costs`, `annualized`; `hft.ml.evaluate.deflated_sharpe`.
- Produces:
  - `@dataclass(frozen=True) BacktestConfig(budget: float = 5000.0, k: float = 2.0, cost_multiple: float = 1.0, rebalance_every: int = 5, allocator: AllocatorConfig = AllocatorConfig(), first_allocation_rows: int = 252)`
  - `simulate(bars: Bars, sleeves: Sequence[Sleeve], fallback: FallbackSleeve, half_spreads: dict[str, float], config: BacktestConfig) -> BacktestResult`
    Daily loop from row `first_allocation_rows`: every `rebalance_every` rows the allocator is called with `SleeveEvidence(validation_daily = that sleeve's own realised daily returns so far in this simulation, paper_daily = empty, trials = config.allocator.trials_prior + len(sleeves))` (nested: the allocator sees only the past). Each sleeve's targets at row `r` execute at `opens[r + 1]` with cost `side_costs` per entry and exit; positions are held `hold` rows; fractional shares; portfolio daily return is the weight-blended sum. Fallback receives the remainder weight.
  - `@dataclass(frozen=True) BacktestResult(dates: np.ndarray, portfolio_daily: np.ndarray, sleeve_daily: dict[str, np.ndarray], fallback_daily: np.ndarray, holding_daily: np.ndarray, weights_by_date: list[tuple[str, dict[str, float], float]])`
  - `success_report(result: BacktestResult, *, years: tuple[int, int] = (2023, 2024), stress_year: int = 2022, trials: int) -> dict` with keys `total_pct`, `annualized_pct`, `months_positive`, `months_total` (rolling non-overlapping 21-session blocks within `years`), `stress_year_pct`, `sharpe`, `deflated_sharpe`, `max_drawdown_pct`, `holding_total_pct`, `fallback_total_pct`, `passed` (`months_positive >= 20 and stress_year_pct > 0 and deflated_sharpe > 0.5`); 3x is obtained by rerunning `simulate` with `cost_multiple=3.0` and the caller reports both.

- [ ] **Step 1: Failing tests**

```python
def test_simulate_refuses_bars_reaching_2025(): ...  # Bars with a 2025 date -> ValueError before loop
def test_simulate_single_always_sleeve_tracks_holding_minus_costs(): ...
def test_simulate_fallback_gets_remainder_weight(): ...
def test_simulate_edge_gate_blocks_low_edge_sleeve(): ...  # sleeve edge 1 bp -> zero trades
def test_allocator_only_sees_past_returns(): ...  # a sleeve that is great only in the final 20 rows gets no weight before them
def test_success_report_month_blocks_and_pass_rule(): ...
def test_nan_symbol_is_never_traded(): ...
```

- [ ] **Step 2: Run to fail, implement, run to pass, lint**

Run: `.venv/bin/python -m pytest -q tests/test_portfolio_backtest.py && .venv/bin/ruff check hft tests && .venv/bin/ruff format --check hft tests`

- [ ] **Step 3: Commit**

```bash
git add hft/portfolio/backtest.py tests/test_portfolio_backtest.py
git commit -m "feat(portfolio): nested walk-forward backtester and success report"
```

---

### Task 8: Portfolio backtest CLI, results doc, documentation

**Files:**
- Create: `scripts/portfolio_backtest.py`, `docs/portfolio-backtest-results.md`
- Test: `tests/test_portfolio_backtest_script.py`
- Modify: `README.md`, `docs/architecture.md`, `docs/project-history.md`

**Interfaces:**
- Consumes: Task 7 `simulate`, `success_report`, `BacktestConfig`; Task 5 sleeves; Task 2 `load_bars`; `hft.ml.universe.UNIVERSE`.
- Produces: CLI `python scripts/portfolio_backtest.py --root data/ml --split development [--holdout] --out docs/portfolio-backtest-results.md`.
  Without `--holdout` it runs 2016-2022 only and reports the 2022 stress fold and
  the 21-session month count over 2021-2022 (development dry run). With
  `--holdout` it loads 2016-2024 and reports the spec criteria over 2023-2024.
  The function `render(report_1x: dict, report_3x: dict, weights: list) -> str`
  writes the markdown: a percent-first summary table, the pass/fail line, the
  holding and fallback-alone references, and the last 12 allocation rows.

- [ ] **Step 1: Failing tests**

```python
def test_cli_default_split_never_loads_holdout(monkeypatch, tmp_path): ...  # patched load_bars records split
def test_render_leads_with_percent_and_pass_line(): ...
```

- [ ] **Step 2: Run to fail, implement, run to pass**

- [ ] **Step 3: Run the development dry run on real data**

Run: `.venv/bin/python scripts/portfolio_backtest.py --root data/ml --split development --out docs/portfolio-backtest-results.md`
Expected: completes under 5 minutes on one core; results doc written. Do NOT run
`--holdout` in this plan; it is spent once per frozen sleeve set in plan 2.

- [ ] **Step 4: Docs**

README: "Portfolio core" paragraph (sleeves, allocator, backtester, idea
harness) with commands. `docs/architecture.md`: a `hft/portfolio/` and
`hft/ideas/` entry each (3 lines). project-history: dated entry with the
development dry-run numbers and the decision "holdout run deferred to plan 2".

- [ ] **Step 5: Full verification and commit**

Run: `.venv/bin/python -m pytest -q tests/test_ideas_harness.py tests/test_try_idea_script.py tests/test_recovery_study_script.py tests/test_portfolio_sleeves.py tests/test_portfolio_allocator.py tests/test_portfolio_backtest.py tests/test_portfolio_backtest_script.py tests/test_trading_overnight.py && .venv/bin/ruff check hft tests scripts && .venv/bin/ruff format --check hft tests scripts`
Expected: all pass. Commit:
```bash
git add scripts/portfolio_backtest.py tests/test_portfolio_backtest_script.py docs/portfolio-backtest-results.md README.md docs/architecture.md docs/project-history.md
git commit -m "feat(portfolio): backtest CLI, development dry run and docs"
```

---

## Self-review notes

- Spec coverage: section 1 (survey is being written separately; ledger and
  `try_idea` are Tasks 2-3; recovery study is Task 4), sections 2, 4 and the
  development half of 8 are Tasks 5-8; sections 3, 5, 6, 7 and the RL and
  self-improvement loop are plans 2-4 by design; the momentum bug is Task 1.
- Names used across tasks: `Bars`, `IdeaSpec`, `IdeaResult`, `load_bars`,
  `run_idea`, `Sleeve`, `SleeveView`, `Target`, `edge_gate`, `FallbackSleeve`,
  `MomentumSleeve`, `AllocatorConfig`, `SleeveEvidence`, `Allocation`,
  `allocate`, `BacktestConfig`, `simulate`, `success_report` are consistent.
- Review Focus items 1-5 each have a named test in Tasks 2, 5, 6 or 7.
