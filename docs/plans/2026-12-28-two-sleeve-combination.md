# Two-sleeve combination test: implementation plan (2026-12-28)

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development.

**Goal:** score the equal-weight and inverse-volatility blends of the momentum and accruals
sleeves against holding on the development years, exactly as pre-registered.

**Spec:** `docs/specs/2026-12-28-two-sleeve-combination-preregistration.md`

## Global constraints

Development bars only (`load_bars(..., "development")`); no network; tests synthetic; ruff
100 columns; docstrings; `summarize --record` once (controller).

### Task 1: `scripts/sleeve_combination.py` (run + summarize) with tests

**Files:** create `scripts/sleeve_combination.py`, `tests/test_sleeve_combination_script.py`.

**Interfaces consumed:** `hft.ideas.harness.load_bars`, `hft.ml.sleeve_search.universe_half_spreads`,
`hft.portfolio.backtest.simulate/BacktestConfig`, `hft.portfolio.sleeves.momentum.MomentumSleeve`,
`hft.portfolio.sleeves.accruals.AccrualsSleeve`, `hft.portfolio.sleeves.fallback.FallbackSleeve`,
`hft.portfolio.factors.FactorSource.from_json`, `hft.ml.evaluate.deflated_sharpe`,
`hft.ideas.harness.ledger_trials`, `hft.ml.wave2.write_json_atomic`.

**Produces:** `run` writes `artifacts/combo/series.npz` (dates, momentum, accruals, holding,
fallback, momentum_3x, accruals_3x, holding_3x) and `artifacts/combo/summary.json`;
`summarize [--record LEDGER]` prints the table and appends two ledger rows.

- [ ] Failing tests: `test_invvol_weights_use_only_past_rows`, `test_equal_blend_excess_and_sharpe`,
      `test_block_bootstrap_interval_contains_mean`, `test_summarize_record_appends_two_rows_once`.
- [ ] Implement; run tests; ruff; commit `feat(research): two-sleeve combination scorer`.

### Task 2 (controller): run, summarize, record once, results doc, history, README, PR.
