# Daily-tranche sleeves: implementation plan (2026-12-28)

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development.

**Goal:** tranche versions of the momentum and accruals sleeves for the plan-1 backtester, and a
scorer that compares them with the monthly sleeves exactly as pre-registered.

**Spec:** `docs/specs/2026-12-28-tranche-sleeves-preregistration.md`

## Global constraints

Development bars only; no network; synthetic tests; ruff 100 columns; docstrings; the
backtester (`hft/portfolio/backtest.py`) is NOT modified; `summarize --record` once (controller).

### Task 1: `hft/portfolio/sleeves/tranche.py` + tests

**Files:** create `hft/portfolio/sleeves/tranche.py`, `tests/test_portfolio_tranche_sleeves.py`.

**Produces:** `TrancheMomentumSleeve(top=10, lookback=126, skip=21, hold=21)`,
`TrancheAccrualsSleeve(source, top=25, hold=63, edge_bps=EDGE_BPS)`; both expose `name`
("tranche_momentum" / "tranche_accruals"), `horizon = Horizon.WEEKS`, `hold`,
`expected_edge_bps`, `targets(view) -> list[Target]`, and `turnover: list[float]` (sum of
absolute target-weight changes per decision row).

Tests (failing first): `test_tranche_enters_next_open_and_exits_after_hold_sessions` (a name
picked only at row r appears in targets for rows r..r+hold-1 and not r+hold), `test_weights_sum_to_live_tranches_over_hold`
(k live tranches -> total weight k/hold; a name in two tranches gets the sum),
`test_momentum_score_matches_harness_lookback_return` (equal to `hft.ideas.signals._lookback_return`
shifted by one row), `test_no_tranche_without_enough_scored_names`, `test_accruals_ranking_matches_monthly_sleeve_on_month_start`,
`test_turnover_recorded`. Commit `feat(portfolio): daily-tranche momentum and accruals sleeves`.

### Task 2: scorer `scripts/tranche_sleeves.py` (run, summarize) + shared series statistics

**Files:** create `hft/portfolio/series_stats.py` (move `equal_blend`, `invvol_blend`, the
excess/Sharpe/bootstrap/DSR helpers out of `scripts/sleeve_combination.py`; that script imports
them; its tests move or import accordingly), create `scripts/tranche_sleeves.py`,
`tests/test_tranche_sleeves_script.py`.

`run --root --symbols-file --fiscal-tables --half-spread-default --out artifacts/tranche`:
simulate (1x, 3x) with both tranche sleeves + fallback; control simulate (1x) with the monthly
sleeves; `series.npz`, `summary.json` (variants keyed by 12-hex id of the sorted config
`{"method":"tranche","sleeve":"momentum"|"accruals"|"combo-equal","hold":21|63|null,"top":...,"universe":"broad"}`,
controls, turnover, per-year excess, trials = ledger_trials(LEDGER)+3, pbo None).
`summarize [--record]`: table + controls; rows via `wave2.ledger_row("tranche", ...)` with
`tranche` added to `SLEEVE_METHODS`; idempotent. Tests: summary from synthetic series, record
idempotence, control alignment (same first row). Commit `feat(research): tranche sleeve scorer`.

### Task 3 (controller): run, summarize, record once, results doc, history, README, PR.
