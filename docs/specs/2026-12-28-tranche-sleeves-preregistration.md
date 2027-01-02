# Pre-registration: daily-tranche sleeves in the portfolio backtester (2026-12-28)

Owner delegated all research decisions (2026-12-25, reaffirmed 2026-12-28). Every choice below is
the agent's call, written and committed before any tranche series is computed.

## Why

The two-sleeve combination test (`docs/two-sleeve-combination-results.md`) exposed a structural
gap: the plan-1 backtester's monthly-rebalanced sleeves realise daily-series Sharpe ratios of
0.72 (momentum top 10) and 0.82 (low accruals top 25), while the idea harness records 1.30 and
1.37 for the same signals. The harness measures overlapping daily-entry cohorts: one cohort of
equal size enters every session and exits `hold` sessions later, so the book is spread over
`hold` entry dates. The monthly sleeve concentrates the whole book on one decision per month and
sits in cash until the next month start. Entry-date diversification is a known source of Sharpe
for monthly-rebalanced factor books (Jegadeesh-Titman overlapping portfolios); it is also
implementable live, because the runner already re-targets every session and trades only the
differences. This test asks whether the tranche structure closes the gap inside the backtester,
under its fills and costs, and whether the gate verdict changes. Prior, stated up front: the
tranche books should land between the monthly and the harness figures (daily Sharpe around
1.0-1.2); more trades mean more cost, so the 3x figure is the risk. Clearing the 0.9 gate
would be a surprise. The result settles whether the live sleeves should move to tranches.

## Data (development years only)

`data/ml-broad` SIP daily bars, symbols `configs/sp500-2026-12-26.txt`, loaded with
`hft.ideas.harness.load_bars(root, symbols, "development")`; `artifacts/fundamentals/fiscal-tables.json`
through `FactorSource.from_json`; the backtester's costs with `cost_multiple` 1 and 3 (5 bp
default half-spread outside the ML universe). Holdout 2023-2024 and the test years are never read.

## Tranche sleeves (plan-1 `Sleeve` protocol, `hft/portfolio/sleeves/tranche.py`)

- A tranche sleeve decides on EVERY row `r`. The tranche decided at `r` fills at `opens[r + 1]`
  (the harness's entry row `d = r + 1`) and is included in the targets of rows `r .. r + hold - 1`,
  so its names leave the target list at row `r + hold` and are sold at `opens[r + hold + 1] =
  opens[d + hold]`, exactly the harness exit. Each live tranche receives `1 / hold` of the
  sleeve's capital, each of its names `1 / (hold * top)`; the target list is the per-symbol sum
  over live tranches (a name in several tranches gets the sum). Weights never exceed 1 in total.
  The list is non-empty whenever a tranche is live, so the backtester's "`[]` on a month start
  means cash" rule is never triggered by these sleeves (and `[]` is returned only before the
  first tranche exists or when no tranche is live).
- `TrancheMomentumSleeve(top=10, lookback=126, skip=21, hold=21)`: score at row `r` =
  `closes[r - skip] / closes[r - skip - lookback] - 1`, identical to the harness's
  `_lookback_return` for entry row `d = r + 1`; a tranche is formed only when at least `top`
  names have a finite score, else that day has no tranche. `expected_edge_bps` is the monthly
  sleeve's `MOMENTUM_EDGE_BPS` (67); the edge gate applies to names not yet held, as for every
  non-exempt sleeve.
- `TrancheAccrualsSleeve(source, top=25, hold=63)`: the low-accruals percentile of the point-in-time
  factor matrix at row `r` (same `factor_percentile` call as the monthly sleeve), top 25 by
  percentile with the monthly sleeve's stable tie order; fewer than 5 ranked names means no
  tranche that day. `expected_edge_bps = EDGE_BPS` (121.2).
- Turnover is reported as the mean over rows of the sum of absolute target-weight changes
  (the sleeve's own target lists), in percent of sleeve capital per session.

## Variants (3 trials) and controls

Variants, each a daily series from one `simulate(bars, [tranche_momentum, tranche_accruals],
FallbackSleeve, spreads, BacktestConfig(cost_multiple=m))` call per `m` in {1, 3}, taken from
`sleeve_daily`: `tranche-momentum-h21`, `tranche-accruals-h63`, and `tranche-combo-equal` (the
0.5/0.5 daily blend of the two). Series start at the first row where both tranche sleeves have a
non-zero daily value (the combination test's rule) and end at the last development row.

Controls (reported, not trials): the monthly `MomentumSleeve(top=10)` and `AccrualsSleeve(top=25)`
daily series from a second `simulate` call on the same bars and rows (so the comparison is
aligned), the fallback, the per-variant turnover, and the harness cohort Sharpe ratios quoted
from the ledger (1.30, 1.37).

## Statistics and pass rule

As in the two-sleeve combination spec: excess `e_t = series_t - holding_t`; Sharpe
`mean / std * sqrt(252)`; moving-block bootstrap of the mean excess with block 21 at 98.75%
(`hft.ml.rule_tests.block_interval`, 10,000 resamples, seed 0); 3x = mean excess from the
`cost_multiple = 3` run; deflated Sharpe `hft.ml.evaluate.deflated_sharpe(sharpe, trials, days)`
with `trials = ledger_trials() + 3`. PBO is not estimable from three variants and is recorded as
None. Pass (ledger listing): CI low > 0 and 3x > 0. Candidate: DSR >= 0.9. Ledger rows: sleeve-row
layout (per-day units), idea cell `tranche <id> <name>`, signal `sleeve`, marker
` [broad:sp500-2026-12-26]`; `--record` exactly once. Per-year excess is reported for variants
and controls.

## What a result means

- Tranche Sharpe materially above the monthly sleeve's (at least +0.2) with 3x > 0: a structural
  finding; the live sleeves should move to tranches (a separate plan: tranche mode in the runner,
  fresh validation series for the allocator, no change to the funding tiers). Gate unchanged
  unless DSR >= 0.9, in which case the holdout registry is the next step.
- No material improvement or 3x <= 0: the tranche structure is closed; costs or the backtester's
  fills absorb the diversification benefit; the live sleeves stay monthly.

## Compute and cost

$0; two backtests of 493 names over seven years plus the control run (minutes). Artifacts
`artifacts/tranche/`; results `docs/tranche-sleeves-results.md`; history entry; ledger rows.
Nothing frozen or deployed by this spec.
