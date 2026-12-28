# Pre-registration: two-sleeve combination on the broad universe (2026-12-28)

Owner delegated all research decisions (2026-12-25, reaffirmed 2026-12-28: "keep making
progress"). Every choice below is the agent's call, written and committed before any combined
series is computed.

## Why

Two sleeves pass the ledger rule but not the funding gate: momentum 126/21 top 10 on the broad
universe (DSR 0.64, `docs/broad-universe-momentum-results.md`) and low accruals top 25 (DSR 0.73,
`docs/fundamentals-factors-results.md`). The gate (deflated Sharpe >= 0.9 at ~370 trials) needs
an out-of-sample Sharpe near 1.5 over the seven development years; a single long-only anomaly
carries 1.0-1.4. Two sleeves with weakly correlated excess returns combine to a higher Sharpe
(equal weight: `S * sqrt(2 / (1 + rho))`). This test asks whether the system's two probation
sleeves, run exactly as the plan-1 backtester trades them, beat holding together with enough
margin to clear the gate. Prior, stated up front: both are long-only equity books in the same
years, so the excess correlation is probably 0.3-0.6 and the combination lands near DSR 0.8.
A clean failure is the expected result; the test costs an hour and settles whether a
combined-funding rule is worth proposing.

## Data (development years only)

- `data/ml-broad` SIP daily bars, symbols `configs/sp500-2026-12-26.txt`, loaded with
  `hft.ideas.harness.load_bars(root, symbols, "development")` (refuses reserved sessions; the
  backtester refuses 2025+ dates a second time). Holdout 2023-2024 and the test years are never
  read.
- Fundamentals: `artifacts/fundamentals/fiscal-tables.json` through `FactorSource.from_json`
  (point in time as in the fundamentals pre-registration).
- Costs: the backtester's per-row costs (half-spread with the half-cent floor on the traded
  price plus slippage; 5 bp default half-spread outside the ML universe); `cost_multiple` 1
  and 3.

## Method

One `hft.portfolio.backtest.simulate(bars, [MomentumSleeve(top=10), AccrualsSleeve(source,
top=25, edge_bps=121.2)], FallbackSleeve(half_spreads), half_spreads, BacktestConfig(
cost_multiple=m))` per cost multiple m in {1, 3}. From the result: `sleeve_daily["momentum"]`,
`sleeve_daily["accruals"]` (each sleeve's own sub-portfolio, worth 1.0 at row 0, open-to-open
daily returns including its fills' costs) and `holding_daily` (equal-weight gross holding of
the universe). The allocator's blend is NOT used: the combinations below are computed from the
two sleeve series directly, so the result is the combination at full notional, not what the
probation-weighted runner would have earned (disclosed). Series start at the first row at
which BOTH sleeves have made a fill (first non-zero daily value), and end at the last
development row.

Variants (2 trials):

1. `combo-equal`: 0.5 / 0.5 blend rebalanced daily (`0.5 * m_t + 0.5 * a_t`).
2. `combo-invvol`: weights proportional to the inverse of each sleeve's trailing 126-row
   standard deviation of daily returns ending at row t - 1 (nothing later), re-set on the
   first row of each calendar month and held until the next; equal weight until 126 rows of
   both series exist. Weights sum to 1 (no leverage, no cash).

Controls (reported, not trials): each sleeve alone from the same run; the fallback sleeve;
the Pearson correlation of the two sleeves' daily excess series; the equal-weight blend's
per-year excess.

## Statistics and pass rule

Excess series `e_t = combo_t - holding_t`. Sharpe = `mean(e) / std(e) * sqrt(252)`; moving-block
bootstrap of `mean(e)` with block 21 at the 98.75% level (10,000 resamples, seed 0); 3x =
`mean(e)` from the m = 3 run; deflated Sharpe `hft.ml.evaluate.deflated_sharpe(sharpe,
trials, days)` with `trials = ledger_trials() + 2` and `days = len(e)`. PBO is not estimable
from two variants and is recorded as None; under the allocator's rules a missing PBO never
funds, so even a candidate here changes nothing without a new, pre-registered funding rule.
Pass (ledger listing): CI low > 0 and 3x mean > 0 (excess > 0 is implied). Candidate: DSR >=
0.9; the consequence is a proposal to the owner for a combined-funding contract and, only
after that, the one-time holdout through the registry. Ledger rows: rule-row layout, idea cell
`combo <id> <name>`, signal `sleeve`, marker ` [broad:sp500-2026-12-26]`; `--record` runs
exactly once. Per-year excess in bp per year (sum of daily excess) is reported for both
variants and both controls.

## Compute and cost

$0; two backtests over 493 names and seven years (minutes on CPU). Artifacts
`artifacts/combo/` (git-ignored); results `docs/two-sleeve-combination-results.md`; history
entry; ledger rows. Nothing frozen or deployed by this spec.

## Amendment (2026-12-28, before any run)

Ledger rows use the sleeve-row layout (per-day units: mean net in bp/day, a "98.75%/day: a .. b
bp" interval, 3x and excess in bp/day), not the rule-row layout: the variants are daily return
series, not entry cohorts, and per-trade units would mislabel them. `combo` is registered in
`hft.ml.wave2.SLEEVE_METHODS` for that purpose. The bootstrap interval is computed by the shared
`hft.ml.rule_tests.block_interval` (block 21, 98.75%, 10,000 resamples, seed 0) so the numbers
match every other ledger row's convention. Parameters, variants, pass rule and trial count are
unchanged.
