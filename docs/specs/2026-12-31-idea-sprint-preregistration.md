# Pre-registration: idea sprint across untested signal families (2026-12-31)

Owner instruction (2026-12-31): "throw everything at the wall and see what sticks; try everything."
Owner delegated all research decisions. Every rule below is fixed before any return is computed;
every (rule, parameters) pair is one ledger trial, so the deflated Sharpe gate automatically pays
for the breadth. Data: `data/ml-broad` (493 names, `configs/sp500-2026-12-26.txt`), development
years 2016-2022 only; holdout 2023-2024 and the test years are never read. Costs, statistics,
pass rule and allocator gate exactly as the idea harness and `hft/ml/wave2.py` define them
(entry-day cohorts, Sharpe x sqrt(252/hold), block bootstrap 98.75%, 3x costs, DSR at
`ledger_trials() + N`, CSCV PBO per family). Ledger rows: idea cell `<family> <id> <name>`,
signal `sleeve` for non-harness rules, marker ` [broad:sp500-2026-12-26]`; `--record` once per family.

## Family A: cross-sectional price and volume rules (idea harness signals, 17 trials)

Scores use rows strictly before the entry row d (closes through d-1, as `_lookback_return`).
Equal weight within a cohort; top names by score; holds as listed.

| Signal | Score at entry row d | Variants |
| --- | --- | --- |
| `high52` | close[d-1] / max(high[d-252..d-1]) (George-Hwang 52-week high) | top {10, 25} x hold {21, 63} = 4 |
| `intermediate_momentum` | close[d-127] / close[d-253] - 1 (months 7-12, Novy-Marx) | top {10, 25} x hold {21, 63} = 4 |
| `residual_momentum` | regress daily returns on the equal-weight universe return over rows d-274..d-22 (252 rows); score = sum of residuals over d-147..d-22 divided by their std (Blitz-Huij-Martens) | top {10, 25}, hold 21 = 2 |
| `seasonality` | mean of the name's return in the same calendar month over the prior 3 years (Heston-Sadka); needs 3 observations | top {10, 25}, hold 21 = 2 |
| `low_max` | smallest maximum daily return over d-21..d-1 (Bali-Cakici-Whitelaw lottery aversion, long side) | top {25, 50}, hold 21 = 2 |
| `high_volume` | volume[d-5..d-1] mean / volume[d-63..d-1] mean, largest (Gervais-Kaniel-Mingelgrin high-volume premium) | top {10, 25}, hold 21 = 2 |
| `illiquidity` | lowest 63-row mean dollar volume (size/illiquidity premium) | top 25, hold 63 = 1 |

Controls: equal-weight holding (the benchmark); momentum 126/21 top 10 hold 21 on the same bars
(the ledger lead). PBO over the 17 variants on the per-session basis.

## Family B: filing-event rules from the EDGAR caches on disk (5 trials)

Events from `data/earnings/edgar-8k-broad.parquet` (8-K Item 2.02 with 10-Q/10-K rows) and a new
`data/earnings/edgar-8k-items-broad.parquet` (all 8-K filings with their item codes, same fetcher,
`forms=("8-K",)`, items recorded when the submissions API provides them). Day 0 and day 1 exactly
as the earnings test (first session whose close is strictly after acceptance; entry = next open).

| Rule | Definition | Variants |
| --- | --- | --- |
| `eap` (earnings announcement premium) | predicted announcement session = the session nearest to (acceptance of the same fiscal quarter's Item 2.02 one year earlier + 364 days); buy at the open w sessions before it, hold h | (w, h) in {(5, 10), (2, 5)} = 2 |
| `filing_lag` | 10-Q filers with acceptance within 30 days of the quarter end (early filers), entry day 1, hold 21 | 1 |
| `item_8_01` | 8-K with Item 8.01 (other events) or 7.01, entry day 1, hold 21 | 1 |
| `repurchase` | the `item_8_01` subset whose primary document text contains "repurchase" or "buyback" (documents fetched at 5 req/s, capped at the first 3,000 candidates by acceptance order if more exist; the cap is disclosed) | 1 |

Controls: every 8-K regardless of item, day 1, hold 21; the no-surprise control of the earnings test.
Counts (events per year, coverage) are recorded before any return.

## Family C: long/short versions of the two ledger-passing signals (research only, 4 trials)

The owner's constraints say long-only; this family is RESEARCH ONLY under the owner's "try
everything" and changes nothing live. Market-neutral cohort return = equal-weight long leg minus
equal-weight short leg, costs charged on both legs, borrow cost 0 (disclosed), benchmark 0
(absolute return; the excess-over-holding rule does not apply; pass = CI low > 0 and 3x > 0).

| Rule | Long | Short | Hold | Trials |
| --- | --- | --- | --- | --- |
| `ls_momentum` | top 10 by momentum 126/21 | bottom 10 | 21 | 1 |
| `ls_momentum` | top 25 | bottom 25 | 21 | 1 |
| `ls_accruals` | lowest-accruals 25 | highest-accruals 25 | 63 | 1 |
| `ls_composite` | top 25 by mean(momentum pct, low-accruals pct) | bottom 25 | 21 | 1 |

## Operational changes considered alongside (not trials)

Paper sleeves at the allocator cap instead of 5% probation, the live momentum signal aligned to
126/21, and a second portfolio run on account 2 after the standalone momentum bot's January
rebalance are product decisions recorded in the owner steps file, not research trials.

## What a result means

Any variant with DSR >= 0.9 and family PBO < 0.5 is a holdout candidate through the one-time
registry. Passes below the gate join the candidate list for forward paper evidence. Fails close
their family. Results: `docs/idea-sprint-results.md`, history entry, ledger rows.
