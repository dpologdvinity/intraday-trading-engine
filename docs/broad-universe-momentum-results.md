# Broad-universe momentum: results (2026-12-27)

Pre-registration: [docs/specs/2026-12-26-broad-universe-momentum-preregistration.md](specs/2026-12-26-broad-universe-momentum-preregistration.md)
(committed before the run). The 12 rows are in the [idea ledger](research/idea-ledger.md)
(dated 2026-12-27, idea names ending ` [broad:sp500-2026-12-26]`).

## Question

The standing lead of the ledger is 12-1 momentum on the 68-name ML universe. Does the same
family keep a positive excess over equal-weight holding, with a higher deflated Sharpe ratio
(DSR), when the cross-section is the current S&P 500 (493 names) instead of 68?

## Data and costs

- `data/ml-broad`: Alpaca daily bars (`1Day`, adjusted; `1DayRaw` for traded prices) for the 493
  names in `configs/sp500-2026-12-26.txt`. Development years 2016-2022 only (the harness guards
  hold; holdout and test years were never read).
- Names with data in at least one session of the year: 2016 456, 2017 462, 2018 469, 2019 473,
  2020 482, 2021 486, 2022 488 (of 493). Names without data drop out of that year's cross-section.
- Costs per side: `max(half-spread, half-cent floor on the traded price) + 1 bp`; ML-universe names
  keep their estimate, all others get a default half-spread of 5 bp (conservative for most of the
  S&P 500). 3x stress as usual. Hold 21 sessions, seed 0.

## Results (12 variants, all from the ledger)

| variant | n | net bp/trade | 98.75% CI bp | 3x net bp | excess bp | Sharpe | DSR (trials) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| momentum 126/21 top 10 | 15930 | +339.9 | +145.5 to +550.9 | +318.0 | +198.4 | 1.30 | 0.64 (301) |
| momentum 126/21 top 25 | 39825 | +234.9 | +78.7 to +395.5 | +212.7 | +93.4 | 1.15 | 0.50 (302) |
| momentum 126/21 top 50 | 79650 | +185.3 | +47.4 to +324.1 | +162.9 | +43.9 | 1.04 | 0.39 (303) |
| momentum 252/21 top 10 | 14670 | +270.1 | +65.1 to +500.7 | +248.6 | +132.8 | 0.96 | 0.28 (304) |
| momentum 252/21 top 25 | 36675 | +210.4 | +42.7 to +386.2 | +188.4 | +73.0 | 0.96 | 0.28 (305) |
| momentum 252/21 top 50 | 73350 | +172.2 | +23.9 to +317.7 | +150.1 | +34.9 | 0.92 | 0.25 (306) |
| dual_momentum 126/21 top 10 | 15930 | +339.9 | +145.5 to +550.9 | +318.0 | +198.4 | 1.30 | 0.64 (307) |
| dual_momentum 126/21 top 25 | 39825 | +234.9 | +78.7 to +395.5 | +212.7 | +93.4 | 1.15 | 0.49 (308) |
| dual_momentum 126/21 top 50 | 79587 | +185.6 | +47.6 to +324.6 | +163.2 | +44.1 | 1.04 | 0.39 (309) |
| dual_momentum 252/21 top 10 | 14670 | +270.1 | +65.1 to +500.7 | +248.6 | +132.8 | 0.96 | 0.28 (310) |
| dual_momentum 252/21 top 25 | 36675 | +210.4 | +42.7 to +386.2 | +188.4 | +73.0 | 0.96 | 0.27 (311) |
| dual_momentum 252/21 top 50 | 73350 | +172.2 | +23.9 to +317.7 | +150.1 | +34.9 | 0.92 | 0.25 (312) |

All 12 pass the ledger rule (CI low above 0, positive at 3x) with positive excess over holding the
same 493 names. The excess column shrinks with breadth (top 10 to top 50) and the DSR falls with
it (0.64, 0.50, 0.39 at lookback 126; 0.25 to 0.28 at 252). The best variant is
`momentum 126/21 top 10 hold 21`: DSR 0.64.

## PBO

CSCV (`hft.ml.rl_train.pbo`, 16 blocks, 12,870 splits) over the 12 variants'
entry-day cohort net series: **PBO 0.234**, on the 1,467 days on which all 12 variants entered
(the 252-session lookbacks have no entries during the first year, so those days are dropped
rather than zero-filled; zero-filling gave 0.132 and was rejected as it flatters the short
lookbacks). Reproduce with `scripts/idea_pbo.py` (log in `tmp/idea-pbo.log`, not committed). The
pre-registered threshold (PBO < 0.5) is met, but the 12 variants are near-duplicates (each dual_momentum variant
duplicates its momentum twin), so the PBO is low mainly because the variants move together.

## Comparison with the 68-name universe

The same spec (126/21, top 5 of 68, about 7 percent of the universe) had +167 bp excess and DSR
0.67 at about 292 trials. The broad top 10 (2 percent of 493) has +198 bp excess and DSR 0.64 at
301 trials; the top 25 (5 percent) has DSR 0.50. Breadth did not raise the deflated Sharpe.

## Dual momentum is the same strategy here

The `dual_momentum` rows equal the `momentum` rows for the same parameters. The one real
difference is 126/21 top 50: six sessions in April 2020 (16th, 21st to 24th, 27th) held 29 to 47
names instead of 50 because fewer than 50 names had a positive 126-session return (79,587 vs
79,650 trades, +185.6 vs +185.3 bp). The other DSR gaps (0.50 vs 0.49, 0.28 vs 0.27) come only
from the larger trial count of the later rows. The pre-registration calls the filter an SPY
absolute filter, but `hft/ideas/signals.py::dual_momentum` filters each name on its own lookback
return being above zero, not on SPY; with 493 names and only the top 10 to 50 by lookback return
bought, those names are almost always positive, so the filter almost never binds. The registered
description was wrong about the implementation; the variants were run as implemented and no SPY
filter was tested.

## Disclosures

- Survivorship: today's constituents applied back to 2016; holding shares the bias, so excess is
  the statistic that matters, but the winners-in-hindsight effect can still favour momentum.
- 5 bp default half-spread for 425 non-universe names (overstated for mega-caps, possibly
  understated for the smallest).
- Development years 2016-2022 only; one bull-heavy sample. Holdout (2023-2024) and test years
  unopened. The excess CI is not in the ledger; only the net CI is.
- 12 trials are added to the DSR trial count (301 to 312).

## Verdict and decision

Fails the allocator gate (DSR 0.64 at best, needs 0.9; PBO 0.234 would have passed). More
breadth does not raise the deflated Sharpe, so the "more breadth" lever for momentum is closed.
The 68-name momentum sleeve stays in probation as paper evidence accrues. Nothing frozen; the
holdout is not spent.
