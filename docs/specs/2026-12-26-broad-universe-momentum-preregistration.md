# Pre-registration: daily momentum sleeves on a broad universe (2026-12-26)

Owner delegated decisions on 2026-12-25; this is the agent's call, recorded before any run.

## Question

The standing lead of the idea ledger is 12-1 momentum on the 68-name ML universe
(`momentum lookback=126 skip=21 top=5 hold=21`: +167 bp/trade excess over equal-weight
holding, DSR 0.67 at ~292 trials, below the 0.9 funding gate). Its evidence is limited by a
small cross-section: five names out of 68, 7 development years. Does the same family keep a
positive excess over holding, with a higher deflated Sharpe, when the cross-section is the
current S&P 500 (493 names, `configs/sp500-2026-12-26.txt`)?

## What is fixed before the run

- **Data**: Alpaca daily bars (`1Day`, split/dividend adjusted) and `1DayRaw` for the 493
  names into `data/ml-broad/` (separate root; `data/ml` and its manifest untouched). The
  harness guards apply unchanged: development 2016-2022 only; holdout 2023-2024 and the
  test years are never read by `try_idea`/`idea_loop` for this spec.
- **Costs**: per side `max(half_spread_bp, half-cent floor on the traded price) + 1 bp`.
  Names in the ML universe keep their estimate; every other name gets a conservative default
  of **5 bp** half-spread (the ML universe's added mid-caps assume 3-5 bp; mega-caps trade at
  1-2 bp, so this overstates costs for most of the S&P 500). 3x stress as usual.
- **Universe membership is survivorship-biased** (today's constituents applied back to 2016,
  as in the 68-name universe). Holding shares the bias, so the EXCESS over equal-weight holding
  of the same 493 names is the statistic that matters; the absolute return is reported but
  carries no weight. Names without data in a year simply drop out of that year's cross-section.
- **Variants** (12, run once, seed 0):

  | family | lookback | skip | top | hold |
  | --- | --- | --- | --- | --- |
  | momentum | 126, 252 | 21 | 10, 25, 50 | 21 |
  | dual_momentum (SPY absolute filter) | 126, 252 | 21 | 10, 25, 50 | 21 |

  Top-N is scaled to the larger universe (5 of 68 is 7%; 25 of 493 is 5%; 10 and 50 bracket
  it). No other family or parameter is run under this pre-registration.
- **Trials**: deflated Sharpe counted at `ledger_trials() + 12` at the time of the run (the
  ledger counts every prior row, including the 300 of the sequence grid).
- **Ledger isolation**: broad runs are ledgered with a ` [broad:<file stem>]` marker in the
  idea name. They count toward the trial total (every row does), and they are excluded from
  the ML-universe proposer's seeds and from its dedupe set, so a broad result neither steers
  nor blocks proposals on the 68-name universe.
- **Pass rule** (the idea-ledger rule plus the excess test, unchanged): excess over
  equal-weight holding > 0 with the 98.75% block-bootstrap CI low above 0, positive at 3x
  costs, DSR > 0.5 to be listed as a pass; **DSR >= 0.9 and PBO < 0.5** (CSCV over the 12
  variants) to become an allocator candidate. A pass funds nothing by itself.
- **Controls**: equal-weight holding of the broad universe over the same holds; the 68-name
  result of the same parameters for comparison.

## What a result means

- Pass with DSR >= 0.9: write a sleeve spec for a broad-universe momentum sleeve (live
  `symbols` list from the same file; the paper runner already sizes any symbol list) and
  run the one-time holdout through the registry.
- Pass below 0.9 or fail: record it, close the "more breadth" lever for momentum, and leave
  the 68-name sleeve in probation as the paper evidence accrues.

## Cost and risk

$0 (free Alpaca daily data, local CPU). Download about 1000 requests under the rate limit.
Risk: a negative result on a known weak lever; the honest outcome either way.

## Correction recorded after the run (2026-12-27)

The variant table called `dual_momentum` an "SPY absolute filter". The implemented signal
(`hft/ideas/signals.py`) filters each name on its own lookback return being positive, not on
SPY; for the top 10-50 of 493 names that condition almost always holds, so the 12 rows pair up
as near-duplicates. The parameters, pass rule and trial count were not changed. Results:
[broad-universe momentum results](../broad-universe-momentum-results.md).
