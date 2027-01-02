# Two-sleeve combination (momentum + low accruals): results

Evaluation of the [pre-registered combination](specs/2026-12-28-two-sleeve-combination-preregistration.md)
of the two sleeves that pass the ledger rule but miss the 0.9 deflated-Sharpe gate: broad-universe
momentum (126/21, top 10; DSR 0.64, see [broad-universe momentum results](broad-universe-momentum-results.md))
and low accruals (hold 63, DSR 0.73, see [fundamentals factors results](fundamentals-factors-results.md)).

The argument for combining is a Sharpe argument: two sleeves with Sharpe S and excess correlation
rho blend to roughly `S * sqrt(2 / (1 + rho))`, so a moderate correlation could lift both over the
gate. The spec stated its prior before any run: DSR near 0.8, and the combination was expected to
fail.

```bash
.venv/bin/python scripts/sleeve_combination.py run --symbols-file configs/sp500-2026-12-26.txt
.venv/bin/python scripts/sleeve_combination.py summarize
```

Artifacts are in `artifacts/combo/`. The holdout (2023-2024) and test years were not read.

## Method

- One plan-1 backtest per cost multiple (1x and 3x) runs both sleeves plus the fallback sleeve.
- The series starts 2017-02-02, when both sleeves had filled, and ends 2022-12-30: 1,489 sessions.
- Two blends are computed from the sleeve sub-portfolio series at full notional: equal weight, and
  inverse volatility over a 126-session window. These are not the allocator's probation weights;
  this is disclosed below.
- Excess is net return minus the gross equal-weight holding return of the same names. Intervals are
  98.75% shared moving-block bootstrap intervals of the mean excess. DSR is at 370 trials.

## Results

| Variant | Days | Net bp/day | Interval (excess, bp/day) | 3x bp/day | Excess bp/day | Sharpe | DSR | Ledger rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| combo-equal | 1,489 | +12.83 | +0.27 to +12.40 | +5.96 | +6.20 | 0.88 | 0.21 | pass |
| combo-invvol | 1,489 | +12.78 | +0.51 to +12.17 | +5.93 | +6.15 | 0.92 | 0.23 | pass |

PBO is not estimable from two variants and is recorded as None; under the allocator's rules a
missing PBO never funds.

## Controls (reported, not trials)

Same series, same costs, each sleeve alone.

| Control | Excess bp/day | Sharpe |
| --- | ---: | ---: |
| Momentum alone | +7.61 | 0.72 |
| Accruals alone | +4.80 | 0.82 |
| Fallback sleeve | +2.40 | 0.29 |

Correlation of the momentum and accruals excess series: +0.437.

## Per-year excess (bp per year)

| Series | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| combo-equal | +4 | +2,727 | +557 | +3,783 | +1,383 | +779 |
| combo-invvol | -11 | +2,767 | +355 | +3,829 | +1,548 | +669 |
| Momentum alone | +389 | +2,590 | +1,046 | +3,967 | +726 | +2,608 |
| Accruals alone | -380 | +2,865 | +68 | +3,599 | +2,040 | -1,050 |
| Fallback | +1,288 | +2,458 | -129 | +35 | +275 | -353 |

## What this means

Both blends pass the ledger rule: the interval low is above zero, 3x net is above zero and excess is
above zero. The equal blend has positive excess in every year (2017 is about zero at +4 bp); the
inverse-volatility blend is slightly negative in 2017. But the daily-series Sharpe of about 0.9
gives a DSR of about 0.2 at 370 trials, nowhere near 0.9.

The correlation of 0.44 limits the diversification. The theoretical equal-weight Sharpe is about
0.77 * sqrt(2 / 1.437) = 0.91, where 0.77 is the mean of the two sleeve Sharpes, which matches the
measured 0.88 to 0.92. Accruals alone fails in 2017 and 2022 and momentum alone is strongest in
2022, so the blend smooths years but does not lift the Sharpe far enough.

The backtested sleeves' daily-series Sharpes (0.72 momentum, 0.82 accruals) are far below the
Sharpes recorded in the ledger (1.30 and 1.37). The two are different measurements. The research
harness scores overlapping daily-entry cohorts, while the plan-1 backtester trades monthly with
cash drag and realised daily volatility. The prior of DSR 0.8 assumed the ledger basis, so it was
too optimistic for the live backtester.

## Decision

No combined-funding proposal. The combination lever is closed. Nothing is frozen or deployed, and
the holdout and test years are unopened. Forward paper evidence from the shadow and probation runs
remains the only route to funding.

## Disclosures

- Survivorship: current constituents are applied back to 2016. All statistics are excess over the
  equal-weight gross holding of the same names.
- The ledger rows use the sleeve-row layout, per the dated amendment to the spec.
- Intervals use a shared block bootstrap across the variants.
- `--record` ran once; never run it again.
- Blends use full-notional sleeve series, not the allocator's probation weights. The plan-1
  backtester's fill and cost semantics apply (half-spread, half-cent floor, per-side fee).
- Reproduce with the commands at the top of this document (never with `--record`).
