# Daily-tranche sleeves (entry-date diversification): results

Evaluation of the [pre-registered tranche test](specs/2026-12-28-tranche-sleeves-preregistration.md).
The monthly sleeves realise daily Sharpes far below the harness's cohort-basis figures (momentum
1.30, accruals 1.37). Tranches spread each book over daily entry dates instead of one monthly
rebalance, which could recover part of that gap. The spec's prior, stated before any run: Sharpe
1.0 to 1.2, about 3x the risk of a single sleeve, and a gate pass unlikely.

```bash
.venv/bin/python scripts/tranche_sleeves.py run --symbols-file configs/sp500-2026-12-26.txt
.venv/bin/python scripts/tranche_sleeves.py summarize
```

Artifacts are in `artifacts/tranche/`. The holdout (2023-2024) and test years were not read.

## Method

- Tranche timing: the signal is computed at close r, entry is at r+1, exit at r+hold+1; one
  tranche starts every session, each at 1/hold of the sleeve.
- Three variants: tranche momentum (126/21, top 10, hold 21), tranche accruals (top 25, hold 63)
  and an equal blend of the two.
- Aligned monthly controls come from a second simulate on the same bars, so the comparison does not
  mix data or cost bases.
- Series 2016-08-04 to 2022-12-30: 1,614 sessions. Blends use the sleeve sub-portfolio series at
  full notional. Excess is net return minus the gross equal-weight holding return of the same
  names; intervals are 98.75% shared moving-block bootstrap intervals of the mean excess; DSR is at
  373 trials (the count recorded in `summary.json`).

## Results

| Variant | Days | Net bp/day | Interval (excess, bp/day) | 3x bp/day | Excess bp/day | Sharpe | DSR | Ledger rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| tranche-momentum-h21 | 1,614 | +16.65 | +2.47 to +18.11 | +9.29 | +9.86 | 1.02 | 0.35 | pass |
| tranche-accruals-h63 | 1,614 | +12.45 | +1.03 to +10.87 | +5.43 | +5.67 | 1.03 | 0.36 | pass |
| tranche-combo-equal | 1,614 | +14.55 | +2.98 to +13.32 | +7.36 | +7.76 | 1.17 | 0.50 | pass |

PBO is not estimable from three variants and is recorded as None; a missing PBO never funds.

## Controls (reported, not trials)

| Control | Excess bp/day | Sharpe |
| --- | ---: | ---: |
| Monthly momentum | +6.35 | 0.63 |
| Monthly accruals | +4.92 | 0.86 |
| Fallback sleeve | +2.47 | 0.31 |

Harness reference Sharpes (momentum 1.30, accruals 1.37) are on the cohort basis and are not
directly comparable with daily-series Sharpes. The earlier monthly blend scored Sharpe 0.88 and DSR
0.21 over a shorter series (1,489 sessions from 2017-02-02).

## Excess by year (bp per year)

| Year | Tranche momentum | Tranche accruals | Tranche combo | Monthly momentum | Monthly accruals |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2016 | +1,018 | +253 | +636 | -783 | +316 |
| 2017 | +1,681 | +38 | +859 | +92 | +102 |
| 2018 | +3,428 | +2,917 | +3,172 | +2,590 | +2,865 |
| 2019 | +735 | -15 | +360 | +1,046 | +68 |
| 2020 | +6,282 | +4,240 | +5,261 | +3,967 | +3,599 |
| 2021 | +1,212 | +1,999 | +1,605 | +726 | +2,040 |
| 2022 | +1,563 | -285 | +639 | +2,608 | -1,050 |

## Turnover

Tranche momentum turns over 3.70% of sleeve capital per session and tranche accruals 0.60%. These
are target turnover figures. Traded notional is slightly higher because held names are re-weighted
to their target each session (about 0.5% per day extra in a synthetic check), unlike the harness's
buy-and-hold cohorts.

## What this means

- Entry-date diversification lifts the momentum book's daily Sharpe by +0.39 (0.63 to 1.02) and
  the 3x figure stays positive (+9.29 bp/day). That meets the spec's rule of +0.2 with 3x above zero.
- Accruals improves by +0.17 (0.86 to 1.03), below the margin.
- The equal blend reaches Sharpe 1.17 and DSR 0.50, against 0.88 and 0.21 for the monthly blend.
- No variant clears the 0.9 DSR gate, and PBO is not estimable.
- Caveat: the tranche momentum signal is the harness's 126/21 daily lookback, while the monthly
  control uses month-end M-2/M-13 closes. Part of the lift may come from the signal definition
  rather than entry-date diversification alone. A clean control (a monthly sleeve on the 126/21
  definition) is the follow-up to run before any live switch.

## Decision

Per the spec, the momentum sleeve should move to daily tranches in a separate plan (runner tranche
mode and a fresh validation series for the allocator; the funding tiers are unchanged). Accruals
stays monthly. The real portfolio run starting 2026-12-29 begins on the monthly sleeve as
scheduled. Nothing is frozen or deployed; holdout and test years are unopened.

## Disclosures

- Survivorship: current constituents are applied back to 2016. Statistics are excess over
  equal-weight holding of the same names.
- Names are re-weighted daily, and gated names enter late.
- Sleeve-row ledger layout as in the two-sleeve combination results.
- Intervals use the shared block bootstrap.
- `--record` was run once; never run it again. To reproduce, use the two commands above.
