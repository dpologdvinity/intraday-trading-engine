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
- Monthly controls come from a second simulate on the same bars, so the comparison does not mix data
  or cost bases; they are compared on the aligned window (see Controls).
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

The monthly momentum control cannot trade until its first fill on 2017-02-02: the live 12-1 score
needs the M-13 month-end close, so the full-window control carried 125 zero sessions that understated
it (Sharpe 0.63 against 0.72 once aligned). The comparison therefore uses the aligned window
(1,489 sessions from 2017-02-02), where all series cover the same dates.

| Series (aligned, 1,489 sessions) | Excess bp/day | Sharpe | 3x bp/day |
| --- | ---: | ---: | ---: |
| Tranche momentum | +10.03 | 1.02 | +9.45 |
| Monthly momentum | +7.61 | 0.72 | n/a |
| Tranche accruals | +5.65 | 1.01 | +5.41 |
| Monthly accruals | +4.80 | 0.82 | n/a |
| Tranche equal blend | +7.84 | 1.16 | +7.43 |

The fallback sleeve control scored +2.47 bp/day, Sharpe 0.31 on the full window. Harness reference
Sharpes (momentum 1.30, accruals 1.37) are on the cohort basis and are not directly comparable with
daily-series Sharpes. The earlier monthly blend scored Sharpe 0.88 and DSR 0.21 over a shorter series
(1,489 sessions from 2017-02-02). The variant table above is unchanged (pre-registered window,
1,614 sessions).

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

Averaged from the series start, tranche momentum turns over 4.03% of sleeve capital per session and
tranche accruals 0.57%. These are target turnover figures. Traded notional is slightly higher because
held names are re-weighted to their target each session, unlike the harness's buy-and-hold cohorts.

## What this means

- On the aligned window, tranche momentum scores Sharpe 1.02 against 0.72 for the monthly control
  (+0.30), with 3x still positive (+9.45 bp/day). Tranche accruals scores 1.01 against 0.82 (+0.19).
- The equal blend reaches Sharpe 1.16 (3x +7.43 bp/day).
- No variant clears the 0.9 DSR gate, and PBO is not estimable.
- The pre-registered comparison confounds structure with signal: the tranche sleeve uses the
  harness 126/21 score, the monthly control the trading module's 12-1 month-end score.

### Post-hoc check (not pre-registered)

The final code reviewer ran a read-only 2x2 on the same development bars at 1x costs, aligned from
2017-02-02, crossing signal definition with structure. Monthly 12-1 (month-end M-13..M-2 closes, the
live sleeve's definition): Sharpe 0.72. Tranche 12-1: 0.78. Monthly 6-1 (the harness 126/21
lookback): 0.88. Tranche 6-1: 1.02. Entry-date diversification therefore adds +0.06 to +0.14 and the
signal definition adds +0.16 to +0.24. This was an unregistered look at development data only (never
holdout or test); nothing was recorded from it. It is reported so the reader can weigh the
pre-registered comparison correctly. The figures are the reviewer's and are not in `summary.json`.

## Decision

The pre-registered comparison confounded structure with signal. Structure alone adds +0.06 to +0.14,
below the spec's +0.2 bar, so the live momentum sleeve does not move to tranches and accruals stays
monthly. All three variants pass the ledger rule; none clears the 0.9 gate. The real portfolio run
starting 2026-12-29 begins on the monthly sleeves as scheduled. Nothing is frozen or deployed;
holdout and test years are unopened.

Follow-up, an owner decision item (not done): the live MomentumSleeve trades the 12-1 month-end
signal while the ledger's validated lead is momentum 126/21. Aligning the live sleeve to the ledger
definition needs its own pre-registration (a monthly 126/21 validation series for the allocator). A
tranche re-test with the signal held fixed would be the clean structural test.

## Disclosures

- Survivorship: current constituents are applied back to 2016. Statistics are excess over
  equal-weight holding of the same names.
- Names are re-weighted daily, and gated names enter late.
- Expired tranches: found in the final review, the sleeves now sell expired names when no tranche
  is live (zero-weight targets for one row). It was not triggered in the real run.
- Sleeve-row ledger layout as in the two-sleeve combination results.
- Intervals use the shared block bootstrap.
- `--record` was run once; never run it again. To reproduce, use the two commands above.
