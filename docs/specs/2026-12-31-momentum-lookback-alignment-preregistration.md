# Momentum 126/21 alignment: pre-registration (2026-12-31)

Status: pre-registered before the 126/21 validation series was produced. Development
bars only (2016-2022); the reserved 2023-2024 years are never read.

## Why

The live `MomentumSleeve` (`hft/portfolio/sleeves/momentum.py`) picks the top 10 by the
12-1 month-end score of `hft.trading.momentum.choose` (close at the end of month M-2 over
the close at the end of month M-13). The research ledger's validated lead is momentum
126/21: the daily lookback `closes[r-21] / closes[r-147] - 1` at decision row r. A post-hoc
check (docs/tranche-sleeves-results.md) put the monthly backtested Sharpe at 0.72 (12-1)
against 0.88 (126/21) on development bars. This change adds the 126/21 definition as an
option of the sleeve and produces its validation series for the allocator. It changes
nothing live by itself: the 12-1 rule stays the default and every existing run keeps its
identity.

## Rule

- Decisions are monthly, on the month's first row (`SleeveView.is_month_start`), as today.
- Score at decision row r: `closes[r-21] / closes[r-147] - 1`, using closes through the
  decision row only (the order fills at the next open). A name with a missing or
  non-positive close in either position is not ranked. With fewer than `lookback + skip + 1`
  = 148 rows of history the sleeve holds (`[]`).
- Top 10 by score, equal weight 1/10, the same `MOMENTUM_EDGE_BPS` (67 bp) claim and the same
  edge gate (`k = 2`) as the 12-1 sleeve. The fallback sleeve and every cost are unchanged.
- This is the harness's `_lookback_return(closes, 126, 21)` ranking: the score at harness row
  r+1 equals the score here at decision row r.

## Validation method

- Plan-1 `hft.portfolio.backtest.simulate` on `data/ml-broad` (493 names,
  `configs/sp500-2026-12-26.txt`), development split via `hft.ideas.harness.load_bars`,
  fallback sleeve present, 1x costs, with `scripts/momentum_validation_series.py --lookback 126
  --skip 21`, the same procedure that produced `artifacts/portfolio/momentum-broad-oos`.
  The series starts at the sleeve's first non-zero row.
- A 3x-cost run of the same backtest gives the stress series.
- The script also saves the fallback-free equal-weight holding series (`oos-holding.npy`,
  the backtester's equal-weight universe open-to-open return) so that "excess over holding"
  is computable. The 12-1 control is re-run into
  `artifacts/portfolio/momentum-broad-oos-check/` (the live series is not overwritten) and
  must reproduce the existing 12-1 series (mean +14.24 bp/day, 1,489 rows,
  2017-02-02..2022-12-30).

## Comparison

Both series are reported over the same aligned window (the 12-1 series' rows,
2017-02-02..2022-12-30; the 126/21 series starts earlier or equal and is cut to this window).
Metrics: mean daily return, mean daily excess over holding, daily Sharpe (mean/std *
sqrt(252)) of the sleeve's returns, and the 3x-cost mean daily return.

## Decision rule

The live sleeve moves to 126/21 only if ALL hold on the aligned window:

1. the 126/21 mean daily excess over holding is higher than the 12-1 series';
2. the 126/21 daily Sharpe is higher than the 12-1 series';
3. the 126/21 3x-cost mean daily return is positive.

Otherwise the live sleeve stays 12-1 and the 126/21 option remains available but unused.
"Moves" means an owner-approved change to a new run name (`portfolio-broad-126`); this
document does not start a run.

## Scope statements

- This is a signal alignment with a ledger-validated rule (momentum 126/21), not a new trial:
  no ledger row is recorded and the trial count is unchanged.
- PBO stays `None` (probation): the allocator cannot fund the sleeve through the deflated
  Sharpe, exactly as for the 12-1 broad series.
- Development bars only; the evidence is development evidence on a survivorship-biased
  universe, not an untouched holdout.

## Result (2026-12-31)

Run exactly as pre-registered: `scripts/momentum_validation_series.py --root data/ml-broad
--symbols-file configs/sp500-2026-12-26.txt --lookback 126 --skip 21 --out
artifacts/portfolio/momentum-broad-126-oos` (1,593 rows 2016-09-02..2022-12-30; the first fill is
earlier than the 12-1 sleeve's because 148 rows of history suffice). The 12-1 control was re-run
into `artifacts/portfolio/momentum-broad-oos-check/` so both series come from the same data and
code: 1,489 rows 2017-02-02..2022-12-30, mean +14.235 bp/day, matching the live
`momentum-broad-oos` series' +14.235 bp/day (disclosure: 455 rows from 2020-12-03 on differ by up to
1.5 bp, from a later refresh of `data/ml-broad`; the means differ by 0.00006 bp and the control is
used for every comparison below).

Aligned window 2017-02-02..2022-12-30, 1,489 rows, holding = equal-weight universe open-to-open
(+6.63 bp/day):

| Series | Mean bp/day | Excess over holding bp/day | Daily Sharpe | 3x-cost mean bp/day | Total return |
| --- | --- | --- | --- | --- | --- |
| 12-1 (live sleeve) | +14.24 | +7.61 | 1.003 | +13.88 | +468% |
| 126/21 | +15.86 | +9.23 | 1.143 | +15.39 | +636% |

By year (mean bp/day, 12-1 vs 126/21): 2017 10.9 / 14.1, 2018 9.6 / 17.4, 2019 16.1 / 15.4, 2020
26.4 / 31.9, 2021 14.8 / 11.6, 2022 7.2 / 4.5. The 126/21 series wins in 3 of 6 years; its lead
comes from 2017, 2018 and 2020 and it is behind in 2021 and 2022. Over its full 1,593 rows it
has mean +16.37 bp/day, excess +9.64, Sharpe 1.194, 3x mean +15.89.

Verdict under the decision rule: (1) excess +9.23 > +7.61, yes; (2) Sharpe 1.143 > 1.003, yes;
(3) 3x-cost mean +15.39 > 0, yes. All three hold, so the rule says the live sleeve moves to
126/21. Limits: development evidence on one survivorship-biased universe, no PBO (probation), a
difference that is not independently significant (12-1 and 126/21 share most picks and the same
years), and weaker in 2021-2022. Moving is an owner-approved switch to the new run name
`portfolio-broad-126`; nothing live changed.
