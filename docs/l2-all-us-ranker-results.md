# Family L2: rankers on the all-US panel (results)

Pre-registration: [docs/specs/2027-01-02-l2-all-us-ranker-preregistration.md](specs/2027-01-02-l2-all-us-ranker-preregistration.md).
Plan: [docs/plans/2027-01-02-l2-all-us-ranker.md](plans/2027-01-02-l2-all-us-ranker.md). Issue #105.
Code: `hft/ml/l2_all_us.py`, `scripts/l2_all_us.py`, tests `tests/test_l2_all_us.py`.
Artifacts: `artifacts/l2-all-us/` (git-ignored).

**Verdict: all 12 trials fail.** No book beats its tier's equal-weight holding by a
margin the interval can separate from zero. The best ledger DSR is 0.04 at 446 trials, and
the PBO over the 8 model trials is 0.78. The rank-IC gate (year-block t >= 3) passes for four
models: LightGBM tier A h21 (t 3.43), and in tier B LightGBM h63 (3.62), ridge h21 (3.10) and
LightGBM h21 (4.59). Their books still fail. Most of the IC spread sits in the bottom
deciles, the names the models expect to lose, which a long-only book does not hold.

The trials follow the spec's two amendments. Amendment 1 makes the causal universe the
trial (no delisting-date exclusion at decision time) and adopts the daily-marked book.
Amendment 2 lowers the tier-B floor to $1 million. In code and tables, the universe labels
are:

| Label | Definition |
| --- | --- |
| `causal` | tier A, the trial universe |
| `amend1-causal` | tier B, the trial universe; the name predates the spec numbering, and the floor is spec Amendment 2 |
| `literal` and `amend1` | the look-ahead controls, which keep the pre-registered delisting rule |

*Timing.* The coverage sections below were committed before any return was computed
(commit 16c552c). The first run (08:10 ET) treated the look-ahead universes as the trials.
The controller's rulings arrived after it, so the amendments reclassify pre-declared
controls, and those results had been seen. The final run (10:20 ET) retrained the models
on the causal trial panels.

## Data and universe

- Panel: `data/us-all`, 8,249 files. 695 names flagged `ticker_reuse_suspected` and 770
  flagged `type_unknown` are excluded (61 carry both flags; each is counted once, under the
  first). 6,784 names are kept and 6,782 have bars. The calendar has 3,524 sessions,
  2009-01-02..2022-12-30. Nothing later is read.
- Each series is cut at its last real trade (`last_volume_date`; 1,831 names end before
  2022-12-30) and at `delisted_date` when that comes earlier (228 names). Zero-volume bars
  count as missing.
- **Short interest is dropped.** The earliest settlement date in FINRA's
  `consolidatedShortInterest` dataset is 2017-12-29. No record settles before 2017-01-01,
  and the 15,495 records before 2018-01-01 and AAPL's series both start on 2017-12-29. That does not reach 2015, so the two short-interest features are
  dropped, as the pre-registration requires. The short-interest-dropped control is
  therefore identical to the trials and is not run.
- **Fundamentals.** FSDS 10-K fiscal tables for 12,556 CIKs (`hft.ml.fsds`), plus equity
  and share counts from a second pass over the same zips (`scripts/l2_all_us.py fsds-extra`).
  6,716 of the 6,782 names have a CIK in `universe.json` and 5,760 have a fiscal table. 253
  CIKs serve more than one ticker (share classes or reuse). XBRL reached small filers only
  in 2011, so early fundamentals are thin (tables below).

## Tiers, and why tier B needed an amendment

Tier sizes per session. *literal* is the pre-registered universe. *causal* drops the
delisting-window rule, which reads the future delisting date (spec Amendment 1: the trial
universe for tier A). *amend1* lowers the tier-B floor to a $1 million median dollar volume
and leaves tier A unchanged (spec Amendment 2). *amend1-causal* combines both and is the
trial universe for tier B. Panel rows are every fifth session plus each month's first
session. These tables come from the first build. The final build changed only the
`idio_vol_63` tier index, which now uses the trial tiers.

| Year | literal-A names/session (min-max), panel rows | literal-B names/session (min-max), panel rows | causal-A names/session (min-max), panel rows | causal-B names/session (min-max), panel rows | amend1-B names/session (min-max), panel rows | amend1-causal-B names/session (min-max), panel rows |
| --- | --- | --- | --- | --- | --- | --- |
| 2010 | 1,228 (1,169-1,294), 73,728 | 0 (0-0), 0 | 1,231 (1,172-1,298), 73,894 | 0 (0-0), 0 | 598 (569-626), 35,871 | 600 (572-627), 35,938 |
| 2011 | 1,347 (1,253-1,398), 83,410 | 0 (0-0), 0 | 1,350 (1,256-1,401), 83,579 | 0 (0-0), 0 | 595 (541-645), 36,982 | 596 (542-646), 37,039 |
| 2012 | 1,341 (1,298-1,386), 79,169 | 0 (0-0), 0 | 1,344 (1,300-1,387), 79,303 | 0 (0-0), 0 | 605 (578-635), 35,698 | 606 (578-637), 35,757 |
| 2013 | 1,489 (1,340-1,616), 89,267 | 0 (0-0), 0 | 1,492 (1,344-1,616), 89,415 | 0 (0-0), 0 | 617 (556-675), 37,023 | 620 (557-679), 37,164 |
| 2014 | 1,704 (1,621-1,758), 102,146 | 0 (0-0), 0 | 1,712 (1,621-1,764), 102,607 | 0 (0-0), 0 | 680 (645-715), 40,729 | 682 (646-717), 40,863 |
| 2015 | 1,779 (1,725-1,829), 104,963 | 0 (0-0), 0 | 1,788 (1,734-1,836), 105,520 | 0 (0-0), 0 | 673 (638-698), 39,659 | 676 (644-703), 39,844 |
| 2016 | 1,772 (1,743-1,827), 106,288 | 0 (0-0), 0 | 1,785 (1,756-1,849), 107,094 | 0 (0-0), 0 | 689 (656-719), 41,275 | 695 (658-727), 41,650 |
| 2017 | 1,851 (1,812-1,887), 110,954 | 0 (0-0), 0 | 1,872 (1,830-1,911), 112,225 | 0 (0-0), 0 | 694 (673-714), 41,644 | 705 (683-736), 42,328 |
| 2018 | 1,931 (1,879-1,965), 115,847 | 0 (0-0), 0 | 1,957 (1,899-1,986), 117,396 | 0 (0-0), 0 | 659 (602-711), 39,495 | 670 (610-723), 40,164 |
| 2019 | 1,895 (1,876-1,916), 113,701 | 0 (0-0), 0 | 1,913 (1,891-1,937), 114,760 | 0 (0-0), 0 | 633 (611-662), 37,956 | 641 (620-665), 38,435 |
| 2020 | 1,964 (1,907-2,000), 119,811 | 2 (0-65), 155 | 1,977 (1,924-2,000), 120,557 | 4 (0-81), 262 | 645 (542-777), 39,360 | 652 (544-804), 39,803 |
| 2021 | 2,000 (2,000-2,000), 118,000 | 281 (62-392), 16,619 | 2,000 (2,000-2,000), 118,000 | 302 (78-422), 17,882 | 1,086 (780-1,196), 64,147 | 1,119 (805-1,232), 66,091 |
| 2022 | 2,000 (2,000-2,000), 118,000 | 170 (57-292), 10,126 | 2,000 (2,000-2,000), 118,000 | 191 (76-317), 11,375 | 835 (631-1,100), 49,524 | 864 (661-1,132), 51,229 |

**Finding before any return: tier B is empty as pre-registered.** Only 1,377 (2012-06-01)
to 2,240 (2022-06-01) names pass the $3 price and $5 million volume floors, so tier A (up to
2,000 names) takes all of them until 2020. The pre-registered tier B has no names in
2010-2019. Spec Amendment 2 adds the $1 million tier-B floor. The tier-B trials run only
under it, and the pre-registered tier B is not a result.

## FSDS join rates per year

Share of panel rows with a CIK in the universe map, with a FSDS fiscal table, and with a
usable accruals, book-to-market and issuance value.

Tier A (look-ahead version; the causal trial version differs by a few names per session):

| Year | CIK | fiscal table | accruals | btm | issuance |
| --- | --- | --- | --- | --- | --- |
| 2010 | 99.9% | 90.6% | 21.6% | 16.9% | 0.1% |
| 2011 | 100.0% | 90.1% | 55.9% | 45.6% | 13.9% |
| 2012 | 99.9% | 90.6% | 75.3% | 64.5% | 42.7% |
| 2013 | 99.9% | 90.9% | 80.0% | 69.0% | 60.6% |
| 2014 | 99.9% | 91.1% | 80.8% | 69.5% | 65.6% |
| 2015 | 100.0% | 92.0% | 82.0% | 70.5% | 66.6% |
| 2016 | 100.0% | 91.8% | 83.4% | 71.8% | 68.1% |
| 2017 | 100.0% | 92.1% | 83.6% | 71.3% | 69.4% |
| 2018 | 99.9% | 92.5% | 86.3% | 72.3% | 70.4% |
| 2019 | 99.9% | 92.7% | 87.7% | 73.6% | 71.7% |
| 2020 | 99.9% | 92.1% | 87.5% | 72.9% | 70.7% |
| 2021 | 100.0% | 91.9% | 85.8% | 71.0% | 68.2% |
| 2022 | 100.0% | 91.6% | 89.0% | 75.1% | 70.4% |

Tier B with the $1M floor (look-ahead version; the causal version differs by a few names):

| Year | CIK | fiscal table | accruals | btm | issuance |
| --- | --- | --- | --- | --- | --- |
| 2010 | 99.4% | 86.9% | 0.7% | 0.7% | 0.0% |
| 2011 | 99.3% | 87.4% | 10.4% | 7.9% | 0.6% |
| 2012 | 99.4% | 88.1% | 59.3% | 55.3% | 8.9% |
| 2013 | 99.3% | 88.3% | 74.2% | 68.6% | 50.4% |
| 2014 | 99.3% | 86.8% | 72.0% | 65.5% | 59.6% |
| 2015 | 99.3% | 88.3% | 75.6% | 68.5% | 60.6% |
| 2016 | 99.4% | 89.5% | 80.0% | 69.8% | 64.2% |
| 2017 | 99.5% | 88.5% | 77.3% | 66.0% | 62.3% |
| 2018 | 99.8% | 86.7% | 78.6% | 66.5% | 61.7% |
| 2019 | 100.0% | 87.4% | 79.5% | 66.9% | 63.7% |
| 2020 | 100.0% | 88.8% | 82.0% | 68.1% | 64.0% |
| 2021 | 99.8% | 88.5% | 76.3% | 64.3% | 60.1% |
| 2022 | 99.9% | 87.1% | 80.9% | 69.1% | 59.6% |

Tier B as pre-registered (no names before 2020):

| Year | CIK | fiscal table | accruals | btm | issuance |
| --- | --- | --- | --- | --- | --- |
| 2010 | - | - | - | - | - |
| 2011 | - | - | - | - | - |
| 2012 | - | - | - | - | - |
| 2013 | - | - | - | - | - |
| 2014 | - | - | - | - | - |
| 2015 | - | - | - | - | - |
| 2016 | - | - | - | - | - |
| 2017 | - | - | - | - | - |
| 2018 | - | - | - | - | - |
| 2019 | - | - | - | - | - |
| 2020 | 100.0% | 93.5% | 85.2% | 74.8% | 68.4% |
| 2021 | 100.0% | 89.8% | 79.0% | 67.1% | 63.0% |
| 2022 | 100.0% | 88.3% | 82.8% | 73.1% | 64.7% |

## Missing share per feature (panel rows 2010-2022, before ranking)

| Feature | literal-A | literal-B | causal-A | causal-B | amend1-B | amend1-causal-B |
| --- | --- | --- | --- | --- | --- | --- |
| accruals | 21.0% | 19.6% | 21.0% | 19.2% | 33.3% | 33.2% |
| gp_a | 53.8% | 60.6% | 53.8% | 60.4% | 65.0% | 64.9% |
| roa | 20.9% | 19.4% | 20.9% | 19.2% | 33.2% | 33.1% |
| asset_growth | 18.6% | 19.1% | 18.6% | 18.8% | 31.0% | 30.9% |
| btm | 33.3% | 30.6% | 33.3% | 30.5% | 42.1% | 42.0% |
| issuance | 40.3% | 36.3% | 40.3% | 36.2% | 50.9% | 50.8% |
| accruals_chg | 30.0% | 28.0% | 29.9% | 27.7% | 44.2% | 44.0% |
| gp_a_chg | 59.7% | 64.7% | 59.7% | 64.7% | 70.9% | 70.9% |
| roa_chg | 29.8% | 27.9% | 29.8% | 27.6% | 44.1% | 43.9% |
| asset_growth_chg | 27.2% | 27.0% | 27.2% | 26.7% | 41.9% | 41.8% |
| btm_chg | 41.6% | 38.8% | 41.6% | 38.8% | 52.6% | 52.5% |
| issuance_chg | 48.7% | 42.8% | 48.7% | 42.6% | 59.8% | 59.7% |
| ret_21 | 0.0% | 0.1% | 0.0% | 0.1% | 0.0% | 0.0% |
| ret_63 | 0.6% | 2.6% | 0.6% | 2.5% | 1.8% | 1.8% |
| ret_126_skip21 | 1.7% | 7.0% | 1.7% | 6.8% | 4.9% | 4.8% |
| ret_252_skip21 | 4.0% | 12.4% | 4.0% | 12.2% | 9.4% | 9.4% |
| vol_63 | 0.3% | 1.2% | 0.3% | 1.2% | 0.8% | 0.8% |
| low_max_21 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| dvol_63 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| max_dd_252 | 1.4% | 6.1% | 1.4% | 5.9% | 4.1% | 4.1% |
| idio_vol_63 | 0.3% | 1.2% | 0.3% | 1.2% | 0.8% | 0.8% |
| amihud_63 | 0.0% | 0.1% | 0.0% | 0.1% | 0.1% | 0.0% |

`gp_a` is missing for most banks and insurers, which report no cost of revenue or gross
profit. Each one-year change needs two usable fiscal years 252 sessions apart, so it is
missing more often than its level.

## Results

Final run: 2027-01-02, 10:20 ET. Each book is a monthly banded equal-weight long book,
marked daily from open to open over 2015-2022. It is compared with its tier's equal-weight
holding, which is cost-free and rebalanced monthly, in the same universe and with the same
terminal rule.

- **Units.** Net and excess are bp per day. Intervals are 98.75% block bootstraps of the
  daily excess. "3x" is the net at triple costs.
- **DSR.** "DSR ledger" is `deflated_sharpe` at ledger trials + 12 = 446. "DSR full" is the
  conventions-v2 form with skewness and kurtosis.
- **Rank IC** is the mean of the yearly mean per-date Spearman IC, scored on the panel
  sessions of 2015-2022 against the h-session tier excess.
- **Names** is the mean count held at rebalances that hold anything.
- **Pass rule.** A trial passes when the interval low is above 0, the 3x net is above 0 and
  the excess is above 0. A model trial whose IC t is below 3 is recorded as "IC gate fail",
  whatever its book did.
- **Verdicts.** `comparison.json` and each trial's `verdict` field are authoritative.

### Trials (446 trials for the deflated Sharpe; PBO over the 8 model trials 0.78, over all 12 0.60)

| Trial | Names | Trades | Net bp/day | Excess bp/day | 98.75% CI | 3x bp/day | Sharpe | DSR ledger | DSR full | Rank IC | IC t | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| l2-ridge-A-h63 | 244 | 5,012 | +3.24 | +0.01 | -2.57 .. +2.44 | +2.96 | 0.44 | 0.04 | 0.04 | +0.038 | 1.36 | IC gate fail |
| l2-ridge-A-h21 | 191 | 8,547 | +2.10 | -1.13 | -3.57 .. +1.28 | +1.54 | 0.28 | 0.01 | 0.01 | +0.019 | 1.28 | IC gate fail |
| l2-ridge-B-h63 | 95 | 2,062 | +2.16 | -0.32 | -4.30 .. +3.71 | +1.17 | 0.27 | 0.01 | 0.01 | +0.100 | 2.69 | IC gate fail |
| l2-ridge-B-h21 | 75 | 3,151 | +1.67 | -0.81 | -4.79 .. +3.10 | -0.12 | 0.21 | 0.01 | 0.01 | +0.067 | 3.10 | fail |
| l2-lightgbm-A-h63 | 239 | 5,097 | +3.75 | +0.52 | -1.39 .. +2.50 | +3.44 | 0.44 | 0.04 | 0.04 | +0.050 | 2.95 | IC gate fail |
| l2-lightgbm-A-h21 | 191 | 8,809 | +3.33 | +0.10 | -2.09 .. +2.39 | +2.71 | 0.38 | 0.03 | 0.03 | +0.033 | 3.43 | fail |
| l2-lightgbm-B-h63 | 94 | 2,458 | +3.35 | +0.87 | -1.69 .. +3.50 | +2.14 | 0.38 | 0.03 | 0.03 | +0.092 | 3.62 | fail |
| l2-lightgbm-B-h21 | 75 | 3,892 | +4.00 | +1.53 | -0.82 .. +3.97 | +1.76 | 0.46 | 0.04 | 0.04 | +0.064 | 4.59 | fail |
| l2-accruals-top-decile-A-h63 | 168 | 1,612 | +4.19 | +0.96 | -2.89 .. +4.72 | +3.97 | 0.37 | 0.02 | 0.02 | n/a | n/a | fail |
| l2-accruals-top25-A-h63 | 26 | 392 | +0.49 | -2.74 | -11.14 .. +5.15 | +0.14 | 0.03 | 0.00 | 0.00 | n/a | n/a | fail |
| l2-accruals-top-decile-B-h63 | 62 | 1,248 | +2.76 | +0.29 | -4.16 .. +4.92 | +1.73 | 0.24 | 0.01 | 0.01 | n/a | n/a | fail |
| l2-accruals-top25-B-h63 | 27 | 673 | -1.92 | -4.40 | -11.55 .. +2.72 | -3.16 | -0.15 | 0.00 | 0.00 | n/a | n/a | fail |

### Controls (not trials)

| Control | Names | Net bp/day | Excess bp/day | 98.75% CI | Sharpe |
| --- | --- | --- | --- | --- | --- |
| control-shuffled-ridge-A-h63 | 238 | +1.80 | -1.43 | -3.99 .. +1.11 | 0.18 |
| control-shuffled-ridge-B-h63 | 98 | +2.83 | +0.35 | -1.96 .. +2.67 | 0.30 |
| control-shuffled-lightgbm-A-h63 | 245 | +2.52 | -0.71 | -2.73 .. +1.28 | 0.26 |
| control-shuffled-lightgbm-B-h63 | 94 | +3.10 | +0.62 | -2.17 .. +3.41 | 0.31 |
| control-tier-holding-A | 1910 | +3.19 | -0.04 | -0.05 .. -0.03 | 0.37 |
| control-momentum-126-21-A-h21 | 188 | +4.59 | +1.36 | -4.08 .. +6.85 | 0.41 |
| control-tier-holding-B | 753 | +2.19 | -0.29 | -0.35 .. -0.22 | 0.25 |
| control-momentum-126-21-B-h21 | 71 | +3.11 | +0.63 | -4.33 .. +5.68 | 0.29 |

### Terminal-return and look-ahead sensitivity (excess bp/day)

| Trial | -30% (trial) | -55% | -100% | look-ahead universe (-30%) |
| --- | --- | --- | --- | --- |
| l2-ridge-A-h63 | +0.01 | -0.34 | -0.96 | +0.45 |
| l2-ridge-A-h21 | -1.13 | -1.72 | -2.80 | -0.40 |
| l2-ridge-B-h63 | -0.32 | -0.63 | -1.19 | +0.29 |
| l2-ridge-B-h21 | -0.81 | -1.33 | -2.27 | -0.12 |
| l2-lightgbm-A-h63 | +0.52 | +0.78 | +1.24 | +0.30 |
| l2-lightgbm-A-h21 | +0.10 | +0.34 | +0.78 | -0.32 |
| l2-lightgbm-B-h63 | +0.87 | +1.07 | +1.42 | +0.76 |
| l2-lightgbm-B-h21 | +1.53 | +1.75 | +2.15 | +0.94 |
| l2-accruals-top-decile-A-h63 | +0.96 | +0.83 | +0.60 | +0.99 |
| l2-accruals-top25-A-h63 | -2.74 | -3.04 | -3.58 | -2.52 |
| l2-accruals-top-decile-B-h63 | +0.29 | +0.19 | +0.02 | -0.10 |
| l2-accruals-top25-B-h63 | -4.40 | -4.70 | -5.23 | -5.60 |

No control passes.

### Where the rank IC comes from (diagnostic, not a trial)

The table gives the mean tier excess of the h-session target by prediction decile, from the
bottom decile (left) to the top, in bp per hold. It averages the rebalance sessions of
2015-2022 and covers the gate-passing models plus LightGBM tier A h63:

| Model | Deciles 1..10 |
| --- | --- |
| causal-A-lightgbm-h21 | -85, +5, +2, +9, +15, +10, +4, +16, +17, +7 |
| causal-A-lightgbm-h63 | -189, -12, +13, +46, +45, +15, +24, +32, +10, +15 |
| amend1-causal-B-ridge-h21 | -81, -35, -16, +8, +21, +21, +24, +42, +20, -2 |
| amend1-causal-B-lightgbm-h21 | -114, -61, +3, +2, +9, -15, +52, +34, +40, +52 |
| amend1-causal-B-lightgbm-h63 | -296, -74, -44, +4, +16, +67, +67, +123, +70, +69 |

The bottom decile carries most of the spread (-81 to -296 bp per hold).

- **Tier A.** The gate-passing LightGBM h21 puts +7 bp per 21-session hold in its top
  decile, against a 12 bp round trip.
- **Tier B.** The top deciles earn -2 (ridge h21), +52 (LightGBM h21) and +69 (LightGBM
  h63) bp per hold gross, against a 42 bp round trip and the monthly turnover. LightGBM
  h63's decile 8 earns +123, but the banded book, which holds the top decile and keeps names
  down to the top 30%, realises only +0.87 bp/day of excess (interval -1.69 .. +3.50).

A long-only book cannot reach the part of the spread that sits in the losers.

### Reading the controls

- **Shuffled targets.** In tier A the null models lose 0.7-1.4 bp/day against holding,
  with an IC near 0 (t -0.8 and -0.6). In tier B the nulls earn +0.35 and +0.62 bp/day.
  That matches the real tier-B models at hold 63 (-0.32 and +0.87), so tier-B book excess of
  this size is noise.
- **Tier holding with costs.** -0.04 bp/day (tier A) and -0.29 (tier B): the cost of the
  monthly rebalance. The tier-A benchmark earns +3.23 bp/day over 2015-2022.
- **Momentum 126/21.** +1.36 bp/day in tier A (interval -4.08 .. +6.85) and +0.63 in tier
  B. Both fail.
- **Accruals.** The decile book earns +0.96 bp/day in tier A (interval -2.89 .. +4.72). The
  top-25 books lose, and the rule's rank IC is negative in both tiers (-0.010 and -0.034).
  The accruals edge from the S&P panel (family J) does not carry over to the all-US tiers.
- **Terminal return.** In the causal universe, delistings fall inside holds and the charge
  matters. At -100%, the ridge tier-A h21 book drops to -2.80 bp/day (interval -5.35 ..
  -0.31): ridge holds names that later delist. The LightGBM books gain slightly as the charge
  deepens (tier A h63: +0.52 at -30%, +1.24 at -100%), because the benchmark takes those
  losses and LightGBM avoids the names.
- **Look-ahead universe** (the pre-registered delisting rule). The trials move by -1.20
  (accruals top 25, tier B) to +0.73 (ridge tier A h21) bp/day, and none passes.

## What the result means

Per the pre-registration, a fail means that L5 pretraining proceeds only if some model's
rank-IC gate passed. Four models passed (t 3.10-4.59), so the condition is met. The IC sits
mainly in the bottom deciles, though, and the L5 design is long-only, so an IC of the same
shape would not pay either. The controller decides whether L5 starts. The accruals rule did
not pass in either tier, so no small-cap accruals sleeve follows.

## Disclosures

- **Timing of the amendments.** See the verdict section. The first run's artifacts are in
  `artifacts/l2-all-us/run1-superseded/`. Its look-ahead trial set also failed all 12
  trials, with a best ledger DSR of 0.07.
- **Series unit.** The series is the daily-marked book (spec Amendment 1), because the
  monthly band and rebalance rule does not fit entry-day cohorts.
- **IC sessions.** The IC is scored on the panel sessions: every fifth session plus month
  starts, about 60 dates a year. The controller's ruling accepted "all test sessions", and
  the gate's unit is the yearly mean.
- **Models.** Ridge uses alpha 1.0 on 0-imputed centred ranks. LightGBM uses L2 regression on
  the centred rank target, with the pre-registered parameters. Models are trained on every
  fifth session from 2010, with a 63-session purge and embargo (`hft.ml.folds`). A label
  whose exit bar a gap pushes into the test year is also purged.
- **Gate-failed trials** were scored as books, because the 8-model PBO needs every series.
  Their verdict is forced to "IC gate fail", and the ledger row prints "fail (IC gate)".
- **Candidate rule.** The wave-2 summary (`summary-trials/summary.json`) also carries the
  harness's `candidate` flag (full DSR, 12-trial PBO). No variant is a candidate under either
  rule.
- **Dropped features.** Short interest is dropped (FINRA history starts on 2017-12-29).
  `gp_a` is missing for most financials. Fundamentals are thin in 2010-2011, which are
  training years only.
- **Shared CIKs.** 253 CIKs serve more than one panel ticker. Each name uses its own CIK's
  fiscal table.
- **Tier index.** The `idio_vol_63` index uses the causal trial tiers in every universe, so
  the look-ahead controls use an index that differs by a few names per session.
- **Costs** follow `per_row_costs`: the half-spread is raised to the half-cent floor at the
  raw open, plus 1 bp slippage. That adds 1 bp to the pre-registered 5 bp (tier A) and 20 bp
  (tier B).
- **One review round.** It found no critical issue. Fixes: purge on gap exits; -100%
  terminal trades are closed; the names metric skips empty rebalances; strict gate keys
  checked before anything is written; and the forced verdict is carried into ledger rows.

## Reproduce

```bash
.venv/bin/python scripts/l2_all_us.py fsds-extra     # equity and share facts (data/fsds/l2-extra)
.venv/bin/python scripts/l2_all_us.py build          # bars, tiers, fundamentals, ranked features
.venv/bin/python scripts/l2_all_us.py coverage       # the coverage tables above
.venv/bin/python scripts/l2_all_us.py targets        # refuses until this doc is committed
.venv/bin/python scripts/l2_all_us.py train
.venv/bin/python scripts/l2_all_us.py run
.venv/bin/python scripts/l2_all_us.py summarize      # comparison.json (authoritative verdicts)
```

The controller records the 12 trial rows once. Controls are never recorded, and a rerun adds
nothing:

```bash
.venv/bin/python scripts/l2_all_us.py summarize --record docs/research/idea-ledger.md
```
