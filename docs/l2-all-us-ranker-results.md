# Family L2: rankers on the all-US panel (results)

Pre-registration: [docs/specs/2027-01-02-l2-all-us-ranker-preregistration.md](specs/2027-01-02-l2-all-us-ranker-preregistration.md).
Plan: [docs/plans/2027-01-02-l2-all-us-ranker.md](plans/2027-01-02-l2-all-us-ranker.md). Issue #105.
Code: `hft/ml/l2_all_us.py`, `scripts/l2_all_us.py`, tests `tests/test_l2_all_us.py`.
Artifacts: `artifacts/l2-all-us/` (git-ignored).

**Verdict: all 12 trials fail, under both trial sets.** No book beats its tier's
equal-weight holding by a margin the interval can separate from zero. The best ledger DSR is
0.07 at 446 trials. The rank-IC gate (year-block t >= 3) passes for one pre-registered model
(LightGBM, tier A, hold 21: t 3.10). Under Amendment 1 it also passes for three tier-B
models. Their IC comes from the bottom deciles, which a long-only top-decile book does not
hold. The coverage sections below were committed before any return was computed
(commit 16c552c). The results follow them.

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
delisting-window rule, which reads the future delisting date. *amend1* is Amendment 1:
the tier-B floor is lowered to a $1 million median dollar volume, with tier A unchanged.
Panel rows are every fifth session plus each month's first session.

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
2010-2019. Its four model trials cannot be trained or tested, and its two rule trials hold
nothing before 2020. They are still run and recorded as specified. Amendment 1 (plan,
"Changes fixed before any return") defines a populated tier B. It was written and sent to
the controller before any return was computed, and the controller chooses the recorded
trial set.

## FSDS join rates per year

Share of panel rows with a CIK in the universe map, with a FSDS fiscal table, and with a
usable accruals, book-to-market and issuance value.

Tier A (pre-registered; identical under Amendment 1):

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

Tier B under Amendment 1:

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

Computed on 2027-01-02 after the coverage commit. Each book is a monthly banded
equal-weight long book, marked daily from open to open over 2015-2022. It is compared with
its tier's equal-weight holding, which is cost-free and rebalanced monthly. Net and excess
are bp per day. Intervals are 98.75% block bootstraps of the daily excess. "3x" is the net
at triple costs. DSR ledger is `deflated_sharpe` at ledger trials + 12 = 446. DSR full is
the conventions-v2 form with skewness and kurtosis. Rank IC is the mean of the yearly mean
per-date Spearman IC, scored on the panel sessions of 2015-2022 against the h-session tier
excess. A trial passes when the interval low is above 0, the 3x net is above 0 and the
excess is above 0. A model trial whose IC t is below 3 is recorded as "IC gate fail",
whatever its book did.

The `literal` set is the 12 trials as pre-registered. The `amend1` set keeps tier A and
replaces the tier-B trials with their Amendment 1 versions. The controller chooses the set
to record. In the literal set, tier B holds 2-5 names per rebalance, and only in 2020-2022.

### Trial set `literal` (446 trials; PBO over the 8 model trials 0.47, over all 12 0.56)

| Trial | Names | Trades | Net bp/day | Excess bp/day | 98.75% CI | 3x bp/day | Sharpe | DSR ledger | DSR full | Rank IC | IC t | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| l2-ridge-A-h63 | 245 | 5,143 | +3.86 | +0.28 | -2.23 .. +2.68 | +3.57 | 0.54 | 0.07 | 0.07 | +0.045 | 1.52 | IC gate fail |
| l2-ridge-A-h21 | 190 | 8,754 | +3.13 | -0.45 | -2.90 .. +1.95 | +2.55 | 0.42 | 0.03 | 0.04 | +0.024 | 1.59 | IC gate fail |
| l2-ridge-B-h63 | 3 | 119 | +0.05 | +0.97 | -13.35 .. +15.54 | -0.94 | 0.01 | 0.00 | 0.00 | +0.150 | n/a | IC gate fail |
| l2-ridge-B-h21 | 2 | 126 | +1.64 | +2.56 | -11.50 .. +16.92 | +0.40 | 0.27 | 0.00 | 0.00 | +0.073 | n/a | IC gate fail |
| l2-lightgbm-A-h63 | 238 | 5,196 | +3.44 | -0.14 | -1.98 .. +1.84 | +3.12 | 0.40 | 0.03 | 0.03 | +0.035 | 2.15 | IC gate fail |
| l2-lightgbm-A-h21 | 190 | 8,684 | +3.46 | -0.12 | -2.39 .. +2.27 | +2.84 | 0.39 | 0.03 | 0.03 | +0.029 | 3.10 | fail |
| l2-lightgbm-B-h63 | 3 | 139 | -2.56 | -1.64 | -15.41 .. +11.83 | -3.65 | -0.39 | 0.00 | 0.00 | +0.133 | n/a | IC gate fail |
| l2-lightgbm-B-h21 | 2 | 165 | +1.51 | +2.43 | -11.25 .. +16.11 | +0.02 | 0.19 | 0.00 | 0.00 | +0.085 | n/a | IC gate fail |
| l2-accruals-top-decile-A-h63 | 167 | 1,603 | +4.57 | +0.99 | -2.91 .. +4.79 | +4.35 | 0.40 | 0.03 | 0.03 | n/a | n/a | fail |
| l2-accruals-top25-A-h63 | 26 | 389 | +1.06 | -2.52 | -10.96 .. +5.41 | +0.71 | 0.07 | 0.00 | 0.00 | n/a | n/a | fail |
| l2-accruals-top-decile-B-h63 | 5 | 192 | -1.13 | -0.21 | -16.19 .. +13.81 | -3.12 | -0.07 | 0.00 | 0.00 | n/a | n/a | fail |
| l2-accruals-top25-B-h63 | 7 | 299 | -1.89 | -0.97 | -11.81 .. +9.55 | -3.81 | -0.13 | 0.00 | 0.00 | n/a | n/a | fail |

### Trial set `amend1` (446 trials; PBO over the 8 model trials 0.72, over all 12 0.69)

| Trial | Names | Trades | Net bp/day | Excess bp/day | 98.75% CI | 3x bp/day | Sharpe | DSR ledger | DSR full | Rank IC | IC t | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| l2-ridge-A-h63 | 245 | 5,143 | +3.86 | +0.28 | -2.23 .. +2.68 | +3.57 | 0.54 | 0.07 | 0.07 | +0.045 | 1.52 | IC gate fail |
| l2-ridge-A-h21 | 190 | 8,754 | +3.13 | -0.45 | -2.90 .. +1.95 | +2.55 | 0.42 | 0.03 | 0.04 | +0.024 | 1.59 | IC gate fail |
| l2-lightgbm-A-h63 | 238 | 5,196 | +3.44 | -0.14 | -1.98 .. +1.84 | +3.12 | 0.40 | 0.03 | 0.03 | +0.035 | 2.15 | IC gate fail |
| l2-lightgbm-A-h21 | 190 | 8,684 | +3.46 | -0.12 | -2.39 .. +2.27 | +2.84 | 0.39 | 0.03 | 0.03 | +0.029 | 3.10 | fail |
| l2-accruals-top-decile-A-h63 | 167 | 1,603 | +4.57 | +0.99 | -2.91 .. +4.79 | +4.35 | 0.40 | 0.03 | 0.03 | n/a | n/a | fail |
| l2-accruals-top25-A-h63 | 26 | 389 | +1.06 | -2.52 | -10.96 .. +5.41 | +0.71 | 0.07 | 0.00 | 0.00 | n/a | n/a | fail |
| l2-ridge-B-h63-amend1 | 93 | 1,962 | +2.98 | +0.16 | -3.79 .. +4.14 | +2.01 | 0.39 | 0.03 | 0.03 | +0.105 | 2.68 | IC gate fail |
| l2-ridge-B-h21-amend1 | 74 | 3,003 | +2.91 | +0.08 | -3.86 .. +4.05 | +1.16 | 0.38 | 0.03 | 0.03 | +0.072 | 3.15 | fail |
| l2-lightgbm-B-h63-amend1 | 94 | 2,488 | +2.95 | +0.12 | -2.36 .. +2.70 | +1.72 | 0.34 | 0.02 | 0.02 | +0.087 | 3.15 | fail |
| l2-lightgbm-B-h21-amend1 | 74 | 3,836 | +3.74 | +0.91 | -1.42 .. +3.33 | +1.50 | 0.43 | 0.04 | 0.04 | +0.061 | 4.07 | fail |
| l2-accruals-top-decile-B-h63-amend1 | 61 | 1,218 | +2.73 | -0.10 | -4.52 .. +4.38 | +1.70 | 0.23 | 0.01 | 0.01 | n/a | n/a | fail |
| l2-accruals-top25-B-h63-amend1 | 27 | 670 | -2.78 | -5.60 | -12.32 .. +0.76 | -4.02 | -0.22 | 0.00 | 0.00 | n/a | n/a | fail |

### Controls (not trials)

| Control | Names | Net bp/day | Excess bp/day | 98.75% CI | Sharpe |
| --- | --- | --- | --- | --- | --- |
| control-shuffled-ridge-A-h63 | 245 | +2.26 | -1.32 | -3.43 .. +0.81 | 0.25 |
| control-shuffled-ridge-B-h63 | 3 | -8.21 | -7.29 | -22.36 .. +7.67 | -0.66 |
| control-shuffled-lightgbm-A-h63 | 242 | +2.53 | -1.05 | -2.85 .. +0.78 | 0.26 |
| control-shuffled-lightgbm-B-h63 | 3 | -6.53 | -5.61 | -18.72 .. +6.85 | -0.68 |
| control-tier-holding-A | 1898 | +3.54 | -0.04 | -0.05 .. -0.03 | 0.41 |
| control-momentum-126-21-A-h21 | 186 | +5.54 | +1.96 | -3.47 .. +7.46 | 0.49 |
| control-tier-holding-B | 56 | -1.76 | -0.84 | -1.25 .. -0.44 | -0.16 |
| control-momentum-126-21-B-h21 | 5 | -4.89 | -3.97 | -19.82 .. +11.99 | -0.32 |
| control-shuffled-ridge-B-h63-amend1 | 94 | +2.29 | -0.54 | -4.24 .. +3.22 | 0.21 |
| control-shuffled-lightgbm-B-h63-amend1 | 93 | +1.87 | -0.96 | -3.63 .. +1.84 | 0.18 |
| control-tier-holding-B-amend1 | 740 | +2.53 | -0.29 | -0.36 .. -0.22 | 0.29 |
| control-momentum-126-21-B-h21-amend1 | 70 | +4.00 | +1.18 | -3.80 .. +6.30 | 0.36 |

### Terminal-return and causal-universe sensitivity (excess bp/day)

| Trial | -30% (trial) | -55% | -100% | causal universe |
| --- | --- | --- | --- | --- |
| l2-ridge-A-h63 | +0.28 | +0.28 | +0.27 | -0.57 |
| l2-ridge-A-h21 | -0.45 | -0.46 | -0.46 | -1.74 |
| l2-ridge-B-h63 | +0.97 | +0.97 | +0.97 | -1.14 |
| l2-ridge-B-h21 | +2.56 | +2.56 | +2.56 | +1.33 |
| l2-lightgbm-A-h63 | -0.14 | -0.14 | -0.13 | -0.06 |
| l2-lightgbm-A-h21 | -0.12 | -0.12 | -0.12 | +0.18 |
| l2-lightgbm-B-h63 | -1.64 | -1.64 | -1.64 | -0.85 |
| l2-lightgbm-B-h21 | +2.43 | +2.43 | +2.43 | +1.07 |
| l2-accruals-top-decile-A-h63 | +0.99 | +1.00 | +1.00 | +0.96 |
| l2-accruals-top25-A-h63 | -2.52 | -2.52 | -2.51 | -2.74 |
| l2-accruals-top-decile-B-h63 | -0.21 | -0.21 | -0.21 | -0.99 |
| l2-accruals-top25-B-h63 | -0.97 | -0.97 | -0.97 | -0.17 |
| l2-ridge-B-h63-amend1 | +0.16 | +0.15 | +0.15 | -0.55 |
| l2-ridge-B-h21-amend1 | +0.08 | +0.08 | +0.07 | -0.82 |
| l2-lightgbm-B-h63-amend1 | +0.12 | +0.13 | +0.15 | +0.24 |
| l2-lightgbm-B-h21-amend1 | +0.91 | +0.92 | +0.94 | +0.95 |
| l2-accruals-top-decile-B-h63-amend1 | -0.10 | -0.09 | -0.08 | +0.29 |
| l2-accruals-top25-B-h63-amend1 | -5.60 | -5.59 | -5.58 | -4.40 |

### Where the rank IC comes from (diagnostic, not a trial)

This is the mean tier excess of the h-session target by prediction decile, from bottom
(left) to top, in bp per hold, averaged over the rebalance sessions of 2015-2022:

| Model | Deciles 1..10 |
| --- | --- |
| literal-A-lightgbm-h21 | -42, -10, +7, +7, +15, +2, -8, +11, +16, +4 |
| literal-A-ridge-h63 | +47, -59, +0, +16, +8, +5, -7, -9, -22, +21 |
| literal-A-lightgbm-h63 | -72, -17, +5, +28, +23, +37, +22, +4, -2, -29 |
| amend1-B-lightgbm-h21 | -79, -75, -18, +20, +40, -8, +20, +31, +28, +43 |
| amend1-B-lightgbm-h63 | -236, -127, -29, +4, +29, +69, +62, +98, +95, +35 |

The positive IC comes from the bottom two deciles, the names the models expect to lose.
The top decile earns +4 bp per 21-session hold in tier A (LightGBM h21), and +35 to +43 bp
per hold in Amendment 1 tier B. After costs of 12-42 bp per round trip and the monthly
turnover, nothing is left. A long-only book cannot use an IC that lives in the short side.

### Reading the controls

- **Shuffled targets.** The null models lose 1.0-1.3 bp/day against the tier holding in
  tier A (random churn costs), with an IC near 0 (t -1.6 and -1.5). The real models beat
  them by 0.9 (LightGBM) and 1.6 (ridge) bp/day at hold 63, but do not beat holding.
- **Tier holding with costs.** -0.04 bp/day in tier A and -0.29 in Amendment 1 tier B, which
  is the cost of the monthly rebalance. The benchmark itself earns +3.58 bp/day in tier A
  over 2015-2022.
- **Momentum 126/21.** It has the largest tier-A excess of anything tested (+1.96 bp/day),
  but its interval is wide (-3.47 .. +7.46) and it fails.
- **Accruals.** The accruals decile book earns +0.99 bp/day in tier A (interval -2.91 ..
  +4.79). The top-25 books lose, and the rule's rank IC is negative in both tiers (-0.008 and
  -0.035). The accruals edge measured on the S&P panel (family J) does not carry over to
  the all-US tiers.
- **Terminal return.** Moving the delisting charge from -30% to -55% or -100% changes no
  excess by more than 0.03 bp/day. Under the literal universe, names within 63 sessions of
  their delisting date are never bought. That rule reads the future delisting date, so
  delistings almost never fall inside a hold.
- **Causal universe.** Without that look-ahead rule the excess moves by -2.1 to +1.2
  bp/day. The largest moves are in the nearly empty literal tier B. Every causal variant
  fails, and so does every terminal variant.

## What the result means

Per the pre-registration, a fail means that L5 pretraining proceeds only if some model's
rank-IC gate passed. One pre-registered model passed (LightGBM tier A h21, t 3.10), and
three Amendment 1 tier-B models passed (t 3.15-4.07). The condition is met in a narrow
sense. The IC sits in the bottom deciles, though, and the L5 design is long-only, so a
better IC of the same shape would not pay either. The controller decides whether L5 starts.
The accruals rule did not pass in any tier, so no small-cap accruals sleeve follows.

## Disclosures

- Tier B as pre-registered is empty before 2020 (coverage above). Amendment 1 was fixed
  before any return and is reported next to the literal set. It does not change tier A.
- The series unit is a daily-marked book, not entry-day cohorts. The monthly band and
  rebalance rule in the spec does not fit daily cohorts, and monthly cohorts would give the
  ledger DSR, which assumes daily observations, only 96 values. This was sent to the
  controller before the run, along with the other implementation choices in the plan: an
  IC on the panel sessions, training on every fifth session, ridge alpha 1 on 0-imputed
  ranks, and LightGBM L2 regression on the centred rank target.
- Gate-failed model trials were still scored as books, because the PBO over the 8 model
  trials needs every series. Their verdict is forced to "IC gate fail".
- The short-interest features were dropped (the FINRA history starts on 2017-12-29).
- `gp_a` is missing for 54% of tier-A rows (financials). Fundamentals are thin in 2010-2011,
  which are training years only.
- 253 CIKs serve more than one panel ticker. Each name uses the fiscal table of its own CIK.
- The `idio_vol_63` index uses the Amendment 1 tiers in every universe. In the literal
  universe, a tier-B name's index differs from its own tier's index in 2020-2022.
- Costs follow `per_row_costs`: the half-spread is raised to the half-cent floor at the raw
  open, plus 1 bp slippage. That adds 1 bp to the pre-registered 5 bp (tier A) and 20 bp
  (tier B).

## Reproduce

```bash
.venv/bin/python scripts/l2_all_us.py fsds-extra     # equity and share facts (data/fsds/l2-extra)
.venv/bin/python scripts/l2_all_us.py build          # bars, tiers, fundamentals, ranked features
.venv/bin/python scripts/l2_all_us.py coverage       # the coverage tables above
.venv/bin/python scripts/l2_all_us.py targets        # refuses until this doc is committed
.venv/bin/python scripts/l2_all_us.py train
.venv/bin/python scripts/l2_all_us.py run
.venv/bin/python scripts/l2_all_us.py summarize --trial-set literal   # or amend1
```

The controller records the 12 ledger rows once, after choosing the trial set.
