# Family L2: rankers on the all-US panel (results)

Pre-registration: [docs/specs/2027-01-02-l2-all-us-ranker-preregistration.md](specs/2027-01-02-l2-all-us-ranker-preregistration.md).
Plan: [docs/plans/2027-01-02-l2-all-us-ranker.md](plans/2027-01-02-l2-all-us-ranker.md). Issue #105.
Code: `hft/ml/l2_all_us.py`, `scripts/l2_all_us.py`, tests `tests/test_l2_all_us.py`.
Artifacts: `artifacts/l2-all-us/` (git-ignored).

**Verdict: all 12 trials fail, under both trial sets.** No book beats its tier's
equal-weight holding by a margin the interval can separate from zero. The best ledger DSR is
0.07 at 446 trials. The rank-IC gate (year-block t >= 3) passes for one pre-registered model
(LightGBM, tier A, hold 21: t 3.10). Under Amendment 1 it also passes for three tier-B
models (t up to 4.12). Most of their IC spread comes from the bottom deciles, the names they expect to
lose, which a long-only book does not hold. The coverage sections below were committed before any return was computed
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
to record. "Names" is the mean count held at the rebalances that hold anything. In the
literal set, tier B has names only from late 2020 on, so most of its folds are idle.

### Trial set `literal` (446 trials; PBO over the 8 model trials 0.47, over all 12 0.56)

| Trial | Names | Trades | Net bp/day | Excess bp/day | 98.75% CI | 3x bp/day | Sharpe | DSR ledger | DSR full | Rank IC | IC t | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| l2-ridge-A-h63 | 245 | 5,143 | +3.86 | +0.28 | -2.23 .. +2.68 | +3.57 | 0.54 | 0.07 | 0.07 | +0.045 | 1.52 | IC gate fail |
| l2-ridge-A-h21 | 190 | 8,754 | +3.13 | -0.45 | -2.90 .. +1.95 | +2.55 | 0.42 | 0.03 | 0.04 | +0.024 | 1.59 | IC gate fail |
| l2-ridge-B-h63 | 23 | 119 | +0.05 | +0.97 | -13.35 .. +15.54 | -0.94 | 0.01 | 0.00 | 0.00 | +0.150 | n/a | IC gate fail |
| l2-ridge-B-h21 | 18 | 126 | +1.64 | +2.56 | -11.50 .. +16.92 | +0.40 | 0.27 | 0.00 | 0.00 | +0.073 | n/a | IC gate fail |
| l2-lightgbm-A-h63 | 238 | 5,196 | +3.44 | -0.14 | -1.98 .. +1.84 | +3.12 | 0.40 | 0.03 | 0.03 | +0.035 | 2.15 | IC gate fail |
| l2-lightgbm-A-h21 | 190 | 8,684 | +3.46 | -0.12 | -2.39 .. +2.27 | +2.84 | 0.39 | 0.03 | 0.03 | +0.029 | 3.10 | fail |
| l2-lightgbm-B-h63 | 23 | 139 | -2.56 | -1.64 | -15.41 .. +11.83 | -3.65 | -0.39 | 0.00 | 0.00 | +0.133 | n/a | IC gate fail |
| l2-lightgbm-B-h21 | 18 | 165 | +1.51 | +2.43 | -11.25 .. +16.11 | +0.02 | 0.19 | 0.00 | 0.00 | +0.085 | n/a | IC gate fail |
| l2-accruals-top-decile-A-h63 | 167 | 1,603 | +4.57 | +0.99 | -2.91 .. +4.79 | +4.35 | 0.40 | 0.03 | 0.03 | n/a | n/a | fail |
| l2-accruals-top25-A-h63 | 26 | 389 | +1.06 | -2.52 | -10.96 .. +5.41 | +0.71 | 0.07 | 0.00 | 0.00 | n/a | n/a | fail |
| l2-accruals-top-decile-B-h63 | 20 | 192 | -1.13 | -0.21 | -16.19 .. +13.81 | -3.12 | -0.07 | 0.00 | 0.00 | n/a | n/a | fail |
| l2-accruals-top25-B-h63 | 27 | 299 | -1.89 | -0.97 | -11.81 .. +9.55 | -3.81 | -0.13 | 0.00 | 0.00 | n/a | n/a | fail |

### Trial set `amend1` (446 trials; PBO over the 8 model trials 0.72, over all 12 0.69)

| Trial | Names | Trades | Net bp/day | Excess bp/day | 98.75% CI | 3x bp/day | Sharpe | DSR ledger | DSR full | Rank IC | IC t | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| l2-ridge-A-h63 | 245 | 5,143 | +3.86 | +0.28 | -2.23 .. +2.68 | +3.57 | 0.54 | 0.07 | 0.07 | +0.045 | 1.52 | IC gate fail |
| l2-ridge-A-h21 | 190 | 8,754 | +3.13 | -0.45 | -2.90 .. +1.95 | +2.55 | 0.42 | 0.03 | 0.04 | +0.024 | 1.59 | IC gate fail |
| l2-lightgbm-A-h63 | 238 | 5,196 | +3.44 | -0.14 | -1.98 .. +1.84 | +3.12 | 0.40 | 0.03 | 0.03 | +0.035 | 2.15 | IC gate fail |
| l2-lightgbm-A-h21 | 190 | 8,684 | +3.46 | -0.12 | -2.39 .. +2.27 | +2.84 | 0.39 | 0.03 | 0.03 | +0.029 | 3.10 | fail |
| l2-accruals-top-decile-A-h63 | 167 | 1,603 | +4.57 | +0.99 | -2.91 .. +4.79 | +4.35 | 0.40 | 0.03 | 0.03 | n/a | n/a | fail |
| l2-accruals-top25-A-h63 | 26 | 389 | +1.06 | -2.52 | -10.96 .. +5.41 | +0.71 | 0.07 | 0.00 | 0.00 | n/a | n/a | fail |
| l2-ridge-B-h63-amend1 | 93 | 1,963 | +2.96 | +0.13 | -3.80 .. +4.13 | +1.99 | 0.38 | 0.03 | 0.03 | +0.105 | 2.68 | IC gate fail |
| l2-ridge-B-h21-amend1 | 74 | 3,008 | +2.92 | +0.10 | -3.85 .. +4.06 | +1.17 | 0.38 | 0.03 | 0.03 | +0.072 | 3.15 | fail |
| l2-lightgbm-B-h63-amend1 | 93 | 2,515 | +3.00 | +0.17 | -2.30 .. +2.74 | +1.75 | 0.35 | 0.02 | 0.02 | +0.086 | 3.25 | fail |
| l2-lightgbm-B-h21-amend1 | 74 | 3,858 | +3.65 | +0.82 | -1.50 .. +3.24 | +1.39 | 0.42 | 0.03 | 0.04 | +0.062 | 4.12 | fail |
| l2-accruals-top-decile-B-h63-amend1 | 61 | 1,218 | +2.73 | -0.10 | -4.52 .. +4.38 | +1.70 | 0.23 | 0.01 | 0.01 | n/a | n/a | fail |
| l2-accruals-top25-B-h63-amend1 | 27 | 670 | -2.78 | -5.60 | -12.32 .. +0.76 | -4.02 | -0.22 | 0.00 | 0.00 | n/a | n/a | fail |

### Controls (not trials)

| Control | Names | Net bp/day | Excess bp/day | 98.75% CI | Sharpe |
| --- | --- | --- | --- | --- | --- |
| control-shuffled-ridge-A-h63 | 245 | +2.26 | -1.32 | -3.43 .. +0.81 | 0.25 |
| control-shuffled-ridge-B-h63 | 22 | -8.21 | -7.29 | -22.36 .. +7.67 | -0.66 |
| control-shuffled-lightgbm-A-h63 | 242 | +2.53 | -1.05 | -2.85 .. +0.78 | 0.26 |
| control-shuffled-lightgbm-B-h63 | 20 | -6.53 | -5.61 | -18.72 .. +6.85 | -0.68 |
| control-tier-holding-A | 1898 | +3.54 | -0.04 | -0.05 .. -0.03 | 0.41 |
| control-momentum-126-21-A-h21 | 186 | +5.54 | +1.96 | -3.47 .. +7.46 | 0.49 |
| control-tier-holding-B | 225 | -1.76 | -0.84 | -1.25 .. -0.44 | -0.16 |
| control-momentum-126-21-B-h21 | 21 | -4.89 | -3.97 | -19.82 .. +11.99 | -0.32 |
| control-shuffled-ridge-B-h63-amend1 | 94 | +2.23 | -0.60 | -4.34 .. +3.18 | 0.20 |
| control-shuffled-lightgbm-B-h63-amend1 | 93 | +1.40 | -1.43 | -4.19 .. +1.30 | 0.14 |
| control-tier-holding-B-amend1 | 740 | +2.53 | -0.29 | -0.36 .. -0.22 | 0.29 |
| control-momentum-126-21-B-h21-amend1 | 70 | +4.00 | +1.18 | -3.80 .. +6.30 | 0.36 |

### Terminal-return and causal-universe sensitivity (excess bp/day; no variant passes)

| Trial | -30% (trial) | -55% | -100% | causal -30% | causal -55% | causal -100% |
| --- | --- | --- | --- | --- | --- | --- |
| l2-ridge-A-h63 | +0.28 | +0.28 | +0.27 | -0.57 | -1.23 | -2.43 |
| l2-ridge-A-h21 | -0.45 | -0.46 | -0.46 | -1.74 | -2.77 | -4.66 |
| l2-ridge-B-h63 | +0.97 | +0.97 | +0.97 | -1.14 | -1.38 | -1.83 |
| l2-ridge-B-h21 | +2.56 | +2.56 | +2.56 | +1.33 | +1.06 | +0.58 |
| l2-lightgbm-A-h63 | -0.14 | -0.14 | -0.13 | -0.06 | +0.05 | +0.24 |
| l2-lightgbm-A-h21 | -0.12 | -0.12 | -0.12 | +0.18 | +0.25 | +0.38 |
| l2-lightgbm-B-h63 | -1.64 | -1.64 | -1.64 | -0.85 | -0.67 | -0.36 |
| l2-lightgbm-B-h21 | +2.43 | +2.43 | +2.43 | +1.07 | +0.96 | +0.74 |
| l2-accruals-top-decile-A-h63 | +0.99 | +1.00 | +1.00 | +0.96 | +0.83 | +0.60 |
| l2-accruals-top25-A-h63 | -2.52 | -2.52 | -2.51 | -2.74 | -3.04 | -3.58 |
| l2-accruals-top-decile-B-h63 | -0.21 | -0.21 | -0.21 | -0.99 | -1.28 | -1.82 |
| l2-accruals-top25-B-h63 | -0.97 | -0.97 | -0.97 | -0.17 | -0.37 | -0.73 |
| l2-ridge-B-h63-amend1 | +0.13 | +0.13 | +0.12 | -0.56 | -0.93 | -1.60 |
| l2-ridge-B-h21-amend1 | +0.10 | +0.09 | +0.08 | -0.81 | -1.44 | -2.58 |
| l2-lightgbm-B-h63-amend1 | +0.17 | +0.18 | +0.19 | +0.29 | +0.40 | +0.62 |
| l2-lightgbm-B-h21-amend1 | +0.82 | +0.83 | +0.84 | +0.99 | +1.09 | +1.27 |
| l2-accruals-top-decile-B-h63-amend1 | -0.10 | -0.09 | -0.08 | +0.29 | +0.19 | +0.02 |
| l2-accruals-top25-B-h63-amend1 | -5.60 | -5.59 | -5.58 | -4.40 | -4.70 | -5.23 |

### Where the rank IC comes from (diagnostic, not a trial)

This is the mean tier excess of the h-session target by prediction decile, from bottom
(left) to top, in bp per hold, averaged over the rebalance sessions of 2015-2022:

| Model | Deciles 1..10 |
| --- | --- |
| literal-A-lightgbm-h21 | -42, -10, +7, +7, +15, +2, -8, +11, +16, +4 |
| literal-A-ridge-h63 | +47, -59, +0, +16, +8, +5, -7, -9, -22, +21 |
| literal-A-lightgbm-h63 | -72, -17, +5, +28, +23, +37, +22, +4, -2, -29 |
| amend1-B-lightgbm-h21 | -71, -88, -19, +29, +34, -5, +20, +27, +34, +41 |
| amend1-B-lightgbm-h63 | -179, -162, -22, +11, +55, +52, +44, +73, +85, +43 |

Most of the IC spread comes from the bottom two deciles, the names the models expect to
lose. In tier A the top decile of the gate-passing LightGBM h21 earns +4 bp per 21-session
hold, against a 12 bp round trip. In Amendment 1 tier B, the top decile earns +41 (h21) and
+43 (h63) bp per hold gross, against a 42 bp round trip. Deciles 8-9 of the h63 model earn
more (+73, +85), but the banded book, which holds the top decile and keeps names down to
the top 30%, realises only +0.17 bp/day of excess after costs and turnover. A long-only
book cannot reach the part of the spread that sits in the losers.

### Reading the controls

- **Shuffled targets.** The tier-A null models lose 1.0-1.3 bp/day against the tier holding in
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
- **Terminal return, pre-registered universe.** Moving the delisting charge from -30% to
  -55% or -100% changes no excess by more than 0.03 bp/day. Names within 63 sessions of
  their delisting date are never bought, and because that rule reads the future delisting
  date, delistings almost never fall inside a hold.
- **Causal universe.** Without that rule, delistings do fall inside holds, and the charge
  matters. At -30% the excess moves by -2.1 to +1.2 bp/day against the trials. At -100%,
  the ridge books lose up to 4.7 bp/day (ridge A h21), because they hold names that later
  delist. The LightGBM books gain a little, because the benchmark takes those losses and
  LightGBM avoids them. No causal or terminal variant passes.

## What the result means

Per the pre-registration, a fail means that L5 pretraining proceeds only if some model's
rank-IC gate passed. One pre-registered model passed (LightGBM tier A h21, t 3.10), and
three Amendment 1 tier-B models passed (t 3.15-4.12). The condition is met in a narrow
sense. Most of the IC spread sits in the bottom deciles, though, and the L5 design is long-only, so a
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
  universe, a tier-B name's index differs from its own tier's index in 2020-2022. The causal
  controls inherit the delisting-window rule through that index, because the index
  membership applies it. The index differs by a few names per session.
- Candidate status in the wave-2 summary files (`summary-<set>/summary.json`) follows the
  harness: the full DSR and the PBO over all 12 trials. The pre-registered rule, which uses
  the ledger DSR and the PBO over the 8 model trials, is applied in
  `comparison-<set>.json` and in this doc. No variant is a candidate under either rule. A
  ledger row prints "fail (wave-2 rule)" for an IC-gate fail. The verdict column here
  gives the reason.
- Review fixes before the final run (one review round): training labels whose exit bar a
  gap pushes into the test year are purged; a slot lost at a -100% terminal now closes its
  trade; the names metric skips empty rebalances; and terminal sensitivity is also run on
  the causal universe, where delistings can fall inside a hold.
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
