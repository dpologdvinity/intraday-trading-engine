# Family L2: rankers on the all-US panel (results)

Pre-registration: [docs/specs/2027-01-02-l2-all-us-ranker-preregistration.md](specs/2027-01-02-l2-all-us-ranker-preregistration.md).
Plan: [docs/plans/2027-01-02-l2-all-us-ranker.md](plans/2027-01-02-l2-all-us-ranker.md). Issue #105.
Code: `hft/ml/l2_all_us.py`, `scripts/l2_all_us.py`, tests `tests/test_l2_all_us.py`.
Artifacts: `artifacts/l2-all-us/` (git-ignored).

**Status: coverage only.** This section was committed before any return on the panel was
computed. The results table below is pending.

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

Pending: computed after this coverage section is committed.
