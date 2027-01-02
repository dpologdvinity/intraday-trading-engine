# ML ranker on the extended panel 2013-2022 (family L1): results

Pre-registration: [docs/specs/2027-01-02-ml-ranker-extended-panel-preregistration.md](specs/2027-01-02-ml-ranker-extended-panel-preregistration.md).
Plan: [docs/plans/2027-01-02-ml-ranker-extended-panel.md](plans/2027-01-02-ml-ranker-extended-panel.md).
Issue #102. Code: `hft/ml/ranker_ext.py`, `scripts/ml_ranker_extended.py`; the panel, mask and
fundamentals loaders are family J's (`scripts/accruals_extended.py`), the MLP is family G's
(`hft/ml/ranker.py`). Data (`data/tiingo-long/`, `data/fsds/`) and artifacts
(`artifacts/l1-ranker/`) stay local.

**Verdict: pending.** The panel, feature and coverage sections below were committed before any
model was trained. The four trials and the controls run after that commit.

## Panel and features

- Family J's panel as its Amendment 1 used it: 611 symbols, bars 2009-01-02..2022-12-30 (2009 is
  warmup for the price features), the Amendment 1 identity verdicts, CIK map and FSDS fiscal
  tables, and family J's point-in-time mask (membership, identity, SIP exclusions, dead bars,
  sub-$1 member sessions). Nothing after 2022-12-30 is read.
- Training rows are point-in-time members with a bar on the session, 2010-2022: 1,230,540 rows.
  Scored rows are every panel name with a bar on the session (Amendment 1's tradable pool),
  2013-2022. The panel holds 1,507,823 rows.
- Non-members are scored but never trained on. Most of them are companies that joined the index
  later, so their returns carry survivorship.
- Picks: the 25 highest scores of the tradable pool per session, then the mask. This is Amendment
  1's trial construction with the model score in place of the accruals percentile, so the
  accruals control and the trials differ only in the score. A day holds fewer than 25 names when
  non-members rank high.
- Target: the 63-session (or 21-session) open-to-open return minus the point-in-time
  equal-weight holding return over the same window. The ranker's relevance label is the per-date
  quintile of the target. The MLP regresses the centred per-date rank.

Features (row d reads bars through d - 1 and filings usable on d: second session after the
filing, 548-day staleness, one CIK per symbol and year):

| feature | definition |
| --- | --- |
| `accruals`, `gp_a`, `roa`, `asset_growth` | the four `hft.ml.fundamentals` factors of the latest usable 10-K |
| `<factor>_pct` | per-date percentile of the factor among tradable names (at least 5 values) |
| `ret_21`, `ret_126` | close[d-1] / close[d-22] - 1 and close[d-1] / close[d-127] - 1 |
| `ret_21_skip5` | close[d-6] / close[d-27] - 1 |
| `vol_63` | standard deviation of daily close-to-close returns over rows d-63..d-1 |
| `low_max_21` | lowest low over rows d-21..d-1 divided by the highest high over the same rows |
| `dollar_volume_rank_63` | per-date percentile among tradable names of the mean close times volume over rows d-63..d-1 |

`low_max_21` follows the L1 text ("21-day low-to-max ratio"). Family G's feature of the same name
was the largest daily return. The GBM sees the 14 raw columns with missing values kept. The MLP
sees them winsorised at the training 1st and 99th percentiles, imputed with the training median
and z-scored, plus 14 missing indicators.

Model settings, fixed in the plan before any run:

- GBM: LightGBM 4.7.0 `lambdarank` with 400 rounds, depth 6 and learning rate 0.03. Every other
  parameter stays at its default, including 31 leaves, 20 rows per leaf and truncation level 30.
  Query groups are dates.
- MLP: 28 inputs, hidden layers of 128 and 64 with ReLU and dropout 0.2, Adam at 1e-3, at most 30
  epochs with early stopping on the last training year, batch 1,024, seeds 1 to 3 averaged, CPU.
- Ensemble: the mean of the GBM and MLP per-date percentiles.
- Null: the hold-63 GBM trained on targets permuted within each date.

### Coverage

| year | sessions | scored names a day (mean, min-max) | members a day (mean, min-max) | member rows | finite 63-session target | finite 21-session target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2010 | 252 | training only | 342 (342-342) | 86,184 | 86,184 | 86,184 |
| 2011 | 252 | training only | 349 (348-350) | 87,903 | 87,903 | 87,903 |
| 2012 | 250 | training only | 363 (362-364) | 90,750 | 90,750 | 90,750 |
| 2013 | 252 | 537 (532-543) | 371 (370-372) | 93,607 | 93,607 | 93,607 |
| 2014 | 252 | 547 (543-551) | 377 (376-378) | 95,000 | 94,984 | 95,000 |
| 2015 | 252 | 554 (551-559) | 390 (389-391) | 98,270 | 93,293 | 96,611 |
| 2016 | 252 | 455 (453-456) | 340 (328-347) | 85,669 | 85,669 | 85,669 |
| 2017 | 251 | 459 (455-462) | 358 (347-366) | 89,782 | 89,782 | 89,782 |
| 2018 | 251 | 465 (462-469) | 372 (366-379) | 93,345 | 93,345 | 93,345 |
| 2019 | 252 | 471 (469-473) | 385 (378-397) | 97,121 | 97,121 | 97,121 |
| 2020 | 253 | 476 (473-482) | 404 (397-409) | 102,087 | 102,087 | 102,087 |
| 2021 | 252 | 485 (482-486) | 415 (409-418) | 104,467 | 104,467 | 104,467 |
| 2022 | 251 | 487 (486-488) | 424 (418-432) | 106,355 | 79,278 | 97,310 |

- The member counts match family J's usable members after Amendment 1 (342 in 2010).
- In 2013-2015 the tradable pool holds about 165 non-members a day: snapshot members of other
  years and current constituents that were not yet members. From 2016 it holds 63 to 115 a day,
  current constituents outside the mask on that date, mostly later entrants.
- 2015 loses 63-session targets at the end of the year because names without SIP bars have no bars
  after 2015 (family J). 2022 loses them because no exit after 2022-12-30 is read.

Missing share among member rows (percent):

| feature | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `accruals` | 38 | 9 | 5 | 4 | 4 | 4 | 4 | 5 | 4 | 4 | 4 | 2 | 1 |
| `gp_a` | 65 | 46 | 42 | 43 | 42 | 43 | 45 | 44 | 44 | 43 | 43 | 42 | 44 |
| `roa` | 38 | 9 | 4 | 4 | 4 | 4 | 4 | 5 | 4 | 4 | 4 | 2 | 1 |
| `asset_growth` | 36 | 8 | 2 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 2 | 0 | 0 |
| `ret_126` | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| `vol_63` | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| `dollar_volume_rank_63` | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |

Each percentile column is missing exactly where its factor is. `ret_21`, `ret_21_skip5` and
`low_max_21` are missing on fewer than 0.5% of member rows in every year. `gp_a` is missing for
about 43% of members because many filers, banks and insurers among them, report neither revenue
and cost of revenue nor gross profit under the extracted tags. Fundamentals are thin in early 2010
because fiscal-2008 10-Ks predate XBRL.

Missing share among all scored rows 2013-2022, members and non-members (percent):

| feature | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `accruals` | 11 | 11 | 11 | 8 | 9 | 8 | 6 | 6 | 5 | 4 |
| `gp_a` | 45 | 45 | 46 | 44 | 44 | 44 | 43 | 42 | 43 | 44 |
| `roa` | 11 | 11 | 11 | 8 | 9 | 8 | 6 | 5 | 5 | 4 |
| `asset_growth` | 9 | 9 | 8 | 5 | 6 | 5 | 4 | 4 | 3 | 3 |
| `ret_126` | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 0 |
| `vol_63` | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| `dollar_volume_rank_63` | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 0 |

### Walk-forward

Each test year trains once on member rows from 2010-01-04 whose exit lies before the year's first
session, and is never refitted inside the year.

| test year | hold 63: training rows | hold 63: last training exit | hold 21: training rows | hold 21: last training exit | test rows (members) |
| --- | ---: | --- | ---: | --- | ---: |
| 2013 | 241,905 | 2012-12-31 | 257,193 | 2012-12-31 | 135,340 (93,607) |
| 2014 | 335,008 | 2013-12-31 | 350,632 | 2013-12-31 | 137,803 (95,000) |
| 2015 | 429,630 | 2014-12-31 | 445,506 | 2014-12-31 | 139,726 (98,270) |
| 2016 | 527,065 | 2015-12-31 | 543,503 | 2015-12-31 | 114,666 (85,669) |
| 2017 | 610,572 | 2016-12-30 | 628,438 | 2016-12-30 | 115,270 (89,782) |
| 2018 | 699,157 | 2017-12-29 | 717,820 | 2017-12-29 | 116,613 (93,345) |
| 2019 | 791,740 | 2018-12-31 | 810,894 | 2018-12-31 | 118,706 (97,121) |
| 2020 | 887,927 | 2019-12-31 | 907,688 | 2019-12-31 | 120,488 (102,087) |
| 2021 | 989,042 | 2020-12-31 | 1,009,483 | 2020-12-31 | 122,147 (104,467) |
| 2022 | 1,092,912 | 2021-12-31 | 1,113,760 | 2021-12-31 | 122,227 (106,355) |

## Results

Pending: the trials and controls run after this commit.

| row | trades | net | excess | CI low | CI high | 3x | Sharpe | DSR | ledger rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| trial `l1-gbm-top25-h63` | pending | | | | | | | | |
| trial `l1-gbm-top25-h21` | pending | | | | | | | | |
| trial `l1-mlp-top25-h63` | pending | | | | | | | | |
| trial `l1-ensemble-top25-h63` | pending | | | | | | | | |
| control: Amendment 1 accruals rule, hold 63 | pending | | | | | | | | |
| control: Amendment 1 accruals rule, hold 21 | pending | | | | | | | | |
| control: shuffled-target GBM, hold 63 | pending | | | | | | | | |
| control: point-in-time holding, hold 63 | pending | | | | | | | | |
| control: point-in-time holding, hold 21 | pending | | | | | | | | |

Rank IC per year, PBO and the verdict: pending.
