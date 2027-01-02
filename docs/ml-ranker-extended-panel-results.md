# ML ranker on the extended panel 2013-2022 (family L1): results

Pre-registration: [docs/specs/2027-01-02-ml-ranker-extended-panel-preregistration.md](specs/2027-01-02-ml-ranker-extended-panel-preregistration.md).
Plan: [docs/plans/2027-01-02-ml-ranker-extended-panel.md](plans/2027-01-02-ml-ranker-extended-panel.md).
Issue #102. Code: `hft/ml/ranker_ext.py`, `scripts/ml_ranker_extended.py`; the panel, mask and
fundamentals loaders are family J's (`scripts/accruals_extended.py`), the MLP is family G's
(`hft/ml/ranker.py`). Data (`data/tiingo-long/`, `data/fsds/`) and artifacts
(`artifacts/l1-ranker/`) stay local.

**Verdict: fail.** All four pre-registered trials fail the ledger rule: every 98.75% interval
includes zero, and no DSR exceeds 0.39 at 434 trials. PBO across the four is 0.28. The family J
Amendment 1 accruals rule, scored on the same dates with the same pick construction, beats every
learner (+227.8 bp excess per trade, interval +46.1 to +437.7). The GBM's rank IC is no better
than its own shuffled-target null. Per the pre-registration, the model lever on this data tier
stays closed and L2 uses the rule, not a learner, as its baseline. The panel, feature and
coverage sections below were committed (f3cb527) before any model was trained.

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

Entry-day cohorts 2013-2022, top 25 of the tradable pool then the point-in-time mask, 3x costs with
the half-cent floor on raw prices, 98.75% block-bootstrap interval of the excess per trade, DSR at
ledger trials + 4 = 434. Excess is the net return per trade minus the point-in-time equal-weight
holding return over the same window. Net, excess, interval and 3x are basis points per trade.

| row | trades | names a day | net | excess | CI low | CI high | 3x | Sharpe | DSR | ledger rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| trial `l1-gbm-top25-h63` | 34,056 | 14.0 | +493.4 | +137.0 | -51.2 | +331.3 | +439.4 | 0.87 | 0.39 | fail |
| trial `l1-gbm-top25-h21` | 31,709 | 12.8 | +175.1 | +50.0 | -17.9 | +122.7 | +150.8 | 0.81 | 0.32 | fail |
| trial `l1-mlp-top25-h63` | 33,928 | 14.0 | +450.9 | +94.5 | -83.9 | +310.0 | +404.1 | 0.79 | 0.30 | fail |
| trial `l1-ensemble-top25-h63` | 33,867 | 13.9 | +498.9 | +142.5 | -38.3 | +371.1 | +448.7 | 0.86 | 0.37 | fail |
| control: Amendment 1 accruals rule, hold 63 | 37,368 | 15.2 | +584.2 | +227.8 | +46.1 | +437.7 | +539.8 | 1.08 | 0.63 | pass |
| control: Amendment 1 accruals rule, hold 21 | 38,026 | 15.2 | +187.2 | +62.1 | -4.4 | +132.6 | +163.4 | 0.97 | 0.52 | fail |
| control: shuffled-target GBM, hold 63 | 35,519 | 14.6 | +401.3 | +44.9 | -80.6 | +185.8 | +352.8 | 0.81 | 0.32 | fail |
| control: point-in-time holding, hold 63 | 933,633 | 383.5 | +345.3 | -11.2 | -11.2 | -11.2 | +307.7 | 0.98 | 0.52 | fail |
| control: point-in-time holding, hold 21 | 954,999 | 383.5 | +113.9 | -11.2 | -11.2 | -11.2 | +90.1 | 0.84 | 0.36 | fail |

PBO (CSCV, per session, the four trials only): 0.28. Controls are not trials and are not in the
PBO or the trial count. The holding control's excess is its own entry and exit cost against the
gross holding benchmark, so its interval is a single point. A day holds fewer than 25 names
because non-members that rank high are removed by the mask, as in Amendment 1.

Reproduction check, run before any trial was scored: the Amendment 1 hold-63 rule on 2010-2022
reproduced its recorded summary exactly (51,961 trades, +183.8 bp excess, interval +42.2 to
+358.7, 3x +515.3, Sharpe 1.03).

Excess per trade by test year (bp):

| trial | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `l1-gbm-top25-h63` | +132 | +0 | -286 | +435 | +203 | -152 | +128 | +728 | +529 | -515 |
| `l1-gbm-top25-h21` | +34 | +46 | -39 | +175 | +1 | -39 | +111 | +207 | +79 | -89 |
| `l1-mlp-top25-h63` | -259 | +77 | -317 | +412 | -57 | +101 | +202 | +905 | +57 | -274 |
| `l1-ensemble-top25-h63` | -176 | +87 | -308 | +513 | +74 | +104 | +207 | +920 | +232 | -359 |

### Rank IC per year

Mean per-date Spearman correlation of the score with the hold's excess target over member rows of
the test year. The accruals rule's score is one minus its accruals percentile, on rows with a
value. "On accruals rows" restricts a model to the rows the rule scores.

| score | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GBM h63 | -0.053 | +0.014 | -0.022 | +0.065 | +0.020 | +0.054 | +0.023 | +0.168 | +0.028 | -0.062 | +0.026 |
| GBM h63, accruals rows | -0.055 | +0.009 | -0.033 | +0.065 | +0.016 | +0.053 | +0.030 | +0.170 | +0.031 | -0.065 | +0.024 |
| GBM h21 | -0.010 | +0.003 | -0.040 | +0.052 | +0.002 | +0.033 | +0.042 | +0.087 | +0.036 | -0.054 | +0.016 |
| MLP h63 | -0.100 | +0.072 | -0.032 | +0.017 | -0.026 | +0.078 | +0.020 | +0.099 | +0.044 | +0.036 | +0.021 |
| ensemble h63 | -0.089 | +0.054 | -0.029 | +0.046 | -0.008 | +0.078 | +0.026 | +0.153 | +0.045 | -0.016 | +0.027 |
| shuffled-target GBM h63 | +0.040 | -0.027 | -0.043 | +0.080 | +0.020 | +0.007 | +0.007 | +0.131 | -0.014 | -0.027 | +0.019 |
| accruals rule h63 | -0.001 | +0.035 | -0.005 | -0.039 | -0.004 | +0.081 | -0.006 | +0.030 | +0.006 | +0.009 | +0.011 |
| accruals rule h21 | -0.007 | +0.033 | -0.014 | -0.015 | +0.000 | +0.039 | +0.004 | +0.015 | +0.001 | +0.010 | +0.007 |

- The models' pooled IC (+0.016 to +0.027) is above the accruals rule's (+0.011), but the GBM trained
  on labels permuted within each date reaches +0.019. A function of these features fitted to noise
  already correlates with the target, mostly in 2016 and 2020. The learned part of the GBM's IC
  is about +0.007, inside year-to-year noise.
- Higher IC over the whole member cross-section does not translate into better top-25 picks: the
  rule's top names earn +227.8 bp excess, the best learner +142.5.
- The GBM's largest gain shares are dollar-volume rank (15%) and 63-day volatility (14%), then the
  gross-profit and accruals percentiles (10% and 9%). The h21 GBM leads with volatility (14%).
- The MLP's best epoch is the second (index 1) in 27 of 30 fits and the third in the other
  three: validation error rises after one or two passes, so the network learns little beyond a
  near-linear fit.

### Disclosures

- The first training run was killed by a session restart while the MLP was in its 2019 fold. The
  GBM h63, GBM h21 and shuffled runs had finished and were kept. The MLP writes nothing until all
  folds finish, so it was rerun from scratch.
- The MLP reruns on this host were starved of CPU by unrelated jobs (load near 40 on 10 cores;
  OpenMP threads made it worse). The scored MLP was trained on a Colab T4 GPU
  (`train-mlp --device cuda`, same code commit, hyperparameters, seeds, panel and walk-forward),
  not on the CPU as the plan said. GPU arithmetic is not bit-identical to CPU, so the MLP scores
  may differ from a CPU run in the last digits. No CPU MLP output was scored or kept.
- `train-mlp --years` and `merge-mlp` were added to split folds across processes. A test shows the
  merged parts equal one full walk-forward. A merge refuses parts that differ in device, thread
  count or panel checksum, and it refuses to leave any 2013-2022 row without a score. The scored
  run did not use them.
- The MLP's fit rows end before year Y-1, which is kept for early stopping. The scored MLP for
  year Y therefore never trains on Y-1, one year less than the GBM.
- The MLP's scaler (winsorising bounds, medians, means and deviations) is fitted on all training
  rows of the fold, including the Y-1 validation rows. This touches only early stopping, not
  the test year. It is kept as run and not refitted.
- The `_pct` columns and `dollar_volume_rank_63` are percentiles over the tradable pool, which
  includes non-members, mostly later entrants. Ranking among members only would remove that
  influence. Training rows and picks are members only.
- The shuffled null permutes targets within each date across members and scored non-members
  together, then trains on member rows, as the real models do.
- Targets are missing, and the rows dropped from training, when the exit has no valid trade (no
  open or cost on the exit day). This is inherited from family J's harness.
- `run` checks that the panel's member flags equal the point-in-time mask and that every model
  scores every 2013-2022 row before any trial is scored. A rerun with these checks reproduced
  the table above exactly.
- Nothing after 2022-12-30 was read. The holdout and test years stay unread. Ledger rows are
  recorded once by the controller (`summarize --record`), not by this run.

## Reproduce

```bash
taskset -c 0-3,6-9 .venv/bin/python scripts/ml_ranker_extended.py features
taskset -c 0-3,6-9 .venv/bin/python scripts/ml_ranker_extended.py train-gbm --model gbm-h63
taskset -c 0-3,6-9 .venv/bin/python scripts/ml_ranker_extended.py train-gbm --model gbm-h21
taskset -c 0-3,6-9 .venv/bin/python scripts/ml_ranker_extended.py train-gbm --model shuffled-h63
.venv/bin/python scripts/ml_ranker_extended.py train-mlp --device cuda   # or --threads 1 on CPU
taskset -c 0-3,6-9 .venv/bin/python scripts/ml_ranker_extended.py run
.venv/bin/python scripts/ml_ranker_extended.py summarize --expected 4
```
