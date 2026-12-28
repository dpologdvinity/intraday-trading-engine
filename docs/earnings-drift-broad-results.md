# Post-earnings drift on the broad universe: results

Evaluation of the [pre-registered rules](specs/2026-12-28-earnings-drift-broad-preregistration.md)
on 493 current S&P 500 names, 2016-2022 development years only. It extends
[experiment 22](earnings-drift-results.md), which used 60 stocks and a five-session hold.
Rule A buys at the day-1 open when the day-0 announcement return clears a threshold. Rule B
buys when the filings-based earnings surprise (seasonal EPS difference from SEC companyfacts,
z-scored over eight quarters) exceeds a threshold, entering at the matched 8-K. Holds are 5, 21
or 42 sessions, open to open. Net returns pay half-spread, a half-cent floor and 1 bp per side;
excess is net minus the gross equal-weight holding return over the same opens.

```bash
.venv/bin/python -m hft.ml.earnings_broad counts | audit | reproduce | run | summarize --record
```

Artifacts are in `artifacts/earnings-broad/`. The holdout (2023-2024) and test years were not read.

## Coverage, recorded before any return

| Item | Value |
| --- | ---: |
| Symbols requested / skipped | 493 / 0 |
| Names with 8-K Item 2.02 events | 492 |
| Development events 2016 / 2017 / 2018 | 1,883 / 1,870 / 1,899 |
| 2019 / 2020 / 2021 / 2022 | 1,932 / 2,020 / 1,977 / 2,007 |
| Development events, total | 13,588 |
| Companyfacts files (dual-class names share a CIK; one symbol had none) | 490 |
| Rule-B candidates (z > 1 with a matched 8-K) | 2,237 |

**Audit.** A seeded sample of 30 rule-B candidates was read against the filings: 29 matched,
1 unmatched, 0 unreadable. That is inside the pre-set threshold, so rule B enters at the 8-K.

**Reproduction.** Experiment 22's hold-5 rule on its 60 ML stocks gave +14.6 bp per trade
(777 trades) against +14.9, inside the 5 bp trigger. The code reproduces the predecessor.

The two bases differ. The +14.6 bp is experiment 22's per-trade statistic: every trade counts
equally, net minus the gross equal-weight benchmark. It is the pre-registered trigger
comparator. The matching control variant's summary shows +8.4 bp on the wave-2 per-entry-day
cohort basis, where each entry day's cohort mean counts once. That basis is used by every
scored table below. Days with many simultaneous events count once on the cohort basis and
many times per trade, so the two means differ.

## Ten variants

Trades are at 1x costs. Intervals are the 98.75% moving-block bootstrap interval of the pooled excess over holding on
the cohort basis (`hft/ml/wave2.py`). Every variant fails the
pre-registered rule and the DSR gate (trial count 350, PBO 0.45).

| Variant | Hold | Trades | Net bp | Interval | 3x net | Excess | Sharpe | DSR |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| A, threshold 0 | 5 | 6,920 | +37.9 | -30.3 to +18.7 | +15.2 | -6.0 | 0.63 | 0.06 |
| A, threshold 2% | 5 | 4,305 | +28.1 | -37.5 to +16.9 | +5.9 | -9.8 | 0.44 | 0.02 |
| A, threshold 0 | 21 | 6,904 | +164.6 | -49.4 to +54.1 | +140.4 | +2.7 | 0.65 | 0.06 |
| A, threshold 2% | 21 | 4,291 | +146.4 | -67.2 to +50.1 | +122.1 | -5.7 | 0.54 | 0.03 |
| A, threshold 0 | 42 | 6,774 | +283.5 | -78.0 to +53.6 | +251.3 | -12.2 | 0.61 | 0.05 |
| A, threshold 2% | 42 | 4,197 | +237.3 | -112.0 to +50.6 | +206.3 | -29.8 | 0.48 | 0.02 |
| B, z > 1 | 21 | 2,231 | +168.4 | -58.3 to +82.8 | +150.6 | +12.7 | 0.74 | 0.05 |
| B, z > 2 | 21 | 1,196 | +172.2 | -65.9 to +88.9 | +149.8 | +13.2 | 0.76 | 0.03 |
| B, z > 1 | 42 | 2,213 | +246.9 | -91.9 to +64.2 | +207.2 | -14.9 | 0.61 | 0.03 |
| B, z > 2 | 42 | 1,188 | +236.1 | -106.8 to +100.3 | +201.6 | -10.7 | 0.61 | 0.02 |

Net returns and 3x nets are positive, mostly because the stocks rose
over 2016-2022. Excess over holding the same names is within -29.8 to +13.2 bp per trade and
no interval excludes zero. The two best, rule B at hold 21, earn +12.7 and +13.2 bp of excess.

## Controls

| Control | Trades | Excess bp |
| --- | ---: | ---: |
| Every event, day-1 entry, hold 21 (no surprise) | 13,433 | +1.3 |
| Rule B z > 1, hold 21, entering at the 10-Q instead of the 8-K | 2,438 | -11.9 |

Buying every announcement matches holding. The 10-Q-entry twin, which has the filing
information but enters late, trails holding.

## Terciles (reported only)

Mean excess per trade by tercile of the signal, lowest to highest. Events without a day 0
or without a surprise value are not in the terciles.

| Signal | Edges | Low | Middle | High |
| --- | --- | ---: | ---: | ---: |
| Announcement return (4,467 each) | -1.5% / +1.8% | -21.4 bp | -21.9 bp | +3.6 bp |
| Filings surprise (3,368 each) | -0.03 / +0.52 | -29.6 bp | -40.1 bp | +8.8 bp |

Only the top tercile is near zero. The lower two lag holding, which is the miss side that
a long-only system cannot trade.

## What this means

On 493 large names over 2016-2022, the drift after the day-0 reaction cannot be told apart
from holding the same names, at holds of 5, 21 and 42 sessions. Longer holds add gross return
but no excess. The filings-based surprise does no better than the price reaction. The small
positive excess of rule B at hold 21 sits well inside its interval and ends at DSR 0.03-0.05.

## Decision

The earnings-drift lever is closed for long-only daily execution under these costs, for the
60-name test and the 493-name test. The miss side stays out of scope. Nothing was frozen or
deployed, and the holdout and test years remain unread.

## Disclosures

- **Development years only.** The 2023-2024 holdout and the test years were not read.
- **Survivorship.** The universe is today's S&P 500 constituents.
- **Benchmark.** Excess is against gross holding, which is stricter than a net benchmark.
- **Costs.** 5 bp default half-spread outside the 60-name ML universe, a half-cent floor and
  1 bp slippage per side.
- **8-K match.** The first Item 2.02 8-K after the quarter end. A preliminary-results 8-K can
  match ahead of the real release; the audit (29 of 30) covers this.
- **EPS source.** As-reported EPS comes from the later 10-Q. The stricter text match does not
  let a value continue a longer number.
- **Facts window.** `since` 2012 drops year-ago facts before 2012. Q4 differences come from
  10-K quarter-length facts.
- **Companyfacts manifest** covers the latest full-universe call. One symbol had no file.
- **52/53-week filers** can create duplicate quarter keys. Counting seasonal differences per
  CIK and quarter-end year gives more than four in 15 name-years (15 of 490 files) in
  2016-2022. The count is approximate. That is about 15 of roughly 3,400 name-years, a small share.
- **Ledger rows** carry signal `sleeve` with an idea cell starting `earnings` and the broad
  marker; the ledger parser accepts only registered signals.
- **Calendar.** `data/ml/calendar.json` was checked identical to the broad root's calendar.
- **Trials.** 350 at recording time. Two runs, before and after the final review fixes, gave
  identical results.
