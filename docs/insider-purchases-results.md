# Insider open-market purchases on the broad universe: results

Evaluation of the [pre-registered rules](specs/2026-12-28-insider-purchases-preregistration.md)
on 493 current S&P 500 names, 2016-2022 development years only. Rule A buys after any
qualifying Form 4 open-market purchase by an officer or director. Rule B keeps purchases by
"opportunistic" owners (Cohen, Malloy and Pomorski 2012: not a routine same-month trader in
each of the three preceding years). Rule C filters rule A to purchases of at least $100,000
(value) or to clusters of two owners across two filings within 5 sessions (cluster). Holds are 21
or 63 sessions, open to open. Entry is the open after the first session whose close is strictly
after the filing's EDGAR acceptance time. Net returns pay half-spread (or a half-cent floor) and
1 bp per side; excess is net minus the gross equal-weight holding return over the same opens.
The rules, controls and pass criteria were committed before any insider event was joined to a
price. Nothing changed after results existed, except the dated rulings under Disclosures.

```bash
.venv/bin/python scripts/insider_purchases.py download | fetch-form4 | counts | run | summarize
```

Artifacts are in `artifacts/insider/` (git-ignored). The holdout (2023-2024) and test years
were not read.

## Coverage, recorded before any return

Data: SEC Insider Transactions bulk files 2013q1-2022q4 (40 zips, kept local), 329,700 Form 4
filings for the 493 names, all 493 symbols mapped to a CIK through the SEC ticker map. EDGAR
acceptance times were fetched for every universe CIK (378,497 Form 4 rows).

| Item | Value |
| --- | ---: |
| Qualifying purchase filings, 2013-2022 | 6,088 |
| In the entry window (filed on or after 2015-12-01) | 4,698 |
| History only (2013-2015, used for the rule-B routine test) | 1,390 |
| Issuers with at least one qualifying purchase | 421 |
| Filings 2013 / 2014 / 2015 / 2016 / 2017 | 486 / 417 / 543 / 574 / 480 |
| 2018 / 2019 / 2020 / 2021 / 2022 | 602 / 614 / 675 / 712 / 985 |
| In-window owner-filings classifiable for rule B | 998 (601 routine, 397 opportunistic) |
| In-window owner-filings unclassifiable | 3,874 |
| Missing acceptance time | 0 of 4,698 (0.00%; stop threshold 1%, verdict OK) |

Purchase value per filing: minimum $1.09, p10 $2,311, p25 $19,956, median $95,275, p75
$350,063, p90 $1,057,204, maximum $420,742,190.

Timing counters: 56 events fall before the first 2016 session and are dropped (not entered a
month late), 4 fall past the data. The any-Form-4 control had 233,834 timed filings (2 missing
acceptance, 2,048 before the window); the sales control had 59,423 filings. 95,866 filings made
before 2015-12 are excluded from timing.

## Eight variants

Trades are at 1x costs. Intervals are the 98.75% moving-block bootstrap interval of the pooled
excess over holding on the cohort basis (`hft/ml/wave2.py`), in bp per trade. Trial count for the
deflated Sharpe is 368; PBO is 0.34 on the per-session basis. Every variant fails the ledger
rule (interval low above zero) and the DSR gate.

| Variant | Hold | Trades | Net bp | Interval | 3x net | Excess | Sharpe | DSR | Pass |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| A, any purchase | 21 | 3,336 | +178.9 | -67.1 to +135.9 | +155.2 | +24.3 | 0.68 | 0.08 | no |
| A, any purchase | 63 | 3,215 | +583.3 | -195.1 to +441.8 | +581.6 | +148.1 | 0.75 | 0.11 | no |
| B, opportunistic | 21 | 359 | +235.9 | -63.4 to +150.9 | +226.4 | +36.7 | 0.69 | 0.01 | no |
| B, opportunistic | 63 | 352 | +639.8 | -276.6 to +189.7 | +623.4 | +47.0 | 0.68 | 0.01 | no |
| C, value >= $100k | 21 | 1,944 | +136.7 | -96.7 to +23.0 | +127.1 | -41.3 | 0.49 | 0.02 | no |
| C, value >= $100k | 63 | 1,881 | +458.2 | -130.2 to +117.0 | +444.6 | -22.0 | 0.55 | 0.03 | no |
| C, cluster | 21 | 700 | +241.0 | -97.5 to +148.3 | +230.3 | +11.2 | 0.74 | 0.03 | no |
| C, cluster | 63 | 668 | +570.7 | -190.8 to +284.5 | +578.1 | +24.7 | 0.65 | 0.02 | no |

Net returns and 3x nets are large and positive because the stocks rose over 2016-2022. Excess
over holding the same names is between -41.3 and +148.1 bp per trade and every interval
straddles zero. The largest, rule A at hold 63, has DSR 0.11.

## Per-fold excess (bp per trade, reported only)

| Variant | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A, hold 63 | +53.9 | -44.7 | +123.0 | -91.4 | +34.8 | -200.6 | +1,230.1 |
| B, hold 63 | +6.3 | -64.7 | +191.3 | -202.4 | -266.2 | +55.6 | +883.9 |

Both best rows are one year. Rule A at hold 63 earns +1,230 bp in 2022; its other six folds sum
to -125 bp. Rule B at hold 63 earns +884 bp in 2022; its other six sum to -280 bp. Insiders
bought the 2022 drawdown and the names recovered within 63 sessions. That is one regime, not a
repeatable edge, and it is why the pooled mean looks positive while the interval does not.

## Controls (not trials)

| Control | Trades | Excess bp |
| --- | ---: | ---: |
| Any Form 4 filing, hold 21 | 77,440 | -6.5 |
| Insider sales, hold 21 | 41,471 | -6.8 |

Buying after every Form 4 matches holding. Sales also sit at about zero, as the literature
predicts; they carry no information for a long-only book.

## What this means

On 493 large names over 2016-2022, insider open-market purchases do not beat holding the same
names at holds of 21 or 63 sessions. Filtering for opportunistic owners, large values or
clusters does not help. The one large pooled excess comes from a single year and does not
survive the bootstrap. This agrees with the stated prior: the documented effect is strongest in
small caps and is weak or absent in the S&P 500.

## Decision

All eight variants fail the ledger rule (interval low above zero, 3x above zero, excess above
zero) and the allocator gate (DSR at least 0.9, PBO below 0.5). The insider lever is closed for
long-only daily execution under these costs. Nothing was frozen or deployed, and the holdout
and test years remain unopened.

## Disclosures

- **Development years only.** The 2023-2024 holdout and the test years were not read.
- **Survivorship.** Today's constituents are applied back to 2016. Every statistic is excess
  over equal-weight gross holding of the same names over the same opens, which removes most of
  the effect on the level.
- **Rule-B history.** Dated ruling 2026-12-28, after the final review: history uses only
  filings made strictly before the event (same-day filings are excluded conservatively), and is
  anchored on the purchase year and the earliest qualifying P line.
- **Rule-B coverage.** 3,874 of 4,872 in-window owner-filings are unclassifiable (fewer than
  three preceding years of trades), so rule B covers few filings (359 and 352 trades).
- **Shared CIKs** (GOOG/GOOGL, NWS/NWSA, FOX/FOXA) map to the first symbol in the symbols file.
- **Early events.** 56 early-January-2016 events are dropped rather than entered a month late.
- **Any-Form-4 control** covers filings with at least one Officer or Director owner.
- **CLI.** The flag `--insider-root` replaces the plan's `--root`.
- **Timing.** Acceptance semantics are identical to the earnings test: day 0 is the first
  session whose close is strictly after acceptance; entry is the next open.
- **Costs.** Per side the larger of half-spread and a half-cent floor, plus 1 bp; 5 bp default
  half-spread outside the ML universe.
- **Ledger rows** were recorded by `summarize --record`, which ran exactly once.
