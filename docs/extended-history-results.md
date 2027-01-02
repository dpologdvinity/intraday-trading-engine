# Extended history: momentum on a survivorship-reduced 2001-2022 panel (results, 2026-12-31)

Evaluation of the [pre-registered extended-history test](specs/2026-12-31-extended-history-preregistration.md),
family I of the second [idea sprint](idea-sprint-2-results.md). Two momentum rules from the
[idea ledger](research/idea-ledger.md) were re-scored under point-in-time S&P 500 membership over 22
yearly folds (2001-2022), on a panel that stitches free Kaggle daily bars for 2000-2015 to the SIP bars
from 2016. Both rules fail the pre-registered rule, so momentum is retired from the live paper run, as
that rule prescribes. The two ledger rows are dated 2027-01-01 (UTC) and their idea names end in
`pit-long`. The holdout (2023-2024) and the test years were not read; the long panel holds no file after
2022.

What was pre-registered: the two rules, the controls, the costs, the statistics and the pass rule.
Nothing in them changed after results existed. Implementation facts that differ from the
pre-registration text are listed under Disclosures.

## Question

The broad-universe momentum rows were measured on seven development years (2016-2022) and on today's
S&P 500 names. The [point-in-time re-test](idea-sprint-2-results.md#family-h-point-in-time-universe)
cut the 126/21 top-10 excess from +198 bp to +27 bp. The pre-registration argues that seven years cannot
separate a Sharpe-1.2 rule from the best of 400 trials, so this test adds fifteen earlier years
(2001-2015, including 2002 and 2008) without adding rules. Does 126/21 momentum earn a positive excess
over holding the same point-in-time members across 22 years, with a deflated Sharpe ratio (DSR) that can
reach the 0.9 gate?

## Data

All downloads are free and stay local: `data/kaggle-history/` is git-ignored and nothing from it is
committed.

- **Prices 2000-2015.** Kaggle `borismarjanovic/price-volume-data-for-all-us-stocks-etfs` (CC0, 7,195
  stock files, downloaded 2026-12-31), daily bars through 2017-11-10, adjusted for splits and dividends
  as of that date.
- **Prices 2016-2022.** The existing `data/ml-broad` SIP bars of the 493 current constituents.
- **Stitching.** Kaggle rows through 2015-12-31, SIP rows from 2016-01-04. The overlap 2016-01-04 to
  2017-11-10 (470 shared sessions, with no session present in only one of the two calendars) checks the
  two sources: a name passes when the close ratio stays within 1% of its aligned level on at least 95% of
  at least 100 shared sessions, with up to three one-day level steps (spin-offs, special dividends)
  aligned. Kaggle prices are multiplied by the ratio at the seam so the adjusted series is continuous;
  the unscaled Kaggle close stands in for the traded price before 2016, as pre-registered.
- **Stitching outcome.** Five names failed the check, so their Kaggle history is not used and they have
  SIP bars from 2016 only: BNY, COR, DD, DOC and JCI. 25 names matched the Kaggle file of a different
  ticker through their price series (for example META with `fb`, BKNG with `pcln`, RTX with `utx`).
  One duplicate history is dropped (EXE's Kaggle file is the same history as CHK's, which keeps it). In
  all, 48 of the 493 current names have no Kaggle history in the panel (recent listings, names whose
  file did not match, the five failures and EXE). 23 Kaggle dates that were not exchange sessions were
  dropped. The built panel has 662 symbols and 15,353 daily rows; its calendar starts in
  1962, which serves only as warm-up history.
- **Membership 2000-2015.** Yearly SPY holdings snapshots (Kaggle
  `devaangbarthwal/s-and-p-500-holdings-and-weights-spy-2000-2024`, CC0, holdings as of September 30,
  about 500 rows a year). Each snapshot lists a company under its current or successor ticker. 312
  snapshot rows were rejected: 293 whose company does not resemble the latest company listed under the
  ticker (an acquired company under its acquirer's ticker) and 19 without a ticker.
- **Membership 2016-2022.** The Wikipedia-derived intervals of [family H](idea-sprint-2-results.md#family-h-point-in-time-universe).
- **Membership lag.** A name is a member for the whole calendar year of each snapshot that lists it. A name
  that joined between January and September is therefore a member from January 1 (up to nine months
  before it joined), and a name that joined in the last quarter is a member from January 1 of the next
  year (up to three months late). The pre-registration described the lag as up to twelve months late and
  as biasing against momentum. The implemented rule also lets momentum pick some names before they joined,
  so this document does not assume a direction.
- **Masks.** EXE and SN are excluded entirely (traded close below $1 in the SIP years, the sprint 2 rule).
  Dead bars are masked (a zero-volume stretch plus 20 sessions: DOW, 21 member sessions). Before 2016 a
  member session with a split-adjusted close below $1 is masked instead of the whole name (13 symbols, 240
  sessions, 203 of them AAPL), because split-adjusted prices would otherwise drop names that split later.

### Coverage

Recorded before any return: `coverage.json` was written before any variant directory in the artifacts.
Share is usable members over snapshot company rows for 2000-2015 and over member tickers for 2016-2022.

| Year | Snapshot rows | Rejected rows | Member tickers | With usable bars | Share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2000 | 499 | 48 | 359 | 221 | 0.44 |
| 2001 | 500 | 38 | 369 | 239 | 0.48 |
| 2002 | 500 | 28 | 386 | 254 | 0.51 |
| 2003 | 500 | 25 | 390 | 262 | 0.52 |
| 2004 | 500 | 24 | 394 | 265 | 0.53 |
| 2005 | 500 | 23 | 398 | 300 | 0.60 |
| 2006 | 500 | 22 | 406 | 310 | 0.62 |
| 2007 | 500 | 21 | 408 | 320 | 0.64 |
| 2008 | 499 | 18 | 410 | 333 | 0.67 |
| 2009 | 500 | 15 | 414 | 343 | 0.69 |
| 2010 | 500 | 12 | 421 | 353 | 0.71 |
| 2011 | 500 | 10 | 424 | 358 | 0.72 |
| 2012 | 499 | 7 | 429 | 371 | 0.74 |
| 2013 | 500 | 7 | 431 | 378 | 0.76 |
| 2014 | 503 | 8 | 435 | 384 | 0.76 |
| 2015 | 505 | 6 | 444 | 401 | 0.79 |
| 2016 | - | - | 533 | 347 | 0.65 |
| 2017 | - | - | 533 | 368 | 0.69 |
| 2018 | - | - | 529 | 380 | 0.72 |
| 2019 | - | - | 530 | 398 | 0.75 |
| 2020 | - | - | 522 | 409 | 0.78 |
| 2021 | - | - | 524 | 418 | 0.80 |
| 2022 | - | - | 522 | 432 | 0.83 |

Survivorship is reduced, not removed. The uncovered members are mainly names that were acquired, merged
or delisted before 2017, or that sit under a successor ticker, and the price source has no file for
them (110 of its 7,163 non-empty stock files end before November 2017, counted from the downloaded
files). In 2000, 54 of the 221 usable members are not in
today's 493-name list (derived from the built panel; not stored in `coverage.json`). 2,460 of the 7,195
stock files start on 2005-02-25, which is consistent with the step in coverage between 2004 and 2005.

## Rules, costs and statistics

- **Rules (2 trials).** Momentum with a 126-session lookback that skips the latest 21 sessions, scored from
  closes before the entry session; equal-weight entry at the open; exit at the open 21 or 63 sessions
  later. Trial 1 buys the top 10 and holds 21 sessions; trial 2 buys the top 25 and holds 63. The top
  names are ranked over the whole panel first and only point-in-time members that pass the masks are kept,
  so a day can hold fewer names than the rule allows.
- **Benchmark.** Equal-weight holding of the masked names over the same sessions, before costs.
- **Costs.** Per side, the larger of the name's half-spread and half a cent at the traded price, plus 1
  bp. The names in the ML universe keep their estimated half-spreads and every other name gets 5 bp. The 3x
  check multiplies both sides.
- **Statistics.** 22 folds by calendar year 2001-2022 (2000 is warm-up). The Sharpe ratio is that of the
  entry-day cohort series scaled by the square root of 252 over the hold. The interval is a 98.75%
  moving-block bootstrap (blocks of the larger of 3 and the hold, seed 0) of the pooled excess over
  holding. The 3x figure is the mean of the per-year 3x-cost means. The DSR uses 421 trials, which is the
  419 ledger trials present at record time plus these two.
- **Pass rule.** The interval's lower bound above zero, the 3x mean above zero and the mean excess above
  zero (pooled, with no per-year 3x requirement). A candidate also needs DSR at least 0.9. The
  probability of backtest overfitting (PBO) is not estimable from two variants; the script prints 0.08
  over the two rows, which is not interpretable and was not used.

## Results

Net is bp per trade (the mean of the cohort series). The interval and the excess are bp per trade over
holding the same masked names. Controls are scored and reported but are not trials: they carry no ledger
rows, and their DSR uses the same 421 trials on their own days.

### The two trials

| Variant | Trades | Net bp | Interval (excess) | 3x bp | Excess bp | Sharpe | DSR | Ledger rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `momentum-126-21-top10-h21-pit-long` | 28,019 | +162.6 | -21.0 to +137.9 | +139.5 | +54.7 | 0.64 | 0.50 | fail |
| `momentum-126-21-top25-h63-pit-long` | 77,791 | +342.9 | -98.1 to +170.8 | +318.1 | +40.4 | 0.56 | 0.35 | fail |

Both fail: the interval's lower bound is below zero (-21.0 and -98.1 bp) and the DSR is far under the 0.9
gate (0.50 and 0.35). The point estimates are positive, the 3x means are positive, and the excess is
positive in 13 of 22 years for the top-10 rule and in 11 of 22 for the top-25 rule, but the yearly values
run from -238 to +329 bp and from -519 to +426 bp, so 22 years do not separate the estimate from zero.
The net return is negative in 5 years for the top-10 rule (2001, 2002, 2008, 2011, 2018) and 6 for the
top-25 rule (2002, 2007, 2008, 2011, 2015, 2018).

### Controls (not trials)

| Control | Trades | Net bp | Interval (excess) | 3x bp | Excess bp | Sharpe | DSR | Ledger rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Holding every masked name, hold 21 | 1,887,436 | +93.2 | -11.6 to -11.5 | +69.6 | -11.6 | 0.60 | 0.41 | fail |
| Top 10, hold 21, 2001-2015 only | 18,832 | +163.4 | -25.2 to +167.7 | +140.3 | +68.8 | 0.64 | 0.29 | fail |
| Top 25, hold 63, 2001-2015 only | 51,678 | +284.7 | -152.9 to +183.4 | +261.2 | +17.8 | 0.44 | 0.10 | fail |
| Top 10, hold 21, 2016-2022 only | 9,187 | +160.9 | -99.4 to +149.3 | +137.9 | +24.6 | 0.66 | 0.10 | fail |
| Top 25, hold 63, 2016-2022 only | 26,113 | +472.1 | -112.4 to +285.1 | +439.9 | +90.6 | 0.96 | 0.31 | fail |
| Top 10, hold 21, unmasked current constituents | 55,114 | +213.1 | +22.4 to +150.8 | +189.1 | +84.8 | 0.93 | 0.91 | pass |
| Top 25, hold 63, unmasked current constituents | 136,742 | +502.8 | -3.9 to +253.1 | +476.1 | +127.7 | 0.86 | 0.85 | fail |
| Top 10, hold 21, ranked among members only | 55,102 | +124.5 | -35.0 to +75.0 | +101.2 | +19.7 | 0.61 | 0.44 | fail |
| Top 25, hold 63, ranked among members only | 136,483 | +328.8 | -88.5 to +127.8 | +303.2 | +26.4 | 0.62 | 0.45 | fail |

- **Holding.** Holding every masked name for 21 sessions returned +93.2 bp net of costs per hold. Its
  excess of -11.6 bp is the mean round-trip cost.
- **Sub-periods.** The 2001-2015 controls read +68.8 bp (top 10) and +17.8 bp (top 25); the 2016-2022
  controls read +24.6 and +90.6 bp. All four intervals include zero. The 2016-2022 top-10 value agrees
  with family H's +26.9 bp (8,169 trades, against 9,187 here on a larger panel).
- **Ranking among members only.** Ranking only the masked names (always 10 or 25 per day) reads +19.7 and
  +26.4 bp with DSR 0.44 and 0.45, so the fail does not depend on ranking over the whole panel first.
- **Unmasked current constituents.** The only passing series applies the same rules to the 493 names that
  are in the index today (top 10: +84.8 bp, interval +22.4 to +150.8, DSR 0.91; top 25: interval -3.9 to
  +253.1, DSR 0.85, fail). That is survivorship by construction. It is the comparison the pre-registration
  asked for, not a candidate. Split by period (day-weighted from the per-year files), its top-10 excess is
  +38.2 bp in 2001-2015 and +185.8 bp in 2016-2022 (top 25: +58.7 and +281.0 bp), against +68.8 and
  +24.6 bp under the mask. The survivorship gap sits almost entirely in 2016-2022, the period of the
  broad-universe result (+198.4 bp on the same 493 names). The masked values equal the two sub-period
  controls exactly, which checks the weighting.

### Excess by year

Excess over holding the masked names, bp per trade, by entry year (`summary.json`, `fold_excess_bp`).

| Year | Top 10, hold 21 | Top 25, hold 63 |
| --- | ---: | ---: |
| 2001 | -127 | +76 |
| 2002 | -93 | -214 |
| 2003 | +240 | +402 |
| 2004 | +214 | +318 |
| 2005 | +210 | +426 |
| 2006 | -76 | -264 |
| 2007 | +142 | -52 |
| 2008 | +20 | -379 |
| 2009 | -105 | -217 |
| 2010 | +329 | +78 |
| 2011 | -238 | -519 |
| 2012 | +245 | +285 |
| 2013 | +200 | +384 |
| 2014 | -84 | -2 |
| 2015 | +156 | -54 |
| 2016 | +108 | +186 |
| 2017 | +176 | +302 |
| 2018 | -229 | -123 |
| 2019 | -22 | -5 |
| 2020 | +116 | +187 |
| 2021 | -55 | -242 |
| 2022 | +77 | +408 |

## Review disclosures

A code review of the branch found the four items below. Figures marked "re-derived" were recomputed for
this document with a read-only scratch script that calls the repository's own mask and momentum code on
the built panel (development years only); the script is not committed. Figures marked "review" come from
the review notes and were not re-derived.

### 1. Ticker reuse by acquirers puts wrong-company bars into the member set

The holdings snapshots list each company under its current or successor ticker. `snapshot_membership`
accepts a row when its company resembles the latest snapshot company listed under the same ticker. When no
later snapshot lists a genuine company under that ticker, the anchor is the acquired company itself, the
row is accepted, and the ticker becomes a member for those years while its bars come from the Kaggle file
of that ticker, which holds the later ticker holder's prices. The branch for symbols without SIP bars has
no identity check at all. Examples, checked against the holdings files and the built membership (snapshot
company, member years): MRVL (QLogic, 2001-2010), FANG (QEP Resources, 2010-2014; its price file starts
2012-10-12), TEVA (Watson, Barr, Cephalon, 2000-2012), AVT (Thermo Electron, 2000-2007), NXST (Tribune,
2000-2007), FLEX (Solectron, 2000-2007), UNFI (Supervalu, 2000-2011), AZN (Alexion, 2012-2015), BTI
(Reynolds, 2002-2015), ZBRA (Symbol Technologies, 2001-2006) and TT (American Standard, 2002-2007, on the
Ingersoll-Rand file). The review counted 23 or more affected tickers.

Measured share: these 11 tickers account for 702 of the 20,248 masked top-10 picks (3.5%) and 1,655 of the
55,976 masked top-25 picks (3.0%) in 2000-2015 (re-derived; the counts include the 2000 warm-up year,
which no fold scores). The review counted 717 (3.5%) and 1,745 (3.1%) over all affected tickers. The
largest years for the top-10 rule are 2007 (185 of 844 masked picks), 2002 (124 of 2,019), 2003 (99 of
2,029) and 2013 (95 of 1,057). The review judged that removing these picks cannot lift the interval lower
bounds (-21.0 and -98.1 bp) above zero; that was not re-run. The direction of the effect on the excess is
not known. Follow-up: [issue #82](https://github.com/dpologdvinity/intraday-trading-engine/issues/82)
(overlaps the ticker-reuse part of #63).

### 2. Pre-2016 traded prices are look-ahead adjusted

The Kaggle closes are adjusted as of 2017-11-10, and before 2016 they stand in for the traded price behind
the half-cent floor, as pre-registered. A name that split later has an adjusted price below the price it
traded at, so its floor is too high: AAPL's split-adjusted close is 0.91 in March 2003, a floor of 55 bp
(those sessions are masked by the $1 rule instead). A name that reverse split later has an adjusted price
above the price it traded at, so its floor is too low: the split-adjusted close of C on 2009-03-05 is 9.89,
a floor of 5.1 bp (re-derived), against a traded price near 1.03, a floor of 48.5 bp (review; AIG is the
review's second example). Measured on the scored trades (re-derived), the floor adds on average 1.35 bp per
round trip to the top-10 trades in 2001-2015 and 0.11 bp in 2016-2022, and 0.99 and 0.07 bp to the top-25
trades. Among picks with the 5 bp default spread the mean half-spread used is 5.40 bp in 2001-2015 and 5.00
bp in 2016-2022 (top 25: 5.27 and 5.00). The review reported 5.48 bp and +0.97 bp per round trip for the
top-10 rule (+0.72 bp for the top-25 rule); those are of the same size and were not reproduced exactly.
The error has both signs and its size is not known, but the whole floor add-on (about one basis point
per round trip) is small against excess values of +54.7 and +40.4 bp, so it does not change a fail.

### 3. Picks are ranked over the whole panel, then masked

Many top-ranked names are not members on the entry date (the review describes them as future index
entrants) and the mask drops them. It removed 6.9% (2004) to
70.5% (2010) of a year's top-10 picks and 6.5% (2004) to 67.0% (2007) of the top-25 picks (re-derived; a
review note gave a range starting at 18%, which does not reproduce because 2004 removes only 6.9%). In
2006-2015 it removed 57.0% to 70.5% of the top-10 picks, so the top-10 rule held 3.0 to 4.3 names per
active day in those years (from the per-year trade and day counts in the artifacts). Almost all removed
picks are non-members: the low-price and dead-bar masks together removed no top-10 pick and one top-25 pick
(2010) (re-derived). The pre-registration does not say whether ranking comes before or after the mask. The
trials follow the family H convention (rank first, then mask); the control that ranks among members only
covers the other reading and also fails (interval -35.0 to +75.0 bp for the top-10 rule, DSR 0.44).

### 4. Stitching, masks and the DSR

- The stitching follows the pre-registered check (median ratio, 1% on 95% of at least 100 sessions, up to
  three aligned steps); the five names that failed keep SIP bars only (see Data). Its effect on the
  cost floor is item 2.
- The pre-2016 $1 mask removed 240 member sessions in 13 symbols and the dead-bar mask 21 sessions
  (`coverage.json`). As item 3 notes, none of them removed a would-be top-10 pick.
- The DSR counts the 5,452 (top 10) and 5,471 (top 25) cohort days as independent observations, although
  consecutive cohorts share 20 and 62 of their sessions. That overstates the number of independent
  observations, so the reported DSR is if anything too high, and the fail does not depend on it. This is
  the harness convention used for every ledger row.

## Limitations

- **Survivorship is reduced, not removed.** Usable bars exist for 44% of the snapshot rows in 2000 and 79%
  in 2015, and for 65% of the member tickers in 2016 and 83% in 2022. The uncovered members are mainly
  acquired, merged or delisted names whose returns, often poor, are missing, so the masked numbers remain
  optimistic. Nothing here bounds that bias.
- **Membership is annual.** Snapshot dates misplace joins and leaves by up to nine months early or three
  months late, and the ticker-reuse defect adds wrong-company member years (item 1).
- **Costs are an estimate.** A 5 bp default half-spread is applied to names outside the ML universe,
  including in 2001, when quotes were not fully decimal (flagged in the pre-registration). The pre-2016
  price floor is look-ahead adjusted (item 2).
- **Two rules, one history.** Only the two pre-registered rules were scored. The sample is one 22-year US
  large-cap history with a few dominant years (yearly excess runs from -519 to +426 bp), and PBO is not
  estimable.
- **Total returns.** Returns include dividends throughout (the Kaggle closes and the SIP bars are both
  adjusted), so the excess is comparable and the net levels are total returns (see Disclosures).

## Decision

Nothing is frozen, and the holdout and test years remain unopened. Both trials fail the pre-registered
ledger rule, and the pre-registration states the consequence: a fail on the longer sample retires momentum
from the live run. Therefore:

- The 2027-01-05 restructure of the live paper run becomes accruals and the fallback sleeve only. The
  126/21 alignment configuration is moot. Momentum does not return to the real run on this evidence.
- The account-2 standalone momentum bot continues as forward evidence only, since forward data has no
  survivorship bias. Nothing here predicts its result.
- This result does not show that momentum has no edge. The top-10 interval still contains values up to
  +138 bp per trade. It shows that the free, survivorship-reduced data available cannot demonstrate one:
  the only passing series is the unmasked control, which is survivorship by construction.
- Follow-ups: [issue #82](https://github.com/dpologdvinity/intraday-trading-engine/issues/82) (wrong-company
  bars; re-run as a disclosed sensitivity check, with the ledger rows unchanged). Family J, low accruals on
  an extended panel, is [pre-registered separately](specs/2026-12-31-accruals-extended-panel-preregistration.md)
  and reads the same yearly SPY snapshots for 2010-2015, so issue #82 applies to its membership unless its
  build handles successor tickers.

## Disclosures

- `--record` ran once. The ledger rows carry 421 trials, the 419 ledger trials at record time plus these
  two, and the summary's `trials` field is 421.
- The pre-registration assumed split-adjusted but not dividend-adjusted Kaggle prices and therefore price
  returns for 2000-2015. The files are adjusted for splits and dividends as of 2017-11-10 (AAPL closes at
  101.44 on 2016-01-04 in the file against a traded 105.35). Pre-2016 returns are total returns, like the
  SIP bars, for the rules and the benchmark alike, and the overlap check is a constant-ratio check.
- The overlap check aligns up to three one-day ratio steps (spin-offs and special dividends that the two
  sources adjust differently), and 25 renamed names are matched to a Kaggle file by price series. Both go
  beyond the pre-registration's "after split alignment". The pre-registration also said that names failing
  the check are excluded; the five that fail keep their SIP bars instead, so their pre-2016 member years
  have no bars.
- The sprint 2 $1 identity rule excludes whole names only in the SIP years (EXE, SN). Before 2016 it
  masks sessions instead, because split-adjusted closes would otherwise drop names that split later
  (AAPL).
- Entries whose exit falls after the last development session (2022-12-30) are dropped and never priced
  from later data: 73 top-10 and 949 top-25 picks (`late_exits` in the per-year files). Another 13 and
  133 picks had no tradable open or cost.
- The ranked-among-members controls were not in the pre-registration's control list. They mirror family H,
  are not trials and carry no ledger rows.
- The membership lag is described in Data. The pre-registration's statement that it biases against momentum
  is not relied on.
- Artifacts: `artifacts/sprint-i/` (`summary.json`, `comparison.json`, `coverage.json` and one directory
  per variant, git-ignored). Reproduce with `scripts/sprint_long_history.py` (`download`, `build`,
  `coverage`, `run`, `summarize`); never pass `--record` again.
