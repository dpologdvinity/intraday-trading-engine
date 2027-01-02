# Idea sprint 2: results (net issuance, release similarity, value, point-in-time universe)

Evaluation of the [pre-registered second idea sprint](specs/2026-12-31-idea-sprint-2-preregistration.md),
which follows the [first sprint](idea-sprint-results.md). This document covers four families on the
broad universe (493 names, `configs/sp500-2026-12-26.txt`), development years 2016-2022 only: D, net
share issuance (5 trials); E, press-release similarity (4 trials); F, value ratios (4 trials); and H,
a point-in-time universe re-test of the two ledger-passing signals (2 trials plus controls). Family I
(extended history) is pending and gets its own document when it is evaluated. The machine-learning
ranker on the point-in-time universe (family G) has its own record:
[point-in-time ML ranker results](ml-ranker-pit-results.md). The holdout (2023-2024) and the test years
were not read.

What was pre-registered: the rules, parameters, holds, controls, costs, statistics and pass rule.
Nothing in them changed after results existed, except the dated items listed under Disclosures.

## Method

- Statistics and costs exactly as the idea harness and `hft/ml/wave2.py` define them (as in sprint 1):
  entry-day cohorts, Sharpe scaled by sqrt(252/hold), 98.75% block-bootstrap interval, 3x costs, DSR at
  the running ledger count, CSCV PBO per family.
- Ledger rule: the interval of the mean excess over holding the same names has a positive lower
  bound, and 3x-cost net is positive. Gate for a holdout candidate: DSR at least 0.9 and family PBO
  below 0.5.
- Net is bp per trade; interval and excess are bp per trade over holding the same names; 3x is the
  mean of per-year 3x-cost means.
- Artifacts: `artifacts/sprint-d/`, `sprint-e/`, `sprint-f/`, `sprint-h/` (`summary.json`, plus
  `counts.json` or `coverage.json`).

## Family D: net share issuance

Five trials, all fail, PBO 0.32 (408 trials in the summary). Rule: rank by minus the 12-month change in
shares outstanding (repurchasers rank highest), from the EDGAR company facts.

| Variant | Trades | Net bp | Interval (excess) | 3x bp | Excess bp | Sharpe | DSR | Ledger rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| issuance-top25-h21 | 43,086 | +142.0 | -53 to +25 | +117.3 | -12.5 | 0.81 | 0.19 | fail |
| issuance-top50-h21 | 86,496 | +141.4 | -51 to +22 | +117.1 | -13.1 | 0.82 | 0.20 | fail |
| issuance-top25-h63 | 42,036 | +419.7 | -146 to +109 | +370.6 | -19.4 | 0.85 | 0.22 | fail |
| issuance-top50-h63 | 84,396 | +440.4 | -128 to +114 | +396.3 | +1.2 | 0.92 | 0.28 | fail |
| issuance+momentum-top25-h63 | 38,775 | +444.2 | -89 to +133 | +444.6 | +32.7 | 0.97 | 0.28 | fail |

Share series (`counts.json`): 453 of 493 names have a shares-outstanding series (492 have company
facts; SYY has none), 439 have a 12-month pair, 43 split events were adjusted (38 names), and 87 large
ratios with no matching split factor were kept (41 of them extreme, over 20x or under 0.05x, most
likely unit errors in the filings). A diagnostic control that restricts to plausible ratios reads
-16.8 bp excess (`summary.json` control `issuance-control-plausible-top25-h63`), so the unit errors do
not explain the result. The momentum control reproduces +198.4 bp excess and the holding control
-11.7 bp.

## Family E: press-release similarity

Four trials, all fail, PBO 0.006 (419 trials in the summary). Rule: cosine similarity of an
earnings-release text to the same company's previous release; buy when similarity is in the top
25% or 50% of releases over the prior 63 sessions (little change is good).

| Variant | Trades | Net bp | Interval (excess) | 3x bp | Excess bp | Sharpe | DSR | Ledger rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| sim-top25pct-h21 | 3,437 | +106.4 | -82 to +4 | +87.8 | -36.2 | 0.46 | 0.02 | fail |
| sim-top50pct-h21 | 6,668 | +119.8 | -73 to +11 | +100.3 | -27.8 | 0.58 | 0.04 | fail |
| sim-top25pct-h63 | 3,323 | +348.1 | -113 to +21 | +306.0 | -47.8 | 0.54 | 0.02 | fail |
| sim-top50pct-h63 | 6,435 | +382.6 | -82 to +20 | +338.4 | -32.4 | 0.62 | 0.04 | fail |

Counts (`counts.json`): 13,548 candidate 8-K filings were fetched with none missing; the 14,000-document
cap was not binding. They yielded 13,621 releases, of which 13,143 were scored across 478 names (the
478 unscored are each name's first release, which has nothing to compare to). Controls (not trials):
all releases at day 1 hold 21, -7.1 bp excess; the changers (bottom 25% similarity), +5.2 bp.
Neither passes.

### Key disclosure: the scored text was the cover page

The 8-K primary document that the fetcher retrieved is the cover page, not the EX-99.1 press release.
The similarity therefore measured filing boilerplate (median similarity about 0.96), not the content of
the release. The rule as pre-registered is closed on that evidence. It does not say whether release
text carries information: a fair re-test needs the exhibit text (one index fetch per accession plus
the exhibit, about 2.5 hours at the SEC rate limit; the estimate is from the run planning, not
measured here) under a new pre-registration.

## Family F: value ratios

Four trials, all fail, PBO 0.04 (403 trials in the summary). Hold 63, top 25.

| Variant | Trades | Net bp | Interval (excess) | 3x bp | Excess bp | Sharpe | DSR | Ledger rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| value-btm-top25-h63 | 42,450 | +568.5 | -216 to +514 | +519.2 | +129.4 | 0.75 | 0.15 | fail |
| value-ep-top25-h63 | 42,450 | +430.5 | -283 to +235 | +382.5 | -8.6 | 0.65 | 0.10 | fail |
| value-fcfp-top25-h63 | 42,450 | +531.1 | -103 to +308 | +487.6 | +92.0 | 0.94 | 0.29 | fail |
| value-value_composite-top25-h63 | 42,450 | +516.7 | -226 to +393 | +469.6 | +77.6 | 0.76 | 0.16 | fail |

Book-to-market and free-cash-flow yield have large positive point estimates, but the intervals
include zero by a wide margin and the yearly excess is negative in 2018 and 2019 for all four. Coverage (`counts.json`, names with at least 8 fiscal years): book equity 455, capex 312,
shares 419 (operating cash flow 454), out of 492 names with company facts.
The market capitalization construction (shares times unadjusted price) is split-safe by
construction; it is disclosed here because it depends on the family D share series and shares the
family D unit-error caveat.

## Family H: point-in-time universe

Question: how much of the broad-universe results survives when the universe is restricted to names
that were S&P 500 members on the date they are ranked. Membership was rebuilt from the public
constituent and change tables (`data/ml-broad/membership.json`). Two trials (momentum 126/21 top 10
hold 21; accruals top 25 hold 63) with masked (point-in-time) ranking, plus unmasked and
members-only-ranking controls.

Coverage of historical members by names that have bars in the data (`coverage.json`, members /
with bars, share):

| Year | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Members / with bars | 533 / 347 | 533 / 368 | 529 / 380 | 530 / 398 | 522 / 409 | 524 / 418 | 522 / 432 |
| Share | 0.65 | 0.69 | 0.72 | 0.75 | 0.78 | 0.80 | 0.83 |

The uncovered members are mostly delisted names, for which the data source holds no bars.

Data-quality handling: EXE and SN are excluded (EXE trades below $1 in a zero-volume stretch; SN
carries another company's pre-reassignment history). DOW is masked only over its 21 zero-volume
sessions after a fix round; SMCI is flagged but has no zero-volume member sessions. Date-added
overrides were applied for D, SRE and DD. Date-added values that could not be verified against a
second source: CPAY, D, EG, HWM, IQV, SRE, TROW, WTW.

Results as recorded (405 trials, PBO 0.0; `artifacts/sprint-h/run1-recorded-6f81fcb/`):

| Variant | Trades | Excess bp | Interval (excess) | Sharpe | DSR | Ledger rule |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| pit-momentum-126-21-top10-h21 (masked) | 8,169 | +26.9 | -107 to +156 | 0.61 | 0.07 | fail |
| pit-accruals-top25-h63 (masked) | 25,475 | +292.5 | +103 to +542 | 1.25 | 0.60 | pass |

| Control | Unmasked excess bp | Members-only ranking excess bp |
| --- | ---: | ---: |
| Momentum 126/21 top 10 hold 21 | +198.4 (pass) | +35.3 (fail) |
| Accruals top 25 hold 63 | +363.6 (pass) | +245.0 (pass) |

A post-fix re-run (407 trials in its summary, `artifacts/sprint-h/summary.json`, not recorded in the
ledger) reads +27.1 and +292.7 bp for the two variants, with the same pass and fail outcomes; its
members-only controls read +35.7 and +249.3.

### Reviewer decomposition of the unmasked momentum picks

This breakdown was produced in review and is not in the artifacts; the figures below are from the
review notes and have not been re-derived for this document. Of 15,930 unmasked momentum picks, 7,761
(49%) were not index members on the entry date, and they averaged +510 bp per pick against +178 bp
for the member picks:

| Non-member group | Picks | Mean bp per pick |
| --- | ---: | ---: |
| Future entrants (added later within 2016-2022) | 1,954 | +904 |
| 2023+ entrants | 4,610 | +414 |
| Between membership spells | 707 | +329 |
| Excluded names | 490 | +110 |

Reading: the broad-universe momentum result was mostly survivorship (choosing among names that later
entered the index). Accruals survives the mask with little change in the estimate (+292 versus +364
bp, interval still above zero).

Residual bias: 17% to 35% (one minus the share) of historical members per year have no bars (table above), and those are
delisted names. Their returns, often poor, are missing, so the masked numbers remain optimistic. No
statement here bounds that bias.

## What this means

- Sprint 2 adds no candidate. D, E and F fail the ledger rule in every variant.
- Family E tested boilerplate, not press releases; it is closed as pre-registered and open to a
  re-test only under a new pre-registration with exhibit text.
- The broad-universe momentum ledger rows (including the 126/21 lead and the control that reproduces
  it) are flagged survivorship-inflated. The live run reweights toward accruals at the 2027-01-05
  restructure, with momentum on probation.
- Accruals passes the ledger rule on a point-in-time universe (DSR 0.60), which is still below the
  0.9 gate. It remains a forward-paper-evidence signal, not a graduated one.
- Next lever: extended history (family I, pending), which adds years before 2016 so that the point-in-time
  signals can be tested on more than one market cycle.

## Decision

Nothing is frozen. The holdout and test years remain unopened. Families D and F are closed; family E
is closed as pre-registered; family H changes how existing results are read (momentum downgraded,
accruals retained).

## Disclosures

- `--record` ran once per family. Trial counts at record time differ per family (D 404, E 403, F 403,
  H 405) because the families were recorded sequentially against a growing ledger. The tables show
  each family's final summary, whose trial counts are higher (D 408, E 419, F 403, H 407).
- Family H figures in the results table are the recorded run; after a fix round (zero-volume masking
  for DOW) the family was re-run and the re-run values are reported separately and were not recorded.
- Family D: the 87 kept large ratios include 41 likely unit errors; the plausible-ratio control is a
  diagnostic, not a trial.
- Family E: see the cover-page disclosure.
- The decomposition of unmasked momentum picks is from review notes and is not backed by a committed
  artifact.
