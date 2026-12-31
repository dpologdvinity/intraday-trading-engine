# Idea sprint across untested families: results

Evaluation of the [pre-registered idea sprint](specs/2026-12-31-idea-sprint-preregistration.md).
After the earlier levers (momentum, earnings drift, fundamentals, insider purchases, sleeve
combinations) the owner asked to try everything that is still untested on free daily data. The
sprint covers three families on the broad universe (493 names, `configs/sp500-2026-12-26.txt`),
development years 2016-2022 only: A, price and volume rules (17 trials); B, filing-event rules
from the EDGAR caches (5 trials); C, research-only long/short versions of the two ledger-passing
signals (4 trials). Each (rule, parameters) pair is one ledger trial, so the deflated Sharpe ratio
pays for the breadth. The holdout (2023-2024) and the test years were not read.

What was pre-registered: the rules, parameters, holds, controls, costs, statistics and pass rule.
Nothing in them changed after results existed, except the dated items listed under Disclosures.

## Method

- Statistics and costs exactly as the idea harness and `hft/ml/wave2.py` define them: entry-day
  cohorts, Sharpe scaled by sqrt(252/hold), 98.75% block-bootstrap interval, 3x costs, DSR at
  `ledger_trials() + N`, CSCV PBO per family on the per-session basis.
- Ledger rule (families A and B): interval of the mean excess over holding the same names has a
  positive lower bound, and 3x-cost net is positive. Family C is absolute (benchmark zero):
  interval lower bound above zero and 3x above zero.
- Gate for a holdout candidate: DSR at least 0.9 and family PBO below 0.5.
- Artifacts: `artifacts/sprint-a/`, `artifacts/sprint-b/`, `artifacts/sprint-c/` (`summary.json`;
  family B also `counts.json`).

## Family A: price and volume rules

The 17 rows were recorded once at 390 trials; the post-fix summary below shows deflated Sharpe at 407 because the ledger already held those rows. PBO 0.04, 16 of 17 fail. Net is bp per trade; interval and
excess are bp per trade over holding the same names; 3x is the mean of per-year 3x-cost means.

| Variant | Trades | Net bp | Interval (excess) | 3x bp | Excess bp | Sharpe | DSR | Ledger rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| high52-top10-h21 | 14,890 | +80.1 | -145.7 to +16.7 | +29.6 | -60.6 | 0.57 | 0.05 | fail |
| high52-top10-h63 | 14,470 | +314.0 | -274.9 to +94.7 | +251.2 | -80.2 | 0.84 | 0.17 | fail |
| high52-top25-h21 | 37,225 | +83.3 | -130.6 to +9.2 | +48.3 | -57.4 | 0.61 | 0.07 | fail |
| high52-top25-h63 | 36,175 | +323.7 | -237.7 to +86.9 | +276.3 | -70.5 | 0.90 | 0.20 | fail |
| intermediate_momentum-top10-h21 | 14,880 | +237.8 | -35.7 to +239.2 | +215.0 | +97.1 | 0.96 | 0.26 | fail |
| intermediate_momentum-top10-h63 | 14,460 | +730.9 | -4.7 to +687.3 | +689.1 | +336.8 | 1.06 | 0.32 | fail |
| intermediate_momentum-top25-h21 | 37,200 | +206.9 | -25.6 to +160.8 | +183.6 | +66.2 | 1.04 | 0.32 | fail |
| intermediate_momentum-top25-h63 | 36,150 | +606.7 | -27.0 to +433.3 | +564.4 | +212.6 | 1.14 | 0.40 | fail |
| residual_momentum-top10-h21 | 14,670 | +173.9 | -39.6 to +120.1 | +144.3 | +36.6 | 1.03 | 0.30 | fail |
| residual_momentum-top25-h21 | 36,675 | +147.0 | -58.6 to +82.0 | +120.3 | +9.7 | 0.85 | 0.18 | fail |
| seasonality-top10-h21 | 9,660 | +222.3 | -72.8 to +243.0 | +184.4 | +77.5 | 0.82 | 0.08 | fail |
| seasonality-top25-h21 | 24,150 | +172.3 | -63.8 to +134.5 | +139.9 | +27.5 | 0.74 | 0.06 | fail |
| low_max-top25-h21 | 42,975 | +126.0 | -89.8 to +33.7 | +90.8 | -29.4 | 1.00 | 0.35 | fail |
| low_max-top50-h21 | 85,950 | +123.5 | -83.0 to +19.8 | +93.9 | -31.9 | 0.98 | 0.33 | fail |
| high_volume-top10-h21 | 16,780 | +132.8 | -65.1 to +49.8 | +107.1 | -11.8 | 0.65 | 0.09 | fail |
| high_volume-top25-h21 | 41,950 | +144.0 | -34.1 to +35.4 | +119.6 | -0.6 | 0.80 | 0.18 | fail |
| **illiquidity-top25-h63** | 40,900 | +715.5 | +115.1 to +458.8 | +687.5 | +297.8 | 1.35 | 0.67 | pass |

The one pass is `illiquidity-top25-h63`. As first recorded it read +306 bp/trade excess, interval
+98 to +510, Sharpe 1.32, DSR 0.65 at 390 trials; after the zero-volume fix (see Disclosures) it
reads +298 bp excess, interval +115 to +459, DSR 0.67 at 407 trials (the table). Either way it is
below the 0.9 gate. PBO was 0.05 as first recorded and 0.04 after the fix.

### Why the illiquidity pass is treated as no evidence

The review attributed the gain to survivorship in the universe, not to a tradable premium. The
universe is today's S&P 500 members. The "lowest dollar volume" names in 2016-2022 are mostly
companies that were small then and later grew into the index: TPL averages +1,708 bp per pick and
AXON +2,227 bp. Ticker reuse added contamination: SN carried Sanchez Energy's 2016-2022 history
(the ticker was later reassigned), and SMCI, DOW, EXE and VRT had zero-volume bars (issue #63).
Dropping those names and charging a flat 25 bp half-spread leaves +279 bp excess. That figure still
looks large, but it comes from the same survivor-selected universe, so the pass is treated as no
evidence until the rule is re-tested on a point-in-time universe (#63). The intermediate momentum
top 25 hold 63 variant reached +213 bp excess at DSR 0.40 with an interval that includes zero.

## Family B: filing-event rules

Trials 399 at record time, PBO 0.41, all five fail.

| Variant | Trades | Net bp | Interval (excess) | 3x bp | Excess bp | Sharpe | DSR | Ledger rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| eap-w5-h10 | 11,496 | +58.5 | -44.0 to +23.1 | +51.1 | -11.3 | 0.52 | 0.03 | fail |
| eap-w2-h5 | 11,497 | +26.5 | -37.7 to +19.6 | +13.7 | -9.6 | 0.42 | 0.02 | fail |
| filing-lag-h21 | 3,720 | +135.7 | -73.3 to +40.2 | +114.2 | -18.5 | 0.72 | 0.03 | fail |
| item-8-01-h21 | 19,925 | +128.9 | -47.7 to -1.9 | +104.3 | -25.5 | 0.74 | 0.15 | fail |
| repurchase-h21 | 293 | +271.0 | -154.1 to +215.7 | +248.1 | +4.9 | 1.29 | 0.02 | fail |

Item 8.01 underperforms holding with the whole interval below zero. The repurchase result rests on
293 trades, all in 2016 (see the cap below), so its Sharpe is not comparable with the others.

Event counts (`counts.json`, recorded before any return): 493 names, 70,994 8-K filings, 15,501
10-Q rows. EAP: 11,614 events with a predicted session, only 33 of them predicted in 2016 (a
prior-year acceptance is needed). Filing lag: 3,726 early-filer events in 2016-2022. Item 8.01: 20,571
events in 2016-2022. Repurchase: 20,489 qualifying candidates in the development window; the
3,000-document cap was reached on 2016-12-14, so the rule covers 2016 only (301 matched documents,
164 names; 274 matched in 2016, 27 in 2015).

## Family C: long/short, research only

Constraints stay long-only; this family changes nothing live. Trials 377, PBO 0.20, three of four
fail. Market-neutral return is the equal-weight long leg minus the equal-weight short leg, costs on
both legs, borrow cost 0, benchmark zero (net equals excess).

| Variant | Trades | Net bp | Interval | 3x bp | Sharpe | DSR | Absolute rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| ls_momentum-10x10-h21 | 31,860 | +161.0 | -63.7 to +380.5 | +97.9 | 0.53 | 0.05 | fail |
| ls_momentum-25x25-h21 | 79,650 | +56.8 | -114.3 to +219.1 | -5.5 | 0.26 | 0.01 | fail |
| **ls_accruals-25x25-h63** | 84,900 | +345.9 | +86.8 to +698.3 | +283.5 | 0.85 | 0.22 | pass |
| ls_composite-25x25-h21 | 79,650 | +86.8 | -32.2 to +212.7 | +29.0 | 0.52 | 0.05 | fail |

`ls_accruals-25x25-h63` passes the absolute rule (+345.9 bp per round trip, interval +86.8 to
+698.3, 3x +283.5) but has Sharpe 0.85 and DSR 0.22 at 377 trials. It has three losing years, and
2020 alone contributes +997 bp. Borrow cost is set to 0, which flatters any short leg; `net_bp_3x` is the
mean of per-year 3x means (the existing wave 2 behaviour).

## Controls (reported, not trials)

| Control | Net bp | Excess bp | Ledger rule |
| --- | ---: | ---: | --- |
| Equal-weight holding (family A benchmark) | +142.3 | -11.7 | fail |
| Momentum 126/21 top 10 hold 21 (ledger lead) | +339.8 | +198.4 | pass |
| Every 8-K, day 1, hold 21 (family B) | +133.5 | -20.9 | fail |
| Item 2.02 8-K, day 1, hold 21 (family B) | +154.6 | +1.3 | fail |

The momentum control reproduces the ledger lead (+198 bp excess), so the harness on the broad
universe matches the earlier result.

## Alongside (not trials)

The live momentum signal alignment to 126/21 was evaluated under its own pre-registration
([momentum lookback alignment](specs/2026-12-31-momentum-lookback-alignment-preregistration.md))
and passed: aligned-window excess +9.23 vs +7.61 bp/day, Sharpe 1.14 vs 1.00. The live run moves to
the aligned config at the next restructure. It is not counted among the sprint's trials.

## What this means

- No candidate came out of 26 trials. The ledger now holds about 400 trials.
- Family A produced one pass, and the review traced it to survivorship and ticker reuse, so it is
  not evidence of a premium. The remaining 16 variants fail the ledger rule.
- Family B closes: none of five event rules beats holding after costs, and Item 8.01 loses
  significantly.
- Family C's single pass is a research curiosity: it leans on one year, assumes free borrow, and
  would need shorting that the project does not allow.
- The free-daily-data, long-only lever set is exhausted. The remaining routes are the forward paper
  record (momentum, accruals) and a point-in-time universe (#63) so that universe-selection bias
  can be separated from any real size or illiquidity effect.

## Decision

Nothing is frozen. The holdout and test years remain unopened. No sleeve is proposed or funded from
this sprint. Family A's illiquidity pass is carried as "pass below the gate, not evidence" until
re-tested on a point-in-time universe. Families B and C are closed.

## Disclosures

- `--record` ran once per family. Trial counts at record time differ per family (A 390; B 399; C 377) because the families were recorded
  sequentially against a growing ledger. The tables show each family's final summary.
- Family A, after its single record (nothing was re-recorded): zero volume bars were counted as missing in the volume signals
  (commit f587810). Three volume variants were re-run on that code (the two `high_volume` variants and
  `illiquidity-top25-h63`), which is why illiquidity moved from +306 to +298 bp and DSR from 0.65 to
  0.67. The family ledger rows were kept alongside family C rows after a rebase.
- Family A has no warm-up before 2016: signals needing 252 rows begin in 2017 and seasonality
  (3 prior years) in 2019. Residual momentum regresses on 253 rows. The 2016 fold is empty for most
  A variants.
- Family A charges at most a 5 bp half-spread, while names trading about $1M a day have spreads of
  20 to 100 bp. This overstates the net of the illiquid names and is the reason the flat 25 bp check
  above was run.
- Family B: the 3,000-document cap for the repurchase text search was reached on 2016-12-14, so
  that rule covers 2016 only (a deviation from the intent of the pre-registration, disclosed in
  its text as a cap). The EDGAR client gained a bounded retry after a network error during the
  fetch; it changes no result.
- Family C: borrow cost 0, benchmark zero, costs charged on both legs.
- The universe is today's S&P 500 membership, not point-in-time, for every family.
