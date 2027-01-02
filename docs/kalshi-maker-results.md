# Kalshi maker-side replay (family N): results

Pre-registration: [docs/specs/2027-01-02-kalshi-maker-preregistration.md](specs/2027-01-02-kalshi-maker-preregistration.md)
(issue #110). Feasibility memo: [docs/research/2027-01-02-kalshi-cef-feasibility.md](research/2027-01-02-kalshi-cef-feasibility.md),
section A. Research only: public GET requests, no key, no account, no orders. Code:
`hft/ml/kalshi_history.py` (cache), `hft/ml/kalshi_maker.py` (replay and statistics),
`scripts/kalshi_maker.py` (`download`, `universe`, `run`, `summarize`). Data stay local in
`data/kalshi/` and `artifacts/kalshi-maker/`; neither is committed.

Verdict: all five trials FAIL the pre-registered rule, under every fill model. Resting bids
one cent below the last print, held to settlement, lost 3.4 to 4.7 cents per contract under
the base fill model (4.5% to 6.3% of the money paid), with every 98.75% interval below
zero. The lever is closed, as the spec's fail branch states. The validation and test
windows were never downloaded. The forward order-book recorder (issue #109) is a separate
study and is unaffected.

## Step 0a: fees (read before any return was computed)

Source status: both official sources were readable on 2027-01-02.

- The [fee page](https://kalshi.com/fee-schedule), rendered in headless Chromium (the
  Playwright MCP browser was not installed, so the cached Playwright Chromium was driven
  over the DevTools protocol). The page's non-standard table is filled from
  `/v1/search/series?fee_types=nonstandard`; its 142 rows were saved, and the rendered
  table (16 pages, "160 total series") was read page by page. The 18 extra rendered rows
  are MLB pre-game series (taker multiplier 0.5 before the game, no maker fee). The page
  lists no upcoming fee changes (`/v1/cached/series/fee_changes` was empty).
- The [fee schedule PDF](https://kalshi.com/docs/kalshi-fee-schedule.pdf), fetched
  same-origin from the rendered page (a direct scripted request returned HTTP 429, as the
  memo found). It reads "Last updated and effective: July 7, 2026".

The machine-readable copy is `data/kalshi/fees.json` (local, not committed), with the raw
page capture and the PDF under `data/kalshi/fees-raw/`.

| Item | Official text (accessed 2027-01-02) |
| --- | --- |
| Taker fee | round up(M x 0.07 x C x P x (1 - P)), M = 1 unless listed |
| Maker fee | round up(M x 0.0175 x C x P x (1 - P)), M = 0 unless listed; charged only when a resting order executes |
| Rounding | "rounds up such that the fee + positionCost is rounded to a centicent" (USD 0.0001) |
| Settlement fee | none |
| Rebates | none on the schedule (the separate liquidity incentive program is not counted, as pre-registered) |
| Combos | maker fee 50% of taker (not in this study) |

Maker-fee series (maker multiplier 1) in the primary categories:

| Category | Series with a maker fee | Listed with no fee at all (multiplier 0) |
| --- | --- | --- |
| Economics | KXAAAGASM, KXCPI, KXCPIYOY, KXEGGS, KXFED, KXFEDDECISION, KXGDP, KXPAYROLLS, KXRATECUTCOUNT, KXU3 | KXCITRINI, KXGDPYEAR, KXLAYOFFSYINFO |
| Financials | KXINXY, KXIPO, KXNASDAQ100Y | none |
| Climate and Weather | none | none |

Across all categories the schedule lists 128 series with a maker fee (106 of the 142
endpoint rows are sports) and 14 with no fee or a reduced multiplier.

How the schedule is applied (fixed here, before any return):

- The schedule is today's. Kalshi's fees in 2021-2024 differed (the survey's Burgi, Deng and
  Whelan figures used 0.07 x P x (1 - P) on both sides); the pre-registration prices fills
  at the current schedule, and the taker-fee stress run brackets the older regime.
- Series matching. Markets from 2021-2024 carry old tickers (`FED-22JUN`, `INXD-22JUN02`),
  and Kalshi has re-parented their events to `KX` series (`INXD-22JUN02` now lists series
  `KXINX`). A fill pays the maker fee if the event's current series ticker, or the
  market's ticker prefix with `KX` prepended, is a listed maker-fee series. So old `FED`,
  `CPI`, `GDP`, `U3` and `PAYROLLS` markets pay it. This errs towards charging.
- The fee is computed per execution (each print that fills part of a resting lot), rounded
  up to the centicent as the PDF states. The memo's reading "round up to the cent" would
  charge more per small fill; the stress run covers the heavier case.

## Step 0b and 0c: universe and trades (development window only)

Download design, fixed before the pull:

- Only the development window was requested: every UTC day from 2021-07-01 to 2024-06-30.
  The download code refuses any trade request outside it (`WindowError`, tested). The
  validation (2024-07-01..2025-06-30) and test windows were never requested.
- Trades were pulled for the whole exchange by day (`/historical/trades` with `min_ts` and
  `max_ts`), not market by market. A probe of six days found 1,200 to 8,100 prints a day,
  so the window costs about 5,000 requests, against at least one request per market for
  some 10^5 markets. That is far below the 50,000-request sampling threshold, so no
  sampling was needed and the sports control uses every sports market.
- The universe is every market with at least one print in the window. A market without a
  print can never reach a decision point or fill. Markets were then fetched in batches of
  100 tickers from `/historical/markets`, and their events from `/events`. Tickers that
  contain a comma were fetched one at a time by path.
- A market that trades in the window but closes after 2024-06-30 keeps only its identity
  and times on disk. Its result and settlement fields are dropped before the row is
  written, so no validation-window outcome reached the cache. Such markets are excluded.
- Markets that opened before 2021-07-01 are excluded, because their earlier prints are
  outside the window and their decision points cannot be placed.
- Category: the series-level category of the event's current series (the pre-2025 events
  were re-parented to `KX` series), else the series of the ticker prefix, else the event's
  own category field. Primary: Economics, Financials, Climate and Weather. Sports is the
  secondary row. Everything else is out of the study.
- Candlesticks were not downloaded. The spec uses them for spread and mid context only, and
  the frozen policy and fill models read trade prints alone.

## Step 1: how the frozen policy was read

These readings were fixed in code and tests before any return was computed. Where the spec
admits two readings, the one taken is stated.

- Decision points. The first print strictly after `open_time` plus one hour. Then, on each
  later New York calendar day, the first print strictly after 14:00 ET on that day. A day
  with no afternoon print has no decision. Prints after `close_time` are ignored.
- Side and price. At a decision print with yes price p, the quoter bids on the outcome
  whose last traded price (p for yes, 1 - p for no) is in the band. When both are (p =
  0.50), yes is taken. The bid is one cent below that price, for 10 contracts. For
  `kalshi-maker-mid70` the same test uses the band [0.70, 0.90] on the last traded price.
- One bid per market. A bid rests from the print after its decision print up to and
  including the market's next decision print, which can still fill it. It is then
  cancelled at no cost, whether or not a new bid replaces it. The last bid rests to the
  market's last print.
- Budget. "$500 per market day" is read as placed notional (bid price x 10) of at most $500
  per New York calendar day across all markets of the trial. A per-market reading could
  never bind, since one lot costs at most $9.40. Resting notional (bid x unfilled
  contracts of live bids) is capped at $5,000 at each decision. Within a day, candidates
  are admitted in listing order (`open_time`, then ticker), so the earliest-listed markets
  keep their bids. Each trial has its own budget.
- Fills are at the bid price. A print's price is read on the bid's outcome (the no price of
  a no bid), whichever side the taker was on. A print strictly below a resting bid could
  only happen if that bid had already been matched. Quantities may be fractional (the 50%
  and 25% rules give expected fills). Each partial fill is one execution for the fee.
- Net per contract is the settlement value of the bid's outcome, minus the bid, minus fees.

Statistics:

- Unit: one settled lot (the filled part of one bid), clustered by event. The mean net
  return per contract is the ratio sum(net) / sum(contracts).
- Interval: a moving-block bootstrap over event clusters, written for this family because
  the wave-2 helpers resample daily cohorts. Events are ordered by settlement time and
  blocks hold ceil(n^(1/3)) consecutive events, so same-day events across cities or
  indices stay together. 98.75%, 10,000 resamples, fixed seed.
- Effective clusters: the number of events with a fill, and the Kish effective number with
  contracts per event as weights.
- Year blocks (2021-22, 2023, 2024 H1) and halves (2021-22, 2023-24) group lots by
  settlement date. The pass rule reads the blocks under the base fill model.
- Monthly returns: sum(net) / sum(cost) of the lots settling in each month, with idle months
  left out. Sharpe is the monthly mean over its standard deviation, times the square root of
  12. DSR comes in two forms at `ledger_trials() + 5`: the full form with the series' skew
  and kurtosis, and the normal form with skew 0 and kurtosis 3, both with 12 periods a year.
  The candidate gate uses the full form.
- PBO: CSCV across the five trials' monthly base-model returns, with idle months as NaN and
  12 blocks of three months.
- Controls (not trials): the takers on the other side of every fill (minus gross, minus the
  taker fee); matched random bids (same start time, price and lifetime, a uniformly drawn
  market of the same trial universe that is open and printing, random side); the sports
  replay; the taker-fee stress run (round-up(0.07 x C x P x (1 - P)) on every execution
  instead of the maker fee); and the 2021-22 and 2023-24 halves.

### Step 0b: universe counts

Eligible markets / events by category and close year (the year is a calendar year in
UTC; 2021 covers July to December and 2024 January to June):

| Category | Role | 2021 (Jul-Dec) | 2022 | 2023 | 2024 (Jan-Jun) | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Economics | trial econ | 125 / 112 | 1,040 / 323 | 1,520 / 315 | 842 / 175 | 3,527 / 925 |
| Financials | trial fin | 1 / 1 | 5,735 / 786 | 12,322 / 2,069 | 10,525 / 1,858 | 28,583 / 4,714 |
| Climate and Weather | trial weather | 625 / 511 | 3,050 / 1,205 | 6,084 / 1,268 | 3,873 / 765 | 13,632 / 3,749 |
| Sports | control | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 0 | 1 / 1 |
| Commodities | out of study | 0 / 0 | 760 / 80 | 1,583 / 253 | 615 / 118 | 2,958 / 451 |
| Companies | out of study | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 1 | 4 / 1 |
| Crypto | out of study | 0 / 0 | 0 / 0 | 0 / 0 | 1,692 / 186 | 1,692 / 186 |
| Entertainment | out of study | 23 / 21 | 141 / 36 | 191 / 42 | 734 / 132 | 1,089 / 231 |
| Health | out of study | 172 / 155 | 361 / 299 | 14 / 10 | 3 / 2 | 550 / 466 |
| Politics | out of study | 52 / 30 | 731 / 126 | 983 / 157 | 537 / 103 | 2,303 / 416 |
| Science and Technology | out of study | 13 / 9 | 9 / 9 | 5 / 1 | 38 / 14 | 65 / 33 |
| Transportation | out of study | 118 / 116 | 51 / 28 | 0 / 0 | 1 / 1 | 170 / 145 |
| World | out of study | 89 / 82 | 291 / 154 | 13 / 5 | 6 / 2 | 399 / 243 |

Of 56,272 traded market tickers, 54,973 are eligible. The rest:

| Reason | Markets |
| --- | ---: |
| Closes after 2024-06-30 (outcome never stored) | 1,182 |
| Single-company series (excluded by the spec) | 70 |
| No row in `/historical/markets` | 43 |
| Opened before 2021-07-01 | 4 |

- Single-company rule. A series is a single-company market when its tags include
  "Company news", "Company metrics", "CEOs" or "Companies". This was fixed from the tags of
  the traded Financials series before any return was computed. It removes 27 series (for
  example KXTESLA, KXNETFLIXSUBS, KXOPENAICEO, KXTIKTOKBAN), 41 of them Financials markets.
- Sports barely existed on Kalshi before mid-2024: one market in the whole window. The
  sports control is therefore empty in practice, and no sports cap was needed.
- Financials here means indices (S&P 500, Nasdaq-100), Treasury yields and FX. Gold and
  oil sit in the separate Commodities category, which the spec does not name, so they are
  out. Financials dominate by count: daily and hourly index and FX range markets.

### Step 0c: trades and requests

| Item | Value |
| --- | ---: |
| Historical cutoff (`/historical/cutoff`, trades and settlements) | 2026-11-28T00:00:00Z |
| UTC days requested | 1,096 (2021-07-01..2024-06-30) |
| Trades cached, whole exchange | 3,880,306 |
| Prints on eligible Economics markets | 271,798 |
| Prints on eligible Financials markets | 2,441,382 |
| Prints on eligible Climate and Weather markets | 591,487 |
| Prints on the eligible sports market | 228 |
| Requests (trades, markets, events, series, cutoff) | 5,122 |
| Retries (429, 5xx, truncated bodies) | 42 |
| Wall time of the download | 2 h 18 min |

The estimate before the pull was about 5,000 requests, so no sampling was applied. The
pull ran at 0.3 to 1 request per second because the forward order-book recorder shares the
same public rate bucket (600 tokens, 100 per request). One run stopped on a truncated
response; the client now retries those, and the day resumed from its saved cursor.
Duplicate trade ids within a day are dropped on write.

Prints per eligible market by category and close year:

| Category | 2021 | 2022 | 2023 | 2024 | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Economics | 13,700 | 115,902 | 88,754 | 53,442 | 271,798 |
| Financials | 56 | 434,662 | 1,350,216 | 656,448 | 2,441,382 |
| Climate and Weather | 56,837 | 285,131 | 150,271 | 99,248 | 591,487 |
| Sports | 0 | 228 | 0 | 0 | 228 |

## Step 1: results

Run: `scripts/kalshi_maker.py run` on the cache above, seed 20270102, 70 s, peak RSS 1.0
GB. Trials counted for the DSR: 451 (`ledger_trials()` 446 + 5).

Mean net return per contract (cents) by trial and fill model, with the 98.75% event-cluster
interval. "Per $" is net over money paid. "Stress" charges the taker formula to every
execution. The last three columns are the calendar blocks of the pass rule:

| Trial | Fill model | Lots | Contracts | Events (Kish) | Mean c | 98.75% CI c | Per $ | Stress c | 2021-22 | 2023 | 2024 H1 |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| econ | optimistic | 14,851 | 148,510 | 835 (177) | -3.32 | -5.96 .. -0.75 | -4.47% | -4.38 | -7.43 | +0.19 | -1.21 |
| econ | base | 14,851 | 144,528 | 835 (176) | -3.40 | -6.06 .. -0.80 | -4.58% | -4.46 | -7.48 | +0.06 | -1.31 |
| econ | pessimistic | 11,759 | 101,882 | 809 (178) | -5.20 | -7.97 .. -2.66 | -7.09% | -6.28 | -9.07 | -2.15 | -2.62 |
| fin | optimistic | 18,703 | 187,030 | 3,668 (468) | -3.33 | -4.17 .. -2.52 | -4.22% | -4.37 | -1.71 | -3.03 | -6.21 |
| fin | base | 18,703 | 183,374 | 3,668 (508) | -3.55 | -4.38 .. -2.73 | -4.51% | -4.60 | -1.80 | -3.32 | -6.47 |
| fin | pessimistic | 16,586 | 148,088 | 3,628 (1,050) | -5.68 | -6.56 .. -4.78 | -7.30% | -6.77 | -3.45 | -5.63 | -8.90 |
| weather | optimistic | 14,435 | 144,350 | 3,428 (916) | -4.36 | -5.79 .. -2.89 | -5.85% | -5.58 | -4.58 | -4.25 | -4.24 |
| weather | base | 14,435 | 141,788 | 3,428 (944) | -4.68 | -6.13 .. -3.16 | -6.29% | -5.91 | -4.99 | -4.52 | -4.54 |
| weather | pessimistic | 13,255 | 118,329 | 3,378 (1,177) | -7.06 | -8.45 .. -5.61 | -9.58% | -8.31 | -8.41 | -6.40 | -6.32 |
| all3 (primary) | optimistic | 33,204 | 332,040 | 5,276 (531) | -3.67 | -4.99 .. -2.34 | -4.83% | -4.75 | -5.36 | -1.79 | -4.03 |
| all3 (primary) | base | 33,204 | 323,836 | 5,276 (547) | -3.87 | -5.21 .. -2.59 | -5.11% | -4.96 | -5.51 | -2.03 | -4.25 |
| all3 (primary) | pessimistic | 27,831 | 243,396 | 5,149 (723) | -6.09 | -7.35 .. -4.83 | -8.13% | -7.22 | -7.64 | -4.39 | -6.27 |
| mid70 | optimistic | 24,695 | 246,950 | 6,640 (995) | -3.52 | -4.76 .. -2.33 | -4.40% | -4.56 | -4.22 | -2.64 | -4.11 |
| mid70 | base | 24,695 | 241,674 | 6,640 (1,038) | -3.69 | -4.94 .. -2.50 | -4.61% | -4.74 | -4.31 | -2.87 | -4.30 |
| mid70 | pessimistic | 21,533 | 190,618 | 6,486 (1,477) | -5.77 | -6.93 .. -4.60 | -7.24% | -6.84 | -6.45 | -5.04 | -6.14 |

Pass rule and gates (base fill model; DSR on monthly returns at 451 trials):

| Trial | Base CI low > 0 | Pessimistic mean > 0 | Blocks positive | Monthly Sharpe | Active months | DSR full | DSR normal | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| kalshi-maker-econ | no | no | 1 of 3 | -1.40 | 36 | 0.00 | 0.00 | fail |
| kalshi-maker-fin | no | no | 0 of 3 | -2.33 | 30 | 0.00 | 0.00 | fail |
| kalshi-maker-weather | no | no | 0 of 3 | -2.07 | 36 | 0.00 | 0.00 | fail |
| kalshi-maker-all3 | no | no | 0 of 3 | -3.06 | 36 | 0.00 | 0.00 | fail |
| kalshi-maker-mid70 | no | no | 0 of 3 | -2.57 | 36 | 0.00 | 0.00 | fail |

CSCV PBO across the five trials: 0.42 (12 blocks of three months). It is below 0.5 only
because the trials are near-copies of one another; no trial is a candidate.

Where the loss comes from. Gross of fees the pooled trial lost 3.79 cents per contract
(base model); maker fees added only 0.08 cents, because most of these series carry no
maker fee and weather carries none. The fills are adverse: a bid one cent below the last
print is reached only when the price falls, and held to settlement the fall tends to
continue. The weather trial, with no fees at all, loses the most.

Effective sample. The power note asked for about 2,400 independent contracts. The pooled
base run has 5,276 events with a fill; weighting by contracts per event, the Kish effective
count is 547, because a few events (daily index and FX ranges, many strikes at once) carry
most contracts. The intervals already use the event clusters, and they exclude zero by a
wide margin, so the verdict does not depend on the power.

## Controls

| Trial | Fill model | Takers opposite our fills, c (CI) | Random bids, literal, c (CI; lots) | Random bids, price-matched, c (CI; lots) | 2021-22 half | 2023-24 half |
| --- | --- | --- | --- | --- | ---: | ---: |
| econ | base | +2.04 (-0.53 .. +4.76) | -42.93 (-45.03 .. -40.56; 6,386) | -4.46 (-7.22 .. -1.55; 6,178) | -7.48 | -0.49 |
| fin | base | +2.47 (+1.65 .. +3.27) | -50.44 (-53.18 .. -48.15; 8,622) | -2.50 (-4.23 .. -0.60; 2,912) | -1.80 | -4.24 |
| weather | base | +3.45 (+1.98 .. +4.87) | -41.19 (-43.36 .. -39.16; 7,885) | -5.90 (-9.14 .. -2.63; 2,247) | -4.99 | -4.53 |
| all3 | base | +2.63 (+1.36 .. +3.92) | -45.05 (-46.62 .. -43.52; 13,729) | -5.41 (-7.79 .. -2.98; 6,762) | -5.51 | -2.91 |
| all3 | optimistic | +2.43 (+1.15 .. +3.74) | -44.93 (-46.49 .. -43.36; 13,945) | -5.11 (-7.51 .. -2.69; 6,817) | -5.36 | -2.67 |
| all3 | pessimistic | +4.81 (+3.53 .. +6.12) | -45.69 (-47.62 .. -43.90; 13,751) | -7.38 (-10.13 .. -4.69; 5,750) | -7.64 | -5.14 |
| mid70 | base | +2.55 (+1.37 .. +3.79) | -47.65 (-49.56 .. -46.06; 9,205) | -4.92 (-8.05 .. -2.14; 4,380) | -4.31 | -3.39 |

Every fill model of every trial is in `artifacts/kalshi-maker/summary.json` and the
`summarize` output.

- Takers. The takers on the other side of these fills gained 2 to 5 cents per contract
  after the taker fee. In this replay the passive side is the losing side.
- Random bids, literal (pre-registered reading): the original bid price on a random open
  market and a random side. This mostly bids far above a market that trades lower and pays
  for it (about -45 cents). It shows only that the price level matters, so a second version
  was added after the first run and is disclosed as post hoc.
- Random bids, price-matched (post hoc): a random open market whose side last traded within
  2 cents of the original reference price, bid one cent below that print, same start and
  lifetime. It loses about as much as the policy (-5.41 against -3.87 cents pooled). The
  policy's choice of markets adds little; the loss belongs to resting one cent below the
  last print and holding. Draws with no qualifying market within 256 tries were skipped
  (30,896 of 53,370 admitted pooled bids), so this control covers fewer lots.
- Taker-fee stress: charging round-up(0.07 x C x P x (1 - P)) on every execution adds about
  1.1 cents per contract (pooled base -4.96 against -3.87).
- Halves: both halves lose in every trial (pooled base -5.51 in 2021-22, -2.91 in 2023-24).
- Sports: one market in the window (16 lots, +7.25 cents). It carries no information and
  has no interval.

## What cannot be simulated

- Queue position. Public prints do not show the depth ahead of a resting bid. The base and
  pessimistic models only approximate it; the optimistic model ignores it, and it loses too.
- Whether our bid would have changed other participants' behaviour, or filled other bids
  first.
- Cancellation before scheduled releases. The primary test holds every bid to its next
  decision point, which overstates adverse selection against a quoter who pulls quotes
  before CPI prints or forecast updates, and understates a real quoter's skill.
- Order-book depth before the recorder started. The spread at each decision is unknown, so
  "one cent below the last print" may sit inside or outside the real spread.
- Fees in 2021-2024 differed from today's schedule, which prices these fills.

## Disclosures

- Post hoc: the price-matched random control was added after the first run showed the
  literal control to be uninformative. The five trials' numbers are identical across both
  runs; only the control tables changed.
- The policy readings (decision times, budget per calendar day, side tie-break, bid
  lifetime, fractional fills, fee per execution) are fixed in the Step 1 section above and
  in `hft/ml/kalshi_maker.py`; they were written before any return.
- Cluster bootstrap: written in `hft/ml/kalshi_maker.py` because `hft/ml/wave2.py` and
  `hft/ml/rule_tests.py` bootstrap daily cohorts or plain clusters; the DSR uses
  `hft.ml.evaluate.deflated_sharpe_full` with 12 periods a year (the normal form sets skew
  0 and kurtosis 3), and PBO uses `hft.ml.rl_train.pbo` (NaN-aware).
- The candlestick context named in the spec was not downloaded (see Step 0).
- The Playwright MCP browser could not start (no Chrome at its expected path); the cached
  Playwright Chromium was driven directly instead.

## Reproduce

```bash
taskset -c 0-3,6-9 .venv/bin/python scripts/kalshi_maker.py download   # about 5,100 public GETs
.venv/bin/python scripts/kalshi_maker.py universe
taskset -c 0-3,6-9 .venv/bin/python scripts/kalshi_maker.py run
.venv/bin/python scripts/kalshi_maker.py summarize --expected 5
```

The controller records the five ledger rows once with
`summarize --expected 5 --record docs/research/idea-ledger.md`.
