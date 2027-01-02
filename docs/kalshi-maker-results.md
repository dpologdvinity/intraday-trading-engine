# Kalshi maker-side replay (family N): results

Pre-registration: [docs/specs/2027-01-02-kalshi-maker-preregistration.md](specs/2027-01-02-kalshi-maker-preregistration.md)
(issue #110). Feasibility memo: [docs/research/2027-01-02-kalshi-cef-feasibility.md](research/2027-01-02-kalshi-cef-feasibility.md),
section A. Research only: public GET requests, no key, no account, no orders. Code:
`hft/ml/kalshi_history.py` (cache), `hft/ml/kalshi_maker.py` (replay and statistics),
`scripts/kalshi_maker.py` (`download`, `universe`, `run`, `summarize`). Data stay local in
`data/kalshi/` and `artifacts/kalshi-maker/`; neither is committed.

Verdict: all five trials FAIL the pre-registered rule, under every fill model. Resting bids
one cent below the last print, held to settlement, lost 3.7 to 6.1 cents per contract under
the base fill model (5.0% to 8.2% of the money paid). Every 98.75% interval is below zero.
The pooled primary trial lost 4.51 cents, with an interval from -5.84 to -3.17. The lever is
closed, as the spec's fail branch states. The validation and test windows were never
downloaded. The forward order-book recorder (issue #109) is a separate study and is
unaffected.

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
- Simultaneous prints. 37.5% of the primary-universe prints (1,239,175 of 3,304,667) share
  their market and microsecond timestamp with another print: one taker order sweeping
  several levels. The public data gives no sequence within such a sweep, and the served
  order is not trade order (checked on 4,090 single-side sweeps). So a sweep is treated as
  one instant.
  - The decision reads the sweep's final price: the highest yes price for yes-buying takers
    and the lowest for no-buying takers. A sweep with both taker sides reads its largest
    print.
  - This was corrected after review; see Disclosures.
- One bid per market. A bid can fill only on prints strictly after its decision instant,
  up to and including every print at the market's next decision instant. It is then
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

Run: `scripts/kalshi_maker.py run` on the cache above, with seed 20270102. It took 70 s at a
peak RSS of 1.0 GB. The DSR counts 451 trials (446 in the ledger plus these 5).

The table gives the mean net return per contract in cents, by trial and fill model. The
interval is the 98.75% event-cluster bootstrap. "Per $" is net over money paid. "Stress"
charges the taker formula on every execution. The last three columns are the pass rule's
calendar blocks.

| Trial | Fill model | Lots | Contracts | Events (Kish) | Mean c | 98.75% CI c | Per $ | Stress c | 2021-22 | 2023 | 2024 H1 |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| econ | optimistic | 14,061 | 140,610 | 833 (175) | -3.62 | -6.20 .. -1.11 | -4.88% | -4.68 | -7.42 | -0.28 | -1.77 |
| econ | base | 14,061 | 137,354 | 833 (175) | -3.72 | -6.38 .. -1.05 | -5.01% | -4.78 | -7.48 | -0.43 | -1.83 |
| econ | pessimistic | 11,316 | 99,386 | 806 (174) | -5.66 | -8.36 .. -3.18 | -7.70% | -6.74 | -9.00 | -2.84 | -3.57 |
| fin | optimistic | 18,261 | 182,610 | 3,644 (472) | -3.74 | -4.61 .. -2.94 | -4.75% | -4.79 | -2.15 | -3.42 | -6.62 |
| fin | base | 18,261 | 179,396 | 3,644 (504) | -3.96 | -4.78 .. -3.12 | -5.03% | -5.01 | -2.26 | -3.69 | -6.85 |
| fin | pessimistic | 16,323 | 146,362 | 3,608 (1,034) | -5.96 | -6.84 .. -5.04 | -7.67% | -7.06 | -3.90 | -5.80 | -9.17 |
| weather | optimistic | 13,413 | 134,130 | 3,381 (912) | -5.78 | -7.31 .. -4.21 | -7.81% | -7.02 | -6.09 | -5.85 | -5.33 |
| weather | base | 13,413 | 132,186 | 3,381 (935) | -6.06 | -7.54 .. -4.47 | -8.21% | -7.30 | -6.44 | -6.14 | -5.53 |
| weather | pessimistic | 12,424 | 110,598 | 3,341 (1,130) | -8.54 | -10.03 .. -7.03 | -11.65% | -9.80 | -9.66 | -8.23 | -7.57 |
| all3 (primary) | optimistic | 31,486 | 314,860 | 5,159 (523) | -4.31 | -5.64 .. -3.02 | -5.70% | -5.40 | -5.92 | -2.39 | -4.88 |
| all3 (primary) | base | 31,486 | 308,199 | 5,159 (535) | -4.51 | -5.84 .. -3.17 | -5.96% | -5.60 | -6.07 | -2.64 | -5.06 |
| all3 (primary) | pessimistic | 26,734 | 235,818 | 5,064 (699) | -6.77 | -8.06 .. -5.51 | -9.05% | -7.90 | -8.17 | -5.01 | -7.24 |
| mid70 | optimistic | 23,275 | 232,750 | 6,482 (985) | -4.28 | -5.56 .. -3.06 | -5.34% | -5.32 | -5.09 | -3.33 | -4.82 |
| mid70 | base | 23,275 | 228,476 | 6,482 (1,020) | -4.45 | -5.73 .. -3.28 | -5.56% | -5.49 | -5.17 | -3.58 | -4.98 |
| mid70 | pessimistic | 20,486 | 182,511 | 6,353 (1,427) | -6.47 | -7.66 .. -5.27 | -8.11% | -7.53 | -7.10 | -5.66 | -6.98 |

The pass rule and gates use the base fill model and monthly returns, with the DSR at 451
trials:

| Trial | Base CI low > 0 | Pessimistic mean > 0 | Blocks positive | Monthly Sharpe | Active months | DSR full | DSR normal | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| kalshi-maker-econ | no | no | 0 of 3 | -1.53 | 36 | 0.00 | 0.00 | fail |
| kalshi-maker-fin | no | no | 0 of 3 | -4.66 | 29 | 0.00 | 0.00 | fail |
| kalshi-maker-weather | no | no | 0 of 3 | -2.51 | 36 | 0.00 | 0.00 | fail |
| kalshi-maker-all3 | no | no | 0 of 3 | -3.25 | 36 | 0.00 | 0.00 | fail |
| kalshi-maker-mid70 | no | no | 0 of 3 | -3.13 | 36 | 0.00 | 0.00 | fail |

CSCV PBO across the five trials is 0.15, with 12 blocks of three months. It carries no
information here, because every trial is negative in every block. No trial is a candidate.

**Where the loss comes from.** Before fees, the pooled trial lost 4.43 cents per contract
under the base model. Maker fees added only 0.08 cents, because most of these series carry
no maker fee. Weather carries none, and it loses the most.

The fills are adverse. A bid one cent below the last print fills only when the price
falls, and held to settlement the fall tends to continue.

**Effective sample.** The power note's 2,400 counts independent contracts; the counts here
are events, a different unit.

- The pooled base run has 5,159 events with a fill.
- Weighted by contracts per event, the Kish effective count is 535. A few events carry most
  of the contracts: daily index and FX ranges with many strikes at once.
- The intervals already resample whole events, and they exclude zero by a wide margin. The
  verdict does not rest on the power note.

**Budget.** The $500 daily cap binds in the pooled trials: it admits 53,437 of 76,696
candidate bids. The $5,000 resting cap never binds. Even with fills ignored, peak resting
notional was $2,160 pooled, $1,657 economics, $814 financials and $663 weather. Admission
with the total cap removed gives identical sets. So the listing-order admission within a
day, which checks the total cap only against bids already admitted, changes nothing.

## Controls

| Trial | Fill model | Takers opposite our fills, c (CI) | Random bids, literal, c (CI; lots) | Random bids, price-matched, c (CI; lots) | 2021-22 half | 2023-24 half |
| --- | --- | --- | --- | --- | ---: | ---: |
| econ | base | +2.35 (-0.20 .. +5.06) | -42.27 (-44.62 .. -39.73; 6,364) | -4.06 (-7.53 .. -0.47; 6,351) | -7.48 | -1.00 |
| fin | base | +2.87 (+2.04 .. +3.67) | -50.75 (-53.83 .. -48.04; 8,646) | -2.13 (-3.96 .. -0.04; 2,996) | -2.26 | -4.63 |
| weather | base | +4.82 (+3.26 .. +6.30) | -42.60 (-44.84 .. -40.48; 7,842) | -7.40 (-10.44 .. -4.28; 2,321) | -6.44 | -5.87 |
| all3 | base | +3.27 (+1.94 .. +4.58) | -45.00 (-46.70 .. -43.48; 14,000) | -4.60 (-6.91 .. -2.29; 6,927) | -6.07 | -3.60 |
| all3 | optimistic | +3.07 (+1.75 .. +4.41) | -44.84 (-46.55 .. -43.23; 13,794) | -5.38 (-8.02 .. -2.96; 6,917) | -5.92 | -3.37 |
| all3 | pessimistic | +5.49 (+4.22 .. +6.76) | -45.84 (-47.65 .. -44.11; 13,713) | -6.62 (-8.93 .. -4.36; 5,914) | -8.17 | -5.90 |
| mid70 | base | +3.30 (+2.12 .. +4.55) | -47.53 (-49.50 .. -45.82; 9,235) | -3.34 (-5.91 .. -0.81; 4,465) | -5.17 | -4.08 |

Every fill model of every trial is in `artifacts/kalshi-maker/summary.json` and the
`summarize` output.

- **Takers.** Across all trials and models, the takers on the other side of these fills
  gained +2.25 to +7.27 cents per contract after the taker fee. The economics interval
  includes zero under the optimistic and base models. In this replay the passive side is the
  losing side.
- **Random bids, literal.** This is the pre-registered reading: the original bid price on a
  random open market and a random side. It mostly bids far above a market that trades
  lower, and pays for it (about -45 cents). It shows only that the price level matters, so
  a second version was added after the first run. That version is disclosed as post hoc.
- **Random bids, price-matched (post hoc).** This draws a random open market whose side last
  traded within 2 cents of the original reference price. It bids one cent below that print,
  with the same start and lifetime.
  - It loses about as much as the policy: -4.60 against -4.51 cents pooled under the base
    model.
  - The two numbers come from different samples. Draws with no qualifying market within 256
    tries were skipped (30,828 of 53,437 admitted pooled bids), so the control has 6,927
    lots against the policy's 31,486.
  - Read loosely, picking markets by the policy adds nothing. The loss comes from resting one
    cent below the last print and holding.
- **Taker-fee stress.** Charging round-up(0.07 x C x P x (1 - P)) on every execution adds
  about 1.1 cents per contract (pooled base -5.60 against -4.51).
- **Halves.** Both halves lose in every trial. Pooled base is -6.07 in 2021-22 and -3.60 in
  2023-24.
- **Sports.** One market falls in the window (16 lots, +7.25 cents). It carries no
  information and has no interval.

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

- **Correction after review.** The first two runs sorted prints that share a timestamp by
  yes price. That let the rest of a decision print's own sweep fill the new bid: 17% of
  pooled base contracts filled at the decision instant, all on no-side bids. The reviewer
  caught it, and it was fixed with a regression test. The fix treats a sweep as one instant
  and reads its final price (see "Simultaneous prints").
  - The numbers above are from the corrected run, and every trial got worse. Pooled base
    went from -3.87 cents (interval -5.21 to -2.59) to -4.51 cents.
  - The verdict did not change.
- **Post hoc control.** The price-matched random control was added after the first run
  showed the literal control to be uninformative. Adding it changed no trial number.
- **Fee rounding.** The PDF rounds "fee + position cost" up to a centicent. The code rounds
  the fee alone for each execution, and with fractional fills the two can differ by under
  one centicent per execution. The effect is negligible next to the losses.
- The policy readings are fixed in the Step 1 section above and in `hft/ml/kalshi_maker.py`:
  decision times, the daily budget, the side tie-break, bid lifetime, fractional fills and
  the fee per execution. They were written before any return, except the handling of
  simultaneous prints, which the correction above changed.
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
