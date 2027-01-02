# Kalshi maker-side replay (family N): results

Pre-registration: [docs/specs/2027-01-02-kalshi-maker-preregistration.md](specs/2027-01-02-kalshi-maker-preregistration.md)
(issue #110). Feasibility memo: [docs/research/2027-01-02-kalshi-cef-feasibility.md](research/2027-01-02-kalshi-cef-feasibility.md),
section A. Research only: public GET requests, no key, no account, no orders. Code:
`hft/ml/kalshi_history.py` (cache), `hft/ml/kalshi_maker.py` (replay and statistics),
`scripts/kalshi_maker.py` (`download`, `universe`, `run`, `summarize`). Data stay local in
`data/kalshi/` and `artifacts/kalshi-maker/`; neither is committed.

Status: step 0 in progress (fees read; development-window download running).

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
