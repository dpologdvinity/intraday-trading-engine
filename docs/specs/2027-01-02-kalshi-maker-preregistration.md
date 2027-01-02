# Pre-registration: Kalshi passive quoting, maker-side replay (family N, 2027-01-02)

From the survey (docs/research/2026-12-31-small-capital-trading-survey.md, shortlist item 2) and
the feasibility memo (docs/research/2027-01-02-kalshi-cef-feasibility.md, section A). Written
before any Kalshi trade or settlement file is downloaded for analysis. Owner delegated all
decisions. Research only: no account, no orders, no real money follow from a pass.

## Question

Does resting passive bids at 50 to 95 cents in economics, financial and weather markets, held
to settlement, earn a positive net return per contract under fill assumptions that do not
favour the quoter?

## Data (public API, no key; local only, never committed)

- Trades: `/historical/trades` (before the historical cutoff) and `/markets/trades`, 2021-07
  through the cutoff, paged at 1,000 rows, cached under `data/kalshi/history/`.
- Outcomes: `/historical/markets` and `/markets?status=settled` (`result`, `settlement_ts`,
  `settlement_value_dollars`).
- Quotes: 1-minute candlesticks (yes bid and yes ask OHLC) for spread and mid context only.
- Forward: the public order-book recorder (issue #109) collects depth from its start date;
  its data is not part of this replay.
- Categories come from the event and series metadata. Primary universe: Economics,
  Financials (including indices and rates) and Climate and Weather. Excluded: sports,
  politics and elections, entertainment, culture, science and technology, "mentions", and
  any single-name company market. A sports replay is a research-only secondary row.
- Fees: per-series maker fee from the official schedule, read from the fee page in a browser
  and committed as `data/kalshi/fees.json` with the access date before any return. Where the
  series is not listed, the maker fee is zero as the schedule states; a stress run charges the
  taker formula round-up(0.07 x contracts x P x (1 - P)) to every fill. No rebates or
  incentive payments are counted.

## Splits

Development 2021-07-01 to 2024-06-30; validation 2024-07-01 to 2025-06-30; final test
2025-07-01 to the historical cutoff, never read until a rule is frozen and the controller
opens it once. Becker and Burgi, Deng and Whelan cover these years, so their results are prior
evidence, not confirmation.

## Simulated policy (frozen)

- For each market in the universe: at the first trade print after the market's first hour of
  trading, and again at the first print after 14:00 ET on every later calendar day while the
  market is open, rest one bid on the outcome (yes or no) whose last traded price is in
  [0.50, 0.95], at one cent below the last print, for 10 contracts.
- At most one resting bid per market at a time; a bid that is not filled by the next decision
  point is replaced at the new price (the old one is cancelled at no cost).
- Budget: resting notional capped at $500 per market day and $5,000 in total; when the cap
  binds, the earliest-listed markets keep their bids.
- Hold every fill to settlement. No cancellation logic in the primary test, so the number is
  a hold-to-settlement maker return, as the papers measure.

## Fill models (all three reported; the pass rule names which)

- Optimistic: any taker print at or below the bid fills the remaining lot.
- Base: prints strictly below the bid fill the lot; prints at the bid fill 50% of the printed
  size.
- Pessimistic: only prints strictly below the bid fill, at 25% of the printed size.

## Trials (5)

1. `kalshi-maker-econ`: Economics series.
2. `kalshi-maker-fin`: Financials series.
3. `kalshi-maker-weather`: Climate and Weather series.
4. `kalshi-maker-all3`: the three categories pooled (the primary row).
5. `kalshi-maker-mid70`: pooled, bids restricted to [0.70, 0.90] (the memo's favoured band).

Controls (not trials): taker buys at the same prints (the opposite side of each fill); random
resting bids at matched prices and times; sports replay; the taker-fee stress run; the 2021-22
and 2023-24 halves of the development window.

## Statistics and pass rule

Unit: one settled contract lot; clusters: events (contracts in one event are correlated).
Net return per contract = settlement value - fill price - fees. Moving-block bootstrap over
event clusters, 98.75% interval, 10,000 resamples. Pass: interval low > 0 under the base fill
model; mean > 0 under the pessimistic model; at least two of three calendar-year blocks
(2021-22, 2023, 2024 H1) positive; deflated Sharpe on monthly aggregated returns at
`ledger_trials() + 5` in both forms (conventions v2); CSCV PBO across the 5 trials.
Candidate: DSR >= 0.9 (ledger form) and PBO < 0.5. Power note: detecting a 1.9% mean against
a 33% per-contract standard deviation at 80% power needs about 2,400 independent contracts;
event clustering raises that, and the effective count is reported. `--record` once by the
controller; the validation window is opened only for a candidate.

## What cannot be simulated (disclosed with the result)

Queue position ahead of the resting bid; whether the bid would have changed other
participants' behaviour; cancellation before scheduled releases (the primary test assumes
none, which overstates adverse selection and understates a real quoter's skill); order-book
depth before the recorder started.

## What a result means

Candidate: a separate design spec for a forward paper-style shadow quoter fed by the recorder
(no orders), then an owner decision on any account or real-money trial, which also needs the
owner's state of residence confirmed against the category list. Pass below the gate: the
recorder keeps running and the study is re-run on the validation window once. Fail: the
lever is closed.
