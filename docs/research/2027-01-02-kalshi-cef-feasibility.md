# Feasibility of two new studies: Kalshi maker quoting and closed-end fund discounts

Date: 2027-01-02. Status: research memo, no code, no orders, no accounts created.
Dagger (†) marks a figure seen only in a secondary summary, not in the primary source.

Scope. The survey ([small-capital trading survey](2026-12-31-small-capital-trading-survey.md))
ranked two ideas: a Kalshi maker-side study and a long-only closed-end fund (CEF) discount
basket. This memo asks whether each can be tested honestly with data an individual can get
for free or cheaply, and drafts a pre-registration skeleton for each. Neither skeleton is
frozen. Every parameter below is a proposal for the pre-registration, not a result.

Probing rule. The Kalshi probes used unauthenticated `curl` GETs on 2027-01-02 against
`https://api.elections.kalshi.com/trade-api/v2`. The Kalshi fee PDF and the CEFConnect legal
page answered scripted requests with a block or HTTP 429. Neither was worked around.

## Verdicts

| | Data | Legal for a US individual | Honestly testable |
| --- | --- | --- | --- |
| A. Kalshi maker | Yes, free, public, back to mid-2021 (trades, settled outcomes, 1-minute bid/ask candles). No historical order books. | Account: yes. Sports contracts are contested by state; economics, finance and weather were not named in the actions found. | Partly. Adverse selection and the edge sign can be tested. Fills and queue position cannot. |
| B. CEF discount | Yes, cheaply, through Tiingo NAV series (cached list shows 27 of 33 spot-checked funds, some back to 1998-1999). Coverage gaps and NAV timing need checks. | Yes, ordinary stocks on Alpaca. | Yes, on daily bars with measured spreads. Power is limited by clustered signals. |

## A. Kalshi maker-side quoting

### A1. Public API

All endpoints below returned HTTP 200 with no key. Counts are from one probe each.

| Endpoint | Probe result |
| --- | --- |
| `GET /markets?status=open&limit=5` | 5 markets, about 40 fields each, including bid, ask, volume, open interest, rules text ([probe](https://api.elections.kalshi.com/trade-api/v2/markets?limit=5&status=open)) |
| `GET /markets?status=settled` | Settled rows carry `result` ("yes" or "no"), `settlement_ts`, `settlement_value_dollars` |
| `GET /events`, `GET /series/{ticker}` | Event category and series metadata. Live open-event sample: Economics 50, Sports 43, Elections 31, Science and Technology 24, Politics 24, Financials 10, Entertainment 8, Climate and Weather 7 (200-event page) |
| `GET /markets/{ticker}/orderbook` | Current book only: a yes bid ladder and a no bid ladder. For one New York high-temperature market: 51 yes levels, 25 no levels, best bid 0.72, best ask 0.75 |
| `GET /markets/trades?limit=1000` | 1,000 trades per page, cursor paging. Fields: price, size, taker side, timestamp. One page spanned 4 seconds at the busiest time |
| `GET /historical/cutoff` | Live and historical tiers. Trades before 2026-11-28 are only in `/historical/trades` |
| `GET /historical/trades` | Probes returned trades at the start of every window tried from 2021-07 to 2026-02. Nothing in the January 2021 window |
| `GET /historical/markets`, `/historical/markets/{t}/candlesticks` | Settled markets with outcomes. One day of 1-minute candles returned 113 rows with open, high, low, close for both yes bid and yes ask, plus volume and open interest |

What is not available. The official page on the
[live and historical tiers](https://docs.kalshi.com/getting_started/historical_data) lists
markets, candlesticks, trades, orders and positions. It does not mention order-book
snapshots or deltas, and no such endpoint appeared in my probes. The WebSocket order-book
stream needs authentication† ([guide](https://www.quantvps.com/blog/kalshi-order-book-api-endpoints-explained)).
The page gives no earliest date, so the 2021-07 start is my own probe result.

Rate limits. The [official page](https://docs.kalshi.com/getting_started/rate_limits) lists
Basic at 200 read tokens per second, 10 tokens per request (about 20 requests per second),
and says unauthenticated requests have separate limits that it does not state. Higher tiers
need trading volume. A full history pull is thousands of requests, which is feasible.

Settled outcomes are retrievable per market, so win rates by price can be computed.

### A2. Fees

The official [fee schedule PDF](https://kalshi.com/docs/kalshi-fee-schedule.pdf) returned
HTTP 429 to a scripted request, so the figures below are from third-party summaries of it.
Someone should read the PDF and the live [fee page](https://kalshi.com/fee-schedule) in a
browser before the pre-registration is frozen.

- Taker fee: round up of 0.07 x contracts x P x (1 - P), effective 2026-07-07†
  ([summary](https://predictdesks.com/blog/guides/kalshi-fees),
  [summary](https://www.botforkalshi.com/blog/kalshi-fees-explained)). At 50 cents that is
  1.75 cents per contract; at 75 cents, 1.31 cents.
- Maker fee: zero for most series. A list of about 160 series charges round up of
  0.0175 x contracts x P x (1 - P), a quarter of the taker rate, only when a resting order
  fills. The list includes the major sports, S&P 500 ranges, CPI, payrolls, Fed markets and
  crypto† ([summary](https://degenhedge.com/kalshi-fees/)). That overlaps the finance and
  economics markets this study would prefer, so the fee table must be read per series.
- No maker rebate found. Kalshi separately runs a liquidity incentive program with payouts
  to resting orders†; its rules and eligibility are described inconsistently in secondary
  sources ([summary](https://conference.nber.org/conf_papers/f243677.pdf) cites it) and were
  not verified. It is out of scope for the first study.
- Deposits by bank transfer: no fee, $10 minimum ([help page](https://help.kalshi.com/en/articles/13823798-fees)).

The survey's Burgi, Deng and Whelan figures used a fee of 0.07 x P x (1 - P) charged to both
sides. Makers now mostly pay nothing, so the paper's post-fee maker numbers understate
current maker returns on those series.

### A3. Legal and eligibility

Not legal advice. Sources are trackers and news summaries, and they disagree on details
([overview](https://settlementinsight.com/is-kalshi-legal),
[overview](https://igamingfuture.com/prediction-markets/kalshi/legal/)).

- Accounts: open to residents of all 50 states, DC and territories†. KYC needs legal name,
  US address, Social Security number, government photo ID and a live selfie†. Minimum age 18,
  higher in some states†.
- Contested: sports contracts. Court orders or enforcement in Nevada, Michigan, Washington,
  Louisiana, Massachusetts, Ohio and Connecticut; suits in California, Kentucky and others†.
  The survey already cites the circuit split (Third Circuit for Kalshi; Fourth, Sixth, Ninth
  for the states)†.
- Not only sports. The Washington order reportedly also covers elections, politics,
  entertainment, culture, technology, science and "mentions"†. A state of residence matters
  for more than sports.
- Economics, financials and weather: I found no court order or state action naming them.
  That is an absence in trackers, not a finding of legality.
- API key: created in profile settings, Ed25519 or RSA key, no approval or minimum balance
  stated ([docs](https://docs.kalshi.com/getting_started/api_keys)). Trading needs a funded
  account, so any forward test spends real money. The repo rule that real money stays behind
  qualification makes that an owner decision.

### A4. Evidence

| Source | Sample | Maker result | Caveat |
| --- | --- | --- | --- |
| [Becker](https://www.jbecker.dev/research/prediction-market-microstructure) | 72.1 million trades, June 2021 to 25 November 2025 | Makers +1.12% per trade, takers -1.12%, gross of fees. At 1 cent, takers won 0.43% against 1% implied. By category: sports +1.12%, politics +0.51%, finance +0.08% | No trader IDs. Spreads not observable. Adverse selection not tested |
| [Burgi, Deng, Whelan](https://mpra.ub.uni-muenchen.de/126350/1/MPRA_paper_126350.pdf) | 46,282 contracts, 12,403 events, up to about April 2025 | Makers -11.99%, takers -31.46% on average. Makers buying at 50 cents or more: +2.6% before and +1.9% after commission, standard deviation 33% | Fee of 0.07 x P x (1 - P) applied to both sides. Bias weaker in 2025 data. Authors note small volume limits scale |
| [Bartlett and O'Hara](https://conference.nber.org/conf_papers/f243677.pdf) | 41.6 million trades, version of 2026-07-02 | Makers earn 1.91 cents per contract in single-name markets, 0.82 cents in broad-based markets. Informed price impact is larger in single-name markets | One-sided order flow predicts maker losses in single-name markets. Averages include professional makers |

Realistic maker P&L per $100 of filled quotes. From the papers, for an average maker:

| Basis | Per $100 filled | Source |
| --- | --- | --- |
| All categories, gross | about $1.1 | Becker |
| Finance only, gross | about $0.08 | Becker |
| Bids at 50 cents or more, after the old commission | about $1.9 | Burgi et al. |

These are averages over all makers, including those with queue priority and faster
cancellation. A retail quoter is likely to fill less often and to fill adversely more often.
One individual's public project reports about 0.2% of capital over eight hours from a
liquidity-incentive strategy, and a $153 loss in one market in two hours†
([repo](https://github.com/geniuswang05/kalshi_alpha_search)). That is an anecdote, not
evidence.

Adverse selection. The risk is a quote left resting when news lands. A maker who is filled
on the wrong side pays the distance to 0 or 1 dollar, not a few cents. Bartlett and O'Hara
show one-sided flow predicts maker losses in single-name markets. Weather and data-release
markets have scheduled information (forecast updates, release times), which a simulation can
flag but a resting quote cannot cancel in time.

### A5. Pre-registration skeleton

Question. Does posting passive bids at prices of 50 cents or more in non-sports markets earn
a positive return after fees, under fill assumptions that do not favor the quoter?

Data (all free, public):
- Trades: `/historical/trades` and `/markets/trades`, 2021-07 to the cutoff.
- Outcomes: `/historical/markets`, `result` and `settlement_ts`.
- Quotes: 1-minute candlesticks with bid and ask OHLC, for spread and mid context.
- Forward only: a recorder that polls `/markets/{ticker}/orderbook` every few seconds for
  a fixed market list, to start collecting the depth history that does not exist. About
  10 tokens per request.

Universe. Series in Economics, Financials and Climate and Weather. Sports, politics, and
single-name entertainment markets excluded from the primary test. A sports replay may be run
as a research-only secondary, with no trading, because it holds 72% of notional volume
(Becker) and the largest bias.

Simulated policy (parameters to freeze):
- At each market's first hour, and again once per day, rest a bid on the outcome priced from
  50 to 95 cents, one contract lot, sized so total resting notional stays within a fixed
  budget (for example $500 per market day).
- Hold to settlement. No cancellation logic in the primary test, so the result is a
  hold-to-settlement maker return, which is what the papers measure.

Fill model, three versions reported side by side:
- Optimistic: a taker trade at or below the bid fills the order.
- Base: fill only when a taker trade prints strictly below the bid, or at the bid with a
  queue fraction of 50% of the printed size.
- Pessimistic: fill only on strictly lower prints, at 25% of printed size.

Costs. Per-series maker fee from the fee table (zero for most), plus the taker-fee formula
for a stress run. No rebates counted.

Pass rule, aligned with the repo's ledger convention. Lower end of the 98.75% moving-block
bootstrap interval of mean net return per contract above 0 under the base fill model, mean
above 0 under the pessimistic model, at least two of three calendar-year blocks positive,
and a deflated Sharpe ratio gate as in the other families. Blocks by event, because
contracts in one event are correlated. Roughly, detecting a 1.9% mean against a 33%
per-contract standard deviation at 80% power needs about 2,400 independent contracts, by
the usual two-sided formula; clustering within events raises that.

Splits. Development 2021-07 to 2024-06, validation 2024-07 to 2025-06, final test
2025-07 to the cutoff, untouched until the rule is frozen. Becker's and Burgi's samples
overlap these years, so their results are prior evidence, not independent confirmation.

Controls. Taker buys at the same prices and the same markets (the opposite side of each
fill). Random bids at matched prices and times. Finance-only and weather-only rows
separately, since Becker's finance gap is 0.17 percentage points.

What cannot be simulated, to be stated in the pre-registration:
- Queue priority. Public trades do not show the depth ahead of a resting order.
- Whether our bid would have been filled, or would have changed others' behavior.
- Cancellation before news. The primary test assumes none, which overstates adverse
  selection for a real quoter and understates skill.
- Order-book depth history before the recorder starts.

A positive simulated result would justify only a small real-money forward trial, which is an
owner decision, not a test pass.

## B. Closed-end fund discount mean reversion, long-only

### B1. NAV data sources

| Source | History | Frequency | Terms | Scriptable | Status |
| --- | --- | --- | --- | --- | --- |
| Tiingo NAV series (symbols like `X<ticker>X`, exchange NMFQS) | Spot check below: start dates 1998 to 2015 | Daily; NAVs available after 12 AM Eastern ([docs](https://www.tiingo.com/documentation/end-of-day)) | Internal and personal use on the free plan† ([summary](https://github.com/adarbari/algo-trading/pull/605)) | Yes, EOD API | Best candidate; owner already pays for Tiingo |
| CEFConnect | Unknown | Daily | Legal page request was blocked; terms unread ([page](https://www.cefconnect.com/Footer/Legal.aspx)) | No public API found; do not scrape | Excluded |
| Nasdaq Data Link CEFUR database | From 2012-05-11†, 230+ fields including NAV | Daily† | Paid or unclear | Yes | Possible cross-check ([listing](https://data.nasdaq.com/databases/CEFUR)) |
| Commercial APIs (Marchantech) | 20+ years of NAV† | Daily† | Paid | Yes | Unpriced ([listing](https://www.marchantech.com/us-cefs/)) |
| Yahoo NAV symbols | Unverified | Daily | CSV download now paid; terms restrictive | Fragile | Excluded; `XNAV` is an unrelated ETF ([Yahoo](https://finance.yahoo.com/quote/XNAV/history/)) |
| Nasdaq.com fund pages | Up to 10 years† | Daily | Free, manual, one ticker at a time | No | Spot checks only |
| SEC N-PORT and N-CEN | Filings | N-PORT public monthly reporting delayed to November 2027 for large groups, and a rollback to quarterly has been proposed† ([summary](https://www.klgates.com/thought-leadership/Fast-Track-to-Fine-Tuned-How-the-SECs-New-Form-N-PORT-Proposed-Amendments-Refine-the-Rules-for-Fund-Reporting-3-2-2026)) | Free | Yes | Too sparse for a daily signal. Useful for leverage (N-CEN) |
| Fidelity and Schwab screeners, sponsor NAV files | Not researched | | | | Not checked; assumed not scriptable |

Local check on the Tiingo path. The cached Tiingo ticker list in the repo (fetched
2026-12-31, 109,909 rows) holds 643 mutual-fund NAV symbols on exchange NMFQS. Of 33 CEF
tickers I tested by name, 26 have an `X<ticker>X` series active through 2026-12-30, with start
dates such as PTY 2003, GAB 1999, NAD 1999, NUV 1999, PDI 2012, BST 2014. Six have none:
ADX, BIGZ, BCAT, CEF, PAXS and OXLC. ASA has a series only from 2024. ECC's NAV series ends in 2018
though the fund still trades. So coverage is partial, and some series stop. A developer
reports mapping 273 of 332 CEFs on a 2026-10-08 list†, and warns that a symbol pattern alone
can hit a real open-end fund ([notes](https://github.com/adarbari/algo-trading/pull/605)).
The pre-registration needs a fund-by-fund mapping audit before any return is computed, in
the way earlier families audited identity.

Other caveats:
- The NAV for day D is posted after midnight, so a signal from that NAV cannot trade the
  close of D. The skeleton below lags execution by one day.
- It is unverified whether the NAV series carry distributions. Total-return NAV must be
  built from the fund's own price-series dividends reinvested at NAV, and checked on a
  few funds against sponsor reports.
- Survivorship: traditional CEFs fell from 634 at year-end 2011 to 364 at year-end 2025
  ([ICI](https://icifactbook.org/pdf/2026-factbook-ch5.pdf)†). Merged and liquidated funds
  must be in the panel. The cached list does keep ended tickers, but how many CEFs it keeps
  is unmeasured.

### B2. Universe, liquidity and leverage

- Count: 816 CEFs at year-end 2025, of which 364 traditional exchange-listed, 148 interval,
  130 tender-offer and 174 business development companies†
  ([ICI](https://icifactbook.org/pdf/2026-factbook-ch5.pdf)). Interval and tender-offer
  funds do not trade on exchanges, and BDCs price NAV quarterly, so the tradable set is the
  364 traditional funds.
- Spreads. No study gives a clean average. Practitioner sources say small funds often trade
  under $1 million a day with spreads of several cents on a share in the low teens†, about
  0.5% for a $12 fund with a 6-cent spread ([article](https://www.mutualfunds.com/closed-end-funds-channel/how-to-trade-closed-end-funds/)).
  Municipal CEF spreads of about 0.5% appear in a survey†
  ([survey](https://www.researchgate.net/publication/270692119_Closed-End_Funds_A_Survey)).
  So 10 to 30 basis points of half-spread is plausible for mid-size funds and optimistic for
  small ones. It is measurable: the repo's notes say free Alpaca keys return SIP quotes from
  2016, so spreads per fund can be measured directly instead of assumed.
- Sectors: municipal, taxable bond, equity, covered-call and senior-loan funds. Discount
  behavior differs by sector, so the basket control must be sector-aware.
- Leverage. At year-end 2023, 217 traditional CEFs had $46.8 billion of structural leverage,
  average ratio 28%† ([ICI](https://www.ici.org/system/files/2024-05/per30-05.pdf)). Leverage
  amplifies NAV moves and is a risk when rates rise. N-CEN gives it per fund, annually.

### B3. Evidence

| Source | Finding | Relevance |
| --- | --- | --- |
| [Lee, Shleifer, Thaler 1991](https://www.jstor.org/stable/2328690) | Discounts co-move across funds and with small stocks; consistent with retail sentiment | Discount is a sentiment gauge. Large discounts tended to precede higher NAV performance† |
| [Pontiff 1996](https://personal.utdallas.edu/~yexiaoxu/CFDDP.pdf)† | Discounts are larger for funds with higher idiosyncratic risk, lower yield and higher spreads; returns to the discount come mainly from its mean reversion | Costly arbitrage keeps discounts open, which also means the cost-adjusted edge may be small |
| Chay and Trzcinka 1999† | A 10% premium was offset by a 1.8% to 2.4% NAV shortfall over the next year, equity funds only | Part of the discount can be rational pricing of manager skill |
| Practitioner backtests | None found. A search for z-score rules returned educational pages and no net-of-cost results | US net trading returns remain unmeasured, as the survey said |
| Country-fund study† | A mean-reversion rule earned 5 to 7% a year excess on 15 funds | Tiny sample, old, foreign funds |
| [ICI activism report](https://www.ici.org/system/files/2026-04/per-32-03.pdf)† | Activist tenders narrow discounts, then they widen back near prior levels within a year | Activist-driven narrowing is temporary |
| [AICA on Q4 2025](https://aicalliance.org/closed-end-funds-grow-larger-cheaper-in-q4-2025/) | Average discount -6.89% at end-2025 against -4.89% over 25 years | Wide discounts now. Nuveen reads 2025 differently†, and the 2022 widening is not separately sourced |

Net-of-cost effect sizes: none found for US funds. The survey's 0 to +3 percentage point
range stays unsupported.

### B4. Pre-registration skeleton

Question. After costs, do long positions in CEFs with unusually wide discounts beat an
equal-weight basket of the same CEFs, and is the excess coming from the discount closing
rather than from NAV return?

Universe. US-listed traditional CEFs with an audited NAV series mapping, at least 252
trading days of NAV and price history, median 60-day dollar volume above a floor to be
frozen (proposal $200,000), price above $3. Include funds that later delisted, merged or
liquidated. Exclude interval funds, tender-offer funds and BDCs. Report by sector group.

Data. NAV: Tiingo `X<ticker>X` close. Price and dividends: Tiingo EOD of the fund itself.
Spreads: Alpaca historical SIP quotes sampled per fund-year. Leverage: SEC N-CEN, used as a
descriptive split, not a filter.

Signal. Discount d(t) = price close(t) / NAV(t) - 1. z(t) = (d(t) - mean of d over the prior
252 trading days) / standard deviation of d over the same days, excluding day t. Entry
candidate when z(t) <= -2.0. Grid limited to entry thresholds of -1.5, -2.0, -2.5 and exit
at z >= 0 or 63 trading days, whichever is first. Six to nine trials total, declared in
advance so the deflated Sharpe ratio counts them.

Timing. NAV(t) is public after midnight. The decision uses close(t) and NAV(t) and executes
at the close of t+1, at the measured bid or ask of that day. This avoids using a NAV that was
not available.

Portfolio. Equal weight, up to 10 positions, one position per fund, $5,000 budget. Daily
decisions at the close, long only, no leverage, fractional shares where Alpaca supports
them.

Costs. Half-spread per fund measured from quotes (fallback 20 basis points per side, stress
at 2x and 3x), $0 commission, no borrow. Distributions included in return. No tax modeling.

Controls:
1. Equal-weight basket of all universe CEFs over the same dates, same cost model.
2. The same funds' own NAV total return over each holding period, to split return into
   discount change and NAV return.
3. Random entry dates per fund with matched hold length.
4. A sector ETF or index fund matched to the sector group, for context.

Splits. Development 2004 to 2019 (limited by NAV start dates, so early years have few funds),
validation 2020 to 2022, final test reserved from 2023, using the repo's reserved-session
guard. The 2020 discount blowout and 2022 widening will dominate the signal counts, so the
pre-registration reports effective independent signal clusters, not only trades.

Pass rule. Same family convention as the ledger: excess over the equal-weight CEF basket
per trade with a 98.75% moving-block bootstrap lower bound above 0, positive at 3x costs, a
positive share of years, and the deflated Sharpe ratio gate. Excess must come mostly from
discount change, not NAV return, or the signal is a disguised momentum or sector bet.

Known limits: NAV series gaps, total-return NAV construction, clustered signals in a few
stress periods, leverage, and small funds whose real spreads may exceed the assumed cost.

## Cheapest path

- Kalshi: no spend. Pull trades, outcomes and 1-minute bid/ask candles from the public API
  at a polite request rate, freeze the skeleton, run the replay. Start the forward order-book
  recorder at once, because depth history cannot be bought later.
- CEF: Tiingo NAV plus EOD for the universe, using the existing subscription if still
  active, plus Alpaca SIP quotes for spreads. Audit the NAV symbol mapping first.

## Open items for the owner or the next agent

1. Read the fee PDF and the live fee page in a browser to confirm maker fee series.
2. Confirm state of residence before any Kalshi account work, and decide on real-money
   forward testing, which is not authorized by this memo.
3. Check whether the Tiingo subscription is still active; NAV downloads need it.
4. Run the fund-by-fund NAV mapping audit before the CEF pre-registration is frozen.
