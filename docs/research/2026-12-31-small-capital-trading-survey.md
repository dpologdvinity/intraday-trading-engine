# What makes money for a small-capital trader: evidence survey (2026-12-31)

Written for the owner's request to research quants, day trading, algorithmic trading and
high-frequency trading, with about $5,000 of capital, $30 a month, a laptop and free or cheap
data.

How to read the figures: plain figures were confirmed in a primary document on 2026-12-31, such
as a paper, regulator page, exchange fee schedule, company filing, fund-sponsor page or official
documentation. A dagger (†) marks a figure I could not confirm in a primary document because it
comes from a search-result summary, a news or data page, or a source that blocked access;
re-check it before quoting it outside this repository. "Derived" means my arithmetic from stated
assumptions, "my estimate" a judgment, and "unverified" that no source was found.

## Executive summary

No approach reviewed doubles $5,000 in a month, and none beats an index fund after costs with
high confidence. Day trading loses for almost everyone who tries it: in Taiwan under 1% of day
traders profit predictably, in Brazil 97% of persistent ones lost, and in India 87.7% of
derivatives traders lost in FY26. High-frequency profit needs exchange connections costing
$11,000 to $24,000 a month each and wins races lasting microseconds, so a laptop cannot reach
it. FINRA replaced the pattern day trader rule on 2026-06-04, so regulation no longer blocks
frequent trading; the economics still do. Treasury bills yield 4.46%, or $223 a year on $5,000,
and every strategy should be judged against that. The best documented edges are worth a few
points a year, which is $100 to $300. Ranked next steps: a bill-ETF floor, a Kalshi maker study,
the accruals sleeve, a closed-end fund basket and index timing tests.

## 1. Retail day trading outcomes

| Study | Population | Finding |
| --- | --- | --- |
| [Barber, Lee, Liu, Odean 2014](https://faculty.haas.berkeley.edu/odean/papers/day%20traders/The%20Cross-Section%20of%20Speculator%20Skill.pdf) | Taiwan 1992-2006; day trading was 17% of volume | About 20% of the 277,000 heavier day traders made money after fees in a given year, but only about 4,000 (under 1%) did so predictably. The top 500 earned 61.3 bp a day before fees and 37.9 bp after; traders with prior losses lost about 29 bp a day after fees. |
| [Chague, De-Losso, Giovannetti 2020](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3423101) | Brazil index futures; 19,646 starters in 2013-2015 | Of 1,551 who persisted over 300 days, 97% lost money net of fees; 1.1% beat the minimum wage and 0.5% a bank teller's pay; no evidence of learning |
| [Jordan and Diltz 2003](https://rpc.cfainstitute.org/research/financial-analysts-journal/2003/the-profitability-of-day-traders) | US day traders | About twice as many lose money as make money; about 20% were more than marginally profitable; sample details † |
| [Barber and Odean 2000](https://faculty.haas.berkeley.edu/odean/papers%20current%20versions/individual_investor_performance_final.pdf) | 66,465 US households, 1991-1996 | The most active fifth earned 11.4% a year, the market 17.9%, the least active 18.5% |
| SEBI [2025](https://www.sebi.gov.in/sebi_data/attachdocs/jul-2025/1751900271726.pdf) and [2026](https://www.sebi.gov.in/sebi_data/attachdocs/aug-2026/1787236407005.pdf) | India, individual equity-derivatives traders | 91.0% lost money in FY25 and 87.7% in FY26; 92% of FY26 losses came from options |
| [Beckmeyer, Branger, Gayda 2023](https://wp.lancs.ac.uk/fofi2024/files/2024/04/FoFI-2024-146-Leander-Gayda.pdf) | US zero-day index options | Retail lost $241,000 on an average day in 2021-2023 and $350,000 since May 2022; over $90 million of more than $125 million lost was transaction costs |
| [Bryzgalova, Pavlova, Sikorskaya 2023](https://www.sikorskaya.net/files/Bryzgalova_Pavlova_Sikorskaya_2023.pdf) | US retail options | Average spread paid of 12.6%; retail loses money on average |

Costs consume much of even the best skill: the top Taiwanese traders gave up about 23 bp of
61.3 bp a day to fees and taxes. Barber and Odean attribute excess trading to overconfidence.
SEBI finds that higher turnover goes with higher loss rates, that experience does not help
(about 90% of traders who lost two years running lost again), and that 99% of the profits of
foreign and proprietary traders came from algorithmic entities. Buying before a rise and
selling before a fall many times an hour needs a persistent sign forecast at horizons of
minutes, and Taiwan's exchange records found about 4,000 people a year who had one.

## 2. High-frequency trading: what it needs and where the profit is

- **Connectivity.** Nasdaq charges $11,000 a month plus $1,100 to install for a 10 Gb fiber
  connection ($18,500 for the Ultra tier), before cabinet space at $165 per rack unit and power
  at $550 per kVA ([price list](https://www.nasdaqtrader.com/trader.aspx?id=pricelisttrading2)).
  NYSE charges $24,000 a month plus $15,000 to start for a 10 Gb pair of circuits, and $19,000 a
  month for a 4 kW partial-cabinet bundle ([schedule dated 2026-12-18](https://www.nyse.com/publicdocs/nyse/Wireless_Connectivity_Fees_and_Charges.pdf)).
  CME prices were not found (unverified). A firm needs several venues.
- **Speed.** The modal latency-arbitrage race lasts 5 to 10 millionths of a second, involves
  about 20% of volume in the FTSE 100 sample, is dominated by six firms (over 80% of wins and
  losses) and costs other traders roughly 0.5 bp of value traded
  ([Aquilina, Budish, O'Neill](https://ericbudish.org/files/Quantifying-the-High-Frequency-Trading-Arms-Race.pdf)).
  A home connection adds 1 to 20 milliseconds, 100 to 4,000 times a race (derived). The New
  York to Chicago fiber line cost an estimated $300 million
  ([Budish, Cramton, Shim](https://cramton.umd.edu/papers2015-2019/budish-cramton-shim-hft-frequent-batch-auctions.pdf)).
- **Earnings.** Market makers earn a sliver on huge volume: Virtu had one losing day in 1,238
  from 2009 to 2013 on adjusted net trading income ([S-1](https://www.sec.gov/Archives/edgar/data/0001592386/000104746914002070/a2218589zs-1.htm))
  and $3,632.1 million of revenue in 2025 ([8-K](https://www.sec.gov/Archives/edgar/data/1592386/000159238626000003/exhibit991q425.htm)).
  The ES-SPY race alone was worth about $75 million a year (Budish et al.).
- **Where the profit comes from.** The SEC staff review lists passive market making, arbitrage,
  structural and directional strategies. Passive market-making profit comes from "earning a
  spread between bids and offers", often with rebates, not directional moves, and HFT is "not
  solely, or even primarily, characterized by passive market making" ([SEC 2014](https://www.sec.gov/files/marketstructure/research/hft_lit_review_march_2014.pdf)).
  Short-interval price changes are mainly driven by order flow imbalance
  ([Cont, Kukanov, Stoikov](https://arxiv.org/abs/1011.6402)). No source attributes HFT profit to
  minute-scale forecasts, and this repository agrees: 84 day-trading variants earned about the
  trading cost ([results](../ml-daytrader-results.md)) and intraday momentum lost after costs
  ([results](../intraday-momentum-results.md)).
- **Reach from a laptop: none.** Alpaca's free plan streams only IEX in real time with 30
  WebSocket symbols, and $99 a month adds all exchanges ([Alpaca](https://docs.alpaca.markets/us/docs/about-market-data-api)).
  IEX carried about 4.3% of US volume in the third quarter of 2026 ([IEX](https://www.iex.io/news) †).
  That supports daily to hourly research, not queue position.

## 3. Rules for rapid trading in a small US account (changed in 2026)

- **Pattern day trader rule: replaced.** FINRA Regulatory Notice 26-10 (SEC approval
  2026-04-14, effective 2026-06-04) replaces the day-trading margin rules "in their entirety"
  with intraday margin standards. It eliminates the day-trade count for designating a pattern
  day trader (the old test, four day trades in five business days, is not restated in the
  notice †) and the $25,000 minimum. No replacement fixed minimum is stated and maintenance
  margin is unchanged. Firms may phase in until 2027-10-20, so a broker can still run the old
  rule ([FINRA](https://www.finra.org/rules-guidance/notices/26-10); Interactive Brokers says
  unmigrated accounts do, [IBKR](https://www.interactivebrokers.com/support/faq/articles/30120575) †).
- **Alpaca.** Every account is a margin account, with margin and shorting from $2,000 of equity
  and 2x buying power by default ([account plans](https://docs.alpaca.markets/us/docs/account-plans)).
  Its rule page says the $25,000 minimum "has been removed" and that an intraday margin deficit
  brings a margin call within two business days and a 90-day freeze if unmet by the fifth,
  except for deficits under the lesser of 5% of equity or $1,000
  ([rule page](https://docs.alpaca.markets/us/docs/the-intraday-margin-rule)). The old day-trade
  limit is obsolete here; buying power and costs now limit trading many times an hour.
- **Cash accounts.** Settlement has been T+1 since 2024-05-28 ([SEC](https://www.sec.gov/newsroom/press-releases/2023-29)).
  Selling a security before it is paid for with settled funds is a good-faith violation; three
  in 12 months, or one free-riding violation, bring a 90-day settled-cash-only restriction
  ([Fidelity](https://www.fidelity.com/trading/faqs-trading-restrictions)). Each settled dollar
  can round-trip once a day, so $5,000 supports $5,000 of round trips a day, as one trade or
  several (derived).
- **Futures and tax.** A micro E-mini S&P 500 contract is $5 per index point, about $37,000 at
  an index near 7,400, so a 1% move is about 7% of $5,000 (derived from a
  [broker guide](https://www.webull.com/blog/334-Micro-E-Mini-Futures-A-Complete-Guide-to-Contract-Specs-Margins-and-Trading) †).
  Short-term gains are ordinary income ([IRS Topic 409](https://www.irs.gov/taxtopics/tc409));
  regulated futures are taxed 60% long-term and 40% short-term regardless of holding period
  ([IRS Pub. 550](https://www.irs.gov/pub/irs-pdf/p550.pdf)).

## 4. Strategy classes reachable by an individual

Baseline for every row: 3-month bills yielded 4.46% on 2026-12-30 ([FRED](https://fred.stlouisfed.org/series/DGS3MO)),
the effective funds rate 4.14% ([FRED](https://fred.stlouisfed.org/series/DFF)), and SGOV, a
0-3 month bill ETF, a 4.05% 30-day SEC yield after a 0.09% fee ([iShares](https://www.ishares.com/us/products/314116/ishares-0-3-month-treasury-bond-etf)).
"Family K" and "family J" are this repository's pre-registered studies. The range column is my
estimate of the net annual excess over holding an index fund, unless it says bills.

| Class | Evidence and what it shows | Range (my estimate) | Capital, cost, access | Tail risk | Pre-registered test |
| --- | --- | --- | --- | --- | --- |
| Overnight index premium | S&P 500 1993-2022: $1 became $17.50 held overnight only, $15.20 held throughout, $0.873 intraday only ([Elm Wealth](https://elmwealth.com/night-moves-overnight-drift/)), or 10.0%, 9.5% and -0.5% a year (derived). The edge over holding, about 0.5 pp a year, is gone at 0.09 bp per side against SPY's half-spread near 0.07 bp at a one-cent quote (derived). Repo, 46 stocks: +1.4 bp a night net, interval -2.1 to +4.9 ([results](../overnight-auction-results.md)) | -1 to +0.5 pp | Any size; 252 round trips a year | Index gap risk; may fade | [Family K](../specs/2026-12-31-index-timing-preregistration.md) rule 1 against intraday-only and placebo nights |
| Turn of month | +0.15% a day in the four-day window against -0.001% on the other 16 days, 1926-2005 ([McConnell and Xu](https://ideas.repec.org/a/taf/ufajxx/v64y2008i2p49-64.html)); about 7% a year gross, $360 on $5,000, if it persisted (derived); later persistence not found | -1 to +2 pp, mostly less risk | Any size; 24 trades a year | Equity risk four days a month | Family K rule 2, random windows |
| Pre-FOMC drift | +49 bp in the 24 hours before announcements, 1994-2011 ([NY Fed](https://libertystreeteconomics.newyorkfed.org/2012/07/the-puzzling-pre-fomc-announcement-drift)); it "essentially disappeared after 2015", about 9 bp against 5 bp on other days in 2016-2019 ([Kurov et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7525326/)). $196 a year at 49 bp, $36 at 9 bp (derived) | 0 to +1 pp | Any size; 8 trades a year | Effect gone | Family K rules 3-4 |
| Trend following on indices | A 10-month average cut a five-asset drawdown from 46% to under 10% ([Faber](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=962461) †). SG Trend gained 27.3% in 2022 ([Hedgeweek](https://www.hedgeweek.com/trend-followers-turn-leaders-ctas-deliver-record-returns-2022/)) and 2.4% in 2025, and has compounded 5.3% a year since 2000 with a 20.6% maximum drawdown ([Top Traders Unplugged](https://www.toptradersunplugged.com/trend-following-performance-report-december-2025/)) | -2 to +1 pp, big drawdown cut | Any size; ETFs; the fallback sleeve already filters at 200 days | Whipsaw | 10-month average on SPY, QQQ and bonds, 1993-2022, at 3x costs |
| Equity factors (momentum, value, quality, low accruals) | Returns fall 26% out of sample and 58% after publication ([McLean and Pontiff](https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12365) †); 65% of 452 anomalies fail at a t-statistic of 1.96 ([Hou, Xue, Zhang](https://academic.oup.com/rfs/article/33/5/2019/5236964)); accruals returns were no longer reliably positive by 2011 ([Green et al.](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.1110.1320) †). Repo: low accruals +364 bp per 63-day trade (+293 bp on point-in-time members), DSR 0.73 (0.60), below the 0.9 gate ([fundamentals](../fundamentals-factors-results.md), [sprint 2](../idea-sprint-2-results.md)) | 0 to +3 pp | 25 names at $200 by fractional shares; free data | Crowding, survivorship | Accruals shadow sleeve, then family J |
| Earnings drift | Gone for large stocks since 2006 ([Martineau](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3111607) †); all 10 broad-universe variants failed here ([results](../earnings-drift-broad-results.md)) | About 0 | Micro-caps have wide spreads | Costs | Done |
| Leveraged ETFs to scale an edge | FINRA calls daily-reset funds "typically unsuitable" beyond one session ([09-31](https://www.finra.org/rules-guidance/notices/09-31)). TQQQ returned 39.1% a year since 2010 ([ProShares](https://www.proshares.com/our-etfs/leveraged-and-inverse/tqqq)) but fell 79% in 2022 ([data](https://www.investmentvisual.com/etfs/tqqq/returns) †). Growth is r + L(mu - r) - L^2 s^2 / 2 ([Thorp](https://gwern.net/doc/statistics/decision/2006-thorp.pdf)): with a 10% index return, 4.46% bills and 0.9% fees, 3x earns 8.7% at 16% volatility and 2.2% at 20%, against 8.7% and 8.0% unlevered (derived) | Negative to +1 pp | Any size; no margin | Ruin in bear years | Only after family K passes |
| Options premium (put writing, covered calls) | PUT index 1986-2018: 9.54% a year against 9.80% for the S&P 500, volatility 9.95% against 14.93%; 2006-2018 worst drawdown -32.7% against -50.9% ([Bondarenko](https://cdn.cboe.com/resources/spx/bondarenko-oleg-putwrite-putw-2019.pdf)) | About 0, less risk | One cash-secured SPY put needs about $73,600 (SPY $736.27 †); Alpaca Level 1 allows cash-secured puts, Level 3 spreads ([Alpaca](https://docs.alpaca.markets/us/docs/options-trading)) | VIX +115.6% on 2018-02-05; XIV and SVXY lost over 90% ([Cboe](https://cdn.cboe.com/resources/education/research_publications/after-the-volpocalypse-market-observation.pdf)) | Not feasible at this size |
| Crypto carry and arbitrage | Carry averaged above 10% and reached 60% a year, but cash-and-carry is "risky due to spikes in margins and liquidations" ([BIS](https://www.bis.org/publ/work1087.htm)). The CME basis was below 4% around June 2026 and about 3.3% in early July ([Crypto Daily](https://cryptodaily.co.uk/2026/07/bitcoin-futures-basis-post-cpi-reset-leverage)). Cross-exchange gaps are "much larger across than within countries" ([Makarov and Schoar](https://personal.lse.ac.uk/makarov1/published-papers/trading-and-arbitrage-in-crypto-markets.pdf)) | Below bills | Coinbase perpetual-style futures since 2025-07-21, nano BTC 0.01 BTC or about $500 ([Coinbase](https://www.coinbase.com/blog/coming-july-21-us-perpetual-style-futures) †); Kraken on Bitnomial, announced 2026-05-29 ([Kraken](https://blog.kraken.com/product/kraken-derivatives-us/first-cftc-regulated-perpetual-futures-for-us-traders)); Alpaca spot 15 bp maker, 25 bp taker, no shorting ([Alpaca](https://docs.alpaca.markets/us/docs/crypto-trading)) | Venue failure; October 2025 forced over $19 billion of closures ([CoinGecko](https://www.coingecko.com/learn/october-10-crypto-crash-explained)); BTC near $49,950 on 2026-12-30 ([Twelve Data](https://twelvedata.com/markets/499377/crypto/coinbase-pro/btc-usd/historical-data)) | Not recommended at 2026 yields |
| Prediction markets (Kalshi) | 72.1 million trades: takers lost 1.12% and makers gained 1.12% per trade before fees ([Becker](https://www.jbecker.dev/research/prediction-market-microstructure)). 300,000 contracts to April 2025: average returns after fees were -12.0% for makers and -31.5% for takers, but makers buying at 50 cents or more earned +1.9% after commission, and the bias is shrinking ([Burgi, Deng, Whelan](https://mpra.ub.uni-muenchen.de/126350/1/MPRA_paper_126350.pdf)) | 0 to +6 pp; ceiling near 19 pp | From a few hundred dollars; the fee in that sample was 0.07 x price x (1 - price) per contract, 3.5% of a 50-cent price, and the current schedule was not read | Courts split on sports contracts by 2026-12-14: Third Circuit for Kalshi; Fourth, Sixth and Ninth Circuits and Massachusetts for the states ([summary](https://www.recordinglaw.com/data-stories/kalshi-circuit-split-bet-or-swap/) †) | Replicate the 50-cent-and-above maker result at current fees |
| Closed-end fund discounts | Discounts reflect sentiment and costly arbitrage ([Lee, Shleifer, Thaler](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=987263) †). US average -6.89% at end-2025 against -4.89% over 25 years ([AICA](https://aicalliance.org/closed-end-funds-grow-larger-cheaper-in-q4-2025/)); activist tenders come near net asset value, but discounts widen back within a year per an industry group ([ICI](https://www.ici.org/files/2025/cef-activism.pdf) †). US net trading returns not found | 0 to +3 pp | A few hundred dollars per fund; long-only; NAV history may cost money (unverified) | Leverage, return-of-capital distributions | Discount z-score basket against an equal-weight CEF universe |
| Merger arbitrage | About 4% a year excess after costs, 1963-1998, beta 0.49 in down markets ([Mitchell and Pulvino](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=268144) †). MNA returned 2.8-3.1% a year over ten years ([PortfoliosLab](https://portfolioslab.com/symbol/MNA) †); median annualized spreads were about 8.1% in Q2 2026 ([Merger Fund](https://seekingalpha.com/article/4939829-the-merger-fund-q2-2026-commentary) †) | Bills plus 0 to 2 pp | About $500 per deal, 10 deals; cash account works | Spirit fell over 47% in one day ([Glass Lewis](https://www.glasslewis.com/article/jetblue-spirit-amazon-irobot-and-the-changing-antitrust-risk-climate)) | Rule-based basket of announced cash deals |
| Pairs and statistical arbitrage | Up to 11% a year 1962-2002 ([Gatev et al.](https://academic.oup.com/rfs/article-abstract/19/3/797/1646694) †); monthly excess fell from 0.86% to 0.37% and lower ([Do and Faff](https://www.tandfonline.com/doi/abs/10.2469/faj.v66.n4.1) †); Sharpe 1.44 in 1997-2007, 0.9 in 2003-2007 ([Avellaneda and Lee](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1153505) †) | About 0 | Needs shorting; $2,000 of equity at Alpaca | Crowding | Skip |
| Numerai tournament | Staking is optional; payout and burn caps vary, for example 200% and 100% for Classic from round 1393 and 3.5% of stake for Signals ([Numerai](https://docs.numer.ai/numerai-tournament/staking)) | Unknown | NMR stake; the page states no jurisdiction limit, US eligibility otherwise unverified | Token price | A paid feedback loop, not a test |

## 5. Why "double every month" and "10x in a year" are not strategies

A 100% monthly return compounds to about 4,000 times in a year, and 10x in a year is about 21% a
month. Assumptions for the table: a 21-trading-day month, a mean monthly return of +100%,
monthly volatility equal to 100% x sqrt(12) / annual Sharpe, a lognormal monthly return
(analytic, not bootstrapped), independent months, and no gaps, margin calls or costs (derived).

| Sharpe | Monthly volatility | Daily volatility | Median month | Lose 50% or more | Double |
| --- | --- | --- | --- | --- | --- |
| 1 | 346% | 76% | 0% | 28% | 28% |
| 2 | 173% | 38% | +51% | 7% | 35% |
| 3 | 115% | 25% | +73% | 1% | 39% |

For scale, an index with 16% annual volatility (about 1% a day) and a Sharpe ratio of 0.5 would
need about 150x leverage, and a 0.7% adverse day would end it; real gaps and fat tails make
the tails above worse. In Thorp's lognormal model the growth rate at the optimal (Kelly) bet is
r + S^2/2 a year ([Thorp](https://gwern.net/doc/statistics/decision/2006-thorp.pdf)), so
doubling the median month takes S of about 4.1 even when betting exactly Kelly. The best record
documented, Renaissance's Medallion fund, averaged 66.07% gross and 39.20% net a year over
1988-2018 while growing from $20 million to $10 billion ([Cornell](https://www.cornell-capital.com/uploads/papers/medallion-fund.pdf)).
What can reach 100% in a month is a lottery ticket such as zero-day options, where retail loses
$241,000 a day on average (section 1).

## 6. What small quants actually earn

- **Quantopian.** Across 888 strategies, in-sample performance explained only 1 to 2% of
  out-of-sample behavior ([summary](https://www.cxoadvisory.com/big-ideas/in-sample-vs-out-of-sample-performance-of-888-trading-strategies/)).
  It raised $48.8 million, returned investors' money in February 2020 and took its community
  platform down on 2020-11-14 ([Wikipedia](https://en.wikipedia.org/wiki/Quantopian)); authors
  received $270,000 of royalties ([post](https://www.quantopian.com/posts/quantopian-business-update) †).
  No QuantConnect payout figures were found.
- **Funded-trader programs.** Topstep reports that 16.8% of Trading Combines started in 2025
  were passed and 33.3% of Funded Level participants were paid ([Topstep](https://www.topstep.com/risk-disclosure/));
  a ten-firm sample found 14% passing and 7% of all traders ever paid
  ([summary](https://traderssecondbrain.com/guides/prop-firm-statistics) †).
- **Hedge funds.** The HFRI composite returned 9.8% in 2024 and 12.5% in 2025
  ([HFR 2024](https://hfr-wp-s3.s3.amazonaws.com/wp-content/uploads/2025/01/24120058/2024.Q4-HFR-GIR_FINAL.pdf),
  [HFR 2025](https://hfr-wp-s3.s3.amazonaws.com/wp-content/uploads/2026/01/22133429/2025.Q4-HFR-GIR_FINAL.pdf)),
  against S&P 500 total returns of 25.0% and 17.9% ([Wikipedia](https://en.wikipedia.org/wiki/S%26P_500) †).
- **Capital against return.** A 3-point edge is $150 a year on $5,000, bills at 4.46% are $223,
  10% is $500 and 20% is $1,000. Living on $50,000 a year at 10% needs $500,000. Confirming a
  3-point annual excess at a t-statistic of 1.96 takes about 11 years at 5% tracking error and
  27 years at 8% (derived).
- **Capital-independent income.** Self-reported median total pay for software engineers is
  $300,000 at Jane Street and $627,110 at Citadel; quant developer titles were not confirmed
  ([Jane Street](https://www.levels.fyi/companies/jane-street/salaries/software-engineer/title/quantitative-developer),
  [Citadel](https://www.levels.fyi/companies/citadel/salaries/software-engineer/title/quantitative-developer)).
  At $5,000, skills earn far more than capital.

## 7. Ranked shortlist for this owner

Ranked by expected dollars a year at $5,000 within what is legal and reachable. Dollar ranges
are my estimates, and the order below rank 1 is not statistically meaningful. None of these
comes close to doubling money.

1. **Treasury-bill floor for idle cash** (designed in [the cash-yield spec](../specs/2026-12-31-cash-yield-holding-design.md)).
   Bills pay 4.46% and SGOV 4.05% after its fee, so $203 to $223 a year on $5,000, on a
   portfolio the spec says sits about 95% in cash. Cost $0. First test: paper SGOV orders in the
   fallback sleeve, then dividend reconciliation. Risk: falling rates. Confidence high.
2. **Kalshi maker-side study** (new). Takers lose more than makers in two datasets, and makers
   buying at 50 cents or more netted +1.9% after commission, although the average maker lost
   12.0%. Range $0 to $300 a year on $2,000 to $5,000; ten turns at 1.9% would be $950. First
   test: replicate the result on 2025-26 trades at current fees, then log 30 days of
   hypothetical resting orders. Risk: the court split, informed flow and a shrinking bias.
   Confidence low.
3. **Low-accruals sleeve, forward** (already in shadow). It survives the point-in-time mask
   (+293 bp per trade, DSR 0.60). Range $0 to $250 a year over the index. First test: family J
   and at least five clean shadow sessions. Risk: post-publication decay, and 11 to 27 years of
   data to prove a 3-point edge. Confidence low.
4. **Closed-end fund discount basket** (new, long-only). Discounts are wider than their
   history. Range $0 to $150 a year. First test: a pre-registered discount z-score basket
   against an equal-weight CEF universe, if NAV history is obtainable. Risk: leverage,
   return-of-capital distributions and data cost. Confidence low.
5. **Index timing, family K** (pre-registered, runs anyway). Five SPY rules on 1993-2022 data
   with placebo windows and 0.5 bp per side. Range $0 to $100 a year over holding, because the
   overnight edge over holding is about 0.5 pp and the pre-FOMC drift faded. Risk: decayed
   effects. A 2x ETF only if a rule passes. Confidence low.

Not recommended at 2026 conditions: crypto carry (basis near 3% and below bills, venue risk),
merger arbitrage (about 3% with crash risk), options premium (capital), pairs trading (decay,
shorting), any sub-minute strategy (section 2) and any leveraged buy-and-hold (section 4).

## Method note

On 2026-12-31 eight research agents gathered the first figures by web search. Their hand-backs
were misrouted to the controller, which assembled the first version of this memo (commit
180c0e1) from those unchecked summaries while the survey agent that had launched them was still
running. The survey agent then checked the load-bearing figures against primary documents the
same day and rewrote the memo. The check changed the Taiwan top-500 returns, the overnight
premium figures, the Kalshi maker return, the Numerai payout caps, the description of the SEC
staff review and a claim that a 50% drawdown was near certain under a 100% monthly target.
Figures marked † were not reachable or were blocked; no bot challenge or paywall was bypassed.
Not found: CME colocation prices, Coinbase perpetual fees, US closed-end-fund trading returns,
QuantConnect payouts, Alpaca's old PDT reset policy and any sourced small-account result.
Statistics from this repository's own experiments are in [project history](../project-history.md)
and the results documents it links.
