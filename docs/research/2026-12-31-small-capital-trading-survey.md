# What makes money for a small-capital trader: evidence survey (2026-12-31)

Written for the owner's request to research quants, day trading, algorithmic trading and
high-frequency trading, with about $5,000 of capital, $30 a month, a laptop and free or cheap
data.

How to read the figures: plain figures were read in the primary document or on the official
page during this review (FINRA, SEC, SEBI, FRED, iShares, Alpaca, the exchange fee schedules,
and the Taiwan day-trading, latency-race, BIS and Kalshi papers). A dagger (†) marks a figure
seen only in a search-result summary, an agent report or a secondary page; re-check it before
quoting it outside this repository. "Derived" means my arithmetic from the stated assumptions.
"My estimate" means a judgment, not a sourced figure. "Unverified" means no source was found.

## Executive summary

No approach reviewed doubles $5,000 in a month, and none beats an index fund after costs with
high confidence. Day trading loses for almost everyone who tries it: in Taiwan under 1% of day
traders profit predictably, in Brazil 97% of persistent ones lost, and in India 87.7% of
derivatives traders lost in FY26. High-frequency profit needs exchange connections costing
$11,000 to $24,000 a month each and wins races lasting microseconds, so a laptop cannot reach
it. FINRA replaced the pattern day trader rule on 2026-06-04, so regulation no longer blocks
frequent trading; the economics still do. Treasury bills yield 4.46%, or $223 a year on $5,000, and
every strategy should be judged against that. The best documented edges are worth a few points
a year, which is $100 to $300. Ranked next steps: a bill-ETF floor, a Kalshi maker study, the
accruals sleeve, a closed-end fund basket and index timing tests.

## 1. Retail day trading outcomes

| Study | Population | Finding |
| --- | --- | --- |
| [Barber, Lee, Liu, Odean 2014](https://faculty.haas.berkeley.edu/odean/papers/day%20traders/The%20Cross-Section%20of%20Speculator%20Skill.pdf) | Taiwan 1992-2006; day trading was 17% of volume | About 450,000 people day traded in an average year. About 20% of 277,000 heavier traders made money after fees in a given year, but only about 4,000 a year (under 1%) did so predictably. The top 500 earned 61.3 bp a day before fees and 37.9 bp after; traders with prior losses lost about 29 bp a day after fees. |
| [Chague, De-Losso, Giovannetti 2020](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3423101) | Brazil index futures, everyone who started in 2013-2015 | Of 1,551 who persisted over 300 days, 97% lost money; 1.1% beat the US$16 daily minimum wage and 0.5% a bank teller's US$54; no learning † |
| [Jordan and Diltz 2003](https://www.semanticscholar.org/paper/The-Profitability-of-Day-Traders-Jordan-Diltz/c495c9e303835dc65d2af70d98dd545c75e092b7) | 324 US day traders, 1998-1999 | 35.8% profitable, in a bull market † |
| [Barber and Odean 2000](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=219228) | 66,465 US households | The most active fifth earned 11.4% a year against 17.9% for the market † |
| [SEBI press release 50/2026](https://www.sebi.gov.in/sebi_data/attachdocs/aug-2026/1787236407005.pdf) | India equity derivatives, 78.6 lakh active individuals in FY26 | 87.7% lost money; average loss about 1.17 lakh rupees; 92% of losses came from options; about 90% of those who lost two years running lost again |
| [Beckmeyer, Branger, Gayda 2023](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4404704) | US zero-day index options | Retail lost $241,000 on an average day, about 60% of it transaction costs † |
| [Bryzgalova, Pavlova, Sikorskaya 2023](https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.13285) | US retail options | Average bid-ask spread paid 12.6%; retail loses on average † |

Costs consume much of even the best skill: the top Taiwanese traders gave up about 23 bp of
61.3 bp a day to fees and taxes. Other documented causes are overconfidence and excess trading
([Barber and Odean](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=219228) †), the
disposition effect ([Odean 1998](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=94142) †)
and a taste for lottery-like payoffs ([Kumar 2009](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1263479) †).
SEBI finds that higher turnover relative to capital goes with higher loss rates, that
experience does not help, and that 99% of the profits earned by foreign and proprietary traders
came from algorithmic entities, so the winning counterparty is a machine with scale. Buying
before a rise and selling before a fall many times an hour needs a persistent sign forecast at
horizons of minutes. Taiwan's exchange records found about 4,000 people a year who had one.

## 2. What high-frequency trading needs and earns

- **Connectivity.** At Nasdaq a 10 Gb fiber connection costs $11,000 a month plus $1,100 to
  install, the 10 Gb Ultra tier $18,500, and cabinet space adds $165 per rack unit and $550 per
  kVA of power a month ([Nasdaq price list](https://www.nasdaqtrader.com/trader.aspx?id=pricelisttrading2)).
  At NYSE a 10 Gb pair of circuits costs $24,000 a month plus $15,000 to start, and a 4 kW
  partial-cabinet bundle $19,000 a month ([NYSE schedule dated 2026-12-18](https://www.nyse.com/publicdocs/nyse/Wireless_Connectivity_Fees_and_Charges.pdf)).
  CME prices were not found (unverified). A firm needs several venues.
- **Speed.** The typical race for a stale quote lasts 5 to 10 millionths of a second. Races
  involve about 20% of volume in the FTSE 100 sample, the top six firms account for over 80% of
  wins and losses, and the cost to other traders is roughly 0.5 bp of value traded
  ([Aquilina, Budish, O'Neill 2022](https://ericbudish.org/files/Quantifying-the-High-Frequency-Trading-Arms-Race.pdf)).
  A home connection adds milliseconds, 100 to 2,000 times the length of a race (derived,
  assuming 1 to 20 ms).
  Spread Networks' New York to Chicago fiber cost an estimated $300 million
  ([Budish, Cramton, Shim 2015](https://academic.oup.com/qje/article/130/4/1547/1916146) †).
- **Earnings and queue priority.** Market makers earn a sliver on enormous volume. Virtu
  reported one losing day in 1,238 from 2009 to 2013
  ([S-1](https://www.sec.gov/Archives/edgar/data/0001592386/000104746914002070/a2218589zs-1.htm))
  and $3.6 billion of revenue in 2025 ([10-K](https://www.sec.gov/Archives/edgar/data/1592386/000159238626000009/virt-20251231.htm) †).
  Price-time priority and exchange rebates pay whoever is first in line, so spread capture is a
  speed contest; the S&P 500 futures to SPY race alone was worth about $75 million a year in
  2005-2011 ([Budish et al.](https://cramton.umd.edu/papers2015-2019/budish-cramton-shim-hft-frequent-batch-auctions.pdf) †).
  Relative latency explains differences in firm performance
  ([Baron et al. 2019](https://econpapers.repec.org/article/cupjfinqa/v_3a54_3ay_3a2019_3ai_3a03_3ap_3a993-1024_5f00.htm) †).
- **Not minute-scale forecasting.** The SEC staff review attributes HFT profit to passive
  liquidity provision and speed ([SEC 2014](https://www.sec.gov/files/marketstructure/research/hft_lit_review_march_2014.pdf) †),
  and order-flow-imbalance signals work over seconds
  ([Cont, Kukanov, Stoikov](https://arxiv.org/abs/1011.6402) †). No source was found that
  attributes HFT profit to forecasting minute returns. This repository agrees: 84 day-trading
  variants earned about the trading cost and the minute models learned to do nothing
  ([results](../ml-daytrader-results.md)), and intraday momentum lost after costs
  ([results](../intraday-momentum-results.md)).
- **Reach from a laptop: none.** The free Alpaca feed is IEX only, about 4.3% of consolidated
  volume on 2026-11-20, with the consolidated tape 15 minutes delayed and 30 symbols per
  WebSocket ([plan summary](https://www.pyquantnews.com/free-python-resources/alpaca-pricing-plans-compared-python-data-examples-limits) †,
  [IEX share](https://www.rblt.com/market-structure-reports/us-securities-volumes-may-2026) †).
  It supports daily to hourly research, not queue position.

## 3. Rules and mechanics with $5,000 (changed in 2026)

- **Pattern day trader rule: gone.** FINRA Regulatory Notice 26-10 (SEC approval 2026-04-14,
  effective 2026-06-04) replaces the day-trading margin rules "in their entirety" with
  intraday margin standards. The day-trade count, and with it the old four-trades-in-five-days
  test, and the $25,000 minimum are eliminated; no replacement fixed minimum is stated and
  maintenance margin is unchanged. Firms may phase in until 2027-10-20, so a broker can still
  run the old rule, as Interactive Brokers said unmigrated accounts do
  ([FINRA](https://www.finra.org/rules-guidance/notices/26-10), [IBKR](https://www.interactivebrokers.com/support/faq/articles/30120575) †).
  An intraday margin deficit must be met "as promptly as possible"; failing to meet it by the
  fifth business day as a practice brings a 90-day bar on new shorts or debit balances, and
  deficits up to the lesser of 5% of equity or $1,000 do not count toward that test.
- **Alpaca.** Every account opens as a margin account, with margin and shorting from $2,000 of
  equity and 2x buying power by default ([account plans](https://docs.alpaca.markets/us/docs/account-plans)).
  Its rule page says the $25,000 minimum "has been removed" and that a deficit triggers a margin
  call within two business days and a 90-day freeze if unmet by the fifth
  ([intraday margin rule](https://docs.alpaca.markets/us/docs/the-intraday-margin-rule)). The
  old limit of 3 day trades in 5 days is obsolete here; the limit on trading many times an hour
  is now buying power and costs.
- **Cash accounts** (Alpaca opens every account as margin). Settlement has been T+1 since 2024-05-28
  ([SEC](https://www.sec.gov/newsroom/press-releases/2023-29)). A good-faith violation is
  selling a security before it is paid for with settled funds; three in 12 months, or one
  free-riding violation, bring a 90-day settled-cash-only restriction
  ([Fidelity](https://www.fidelity.com/trading/faqs-trading-restrictions)). Each settled dollar
  can therefore round-trip once a day: $5,000 supports $5,000 of round trips a day, as one
  trade or several, and reusing the same dollars the same day risks a violation (derived).
- **Futures and tax.** A micro E-mini S&P 500 contract is $5 per index point, about $37,000 of
  notional at an index near 7,400, so a 1% move is about 7% of a $5,000 account (derived from
  a [broker guide](https://www.webull.com/blog/334-Micro-E-Mini-Futures-A-Complete-Guide-to-Contract-Specs-Margins-and-Trading) †).
  Short-term gains are taxed as ordinary income ([IRS](https://www.irs.gov/taxtopics/tc409));
  regulated futures get 60/40 treatment ([IRS Pub. 550](https://www.irs.gov/publications/p550) †).

## 4. Strategy classes reachable by an individual

Baseline for every row: 3-month bills yielded 4.46% on 2026-12-30 ([FRED](https://fred.stlouisfed.org/series/DGS3MO)),
the effective funds rate 4.14% ([FRED](https://fred.stlouisfed.org/series/DFF)), and SGOV, a
0-3 month bill ETF, a 4.05% 30-day SEC yield after a 0.09% fee ([iShares](https://www.ishares.com/us/products/314116/ishares-0-3-month-treasury-bond-etf)).
"Family K" and "family J" are this repository's pre-registered studies. The range column is my
estimate of the net annual excess over holding an index fund, unless it says bills.

| Class | Evidence and what it shows | Range (my estimate) | Capital, cost, access | Tail risk | Pre-registered test |
| --- | --- | --- | --- | --- | --- |
| Overnight index premium | Peer-reviewed ([Lou et al.](https://researchonline.lse.ac.uk/id/eprint/119010/) †). S&P 500 1993-2022: $1 became $17.50 held overnight only, $15.20 held throughout, $0.873 intraday only ([Elm Wealth](https://elmwealth.com/night-moves-overnight-drift/)), so 10.0%, 9.5% and -0.5% a year (derived). The edge over holding, about 0.5 pp a year, is gone at 0.09 bp per side; SPY's half-spread is about 0.07 bp if quoted at one cent (derived). On 46 stocks the repo measured +1.4 bp a night net, interval -2.1 to +4.9 ([results](../overnight-auction-results.md)) | -1 to +0.5 pp | Any size; 252 round trips a year | Index gap risk; effect may fade | [Family K](../specs/2026-12-31-index-timing-preregistration.md) rule 1 against intraday-only and placebo nights |
| Turn of month | Peer-reviewed through 2005: +0.15% a day, value-weighted, in the four-day window against -0.001% on the other 16 days of the month, 1926-2005 ([McConnell and Xu](https://ideas.repec.org/a/taf/ufajxx/v64y2008i2p49-64.html)). About 7% a year gross, $360 on $5,000, if it persisted (derived); persistence after 2005 not found | -1 to +2 pp, mostly less risk | Any size; 24 trades a year | Equity risk four days a month | Family K rule 2, random-window control |
| Pre-FOMC drift | +49 bp in the 24 hours before scheduled announcements, 1994-2011, over 80% of the annual equity premium ([NY Fed](https://libertystreeteconomics.newyorkfed.org/2012/07/the-puzzling-pre-fomc-announcement-drift)); the drift "essentially disappeared after 2015", with about 9 bp in 2016-2019 against 5 bp on other days ([Kurov et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7525326/)). $196 a year at 49 bp and 8 meetings, $36 at 9 bp (derived) | 0 to +1 pp | Any size; 8 trades a year | Effect gone | Family K rules 3-4 |
| Trend following on indices | A 10-month average cut a five-asset drawdown from 46% to under 10% ([Faber](https://www.cambriainvestments.com/wp-content/uploads/2018/01/A-Quantitative-Approach-to-Tactical-Asset-Allocation.pdf) †). Trend funds: +27.3% in 2022, -4.2% in 2023, +2.4% in 2025, 3.7% a year over ten years ([SG Trend](https://www.toptradersunplugged.com/trend-following-performance-report-december-2025/) †). It trades return for drawdown | -2 to +1 pp, large drawdown cut | Any size; ETFs; the fallback sleeve already uses a 200-day filter | Whipsaw | 10-month average on SPY, QQQ and bonds, 1993-2022, at 3x costs |
| Equity factors (momentum, value, quality, low accruals) | Returns fall 26% out of sample and 58% after publication ([McLean and Pontiff](https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12365) †); 65% of 452 anomalies fail at a t-statistic of 1.96 ([Hou, Xue, Zhang](https://academic.oup.com/rfs/article-abstract/33/5/2019/5236964) †); 98% of 161 clear predictors replicate ([Chen and Zimmermann](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3604626) †); accruals hedge returns were no longer reliably positive by 2011 ([Green, Hand, Soliman](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.1110.1320) †). Factor ETFs roughly match their benchmarks over ten years (MTUM 14.50% against 14.11%, QUAL 14.31% against 14.51%) †. Repo: low accruals +364 bp per 63-day trade, +293 bp on point-in-time members, DSR 0.73 and 0.60, below the 0.9 gate ([fundamentals](../fundamentals-factors-results.md), [sprint 2](../idea-sprint-2-results.md)) | 0 to +3 pp | 25 names at $200 each by fractional shares; free data | Crowding, survivorship | Accruals shadow sleeve, then family J |
| Earnings drift | Gone for large stocks since 2006 ([Martineau](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3111607) †); alive mainly in micro-caps †. All 10 broad-universe variants failed here ([results](../earnings-drift-broad-results.md)) | About 0 | Micro-caps have wide spreads | Costs | Done |
| Leveraged ETFs to scale an edge | Daily-reset funds are "typically unsuitable" beyond one session ([FINRA 09-31](https://www.finra.org/rules-guidance/notices/09-31)). TQQQ fell 79% in 2022, an 82% peak-to-trough drawdown ([data](https://www.investmentvisual.com/etfs/tqqq/returns) †). Derived growth with a 10% index return, 4.46% bills and 0.9% fees: 3x earns 8.7% at 16% volatility and 2.2% at 20%, against 8.7% and 8.0% unlevered; growth-optimal leverage is 2.2x and 1.4x | Negative to +1 pp | Any size; no margin needed | Ruin in bear years | Only after family K passes: size the windows with daily-reset simulation |
| Options premium (put writing, covered calls) | Cboe PUT index 1986-2018: 9.54% against 9.80% for the S&P 500, volatility 9.95% against 14.93%, drawdown -32.7% against -50.9% ([Bondarenko](https://cdn.cboe.com/resources/spx/bondarenko-oleg-putwrite-putw-2019.pdf) †). Equity-like return, no excess | About 0, less risk | One cash-secured SPY put needs about $73,600 (SPY $736.27 †); $5,000 allows only spreads or option ETFs | VIX +115.6% and XIV about -96% on 2018-02-05 ([Cboe](https://cdn.cboe.com/resources/education/research_publications/after-the-volpocalypse-market-observation.pdf) †) | Not feasible at this size |
| Crypto carry and arbitrage | Carry reached 60% a year and averaged above 10%, but cash-and-carry is "risky due to spikes in margins and liquidations" ([BIS WP 1087](https://www.bis.org/publ/work1087.htm)). The CME basis fell to about 3% by mid-2026, below Treasuries ([Crypto Daily](https://cryptodaily.co.uk/2026/07/bitcoin-futures-basis-post-cpi-reset-leverage) †). Korea-US price gaps topped 15% in 2017-2018 ([Makarov and Schoar](https://personal.lse.ac.uk/makarov1/published-papers/trading-and-arbitrage-in-crypto-markets.pdf) †); recent gaps not documented | Below bills | US perpetual-style futures: Coinbase since 2025-07-21, nano BTC is 0.01 BTC or about $500 ([Coinbase](https://www.coinbase.com/blog/coming-july-21-us-perpetual-style-futures) †), and Kraken since 2026-06-15 †; offshore venues exclude US persons †. Alpaca spot costs 15 bp maker and 25 bp taker, with no shorting or margin ([Alpaca](https://docs.alpaca.markets/us/docs/crypto-trading)) | Venue failure; the October 2025 cascade liquidated over $19 billion ([CoinGecko](https://www.coingecko.com/learn/october-10-crypto-crash-explained) †); BTC closed 2026-12-30 near $49,949, down 43% on the year ([Twelve Data](https://twelvedata.com/markets/499377/crypto/coinbase-pro/btc-usd/historical-data) †) | Not recommended at 2026 yields |
| Prediction markets (Kalshi) | Of 72.1 million trades, takers lost 1.12% and makers gained 1.12% per trade before fees ([Becker](https://www.jbecker.dev/research/prediction-market-microstructure)). Across 300,000 contracts to April 2025, average returns after fees were -12.0% for makers and -31.5% for takers, but makers buying at 50 cents or more earned +1.9% after commission, and the bias is shrinking ([Burgi, Deng, Whelan](https://mpra.ub.uni-muenchen.de/126350/1/MPRA_paper_126350.pdf)). About $40 million of arbitrage profit was realized on Polymarket in a year ([arXiv](https://arxiv.org/pdf/2508.03474) †) | 0 to +6 pp; ceiling near 19 pp | From a few hundred dollars. The fee was 0.07 x price x (1 - price) per contract, 3.5% of a 50-cent price; the current schedule was not read | Appeals courts split on sports contracts: Third Circuit for Kalshi in April 2026, Ninth and Fourth Circuits and Massachusetts' top court against by December ([summary](https://www.recordinglaw.com/data-stories/kalshi-circuit-split-bet-or-swap/) †); CFTC insider-trading advisory in February 2026 † | Replicate the 50-cent-and-above maker result on 2025-26 trades at current fees |
| Closed-end fund discounts | Discounts reflect sentiment and costly arbitrage ([Lee, Shleifer, Thaler](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=987263) †, [Pontiff](https://academic.oup.com/qje/article-abstract/111/4/1135/1932203) †). US average discount -6.9% at end-2025 against -4.9% over 25 years ([AICA](https://aicalliance.org/closed-end-funds-grow-larger-cheaper-in-q4-2025/) †); activist tender offers near net asset value, but discounts widen back within a year per an industry group ([ICI](https://www.ici.org/files/2025/cef-activism.pdf) †). US net trading returns not found | 0 to +3 pp | A few hundred dollars per fund; long-only; NAV history may cost money (unverified) | Leverage, return-of-capital distributions | Discount z-score basket against an equal-weight CEF universe |
| Merger arbitrage | About 4% a year excess after costs, 1963-1998, with beta 0.49 in down markets ([Mitchell and Pulvino](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=268144) †). The MNA ETF returned 2.8-3.1% a year over ten years ([PortfoliosLab](https://portfolioslab.com/symbol/MNA) †); median annualized spreads were about 8.1% in Q2 2026 ([Merger Fund](https://seekingalpha.com/article/4939829-the-merger-fund-q2-2026-commentary) †) | Bills plus 0 to 2 pp | About $500 per deal, 10 deals; cash account works | Spirit fell over 47% in a day ([Glass Lewis](https://www.glasslewis.com/article/jetblue-spirit-amazon-irobot-and-the-changing-antitrust-risk-climate) †) | Rule-based basket of announced cash deals held to close |
| Pairs and statistical arbitrage | Up to 11% a year 1962-2002 ([Gatev et al.](https://academic.oup.com/rfs/article-abstract/19/3/797/1646694) †); monthly excess fell from 0.86% to 0.37% and lower after ([Do and Faff](https://www.tandfonline.com/doi/abs/10.2469/faj.v66.n4.1) †); Sharpe 1.44 in 1997-2007, 0.9 in 2003-2007 ([Avellaneda and Lee](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1153505) †) | About 0 | Needs shorting, $2,000 at Alpaca | Crowding | Skip |

### Why "double in a month" is not a strategy

A 100% monthly return compounds to about 4,000 times in a year. If monthly returns are
lognormal with a mean of +100% and the volatility an annual Sharpe ratio S implies (derived):

| Sharpe | Monthly volatility | Daily volatility | Median month | Lose 50% or more | Double |
| --- | --- | --- | --- | --- | --- |
| 1 | 346% | 76% | 0% | 28% | 28% |
| 2 | 173% | 38% | +51% | 7% | 35% |
| 3 | 115% | 25% | +73% | 1% | 39% |

For scale, an index with 16% annual volatility (about 1% a day) and a Sharpe ratio of 0.5 would
need about 150x leverage, and a 0.7% adverse day would end it; real gaps and fat tails make
the tails above worse. The growth-optimal rate is about the risk-free rate plus S squared over
two a year ([Thorp](https://gwern.net/doc/statistics/decision/2006-thorp.pdf), formula not
re-derived), so doubling the median month takes S of about 4.1 even when betting exactly
Kelly. The best record documented, Renaissance's Medallion fund, averaged 66% gross and 39%
net a year over 1988-2018 ([Cornell](https://jpm.pm-research.com/content/46/4/156) †); its
capacity limit is unverified here. What can reach 100% in a month is a lottery ticket such as
zero-day options, where retail loses $241,000 a day on average (section 1).

## 5. What small quants earn

- **Quantopian.** Of 888 community algorithms, backtest Sharpe ratios explained under 2.5% of
  live Sharpe, and more backtesting widened the gap ([paper](https://www.pm-research.com/content/iijinvest/25/3/69) †,
  [summary](https://www.cxoadvisory.com/big-ideas/in-sample-vs-out-of-sample-performance-of-888-trading-strategies/) †).
  Its fund had allocated $155 million and paid authors $270,000 of royalties since August 2018
  ([post](https://www.quantopian.com/posts/quantopian-business-update) †); it returned investor
  money in February 2020 and closed in November 2020 ([Wikipedia](https://en.wikipedia.org/wiki/Quantopian) †).
  No QuantConnect payout statistics were found.
- **Funded-trader programs.** About 14% of participants pass and about 7% of all participants
  are ever paid; Topstep reports a 16.8% pass rate. These are industry figures, unaudited, and
  the firms earn evaluation fees ([summary](https://traderssecondbrain.com/guides/prop-firm-statistics) †).
- **Hedge funds.** The HFRI composite returned about 8% in 2023, 9.8% in 2024 and 12.5% in 2025,
  against 23% for the S&P 500 in 2024 ([HFR 2024](https://hfr-wp-s3.s3.amazonaws.com/wp-content/uploads/2025/01/24120058/2024.Q4-HFR-GIR_FINAL.pdf) †,
  [HFR 2025](https://hfr-wp-s3.s3.amazonaws.com/wp-content/uploads/2026/01/22133429/2025.Q4-HFR-GIR_FINAL.pdf) †).
- **Capital against return.** Dollars scale with capital and evidence scales with time. A net
  return of 3% (about the best documented excess over an index) is $150 a year on $5,000, bills
  at 4.46% are $223, 10% is $500, 20% is $1,000 and 50% is $2,500. Living on $50,000 a year at
  10% needs $500,000. Confirming a 3-point annual excess at a t-statistic of 1.96 takes about 11
  years at 5% tracking error and 27 years at 8% (derived).
- **Capital-independent income.** Numerai stakes are optional and payouts are capped at 25% of
  stake per round ([docs](https://docs.numer.ai/numerai-tournament/staking) †); US eligibility
  was not verified. The Jane Street Kaggle forecasting contest paid $120,000 across 3,757 teams
  ([Kaggle](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/leaderboard) †).
  Self-reported median pay for quant developers is $350,000 at Jane Street and $630,000 at
  Citadel ([Levels.fyi](https://www.levels.fyi/companies/jane-street/salaries/software-engineer/title/quantitative-developer) †,
  [Citadel](https://www.levels.fyi/companies/citadel/salaries/software-engineer/title/quantitative-developer) †).
  At $5,000, skills earn far more than capital.

## 6. Ranked shortlist for this owner

Ranked by expected dollars a year at $5,000 within what is legal and reachable. Dollar ranges
are my estimates, and the order below rank 1 is not statistically meaningful. None of these
comes close to doubling money.

1. **Treasury-bill floor for idle cash** (designed in [the cash-yield spec](../specs/2026-12-31-cash-yield-holding-design.md)).
   Bills pay 4.46% and SGOV 4.05% after its fee, so $203 to $223 a year on $5,000, on a
   portfolio the spec says sits about 95% in cash. Cost: $0, fractional orders. First test:
   paper orders for SGOV in the fallback sleeve, then dividend reconciliation. Main risk:
   falling rates. Confidence high.
2. **Kalshi maker-side study** (new). Two datasets agree that takers lose more than makers, and
   makers buying at 50 cents or more netted +1.9% after commission. Range $0 to $300 a year on
   $2,000 to $5,000; ten full turns at 1.9% would be $950. Confidence low. First test: replicate
   the 50-cent-and-above maker result on 2025-26 trades at current fees, then log 30 days of
   hypothetical resting orders. Main risk: the state-by-state court split, informed flow and a
   shrinking bias.
3. **Low-accruals sleeve, forward** (already in shadow). It survives the point-in-time mask
   (+293 bp per trade, DSR 0.60). Range $0 to $250 a year over the index; confidence low
   because accruals decayed after publication. First test: family J on the extended panel and
   at least five clean shadow sessions. Main risk: decay, and the 11 to 27 years of data needed
   to prove it.
4. **Closed-end fund discount basket** (new, long-only). Average discounts are wider than their
   history and activists force tender offers. Range $0 to $150 a year; confidence low. First
   test: a pre-registered discount z-score basket against an equal-weight CEF universe, if NAV
   history is obtainable. Main risk: leverage, return-of-capital distributions and data cost.
5. **Index timing, family K** (pre-registered, runs anyway). Five SPY rules on 1993-2022 data
   with placebo windows and 0.5 bp per side; free data and no survivorship problem. Range $0 to
   $100 a year over holding; confidence low because the overnight edge over holding is about
   0.5 pp and the pre-FOMC drift faded. Main risk: decayed effects. Consider a 2x ETF only if a
   rule passes.

Not recommended at 2026 conditions: crypto carry (below bills, venue risk), merger arbitrage
(about 3% with crash risk), options premium (capital), pairs trading (decay, shorting), any
sub-minute strategy (section 2) and any leveraged buy-and-hold (section 4).

## Gaps and method

Not found: CME colocation prices, Virtu profit per share, Coinbase perpetual fees, US
closed-end-fund z-score returns, QuantConnect payouts, Alpaca's handling of old PDT resets and
any sourced small-account result for any class. Eight agents gathered figures by web search on
2026-12-31, and the primary documents behind the load-bearing figures were then re-read. The
first committed version of this memo (180c0e1) quoted four figures that did not survive that
check: the Taiwan top-500 returns (61.3 and 37.9 bp, not 14.4 and -7.4), the overnight premium
figures, the Kalshi maker return (+1.9% after commission, not 2.6%) and a claim that a
drawdown above 50% was near certain under a 100% monthly target. Statistics from this
repository's own experiments are in [project history](../project-history.md) and the results
documents it links.
