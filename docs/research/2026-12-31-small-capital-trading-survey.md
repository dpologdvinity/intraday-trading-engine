# What makes money for a small-capital algorithmic trader: evidence survey (2026-12-31)

Written for the owner's question "do more research into quants, day trading, algorithmic trading
and high-frequency trading; I want something that makes money", with about $5,000 of capital,
$30 a month, a laptop and free or cheap data. Eight research agents gathered the figures below
from public sources on 2026-12-31. Most figures come from search-result summaries rather than
full-text reads (the agents' PDF fetches mostly failed), so every number should be re-checked
against its primary source before being quoted outside this repository. Items the agents could
not confirm are marked unverified.

## Executive summary

Retail day trading loses money for the large majority of people who try it, and the minority who
win persistently is about one percent. High-frequency profit comes from queue position, latency
and liquidity provision behind roughly $8,000-$24,000 a month of exchange connectivity per port,
not from predicting minute-scale moves, so it is unreachable from a laptop. The legal barrier to
rapid trading in a small US account fell in June 2026 when FINRA replaced the pattern day trader
rule, which removes the $25,000 minimum but changes none of the economics. Among strategy classes
an individual can reach, the best-documented edges are small: index timing anomalies that have
weakened since 2010-2015, equity factors that decay after publication, and prediction-market
making where takers demonstrably lose to makers. Nothing reachable doubles money monthly; at any
sane Sharpe ratio that target requires monthly swings of 35 percent or more and ends in ruin. The
dollar outcome at $5,000 is driven by capital, not by the return formula: a genuine 5 percent
edge is $250 a year.

## 1. Retail day trading outcomes

| Study | Sample | Result |
| --- | --- | --- |
| Barber, Lee, Liu, Odean (J. Financial Markets 2014) | Taiwan 1992-2006, day trading about 17% of volume | under 1% of day traders predictably earn positive abnormal returns net of fees; the top 500 earn +14.4 bp a day gross and -7.4 bp net |
| Barber, Lee, Liu, Odean (2009) | Taiwan | individual trading losses equal 2.2% of GDP, a 3.8 point yearly penalty; nearly all from aggressive orders |
| Chague, De-Losso, Giovannetti (2020) | Brazil, 19,646 starters 2013-2015 | of 1,551 who persisted more than 300 days, 97% lost; 1.1% earned more than minimum wage; no learning effect |
| Jordan and Diltz (FAJ 2003) | 324 US day traders, 1998-1999 bull market | 35.8% profitable, 64.2% lost |
| Barber and Odean (J. Finance 2000) | 66,465 US households | most active quintile 11.4% a year vs market 17.9% |
| SEBI (2025-2026) | India equity derivatives | 91% of traders lost in FY25, 87.7% in FY26 |
| Beckmeyer, Branger, Gayda (2023) | US zero-day SPX options | retail lost $241,000 on an average day; about 60% of losses are transaction costs |
| Bryzgalova, Pavlova, Sikorskaya (J. Finance 2023) | US retail options | average retail spread 12.6%; retail loses on average |

The causes are consistent across studies: costs, overconfidence and excess trading (Barber and
Odean), the disposition effect (Odean 1998) and a preference for lottery-like payoffs (Kumar
2009). Sources: [Barber et al. 2014](https://faculty.haas.berkeley.edu/odean/papers/day%20traders/The%20Cross-Section%20of%20Speculator%20Skill.pdf),
[Barber et al. 2009](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1331871),
[Chague et al.](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3423101),
[Jordan and Diltz](https://www.semanticscholar.org/paper/The-Profitability-of-Day-Traders-Jordan-Diltz/c495c9e303835dc65d2af70d98dd545c75e092b7),
[Barber and Odean 2000](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=219228),
[SEBI FY25](https://www.sebi.gov.in/sebi_data/attachdocs/jul-2025/1751900271726.pdf),
[Beckmeyer et al.](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4404704),
[Bryzgalova et al.](https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.13285).

## 2. High-frequency trading: what it needs and where the profit is

- Connectivity: Nasdaq 10Gb colocation $11,000 a month plus install, 10Gb Ultra $18,500 a month;
  NYSE 10Gb circuits $24,000 a month and a partial cabinet $19,000 a month
  ([Nasdaq price list](https://www.nasdaqtrader.com/trader.aspx?id=pricelisttrading2),
  [NYSE fees](https://www.nyse.com/publicdocs/nyse/Wireless_Connectivity_Fees_and_Charges.pdf)).
- Latency: microwave Chicago to New Jersey about 4 ms one way against about 6.6 ms on fiber;
  the Spread Networks fiber line cost an estimated $300 million
  ([Budish, Cramton, Shim QJE 2015](https://academic.oup.com/qje/article/130/4/1547/1916146)).
- Economics: Virtu reported one losing day in 1,238 and $3.6 billion of 2025 revenue
  ([S-1](https://www.sec.gov/Archives/edgar/data/0001592386/000104746914002070/a2218589zs-1.htm),
  [10-K 2025](https://www.sec.gov/Archives/edgar/data/1592386/000159238626000009/virt-20251231.htm)).
  Latency-arbitrage races are about 20% of volume, a 0.42 bp tax worth about $5 billion a year
  globally, with the top six firms winning more than 80% of races
  ([Aquilina, Budish, O'Neill QJE 2022](https://ericbudish.org/files/Quantifying-the-High-Frequency-Trading-Arms-Race.pdf)).
  Relative latency explains performance differences between HFT firms
  ([Baron, Brogaard, Hagstromer, Kirilenko JFQA 2019](https://econpapers.repec.org/article/cupjfinqa/v_3a54_3ay_3a2019_3ai_3a03_3ap_3a993-1024_5f00.htm)).
- Signals: order-flow imbalance predicts price changes over seconds, not minutes
  ([Cont, Kukanov, Stoikov 2014](https://arxiv.org/abs/1011.6402)). No source was found that
  attributes HFT profit to minute-scale forecasting; the SEC's literature review attributes it to
  passive liquidity provision and speed
  ([SEC 2014](https://www.sec.gov/files/marketstructure/research/hft_lit_review_march_2014.pdf)).
- Retail reach: the free Alpaca feed is IEX only, about 4% of consolidated volume, with the
  consolidated tape delayed 15 minutes; the paid tier is $99 a month. A laptop can run daily or
  slower strategies. It cannot reach colocation, depth feeds or queue position.

## 3. Rules for rapid trading in a small US account (changed in 2026)

- The FINRA pattern day trader rule (four day trades in five days, $25,000 minimum) was replaced
  by intraday margin standards effective 2026-06-04 (SR-FINRA-2025-017, approved 2026-04-14);
  brokers may phase in until 2027-10-20, so some accounts remain under the old rule during the
  transition ([FINRA Regulatory Notice 26-10](https://www.finra.org/rules-guidance/notices/26-10)).
  Alpaca's documentation says the $25,000 minimum is removed; all Alpaca accounts are margin
  accounts, with 1x buying power below $2,000 and margin and shorting from $2,000
  ([Alpaca account plans](https://docs.alpaca.markets/us/docs/account-plans),
  [Alpaca intraday margin rule](https://docs.alpaca.markets/us/docs/the-intraday-margin-rule)).
  Interactive Brokers says the $25,000 minimum no longer applies but unmigrated accounts stay
  under the old rule for now (support article seen in search only, unverified).
- Cash accounts settle T+1; buying with unsettled proceeds is allowed, but selling that position
  before the first sale settles is a good-faith violation, and three in twelve months bring a
  90-day settled-cash restriction ([Fidelity](https://www.fidelity.com/trading/faqs-trading-restrictions)).
- Conclusion: rapid trading at $5,000 is now mechanically possible in a margin account. The legal
  barrier is gone; the economic barrier in sections 1 and 2 is unchanged.

## 4. Strategy classes reachable by an individual

| Class | Evidence | Realistic net return | Capital and access | Main risk | Note for this owner |
| --- | --- | --- | --- | --- | --- |
| Overnight index premium (hold SPY close to open) | peer-reviewed through 2019; practitioner data since | price-only SPY 1993-2026: +8.2%/yr overnight vs +0.4% intraday, but since 2015 8.9% vs 4.0% with t = 1.0, and 1 bp/trade cuts 9.7% to about 4.3%; the NightShares ETF trailed SPY | any size, cash account | costs, fading effect | family K tests it with costs |
| Turn of month | peer-reviewed to 2005 | +0.15%/day in the window vs about 0 elsewhere (1987-2005); post-2010 persistence not found | any size | decay unknown | family K |
| Pre-FOMC drift | peer-reviewed | 49 bp per meeting 1994-2011; about 9 bp after 2016, not distinguishable from normal days | any size | faded | family K, expect a fail |
| Trend following on indices | long history | SG Trend index about 3.7%/yr over 10 years; cuts drawdowns from about 46% to under 10% in Faber's sample | any size | lower return than holding | already the fallback sleeve's filter |
| Equity factors (momentum, value, quality, accruals) | peer-reviewed; decays 26% out of sample and 58% post-publication (McLean and Pontiff) | factor ETFs earned about the same as the index over 10 years at 0.15% fees; accruals hedge return 10.4% in 1996, not reliably positive since 2011 | any size, long-only works | survivorship in tests, crowding | our best result: about +3 pp/yr, not yet significant |
| Earnings drift | contested | gone for large stocks since 2006; alive mainly in micro-caps | small caps need fractional orders | costs, spreads | failed on the S&P universe here |
| Leveraged ETFs to scale an edge | regulator guidance | TQQQ 2022 -79%, drawdown -82%; long-run CAGR about 35-44% since 2010 in a bull sample | cash account, no margin | daily-reset decay, ruin in bear years | only on a proven window, never buy-and-hold |
| Options premium (put writing, covered calls) | index data 1986-2023 | PUT index 9.4%/yr vs S&P 9.9% with lower volatility | one SPY cash-secured put needs about $73,000 | tail events (Feb 2018 volatility funds -96%) | not feasible at $5,000 |
| Crypto carry (spot vs perpetual) | BIS working paper | about 10%/yr historically, Sharpe 0.6 before costs; funding fell from 20-40% annualized in early 2024 to 3-5% in 2026, below T-bills | US access via Coinbase (2025) and Kraken (2026) perpetuals | venue failure, forced deleveraging (Oct 2025 liquidations) | not attractive at 2026 yields |
| Cross-exchange crypto arbitrage | peer-reviewed (Makarov and Schoar) | large in 2017-2018 across countries; current gaps not documented | capital on several venues | transfer friction, counterparty | skip |
| Prediction-market making (Kalshi) | practitioner studies of 72 million Kalshi trades and a CEPR paper | takers lose about 1.1% per trade on average and makers gain the same; another study finds makers net about 2.6% after commission on contracts above 50 cents; long shots are overpriced | any size, free API, zero maker fee on many series | competition from bots, news-driven adverse selection, state litigation over sports contracts, insider-trading enforcement | the one class with a documented losing counterparty; worth a feasibility study |
| Closed-end fund discounts | peer-reviewed (Lee, Shleifer, Thaler; Pontiff) | US average discount about -6.9% at end-2025; non-US studies show 7-15%/yr abnormal; US net figures not found | any size, cash account | activist-driven, discounts widen back | a cheap long-only test with free data |
| Merger arbitrage | peer-reviewed | about 4%/yr excess 1963-1998; the MNA ETF about 3%/yr over 10 years | about $500 per deal | deal breaks (Spirit -47% in a day) | below T-bill yield now |
| Pairs and statistical arbitrage | peer-reviewed | up to 11%/yr 1962-2002, lower after 2003, negative after costs in one study | needs shorting | decay, crowding | skip |
| Numerai tournament (paid for ML predictions) | platform data | payouts capped at plus or minus 25% of stake per round; tens of millions paid in total | stake in the NMR token; US eligibility unverified | token price risk | the one place an ML model is paid directly |

Sources: [Lou, Polk, Skouras](https://researchonline.lse.ac.uk/id/eprint/119010/),
[Cliff, Cooper, Gulen](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1004081),
[McConnell and Xu](https://ideas.repec.org/a/taf/ufajxx/v64y2008i2p49-64.html),
[Lucca and Moench](https://www.emanuelmoench.com/files/papers/Lucca_Moench(JF2015).pdf),
[Kurov, Wolfe, Gilbert](https://pmc.ncbi.nlm.nih.gov/articles/PMC7525326/),
[McLean and Pontiff](https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12365),
[Green, Hand, Soliman](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.1110.1320),
[Martineau on earnings drift](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3111607),
[FINRA Notice 09-31 on leveraged ETFs](https://www.finra.org/rules-guidance/notices/09-31),
[Bondarenko put-write study](https://cdn.cboe.com/resources/spx/bondarenko-oleg-putwrite-putw-2019.pdf),
[BIS crypto carry](https://www.bis.org/publications/working-paper-1087-crypto-carry.pdf),
[Coinbase perpetual-style futures](https://www.coinbase.com/blog/coming-july-21-us-perpetual-style-futures),
[Kraken US perpetuals](https://blog.kraken.com/product/kraken-derivatives-us/first-cftc-regulated-perpetual-futures-for-us-traders),
[Makarov and Schoar](https://personal.lse.ac.uk/makarov1/published-papers/trading-and-arbitrage-in-crypto-markets.pdf),
[Kalshi microstructure study](https://www.jbecker.dev/research/prediction-market-microstructure),
[Burgi, Deng, Whelan CEPR](https://cepr.org/publications/dp20631),
[Polymarket arbitrage paper](https://arxiv.org/pdf/2508.03474),
[CRS on prediction-market oversight](https://www.congress.gov/crs-product/LSB11406),
[Pontiff on closed-end funds](https://academic.oup.com/qje/article-abstract/111/4/1135/1932203),
[Mitchell and Pulvino](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=268144),
[Gatev, Goetzmann, Rouwenhorst](https://academic.oup.com/rfs/article-abstract/19/3/797/1646694),
[Do and Faff](https://www.tandfonline.com/doi/abs/10.2469/faj.v66.n4.1),
[Numerai staking](https://docs.numer.ai/numerai-tournament/staking).

## 5. Why "double every month" and "10x in a year" are not strategies

A 100% monthly return compounds to more than 4,000x in a year; 10x in a year is about 21% a
month. The expected return of a strategy equals its Sharpe ratio times its volatility. At an
annual Sharpe of 2, which the best hedge funds rarely sustain, a 21% monthly expectation needs a
monthly standard deviation of about 36%, and a 100% monthly expectation needs about 170%. At
those volatilities the probability of a drawdown above 50% within a year is a near certainty, and
the only instruments that provide them (deep out-of-the-money options, 20x leverage, illiquid
tokens) have negative expected value for retail takers (section 1). Renaissance's Medallion fund,
the best record documented, averaged about 66% a year before fees with capital capped at a few
billion dollars ([Cornell](https://jpm.pm-research.com/content/46/4/156)).

## 6. What small quants actually earn

- Quantopian (2011-2020) tested 888 community algorithms: backtest Sharpe explained under 2.5% of
  live Sharpe; more backtesting widened the gap. Its fund returned investor money in 2020 after
  paying about $270,000 of royalties to authors since 2018
  ([paper](https://www.cxoadvisory.com/big-ideas/in-sample-vs-out-of-sample-performance-of-888-trading-strategies/),
  [Wikipedia](https://en.wikipedia.org/wiki/Quantopian)).
- Proprietary-firm evaluations: about 14% of participants pass and about 7% of all participants
  are ever paid, with average payouts around 4% of account size (industry data, unaudited,
  [summary](https://traderssecondbrain.com/guides/prop-firm-statistics)).
- Hedge funds: the HFRI composite returned about 8% (2023), 10% (2024) and 12.5% (2025) against
  the S&P 500's 23% in 2024 ([HFR](https://hfr-wp-s3.s3.amazonaws.com/wp-content/uploads/2025/01/24120058/2024.Q4-HFR-GIR_FINAL.pdf)).
- The dollar outcome scales with capital, not cleverness: a 5% edge is $250 a year on $5,000 and
  $2,500 on $50,000. No surveyed source documents a retail algorithmic trader living on a
  five-figure account.

## 7. Ranked shortlist for this owner

Ranked by expected dollars per year at $5,000 within what is legal and reachable, with honesty
about confidence. None of these reaches the owner's stated target.

1. **Idle cash in a Treasury-bill ETF** (in progress, spec 2026-12-31). Certain, about $200 a
   year at 2026 yields on the roughly 95% of the portfolio that sits in cash. Risk: none beyond
   rate changes. First step: `cash_symbol` in the fallback sleeve before the 2027-01-05 start.
2. **Prediction-market making on Kalshi** (new project). The only class where a documented
   counterparty loses systematically to makers (about 1% per trade, long shots overpriced).
   Plausible range $200-$1,000 a year on $5,000 if execution is good; confidence low-medium.
   Risks: bot competition, adverse selection on news, regulatory flux around sports contracts.
   First test: a two-week paper market-making simulation against Kalshi's public order-book API
   with fees, pre-registered.
3. **Index timing with a leveraged implementation** (family K running). If the overnight or
   turn-of-month windows pass after costs, a 3x ETF held only inside the windows could give 15-30%
   a year at index-like risk; if they fail, this lever closes. Range $0-$500 a year; confidence low
   because the effects have weakened since 2015.
4. **Equity factor sleeves on survivorship-free data** (current path: accruals, small caps). About
   +3 points a year over the index when it works, $100-$150 a year on the invested share;
   confidence moderate after family J and the small-cap panel.
5. **Closed-end fund discount reversion**. Long-only, cheap to test with free data, modest
   documented edge outside the US, US net figures unknown. Range $100-$300 a year; confidence low.

Not recommended at 2026 conditions: crypto carry (3-5% below T-bills, venue risk), merger
arbitrage (about 3% with crash risk), options premium (capital), pairs trading (decay, shorting),
any sub-minute strategy (section 2), any leveraged buy-and-hold (section 4).

## Method note

Eight agents ran web searches for the sections above; the coordinating agent failed before
writing, so the controller assembled this memo from their reports. Figures marked as coming from
search summaries were not read in the primary documents. Statistics from this repository's own
experiments are in `docs/project-history.md` and the results documents it links.
