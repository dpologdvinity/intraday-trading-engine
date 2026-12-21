# Quant practice survey: what has held up for a small long-only account

> Citation status: sources marked with links were fetched while writing this survey.
> The classic references (Jegadeesh 1990, Jegadeesh and Titman 1993, Faber 2007,
> Berkman et al. 2012, Chan, Jegadeesh and Lakonishok 1996, Bailey et al. PBO) were
> cited from memory and their DOIs are unverified; confirm before quoting them
> externally.

Date: 2026-12-21. Input to section 1 of the
[multi-horizon profit system design](../specs/2026-12-21-multi-horizon-profit-system-design.md).
This is a literature and practice survey, not an experiment. Nothing here has been
tested in this repository unless it names a repo result. Figures are quoted from the
cited sources or their abstracts and have not been re-derived.

## Frame and constraints

Constraints: US stocks only, long-only, fractional shares, $500-$5,000, free Alpaca
IEX data (1-minute and daily bars, 10 years, 69 large and mid caps), paper trading,
free GPUs. Realistic retail cost is a half-spread of about 2-10 bp per side plus about
1 bp slippage, so a round trip costs roughly 5-22 bp.

Three facts from the literature shape every verdict below.

1. Published anomaly returns shrink. [McLean and Pontiff (2016)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2156623)
   find that predictor returns are 26% lower out of sample and 58% lower after
   publication across 97 variables.
2. Much anomaly profit sits in the short leg and in small, illiquid stocks. A
   long-only rule on 69 large and mid caps starts with a smaller edge than the paper
   headline.
3. With about 70 liquid names and 2 years of validation, the confidence interval on a
   monthly or weekly rule is wide. The repo's own tests show this: twelve-month
   momentum gained +75 bp a month in the holdout with a 98.75% interval of -100 to
   +277 bp ([longer-horizons-results.md](../longer-horizons-results.md)).

Repo priors already on file: overnight drift is +5.9 bp a night before costs and
+1.4 net (interval -2.1 to +4.9) with auction execution, and negative at 3x costs
([overnight-auction-results.md](../overnight-auction-results.md)); weekly reversal
beat the universe by +25 bp a week in the holdout but +0.8 in development, with an
interval of about +/-115 bp ([multiday-results.md](../multiday-results.md)); intraday
momentum lost 7.5 bp a trade net ([intraday-momentum-results.md](../intraday-momentum-results.md));
84 supervised variants, 16 news variants and 16 RL configs all failed to beat holding
([ml-daytrader-results.md](../ml-daytrader-results.md)).

The pass criterion used for every stub below: net mean bp per trade (or per period)
with a bootstrap lower confidence bound above 0 at 1x costs, and a positive point
estimate at 3x costs, on a holdout that was not used for selection, with the number
of variants tried recorded so the deflated Sharpe can be computed.

## Candidate 1: cross-sectional momentum (12-1 and intermediate horizon)

- Evidence: strong and old. [Jegadeesh and Titman (1993)](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x)
  report roughly 1% a month for the winners-minus-losers portfolio.
  [Novy-Marx (2012)](https://econpapers.repec.org/RePEc:eee:jfinec:v:103:y:2012:i:3:p:429-453)
  shows that the returns 12 to 7 months back predict better than the most recent 6,
  especially among large liquid stocks. Momentum has crashes, and
  [Barroso and Santa-Clara (2015)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2041429)
  report that scaling by realized volatility roughly doubles the Sharpe ratio of the
  factor (0.45 to 0.90 in one replication) and cuts the worst drawdown. A replication
  cited in that search finds the edge shrinks after 2011 but survives.
- Gross edge: about 50-100 bp a month for the long-short factor, less for the long
  leg alone; horizon 1 month holding, 6-12 month formation.
- Retail cost: turnover is about 6 positions a year in this repo, so 3x costs lower
  the monthly excess by only about 3 bp. Cost is not the problem; statistical power
  and the benchmark are.
- Free data: yes, daily bars suffice. Survivorship is the risk, because the 69 names
  were chosen with hindsight. Point-in-time membership is not available, so the
  excess against the same-universe hold is the only honest measure.
- Verdict: pre-register, as a variant of the existing run. Repo evidence (+75 bp,
  interval including zero) says the point estimate is plausible but unproven.
- Stub: universe 69 symbols; each month-end rank by the 12-1 return skipping the last
  month, and a second variant by the return from month -12 to -7; buy the top 10
  equal weight (volatility-scaled variant: weight by inverse 60-day volatility),
  hold one month, trade at the next open. Train 2016-2022, validate 2023-2024, test
  once on 2025+. Pass: lower 95% bound of mean excess return per month over the
  equal-weight universe above 0 at 1x and a positive mean at 3x. Expect to need the
  test years to reach power; report the minimum detectable effect first.

## Candidate 2: short-term reversal (one week, one month)

- Evidence: [Jegadeesh (1990)](https://doi.org/10.1111/j.1540-6261.1990.tb05110.x)
  and Lehmann (1990) document weekly and monthly reversal. Reversal is a liquidity
  provision premium: it is largest in small, illiquid stocks and in high-volume
  declines, and it has weakened in large caps.
  [Heston, Korajczyk and Sadka (2010)](https://arxiv.org/abs/1005.3535) find that
  intraday reversal is driven by temporary imbalances lasting less than an hour and
  by bid-ask bounce, which implies that the part you can capture is partly the spread
  you are paying.
- Gross edge: tens of bp a week in the long-short factor, concentrated in the short
  leg and in small caps.
- Retail cost: weekly turnover of 50% or more with 5-10 bp round trips eats most of
  it. The repo test gave +0.8 bp a week net of control in development.
- Free data: daily bars suffice.
- Verdict: reject as a stand-alone rule because the repo's development result is
  flat, the long-only large-cap version has no published edge to speak of, and the
  holdout gain is inside noise. Keep it only as a feature: reversal conditioned on a
  volume spike with no news belongs in candidate 6 (earnings and news) as a control.

## Candidate 3: overnight versus intraday decomposition, and auction execution

- Evidence: [Lou, Polk and Skouras (2019)](https://ideas.repec.org/a/eee/jfinec/v134y2019i1p192-213.html)
  show that many anomalies, including momentum, earn their profit overnight and not
  intraday, with offsetting cross-period reversal. Berkman, Koch, Tuttle and Zhang
  (2012, JFQA) document an overnight premium linked to attention at the open. The
  broad index overnight premium is large in some samples and is arguably a
  compensation for the opening spread that retail pays on the next day.
- Gross edge: about 3-8 bp a night on liquid stocks in the repo (5.9 bp, 46 stocks)
  and 4.5 bp for the four index ETFs.
- Retail cost: the entry and exit auctions remove the spread but not impact. The repo
  charged about 4.4 bp a round trip for stocks and still lost to the interval; at 3x
  costs the net is negative.
- Free data: daily bars suffice. Alpaca paper does fill market-on-close orders but
  expired limit-on-close orders (see the repo notes), so forward evidence has
  execution risk of its own.
- Verdict: reject as a stand-alone strategy because the net lower bound is below zero
  and the 3x case is negative. Keep the decomposition as a signal: use overnight and
  intraday return history as features and as the holding-window choice for the other
  candidates (buy at the close, sell at the open, for rules where the edge is
  overnight, which includes momentum per Lou et al.).

## Candidate 4: post-earnings announcement drift and analyst revisions

- Evidence: PEAD is the oldest anomaly (Bernard and Thomas, 1989). Recent work is
  unkind. [Martineau (2022)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3111607)
  finds no drift in large stocks since 2006 and in micro caps only recently
  disappearing; later work finds it only with micro caps included. Analyst revision
  drift (Chan, Jegadeesh and Lakonishok, 1996; Gleason and Lee, 2003) is better
  supported but the same arbitrage argument applies.
- Gross edge: historically 50-200 bp over 60 days; in recent large-cap data
  approximately zero according to Martineau.
- Retail cost: low, a few trades a year per name.
- Free data: needs earnings dates and surprises. The repo has 335,339 Benzinga
  headlines with fixed patterns but no consensus estimates, so a standardised
  unexpected earnings measure is not available. A price-based proxy exists: the
  earnings-day return (announcement-window abnormal return, Chan et al. 1996), taken
  from daily bars plus a date list.
- Repo evidence: analyst upgrade drift gave +52 bp a trade in the holdout, interval
  -28 to +140 bp.
- Verdict: pre-register one price-based variant only, because the data cost is zero
  and the repo's analyst-upgrade interval nearly cleared zero. Reject the
  consensus-surprise version because the data are not free.
- Stub: universe 69 symbols; event is an earnings date identified from the largest
  absolute 1-day abnormal volume spike in each quarter (confirm with news headlines
  mentioning earnings); enter at the next open if the announcement-window return
  minus the equal-weight universe return is in the top tercile of that symbol's
  history; hold 20 sessions; exit at the open. Train 2016-2022, validate 2023-2024,
  test 2025+. Pass: lower 95% bound of the mean excess per trade above 0 at 1x,
  positive at 3x, and at least 800 events in validation plus test.

## Candidate 5: intraday seasonality (first and last 30 minutes)

- Evidence: [Gao, Han, Li and Zhou (2018)](https://www.sciencedirect.com/science/article/abs/pii/S0304405X18301351)
  find that the first half-hour return predicts the last half-hour return on index
  ETFs (slope about 0.07, out-of-sample R-squared about 1.2%), but one SPY
  replication finds the slope flat from 2013 to 2019 (t about 0.2) and an average
  last half-hour move of about 20 bp. [Heston et al. (2010)](https://arxiv.org/abs/1005.3535)
  report that each half-hour return tends to repeat at the same time on later days
  for at least 40 sessions, with the strongest effect in the first and last
  half-hours, in 2001-2005 data.
- Gross edge: a few bp per day, on index funds, with decay.
- Retail cost: any round trip of 5-22 bp in the last hour exceeds it.
- Free data: IEX 1-minute bars are a thin sample of consolidated volume, so
  half-hour returns are noisy but usable for large caps.
- Verdict: reject as a trading rule because the gross edge is below one round-trip
  cost. The repo's own intraday momentum test (-7.5 bp a trade) agrees. Use
  time-of-day only as a timing feature for execution (avoid the first 5 minutes
  when spreads are widest).

## Candidate 6: opening-range breakout and VWAP reversion

- Evidence: [Zarattini, Barbon and Aziz (2024)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4729284)
  report a 5-minute opening-range breakout on "stocks in play" (high relative volume
  in the first 5 minutes) with a very high Sharpe in their sample. The authors are
  associated with a trading-education vendor, the sample trades mostly short as well
  as long, and independent replications that add realistic costs are less
  favourable (see the replication notes found on the QuantConnect and GitHub
  pages that reproduce it). Treat it as a hypothesis, not as evidence.
- Gross edge: claimed tens of bp per trade on selected high-volume names; for long
  only and large caps, not established.
- Retail cost: the stocks in play have wide opening spreads, which is the cost that
  the free IEX feed measures worst.
- Free data: 1-minute bars with relative volume can be computed. IEX volume is about
  2-3% of consolidated volume but the relative measure (today versus the last 14
  mornings) is scale-free.
- Verdict: pre-register one long-only version because it is cheap to compute on
  existing minute bars and its failure mode (costs on fills) is exactly what the
  repo measures. VWAP reversion: reject, because it needs quote-level fills with
  maker-like execution that IEX thin books and 5 s cadence cannot show honestly, and
  the repo's two intraday families both failed.
- Stub (ORB): universe 69 symbols; each session compute relative volume of the first
  5 minutes against the prior 14 sessions; trade at most the top 5 above 1.5; enter
  long at the next 1-minute open after the 5-minute high is exceeded and the
  stock is above the prior close; exit at the 15:55 bar open or at a stop of 1 times
  the 14-day ATR fraction. Cost: half-spread from the entry quote plus 1 bp. Train
  2016-2022 (IEX minute history permitting), validate 2023-2024, test 2025+. Pass:
  lower 95% bound of the net bp per trade above 0 at 1x and positive at 3x, with at
  least 500 trades.

## Candidate 7: volume, order-flow imbalance and quote signals

- Evidence: [Cont, Kukanov and Stoikov (2014)](https://arxiv.org/abs/1011.6402) find a
  linear relation between order-flow imbalance at the best quotes and short-horizon
  price change, with R-squared about 65% over short intervals in NYSE TAQ data. This
  is contemporaneous price impact, not a forecast, and it decays within seconds.
- Gross edge: real but at horizons of seconds to a minute, below the spread.
- Retail cost: a retail taker pays the spread; capturing the signal needs
  queue-position and latency that a retail account on Alpaca does not have.
- Free data: IEX depth is thin and covers a small share of volume, so the imbalance
  measured is a poor proxy of the consolidated book.
- Verdict: reject because the horizon is shorter than a cost-covering hold and the
  free feed cannot represent the signal. The ITCH book stays a separate engineering
  project.

## Candidate 8: regime and volatility filters

- Evidence: trend filters on the market (Faber, 2007, "A quantitative approach to
  tactical asset allocation") and volatility managed portfolios
  ([Moreira and Muir, 2017](https://www.nber.org/papers/w22208)) lift Sharpe mostly by
  cutting drawdowns, not by raising mean returns. A later JFE comparison finds they
  do not systematically beat the unmanaged portfolio out of sample even though the
  spanning-regression alpha holds. Barroso and Santa-Clara (above) are the strongest
  case, for momentum specifically.
- Gross edge: small in return, meaningful in drawdown; it works as a risk control and
  not as an alpha source.
- Retail cost: a few switches a year; negligible.
- Free data: yes. A universe VIX proxy is the cross-sectional standard deviation or
  the average 20-day realized volatility of the 69 names; the trend filter is a
  200-day average of the equal-weight universe.
- Verdict: pre-register as an overlay on candidate 1 and on any surviving rule, not
  as a strategy. Pass criterion is different because there is no alpha claim: the
  overlay must cut maximum drawdown or raise Sharpe on validation and test without
  lowering the net mean return by more than its cost.
- Stub: exposure 0 when the universe index closes below its 200-day mean or when the
  universe 20-day realized volatility is above its trailing 2-year 80th percentile;
  otherwise full exposure; evaluated on the candidate 1 portfolio; one variant per
  filter, no tuning of thresholds on test years.

## Candidate 9: position sizing and allocation

- Evidence: volatility targeting (Moreira and Muir; Barroso and Santa-Clara);
  fractional Kelly (Thorp; MacLean, Thorp and Ziemba, 2010) because full Kelly
  sizes are very sensitive to the estimated edge and half Kelly or less is the
  practitioner norm; turnover-aware rebalancing
  ([Garleanu and Pedersen, 2013](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1444706)):
  trade only part way to the target and put more weight on signals that decay slowly.
- Gross edge: none by itself. It reduces cost and variance.
- Free data: yes.
- Verdict: pre-register nothing as a signal. Adopt as design defaults: inverse
  volatility weights, a no-trade band around target weights (rebalance only when a
  weight is off by more than a set fraction), at most a quarter Kelly computed from
  the lower confidence bound of the edge, not the point estimate. Test the band by
  comparing net turnover and net return with and without it on the candidate 1
  portfolio, which is a cost test, not a performance claim.

## Candidate 10: why retail day traders lose

- Evidence: [Barber, Lee, Liu and Odean (2009)](https://faculty.haas.berkeley.edu/odean/papers/Taiwan%20Performance/Just%20How%20Much%20Do%20Investors%20Lose.pdf)
  show that Taiwanese individuals lose a performance penalty of about 3.8 percentage
  points a year, with almost all of it tracing to aggressive orders. The same group
  finds that most day traders lose after costs, about one in five makes money in a
  typical year, and fewer than 1% does so persistently. Heavy day traders are often
  profitable before costs, which means the cost, not the signal, is the problem.
- Lessons for the system: cross the spread rarely, trade less, do not size up after
  gains, do not average down, and require out-of-sample proof before capital. The
  existing guards (10 bp entry spread cap, daily loss halt) already copy these.
- Verdict: nothing to pre-register. It is the reason the stubs above favor low
  turnover and why intraday families are rejected.

## Machine learning and reinforcement learning

What the literature supports:

- Cost-aware objectives: train and select on net-of-cost returns, and include the
  turnover penalty in the loss or the reward; a model scored before costs picks
  fast-decaying signals that vanish.
- Meta-labeling and triple-barrier labels (Lopez de Prado, 2018, *Advances in
  Financial Machine Learning*): the primary rule decides side, a second model decides
  whether to take it and how much to size. This is the one ML pattern that fits
  candidates 1, 4 and 6, because the rule keeps a prior and the model adds a filter.
  Evidence for it is mostly the author's and practitioner write-ups, so treat it as
  unproven here.
- Honest selection: [deflated Sharpe ratio](https://www.researchgate.net/publication/286121118_The_Deflated_Sharpe_RatioCorrecting_for_Selection_Bias_BacktestOverfitting_and_Non-Normality)
  and the [probability of backtest overfitting](https://doi.org/10.2139/ssrn.2326253)
  (Bailey and Lopez de Prado, 2014; Bailey, Borwein, Lopez de Prado and Zhu, 2017).
  A handful of variants can already produce a Sharpe of 1 by chance on 5 years of
  daily data. The repo already reports both.
- Where ML helps in the cross-section: Gu, Kelly and Xiu (2020, *Review of Financial
  Studies*) find gains from trees and nets on monthly stock returns, driven by
  momentum, liquidity and volatility signals, and with most of the gain in small
  stocks and long-short portfolios that a long-only 69-name account cannot copy.

What fails: end-to-end price-to-action networks on one market with few independent
samples (about 2,700 days and 69 correlated stocks), reward functions that ignore
costs, backtests that reuse the held-out years, and RL policies whose gains vanish
at 3x costs. The repo's 116 failed variants fit this pattern.

Recommendation: do not spend GPU hours on new architectures. If ML is used, use it
as a meta-label filter on a pre-registered rule from the list above, with LightGBM
on the 17 existing features, and apply the deflated Sharpe over all variants tried.

## Summary table

| # | Candidate | Verdict |
| --- | --- | --- |
| 1 | Cross-sectional momentum, 12-1 and 12-7 | Pre-register |
| 2 | Short-term reversal | Reject as a rule (flat in development, edge in small caps and short leg) |
| 3 | Overnight drift with auctions | Reject as a strategy (net CI includes 0, negative at 3x); keep as feature |
| 4 | Earnings-window drift (price-based) | Pre-register |
| 4b | Consensus-surprise PEAD | Reject (data not free; large-cap drift gone per Martineau) |
| 5 | First and last half-hour | Reject (below one round-trip cost) |
| 6 | Opening-range breakout, long only | Pre-register |
| 6b | VWAP reversion | Reject (needs quote-level fills IEX cannot show) |
| 7 | Order-flow imbalance | Reject (horizon and data) |
| 8 | Trend and volatility regime overlay | Pre-register (as overlay on 1) |
| 9 | Sizing and allocation defaults | Adopt as defaults; no signal test |
| 10 | Retail day trading behavior | Not a candidate; design lessons |

Count: 4 pre-registered stubs (1, 4, 6, 8), 6 rejected (2, 3, 4b, 5, 6b, 7), and 2
non-signal items (9, 10).

Most promising, in order: (1) momentum with volatility scaling and the intermediate
horizon variant, because turnover is low and the repo's point estimate was positive;
(8) the regime overlay on it, because the evidence for drawdown reduction is the
most consistent in the literature; (4) the price-based earnings-window drift, because
the repo's analyst-drift interval nearly cleared zero and the data cost is nil.
Expect the 2023-2024 validation to have too little power to confirm any of them
alone; the test years and forward paper results will carry the decision.
