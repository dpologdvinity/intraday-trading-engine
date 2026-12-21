# Applied ML course notes and idea brainstorm (2026-12-21)

The course in `~/courses/applied-ml` has **no trading, microstructure or
time-series content**. The only market mention is a one-line aside about
high-frequency trading and ads (discriminative models only need the decision
boundary). So this file extracts the general ML techniques that transfer and
brainstorms from them, plus the repo's own failure record. Verdicts in the
quant-practice survey are not repeated; ideas below avoid its rejected list
unless a new twist is stated.

## (a) Relevant course files

All paths are under `~/courses/applied-ml`.

- `notes/lecture-notes.md` (lectures 1-5; slides mirror it in `slides/md/slides-1-5.md`):
  production failure modes and drift (about lines 139-195), data cleaning and
  leakage (lines 410-640), calibration for decisions (lines 1085-1146),
  k-fold CV and metrics for imbalance (lines 1319-1430), trees and ensembles
  (lines 1549-2074).
- `colab/L4A_kfold_cv.ipynb`, `colab/L4B_metrics_pr_naive_bayes.ipynb`,
  `colab/L2_Data_Prep_and_Features.ipynb`: CV, PR metrics, feature prep.
- `colab/L8_Transformer_Fall2026.ipynb`, `hw3/` (tiny-Shakespeare transformer):
  sequence models; only useful as architecture reference.
- Not relevant: `hw1`, `hw2` (heart disease, Home Credit), `.venv`, PDFs, `.git`.

## (b) Transferable techniques

| Technique | Source | Use here |
| --- | --- | --- |
| Calibration is king: score then a logistic layer, optimise log-loss, because bids use probability not rank | `notes/lecture-notes.md` ~1105-1146 | Size by calibrated P(excess return > cost), not by model rank; AUC wins without calibration lose money (the mock-interview case). |
| Target encoding leaks unless computed on training folds only | lecture-notes ~579 | Any per-symbol or per-sector mean-return feature must be fold-internal and date-purged. |
| Rank-then-refine funnel (cheap linear retrieval, expensive precise ranker on the top few) | lecture-notes ~1088-1100 | Linear screen over 69 symbols, GBM/transformer only on the top 10. |
| Wide and deep: big linear memorisation plus a deep part | lecture-notes ~1097 | Linear model on hand-built cross features plus a small GRU residual. |
| Trees/LightGBM remain best on tabular; feature engineering beats raw compute | lecture-notes ~1574-2064 | Keep GBM as the default; spend effort on features and labels. |
| Bagging vs boosting variance/bias, ensembles of weak learners | lecture-notes ~1939-2074 | Bag many shallow models across seeds and horizons; average out noise. |
| Precision/recall/AUCPR for imbalanced outcomes | lecture-notes ~1270-1430 | Big-move days are rare; judge a "buy" classifier by precision at top-k, not accuracy. |
| Drift and monitoring (data drift, concept drift, calibration drift) | lecture-notes ~139-195, 466 | Rolling calibration check on paper fills; auto-demote a sleeve when calibration drifts. |
| Iterative loop and monitoring feedback | lecture-notes ~143 | Feeds the "learning from paper" section of the design. |

## (c) Idea stubs

Pass criterion for all: net bp/trade lower 95% bootstrap CI bound above 0 at 1x
costs and positive point estimate at 3x, on development years, counted in the
idea ledger's deflation. Horizons: D = daily bars, M = minute bars, N = news.

1. **Calibrated-edge sizing wrapper (confidence: medium).** Take any existing
   leaning sleeve (momentum, analyst drift), fit isotonic or Platt calibration
   of P(5-day excess > cost) on 2016-2022, hold the position only when calibrated
   P exceeds a cost-derived threshold, size proportional to edge/variance.
   Horizon days to weeks, D. Why: course point that rank without probability
   loses money; filters trades that cannot cover cost.
2. **Funnel screen then GBM (medium).** Linear model on 20 cheap features ranks
   69 symbols weekly, LightGBM refines the top 10. Horizon 1-4 weeks, D.
   Why: reduces noisy-model overfitting on a small universe.
3. **Purged walk-forward bagging of LightGBM (medium).** 50 shallow trees on
   bootstrapped date blocks, different seeds, label = 10-day cross-sectional
   excess rank, average predictions. D. Why: variance reduction is the main
   course lesson; single-model grids were noisy.
4. **Drift-gated sleeve switch (medium).** Rolling 60-day calibration error and
   hit rate of each sleeve; trade the sleeve only while calibration is within
   band, else hold index. D. Why: concept drift detection from lecture 1.
5. **Top-k precision classifier for big-move days (low).** Binary label:
   next-day return in top decile of universe; optimise AUCPR, buy only when
   precision at top 3 historically exceeds breakeven. D plus N. Why: imbalanced
   metrics approach; rare large winners offset spread.
6. **News-count surprise (medium).** Headline volume z-score vs own 60-day
   baseline (not sentiment), buy next open on spikes, hold 3-10 days. N + D.
   Why: attention effect, cheap to compute from 335k headlines, direction-free.
7. **Wide-and-deep cross features (low).** Linear model over sector x
   market-regime x momentum-bucket interactions plus small GRU residual on 60
   daily bars. D. Why: course wide-and-deep memorisation; low-variance.
8. **Cross-fold stacking of sleeves (medium).** Out-of-fold predictions from
   momentum, analyst drift and FinBERT trees feed a logistic combiner; the
   combiner is the allocator signal. D plus N. Why: stacking beats picking one
   of three inside-CI leads.
9. **Opening-gap fade conditioned on no news (low).** Gap > 2 sigma with zero
   headlines overnight, buy gaps down at open with a limit, exit at close. M + N.
   Why: no-news gaps are more likely liquidity noise; risk that IEX open prints
   are thin.
10. **Cost-aware label (medium).** Train with label = return minus modelled
    half-spread and fees, regress with Huber loss so the model learns to say
    "no trade" itself. D or M. Why: all prior grids lost to cost, so put cost
    inside the target.
11. **Day-of-month and turn-of-month flow (low).** Hold the top-momentum names
    only from 4 days before to 3 days after month end. D. Why: pension and
    payroll flows are documented in the literature; cheap to test, low turnover.
12. **Earnings-week volume-surge follow (medium).** Abnormal volume on the
    earnings reaction day with same-sign close, hold 20 sessions. D. Why: price
    and volume only version of drift (complements survey item 4).
13. **Sector-relative momentum with encode-in-fold sector means (medium).** Rank
    each stock vs its sector median to avoid sector bets; target encoding done
    inside folds. D. Why: course leakage lesson plus lower factor risk.
14. **Weekend-effect from news (low).** Friday-evening negative headlines with
    small price move, buy Monday open, hold 2 days. N + D. Why: delayed
    reaction to Friday news dumps.
15. **Ridiculous: headline length and exclamation features (low).** Fixed-pattern
    text statistics (length, caps ratio, "!" count) fed to a GBM with the news
    count. N. Why: nearly free, probably noise, a cheap null for the ledger.
16. **Ridiculous: seed-lottery ensemble (low).** Train 200 tiny MLPs on random
    feature subsets, buy names where more than 70% vote long. D. Why: random
    subspace voting; mostly a test of the deflation machinery.
17. **Ridiculous: inverse volatility parity of the whole universe with monthly
    rebalance as a baseline (medium).** Not a signal: tests whether holding
    with vol weighting beats equal-weight holding after costs, a harder
    benchmark for every other sleeve. D.
18. **Monitoring-driven stop rule (medium).** Exit a held position early when
    its realised vol exceeds 2x its training-time vol (drift in the input
    distribution). D. Why: drift detection applied per position; aims to cut
    losing-day size.

## Strongest three

1. Cost-aware label (10), because every earlier failure was cost versus signal.
2. Cross-fold stacking of sleeves (8), because three leads sit inside their CIs
   and a combiner is the cheapest way to tighten them.
3. Calibrated-edge sizing wrapper (1), the course's clearest lesson and
   compatible with the allocator design.

## Medium article: How I'm using machine learning to trade (Analytics Vidhya)

- URL: https://medium.com/analytics-vidhya/how-im-using-machine-learning-to-trade-in-the-stock-market-3ba981a2ffc2
- Author: not confirmed (article body not readable; no author byline captured)
- Date: not confirmed (2021-era piece by its content; exact date not captured)
- Access status: WebFetch returned HTTP 403 Forbidden, so the article body was NOT read. Not circumvented. A WebSearch returned only a search-engine snippet. No author GitHub repo was located or read.

Summary (from the search snippet only, unverified against the article):
The author describes a personal experiment using logistic regression, a basic classifier, to generate buy signals. Exits are rule-based: sell after a fixed percentage gain, cut losses after a fixed percentage drop. The snippet says it was tested on Goldman Sachs (GS) and as a back-test on 2021 data across the Dow 30. Features, labels, the train/test split, position sizing and any claimed returns were not captured, so they cannot be reported.

Testable ideas for a long-only US-stock system with free data:
- Logistic-regression next-day up/down classifier with fixed take-profit/stop-loss exits. Rule: enter long when P(up) exceeds a threshold, exit at +X% or -Y%, time stop. Horizon: daily bars. Data: daily OHLCV (data/ml/1Day already has it). Pre-register the threshold, X, Y and costs before running.
- Same classifier, but a pure-probability baseline: compare the entry rule against holding the same symbols over the same dates, net of costs. Horizon: daily. Data: daily OHLCV plus a benchmark.

Honest assessment of evidence quality:
1. Out-of-sample: unknown. A 2021 back-test on the Dow 30 with no described holdout is in-sample unless the author split the data, and the snippet does not say so.
2. Costs and survivorship: no evidence of costs, slippage or fees in the snippet. The Dow 30 is a current-constituent list, so survivorship bias is likely unless the author used point-in-time membership.
3. Look-ahead and sample size: unknown. A single stock (GS) plus one year of 2021 data gives too few trades to support a claim, and the fixed-percentage exits should be checked for look-ahead in how the labels were formed.

## Web articles: IBKR Quant (ML algorithms for stock prediction) and QuantInsti (trading using ML in Python)

Status: the IBKR article could not be read (HTTP 403 on WebFetch; not retried or circumvented). The QuantInsti article was read in full.

### 1. IBKR Quant: "Machine learning algorithms for stock market prediction"

- URL: https://www.interactivebrokers.com/campus/ibkr-quant-news/machine-learning-algorithms-for-stock-market-prediction/
- Author/date: not determined (page blocked).
- Summary: Not read. The page returned HTTP 403 Forbidden, so no data, features, labels, model, validation, or claimed results could be checked. Nothing from this article is cited below.
- Testable ideas: none drawn from this article.
- Evidence assessment: Unknown, because the content was not read. Any claims about it should be treated as unverified until someone reads it through a normal browser.

### 2. QuantInsti: "Trading using machine learning in Python"

- URL: https://blog.quantinsti.com/trading-using-machine-learning-python/
- Author/date: Varun Divakar, published 2023-08-24 (revamped 2023-08-18).
- Summary: Uses daily AAPL OHLC from Yahoo Finance (volume and adjusted close dropped; start year not stated). Features are one-day-lagged OHLC, with returns used for stationarity. The target is the same-day Close. Models are a Lasso regression in a scikit-learn pipeline with mean imputation and RandomizedSearchCV tuning, plus an unsupervised 4-component Gaussian mixture for regime detection on shifted data. Validation is a chronological train/test split with training fractions from 50% to 97%, plus 5-fold CV that the article describes as random partitioning. The reported result is a mean absolute error of about 0.0143 to 0.0166 across splits, with test error below training error, which the author calls "a red flag." No returns, Sharpe, drawdown, or costs are reported. The article ends by promoting a paid course.
- Testable ideas:
  - Next-day return direction, long/flat on AAPL-style names. Rule: long at close if the model predicts up. Horizon: 1 day. Data: daily adjusted OHLCV (free).
  - Lagged-return Lasso forecast of next-day return, sized by sign. Horizon: 1 day. Data: daily adjusted close.
  - Regime filter: go flat when a 4-state GMM on trailing returns and volatility lands in the high-volatility regime. Horizon: daily. Data: daily adjusted OHLCV (free). Fit on expanding windows only.
- Evidence assessment: The split is chronological, but the 5-fold CV is random and can leak future information into training. There are no costs, no walk-forward test, no strategy returns, and only one stock, so the evidence is weak and the error metric does not show a tradable edge.

### Most testable ideas overall

1. Walk-forward next-day long/flat rule on a broad set of US stocks with a 5 bp per side cost and a holding-the-same-stocks benchmark.
2. High-volatility regime filter using expanding-window GMM, compared against the unfiltered strategy on the same test years.

## Web articles batch 2: Alister Scott (Medium), Alpaca Learn, GeeksforGeeks

Fetched 2026-12-21 with WebFetch. Two of four pages returned HTTP 403 and were not
circumvented: they are recorded as unread.

### 1. Alister Scott, "Best Machine Learning Models for Algorithmic Trading Explained Simply"

URL: https://medium.com/@alister.scott/best-machine-learning-models-for-algorithmic-trading-explained-simply-6c7fbe874fa5

Status: UNREAD (HTTP 403 on first attempt). Author/date, content and ideas unknown. No
claims from this article are used anywhere in this repo.

### 2. Stephen Coley, "Trader to Trader: How to Get Started with Machine Learning in Trading" (Alpaca Learn)

URL: https://alpaca.markets/learn/how-to-get-started-with-machine-learning-in-trading
Author/date: Stephen Coley (financial mathematics master's student), 2025-03-11.

Summary: a proof-of-concept that predicts AAPL returns and paper-trades them through
Alpaca. Data: 1-minute AAPL bars (about a year for training), pulled each minute live.
Features: Bollinger Bands, SMAs and RSI, normalized by distance from the last close
divided by EWMA volatility, plus price/volume features (code not shared). Label:
15-minute forward return, top 25% = buy, bottom 25% = sell, middle = hold. Model:
CatBoost classifier (optional GPU), saved with joblib. Validation: forward-chaining
(walk-forward) with ROC/AUC and confusion matrices. Execution: market orders, one
symbol, size from account value with a 2x margin assumption. Claimed results: none
(no return, Sharpe, drawdown or accuracy figures); the author calls it rudimentary.

New testable ideas (candidates for the ledger, none pre-registered):
- **Volatility-normalized indicator features (medium).** Express RSI, Bollinger and SMA
  distances as (close - indicator) / EWMA vol so features are scale-free across the 69
  symbols. D or M. Check the existing feature set for this before building; likely
  cheap and only a feature-quality improvement.
- **Tail-quantile ternary label with abstain class (medium).** Label = top 25% buy,
  bottom 25% (flat for long-only), middle = no trade, on 15-60 minute or 1-day
  horizons; train CatBoost and trade only the buy tail. Rule: enter at the next bar
  open when P(buy) exceeds a cost-derived threshold. M or D. Related to stub 10 and 5
  above but adds a middle class to teach the model to abstain.
- **CatBoost with native categorical symbol and sector (low).** Symbol and sector as
  categorical features instead of one model per symbol or one-hot, with ordered target
  statistics (leak-safe inside folds). D. Pairs with stub 13.
- **Pooled 15-minute horizon test on the 69 stocks (low).** The article's own setup,
  pooled; expect a loss to costs (our spread-crossing hurdle at 5 s to 30 min is
  already documented), so it is useful mainly as a cheap null result.

Alpaca capabilities mentioned that the project may not use yet: `StockQuotesRequest`
and `StockTradesRequest` for historical quotes/trades; `CorporateActionsRequest`
(splits and dividends, relevant to adjusted data and dividend booking); bracket,
stop, stop-limit and trailing-stop order requests (`StopLossRequest`,
`TakeProfitRequest`, `TrailingStopOrderRequest`) usable for server-side exits that
survive a host sleep, which has killed the bots before; `GetAssetsRequest` for
tradable/fractionable filters; account buying-power and margin multiplier fields (our
system is long-only cash, so not needed). It mentions `feed='sip'` for historical
pulls; whether the free plan allows that must be checked against Alpaca's current
docs before relying on it (we use IEX). The article does not mention the news API or
fractional orders.

Evidence assessment: educational demo, no reported numbers, so there is no
out-of-sample or cost evidence to weigh; walk-forward is stated but not shown.
Market orders and one share per signal imply costs were ignored; look-ahead status
cannot be checked because the feature code is not shared.

### 3. GeeksforGeeks, "Machine Learning in Trading: Revolutionizing the Financial Markets"

URL: https://www.geeksforgeeks.org/machine-learning/machine-learning-in-trading-revolutionizing-the-financial-markets
Author/date: not stated (GeeksforGeeks staff content), last updated 2024-08-08.

Summary: a conceptual overview with no experiments. Data named: historical prices,
news, social media and financial reports for sentiment, economic indicators, real-time
market data. Features and labels are not defined. Models listed: linear regression,
SVR, decision trees, ARIMA, LSTM, CNN, NLP sentiment, clustering of similar stocks,
reinforcement learning in simulated markets. Validation: none described, only a
warning about overfitting. Claimed results: qualitative only (unnamed funds
"outperform traditional approaches", sentiment gives "early warnings").

New testable ideas:
- **Cluster-neutral relative strength (low).** Cluster the 69 stocks on rolling
  60-day return correlation (not sector labels), rank momentum within cluster, hold the
  top of each cluster. D. Overlaps stub 13; the difference is data-driven clusters
  re-fit inside each fold.
- **Downturn-probability exposure scaler (low).** Classifier for P(index drawdown over
  the next 10 days exceeds 5%), scale the sleeve's gross exposure down as P rises. D.
  Overlaps survey item 8 (regime overlay); treat it as a variant of it, not new.
- Nothing else is concrete enough to test; RL and LSTM are already covered by our RL
  search and prior grids.

Evidence assessment: marketing-style survey, no data, no validation, no costs, no
numbers; zero evidential value for any strategy claim.
Alpaca capabilities: none mentioned.

### 4. Retry: Analytics Vidhya, "How I'm using machine learning to trade in the stock market"

URL: https://medium.com/analytics-vidhya/how-im-using-machine-learning-to-trade-in-the-stock-market-3ba981a2ffc2
Status: blocked again (HTTP 403 on the plain retry). Unread.

### Most testable ideas overall

1. Tail-quantile ternary label with abstain class and cost-derived threshold (builds on
   stubs 5 and 10), cheap on existing daily and minute data.
2. Volatility-normalized indicator features with CatBoost and native symbol/sector
   categoricals inside purged folds (with stub 13).
3. Server-side bracket/stop orders for exits (infrastructure, not a signal): removes
   the missed-sell failure mode when the host sleeps; needs owner OK before paper use.
