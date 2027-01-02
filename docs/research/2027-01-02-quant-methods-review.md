# Quantitative methods review for families L2 and L5

Date: 2027-01-02. Status: literature review, no experiments run, no contract changed.

Purpose: shape the design of L2 (rankers and sequence models on the survivorship-reduced
all-US daily panel, see [us-all-panel.md](us-all-panel.md)) and L5 (one cross-sectional
sequence model pretrained on that panel with a profit objective), under the constraints in
[the ML program](../specs/2026-12-31-ml-program-2027.md): long-only, about $5,000, daily or
slower decisions, free data, pre-registration, block bootstrap, deflated Sharpe and PBO.

How to read the figures. Only the numbers from Gu, Kelly and Xiu (2020) were read in the
paper's own text (PDF fetched and searched). Every figure marked with a dagger (†) was seen
only in a search-result summary of the source and should be checked against the paper before
it is quoted elsewhere. Figures marked "(mine)" are arithmetic done for this review. Paywalled
pages were not fetched. Several journal pages returned HTTP 403, so some abstracts below come
from secondary summaries.

## Main conclusions

1. Headline machine-learning results use about 6,200 stocks a month over 30 out-of-sample
   years, in equal-weighted, long-short, microcap-heavy portfolios. Long-only, costs, no
   microcaps and 13 years each remove a large part of the edge.
2. Deep sequence models on prices have weak out-of-sample records and decay after publication.
3. Our harness matches most best practice. Its gaps are listed in section 4.
4. The most credible long-only $5,000 signals are slow and fundamentals-based, which is where
   low accruals sits. FINRA short interest and 10-K text changes are the best free additions.
5. Probability that L2 produces a candidate at the deflated-Sharpe gate of 0.9: about 7%
   (judgement, section 7).

## 1. The cross-sectional machine-learning literature

**Gu, Kelly and Xiu (2020)** ([paper](https://dachxiu.chicagobooth.edu/download/ML.pdf)). Sample:
March 1957 to December 2016, nearly 30,000 stocks, more than 6,200 per month on average, 94
characteristics, 30 years out of sample. Measured results from the paper:

| Item | Value |
| --- | --- |
| Monthly out-of-sample R-squared, OLS on all 920 features | -3.46% |
| Same, OLS on size, value, momentum only | 0.16% |
| Same, elastic net | 0.11% |
| Same, trees and neural nets, top 1,000 stocks by market equity | 0.52% to 0.70% |
| Value-weighted long-short decile, best network (4 layers) | Sharpe 1.35, 2.26% per month |
| Same, equal-weighted | Sharpe 2.45 |
| Value-weighted top decile only (long leg), same network | Sharpe 0.81, 1.75% per month |
| Value-weighted bottom decile, same network | Sharpe -0.23 |
| Monthly turnover of the network portfolios | 110% to 130% |
| Monthly turnover, short-term reversal decile spread / size spread | 172.6% / 22.9% |

The paper states that the short side of all portfolios is essentially flat after 2000, and
that the top predictors are momentum, short-term reversal, liquidity and volatility variables.
It reports no transaction-cost-adjusted Sharpe. The R-squared is pooled and not demeaned, so it
mixes time-series and cross-sectional predictability. A rank IC is a different quantity. If the
pooled R-squared were all cross-sectional, 0.40% would imply a correlation near 0.06 (mine).
That is a rough scale for the IC, and probably generous for a cross-sectional rank IC.

**Follow-ups, with the same question: where does the edge live?**

- Chen, Pelger and Zhu ([arXiv](https://arxiv.org/abs/1904.00745)): out-of-sample Sharpe 2.6 for
  the adversarial pricing-kernel model on all stocks, 1.4 on the 1,500 largest and 0.9 on the
  550 largest†. The authors also note that the Gu-Kelly-Xiu Sharpe ratios drop by about half
  under value weighting, which they read as dependence on small stocks†
  ([summary](https://www.alphaxiv.org/abs/1904.00745)).
- Bryzgalova, Pelger and Zhu ([JF 2025](https://onlinelibrary.wiley.com/doi/full/10.1111/jofi.13477)):
  Sharpe ratios fall significantly when microcaps and many small-to-mid caps are removed†.
- Avramov, Cheng and Metzker ([SSRN](https://ssrn.com/abstract=3450322)): deep-learning profits
  come from hard-to-arbitrage stocks and high-limits-to-arbitrage states, and shrink with
  reasonable trading costs because of high turnover and extreme positions†. A university
  summary reports payoff drops of 62% excluding microcaps, 68% excluding unrated firms and 80%
  excluding distressed firms†
  ([summary](https://media-outreach.com/View/hong-kong/45101/cuhk-business-school-research-looks-at-the-limitations-of-using-artificial-intelligence-to-pick-stocks)).
  The abstract also says the signals are profitable in the long leg and in recent years†.
- Freyberger, Neuhierl and Weber ([RFS 2020](https://www.nber.org/system/files/working_papers/w23227/w23227.pdf)):
  nonparametric selection raises an equal-weighted hedge Sharpe about 50% over a linear
  model†. Leippold, Wang and Zhou ([JFE 2022](https://doi.org/10.1016/j.jfineco.2021.08.017)):
  in retail-dominated China the edge is strongest in small stocks†.
- Kelly, Malamud and Zhou ([NBER](https://www.nber.org/papers/w30217)): with parameters far above
  observations, prediction gains rise with complexity, shown for market timing, with an
  information ratio near 0.3 against buy-and-hold†. Nagel
  ([NBER](https://www.nber.org/system/files/working_papers/w34104/w34104.pdf)) shows the
  random-feature forecasts reduce to a volatility-timed momentum strategy that happened to do
  well in history†. Treat "virtue of complexity" as unproven for cross-sections at our size.

**Breadth, ours against theirs.** Gu, Kelly and Xiu have about 6,200 stocks per month and 360
out-of-sample months. Our panel has about 8,200 names in total over 2009 to 2022, so roughly
156 months in all, with a development window that ends in 2022. The simultaneous count of
listed names is lower than 8,200 (not measured here). We have more small and delisted names
but about a fifth of their 720 months. One mostly rising market means few independent tests
of "does this survive a crash", and 2022 is the only full calendar bear year.

**What survives costs and a long-only rule.** The evidence points the same way in every paper
above: the long-short, equal-weighted, all-stock numbers are the largest, and each restriction
we face cuts them. The long leg of the best network earned a Sharpe of 0.81 on a value-weighted
basis, before costs. The one after-cost result I could read was a summary saying the edge
shrinks with reasonable costs†. No paper I found reports a net, long-only, microcap-excluded
machine-learning Sharpe above 1 on a 10-year window.

## 2. The fundamental law of active management

Grinold and Kahn: information ratio is about IC times the square root of breadth, where breadth
is the number of independent bets per year. Clarke, de Silva and Thorley add a transfer
coefficient (TC) for constraints such as long-only, which cut the realised ratio
([summary](https://truetheta.io/concepts/financial-engineering/fundamental-law-of-active-management/)†).
Required IC for a ratio of 1, solved as IC = 1 / (TC x sqrt(breadth)) (mine):

| Portfolio | Bets per year | IC needed at TC 1.0 | at TC 0.5 | at TC 0.3 |
| --- | --- | --- | --- | --- |
| 25 names, monthly rebalance | 300 | 0.058 | 0.115 | 0.193 |
| 25 names, 63-day hold | 100 | 0.100 | 0.200 | 0.333 |
| 250 names, monthly | 3,000 | 0.018 | 0.037 | 0.061 |
| 250 names, weekly | 13,000 | 0.009 | 0.018 | 0.029 |
| 2,000 names, monthly | 24,000 | 0.0065 | 0.013 | 0.022 |

Reading the table:

- A 25-name monthly book needs an IC near 0.06 even with no constraint loss. Published IC
  values for the best signals are of that order (a practitioner rule of thumb calls 0.05 good
  and 0.10 great†), and our best measured rank IC is 0.006 on the S&P 500. On 25 names at that
  IC the law gives an information ratio of 0.10 (mine).
- A 250-name weekly book needs only about 0.02 to 0.03 at a long-only transfer coefficient of
  0.3 to 0.5. It is cheaper in IC and dearer in cost. Weekly turnover is where
  Novy-Marx and Velikov find most anomalies stop paying (section 5).
- Breadth is overstated. Stocks share market, industry and size factors, and a 63-day label
  overlaps across weeks. Effective breadth is often a fraction of the count, so the IC needed is
  higher than the table. The law also gives no credit for a short regime sample.
- The measured IC of 0.006 times sqrt(13,000) gives 0.68 at TC 1.0 and about 0.27 at TC 0.4
  (mine). That is consistent with our ML variants not clearing the gate.

## 3. Sequence and deep models on price data

- **Sirignano and Cont** ([arXiv](https://arxiv.org/abs/1803.06917)): an LSTM on order-book
  history predicts the next price move with stable out-of-sample accuracy across about 1,000
  stocks†. It reports accuracy, not a net strategy, and needs order-book data and speed that a
  retail daily strategy lacks.
- **Fischer and Krauss** ([EJOR 2018](https://www.sciencedirect.com/science/article/abs/pii/S0377221717310652)):
  LSTM on S&P 500 constituents, 1992 to 2015, daily long-short, 0.46% per day before costs,
  0.26% after costs, Sharpe 5.8 before costs†. The authors state the edge was arbitraged away
  from 2010, with after-cost profitability fluctuating around zero†
  (the earlier [Krauss, Do and Huck paper](https://www.econstor.eu/bitstream/10419/130166/1/856307327.pdf) reports the same fade†). The picked
  stocks were high-volatility short-term reversal names†.
- **Jiang, Kelly and Xiu** ([SSRN 3756587](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3756587), Journal of
  Finance 2023): an image CNN on price and volume charts, trained 1975 to
  1986, tested 1987 to 2016. Gross out-of-sample Sharpe reaches 7.2 for equal-weighted weekly
  decile spreads and 1.7 value-weighted†. Value-weighted weekly turnover is about 620% to
  690%†. A summary says the 7.2 falls to about 1.5 when large stocks get more weight†. The
  paper itself says the weekly strategy is mostly for market-maker-like investors†.
- **Transformers on daily cross-sections.** I found arXiv preprints (for example
  [arXiv 2603.13252](https://arxiv.org/pdf/2603.13252), [arXiv 2612.17441](https://arxiv.org/html/2612.17441))
  but no peer-reviewed US result with net-of-cost numbers against a tuned gradient-boosting
  baseline. I did not read them. A search summary of one GitHub study reports that shuffled
  K-fold validation inflated a boosting IC from 0.026 to 0.114, which is leakage†
  ([repo](https://github.com/adrienliao/ml-return-prediction)). Treat the transformer evidence
  as an open question, not a result.

Pattern: the published price-only deep models are short-horizon, high-turnover and small-cap
heavy, and they decay after the sample in which they were found.

## 4. Evaluation methodology, and what our harness lacks

**The standards.**

- Harvey, Liu and Zhu ([NBER](https://www.nber.org/system/files/working_papers/w20592/w20592.pdf)):
  at least 316 factors had been tested by 2012. A new factor needs a t-ratio above 3.0 to control
  the false discovery rate at 1% and about 3.9 for a 5% family-wise error rate†. Harvey and Liu
  ([SSRN](https://ssrn.com/abstract=2474755)) give a non-linear Sharpe haircut that grows as the
  raw Sharpe falls†.
- Bailey and Lopez de Prado ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551)):
  the deflated Sharpe compares the winner with the expected best of N null trials, and corrects
  for skew and kurtosis. They advise using an effective, clustered trial count†. The
  probability of backtest overfitting
  ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253)) is the chance that the
  in-sample best ranks below the median out of sample, estimated by combinatorially symmetric
  cross-validation†.
- McLean and Pontiff ([Journal of Finance 2016](https://gwern.net/doc/economics/2016-mclean.pdf)):
  97 predictors earn 26% less out of sample and 58% less after publication†. A later update
  gets 27% and 41%†. Plan forward tests for a haircut of that size.
- Hou, Xue and Zhang ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3275496)):
  65% of 452 anomalies fail t of 1.96 with microcaps down-weighted, 82% fail 2.78†. Chen and
  Zimmermann ([paper](https://ideas.repec.org/a/now/jnlcfr/104.00000112.html)) replicate 98% of
  161 clear predictors†, and Jensen, Kelly and Pedersen
  ([JF](https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.13249)) estimate an 82.4%
  Bayesian replication rate†. The disagreement is about microcap weighting, which matters here.
- Lopez de Prado, *Advances in Financial Machine Learning*
  ([chapter notes](https://reasonabledeviations.com/notes/adv_fin_ml/)†): purged k-fold removes
  training rows whose labels overlap the test period, an embargo drops rows just after it, and
  combinatorial purged cross-validation gives a distribution of out-of-sample paths. The
  triple-barrier label and meta-labeling are for path-dependent exits.

**Where our harness stands** (checked in code):

| Practice | Repo status |
| --- | --- |
| Pre-registration, reserved holdout and test years | Present, enforced in code |
| Block bootstrap for confidence intervals | Present, 21-day blocks (`hft/portfolio/series_stats.py`) |
| Deflated Sharpe with cumulative trial count | Present (`hft/ml/evaluate.py`); reproduces 0.76 for Sharpe 1.03 at 430 trials (mine) |
| Probability of backtest overfitting | Present, 16-block matrix form (`hft/ml/rl_train.py`) |
| Walk-forward with embargo | Present, 21 sessions (`hft/ml/hold21.py`, `hft/ml/folds.py`) |
| Random and matched-entry controls, single-signal benchmarks | Present in the idea loop and the ledger |

Gaps, in order of importance:

1. **Purge length.** A 21-session embargo is shorter than a 63-day label. Rows in the last 63
   sessions before a validation year have labels that reach into it. Set the embargo to at
   least the label horizon, counted in sessions, on the stock-day panel.
2. **Deflated Sharpe uses the normal-returns variance.** It omits the skew and kurtosis terms,
   so a long-only book with negative skew looks better than it should. It also counts raw
   trials and does not estimate an effective number by clustering trial returns. The raw count
   is conservative, and the missing tail terms are not.
3. **One out-of-sample path.** Yearly walk-forward gives a single path. Combinatorial purged
   cross-validation would give a distribution of paths and a better PBO. The walk-forward has
   four validation years, which is thin.
4. **No t-statistic gate on the signal itself.** The gate is on the deflated Sharpe of a
   portfolio. For rankers, add a year-block t-statistic on the rank IC and require it to
   exceed 3, following Harvey, Liu and Zhu, before any portfolio is built.
5. **Triple-barrier labels and meta-labeling** add little for fixed-horizon, long-only, equal
   weight holds. Wave 2 already tested a meta-label and it failed.

The gate itself is tight enough to matter. Using the repo's formula, the annual Sharpe needed
for a deflated Sharpe of 0.9 (mine):

| Trials counted | 8 years of days | 13 years of days |
| --- | --- | --- |
| 1 | 0.45 | 0.36 |
| 100 | 1.35 | 1.06 |
| 430 | 1.52 | 1.19 |
| 1,000 | 1.61 | 1.26 |

The first row of each column is a single trial over 2,016 and 3,276 days. With the ledger's 430
trials, a new candidate must show a net Sharpe near 1.2 over 13 years, or 1.5 over 8. The best current candidate, low
accruals, stands at 1.03 (family J amendment).

## 5. Small caps, delistings and trading costs

- **Delisting bias.** Shumway ([1997](https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=10185&context=facpub))
  shows CRSP omits many large, negative returns for performance-related delistings. Shumway and
  Warther ([1999](https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=10184&context=facpub))
  find the Nasdaq bias is 4.7 times the NYSE and Amex bias, suggest imputing -30% (NYSE and
  Amex) and -55% (Nasdaq), and find no Nasdaq size effect after correction†. Our panel has 706
  files with stale zero-volume tails and 228 names with no vendor rows
  ([us-all-panel.md](us-all-panel.md)). A ranker will buy future delistings unless an explicit
  terminal return is booked, so book one and test it against -100%.
- **Microcaps carry most anomaly evidence.** Green, Hand and Zhang
  ([RFS 2017](https://kenaninstitute.unc.edu/publication/the-characteristics-that-provide-independent-information-about-average-u-s-monthly-stock-returns/))
  find only two characteristics independent outside microcaps since 2003†. Asquith, Pathak and
  Ritter ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=525623)): constrained stocks
  underperform 215 bp a month equal-weighted but an insignificant 39 value-weighted†.
- **Costs.** Novy-Marx and Velikov ([NBER](https://www.nber.org/papers/w20721)): anomalies with
  one-sided monthly turnover under 50% mostly keep a net spread, and a buy/hold band is the best
  technique†. Frazzini, Israel and Moskowitz ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2294498))
  find institutional costs far below older estimates, with reversal the most constrained†, but
  that is patient institutional trading. An SEC study of 2013 small caps reports median effective
  spreads of 0.88 to 3.15 cents for $2 to $5 billion stocks and 3.99 to 56 cents for the
  smallest ([SEC](https://www.sec.gov/marketstructure/research/small_cap_liquidity.pdf)†).

**What $5,000 can capture.** Capacity is not the constraint. A 25-name book holds $200 a
name, so price impact is negligible and fractional shares make it tradable. The spread is the
whole cost. The gross alpha a strategy needs per year just to pay round-trip spread (mine):

| Hold | Round trip 10 bp (5 bp half) | 20 bp (10 bp half) | 60 bp (30 bp half) |
| --- | --- | --- | --- |
| 5 days | 5.0% | 10.1% | 30.2% |
| 21 days | 1.2% | 2.4% | 7.2% |
| 63 days | 0.4% | 0.8% | 2.4% |

So slow, 21 to 63 day holds in names with half-spreads up to 30 bp are affordable, and weekly
or faster turnover in small caps is not. This matches Novy-Marx and Velikov. The realistic
target is a monthly or quarterly book over the 2,000 most liquid names, with small caps only
through a fundamentals signal that earns several hundred basis points per trade.

## 6. Alternative data reachable for free

| Source | Documented effect | Free? | Survives costs long-only? |
| --- | --- | --- | --- |
| FINRA short interest | See below | Yes, semi-monthly | As a screen, plausibly |
| 10-K and 10-Q text changes | 34 to 58 bp per month long-short across filings, up to 188 in risk factors† | Yes (EDGAR) | Partly, slow signal |
| Earnings-call text | Not researched here | Transcripts are licensed | Unknown |
| Analyst revisions | Not researched here | No | Unknown |
| Search attention | Two-week price pressure, then reversal† | Limited history | Unlikely |

- **Short interest.** Rapach, Ringgenberg and Zhou ([JFE 2016](https://ideas.repec.org/a/eee/jfinec/v121y2016i1p46-65.html))
  predict aggregate returns with annual R-squared near 13%†, but that is one trending market
  series. In the cross-section, Boehmer, Jones and Zhang ([JF 2008](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.2008.01324.x))
  find heavily shorted stocks underperform by 1.16% over 20 days, from daily NYSE order data
  2000 to 2004 and not bi-monthly short interest†. The effect sits in the short leg and in small,
  hard-to-borrow names (Asquith et al.), so the long-only use is to exclude high-short-interest
  names and to add level and change as features dated by publication.
- **10-K text.** Cohen, Malloy and Nguyen ([JF 2020](https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12885))
  short "changers" and buy "non-changers", with the best result (188 bp a month, t 2.76) in the
  risk-factor section†. Non-changers are most of the universe, so a long-only version mostly
  avoids changers. Use it as a negative screen.
- **Attention.** Da, Engelberg and Gao ([JF 2011](https://rady.ucsd.edu/faculty/directory/engelberg/pub/portfolios/GOOGLE.pdf))
  find search spikes predict two weeks of higher prices then a reversal†. Too short for our costs.

Earnings-call text and analyst data were not researched in this pass. No free, documented,
cost-surviving edge was found for either.

## 7. Recommendations

**L2 (rankers on the all-US panel), ranked by expected value:**

1. **Gate on rank IC first.** Compute the per-date rank IC of every candidate, by year and by
   liquidity tier, and require a year-block t-statistic above 3 before building a portfolio.
   Reason: sections 2 and 4. An IC near 0.02 to 0.03 is enough for a 250-name book, and it is
   cheap to test.
2. **Two pre-declared liquidity tiers, reported separately.** Tier A is about the 2,000 most
   liquid names (cost floor 5 to 10 bp half-spread). Tier B adds names down to a 60-day median
   dollar volume near $1 million (cost floor 10 to 30 bp). Reason: the published edge sits in
   small, hard-to-trade names (section 1), so we must see it with and without them, and
   the survival of any Tier B result depends on holds of 21 days or more (section 5).
3. **Slow, fundamentals-led features, rank-normalised per date, at most 40.** Accruals,
   profitability, asset growth and value from filings with filing-date lags. Momentum 12-1,
   one-month reversal, volatility, illiquidity. FINRA short-interest level and change dated by
   publication. Optional 10-K change flag. Reason: sections 1 and 6, and the only rule that
   passes below the gate is a fundamentals rule.
4. **Regularised linear and shallow-tree models first.** Ridge and LightGBM with shallow trees
   and seed ensembles, target the per-date rank of the 63-day (and 21-day) forward return net of
   the cost floor. Neural nets only as a paired comparison. Reason: in Gu, Kelly and Xiu the
   gap among the better models is small against the gap to OLS, and tuned trees are a hard
   baseline.
5. **Portfolio with a buy/hold band.** 25 to 50 names, equal weight, monthly decisions, buy in
   the top 10% of rank, hold until out of the top 30%, minimum hold 21 days, one-sided
   turnover under 50% a month. Reason: Novy-Marx and Velikov.
6. **Splits.** Expanding walk-forward, train 2009 to 2014, validate each year 2015 to 2022,
   purge and embargo of at least the label horizon in sessions (63), holdout and test years
   unopened. Add combinatorial purged cross-validation for the PBO. Reason: section 4.
7. **Controls in the same run.** Accruals-only rule, 12-1 momentum, random top-N within the
   tier, within-date label shuffle, and a membership-masked (point-in-time) re-run. Report a
   terminal-return sensitivity at -30%, -55% and -100%. Reason: McLean-Pontiff decay,
   survivorship (Shumway), and the earlier survivorship failures in this repo.
8. **Trial cap.** At most 24 new variants, pre-registered. With the ledger at 430, the
   required Sharpe is about 1.5 over eight validation years (section 4 table).

**L5 (pretrained cross-sectional sequence model):**

1. **Start only after L2 shows a positive out-of-sample rank IC** (t above 3) in some tier.
   Pretraining scales a signal. It does not create one.
2. **Inputs.** A 126-session window of daily per-stock features plus static slow fundamentals,
   normalised by date. Multi-horizon heads (5, 21, 63 days) on one encoder as regularisation.
3. **Objective.** Per-date rank or pairwise loss, with a differentiable portfolio term that
   charges the tier cost floor and a turnover penalty. Early-stop on validation rank IC, not on
   Sharpe. About 150 monthly cross-sections make a pure profit objective noisy.
4. **Size.** Under 5 million parameters, dropout, weight decay, at least five seeds. The panel
   has many stock-days but few independent periods.
5. **Controls.** Volatility-timed momentum and a time-shuffled placebo, following Nagel's
   critique, plus the L2 tree as the paired benchmark.
6. **Credible result.** Beats the L2 tree on rank IC by a paired block bootstrap, and meets
   every L2 credibility test below. Otherwise the GPU spend is not justified.

**What a credible L2 result looks like.** Net Sharpe of at least 1.2 to 1.5 (by window length)
with deflated Sharpe at least 0.9 at the full trial count; rank IC t above 3; positive in at
least 6 of 8 validation years and in the top 1,000 names alone; beats the accruals rule in a
paired test; survives 3x costs, the -100% terminal return and the membership mask; PBO below
0.3.

**Probability estimate.** About 7% (plausible range 3% to 12%) that L2 yields a candidate at
the deflated-Sharpe gate of 0.9; about 3% for L5. This is a judgement, not a calculation. For:
the panel adds the small, delisted names where published edges live, and a combination of slow
fundamentals signals could lift the best single-rule Sharpe of 1.03. Against: the gate needs
1.2 to 1.5 net and long-only, the measured S&P 500 IC is 0.006, the strongest reported results
depend on shorts and microcaps, effects decay after publication, the history is one regime, and
every added trial raises the bar. The more likely good outcome is a second below-gate sleeve
for the probation tier, not a gate pass.

## Reading list (15 most important)

1. Gu, Kelly and Xiu, Empirical Asset Pricing via Machine Learning, RFS 2020. [PDF](https://dachxiu.chicagobooth.edu/download/ML.pdf)
2. Avramov, Cheng and Metzker, Machine Learning vs. Economic Restrictions, Management Science 2023. [SSRN](https://ssrn.com/abstract=3450322)
3. Chen, Pelger and Zhu, Deep Learning in Asset Pricing. [arXiv](https://arxiv.org/abs/1904.00745)
4. Kelly, Malamud and Zhou, The Virtue of Complexity in Return Prediction, JF 2024. [NBER](https://www.nber.org/papers/w30217)
5. Nagel, Seemingly Virtuous Complexity in Return Prediction. [NBER](https://www.nber.org/system/files/working_papers/w34104/w34104.pdf)
6. Jiang, Kelly and Xiu, (Re-)Imag(in)ing Price Trends, JF 2023. [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3756587)
7. Harvey, Liu and Zhu, ...and the Cross-Section of Expected Returns, RFS 2016. [NBER](https://www.nber.org/system/files/working_papers/w20592/w20592.pdf)
8. Bailey and Lopez de Prado, The Deflated Sharpe Ratio. [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551)
9. Bailey, Borwein, Lopez de Prado and Zhu, The Probability of Backtest Overfitting. [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253)
10. McLean and Pontiff, Does Academic Research Destroy Stock Return Predictability?, JF 2016. [PDF](https://gwern.net/doc/economics/2016-mclean.pdf)
11. Hou, Xue and Zhang, Replicating Anomalies, RFS 2020. [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3275496)
12. Green, Hand and Zhang, The Characteristics that Provide Independent Information, RFS 2017. [summary](https://kenaninstitute.unc.edu/publication/the-characteristics-that-provide-independent-information-about-average-u-s-monthly-stock-returns/)
13. Novy-Marx and Velikov, A Taxonomy of Anomalies and their Trading Costs, RFS 2016. [NBER](https://www.nber.org/papers/w20721)
14. Shumway and Warther, The Delisting Bias in CRSP's Nasdaq Data, JF 1999. [PDF](https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=10184&context=facpub)
15. Cohen, Malloy and Nguyen, Lazy Prices, JF 2020. [Wiley](https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12885)

Also used above, with links in the sections that cite them: Fischer and Krauss, Sirignano and Cont, Freyberger et al., Leippold et al., Frazzini et al., Boehmer et al., Rapach et al., Asquith et al., Dechow et al., Da et al., Chen and Zimmermann, Jensen et al., Lopez de Prado.
