# Project history

A running record of what this project set out to do, every experiment it ran, what
each one found, and how the goals and ideas changed as a result. Newest entries are
added at the end of each section. Detailed numbers live in the linked result pages.

## How the goals changed

| Date | Goal | Why it changed |
| --- | --- | --- |
| 2026-10-02 | Learn to trade one stock from historical simulations with a reinforcement-learning agent (PPO, neural network) on 5-second bars, prove it honestly on held-out data, then graduate through paper trading to a small real-money canary. | Starting point. |
| 2026-10-04 | Fix the data before training: the free 5-second data was too gappy to train on. | Readiness checks failed (see experiment 1). |
| 2026-10-07 | Be able to trade now: a bot that paper-trades any chosen stocks every day with per-stock budgets, using simple rule strategies until a model qualifies. Real money stays locked behind research qualification and 30 paper sessions. | The owner wanted a working trading bot, not only a research platform. |
| 2026-10-07 | Make the market-data and decision core fast: a C++20 engine bit-identical to the Python reference. | Speed matters for a trading bot, and C++ is the owner's strongest language. |
| 2026-10-08 | Find a strategy that is profitable after costs; allow positions to be held overnight. | Every same-day rule lost money to trading costs; the owner approved overnight holds. |
| 2026-10-08 | Profit is now the priority. Success is defined as beating simply holding the same stocks, after costs, on data the model never trained on. Next idea under design: train a neural network on a GPU (Kaggle), trying many strategies in parallel and combining them. | The owner wants the bot to make money, and a trained model has not yet had a fair chance on good data. |
| 2026-10-08 | Build an ML day trader: a daily model picks which stocks to trade, a minute model times entries and exits, flat by the close; prediction models first, reinforcement learning as a second track; many variants trained in parallel on a free Kaggle GPU and combined. Universe grows to 69 symbols (adds DELL, NBIS, LRCX, LITE, SNDK, PLTR, CRWV, ADI, AMAT, ANET, CMI, STX, TSM, WDC, SPCX and the VLUE, PDBC, SCHD, VOO ETFs). A news-reading research agent is deferred. ([design](specs/2026-10-08-ml-daytrader-design.md)) | The owner wants a bot that trades like a day trader and learns from data; the overfitting demonstration set the bar: beat holding on unseen data. |
| 2026-10-09 | Give the models information beyond prices: a news-reading research agent. Phase 1 matches pre-open headlines (Alpaca/Benzinga, 2016 onward) against fixed event patterns, with no language model, so no later knowledge leaks in; FinBERT sentiment may follow on a GPU. ([design](specs/2026-10-09-news-features-design.md)) | Price-only models found nothing; the owner chose news as the next information source and delegated decisions. |
| 2026-11-13 | Career track: build market-data engineering in C++ at $0, apart from the trading research: an ITCH 5.0 feed handler and full-depth order book checked against a Python reference on a real day. ([design](specs/2026-11-13-itch-order-book-design.md)) | No strategy has qualified in experiments 1-22; the 2026-11-12 list of next options got no answer, so the agent planned its own recommendation, a data-engineering project that does not depend on a trading edge, and the owner approved that plan. It does not touch the paper bots or any strategy. |

## Experiments

| # | Date | Idea | What was done | Result | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | 10-03 | Train the PPO agent on McDonald's (MCD) 5-second bars | Checked all 82 free IEX sessions before fitting | All 52 development days fail the 5-second continuity check (57,049 feed gaps) | Training blocked; free 5-second data unusable for MCD ([readiness](research-readiness-results.md)) |
| 2 | 10-07 | Maybe busier stocks have clean enough free data | Suitability sweep over liquid stocks | Only very liquid names (NVDA, INTC, NFLX) passed, and only on some days | Free 5-second data is marginal even for the busiest stocks ([suitability](free-data-suitability-results.md)) |
| 3 | 10-07 | How strong must a signal be to beat costs? | Compared typical price moves with round-trip costs at 5 s to 30 min | A predictor would need a correlation of 0.1-0.7 with future moves just to break even; realistic signals reach 0.02-0.05 | Short-horizon trading that crosses the spread is not plausibly profitable |
| 4 | 10-07 | EMA crossover (a classic day-trader rule) | Replayed full days through the paper bot with quote-level fills | June 5: NVDA -1.97%, AAPL -2.87%, MSFT -5.19%. Oct 7: NVDA -2.00%, AAPL -2.02% on flat days; about 4-5 bp lost per round trip | Rule churns and pays the spread ([replay](replay-results.md)) |
| 5 | 10-07 | Thin IEX books show fake prices | Added a maximum-spread guard for entries | MSFT June 5 loss cut from 5.19% to 2.22% | Kept as a default safety rule |
| 6 | 10-08 | Intraday momentum (first half hour predicts last half hour; published 2018) | Pre-registered; 46 stocks, 2 years of 1-minute bars | Development -4.42 bp per trade, holdout -7.50 bp after costs | Fails ([results](intraday-momentum-results.md)) |
| 7 | 10-08 | Hold overnight instead (most stock returns come overnight) | Pre-registered; 2 years, costs at the quoted spread | Holdout +9.09 bp per night before costs, +0.37 after | Fails: the effect is about the size of the cost ([results](multiday-results.md)) |
| 8 | 10-08 | Weekly reversal (last week's losers rebound) | Pre-registered; same data | Beat the universe by +0.84 bp/week (development) and +25 bp/week (holdout), but the uncertainty is about ±115 bp | Fails: one year cannot tell ([results](multiday-results.md)) |
| 9 | 10-08 | Overnight drift through auction orders (no spread) | Pre-registered; 2,201 nights of untouched 2016-2024 daily data | +5.88 bp per night before costs (clearly above zero, ETFs too); +1.43 after about 4 bp of assumed costs, not clearly above zero | Fails narrowly; real auction costs are the open question ([results](overnight-auction-results.md)) |
| 10 | 10-08 | Run the bot on the real paper account | Three intraday sessions, NVDA and AAPL | 185 round trips, about +$0.92; five bugs found and fixed the same day | Plumbing proven; paper fills look more generous than the project's simulator ([paper](paper-acceptance-results.md)) |
| 11 | 10-08 | Overnight drift, forward on paper | Started a daily paper run on 10 stocks x $500 | First entries filled; three auction orders expired (paper broker behavior), fixed to market-on-close | Running; collects a forward track record |
| 12 | 10-08 | "Train the neural network until it stops losing money" | Trained three 2-layer networks (256 units) to maximize profit after a generous 1 bp cost, using 20 lagged returns plus candle body and gap features; first on coin-flip prices with no pattern, then on real daily bars of 46 stocks (train 2016-2021, test 2022-2024) ([script](https://github.com/dpologdvinity/intraday-trading-engine/blob/master/scripts/overfitting_demo.py)) | Coin flips: training profit +5,218% (sum of per-period returns), fresh coin flips -50%. Real stocks: training +549% against +120% for holding; test years +5.4% (three combined: +9.6%) against +24.6% for holding | Training profit says nothing about the future: the network memorizes noise. Any model must be judged on untouched data against holding |
| 13 | 10-08 | ML day trader, first run on real data (data: 69 symbols, 67.0 million minute bars 2016-2026, 1.6 GB) | Built the ML pipeline (download, causal daily and minute features, fill simulator, LightGBM and networks, search, Kaggle packaging); smoke-ran 4 variants on 14 stocks, validation 2023-2024 | The daily return model found nothing (validation correlation -0.015, one tree), so it never cleared costs. Ranked without the cost gate: holding the top-3 return picks from the open made +15.0% (+3.2 bp per trade; with a one-tree model the picks mostly reflect how ties sort, not skill), range picks -19.9%, the CNN minute model -0.1% to -10.1%; holding the same 14 stocks made +81.4% | Plumbing works; no variant is close to holding. The full 84-variant search on all 68 stocks runs on a Kaggle GPU next ([design](specs/2026-10-08-ml-daytrader-design.md)) |
| 14 | 10-09 | ML day trader, full search | 84 variants (trees and networks for daily picks; CNN, GRU and transformer minute models; two horizons) trained on 2016-2022 on a Kaggle T4 GPU, scored on 2023-2024 against holding the same 68 symbols | Best +13.6% vs +97.2% for holding (about +4 bp per trade, -33.5% at 3x costs; deflated Sharpe 0.03); 36 variants never traded because the minute models never predicted a gain above cost; frequent minute trading lost | Fails validation; no variant frozen, the test years stay unseen ([results](ml-daytrader-results.md)) |
| 15 | 10-09 | Day-trade pre-open analyst upgrades | Training-years diagnostic (2016-2022): focused upgrade days moved +10.4 bp open to close (se 3.7, 3,360 days); rule pre-registered, then validated on 2023-2024 with the ML fill simulator | 1,532 trades, +4.7 bp net per trade, 95% interval -8.1 to +17.9 (dates resampled); -6.7 bp at 3x costs; five-slot portfolio +13.0% vs holding +97.2% | Fails; test years unused ([results](analyst-upgrade-results.md)) |
| 16 | 10-09 | ML day trader with news features | 16 variants: the daily models with nine pre-open news features from 335,339 headlines (2016-2026), held from the open or timed by the GRU; Kaggle T4; trials 85-100 | Best +47.8% (+9.9 bp per trade, Sharpe 0.97) vs +13.6% without news and +97.2% for holding (Sharpe 2.04); edge vs holding -5.3 bp/day (-17.0 to +6.2); -19.1% at 3x costs; deflated Sharpe 0.12 | First sign of learning beyond prices, but fails; no variant frozen ([results](ml-daytrader-results.md)) |
| 17 | 10-09 | FinBERT sentiment on the news | Scored 335,339 headlines with ProsusAI/finbert (2019) on a Kaggle GPU; added sentiment to the news features; 8 variants, trials 101-108 | Best +42.6% (+7.9 bp per trade, Sharpe 1.00) vs holding +97.2%; edge -6.3 bp/day (-16.7 to +3.9); a gated trees variant made +55.7 bp per trade on 112 trades and stayed positive at 3x costs | Fails; no gain over plain news; the 112-trade variant is a lead for fresh data, not a result ([results](ml-daytrader-results.md)) |
| 18 | 10-09 | Overnight drift forward run, first night; switch to news picks | Sold the seven overnight positions at the open; stopped the run; started `news-picks` on paper with the frozen experiment-16 variant (68 symbols x $1,000, top three a day) | One night: -$0.98 (-2.9 bp per trade); one night says nothing about an edge | The overnight test is stopped (its backtest already failed after costs); the news model gets a forward record on unseen days from 2026-10-12 ([paper](paper-acceptance-results.md)) |
| 19 | 10-25 | Hold for weeks or months, so costs matter less | Pre-registered two rules on daily bars of the 68 symbols: twelve-month momentum (top 10, monthly) and analyst-upgrade drift (hold 20 sessions); development 2016-2022, holdout 2023-2024 | Momentum beat the same symbols by +61 bp a month (development) and +75 bp (holdout, interval -100 to +277); analyst drift +24 and +52 bp per trade (holdout interval -28 to +140); both survive 3x costs | Both fail the pre-registered bar; first ideas that point the right way in both periods. Test years unused ([results](longer-horizons-results.md)) |
| 20 | 11-06 | Forward-test momentum on paper | Built a monthly momentum runner (top 10 of 68 by the pre-registered 12-1 rule, parity-tested against the backtest) on a second paper account, 68 x $1,400 | November choice: SNDK, LITE, MU, STX, DELL, WDC, INTC, AMD, AMAT, LRCX | Running; a forward record needs years of months to tell an edge from luck |
| 21 | 11-12 | Reinforcement learning, given a serious try | Pre-registered 16 PPO configurations on GPU-vectorized environments: intraday (5-minute decisions, flat nightly) and daily (2-20 session holds), three seeds each, about 26 Kaggle GPU hours | Daily track: all eight made money (best +51.9%, Sharpe 1.93, +43.1% at 3x costs) and beat random timing; intraday at best +4.5%; holding +97.2% (Sharpe 2.04); best edge -5.6 bp/day (-13.6 to +2.4), deflated Sharpe 0.54, PBO 0.23 | Fails; the closest any strategy has come. Test years unused ([results](ml-daytrader-results.md)) |
| 22 | 11-12 | Post-earnings drift, held five sessions | Pre-registered two rules on the 60 stocks, with announcement times from free SEC EDGAR 8-K Item 2.02 filings (2,072 events) and consensus beats from 1,682 matched Benzinga EPS headlines; amended before any evaluation after a code review; development 2016-2022, holdout 2023-2024 | Consensus beats: -19 bp per trade (development), -0.3 bp (holdout); announcement-return proxy: +15 and +44 bp (holdout interval -18 to +104), survives 3x costs; misses fell 109 bp in development (not tradable long-only) | Both fail; beats show no drift, as the prior (Martineau 2022) predicted; the proxy points the right way like experiment 19. Test years unused ([results](earnings-drift-results.md)) |
| 23 | 11-13 | ITCH order book on a real day (an engineering exercise, not a strategy) | Built a C++20 ITCH 5.0 parser, full-depth order book and feed handler, a Python reference with pybind bindings, a pinned-core benchmark and a replay tool; replayed Nasdaq's free 2019-01-30 sample (368,366,634 messages) on one core of the shared WSL2 laptop; goals were set before measuring | Message count matches the published count; unknown refs, duplicate refs, overfills, malformed all 0; 37 full-book validations passed; C++ and Python books identical on the first 5M and 50M messages. Parse only 18.0-21.5 ns per message (goal 25: met); parse plus book 320.7-444.4 ns (goal 120: **not met**); both are medians of three runs, one range over two bench runs; peak RSS 173,616 kB (goal 1 GiB: met). Large run-to-run variance; some major page faults inside timed spans | Reported as measured; profiling where the book time goes is the next opportunity, not done ([results](performance-results.md#nasdaq-itch-50-order-book-november-13-2026)) |

Related evidence from the owner's other project, candlebench: 20 classic candlestick
patterns on 50 stocks (about 80,000 trades) showed no edge over random entry, even
before costs.

## What has been learned

- Trading costs decide everything at short horizons. Every same-day rule tested lost
  roughly its round-trip cost.
- The overnight effect is the one measurable edge so far, and it is about as large as
  the cost of trading it.
- Longer holds help but have not been enough. Rules that hold for days to months
  (experiments 19 and 22) point the right way after costs, but two holdout years are
  too few to tell their effects from luck.
- Simply holding the stocks earned more than any strategy tested, because it pays no
  trading costs. Any strategy must beat that, on data it never saw.
- Live paper trading finds bugs that tests miss: in the first session, an opening
  burst, cent rounding, REST latency and auction-order handling.

## 2026-12-07: paper bots down for weeks (news-picks and momentum)

**Problem.** The forward records showed "bot not running" for every market day from
2026-11-24 to 2026-12-04, and `momentum` had never completed a session. Three causes:

1. **`.venv` was missing from the checkout.** The cron watchdog and `@reboot` entries
   ran `.venv/bin/python` and failed with `nice: '.venv/bin/python': No such file or
   directory`, so nothing restarted. Fix: `uv venv --python 3.12 .venv`, then
   `uv pip install --index-strategy unsafe-best-match -r requirements-train.txt` (the
   PyTorch CPU index lacks some pinned versions, so the default strategy fails) and
   `uv pip install --no-deps -e .`.
2. **news-picks stopped on `broker cash mismatch` (2026-11-18) and re-stopped on every
   restart.** Alpaca booked three fee rows for 11-16 and 11-17 (-0.01, -0.01, -0.07,
   sum -0.09) while cash fell -0.08, because the broker rounds each row. With no fills
   since the last cash anchor the tolerance was zero, so `_book_income` rejected the
   fees. Fix: `PortfolioBroker._book_income` allows one cent of rounding per fee row
   (regression test `test_fee_rows_that_round_differently_from_the_cash_change_are_still_booked`).
3. **momentum stops on `broker inventory mismatch: SNDK` (open).** Its ledger holds 1.55
   SNDK while the second paper account holds 12.38 (and nine other stocks). The ledger
   and the broker have diverged; this is not rounding. The run stays down until the
   owner decides: liquidate the second account and start `momentum` fresh (loses its
   state), or reconstruct the ledger from broker fills.

**Result.** news-picks restarted on the fixed code. Momentum has no completed session.
**Lesson.** The watchdog only checks that the process exists; it cannot tell a missing
interpreter or a latched stop from a healthy run. A check on the run's last-heartbeat
or the `.out` tail would catch both.

## 2026-12-21: momentum "zero fills" and the SNDK restart loop

**Problem.** The momentum forward record showed picks on 2026-12-09 and nothing after,
which read as zero fills. **Idea.** Find out whether entries fail. **Method.** Read the
journals, `.state/trade/momentum` and the watchdog log without touching the live bot.
**Result.**

1. **Entries worked; the report did not show them.** Ten entry orders (all allowed) were
   placed on 12-09 and filled (MU on the next day, its first limit was passed). The
   ledger holds all ten and the equity rows mark them. `scripts/paper_report.py` listed
   only completed round trips, and a hold-the-month book has none. It now prints an
   "Open positions" table (entry date, sessions in position, quantity, entry, last,
   unrealised percent first, then dollars), and the session table marks days with buys
   as `open`.
2. **The November book died of an unhandled stock split.** SNDK split while the run held
   1.547708 shares (bought 11-06 at 869.47). The broker then showed 12.38, eight times
   the ledger, and `PortfolioBroker.reconcile` compared quantities exactly, so the run
   stopped on 12-01 (`reconcile retry: broker inventory mismatch: SNDK`) and each of
   about 250 watchdog restarts to 12-08 failed on the same line. The `must be flat`
   and `budgets exceed` errors that follow in `tmp/momentum.out` came from 12-08, after
   the old state was set aside and the account was being liquidated: the fresh-start
   checks working as designed (a fresh run needs a flat account and enough settled cash).
3. **Fix.** `PortfolioBroker` now books a split instead of stopping, but only when the
   broker quantity is an exact ratio of whole numbers up to 100 of the ledger quantity,
   the broker has posted a new `SPLIT` activity for the stock (activities already in the
   account when the run started do not count) and no order is in flight. The ledger
   quantity and entry price scale, cost basis and equity do not change, and the split is
   saved with its activity id. Any other quantity disagreement still stops the run.

**Decision.** Splits are handled; other corporate actions stay manual. **Limitation.**
The `SPLIT` activity layout was not seen on a real paper account, so the check relies
only on its symbol and id; if Alpaca reports splits differently the run still stops
for review, as before. The bot restarted at 05:13 ET on 12-21 is healthy (one process,
state saved), but it runs the code before this fix until it is restarted.

## 2026-12-21: idea harness + ledger created; first row

**Idea.** Make every new daily-bar idea cheap to test and impossible to forget, so
multiple-testing corrections stay honest. **Method.** `scripts/try_idea.py` runs a
registered signal through `hft.ideas` (shared half-spread plus 1 bp slippage costs,
entry-day block bootstrap, deflated Sharpe) and with `--record` appends a row to
`docs/research/idea-ledger.md`; trials are 124 prior variants plus ledger rows plus one.
The test split is refused. **First row.** 12-1 momentum, top 10 of 68, 21-session hold,
development years: the mean 21-session hold return of the names entered each day was
+189.4 bp after costs (98.75% interval +30.9 to +352.3), +174.7 bp at 3x costs and
+40.8 bp over the equal-weight benchmark, with a deflated Sharpe of 0.36 at 125 trials,
so the interval gate passes but the deflated Sharpe is weak. Costs use split-adjusted
prices, so the half-cent floor overstates them for names that later split (NVDA early
in 2016 pays over 60 bp per side instead of about 1.6 bp); the bias is pessimistic.
**Decision.** Development evidence only. The same rule's 2023-2024 holdout was already
observed in experiment 19, so a holdout run of it is not a fresh test.

## 2026-12-21: drawdown recovery study and derived multi-day guard limit

**Idea.** Derive the multi-day drawdown stop from data: how far below its peak can a
curve fall before regaining the peak within 60 sessions becomes less likely than not.
**Method.** [Pre-registered](specs/2026-12-21-recovery-study-preregistration.md) before
the first run. `scripts/recovery_study.py` builds three no-cost open-to-open equity
curves on the development years (equal-weight universe, 12-1 momentum top 10 rebalanced
every 21 sessions, and the five lowest half-spread names as a proxy for the fallback
basket), counts drawdown episodes per depth from 2% to 20% and how many regained the
peak within 20, 60 and 120 sessions. **Result.** Derived limits: equal-weight universe
10%, momentum top 10 8%, fallback proxy 16% (maximum drawdowns 34.5%, 33.8%, 36.8%).
Deep rows rest on 3 to 9 episodes. **Decision.** The limits are inputs for the
multi-day guard; the daily 2% halt and the intraday 5% latch are unchanged. Results in
[docs/recovery-study-results.md](recovery-study-results.md).

## 2026-12-21: portfolio backtest, development dry run

**Idea.** Blend a monthly momentum sleeve with a trend-filtered, lowest-spread fallback
basket through an evidence-based allocator, and test the combination before it goes near
paper money. **Method.** `scripts/portfolio_backtest.py` runs the nested walk-forward
backtester (`hft/portfolio/backtest.py`) on 68 symbols, bars 2016-01-04 to 2022-12-30,
open-to-open with half-spread plus 1 bp slippage per side, at 1x and 3x costs (the 3x run
reprices the same decisions; transfers between sleeves are cost-free). Success rule: at
1x costs at least 20 positive calendar months over 2021-2022, a positive 2022 and a
deflated Sharpe above 0.5 (126 trials: 124 prior variants, the ledger row and the
sleeve), and the 3x-cost run must have a positive total return. The momentum sleeve
claims 67 bp gross per round trip: experiment 19's development-years +61 bp a month net
excess plus that study's mean round trip of 6 bp. **Result.** FAIL: the 1x criteria
fail; the 3x run is positive. Total return 2021-2022 +1.3%
at 1x and +1.1% at 3x, against +12.8% for holding the same symbols and +0.5% for the
fallback alone; 10 of 24 months positive; 2022 -21.7%; maximum drawdown 25.0%; deflated
Sharpe 0.01. The 2022 loss is mostly the fallback itself: it held its five names through
January to March and April before the 200-session trend filter turned to cash (fallback
-22.6% in 2022, momentum sleeve -3.9%). The allocator stayed on the 5% probation weight
for momentum. Costs use split-adjusted prices, so the half-cent floor is overstated for
names that later split, and the edge gate blocks NVDA from January 2016 to May 2017; the
bias is pessimistic and a repository-wide move to unadjusted cost prices is a follow-up.
**Decision.** Holdout run deferred to plan 2; it is spent once per frozen sleeve set and
the fallback rule is not tuned on this result. That holdout is not fresh for the
momentum sleeve: experiment 19 already evaluated the same rule on 2023-2024, so it is a
fresh test only of the fallback and the allocator. Results in
[docs/portfolio-backtest-results.md](portfolio-backtest-results.md). **Next.** Plan 3
must require a probability of backtest overfitting (PBO) estimate before paper funding,
because a missing PBO currently counts as a pass. It also adds shadow tracking
(defunded sleeves evaluated on paper prices without capital) before paper evidence
reaches the allocator: the defund rule reduces to a negative 40-session mean, and a
sleeve at weight 0 builds no paper record, so it could never recover.

## 2026-12-21: sleeve search, development results

**Idea.** Train cost-aware LightGBM models that trade the 68-name universe either intraday
(open to close) or overnight (close to next open) and beat holding the same names after
costs. **Method.** [Pre-registered](specs/2026-12-22-sleeve-search-preregistration.md)
before the run: 36 variants (horizon x margin multiple x names per day x LightGBM
parameters), yearly walk-forward refits validated on 2019-2022 with a 21-session embargo,
development years only. A variant passes with a mean daily difference to holding above 0, a
positive validation-year return at 3x costs in every fold and a deflated Sharpe above 0.5
(161 trials); a freeze also needs a probability of backtest overfitting (PBO) below 0.5.
**Result.** FAIL: no variant passed. All 36 trail holding (best intraday -2.28 bp/day,
best overnight -1.41 bp/day), none is positive at 3x in all four years, the best deflated
Sharpe is 0.08, and the PBO of the grid is 0.34. The best overnight variant earned +46.5%
in 2020 against +29.0% for holding but -1.3% in 2021 against +31.3%. The portfolio dry
run with that variant as a series sleeve also fails: +0.6% total return at 1x costs over
2021-2022 against +1.3% without it, 11 of 24 months positive, 2022 at -21.1%. A review
found that the first version booked each series value on the row of its own date, before
it was realised; the backtester now books it on the next row, and these are the corrected
numbers (the first version showed +0.7%). The
pre-registration described the 3x run as not re-choosing trades; the code does re-choose
them at the 3x margin, and the results doc records that deviation. **Decision.** No sleeve
is frozen; the one-time holdout script runs once, and only on a frozen set, so it has
nothing to run now. It now records its run in `.state/sleeve-holdout.json` before reading
any holdout bar. Results in [docs/sleeve-search-results.md](sleeve-search-results.md). **Next.** Any
further search needs its own pre-registration and counts the 36 new trials.


2026-12-21 (same day): the one-time sleeve holdout script (`scripts/sleeve_holdout.py`) is built and guarded; on the real artifacts it found the frozen set empty and spent nothing, so the 2023-2024 holdout is still unread for these sleeves. `run_grid` now also withholds a freeze when the grid PBO is 0.5 or higher, as registered.

## 2026-12-21: corrected-cost re-run (issue #21)

**Idea.** Every per-share cost (the half-cent spread floor and the $0.005 auction fee)
had been measured on split- and dividend-adjusted prices, which overstates it in basis
points for names that later split (NVDA in 2016: about $0.78 adjusted, about $32 traded).
**Method.** Unadjusted daily bars (`data/ml/1DayRaw`) give a per-session factor (raw
close over adjusted close); every cost site now uses the traded price, and the overnight
exit uses the next session's factor. The same 36-variant sleeve grid, folds, pass rule and
freeze rule were [pre-registered](specs/2026-12-22-corrected-costs-rerun-preregistration.md)
(commit 5a743b2, 198 trials) and rerun into a new output directory; the old results stay
as the record. **Result.** FAIL again. No variant passes: the best intraday variant is
-0.54 bp/day against holding (first run -2.28), the best overnight -2.22 bp/day (first
-1.41), none is positive at 3x in all four years, the best deflated Sharpe is 0.05, and
the PBO rose from 0.34 to 0.71, so a freeze would be blocked. The two old best variants
now rank 17th and 10th of 36. The momentum row moved from +189.4 to +190.3 bp per
21-session hold (deflated Sharpe 0.36 to 0.33, 162 trials). The portfolio dry run without
a series sleeve is unchanged at +1.3% (10 of 24 months, 2022 -21.7%); with the new best
variant as a series sleeve it is +1.4% (was +0.6% with the old best). No raw-factor
fallbacks were needed on any development session. **Decision.** Nothing is frozen and the
holdout stays unspent. The earlier ML search, RL search and analyst-upgrade results used
the adjusted-price floor and were not rerun. The pre-registration and plan file names
carry 2026-12-22; both were committed, and the run made, on 2026-12-21. Review follow-up
the same day: the minute bars (`1Min`, downloaded 2026-10-08, never re-adjusted) are not
on the refreshed `1Day` basis. The branch review found SNDK about 8x apart after its
2026-11-20 split; a development-years check (through 2022, so SNDK is not in it) found
PDBC 62% apart and 25 of 65 symbols over 0.5%, most of them dividend payers. The minute
pipelines now take the cost factor against the minute series itself and warn per symbol
on a mismatch.

## 2026-12-21: idea loop, first cycle (plan 4)

**Idea.** Let a budgeted loop try untried daily-bar specs from pre-registered parameter
spaces, so the search is wider than hand-picked ideas and every attempt still counts in the
deflated Sharpe ratio. **Method.** Five new signal families (dual_momentum, breakout,
low_vol, turn_of_month, regime) with declared spaces
([pre-registration](specs/2026-12-22-idea-loop-signals-preregistration.md)), a ledger-driven
proposer and `scripts/idea_loop.py`: 3 cycles, 12 proposals per cycle, 1200 s, seed 1, on
cores 0-3 and 6-9, development years 2016-2022 only. The agent steps are in the
`idea-loop` skill and the run rules in the [playbook](research/loop-playbook.md).
**Result.** 36 ideas ran and 19 passed the absolute rule, 2 of them only as market beta
(excess over equal-weight holding of 0 bp or less). The best row, momentum with lookback
126, skip 21, top 5 and a 21-session hold, earned +326.6 bp per trade (lower interval end
+135.9 bp, +313.5 bp at 3x costs, +167.2 bp excess) with a deflated Sharpe of 0.67 at about
214 trials. The top rows are near-duplicates (regime-wrapped variants sharing an inner
signal). **Decision.** Nothing meets the 0.9 funding bar and nothing is frozen; the holdout
is unspent. Passes are development-sample research results. The 36 loop rows and the report
carry the UTC date 2026-12-22 for a run made on the evening of 2026-12-21 New York time;
the ledger is append-only, so they stay. `earnings_drift` is deferred (the signal interface
has no filing dates). Results in [docs/idea-loop-results.md](idea-loop-results.md).
**Limitation.** The universe is today's 68 names, so results on it are likely inflated by
survivorship. **Review fixes.** Plain holding (`always`) with a 21-session hold passes the
same absolute rule (+165.0 bp per trade, lower end +44.0 bp, DSR 0.44 at 234 trials), so
reports now carry a holding reference that is not a trial. The search policy changed after
this cycle (c6e4333, e6024e7): seeds and the first report table rank by Sharpe ratio among
positive-excess rows, the random third draws a family first, and `--families` restricts a
run. The first cycle's rows came from the earlier policy.
**Next.** Pre-register and add one new family per session; stop after two cycles with no
pass that has positive excess.

## 2026-12-21: refreshed Kaggle package and bounded RL re-run under traded-price costs (plan 4)

**Idea.** The RL search of 2026-11-12 priced the half-cent tick floor on adjusted prices.
Re-train the best configurations with the floor at the traded price and see whether the
verdict changes. **Method.** Pre-registered first
([spec](specs/2026-12-22-rl-rerun-preregistration.md), commit 59cbf99): four
configurations (`B-conv-rich-dsr`, `B-conv-rich-log`, `B-gru-rich-dsr`, `A-conv-rich-dsr`),
3 seeds, unchanged pass rule, 238 trials, 9-hour cap. 2023 to 2024 is the already-spent RL
holdout, so this is a re-observation and not fresh evidence. The data package was rebuilt
from the complete `data/ml` (1.7 GB, fingerprint c16d22548496, with `1DayRaw` and the
re-downloaded `1Min`) and uploaded as new versions of the two private Kaggle datasets
(data version 4, code version 5). Packaging now leaves `.env`, `.state/`, `logs/` and
`tmp/` out of the data zip and its manifest. Kernel `kaitlynbassford/hft-rl-rawfloor` was
pushed on a T4 GPU at 2026-12-21 20:05 ET and was running 4 minutes later. **Result.**
Pending. The original per-configuration times predict about 6.7 hours, so collect after
about 03:00 ET on 2026-12-22 with `scripts/collect_kaggle.sh --trials 238 --expected 4
kaitlynbassford/hft-rl-rawfloor`. Issue #28 check: with `1Min` re-downloaded, the median
gap between minute and daily closes over 2016 to 2022 is at most 0.042% for every symbol
(PDBC 0.037%, COST 0.007%, PFE 0%), far below the 0.5% tolerance. **Decision.** Wait for
the kernel; any verdict is a cost-handling result, not grounds to spend the test years.

## 2026-12-22: multi-day drawdown guard for portfolio sleeves (portfolio runner, task 4)

**Idea.** The portfolio runner holds momentum and fallback sleeves for weeks, but its only
loss bounds were the account's 2% daily halt and the 5% peak-drawdown latch, which suits
runs that flatten daily and would permanently halt the account after an ordinary dip.
**Method.** Pre-registered first ([spec](specs/2026-12-22-multiday-guard-preregistration.md),
commit 51618e9): a per-sleeve guard on a return index of the last 60 session marks, halting
that sleeve's entries at 8% (momentum) or 10% (fallback) below the window peak and releasing
on a strict new high above the peak the halt began at (amended before any session: the first
draft released on a window high, which let a flat halt expire by ageing), with the limits from
the recovery study. The fallback gets 10%, not
the spread proxy's 16%, because its basket is closer to the diversified universe curve.
The account latch is off when every traded sleeve is multi-day; the 2% daily halt stays.
**Result.** Implemented in `hft/trading/multiday_guard.py` and the runner; synthetic tests
cover the limit, exits, release, restart and per-sleeve isolation. No performance claim:
no portfolio paper session has run. **Decision.** Keep the limits fixed until paper sessions
exist; revise only through a new pre-registration.

## 2026-12-22: portfolio paper runner built, shadow dry start (plan 5, task 6)

**Idea.** Run the plan-1 portfolio (fallback basket plus momentum sleeve, weekly allocator)
as a forward paper test, so that evidence accrues while the research tracks continue.
**Method.** Plan 5 ([plan](plans/2026-12-22-portfolio-paper-runner.md)) built the live bars,
config, runner, sleeve-keyed broker books, multi-day guard and report in tasks 1-5. Task 6 is an
off-hours `--shadow-only` start on 2026-12-21 at 22:45 ET (`timeout 120`, run
`portfolio-shadow-check`): 136 books started and finished, one allocator row (fallback 0.95,
momentum 0.05, probation), a saved state, and the account's open orders (0), total orders
(498) and positions (0) unchanged before and after. **Result.** The runner starts, writes its
files, sends nothing and stops on SIGTERM; bars and decisions were not exercised off hours.
No performance claim: no sleeve is funded, so the first weeks are fallback-heavy. **Decision.**
After the merge, run one full detached shadow session, then the owner decides on removing
`--shadow-only`, the account (recommendation: account 2 once the standalone momentum bot has
liquidated at its next monthly rebalance) and the cron lines
([operations](operations.md#portfolio-paper-run)).

## 2026-12-25: bounded RL re-run under traded-price costs, result

**Idea.** Does the best RL configuration change its verdict when the half-cent tick floor
is priced at the traded price? **Method.** The pre-registered
[re-run](specs/2026-12-22-rl-rerun-preregistration.md) (four configurations, 3 seeds, 238
trials) ran on Kaggle kernel `kaitlynbassford/hft-rl-rawfloor` 2026-12-21 to 2026-12-22 and
was collected today with `scripts/collect_kaggle.sh --trials 238 --expected 4`. 2023 to 2024
was already spent, so this is a re-observation. **Result.** All 4 finished. Best
`B-conv-rich-dsr`: +51.3%, Sharpe 1.90, maximum drawdown -9.1% against holding +97.2%,
Sharpe 2.04, -14.4%; deflated Sharpe 0.445 (238 trials), PBO 0.291; edge over holding
interval -13.6 to +2.2 bp a day; below the hold-every-session baseline (+53.5%). The earlier
adjusted-floor result was +51.9%, Sharpe 1.93. `A-conv-rich-dsr` still loses (-19.3%).
Details in [ML day trader results](ml-daytrader-results.md). **Decision.** Fails
the pass rule; the cost-floor change did not matter. Nothing frozen; test years unused.


## 2026-12-25: owner delegates the portfolio start decisions

**Idea.** The owner approved the plan-5 owner items wholesale ("approve everything, make all
the decisions"). **Decision.** The real portfolio paper run goes on paper account 1 and replaces
the news-picks bot (a failed ML variant that is flat overnight, so nothing has to be liquidated);
the standalone momentum bot stays on account 2 as independent forward evidence of the same
signal at a meaningful size. Sequence: the shadow-only run `portfolio-shadow` (started
2026-12-25 01:52 ET) runs its first session on Monday 2026-12-28; if it is clean, news-picks is
stopped after its 15:55 flat and the real run starts Tuesday 2026-12-29 before the open. The
top-up gap from the final review (#32) is built first as its own PR so the live runner resizes
held names the way the backtester does. The allocation will be fallback-heavy with momentum at
5% probation because no sleeve has met the funding bar.

2026-12-25: the portfolio runner now tops up a held name below 75% of its target on resizing
sessions (symmetric to the 125% trim band), so restored weights no longer idle in cash (#32).

## 2026-12-25: minute-bar sequence sleeve pre-registered

**Idea.** Test GRU and CNN nets on 120-minute windows of one-minute bars, trained on the return
net of traded-price costs, walk-forward 2019 to 2022, 8 variants (16 fits). **Method.** Spec
`docs/specs/2026-12-25-minute-sequence-sleeve-design.md`; code `hft/ml/seq_data.py` and
`hft/ml/seq_train.py`; Kaggle notebook `notebooks/kaggle_seq.ipynb`. **Result.** None yet;
pre-registered, kernel to be pushed. **Decision.** Results page `docs/minute-sequence-results.md`
is a skeleton until collection; nothing is frozen without PBO < 0.5 and a seed re-run.

## 2026-12-25: minute-bar sequence sleeve grid pushed to Kaggle

**Idea.** The pre-registered 8-variant minute-bar sequence grid (spec 2026-12-25, PR #36:
cost-inclusive target on traded prices, yearly walk-forward with a 21-session embargo, five-minute
decisions, two round trips per symbol-session). **Method.** Code dataset `hft-ml-code` v6
uploaded; kernel `kaitlynbassford/hft-seq-search` (T4, private datasets `hft-ml-data` v4 and
`hft-ml-code` v6) pushed at 11:18 ET with a 6 h cap; expected about 3.4 h. Collect with
`scripts/collect_kaggle.sh --summarizer hft.ml.seq_train --expected 8 kaitlynbassford/hft-seq-search
artifacts/seq-search`. **Result.** Pending. **Decision.** Nothing is frozen before the summary,
a PBO below 0.5 and a seed re-run; the disclosures in docs/minute-sequence-results.md apply.

## 2026-12-25: minute-bar sequence grid result

**Idea.** GRU and CNN nets on the last 120 one-minute bars predict the return of holding for 15 or
60 minutes net of the round-trip cost; enter when the prediction is at least k times the cost.
**Method.** Pre-registered 8-variant grid (docs/specs/2026-12-25-minute-sequence-sleeve-design.md),
walk-forward 2019 to 2022 on a Kaggle T4, 300 trials, PBO over 16 blocks. **Result.** All 8 fail.
Six variants made 0 to 62 trades in 1008 days. The best, seq-cnn-h60-k1.0 (ef874fe81d71), made 2798
trades, +2.17 bp/day versus holding, mean fold Sharpe 1.35, DSR 0.42 (< 0.5); only 2021 was positive at
3x (2019 and 2020 had 15 and 12 trades, 2022 was -17.5% at 3x). Its entries beat random-matched
entries (-50.5% and -47.7% total in 2021 and 2022) but not holding in 2019 and 2020 or at 3x costs. PBO 0.16 (low because most
variants are flat). Factor fallbacks 0; skipped entries 0 to 5 per variant. **Decision.** Fails the
rule; nothing frozen; no seed re-run; holdout and test years unopened. The intraday sequence branch
is closed under these costs unless a new idea is pre-registered. Details:
docs/minute-sequence-results.md.

## 2026-12-27: broad-universe momentum (S&P 500, 493 names)

**Idea.** The 68-name momentum lead is limited by a small cross-section; test the same family on
today's S&P 500 constituents. **Method.** Pre-registered 2026-12-26
(docs/specs/2026-12-26-broad-universe-momentum-preregistration.md): momentum and dual_momentum,
lookback 126/252, skip 21, top 10/25/50, hold 21, development years only, 5 bp default
half-spread; 12 ledger rows; CSCV PBO over the 12 variants with `scripts/idea_pbo.py` (the harness
result now carries `daily_net`). **Result.** All 12 pass the ledger rule with positive excess over
holding; best `momentum 126/21 top 10`: +339.9 bp/trade, excess +198.4 bp, Sharpe 1.30, DSR 0.64 at
301 trials. DSR falls with top-N (0.50, 0.39) and with lookback 252 (0.25 to 0.28). PBO 0.234.
`dual_momentum` equals `momentum` (its filter is per-name, not SPY, and almost never binds).
The 68-name spec had DSR 0.67, so breadth did not raise the deflated Sharpe. **Decision.** Fails
the allocator gate (DSR < 0.9); the "more breadth" lever is closed; the 68-name sleeve stays in
probation; nothing frozen; holdout not spent. Details: docs/broad-universe-momentum-results.md.

## 2026-12-27: research wave 2 on daily bars (CPU methods)

**Idea.** Three untested levers on momentum: a meta-labelling filter on entries (A), cross-sectional
LightGBM ranking instead of per-name regression (B), volatility-managed exposure (C); a
cross-sectional GPU net (D) is separate. **Method.** Pre-registered
(docs/specs/2026-12-27-research-wave-2-design.md), development years 2016-2022 on the 68-name and
493-name universes, hold 21, walk-forward 2019-2022, gross holding benchmark, 6 + 8 + 2 variants
at 318/326/328 trials, PBO over 16 blocks. **Result.** All fail. A: best DSR gain over the
unfiltered control +0.009 (ml tau 0.55), tau 0.65 loses 0.17 (ml) and 0.31 (broad), PBO 0.64.
B: excess over holding +6.5 to +47.7 bp/trade, Sharpe 0.57 to 0.91, DSR 0.04 to 0.13, every CI low
negative, lambdarank no better than L2, PBO 0.47. C: scaling to 10% and 15% vol gives 3.3 and 5.0
bp/day against 10.6 unscaled, Sharpe 0.74 and 0.76 against 0.89, excess -4.8 and -3.0 bp/day, PBO
0.05; the unscaled control's CI includes zero. **Decision.** The meta-labelling, ranking and
vol-managed levers are closed under these costs; nothing frozen or deployed; holdout and test
years unopened; method D waits for its Kaggle and Colab runs. Details:
docs/research-wave-2-results.md.

Update 2026-12-28 (method D). **Method.** Cross-sectional GRU plus set-attention net, ListMLE and
L2 twins, top 10/25, hold 21, 493 names; Kaggle T4 (width 64, seed 0) and Colab T4 (width 128,
seeds 1 and 2, via the `colab` CLI) on the code fixed in PR #45 after a first attempt failed
before training on a 21-vs-23 feature mismatch. **Result.** 12 of 12 fail at 340 trials: net
+110 to +155 bp/trade, excess over gross holding -4.7 to -49.5 bp, every CI includes zero, DSR 0.04
to 0.10, PBO 0.92; seeds agree and ListMLE has lower net and excess than L2 in all six pairs. **Decision.** All
four wave-2 methods are closed under these costs; nothing frozen; holdout and test unread.

## 2026-12-28: auction execution as a cost lever (closed before a paper test)

**Idea.** Costs bind every near miss, so execute at the opening/closing auctions (no spread) and
re-score the ledger's best rows under auction costs, with a 20-session paper test of
market-on-open/market-on-close fills. **Method.** Recon before pre-registering: Alpaca order
documentation, the October overnight run's journals, the existing overnight auction evaluation, and
a cost-sensitivity re-run of the two best ledger rows (`momentum 126/21 top5/top10 hold 21`) with the
half-spread set to zero (two extra evaluations, not ledgered as rows; the 1 bp slippage term and the
half-cent floor stayed). **Result.** (1) Overnight drift at auction prices was already tested and
fails (docs/overnight-auction-results.md: +1.43 bp/night, 95% CI -2.14 to +4.89). (2) Alpaca's
`opg`/`cls` orders are whole-share only with a "contact sales" footnote; the three on-close orders
placed in October 2026 never filled on paper, and every October fill was a continuous-session `day`
order (fills landed -34 to +33 bp from the daily bar prints). (3) Zero half-spread moves momentum
126/21 top5 from DSR 0.612 to 0.622 (net +326.4 to +329.2 bp/trade) and top10 from 0.582 to 0.596:
the median universe half-spread is 1.5 bp against a 21-session hold, so costs are not what caps the
deflated Sharpe. **Decision.** Lever closed on evidence; no spec, no paper test, no third paper
account. Next lever: new information (post-earnings-announcement drift from SEC EDGAR filings),
recon in progress.

## 2026-12-28: post-earnings drift on the broad universe

**Idea.** The October test of post-earnings drift covered 60 stocks and one five-session hold
(experiment 22). Test it on all 493 current S&P 500 names with holds of 5, 21 and 42 sessions,
using both the announcement return (rule A) and a surprise built from SEC filings (rule B).
**Method.** Pre-registered in `docs/specs/2026-12-28-earnings-drift-broad-preregistration.md`
before any return was read: 10 variants plus two controls, development years 2016-2022 only,
gross equal-weight holding as the benchmark, a 30-filing audit for the rule-B entry and a
reproduction of experiment 22 first. **Result.** The audit matched 29 of 30 filings and the
reproduction gave +14.6 bp per trade against +14.9. All 10 variants fail: DSR 0.02-0.06 at 350
trials, excess over holding -29.8 to +13.2 bp per trade (best: rule B at hold 21, +12.7 and +13.2),
every interval includes zero, PBO 0.45. Controls: no-surprise entry +1.3 bp, the 10-Q-entry twin
-11.9 bp. **Decision.** The earnings-drift lever is closed for long-only daily execution under
these costs; the miss side stays out of scope. Holdout and test years unread, nothing frozen
or deployed. Results: `docs/earnings-drift-broad-results.md`.

## 2026-12-28: fundamentals factors on the broad universe

**Idea.** Reported fundamentals were the one information source on disk that no ledger row had
used. Test gross profitability, return on assets, accruals and asset growth, alone and mixed with
126/21 momentum, on all 493 current S&P 500 names. **Method.** Pre-registered in
`docs/specs/2026-12-28-fundamentals-factors-preregistration.md` before any factor met a price:
annual 10-K facts from the companyfacts cache, top 25 by rank, hold 63 sessions, 10 variants plus
two controls, development years 2016-2022 only. A dated amendment before any run moved alias
resolution to per filing. **Result.** Two variants pass the ledger rule: accruals solo (+363.6 bp
excess per trade, interval +144.3 to +664.2, Sharpe 1.37, DSR 0.73, the highest in the ledger) and
accruals plus momentum (+313.5, DSR 0.63). The other eight fail with negative interval lows.
Neither passer reaches the 0.9 gate and PBO is 0.58. The momentum-only control earns +306.6 bp, so
most of accruals plus momentum is momentum. **Decision.** Pass below the gate: recorded, the
daily-bar fundamentals lever is closed, nothing frozen or deployed, holdout and test years unread.
Survivorship of 2026 constituents may flatter quality factors. A forward-evidence probation
sleeve for low accruals would be a separate owner decision. Results:
`docs/fundamentals-factors-results.md`.

## 2026-12-28: accruals probation sleeve (shadow pre-check)

**Idea.** The fundamentals result left low accruals as the best daily-bar factor in the
ledger (DSR 0.73, below the 0.9 gate). Run it as a forward-evidence probation sleeve.
**Method.** Spec `docs/specs/2026-12-28-accruals-sleeve-design.md`: a factor source reads
the companyfacts cache, the sleeve ranks at least 5 names and rebalances monthly to
approximate the hold-63 evidence (edge 121.2 bp per session, the +363.6 bp per 63-session
trade divided by 3). The runner gained `data_root`, `half_spread_default_bps` and
`symbols_file`, `--check-assets`, a 600-symbol cap and a weekly fundamentals refresh.
**Result.** Validation series 2016-02-02 to 2022-12-30, 1,742 sessions: mean +12.60 bp per
session (+12.48 at 3x costs), realised excess +110.8 bp per 21 sessions, PBO 0.576. The
allocator therefore gives it probation weight only, never funding from research.
**Decision.** The guard limit is 10% (amendment in the guard pre-registration). After the
merge a shadow run `portfolio-accruals` starts as a pre-check of the plumbing; its sessions
are not paper evidence. Promoting the sleeve to real paper orders is a separate owner
decision under a new run name.

## 2026-12-28: insider open-market purchases on the broad universe

**Idea.** Officer and director open-market purchases predict returns over the next one to three
months in the literature (Lakonishok and Lee 2001; Cohen, Malloy and Pomorski 2012), strongest
in small caps. It was the last free, event-dated information source left on daily bars.
**Method.** Spec `docs/specs/2026-12-28-insider-purchases-preregistration.md`, committed before
any event was joined to a price. SEC Insider Transactions bulk files 2013q1-2022q4, 6,088
qualifying purchase filings (4,698 in the 2016-2022 entry window) on the 493-name universe,
timed by EDGAR acceptance (0 missing). Eight variants: any purchase, opportunistic only, value
of at least $100,000, and clusters, at holds of 21 and 63 sessions. Any-Form-4 and sales
controls reported. 368 trials, PBO 0.34.
**Result.** All eight fail: every interval straddles zero. Best excess is any purchase at hold
63, +148.1 bp per trade (3,215 trades, Sharpe 0.75, DSR 0.11), and +1,230 bp of it is 2022 alone
(the other six years sum to -125 bp). Opportunistic hold 63 gives +47.0 (DSR 0.01); value
filters are negative. Controls: any Form 4 -6.5 bp, sales -6.8 bp.
**Decision.** The insider lever is closed for long-only daily execution under these costs.
Nothing frozen or deployed, holdout and test years unread. Results:
`docs/insider-purchases-results.md`.

## 2026-12-28: two-sleeve combination (momentum + low accruals)

**Idea.** Broad-universe momentum (DSR 0.64) and low accruals (DSR 0.73) each pass the ledger rule
but miss the 0.9 gate. Blending two sleeves with excess correlation rho scales Sharpe by about
sqrt(2/(1+rho)), so the blend might clear the gate. The spec's prior was DSR about 0.8, expected to fail.
**Method.** Spec `docs/specs/2026-12-28-two-sleeve-combination-preregistration.md`. One plan-1
backtest per cost multiple with both sleeves and the fallback; series 2017-02-02 to 2022-12-30
(1,489 sessions); equal and inverse-volatility blends of the full-notional sleeve series, not the
allocator's probation weights. 370 trials.
**Result.** Both blends pass the ledger rule (equal +6.20 bp/day excess, interval +0.27 to +12.40,
3x +5.96, Sharpe 0.88, DSR 0.21; inverse-vol +6.15, Sharpe 0.92, DSR 0.23). Excess correlation is
+0.437. The backtested sleeve Sharpes (0.72, 0.82) are far below the ledger's cohort-basis 1.30
and 1.37. PBO is not estimable from two variants (None, never funds).
**Decision.** No combined-funding proposal; the combination lever is closed. Nothing frozen or
deployed, holdout and test years unread. Results: `docs/two-sleeve-combination-results.md`.

## 2026-12-28: daily-tranche sleeves (entry-date diversification)

**Idea.** The monthly sleeves realise daily Sharpes (0.63 momentum, 0.86 accruals) far below the
harness's cohort figures (1.30, 1.37). Spreading each book over daily entry dates (tranches) might
recover part of the gap. The spec's prior: Sharpe 1.0 to 1.2, about 3x the risk, gate unlikely.
**Method.** Spec `docs/specs/2026-12-28-tranche-sleeves-preregistration.md`. Tranche timing r /
r+1 / r+hold+1; three variants (momentum hold 21, accruals hold 63, equal blend); aligned monthly
controls from a second simulate on the same bars; 1,614 sessions 2016-08-04 to 2022-12-30; 373 trials.
**Result.** All three pass the ledger rule, none clears the gate (pre-registered window unchanged).
On the aligned window (1,489 sessions from 2017-02-02; the monthly control's first fill): momentum
Sharpe 0.72 to 1.02 (+0.30, 3x +9.45 bp/day), accruals 0.82 to 1.01 (+0.19), equal blend 1.16. PBO not
estimable. Turnover 4.03% and 0.57% of sleeve capital per session.
**Post-hoc (reviewer, unregistered, development data only).** 2x2 of signal x structure: monthly 12-1
0.72, tranche 12-1 0.78, monthly 6-1 0.88, tranche 6-1 1.02: structure +0.06..+0.14, signal +0.16..+0.24.
**Decision (corrected).** The comparison confounded structure with signal; structure alone is below
the +0.2 bar, so the live momentum sleeve stays monthly, as does accruals. Owner item: align the live
12-1 sleeve to the ledger's 126/21 (needs a pre-registration) and re-test tranches with the signal fixed.
Nothing frozen, holdout and test unread. Results: `docs/tranche-sleeves-results.md`.

## 2026-12-29: real portfolio paper run started (account 1)

**Idea.** Move the multi-sleeve portfolio runner from shadow to real paper orders after one
clean shadow session, so the forward paper record (the only remaining route to funding a
sleeve) starts accumulating.

**Method.** The shadow run of 2026-12-28 was verified clean (bars refresh under the shared
lock, allocator row, picks and shadow rows for every name, no errors). The news-picks bot
was retired after its 15:55 flat so account 1 holds nothing else. Paper account 1 was flat
with no open orders and about $100k cash. The run `portfolio` started at 08:21 ET on
2026-12-29 with `configs/portfolio-paper.toml`: fallback sleeve (trend-filtered, lowest
spread) and the monthly momentum sleeve, $5,000 budget, allocator weights fallback 0.95 /
momentum 0.05 (probation: the momentum validation series has a positive mean but no PBO
below 0.5 and no paper record yet).

**Result.** Operational only; the paper record begins with this session. The momentum
sleeve's first decision falls on the next month start (2027-01-04). The shadow run
`portfolio-shadow` is retired; `portfolio-accruals` continues as a shadow pre-check.

**Decision.** Real paper orders are authorised on account 1 for this run only. Funding above
probation needs 20 paper sessions with a positive sum (allocator rule) or a research
candidate at DSR >= 0.9 and PBO < 0.5. The owner installs the cron watchdog and record
lines (owner steps file).

**Addendum (2026-12-29, 10:05 ET).** The owner asked for a wider universe the same morning.
PR #60 added a momentum validation series on the 493-name S&P list (development split,
1,489 sessions, mean +14.24 bp/day, no PBO, so probation weight) and
`configs/portfolio-broad.toml`. The 68-name run had already bought its ten probation
momentum names at 09:31 (about $247 in total); the runner has no liquidation command and
starts only on a flat account, so those ten paper positions were closed by hand at about
10:00 ET and the run `portfolio` was retired after one morning. The real run is now
`portfolio-broad` (started 10:03 ET, same allocator and limits, momentum picks from 493
names, fallback basket from the ML names with measured spreads); its first decisions fall
on 2026-12-30.

## 2026-12-31: idea sprint across untested families (A price/volume, B filing events, C long/short)

- Idea: owner asked to try everything still untested on free daily data. Pre-registered 26 trials
  in three families before any return (docs/specs/2026-12-31-idea-sprint-preregistration.md).
- Method: broad universe (493 names), development years 2016-2022, harness costs, 3x costs, DSR at
  the running ledger count, CSCV PBO per family; `--record` once per family.
- Family A (17): 16 fail; `illiquidity-top25-h63` passes the ledger rule (+298 bp excess, DSR 0.67
  at 407 trials, below the 0.9 gate). Review: survivorship (today's S&P members that were small in
  2016-2022) and ticker reuse (issue #63); with those names dropped and a flat 25 bp half-spread,
  +279 bp remains, so it counts as no evidence until re-tested on a point-in-time universe.
- Family B (5): all fail; EAP -11.3/-9.6, filing lag -18.5, Item 8.01 -25.5 (interval below zero),
  repurchase +4.9 on 293 trades (3,000-document cap reached on 2016-12-14, covers 2016 only). PBO 0.41.
- Family C (4, research only): three fail; `ls_accruals-25x25-h63` passes the absolute rule
  (+345.9 bp, interval +86.8 to +698.3) at Sharpe 0.85, DSR 0.22; borrow cost 0.
- Alongside: the momentum 126/21 alignment passed its own pre-registration (excess +9.23 vs +7.61
  bp/day); the live run moves to it at the next restructure.
- Decision: no candidate from 26 trials, ledger about 400 trials, free-daily-data long-only lever
  set exhausted. Remaining routes: forward paper record (momentum, accruals) and a point-in-time
  universe (#63). Nothing frozen; holdout and test unopened. Results: docs/idea-sprint-results.md.

## 2026-12-31: idea sprint 2 (net issuance, release similarity, value, point-in-time universe)

- Idea: keep testing the levers left on free daily data after sprint 1, and re-test the two ledger
  passes on a point-in-time S&P universe. Pre-registered before any return
  (docs/specs/2026-12-31-idea-sprint-2-preregistration.md).
- Method: broad universe, development years 2016-2022, harness costs, 3x costs, DSR at the running
  ledger count, PBO per family; `--record` once per family (D 404, E 403, F 403, H 405 trials).
- Family D net issuance (5): all fail, excess -19.4 to +32.7 bp/trade, PBO 0.32; 87 large share
  ratios with no split match were kept (41 extreme). Family F value ratios (4): all fail (book-to-market
  +129.4 bp, interval -216 to +514; free-cash-flow yield +92.0, DSR 0.29), PBO 0.04.
- Family E release similarity (4): all fail (excess -47.8 to -27.8 bp), PBO 0.006. Disclosure: the
  fetched 8-K primary document is the cover page, not the EX-99.1 release, so similarity measured
  boilerplate (median about 0.96). Closed as pre-registered; a fair test needs exhibit text under a
  new pre-registration.
- Family H point-in-time universe: momentum 126/21 masked +26.9 bp excess (interval -107 to +156, DSR
  0.07, fail) vs +198.4 unmasked; accruals masked +292.5 (interval +103 to +542, DSR 0.60, pass) vs
  +363.6 unmasked. Review decomposition: about half of the unmasked momentum picks were non-members
  on entry (+510 bp/pick vs +178 for members).
- Decision: no candidate. Broad-universe momentum ledger rows flagged survivorship-inflated; the live
  run reweights toward accruals at the 2027-01-05 restructure, momentum on probation. Next lever is
  extended history (family I, pending). Results: docs/idea-sprint-2-results.md.

## 2026-12-31: point-in-time ML ranker (family G)

- Idea: models failed before on price features and a survivor-biased universe; try point-in-time
  fundamentals and the point-in-time membership mask (docs/specs/2026-12-31-ml-ranker-pit-preregistration.md).
- Method: 32,308-row monthly panel (84 dates, 339-423 members per date, 14 features plus missing
  indicators), walk-forward 2018-2022, fixed hyperparameters; GBM on CPU, MLP on CPU (fallback).
- Result (5 trials, 415 in the summary, PBO 0.90): gbm-top10 +37.4 bp excess (interval -107 to +269),
  gbm-top25 +33.4, mlp-top10 -10.3, mlp-top25 -2.2, ensemble-top25 +3.6; all fail. Rank IC GBM +0.006,
  MLP -0.002, negative in 2022 for all.
- Controls: shuffled-target null -16.6 bp (interval -52 to -4); PIT holding -11.2; PIT accruals top 25
  hold 63 +342.6 (pass); PIT momentum -23.1. Top features by gain: vol_63, ret_21, low_max_21.
- Decision: the model lever is closed for this data tier; the signal that exists is simple (accruals)
  and already known. Nothing frozen, holdout and test unopened.
  Results: docs/ml-ranker-pit-results.md.

## 2026-12-31: extended history (family I): momentum on a 2001-2022 point-in-time panel

- Idea: seven development years in one bull-heavy cycle cannot separate a Sharpe-1.2 rule from the
  best of 400 trials, so extend the sample backwards with free, survivorship-reduced data and re-test
  the two ledger momentum rules under point-in-time membership. Pre-registered before any long-history
  return (docs/specs/2026-12-31-extended-history-preregistration.md).
- Method: Kaggle daily bars for 2000-2015 stitched to the SIP bars from 2016 with an overlap check (five
  names that fail keep SIP bars only); S&P 500 membership from yearly SPY holdings snapshots (2000-2015) and the
  Wikipedia-derived intervals (2016-2022); 22 yearly folds 2001-2022; harness costs, 3x costs, DSR at
  421 trials; `--record` once. Coverage recorded first: 44% of members with usable bars in 2000, 79% in 2015.
- Result: both trials fail. Momentum 126/21 top 10 hold 21 +54.7 bp excess (interval -21.0 to +137.9,
  Sharpe 0.64, DSR 0.50); top 25 hold 63 +40.4 bp (interval -98.1 to +170.8, DSR 0.35). The 2001-2015
  and 2016-2022 sub-period controls fail, and so does ranking among members only (DSR 0.44 and 0.45).
  Only the unmasked current-constituents control passes (top 10 +84.8 bp, DSR 0.91), which is the
  survivorship bias itself: its excess is +38.2 bp in 2001-2015 and +185.8 bp in 2016-2022.
- Disclosures: the Kaggle prices are dividend-adjusted (the pre-registration assumed price returns);
  ticker reuse by acquirers puts wrong-company bars into the member set (3.5% of masked top-10 and
  3.0% of masked top-25 picks in 2000-2015 on 11 named tickers, issue #82); pre-2016 traded prices are
  look-ahead adjusted; survivorship is reduced, not removed (Kaggle holds few names delisted before 2017).
- Decision: per the pre-registered rule, momentum is retired from the live paper run at the 2027-01-05
  restructure (accruals and the fallback sleeve only); the account-2 momentum bot continues as forward
  evidence only. Nothing frozen; holdout and test unopened. Results: docs/extended-history-results.md.
## 2026-12-31: survey of what makes money for a small-capital algorithmic trader

- Idea: the owner asked for research into quants, day trading, algorithmic and high-frequency
  trading and for "something that makes money", open to a new project in any market.
- Method: eight web-research agents gathered peer-reviewed and regulatory evidence (retail
  day-trading outcomes, HFT economics, the 2026 replacement of the pattern day trader rule,
  fourteen reachable strategy classes, small-quant earnings); their hand-backs were misrouted to the
  controller, which assembled the first draft; the coordinating agent then verified the
  load-bearing figures at primary sources and corrected the memo (docs/research/2026-12-31-small-capital-trading-survey.md).
- Result: persistent retail day-trading winners are about one percent; HFT profit comes from
  latency and queue position behind about $11,000-$24,000 a month per exchange connection; FINRA replaced
  the pattern day trader rule on 2026-06-04 (no $25,000 minimum), which removes the legal barrier
  to rapid small-account trading but none of the economics; prediction-market making is the one
  reachable class where takers demonstrably lose to makers (though the average maker also lost
  12% after fees in one study); the crypto cash-and-carry basis was near 3% in mid-2026, below
  Treasury bills;
  a 100% monthly target needs about 170% monthly volatility at a Sharpe of 2.
- Decision: keep the gates; add the cash-yield holding (certain), run families J and K, study
  Kalshi market making as a candidate new project, continue survivorship-free factor research and
  the committed ML program (docs/specs/2026-12-31-ml-program-2027.md); no target of doubling
  monthly or 10x in a year is adopted.

## 2026-12-31: index timing (family K): overnight, turn-of-month and pre-FOMC on SPY

- Idea: index-level calendar effects from the literature (overnight premium, turn-of-month,
  pre-FOMC drift) are long-only, trade one liquid ETF and have about 30 years of daily data
  with no survivorship problem. Pre-registered before any return in the family
  (docs/specs/2026-12-31-index-timing-preregistration.md, amended before the run).
- Method: five rules on SPY, 1993-02-01 to 2022-12-30 (Tiingo bars, 7,535 sessions), against
  buy-and-hold SPY after 0.5 bp or half a cent per order; 231 scheduled FOMC announcement days
  from the Fed's calendars; ledger rule, DSR at 426 trials, CSCV PBO; placebo windows, QQQ and
  intraday-only controls. Pre-run tightenings: a pass must also hold over 2002-2022 (pre-2001
  fractional quotes) and without the 154 carried opens (Tiingo open equal to the previous
  close; 18 of 19 checked 2016-2017 cases are vendor fills). Measured SPY half-spread
  2016-2022: 0.18 bp at 09:31 and 0.15 bp at 15:59 (SIP quotes).
- Result: all five fail. Excess per session: overnight-only -1.49 bp (interval -3.91 to
  +0.94), turn-of-month -2.05, pre-FOMC announcement day -3.49, pre-FOMC day before -3.90,
  overnight plus windows -0.11 (-2.14 to +1.93); every 3x excess negative, DSR 0.00, PBO 0.002.
  The effects are real in the returns (the windows beat 96.9%, 99.9% and 92.9% of placebo
  placements; the night carries 3.97 of SPY's 4.32 bp a session), but too small to pay for
  the cash days or the daily round trips. Overnight plus windows has a higher Sharpe (0.77
  against 0.58) whose difference interval includes zero.
- Decision: the timing lever is closed; no paper or leveraged-ETF study. The controller records
  the five ledger rows once. Results: docs/index-timing-results.md.


## 2026-12-31: low accruals on the extended, survivorship-reduced panel 2010-2022 (family J)

- Idea: low accruals was the one rule left standing under point-in-time membership (family H,
  2016-2022: +293 bp per trade, DSR 0.60). Extend its sample to 2010-2022 with prices and
  fundamentals that include companies that later left the index, without changing the rule
  (docs/specs/2026-12-31-accruals-extended-panel-preregistration.md, issue #80).
- Method: SEC Financial Statement Data Sets 2009q1-2022q4 (71,677 10-Ks) through the unchanged
  companyfacts fiscal-table rules; Tiingo 2010-2015 prices stitched to SIP 2016-2022 (611 names);
  SPY-snapshot membership 2010-2015 and Wikipedia intervals 2016-2022; identity per member year
  against Tiingo names and SEC registrants (89 member years excluded, 12 rename overrides); one CIK
  per symbol and year. FSDS agreed with companyfacts on 99.85% of 4,091 paired fiscal years. The
  coverage and consistency sections were committed before any return.
- Result: both trials fail. Hold 63: +182.1 bp excess, interval -7.2 to +409.9, Sharpe 0.88, DSR 0.56
  at 428 trials. Hold 21: +52.1 bp, -24.8 to +139.9, DSR 0.44. Controls: 2010-2015 +108.6 bp
  (interval includes zero); 2016-2022 +247.4 bp (interval includes zero, unlike family H); ranked
  among members only, hold 63 passes the ledger rule at DSR 0.73; unmasked current constituents
  reach DSR 0.94 (survivorship). The trial's whole-panel ranking keeps only 9 to 22 names a day.
  Momentum 126/21 on the same panel: +35.6 bp, in line with family I.
- Decision: per the pre-registration, a fail means the accruals edge is treated as a 2016-2022
  artefact and the live run falls back to the trend-filtered holding sleeve only. Whether to
  pre-register a members-only ranking re-test is the controller's call. Ledger rows are recorded
  once by the controller. Amendment 1 (post-hoc, 2027-01-01) ranked only names with a bar on the
  entry day: hold 63 passed below the gate (+183.8 bp, interval
  +42.2 to +358.7, DSR 0.75 at 430 trials) and
  hold 21 failed, so accruals stays the evidence-tier sleeve in portfolio-v2.
  Results: docs/accruals-extended-panel-results.md.

## 2027-01-01: forward-test power plan for the portfolio-v2 accruals sleeve

- Idea: before the 2027-01-05 start, quantify what the paper run can prove, using the audited
  third-party `forward-test-designer` skill (plan hash fb247f6c...554fe4 in artifacts).
- Method: the unit is one monthly outcome of the whole 25-name sleeve; effect size +81 bp a month
  (point-in-time adjusted backtest), spread 382 bp a month; seeded simulation of power, false
  alarms and pre-specified looks (docs/research/2027-01-01-portfolio-v2-forward-test-plan.md).
- Result: underpowered. 80% power to detect the backtested effect needs about 139 monthly
  outcomes (11.6 years), 551 at half the effect; over 30 sessions the excess is positive 60%, 55%
  and 50% of the time under the backtest, half and no effect; a five-year cap detects only +155 bp
  a month. The defund trigger fired in 95% of backtest first years, so much of the record would be
  shadow months.
- Decision: the 30-session paper graduation proves operational soundness, not edge; looks at 23,
  40 and 56 monthly outcomes with the plan's success and futility thresholds; an equal-weight
  comparator for live sessions must exist before the first look.

## 2027-01-02: quantitative-methods literature review for the L2 and L5 designs

- Idea: the owner asked for thorough research into quantitative finance on the methods side
  before the all-US machine-learning families (docs/research/2027-01-02-quant-methods-review.md).
- Method: web research of the cross-sectional ML literature (Gu, Kelly and Xiu and follow-ups),
  the fundamental law of active management, deep sequence models on prices, evaluation
  methodology, small-cap and delisting effects and free alternative data; figures seen only in
  summaries carry a dagger.
- Result: published ML gains come from equal-weighted long-short microcap-heavy portfolios over
  about 6,200 stocks and 30 years (the value-weighted long leg of the benchmark study has Sharpe
  0.81 before costs); price sequence models decay after publication; our panel has about a fifth
  of the benchmark's months; the fundamental law needs a rank IC of about 0.06 for 25 names
  monthly or 0.02-0.03 for 250 names weekly against our measured 0.006; DSR 0.9 at 430 trials
  needs a net Sharpe of about 1.2 over 13 years. Harness gaps: a 21-session embargo against
  63-day labels, DSR without skew and kurtosis terms, one out-of-sample path, no t > 3 gate on
  rank IC.
- Decision: L2 will be designed around a rank-IC gate by year and liquidity tier, two liquidity
  tiers reported separately, at most 40 slow rank-normalised features, ridge and shallow LightGBM,
  a 63-session purge and embargo and capped trials; the review's estimated probability of an L2
  candidate at the gate is about 7% (3-12%), recorded before the family runs.

## 2027-01-02: ML ranker on the extended panel (family L1)

- Idea: the owner asked for machine learning; L1 of the 2027 ML program tests whether a learned
  ranker beats the accruals rule on family J's survivorship-reduced S&P panel.
- Method: pre-registered (docs/specs/2027-01-02-ml-ranker-extended-panel-preregistration.md):
  LightGBM lambdarank (400 trees, depth 6, learning rate 0.03) and a 128-64 MLP on 14
  fundamental and price features, walk-forward by calendar year 2013-2022 (train from 2010,
  never refit inside a year), top 25 of the Amendment 1 tradable pool, daily entries, 3x costs,
  98.75% block bootstrap, DSR at 434 trials, CSCV PBO over 4 trials. Controls: the Amendment 1
  accruals rule on the same dates, a shuffled-target GBM, point-in-time holding. The MLP was
  trained on a Colab T4 GPU after the host was CPU-starved (disclosed).
- Result: all 4 trials fail. Best: ensemble h63 +142.5 bp excess per trade (interval -38.3 to
  +371.1, DSR 0.37) and GBM h63 +137.0 (-51.2 to +331.3, DSR 0.39); PBO 0.28. The accruals rule
  on the same dates earns +227.8 (interval +46.1 to +437.7). Pooled rank IC +0.016 to +0.027 for
  the models against +0.011 for the rule, but the shuffled-target GBM reaches +0.019.
- Decision: per the pre-registration, the model lever on this data tier stays closed; L2
  (all-US panel) uses the accruals rule, not a learner, as its baseline. Ledger rows are recorded
  once by the controller. Results: docs/ml-ranker-extended-panel-results.md.

## 2027-01-03: evaluation conventions v2 (harness, issue #103)

- Idea: close three gaps that the quantitative methods review found in the harness
  (docs/research/2027-01-02-quant-methods-review.md, section 4).
- Method: opt-in additions, no default changed. A full deflated Sharpe with skewness and
  kurtosis terms (`deflated_sharpe_full`, `dsr="full"` in the wave-2 summarizer and
  `score_series`). Session-based purge and embargo splits that refuse an embargo shorter than
  the label horizon (`hft.ml.folds`). A rank-IC gate with a year-block t-statistic above 3.0
  (`hft.ml.ic_gate`).
- Result: tooling only, no experiment run. With skew 0 and kurtosis 3 the full deflated Sharpe
  equals the old one, and the default splits of families G and L1 are unchanged (tested).
- Decision: families pre-registered from 2027-01-03 onward use conventions v2 (described in
  docs/research/loop-playbook.md). Recorded families keep their conventions.

## 2027-01-02: rankers on the all-US panel (family L2)

- Idea: L2 of the 2027 ML program. Test whether ridge or LightGBM rankers, or the accruals
  rule, beat holding inside two liquidity tiers of the survivorship-reduced all-US panel.
- Method: pre-registered (docs/specs/2027-01-02-l2-all-us-ranker-preregistration.md) with
  two controller amendments.
  - Amendment 1: the trial universe is causal (the pre-registered delisting-window exclusion
    read the future delisting date), and the series is a daily-marked monthly banded book.
  - Amendment 2: the tier-B floor is $1M, because tier B as pre-registered is empty before
    2020. The rulings arrived after a first run that had treated the look-ahead universes as
    trials; this is disclosed.
  - 22 rank-normalised fundamental and price features. Short interest was dropped (FINRA
    history starts on 2017-12-29).
  - Walk-forward 2015-2022 with a 63-session purge and embargo, and a rank-IC gate at t >= 3.
- Result: all 12 trials fail. The best ledger DSR is 0.04 at 446 trials, and the 8-model PBO
  is 0.78. The IC gate passes for LightGBM tier A h21 (t 3.43) and for three tier-B models
  (t up to 4.59). Their books fail: the best is LightGBM tier B h21 at +1.53 bp/day excess
  (interval -0.82 .. +3.97). Most of the IC spread sits in the bottom deciles. The
  gate-passing models' top decile earns +7 to +69 bp per hold before costs of 12-42 bp per
  round trip. The tier-B shuffled nulls earn as much as the tier-B models at hold 63.
  Accruals IC is negative in both tiers.
- Decision: the ranker lever fails on this panel as a long-only book. The L5 condition (an IC
  gate passed) is met, but the IC shape does not suit a long-only book, so the controller
  decides. No small-cap accruals sleeve follows. Results: docs/l2-all-us-ranker-results.md.

## 2027-01-02: closed-end fund discount reversion pre-registered (family M)

- Idea: the survey ranked long-only closed-end fund (CEF) discount reversion fifth. Tiingo
  serves fund NAVs as `X<ticker>X` series (26 of 33 spot-checked funds), which makes a
  2010-2022 discount series possible at no new cost while the subscription is active.
- Method: docs/specs/2027-01-02-cef-discount-preregistration.md (issue #108). Four trials
  (z-score entries at -2 and -1.5 with 63 and 126-session holds, a monthly widest-discount
  rank), t+1 close execution, 15/25 bp half-spreads plus the half-cent floor, equal-weight CEF
  basket as the excess benchmark, conventions v2 statistics. A NAV mapping audit is committed
  before any return.
- Status: run on 2027-01-02; all four trials fail (entry below).

## 2027-01-02: Kalshi maker-side replay pre-registered (family N)

- Idea: the survey's second shortlist item. Public Kalshi data (trades, settlements, 1-minute
  bid/ask candles from 2021-07) allows a maker-side replay; the papers report makers earning
  about +1% per trade gross while takers lose the same.
- Method: docs/specs/2027-01-02-kalshi-maker-preregistration.md (issue #110). Five trials
  (economics, financials, weather, pooled, pooled 70-90 cent band), frozen quoting policy, three
  fill models reported side by side, per-series maker fees from the official schedule, event
  clusters in the bootstrap, development 2021-07..2024-06 with validation and test windows
  untouched. Research only: no account, no orders. A forward public order-book recorder
  (issue #109) starts collecting the depth history that does not exist.
- Status (2027-01-02, replay done): all five trials FAIL under every fill model. Bids one cent
  below the last print, held to settlement, lost 3.7 to 6.1 cents per contract under the base
  model. The pooled trial lost 4.51 cents (98.75% event-cluster interval -5.84 to -3.17, 5,159
  events), and the trials lose before fees as well. The takers opposite those fills gained 2 to
  7 cents. A price-matched random control, added post hoc, loses about as much. DSR is 0.00 at
  451 trials; PBO is 0.15. Sports had one market in the window.
  - Data: 3,880,306 development-window trades, 54,973 eligible markets, 5,122 public requests.
    The validation and test windows were never downloaded.
  - Review fix: prints sharing a timestamp (one sweep) are now one instant, so a decision's own
    sweep cannot fill its bid. The first run's pooled -3.87 cents became -4.51.
  - Decision: the maker-replay lever is closed (docs/kalshi-maker-results.md). The forward
    order-book recorder is unaffected.

## 2027-01-02: closed-end fund discount reversion (family M)

- Idea: from the small-capital survey and the feasibility memo. Buy closed-end funds whose
  discount to NAV is unusually wide against their own 252-session history, long only, and
  test whether they beat an equal-weight basket of the same funds after costs.
- Method: pre-registered (docs/specs/2027-01-02-cef-discount-preregistration.md). Tiingo price
  and `X<ticker>X` NAV series for 516 listed funds, 2009-2022 only.
  - A NAV mapping audit ran before any return and kept 456 funds. 30 were excluded by identity
    decisions (NAVs on reused or colliding tickers), and 30 by the discount, spike and history
    rules.
  - Four trials: z <= -2 with 63 or 126 sessions, z <= -1.5 with 63, and a monthly top-10
    rank. Execution at the close of t+1, 15/25 bp half-spreads plus the half-cent floor,
    folds 2011-2022.
  - SIP spreads of 20 funds near the close had a median of 10 bp.
- Result: all four fail. The best interval is cef-z15-h63 at +60.4 bp/trade excess (interval
  -10.4 to +138.3). DSR is at most 0.01 at 450 trials and the PBO is 0.72. The gross edge is
  discount narrowing (+95 to +124 bp a trade) with weaker NAVs than the basket. It beats random
  entries and holds in 2022, but costs of about 34 bp per round trip leave too little.
  - Tiingo's NAV list has no series ending before 2017, so 2011-2016 is survivorship-biased.
    The excess is larger in 2017-2022, which is information, not a trial.
  - Tiingo's adjusted NAV ignores the 2020 MLP reverse splits. The NAV control was corrected
    before it was reported; the trials never read the adjusted NAV.
- Decision: the CEF discount lever is closed; no sleeve or shadow sleeve follows. Results:
  docs/cef-discount-results.md.
