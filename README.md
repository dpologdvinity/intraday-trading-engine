# Intraday Trading Engine

[![CI](https://github.com/dpologdvinity/intraday-trading-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/dpologdvinity/intraday-trading-engine/actions/workflows/ci.yml)

A local stock-trading system: a C++20 engine ingests market data and decides, Python
runs multi-stock paper trading on Alpaca, and every strategy (rules, PPO policies and
an ML day trader trained on a free Kaggle GPU) is judged on data it never saw,
against simply holding the same stocks after costs. It replays historical
quotes through a causal execution simulator; live decisions run every **5 seconds**
or on a daily schedule. This is research infrastructure, not colocated
submillisecond execution. Project site: <https://dpologdvinity.github.io/intraday-trading-engine/>.

**Python · C++20 / pybind11 · PyTorch / LightGBM / Stable-Baselines3 · ONNX Runtime · PyArrow / Parquet · Alpaca · React / Vite**

> **Status (October 2026):** the engine and paper trading are implemented, tested and
> running on an Alpaca paper account. Rule strategies (five of them pre-registered) and
> 108 ML day-trader variants, some with news features, were tested out of sample;
> none beat holding the same stocks after costs
> ([project history](docs/project-history.md)). The best news model now runs forward
> on paper to build a record on new days. Real money stays locked behind research
> qualification and 30 paper sessions.

![Local dashboard showing 82 real MCD sessions, 52 development sessions, 30 reserved final-test sessions, and training blocked by data quality.](docs/images/dashboard-overview.png)

The screenshot (October 7, 2026) shows the dashboard on the first real-data experiment,
82 MCD sessions blocked by feed gaps. The chart is development-session trade history,
not strategy returns; the $500 allocation is simulated.
[Demo walkthrough and more screenshots](docs/demo.md).

## Engineering highlights

- **One causal execution contract.** Training, replay and live dry runs share the same
  five-second bar publication, 17-feature observation, quote-level partial fills with
  modeled latency and costs, Decimal accounting and persistent risk limits. Fills need
  a genuine later quote; a bar close cannot invent liquidity.
- **Leakage-guarded evaluation.** Chronological expanding folds, multiple seeds and
  cost-matched controls (cash, intraday long, EMA crossover, 20 random policies,
  paired block bootstrap). Final-test dates are durably reserved before their prices
  can be opened, and regression tests fail if the loader's preflight or read stages touch a
  reserved partition.
- **C++ market-data and decision engine.** `hftcore` (C++20, pybind11, CMake,
  Catch2, CI) ports the causal 5-second bar aggregator and the market engine: decision
  history, feed-gap and warmup rules, the 10 market features and rule strategies.
  Parity tests require bit-identical output to the Python reference, down to CPython
  3.12's compensated float sum and no fused multiply-adds. Replaying a real 5.1M-quote
  NVDA session takes **1.3 s instead of 111.5 s (86×)** with identical bars; per-event
  latency is **71 ns p50** and tick-to-decision **12.7 µs p50** after replacing a
  string hash set with an allocation-free 128-bit identity set. A simdjson stream
  parser goes from raw Alpaca JSON to a decision in **~1 µs p50**. The paper bot and
  backtests use the C++ engine automatically; CI runs every test on it and the C++
  unit tests under AddressSanitizer/UBSan
  ([design](docs/specs/2026-10-07-paper-trading-runner-design.md), [engine](cpp/README.md)).
- **Nasdaq ITCH 5.0 order book.** A C++20 parser and full-depth limit order book
  rebuild a real trading day (2019-01-30, 368,366,634 messages) with zero unknown
  references, overfills or malformed messages, 37 full-book validations and a Python
  reference that matches the C++ book exactly on the first 50M messages. Measured on
  one pinned core of a shared WSL2 laptop: parsing alone takes **18.0-21.5 ns per
  message** (goal met), parse plus book **320.7-444.4 ns** (medians of three runs in
  each of two bench runs; goal of 120 ns **not met**;
  not yet profiled), peak RSS 0.17 GiB. The numbers vary a lot between runs.
  [Method, goals and caveats](docs/performance-results.md#nasdaq-itch-50-order-book-november-13-2026).
- **Measured performance work.** Profiling showed a memory-budget scan dominated
  session loading. Fixing it and loading an execution-only metadata view made a
  5.1M-quote session load **10× faster** with **63% less retained memory** and a
  **33% lower peak RSS** (single runs), with identical bars, gaps and decision
  eligibility; full trading rollouts were identical on a smaller session.
  [Results and method](docs/performance-results.md).
- **Honest data diagnostics.** Development-only inspection of 240,160 decisions across
  52 sessions found 57,049 feed gaps, blocking training before any fit.
  [Measured readiness results](docs/research-readiness-results.md).
- **Safe deployment path.** Hash-verified ONNX bundles with action-parity checks;
  inference never imports the training stack. Broker paper trading uses durable
  client order IDs, reconciliation and fail-closed risk latches; live trading needs
  explicit activation, graduation evidence and a $10 canary cap.
- **Read-only operator dashboard.** Loopback-only API with Host/Origin validation and
  a responsive React UI that shows stale and empty states truthfully.

## Architecture

![Architecture: checked market archives feed a shared causal engine and gated research pipeline; verified ONNX policies support replay and streaming; a read-only dashboard observes development history, reports, and journals.](docs/images/architecture.svg)

| Area | Modules |
| --- | --- |
| Data and provenance | `data.py`, `history.py`, `recording.py`, `calendar.py` |
| Causal feed and execution | `feed.py`, `execution.py`, `account.py`, `sizing.py`, `risk.py` |
| Learning and research | `features.py`, `env.py`, `training.py`, `research.py`, `metrics.py`, `evidence.py` |
| Deployment and runtime | `policy.py`, `runtime.py`, `paper.py`, `broker.py`, `state.py`, `logs.py` |
| Operator interface | `cli.py`, `dashboard.py`, `frontend/` |

[Module boundaries and data flow](docs/architecture.md).

## Quick start

Requires Python 3.12 and, for the dashboard, Node.js 22. No credentials or market
data are needed for the offline check.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt   # pinned CPU-only stack
python -m pip install --no-deps -e .
python -m hft smoke --output artifacts/my-smoke
```

The smoke command trains PPO on explicitly synthetic sessions, exports and verifies
an ONNX bundle, and replays it through the quote-level simulator. Its report is
labeled `research-only` and can never qualify a policy. Use a new output directory
for each run. For inference only, install `requirements-runtime.txt` instead; the
runtime imports neither Torch nor Stable-Baselines3.

### Verify

```bash
python -m pytest -q                      # 419 tests, synthetic fixtures only
ruff check hft tests benchmarks scripts && ruff format --check hft tests benchmarks scripts
npm --prefix frontend ci && npm --prefix frontend test && npm --prefix frontend run build
```

CI runs the same checks plus the smoke run on pushes to `master` and on pull requests.

### Dashboard

```bash
npm --prefix frontend ci
npm --prefix frontend run build
python -m hft dashboard
```

Open <http://127.0.0.1:8765>. The dashboard binds to loopback, is read-only, never
reads reserved final-test prices and has no order or activation controls. A fresh
clone shows empty states until local data and experiments exist.

## Paper trading on your chosen stocks

Trade any 1-30 stocks (up to 100 for the scheduled `overnight-drift` and `news-picks`
strategies, which poll prices instead of streaming them) on your Alpaca **paper**
account (simulated money), each with its own dollar budget, every trading day until
you stop it:

```bash
export ALPACA_API_KEY=... ALPACA_SECRET_KEY=...              # free market data
export ALPACA_PAPER_API_KEY=... ALPACA_PAPER_SECRET_KEY=...  # paper account
python -m hft trade --paper --symbols NVDA=200 AAPL=100 MSFT=100 --strategy ema-crossover
python -m hft trade --status                                  # per-stock position and profit
python -m hft trade --replay 2026-10-07 --symbols NVDA=100 AAPL=100   # rerun a past day
```

`--replay` downloads that day's IEX quotes once (read-only) and runs each stock through
the same engine, strategy, sizing and risk limits with simulated quote-level fills; it
shows what the bot would have done, not broker results.

`--strategy portfolio:<config>` (for example `configs/portfolio-paper.toml`) runs the
momentum, fallback and (shadow pre-check) accruals sleeves of the portfolio core on one paper account, each sleeve with
its own books and its own drawdown guard, sized every Monday by the evidence-based
allocator. `--shadow-only` runs everything except orders. Honest state: no sleeve has
passed the funding evidence, so the allocation starts fallback-heavy (95% fallback basket,
5% momentum probation) and the first weeks are a forward record, not a profit claim; only
a shadow dry start has been run so far ([operations](docs/operations.md#portfolio-paper-run)).

Bar strategies, `ema-crossover`, `hold-day` or `model:<bundle>` (a trained model,
for the stock it was trained on), decide on 5-second bars. The run waits for the
open, trades, goes flat before the close and repeats daily; Ctrl-C cancels orders,
sells holdings and reconciles. Each stock has its own ledger and order book on one
dedicated paper account; feed silence or a disconnect blocks new entries instead of
stopping the run, and daily loss (2%) and drawdown (5%) limits apply per stock and
across the account. New entries wait while the IEX bid-ask spread is wider than
10 bp (`--max-spread-bps`): thin IEX books post quotes far from the real market, so
prefer liquid names such as NVDA or AAPL (about 2 bp). Exits are never blocked by
spread.

`--strategy overnight-drift` holds overnight instead: it buys near the close and
sells at the next open. Whole shares go through the closing and opening auctions
(`cls` market-on-close and `opg` market-on-open orders, no spread); smaller budgets
use fractional limit orders just before the close and market orders before 09:28,
which Alpaca fills at the opening price.
Stopping it cancels open orders and keeps positions, which a restart sells at the
next open. Over 2016-2024 the overnight effect was clear before costs (+5.88 bp per
night) but a pre-registered test with about 4 bp of auction costs per round trip
did not clear zero ([results](docs/overnight-auction-results.md)), so the paper run
proves the order flow; it is not evidence of an edge.

`--strategy news-picks:<variant folder>` day-trades the picks of a frozen ML
day-trader variant: it refreshes bars and news before the open, picks at the open and
sells five minutes before the close. It runs the best news-aware variant forward on
paper, where every session is unseen data.

`--strategy momentum` holds the top 10 stocks by twelve-month momentum, rebalanced
monthly, the best-performing rule of the [longer-horizon tests](docs/longer-horizons-results.md).

Real money is refused until a strategy passes research and 30 paper sessions.

## ML day trader

A daily model picks which of 69 symbols to watch each day, and a minute model times
one long round trip in each, flat five minutes before the close. Trees (LightGBM) and
networks (1-D convolution, GRU, transformer) are trained as many variants and judged
against simply holding the same symbols on years they never saw
([design](docs/specs/2026-10-08-ml-daytrader-design.md)).

```bash
python -m hft.ml.download --timeframe 1Day      # free Alpaca SIP bars since 2016
python -m hft.ml.download --timeframe 1Min      # about 70 million minute bars
python -m hft.ml.search --limit 4 --symbols AAPL NVDA   # small CPU smoke run
python -m hft.ml.package                        # zips for a Kaggle GPU run
```

The full 84-variant search runs on a free Kaggle GPU with
[notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb). The first full search
(84 variants, 2023-2024 validation) found no variant close to holding the symbols:
the best made +13.6% against +97.2%. Nine pre-open news features from 335,339
headlines lifted the best variant to +47.8%, and FinBERT sentiment added nothing;
both still fail ([results](docs/ml-daytrader-results.md)).

## Research workflow

```bash
python -m hft download --symbol AAPL --start 2026-03-01 --end 2026-06-30 --output data/aapl
python -m hft experiment --dataset data/aapl/manifest.json --config config/research.toml --output artifacts/aapl/experiment.json
python -m hft data-quality --experiment artifacts/aapl/experiment.json --all-development
python -m hft train --experiment artifacts/aapl/experiment.json
python -m hft report --experiment artifacts/aapl/experiment.json
python -m hft replay --model artifacts/aapl/search/bundle --dataset data/aapl/manifest.json
```

Downloading uses free IEX data through your own Alpaca market-data credentials
(read-only endpoints). The [operations guide](docs/operations.md) covers data
acquisition and recording, experiment freezing, training budgets, diagnostics,
replay, dry runs, broker paper trading, graduation and live activation.

**Idea harness.** Daily-bar long-only ideas are tried on development years with the
shared cost model (each name's estimated half-spread, a half-cent floor and 1 bp
slippage per side, with every per-share cost measured on the traded, unadjusted price
rather than the split-adjusted one) and logged in [docs/research/idea-ledger.md](docs/research/idea-ledger.md),
so the deflated Sharpe ratio counts every attempt. The test years are refused.

```bash
.venv/bin/python scripts/try_idea.py --signal momentum --param lookback=252 --param skip=21 --param top=10 --hold 21 --record
```

**Idea loop.** `scripts/idea_loop.py` proposes untried daily-bar specs from
pre-registered parameter spaces (momentum, reversal, dual momentum, breakout, low
volatility, turn of month and a trend-filter wrapper), runs them on the development years
under the idea harness's costs, appends every result to the ledger and writes a report. The
first run tried 36 ideas and 19 passed the absolute rule, 2 only as market beta; the best
earned +326.6 bp per trade with a deflated Sharpe of 0.67 at about 214 trials, below the
0.9 funding bar, and the top rows are near-duplicates ([results](docs/idea-loop-results.md)).
Plain holding with a 21-session hold also passes the absolute rule, so reports carry a
holding reference. The universe is today's 68 names, so results on it are likely inflated
by survivorship. A pass is a research result, not funding. See the [playbook](docs/research/loop-playbook.md),
which also covers the GPU hand-off: `scripts/collect_kaggle.sh` collects the output of the
bounded Kaggle reinforcement-learning re-run under traded-price costs.

```bash
taskset -c 0-3,6-9 .venv/bin/python scripts/idea_loop.py --root data/ml --cycles 3 --proposals-per-cycle 12 --budget-seconds 1200 --seed 1
```

**Portfolio core.** `hft/portfolio/` blends scheduled daily-horizon sleeves (a momentum
sleeve and a trend-filtered, lowest-spread fallback basket) with an evidence-based
allocator: a sleeve with a positive validation mean but weak evidence gets a 5% probation
weight, funded sleeves get a fractional Kelly weight capped at 40%, and whatever is not
allocated goes to the fallback basket. A config may pin one sleeve's weight (at most the
cap) with a written reason as forward paper evidence; that is not research funding. While the
fallback's trend filter is off, a config may hold its idle capital in a Treasury bill ETF
(`cash_symbol`, SGOV in `configs/portfolio-v2.toml`), reported as "cash yield" and never as a
strategy result. A nested
walk-forward backtester replays the sleeves and the allocator on daily bars with the idea
harness's cost model.
The development dry run (2016-2022 bars, criteria over 2021-2022) fails: +1.3% total at
1x costs against +12.8% for holding, 10 of 24 months positive, 2022 at -21.7%
([results](docs/portfolio-backtest-results.md)). The holdout run is deferred. A live paper
runner for the same sleeves exists (`hft/trading/portfolio_runner.py`); no sleeve is funded
yet, so it starts fallback-heavy and begins with a shadow-only session.

```bash
.venv/bin/python scripts/portfolio_backtest.py --root data/ml --split development --out docs/portfolio-backtest-results.md
```

**Sleeve search.** Cost-aware LightGBM sleeves trade the universe intraday or overnight,
refit yearly and validated on 2019-2022 against holding the same names before costs. The
pre-registered 36-variant development search finds no passing variant: all trail holding
(best -0.54 bp/day intraday, -2.22 bp/day overnight), none is positive at 3x costs in
every year, and the grid's PBO is 0.71. Nothing is frozen, so the holdout is not run
([results](docs/sleeve-search-results.md)). The first run priced per-share costs on
split-adjusted prices (best -2.28 bp/day intraday, -1.41 bp/day overnight, PBO 0.34); the
re-run on traded prices reaches the same conclusion. `--series` adds a variant's
out-of-sample returns to the portfolio dry run as a sleeve; that diagnostic is written to
its own [results document](docs/portfolio-backtest-series-results.md) and also fails
(+1.4% total at 1x costs over 2021-2022).

A pre-registered grid of GRU and CNN nets on 120-minute bar windows (8 variants, Kaggle T4)
was run on 2026-12-25 and fails the pre-registered rule: six variants barely trade, the best CNN
(60-minute horizon) has a deflated Sharpe of 0.42 and a negative 3x fold, and nothing is frozen
([results page](docs/minute-sequence-results.md)).

```bash
.venv/bin/python scripts/sleeve_search.py --root data/ml --out artifacts/sleeves --threads 4
.venv/bin/python scripts/portfolio_backtest.py --series artifacts/sleeves/<variant>
```

## Documentation

- [Operations guide](docs/operations.md): commands and operating contracts.
- [Trading specification](docs/trading-spec.md): execution, risk, research and graduation contracts.
- [Architecture](docs/architecture.md) and [demo walkthrough](docs/demo.md).
- [Project history](docs/project-history.md): every experiment and how the goals changed.
- [How this project was built with Claude Code](docs/agent-workflow.md): division of labour, guardrails and verification.
- [Performance results](docs/performance-results.md), [replay results](docs/replay-results.md), [paper acceptance results](docs/paper-acceptance-results.md), [intraday momentum results](docs/intraday-momentum-results.md), [overnight and multi-day results](docs/multiday-results.md), [overnight auction results](docs/overnight-auction-results.md), [ML day-trader results](docs/ml-daytrader-results.md), [longer-horizon results](docs/longer-horizons-results.md), [post-earnings drift results](docs/earnings-drift-results.md), [broad-universe earnings drift results](docs/earnings-drift-broad-results.md), [fundamentals factors results](docs/fundamentals-factors-results.md), [insider purchases results](docs/insider-purchases-results.md), [two-sleeve combination results](docs/two-sleeve-combination-results.md), [tranche sleeves results](docs/tranche-sleeves-results.md), [idea sprint results](docs/idea-sprint-results.md), [extended-panel accruals results](docs/accruals-extended-panel-results.md), [idea sprint 2 results](docs/idea-sprint-2-results.md), [point-in-time ML ranker results](docs/ml-ranker-pit-results.md), [extended-panel ML ranker results](docs/ml-ranker-extended-panel-results.md), [all-US ranker results](docs/l2-all-us-ranker-results.md), [extended-history results](docs/extended-history-results.md), [index timing results](docs/index-timing-results.md), [Kalshi maker replay results](docs/kalshi-maker-results.md), [closed-end fund discount results](docs/cef-discount-results.md), [idea-loop results](docs/idea-loop-results.md), [broad-universe momentum results](docs/broad-universe-momentum-results.md), [research wave 2 results](docs/research-wave-2-results.md), [analyst-upgrade results](docs/analyst-upgrade-results.md), [development readiness results](docs/research-readiness-results.md)
  and [free-data suitability results](docs/free-data-suitability-results.md).
- [Research roadmap](docs/research-improvement-roadmap.md) and [dashboard design system](DESIGN.md).
- [Contributing](CONTRIBUTING.md) and [agent instructions](AGENTS.md): setup, checks, conventions,
  and the spec → plan → review workflow used with coding agents ([specs](docs/specs/), [plans](docs/plans/), [skills](.agents/skills/)).

## Limitations

- No strategy has qualified: none beat holding the same stocks after costs on unseen
  data. Passing engineering tests does not establish a trading edge.
- Free IEX data is one exchange's feed, not consolidated NBBO or a full order book.
  The ITCH order book is a separate engineering exercise on Nasdaq's free sample
  days: there is no live ITCH feed, no strategy uses it, and the samples are used
  locally only (Nasdaq publishes no license terms), never committed or published.
- Historical replay cannot prove live network latency. Paper fills are simulated by
  the broker and look more generous than the project's own fill simulator.
- The paper bot runs on a local computer: it pauses while the computer sleeps and
  must be restarted after a reboot.
- Stocks only, long-only fractional positions, no leverage or shorting.

## License

[MIT](LICENSE). The vendored agent skills in `.agents/skills/` are Apache-2.0
([notice](.agents/skills/README.md#attribution)).
