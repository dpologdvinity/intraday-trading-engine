# Multi-horizon profit system: design

Status: approved by the owner on 2026-12-21. Written from a brainstorming
conversation with the owner; the owner's decisions are marked **owner**, the
author's defaults are marked **call**.

## Intent

The owner wants a trader, not a rule: a system that has learned from history what
quants and day traders do, buys and sells at the right times, and earns money on
the Alpaca paper account. It should trade within the day when that pays and hold
for days or weeks when that pays better, so the account earns whatever earns the
most after costs. It does not need to own every stock in the universe. It should
win on as many days as possible; losing days are allowed but must stay small.

Why now: every strategy tested in this repository since October 2026 (EMA
crossover, intraday momentum, overnight drift, the 84-variant ML day trader, the
news and FinBERT grids, 16 RL configurations, monthly momentum, analyst drift,
earnings drift) has lost to holding after costs, and the two live paper bots are
roughly flat (news-picks +$121.54 over 15 sessions, momentum 0 fills). The
consistent reason is that signal size at intraday horizons is below the spread
plus fees on free IEX data, while the longer-horizon leads are positive but
inside their confidence intervals. Nothing in the repo yet combines horizons,
sizes positions by expected edge over cost, or moves capital toward what is
working. That is what this design adds.

## Goals

1. Positive net *percentage* return after costs on the paper account, measured
   over every rolling 21-session month, with the share of winning days reported
   honestly. **owner**: the goal is growth in percent, not in dollars; dollar
   figures are secondary in every report.
   **owner**: absolute profit is the target; "beat holding every stock" is no
   longer the pass/fail bar (holding stays in every report as a reference).
2. Several strategy sleeves at different horizons (intraday, overnight,
   multi-day, multi-week) running at once in one paper account.
3. An allocator that funds sleeves by out-of-sample evidence and defunds any
   sleeve whose evidence turns negative.
4. Strategies trained on the 10-year, 69-stock history (67M minute bars, 335k
   headlines) on Kaggle and Google Colab Pro; **owner**: any ML method is in
   scope, as is deep research into what practitioners actually do.
5. Learning from paper trading at the allocator and cost-model level: paper
   results decide which sleeves get money and calibrate the fill simulator.
6. Per-trade explanations as a free byproduct (offline attribution written to the
   journal), never on the decision path. **owner**: explanations must not slow
   trading.

## Non-goals

- Real-money trading. The existing live gate (research qualification, 30-session
  paper graduation, $10 canary) is unchanged and out of scope here.
- Short selling, options, leverage, crypto, or non-US stocks.
- Replacing the C++ engine, the 5 s decision contract, or feature schema v3 for
  the existing streaming runner.
- Paid data or paid services. **owner**: $0 recurring cost until the system is
  profitable on paper.
- Holding the whole universe as a baseline. **owner**: it does not need to
  invest in every stock.

## Anti-goals (failure even if the code works)

- A system that reports profit by peeking at reserved test years, double-counting
  fees, or marking equity on fake IEX quote dips. Honest and slightly negative
  beats dishonest and positive.
- Churn: a sleeve that trades every day because it can, paying spread for no
  edge. Every order must clear a predicted-edge-over-cost threshold.
- Promising a profit every day. The owner was told plainly that no trader
  achieves this; the deliverable is a high win-day share with capped losses.
- Disturbing the two running paper bots or their forward records before the
  replacement is ready.

## Constraints

- Stocks only, long-only, fractional shares, local CPU at runtime (RSS < 8 GiB),
  free Alpaca IEX data and paper accounts. Training on Kaggle and Colab Pro GPUs.
- Reserved test sessions (`hft.training.reserved_final_sessions()`) are never read
  during development. The ML test split (2025 onward) is still unconsumed; it is
  spent once, at the end, through the registry (`.state/ml-final-test.json`).
- Existing invariants in AGENTS.md: causal features, quote-level fills with fees,
  latency and partials, Decimal accounting, all risk guards, separate evidence
  classes (synthetic / replay / dry-run / broker-paper / live).
- One bot per paper account (broker lock); the two existing accounts stay as they
  are until the portfolio runner is accepted, then one of them is reused.
- Pre-register every strategy test in `docs/specs/` before running it; record
  every experiment in `docs/project-history.md`.

## Current state the builder can rely on

- Scheduled runners (`hft/trading/overnight.py`, `news_picks.py`, `momentum.py`)
  trade up to 100 symbols by REST polling with MOC / fractional limit entries and
  open exits; `runner.py` is the 5 s streaming runner (30-symbol cap).
- `hft/ml/`: features, datasets (train 2016-2022, validation 2023-2024, test
  2025+), cost model (`fills.py`: half-spread with half-cent floor + 1 bp
  slippage; 3x stress in `train.py`), LightGBM/MLP daily and CNN/GRU/transformer
  minute models, PPO (`rl_env.py`, `rl_train.py`), evaluation with bootstrap CIs
  and deflated Sharpe, Kaggle packaging.
- Risk: `RiskConfig` and `AccountGuard` (daily loss 2% halts entries, 5% drawdown
  latches, 10 bp max entry spread, no leverage, exits never blocked).
- No allocator, ensemble or multi-sleeve code exists. Capital is static
  `SYMBOL=DOLLARS` budgets.
- Evidence leads (all positive at 3x costs but inside CI): monthly momentum
  +75 bp/month excess, analyst-upgrade drift +52 bp/trade over 20 sessions,
  FinBERT-gated trees +55.7 bp over 112 trades (+9.8% at 3x costs).
- Finding during this survey: the momentum bot has recorded picks on 2026-12-09
  but zero fills through 2026-12-18. That is a bug to fix in its own PR; it is
  noted here because the allocator will depend on that sleeve's live record.

## Design

### 1. Research phase (before any GPU hours)

Deliverable: `docs/research/2026-12-quant-practice-survey.md`, a survey of what
has held up in published quant research and small-account practice, with the
evidence quality, the horizon, the realistic cost at retail, and whether free IEX
data can support it. Candidate families to cover at minimum:

- cross-sectional momentum (12-1, intermediate), short-term reversal (1 week),
- overnight versus intraday return decomposition, auction-order execution,
- post-earnings-announcement drift and analyst revision drift,
- intraday seasonality (first/last 30 minutes), opening-range and VWAP reversion,
- volume, order-flow imbalance and quote-based signals (the repo has an ITCH
  book; IEX depth is thin, so this is likely out for intraday on free data),
- regime and volatility filters (trend filter, VIX proxy from the universe),
- position sizing and allocation in practice (volatility targeting, fractional
  Kelly, turnover-aware optimisation),
- what retail day traders do and why most lose (so the system does not copy it).

Each candidate ends in a pre-registration stub (rule, data split, costs, pass
criterion) or an explicit "rejected because". Only pre-registered candidates get
trained.

**owner**: volume of attempts is welcome. Trying 300 ideas and having 299 fail is
acceptable, no idea is too ridiculous to test, and an idea with an 80% chance of
failing is still worth a shot. The design therefore separates two bars:

- the bar to *try* an idea is low: a one-paragraph pre-registration and a run of
  the standard harness, cheap enough to do dozens per week on CPU for daily-bar
  ideas and a few per day on GPU for minute-bar models;
- the bar to *fund* an idea with paper capital is high (section 4), and it
  accounts for how many ideas were tried: deflated Sharpe and probability of
  backtest overfitting use the full count of attempts in the ledger, so 300
  tries do not manufacture a false winner.

Deliverable for this: `docs/research/idea-ledger.md`, one row per idea (date,
idea, source, pre-registration link, result, verdict), appended as each run
finishes, plus `scripts/try_idea.py`, a single entry point that evaluates a
rule or model spec on the development years with the shared cost model and
emits the standard statistics. Ideas can come from the literature, from
practitioner lore, from the owner, or from the agent.

### 2. Sleeves

A sleeve is a frozen strategy at one horizon with its own schedule, universe
filter, cost model and budget. New interface in `hft/portfolio/sleeve.py`:

- `horizon` (intraday / overnight / days / weeks), `schedule` (ET times at which
  it may act), `universe(session) -> symbols`,
- `targets(session_state) -> {symbol: target_dollars}` with a required
  `expected_edge_bps` per target; the runner rejects any entry whose edge is
  below `k * round_trip_cost_bps` (**call**: k = 2.0, tunable per sleeve),
- `explain(trade) -> dict` optional, run after the order is journaled.

Initial sleeve set (**call**, to be confirmed by the research phase):

| Sleeve | Horizon | Basis | Status |
| --- | --- | --- | --- |
| momentum-weeks | 1 month | top-N 12-1 momentum, monthly, volatility-sized | exists (`momentum.py`), lead |
| analyst-drift | 20 sessions | buy after upgrades, hold 20 sessions | lead, needs runner |
| overnight-auction | close to open | MOC entry / MOO exit, universe filtered by predicted overnight edge | exists (`overnight.py`), marginal |
| intraday-ml | minutes to hours | minute-bar model trained with a cost-aware objective, trades only when predicted edge > k x cost | new training |
| reversal-week | 1 week | short-term reversal within the universe | lead, pre-registered test exists |
| fallback | continuous | **call**: up to 5 large, liquid, tight-spread names chosen by a monthly rule; cash when the universe trend filter is negative | new, pre-registered like any sleeve |

Each sleeve ships with: pre-registration, validation result (2023-2024), 3x-cost
stress, deflated Sharpe, probability of backtest overfitting, and a walk-forward
curve. None reads 2025+.

### 3. Training pipeline

- Objective change: models predict net-of-cost return and are trained or
  selected on a utility that charges the modelled round-trip cost, so the
  "do nothing" action is the default. Classification-of-direction targets are
  out; they are what produced the churn in earlier grids.
- Walk-forward: yearly refits over 2016-2024 with an embargo; validation metric
  is the mean across folds, not the best fold.
- Methods in scope: gradient-boosted trees, sequence nets on minute bars,
  PPO/offline RL with a cost-charged reward, and simple rules; the research phase
  picks the first three to run. **call**: trees first (fast, explainable, the
  only family that was positive at 3x costs so far).
- Compute: one notebook that runs unchanged on Kaggle and Colab Pro
  (`notebooks/train.ipynb`, detecting the platform for paths), the data zips
  already produced by `hft.ml.package`, and a results format the existing
  `hft.ml.search` summariser reads. Searches are split across the two platforms
  by variant id.
- Final test and training cut-off (**call**, settles a reviewer question): the
  one-time final test on the reserved 2025+ sessions runs *before* the paper
  deployment (phase order below), with the frozen set the owner approves. Once
  it is spent and recorded, 2025-2026 become ordinary development data, every
  sleeve is refit through the latest session, and paper trading from then on is
  the forward test. Paper P&L feeding the allocator is forward evidence and does
  not consume any reserved data. Until the final test runs, no model that has
  seen 2025+ goes to paper.

### 4. Allocator

`hft/portfolio/allocator.py`. Inputs per sleeve: walk-forward validation stats,
rolling paper P&L (completed trades only, from the journal), and the sleeve's
turnover. Rules (**call**):

- A sleeve gets capital only when its validation lower confidence bound on net
  daily return is above zero *or* it has at least 20 paper sessions with positive
  net P&L; new sleeves start at a probation budget (5% of equity).
- Weights are proportional to a capped fractional Kelly estimate from the blended
  (validation + paper) record, with a per-sleeve ceiling of 40% and a floor of 0.
- A sleeve whose rolling 40-session paper net is negative and whose lower bound is
  below zero goes to 0 until it recovers; its model is not retrained on paper data.
- Whatever is unallocated goes to the fallback sleeve.
- Rebalance weekly; intraday sleeves receive their weight as a daily budget.
- Multiple testing (**call**, settles a reviewer question): the validation lower
  bound used for funding is the deflated one. Deflated Sharpe and PBO are
  computed with the trial count from the idea ledger *plus* the roughly 124
  variants already recorded in `docs/ml-daytrader-results.md`. Full funding needs
  deflated Sharpe probability >= 0.9 and PBO < 0.5; a sleeve with positive
  validation net but weaker statistics gets only the probation budget until its
  paper record (20+ sessions, positive net) qualifies it. Paper evidence is the
  intended route for ideas that the backtest cannot prove alone.
- Nested evaluation (**call**): when the allocator is evaluated on 2023-2024, it
  sees only earlier folds, so 2023 weights come from data up to 2022 and 2024
  weights from data up to 2023. 2022 (a bear year) is kept as a stress fold in
  every walk-forward curve so the result does not rest on a bull market alone.

The allocator writes its decision and inputs to `logs/trade/<run>/allocator.jsonl`
so every weight change is auditable.

### 5. Portfolio runner

`hft/portfolio/runner.py`, selected with `--strategy portfolio:<config.toml>`.
Hosts scheduled sleeves in one process and one paper account with per-sleeve
sub-ledgers (reusing `SymbolBook`), plus the fallback. The intraday-ml sleeve
runs inside the same process on the existing 5 s streaming path for at most 30
symbols chosen each morning by the sleeve. Risk: the existing `AccountGuard`
over the whole account plus per-sleeve daily budgets; all exits always allowed.
Hash-chained journals and `scripts/paper_report.py` keep working per sleeve, with
a portfolio summary added.

### 6. Learning from paper

- Allocator weights (section 4) are the primary learning signal from paper.
- Fill calibration: every paper fill is compared with the simulator's predicted
  fill for the same quote; the per-symbol bias feeds back into the cost model
  used in validation, so simulated and paper costs converge.
- Reconciliation and journal integrity rules are unchanged.

### 7. Explanations

For tree models, per-trade SHAP values; for nets, input-gradient attribution;
for rules, the triggering values. Computed after the order is journaled, in a
low-priority thread, written to `logs/trade/<run>/explain/<sleeve>.jsonl`, and
shown read-only in the dashboard trading panel.

### 8. Success criteria

Development (validation years 2023-2024, walk-forward, nested allocator):
portfolio net profit positive in at least 20 of 24 rolling 21-session months,
positive in the 2022 stress fold, positive at 3x costs, deflated Sharpe above
0.5. Reported alongside, never as a gate: holding the universe, and the
fallback sleeve run alone. An active sleeve that does not beat the fallback
alone over its own holding periods is not adding anything and is defunded,
which is how the design distinguishes edge from plain market exposure.
Drawdown limit: see the open owner question below.

Paper (first 30 sessions on the portfolio account): positive net P&L, win-day
share and monthly profit reported in `docs/portfolio-forward.md` by the existing
record script, no unresolved orders or mismatches. The live gate remains the
one in `docs/trading-spec.md`.

If the honest result is that no sleeve clears its bar, the system runs the
fallback only and the results doc says so.

## Phases

1. Research survey, idea ledger, `try_idea.py` harness, pre-registrations.
2. Sleeve interface, fallback sleeve, allocator with unit tests, portfolio runner
   on replay data; momentum fill bug fixed in its own PR.
3. Training notebook for Kaggle + Colab; cost-aware tree models for intraday-ml
   and overnight-auction; walk-forward evaluation; results doc. Idea-ledger runs
   continue throughout.
4. Sequence and RL variants if phase 3 shows the signal exists.
5. Owner approves the frozen sleeve set; final test on 2025+ runs once; results
   recorded; sleeves refit through the latest session.
6. Portfolio paper run on one existing account (replacing the bot there, forward
   records preserved), record script and dashboard panel. Live remains gated by
   the trading spec.

## Owner decisions on the reviewer questions (2026-12-21)

1. **Drawdown guard.** **owner**: determine the limit from data. Test scenarios
   to find how deep a drawdown has to be before recovering the money becomes
   too unlikely. Design consequence: phase 1 includes a pre-registered
   recovery study per horizon (for each drawdown depth and holding horizon, the
   historical probability and time of recovery to the prior peak, on 2016-2022
   development data). The multi-day guard limit is set where recovery
   probability falls below a threshold (**call**: 50% within 60 sessions) and
   recorded with its evidence. The 2% daily-loss halt and the existing 5% latch
   for intraday sleeves stay unchanged; the new limit applies only to the
   multi-day sleeves and is pre-registered as its own risk change.
2. **Capital.** **owner**: percentage gain is what matters, not the notional.
   Design consequence: the bot sizes against a configured budget (**call**
   $5,000, the top of the eventual real range) and every report leads with
   percent return. The budget matters only because per-order fee floors and
   fractional minimums are a bigger share of a small account; sizing small keeps
   those costs honest.

## Methods the owner explicitly wants tried

**owner**: reinforcement learning and recursive self-improvement are in scope,
along with any other algorithm. Design consequences:

- RL: the existing PPO tracks (`rl_env.py`, `rl_train.py`) are extended with
  cost-charged rewards, the portfolio (multi-sleeve) action space, and offline
  RL on the historical and paper journals. They run after the tree baselines in
  phase 3 so there is a cheap benchmark to beat.
- Recursive self-improvement, implemented as a closed research loop: an agent
  job reads the idea ledger and the latest results, proposes the next batch of
  pre-registered variants (new features, horizons, filters, sizing rules,
  hyperparameters, or combinations of surviving sleeves), runs them through
  `try_idea.py` or queues GPU notebooks, appends results to the ledger, and
  repeats. Guardrails: it never touches reserved data, never changes the cost
  model or pass criteria, every proposal is written down before it runs, and
  the funding gate (section 4) is outside the loop. Compute budget per cycle is
  bounded (Kaggle and Colab quotas, CPU hours), and the loop stops when the
  owner says or when a cycle produces no new idea above the probation bar.

## Historical open questions (resolved above)

1. **Drawdown guard.** The current account guard latches at 5% drawdown and halts
   entries after a 2% daily loss, and AGENTS.md says fraction-based limits stay
   unchanged. A long-only book held for weeks will see 5% drawdowns in a normal
   quarter, which would freeze the multi-week sleeves indefinitely. Options: keep
   5% (the allocator must then hold mostly cash and the fallback cannot be
   equity-heavy) or allow a separate, pre-registered guard for multi-day sleeves
   (for example 10% drawdown over a rolling 60 sessions, with the 2% daily halt
   unchanged). Pending owner decision.
2. **Capital the allocator sizes against.** The paper accounts hold about $100k
   of fake money, but the eventual real capital is $500-$5,000. Sizing against a
   configured budget (**call** default $5,000) keeps fee floors, fractional
   minimums and position counts realistic for real money; sizing against the
   whole paper account makes the dollar numbers bigger but not transferable.
   Pending owner decision.

## Left to the builder

- Module layout inside `hft/portfolio/`, config file schema, test fixtures.
- Exact Kelly cap, probation size, rebalance day, and k multiplier defaults
  (documented as calls in the results doc).
- Which account hosts the portfolio run and when to stop the bot there.
- Attribution library choice (SHAP is already a LightGBM dependency path;
  anything else needs a pin in `requirements-train.txt`).
- Dashboard presentation of sleeves and allocator weights.

## Risks stated plainly

- The most likely outcome, given eight failed experiments, is that only the
  multi-week and fallback sleeves earn money and the intraday sleeve stays at
  zero weight. The design is built so that outcome still yields a profitable
  account rather than a dead project.
- Free IEX quotes remain the weakest link for anything intraday; mitigations are
  the spread guard, staleness rejection and marking equity on the daily-bar
  close rather than the IEX mid for guard purposes (**call**, a semantics change
  to be pre-registered and tested in replay first).
- Paper fills on Alpaca are optimistic relative to live; the calibration loop
  reduces, not removes, this.
