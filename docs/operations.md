# Operations guide

Commands and operating contracts for acquiring data, training, replay, dry runs,
broker paper trading and live activation. Start with the [README](https://github.com/dpologdvinity/intraday-trading-engine/blob/master/README.md)
for installation and the offline smoke check, and the
[trading specification](trading-spec.md) for the full execution and risk contracts.

## Get free stock data

Create an Alpaca paper account yourself and provide market-data credentials in
local environment variables. Keep keys out of Git and logs:

```bash
export ALPACA_API_KEY='your-market-data-key'
export ALPACA_SECRET_KEY='your-market-data-secret'
python -m hft data-probe --symbol AAPL --session 2026-09-28
python -m hft download --symbol AAPL --start 2026-03-01 --end 2026-09-30 --output data/aapl
python -m hft prepare --input data/aapl/manifest.json
```

These commands only read data/calendar endpoints. No paid feed fallback exists.
Free IEX is one exchange's feed; the software does not pretend it is consolidated
NBBO or a Level 2 order book. The probe distinguishes holidays, empty coverage
and denied historical access. Historical entitlement must be checked on your own
account. Downloads paginate, checkpoint checksummed session partitions and resume
by rerunning the same command. They preserve a 5GB disk reserve.

If past quote/trade data is unavailable, collect real events locally instead:

```bash
python -m hft record --symbol AAPL --output data/recordings/aapl --duration 23400
python -m hft prepare --input data/recordings/aapl
```

Start before the actual exchange opening and keep the computer awake. Recording
preserves arrival timestamps. Partial sessions remain labelled partial for
eligibility. A recording directory holds one stock. Missing history produces an
insufficient-data report, never invented historical quotes. Calendar records
handle holidays, DST and early closes.

## External data keys

Research data adapters read their keys from the environment (export them or keep them in the
git-ignored `.env`; never print or commit the values): `TIINGO_API_KEY` for
`scripts/tiingo_download.py` (end-of-day bars into `data/tiingo/`; `tickers`, `download`,
`coverage`) and `FRED_API_KEY` for `scripts/fred_download.py` (macro series into `data/fred/`).
Both adapters are acquisition only: they store the provider responses and a manifest with
row counts, date spans, checksums and fetch times, and compute no returns or statistics.

The survivorship-free all-US panel (`data/us-all/`, built by `scripts/us_all_download.py`; see
[us-all-panel.md](research/us-all-panel.md)) also reads `MASSIVE_API_KEY` (security types;
free tier, one request per 12 s) and `ALPHAVANTAGE_API_KEY` (listing snapshots; free tier,
25 requests a day, capped at 20 by a persistent ledger). Tiingo requests stay at or below two
per second, and the download resumes by running the same command again.

## Train and compare

```bash
python -m hft experiment --dataset data/aapl/manifest.json --config config/research.toml --output artifacts/aapl/experiment.json
python -m hft data-quality --experiment artifacts/aapl/experiment.json
python -m hft data-quality --experiment artifacts/aapl/experiment.json --all-development
python -m hft train --experiment artifacts/aapl/experiment.json
python -m hft train --experiment artifacts/aapl/experiment.json --resume
python -m hft report --experiment artifacts/aapl/experiment.json
```

Edit `config/research.toml` **before freezing an experiment**, including
`initial_cash` if your strategy allocation will differ from $500. The search
compares three PPO configurations, two seeds and three expanding validation
folds. It refits the selected configuration on development data and consumes the
reserved final test once. Real final-test dates are registered in `.state/` so
another output filename does not silently allow retuning on the same dates.
After a failed final test, obtain later unseen sessions for another final test.
Interrupted final evaluation may require fresh test dates; it fails conservatively.

The development-only data-quality check uses the shared simulation to count
warmup coverage and gaps. Training runs this check automatically before fitting.
Any event gap over the runtime's five-second limit blocks the experiment; fewer
than 61 completed bars or unverified data provenance also fail. The check stops
at the first unusable session and records the number checked in `diagnostics.json`.
Pass `--all-development` to inspect every development session despite ordinary
coverage/provenance failures. Complete coverage can still be insufficient data;
per-session reasons and eligible fractions explain the result. Integrity, loader
memory limits and training deadlines remain enforced. Neither mode fits a model,
reads reserved final-test prices or establishes paper eligibility. Both modes
atomically write `diagnostics.json` beside the frozen experiment after successful
traversal; exceptions preserve the previous report. A later default preflight can
replace a full report with a correctly labelled prefix.

Each session reports numeric and metadata bytes, metadata column sizes and retained
total using the loader's existing buffer accounting. Research loads the
execution metadata view (identities, arrival times, trade conditions/tape), so
these counts cover what is held in memory, not every archived column; raw JSON
remains in the Parquet archive. Diagnostics recorded before October 7, 2026
counted every column. These counts exclude Python
object overhead, simulation timeline indices and transient copies. Process peak
RSS is reported separately in bytes: it is the cumulative process lifetime high
water mark, not that session's allocation. Full inspection releases each session
before loading the next. Setup, preflight and fitting all count toward the cumulative
training time budget. Resuming a completed final report preserves it.

The current local MCD dataset has 82 real IEX sessions, with 52 development and
30 reserved final-test sessions. Full inspection of
`artifacts/mcd-v3/experiment.json` found gaps in all 52 development sessions:
2,054 eligible and 238,106 ineligible decisions (0.855% eligible), 57,049 gaps.
Diagnostic peak RSS was 295.16 MiB; no model was fitted or qualified. Training
remains blocked before fitting. See [measured results and next project](research-readiness-results.md)
for identities, memory details and limitations. Extra training cannot fix missing
market coverage.

Reports include cash, risk-matched intraday long, EMA 5/20, twenty random controls,
transaction costs, completed flat-to-flat trades, quote-level drawdown, stress
execution and a corrected paired block bootstrap. A separate full-stock return
is context rather than a risk-matched control. Failure to match actual random
execution frequency prevents eligibility. Too little history is an explicit
`insufficient-data` result. Passing engineering tests does not establish an edge.

The resulting `artifacts/aapl/search/bundle/` contains `model.onnx` and a hashed
manifest with the feature, execution, dataset and research contracts. Old single
ONNX files and the previous three-action schema are rejected.
Feature-v2 bundles and older frozen experiments are also incompatible with the
current feature-v3 and causal boundary-timer contract. Freeze a new experiment
and retrain; do not relabel an old model or delete final-test reservations.

## Replay and dry runs

```bash
python -m hft replay --model artifacts/aapl/search/bundle --dataset data/aapl/manifest.json
python -m hft dry-run --model artifacts/aapl/search/bundle --duration 3600
python -m hft status --logs logs --state .state
```

Replay and dry-run use the same long-only fractional sizing, ledger, features,
risk gateway and displayed-liquidity execution simulator as training. Fills need
a genuine eligible future quote after 75ms latency; they cannot use a bar close or
invent liquidity. Defaults allocate 10% of session-start strategy equity, reserve
fees, cap maintenance exposure at 15%, enforce daily loss at 1% and persistent
peak drawdown at 5%, and limit entries to five per minute. Repeated long signals
hold the existing quantity. The strategy can grow its allocation with earnings
within its frozen hard notional ceiling.

The last minute of the actual session is reserved for closing. Warmup requires
61 completed bars each session. Stale/future quotes, excessive volatility, sleep,
backlogs and unresolved orders prevent entries. A stop without a subsequent
executable local quote records remaining inventory; it cannot fabricate a fill.
Local account and risk state survives restart. Simulated outstanding orders are
cancelled on restart; broker orders are reconciled.

Replay publishes bars at causal five-second timer boundaries. Training and
runtime keep the same bounded 61-bar history and reset warmup on feed gaps.
Truncated training episodes use genuine subsequent quotes for bounded liquidation;
unresolved positions block reset rather than disappearing. Incomplete normal,
stress or primary-control rollouts cannot qualify. Historical data without arrival
timestamps still cannot establish actual network latency, and boundary-timer
replay idealizes the streaming loop's polling delay.

## Broker paper trading and graduation

Broker paper trading submits real requests to the **paper endpoint only**. Use a
dedicated account with no unrelated positions/orders, with strategy capital no
larger than verified non-borrowed cash:

```bash
export ALPACA_PAPER_API_KEY='your-paper-trading-key'
export ALPACA_PAPER_SECRET_KEY='your-paper-trading-secret'
python -m hft broker-paper --model artifacts/aapl/search/bundle --capital 500
python -m hft graduate --model artifacts/aapl/search/bundle --logs logs/broker-paper --output artifacts/aapl/graduation.json
```

Keep market-data credentials configured too; paper credentials are accepted as
their fallback. Runtime credentials for paper and live order endpoints are
separate. No account is created, funded or reset by this program.

Quote intake uses a bounded independent task while REST order operations run
serially in a worker thread. Trade updates provide primary notifications and REST
polling recovers missed updates. An acknowledgement is not a fill. Client order
IDs and pending state are durable before POST; a timeout triggers lookup using
the same ID, never a second blind submission. A cancellation acknowledgement does
not establish a terminal status. Fresh broker inventory permits an emergency
market reduction when local data has failed. Unexpected positions, orders, cash,
fees or funding changes stop trading and disqualify that session.

The gate recomputes results from hash-checked journals and their executions,
checks the frozen research result, and requires at least 30 consecutive complete
real broker-paper sessions, 100 completed trades, positive profit/expectancy,
profit factor >=1.3 and drawdown <5%. It replays recorded events under worse costs
and latency, and checks the stricter live canary separately. Evidence expires
five actual exchange sessions later. Replay, dry runs, synthetic sessions,
incomplete coverage, changed settings and a caller-supplied `passed` value cannot
satisfy the live constructor. Hash chains detect corruption, not a malicious
owner rewriting the whole application or its local files.

## Multi-stock paper runs (`hft trade`)

`hft trade --paper` trades several stocks on one paper account, each with its own
dollar budget, ledger and order book. Only one run can use a paper account at a
time: every run takes the same account lock as `broker-paper`, and a new run needs
a flat account with no open orders. A stopped run resumes from its saved state
when restarted with the same name and settings; changed settings need a new name.

```bash
python -m hft trade --paper --symbols NVDA=100 AAPL=100 --strategy ema-crossover --name day
python -m hft trade --paper --symbols KO=500 BAC=500 --strategy overnight-drift --name night
python -m hft trade --status
```

Bar strategies decide on 5-second bars and are flat at every close. Stopping one
(Ctrl-C or SIGTERM) cancels orders and sells holdings before exiting.

`overnight-drift` acts on a clock instead, using the exchange calendar:

| Time (ET) | Action |
| --- | --- |
| 09:00-09:27:30 | Sell held stock: `opg` market order for whole shares, day market order otherwise |
| After 09:30 | Sell anything still held with a day market order, retried each minute |
| 15:45-15:49:30 | Buy with a `cls` market-on-close order, sized as if filled 2% above the last trade, when whole shares use at least 90% of the stock's cash (Alpaca paper expires limit-on-close orders unfilled) |
| 15:57-15:59 | Buy the other stocks, or any whose on-close order failed, with fractional marketable day limits (1% above) |

The times move with early closes. Before each entry the account-wide guard marks
holdings at the latest IEX trade: losing the daily limit since the previous entry
skips that day's entries, and the drawdown limit stops entries for good. Exits are
never blocked, and both
guard decisions survive restarts. A market-on-close fill above its sizing cap is still
recorded (the stock's cash goes negative and its entries wait) and sold at the open.
Overnight entries have no spread guard: auctions trade at the official price and day
buys are capped 1% above the last trade. Dividends on the stocks are booked to their
ledgers during reconciliation. Market-data errors are logged as `quality` rows and
retried. A failed loop step (broker, network or DNS errors) is retried with one backoff
per run, 5 s doubling to 5 min: each attempt writes one row, with the underlying
exception (for example `URLError: gaierror: [Errno -3] Temporary failure in name
resolution`), to the run-level `logs/trade/<run>/errors.jsonl` (`retry`, `recovered`,
`halted`). Every stock's journal gets one `quality` row once the errors have lasted
5 minutes. After 30 minutes of consecutive errors the run writes a `halted:` quality
row on every stock, cancels open orders and exits with status 1, so the watchdog
restarts it with a fresh client and full startup checks. A broker report that
contradicts the ledger, a reconciliation mismatch that survives a fresh poll, or an
order unresolved for three hours stops the run. SIGTERM or Ctrl-C is honoured even
while a loop step runs synchronously: the daily bar refresh stops before its next
symbol (or its wait for the shared refresh lock) and the run shuts down. Stopping the run
cancels open orders but keeps positions, because the market is usually closed;
restarting it sells them at the next open.

`news-picks:<variant folder>` day-trades the picks of a frozen ML day-trader variant
(a folder with `config.json` and saved daily weights, from `hft.ml.search`). At 08:55
ET it refreshes the daily bars, news and calendar; between 09:30:30 and 09:35 it reads
the first IEX trades as today's opening prices and picks with the model; from 09:31
it buys each pick with a marketable day limit 1% above its last trade; five minutes
before the close it sells everything. Holdings it did not buy today are sold at once.

```bash
python -m hft trade --paper --strategy news-picks:artifacts/ml-news-search/7f7b87ac489e \
    --symbols AAPL=1000 MSFT=1000 ... --name news-picks
```

`momentum` forward-tests the pre-registered 12-1 momentum rule
([results](longer-horizons-results.md)): once a month it chooses the top 10 symbols
by the return from the last close of month M-13 to the last close of month M-2,
reading the daily bars in `data/ml/1Day` (refreshed each morning by a news-picks
run; momentum only reads them). From one minute to an hour after each open it sells
holdings outside the choice and buys chosen stocks it does not hold, so a missed
session is made up on the next one. Each stock invests its whole budget when chosen.
One bot runs per paper account; a second Alpaca paper account runs it alongside
news-picks by exporting that account's keys as `ALPACA_PAPER_API_KEY` and
`ALPACA_PAPER_SECRET_KEY` for the momentum process only.

```bash
python -m hft trade --paper --strategy momentum --symbols AAPL=1400 MSFT=1400 ... --name momentum
```

Journals go to `logs/trade/<name>/<SYMBOL>-<start_ns>.jsonl` and state to
`.state/trade/<name>/`. Rule-strategy runs are engineering evidence only and never
count toward graduation.

Both are Git-ignored: they hold the paper account ID. `scripts/record_paper_day.sh
<name>` writes the run's daily forward record (picks, average fill prices, results)
to `docs/<name>-forward.md`, commits and pushes it, and copies all journals and run
state to a private backup repository (`HFT_RECORDS`, default
`~/git/hft-paper-records`). Schedule it after the close, for example with cron:

```bash
30 16 * * 1-5 cd ~/git/hft && scripts/record_paper_day.sh news-picks >> tmp/record.log 2>&1
```

For a portfolio run (`--strategy portfolio:<config>`) the same script works with
`portfolio` as the name (`docs/portfolio-forward.md`). Its record adds a per-sleeve table
with each sleeve's return on its own allocator capital, the weekly allocator weights read
from `logs/trade/<name>/allocator.jsonl`, and the portfolio return per month. The return is
chain-linked over the session marks: each mark is measured on the capital (or held value, if
larger) of the previous mark, so a weekly reweight is neither a gain nor a loss. This is the
construction of the multi-day guard's return index, and the dashboard shows the same number
(`hft/trading/sleeve_return.py`). It is unavailable ("-") until a sleeve has two marks. The
dashboard's paper trading panel shows a Sleeves table (weight, capital, return on capital,
positions) and the latest allocation reasons.
![Sleeves table in the paper trading panel on synthetic demo data](img/portfolio-sleeves.png)

The record lists market days on which the run wrote no journal row as "bot not
running". The `Paper bot watch` workflow (`.github/workflows/paper-watch.yml`) checks
at 19:30 ET on market days that today's row exists and is healthy, and fails (GitHub
emails the repository owner) otherwise.

### Portfolio paper run

`--strategy portfolio:<config>` runs the momentum and fallback sleeves of
`configs/portfolio-paper.toml` on one paper account, sized by the weekly allocator
(schedule and rules: `hft/trading/portfolio_runner.py`; multi-day guard:
[trading spec](trading-spec.md#multi-day-sleeves)). It needs at least the config's
`total_budget` ($5,000) in free cash and a flat account with no open orders, because the
runner refuses to start beside foreign positions. A changed config needs a new run name. On a resizing session
(a new decision or a new allocation), a held name worth more than 125% of its target is
trimmed and one worth less than 75% is topped up with a day-limit buy for the shortfall,
unless the 2% halt or the sleeve's multi-day halt blocks entries. Inside that band weights
drift, as in the backtester.

```bash
# Shadow only: no orders, no account lock, no reconciliation; journals and allocator rows are written
python -m hft trade --paper --strategy portfolio:configs/portfolio-paper.toml --name portfolio-shadow --shadow-only
# Real paper orders (only after the shadow session is clean and the owner approves).
# Shadow and real runs never share a run name: the command refuses to mix them.
python -m hft trade --paper --strategy portfolio:configs/portfolio-paper.toml --name portfolio
python -m hft trade --status
.venv/bin/python scripts/paper_report.py --run portfolio --markdown docs/portfolio-forward.md
scripts/record_paper_day.sh portfolio          # evening: forward record plus backup of logs and state
```

`tmp/start-portfolio.sh` (Git-ignored, same style as the news-picks and momentum start
scripts) starts the run detached on cores 4-5 with `setsid`, writes `tmp/<run>.pid` and checks
after 60 seconds that it is alive. `SHADOW=1` (default) adds `--shadow-only`; `SHADOW=0`
trades. `PORTFOLIO_ACCOUNT=2` maps the `ALPACA_PAPER2_*` keys onto `ALPACA_PAPER_*` (default:
account 1). `RUN` and `CONFIG` override the run name (default `portfolio`) and config file.

```bash
tmp/start-portfolio.sh                                   # shadow, account 1
SHADOW=0 PORTFOLIO_ACCOUNT=2 tmp/start-portfolio.sh      # real paper orders on account 2
kill -TERM $(cat tmp/portfolio.pid)                      # stop
```

Stopping cancels open orders and keeps positions; a restart with the same name resumes them.
A shadow run holds nothing, so it can run beside another bot on the same account, but it
uses its own run name and its journals never mix with a real run's. Cron lines for the
watchdog and the evening record, modelled on the momentum ones. They start a shadow run (the
script's default), which is safe to copy as is:

```bash
*/10 7-16 * * 1-5 cd ~/git/hft && (pgrep -f "[h]ft trade --paper --strategy portfolio:" >/dev/null || tmp/start-portfolio.sh) >> tmp/watchdog.log 2>&1
@reboot sleep 90; cd ~/git/hft && (pgrep -f "[h]ft trade --paper --strategy portfolio:" >/dev/null || tmp/start-portfolio.sh) >> tmp/watchdog.log 2>&1
40 16 * * 1-5 cd ~/git/hft && taskset -c 4,5 nice -n 19 scripts/record_paper_day.sh portfolio-shadow >> tmp/record.log 2>&1
```

Only after the owner approves the real start, prefix `SHADOW=0 PORTFOLIO_ACCOUNT=2` to
`tmp/start-portfolio.sh` in both watchdog lines and record `portfolio` instead of
`portfolio-shadow` (the real run's name). The watchdog's `pgrep` pattern matches a
shadow and a real run alike, so a running shadow process suppresses a real start and the
reverse; switch by stopping the shadow run first.

`configs/portfolio-broad.toml` is the same two sleeves with momentum picking from the 493 S&P 500
names in `data/ml-broad` (the fallback sleeve still ranks ML-universe names only; its validation series
is `artifacts/portfolio/momentum-broad-oos`, from `scripts/momentum_validation_series.py --root
data/ml-broad --symbols-file configs/sp500-2026-12-26.txt --out artifacts/portfolio/momentum-broad-oos`).
It has its own run identity, `portfolio-broad`:

```bash
SHADOW=0 PORTFOLIO_ACCOUNT=1 CONFIG=configs/portfolio-broad.toml RUN=portfolio-broad tmp/start-portfolio.sh
.venv/bin/python scripts/paper_report.py --run portfolio-broad
*/10 7-16 * * 1-5 cd ~/git/hft && (pgrep -f "[h]ft trade --paper --strategy portfolio:configs/portfolio-broad.toml --name portfolio-broad$" >/dev/null || SHADOW=0 PORTFOLIO_ACCOUNT=1 CONFIG=configs/portfolio-broad.toml RUN=portfolio-broad tmp/start-portfolio.sh) >> tmp/watchdog.log 2>&1
@reboot sleep 90; cd ~/git/hft && (pgrep -f "[h]ft trade --paper --strategy portfolio:configs/portfolio-broad.toml --name portfolio-broad$" >/dev/null || SHADOW=0 PORTFOLIO_ACCOUNT=1 CONFIG=configs/portfolio-broad.toml RUN=portfolio-broad tmp/start-portfolio.sh) >> tmp/watchdog.log 2>&1
30 16 * * 1-5 cd ~/git/hft && taskset -c 4,5 nice -n 19 scripts/record_paper_day.sh portfolio-broad >> tmp/record.log 2>&1
```

The momentum sleeve scores by 12-1 month-end momentum unless the config sets `lookback` and `skip`
(both, whole numbers; `skip` may be 0). Then the month's first row ranks names by the ledger's daily
lookback score `close[r-skip] / close[r-skip-lookback] - 1` (closes through the decision row), and fewer
than `lookback + skip + 1` rows of history means no targets. `configs/portfolio-broad-126.toml` is the
broad config with `lookback = 126`, `skip = 21` and its own run identity, `portfolio-broad-126`; its
validation series (`scripts/momentum_validation_series.py --root data/ml-broad --symbols-file
configs/sp500-2026-12-26.txt --lookback 126 --skip 21 --out artifacts/portfolio/momentum-broad-126-oos`)
and the rule for moving the live sleeve are in
[the pre-registration](specs/2026-12-31-momentum-lookback-alignment-preregistration.md). No run uses it
unless the owner starts one.

Resetting a halted sleeve's multi-day guard is a load-edit-save of the saved state through
`AccountStateStore` (never a hand edit: the file's checksum would fail closed with "corrupt
account state"); the exact command is in the trading spec under "Multi-day sleeves". With no sleeve funded, the first weeks hold
the fallback basket plus the momentum sleeve at the 5% probation weight; that is the allocator
working as designed, not a fault.

**Dry start (2026-12-21, 22:45 ET, market closed).** An off-hours shadow-only start from a
clean worktree, to prove the runner starts, writes its files, sends nothing and stops on
SIGTERM. The full-session shadow run follows after the merge (next step below).

```bash
timeout 120 taskset -c 0-3,6-9 .venv/bin/python -m hft trade --paper \
    --strategy portfolio:configs/portfolio-paper.toml --name portfolio-shadow-check --shadow-only
```

The order counts came from inline GET calls through `hft.broker.AlpacaClient` to
`/v2/orders` (open and all, limit 500) and `/v2/positions`, run before and after.

| Observed | Result |
| --- | --- |
| Banner | `sleeves fallback, momentum on 68 symbols, $5000 sized by the allocator; SHADOW ONLY: no orders are sent` |
| Exit | `timeout` ended it after 120 s (exit 124); the SIGTERM handler printed `"stopped": true` and the 136 books (68 per sleeve), all flat |
| Journals | 136 files, one per (sleeve, symbol), each a `start` row and a `finish` row; no order rows |
| `allocator.jsonl` | one row for session 2026-12-22: fallback 0.95, momentum 0.05, reason `probation`, 1,489 validation days, 271 trials, no PBO, 0 paper sessions |
| State | one file keyed by account hash with the saved weights; no decisions yet |
| Orders | before: 0 open, 498 total, 0 positions; after: 0 open, 498 total, 0 positions |

Off hours the runner idles: bars are rebuilt and decisions made only after the 08:55
refresh of a session, so this check did not cover them. `load_live_bars` was run separately
against `data/ml` (69 symbols, last bar 2026-12-18). The temporary journals and state were
deleted afterwards. **Next step:** after the merge, a detached full-session shadow run from
the main checkout (`tmp/start-portfolio.sh`, shadow on), checked with `paper_report.py
--run portfolio` and the dashboard panel before the owner removes `--shadow-only`.

### Accruals sleeve and fundamentals refresh

`configs/portfolio-accruals.toml` adds the `accruals` sleeve kind: it ranks the broad
universe (493 symbols plus 57 fallback books) on low accruals from the companyfacts cache
(`hft/portfolio/factors.py`, `hft/portfolio/sleeves/accruals.py`), needs at least 5 ranked
names and rebalances monthly. Its multi-day guard limit is 10% (see the amendment in the
[guard pre-registration](specs/2026-12-22-multiday-guard-preregistration.md)). Config keys
added for it:

| Key | Default | Meaning |
| --- | --- | --- |
| `data_root` | `data/ml` | Where daily bars are refreshed and loaded. |
| `half_spread_default_bps` | none | Half-spread for names outside the ML universe; must be positive. |
| `symbols_file` | none | One ticker per line; one of `universe`, `symbols` or `symbols_file`. |

An unknown sleeve kind raises at start. A portfolio run is capped at 600 symbols; REST
requests go in batches of 100 and no websocket is opened. `--check-assets` is a read-only
check of the config's symbols (complete offender list) before a run:

```bash
python -m hft trade --paper --strategy portfolio:configs/portfolio-accruals.toml --check-assets
```

**Weekly fundamentals refresh.** Only runs with an accruals sleeve do it. On the first
session of each ISO week, after the bars refresh, a worker thread asks EDGAR which names
filed a 10-K since the cursor (`refresh_cursor` in `data/earnings/companyfacts.manifest.json`)
and downloads fresh companyfacts for those names. The lock is `data/earnings/.refresh.lock`
and the journal is `fundamentals.jsonl` in the run's log directory. A failure keeps the
cursor and the cached documents; they keep serving until the sleeve's 548-day staleness
rule rejects them. The trading loop never waits on it. A refresh with partial failures
(a failed submissions check or companyfacts download) still marks the week done; the
cursor stays where it was, so next week's refresh checks the failed names again. The
cursor is a UTC date and filings dated on it count as new (inclusive comparison), so a
10-K filed later that same day is not missed. The worker is a daemon thread that stops
before its next name on shutdown; it never moves the cursor when stopped.

**Partial bars refresh.** When some symbols fail the morning refresh but others were
written, the runner still loads the bars (failed symbols keep their last stored values),
writes one `refresh_partial` row (session, failed, succeeded, retry_at) per retry to
`refresh.jsonl` in the run's log directory and retries every 10 minutes. A total failure
leaves the session without bars until a retry succeeds.

**Shadow run.** The pre-check before any real start:

```bash
SHADOW=1 CONFIG=configs/portfolio-accruals.toml RUN=portfolio-accruals tmp/start-portfolio.sh
.venv/bin/python scripts/paper_report.py --run portfolio-accruals
```

Shadow sessions check the plumbing (data, refresh, decisions, journals). They are not paper
evidence. Real paper orders need a separate owner decision and a new run name.

### Restructure to portfolio-v2 (2027-01-05)

From 2027-01-05 the real paper run on account 1 is `portfolio-v2` (`configs/portfolio-v2.toml`):
the accruals sleeve beside the fallback basket, with momentum retired from the real run
(it fails under point-in-time index membership and on 22 years of history). The accruals sleeve is
pinned at the allocator cap, 0.40 of the $5,000 budget, by `weight_override`; the fallback
basket takes the remaining 0.60 while its 200-day trend filter allows. The pin is a
forward-evidence tier, not research funding. The sleeve's validation evidence passes the ledger
rule but not the 0.9 gate and has no PBO estimate, so until it has a positive paper record of 20
sessions the allocator's own tiers would give it at most the 5% probation weight. Every
`allocator.jsonl` row of the run records the allocator reason `override` and, for the pin, the
weight, its written reason, whether it was applied and the tier and weight the evidence alone
gave; `paper_report.py` prints them. The defund check still applies: a negative 40-session record takes the sleeve to 0
(it is then shadow-tracked and can recover). The restructure replaces the runs `portfolio-broad`
and `portfolio-accruals`; the account-2 `momentum` run is not touched.

**Cash-yield holding.** The config also sets `cash_symbol = "SGOV"` on the fallback sleeve
([spec](specs/2026-12-31-cash-yield-holding-design.md)). Cash on the paper account earns nothing,
and the fallback's capital (0.60 of the budget) sits idle whenever the 200-day trend filter keeps
the basket out of the market. While that lasts, the runner holds the capital in SGOV, the iShares
0-3 Month Treasury Bond ETF: about $100 a share, a one-cent spread, fractional on Alpaca, paying
roughly the Treasury bill rate as monthly dividends. This is a near-riskless small gain, not a
strategy, and makes no research claim.

- **Buy.** In the 09:31-10:30 window, once every basket book is flat with no order pending, the
  runner buys SGOV for the sleeve's capital, priced like any entry: a fresh IEX trade and a day
  limit 1% above it, so about 1% stays in cash. It tries once per session until the ETF is held.
  On quiet days SGOV may not trade on IEX for the first half hour (2026-12-31: first trade at
  09:58:59 ET), and the buy waits for one. The 2% halt and the fallback's multi-day halt block it.
- **Sell.** When a month's decision picks the basket, SGOV is sold with a day market order first,
  in the same window, and the basket's buys wait until that sale has filled, so the sleeve never
  holds both. A resizing session trims it back to the sleeve's capital once it is worth more than
  2% above it (a week's accrued yield stays), or tops it up when it is below 75% of it. Sell
  first holds across the account: the fallback rebalances before the other sleeves, and their
  buys wait while an SGOV sale is in flight, so capital a weekly allocation moves to accruals is
  paid from the ETF's sale.
- **Dividends.** They arrive as `DIV` activities and the reconcile books them into the SGOV book.
  The ex-dividend price drop shows in the daily marks a few days before the payment is booked,
  so the fallback's marks dip by about one dividend (about 0.4%) in between: small noise, not a
  loss.
- **Records.** The SGOV journal's `start` row carries `role` "cash_yield". `paper_report.py`
  labels its rows "SGOV (cash yield)", lists it under "Cash yield" instead of "Open positions"
  and leaves its round trips out of the trade totals; its yield and dividends show in the
  fallback's return on capital. The dashboard's trading panel shows "SGOV (cash yield)" (`role`
  in `/api/trading`, `--status` appends "cash yield"), and the sleeve's position count leaves it
  out. `--check-assets` checks SGOV with the 493 names; on 2026-12-31 it was active, tradable,
  fractionable and easy to borrow.
- **Limits.** `cash_symbol` must be a Treasury bill or money-market ETF: the account guard and
  the shadow rows accept its latest trade of any age (its orders still need a fresh one). The
  latest trades come in batches of 100 names, so if the feed ever returned no latest trade for
  it (a delisting or ticker change), the whole batch would fail and the run would make no
  decisions until the config is fixed; `--check-assets` before a start catches a delisted
  symbol. Before any live account funded at exactly its budget: the runner checks each buy
  against the latest account snapshot without subtracting its other buys of the same tick, so
  such an account could see broker rejections; the paper account's spare cash hides this.

**Contingency: `configs/portfolio-v2-fallback.toml`.** The same file without the accruals sleeve
(and so without `weight_override`): the trend-filtered fallback basket takes the whole budget and
holds its idle capital in SGOV. Use it only if the disclosed family J amendment fails. It has its
own run identity: run the steps below with `CONFIG=configs/portfolio-v2-fallback.toml` and the run
name `portfolio-v2-fallback` wherever they say `portfolio-v2` (start line, cron lines, record and
report). Its first allocator row shows the fallback at 1.0 and no other sleeve.

**When.** Run it during market hours on Monday 2027-01-04, after 10:30 ET. Both runs' decision
windows (09:31-10:30 ET) are over by then, their marks for the session are written and market
orders fill within seconds. The new run decides nothing that day and makes its first decisions on
Tuesday 2027-01-05 at 09:31 ET. **Never switch after the close.** Market orders sent after 16:00 ET
only fill at the next open, so the account would not be flat when the new run starts. Do not move
the procedure to 01-05 either: the old runs could act that morning first, and the first decisions
of the new run would move to 01-06. The new run refuses to start on an account that holds
positions or open orders or has less than the $5,000 budget in free cash.

The accruals sleeve does not wait for February. With no saved decision the runner looks back
`hold + LOOKBACK_EXTRA` (24) rows for the latest month-start row, so the first decision on 01-05 uses
the 01-04 row and buys up to 25 names, about $80 each (0.40 of $5,000 over 25), inside that
morning's window. `tests/test_trading_portfolio_runner.py` pins this for a run started mid-month.

1. **Remove the old cron lines first.** In `crontab -e`, delete the watchdog, `@reboot` and record
   lines of `portfolio-broad` and `portfolio-accruals`. The agent edits the crontab only with the
   owner's explicit permission; otherwise the owner does. Otherwise a watchdog restarts a stopped
   run at its next tick (every ten minutes from 07:00 to 16:50 ET, so also the next morning) and
   the `@reboot` line does so after a reboot.
2. **Stop the old runs.** Stopping cancels open orders and keeps positions.

   ```bash
   kill -TERM $(cat tmp/portfolio-broad.pid) $(cat tmp/portfolio-accruals.pid)
   pgrep -af "[h]ft trade"        # only the account-2 momentum run may remain
   ```

3. **Close the real run's positions by hand** and confirm the account is flat. Account 1 should hold
   only the `portfolio-broad` positions (the accruals shadow run holds none). The keys come from
   `.env`; never print them. First list what the account holds, and go on only if that is the old
   run's positions:

   ```bash
   set -a; . ./.env; set +a
   .venv/bin/python - <<'PY'
   from hft.broker import AlpacaClient

   client = AlpacaClient("broker-paper")
   print([(p["symbol"], p["qty"]) for p in client.request("GET", "/v2/positions")])
   PY
   ```

   Then close each position with a market order (the stopped runs left no open orders) and check:

   ```bash
   .venv/bin/python - <<'PY'
   from hft.broker import AlpacaClient

   client = AlpacaClient("broker-paper")
   for position in client.request("GET", "/v2/positions"):
       client.request("DELETE", f"/v2/positions/{position['symbol']}")
   PY
   .venv/bin/python - <<'PY'
   from hft.broker import AlpacaClient

   client = AlpacaClient("broker-paper")
   positions = client.request("GET", "/v2/positions")
   orders = client.request("GET", "/v2/orders?status=open&limit=500")
   cash = client.request("GET", "/v2/account")["cash"]
   print(f"{len(positions)} positions, {len(orders)} open orders, cash {cash}")
   PY
   ```

   Continue only at `0 positions, 0 open orders` with cash of at least $5,000. In market hours the
   fills take seconds: re-run the last block until it shows that.
4. **Start the new run** (detached on cores 4-5; writes `tmp/portfolio-v2.pid`):

   ```bash
   SHADOW=0 PORTFOLIO_ACCOUNT=1 CONFIG=configs/portfolio-v2.toml RUN=portfolio-v2 tmp/start-portfolio.sh
   ```

5. **Install the new cron lines** in `crontab -e` under the rule of step 1, modelled on the
   `portfolio-broad` ones above; both record lines run at 16:30 ET. The `$` keeps the watchdog's
   `pgrep` from matching a shadow run of the same config:

   ```bash
   */10 7-16 * * 1-5 cd ~/git/hft && (pgrep -f "[h]ft trade --paper --strategy portfolio:configs/portfolio-v2.toml --name portfolio-v2$" >/dev/null || SHADOW=0 PORTFOLIO_ACCOUNT=1 CONFIG=configs/portfolio-v2.toml RUN=portfolio-v2 tmp/start-portfolio.sh) >> tmp/watchdog.log 2>&1
   @reboot sleep 90; cd ~/git/hft && (pgrep -f "[h]ft trade --paper --strategy portfolio:configs/portfolio-v2.toml --name portfolio-v2$" >/dev/null || SHADOW=0 PORTFOLIO_ACCOUNT=1 CONFIG=configs/portfolio-v2.toml RUN=portfolio-v2 tmp/start-portfolio.sh) >> tmp/watchdog.log 2>&1
   30 16 * * 1-5 cd ~/git/hft && taskset -c 4,5 nice -n 19 scripts/record_paper_day.sh portfolio-v2 >> tmp/record.log 2>&1
   ```

6. **Check and close the old records.** The first allocator row must show accruals 0.40, fallback
   0.60 and the reason `override`. If the trend filter is off, the fallback buys SGOV in its first
   window (Tuesday 09:31 ET); the report lists it under "Cash yield". Then record the retired runs
   once:

   ```bash
   .venv/bin/python -m hft trade --status
   .venv/bin/python scripts/paper_report.py --run portfolio-v2
   scripts/record_paper_day.sh portfolio-broad; scripts/record_paper_day.sh portfolio-accruals
   ```

Never restart `portfolio-broad` or `portfolio-accruals` after step 3: their saved books still hold
the closed positions, so reconciliation would fail. Their state and logs stay as the record. The
forward record of the new run is `docs/portfolio-v2-forward.md`, written by the evening record.

## Live activation and operations

The build and tests never submit live orders. The operator must separately
configure `ALPACA_LIVE_API_KEY` and `ALPACA_LIVE_SECRET_KEY`, provide a frozen real
bundle, and explicitly activate the command. After passing graduation:

```bash
python -m hft live --model artifacts/aapl/search/bundle --logs logs/broker-paper --enable-live --capital 500 --max-live-notional 10
```

This path rechecks evidence and the current broker calendar before trading. The
first live allocation is capped at $10 per entry and stops after ten completed
live sessions for operator review. Raising the ceiling is not implemented as an
automatic response to profits. Changing capital, feed, features, costs or risk
settings requires a newly evaluated bundle; the only supported execution override
is a stricter canary cap with its own replay.

Use Ctrl-C for controlled shutdown. Remote shutdown cancels outstanding orders,
waits for final fills, closes verified remaining inventory while the market is
open, and reconciles. Unresolved shutdown returns an error and leaves durable IDs
and truthful logs. Inspect the broker's positions/open orders before restarting.
Do not delete `.state/` to bypass an unknown order, a drawdown latch or a failed
reconciliation. A second process cannot own the same account by choosing a new
log or state path.

Actual broker regulatory fees not exposed on an order, external transfers and
corporate actions other than stock splits currently require operator reconciliation:
cash differences beyond one cent halt entries rather than being silently treated as
trading PnL. A stock split on a held stock is booked automatically (`PortfolioBroker`
scales the ledger quantity and entry price) only when the broker quantity is an exact
ratio of whole numbers up to 100, the broker posted a new `SPLIT` activity for that
stock, and no order is in flight for it. Anything else stays a `broker inventory
mismatch` and stops the run. The `SPLIT` activity's field layout has not been seen on
a real paper account; the check uses only its symbol and id.
Fractional limit order acceptance and fee/settlement behavior still need a real
paper-account integration run. Broker rules and entitlements are checked through
account/API responses; the code does not embed an obsolete universal $25,000
intraday-trading assumption.

## Kalshi public recorder

`scripts/kalshi_record.py` records public Kalshi market data for the maker-side study
(`docs/research/2027-01-02-kalshi-cef-feasibility.md`, section A). It is read-only: no
account, no API key and no orders. Order books are not historical on Kalshi, so a forward
recorder is the only way to get them; trades and settlements are also kept so one data set
answers the study's questions.

One invocation is one cycle (about 5 to 10 minutes; the first cycles are longer while the
universe cache fills). It picks open economics, finance and weather markets through
`hft/ml/kalshi.py`, keeps the 200 most traded (cached event universe, see the script docstring), and writes under `data/kalshi/` (git-ignored):

| Path | Content |
| --- | --- |
| `snapshots/YYYY-MM-DD.jsonl` | Top 5 yes and no bid levels, best bid and implied ask, level counts, 24 h volume. |
| `trades/YYYY-MM-DD.jsonl` | Trades by trade day, deduplicated on `trade_id` across cycles. |
| `settlements/YYYY-MM-DD.jsonl` | Outcomes of markets seen before, by settlement day. |
| `markets/YYYY-MM-DD.jsonl` | Metadata written once when a market is first seen. |
| `manifest.jsonl` | One line per cycle: counts, request and retry counts, errors. |
| `state.json` | Per-market trade cursor and settlement flag. |
| `universe.json` | Cache of eligible events (re-listed daily) and their markets (a slice refreshed per cycle). |

Requests are limited to two per second with exponential backoff on 429 and 5xx and 20 s
timeouts. A lock file stops overlapping cycles. A failed request is logged in the manifest
and the cycle continues. SIGTERM saves the cursors before exiting; writes and cursor updates
are not interruptible by it. A cycle has a 13 minute budget, and three consecutive requests that
exhaust their retries end it early (the manifest records `aborted`), so an outage cannot hold
the lock. The event list is re-listed hourly; `events_truncated` in the manifest flags a list
cut by the page limit.

Trades: a market with more than 3,000 new trades in one cycle keeps the newest and records the
skipped time span as a gap in `state.json`; later cycles backfill gaps (`open_gaps`,
`trades_backfilled`, `gaps_abandoned` in the manifest). A market seen settled gets a final
trade fetch. Known limits: a market that closes between cycles loses its last book; the volume
ranking of markets outside the top candidates can be hours old; a market missing from one
volume lookup is dropped from the cache until its event is refreshed (`missing_on_lookup`); a
market missing from five settlement lookups in a row is dropped from the pending list; a
SIGKILL between writing trades and saving `state.json` can repeat one market's trades, so
analysis must dedupe on `trade_id`.

```bash
.venv/bin/python scripts/kalshi_record.py --dry-run     # fetch one market, print shapes
.venv/bin/python scripts/kalshi_record.py               # one cycle (5 to 10 minutes)
tmp/start-kalshi-recorder.sh                            # detached loop, every 15 minutes
kill -TERM "$(cat tmp/kalshi-recorder.pid)"             # stop the loop
```

Cron line for the owner (not installed by the agent), equivalent to the loop:

```cron
*/15 * * * * cd ~/git/hft && .venv/bin/python scripts/kalshi_record.py >> tmp/kalshi-recorder.out 2>&1
```

Use either the loop or the cron line, not both.
