# Low-accruals sleeve for the portfolio runner (2026-12-28)

Owner approved the direction ("go ahead", 2026-12-28) and has delegated the design decisions; every
choice below is the agent's call, stated as such. Follows the fundamentals pre-registration
(`2026-12-28-fundamentals-factors-preregistration.md`, results `docs/fundamentals-factors-results.md`).

## Intent

Low accruals (operating cash flow well above reported net income, Sloan 1996) is the ledger's
strongest row: +364 bp/trade excess over holding at hold 63 on the 493-name universe, DSR 0.73,
below the 0.9 funding gate with a family PBO of 0.58. Research cannot fund it; the system's other
funding route is forward paper evidence (20 paper sessions with a positive sum in the allocator's
rule). This spec gives the signal a sleeve the portfolio runner can run. Phase A (this spec) runs it
shadow-only beside the real run as a PRE-CHECK: shadow sessions place no orders and do not count as
paper evidence (the allocator reads untracked paper equity for funding; shadow rows feed only the
defund check). Phase B, a separate owner decision after at least five clean shadow sessions, adds
the sleeve to a real run under a new run name; the paper route starts then.

## Goals, non-goals, anti-goals

- Goals: a `AccrualsSleeve` kind the runner can run; its validation series and PBO for the
  allocator; live point-in-time fundamentals (weekly refresh); the broad universe as a data root;
  a shadow-only run on the broad universe starting as soon as the code is merged.
- Non-goals: changing the real run (`portfolio`, account 1) or its config in this work; funding
  the sleeve from research; any change to the allocator's tiers or the guard's rule; shorting.
- Anti-goals: a sleeve that reads 2025+ prices for validation; fundamentals used before their
  filing is public; a change that forces a state migration or a new run name on the real run.

## Design decisions (agent's calls)

### Sleeve

- `AccrualsSleeve(top=25)` in `hft/portfolio/sleeves/accruals.py`, kind `accruals`, `horizon`
  `Horizon.weeks` (the existing enum value momentum uses; no new value), `hold = 21` for the
  runner's catch-up window (monthly rebalance; see below).
- Decision: on each month's first row, rank the names that have a usable accruals value by the
  low-accruals percentile (as `hft.ml.fundamentals_rank.factor_percentile(matrix, "accruals")`)
  and return the top 25 at equal weight; `expected_edge_bps` = the validation series' mean excess
  per 21 sessions (one number, from `config.json`). Never an empty list on a month start: if fewer
  than 5 names are ranked, return the previous month's targets (recorded in the sleeve) or, with
  no history, the fallback's behaviour is NOT invoked; the sleeve returns its ranked names however
  few (the runner's edge gate filters per name).
- Factor data: the sleeve is constructed with a `FactorSource` that yields the (D, S) accruals
  matrix aligned to the view's dates and symbols (point in time: `usable_index` second-session
  rule, 548-day staleness, per-filing aliases, first-filed only, exactly as `hft.ml.fundamentals`).
- Live approximation, stated plainly: the evidence is a daily-entry, 63-session cohort series;
  the live sleeve rebalances monthly to the current top 25 (turnover of an annual factor is low).
  The validation series the allocator sees is therefore produced by the plan-1 backtester with
  this same monthly rule, not the cohort series, so the allocator judges the thing that trades.

### Validation series and PBO

- `scripts/accruals_validation_series.py`: development bars of the broad root, factor matrices
  from the companyfacts cache, `simulate(bars, [AccrualsSleeve(top=25)], FallbackSleeve,
  half_spreads, BacktestConfig())` with the 5 bp default half-spread outside the ML universe;
  writes `artifacts/portfolio/accruals-oos/{oos-daily.npy, oos-dates.npy, config.json}` with
  `pbo = 0.576` (the fundamentals family PBO, recorded, not re-estimated), `variant` = the
  fundamentals run's accruals-solo id, `horizon = "weeks"`.
- Consequence under the allocator's rules: never "funded" from research (PBO >= 0.5); "probation"
  (5%) while the validation mean is positive; the paper route (20 positive sessions) is the only
  way up. If the monthly-rebalance validation mean is not positive, the sleeve stays unfunded and
  this spec records that outcome instead of launching the run.

### Runner extensions (all backward compatible; defaults keep today's behaviour)

- `data_root` TOML key (default `data/ml`): `refresh_daily`, `load_live_bars` and the spread
  table use it. `half_spread_default_bps` TOML key (default none: names outside the ML universe
  are an error, as today); the accruals config sets 5.0.
- Symbol cap: the 100-symbol limit on scheduled runs becomes a per-request batch size for REST
  snapshot/quote calls (batches of 100) with a hard cap of 600 symbols; startup asset checks and
  the refresh already loop per symbol.
- Kind registration in `KINDS`, `TRADED_KINDS`, `KIND_PARAMS` (`top`), `MULTIDAY_KINDS`, and
  `_make_sleeve` raises on an unknown kind instead of falling back silently.
- MultiDayGuard limit for `accruals`: 10% rolling-60-session drawdown halts new entries (the
  fallback's number; annual-factor turnover is lower than momentum's), recorded as a dated
  amendment to `2026-12-22-multiday-guard-preregistration.md` before the run starts.
- Weekly fundamentals refresh step `_fundamentals_step` in the runner (pre-open on the first
  session the runner sees in an ISO week, as `_allocation_due` does, after the bars refresh; the
  "last refresh" cursor lives in `data/earnings/companyfacts.manifest.json` under the shared
  lock, so two runs sharing the cache never refresh twice): for each symbol, fetch the EDGAR submissions
  page (`hft.ml.earnings.EdgarClient`, 5 req/s), and for names with a `10-K` filed since the last
  refresh, re-download their companyfacts; cache `data/earnings/` with the existing manifests
  (merge); own lock `data/earnings/.refresh.lock`; runs in a worker thread so exits are never
  blocked; failure → stale data keeps serving (548-day rule) and a `retry_after` of one session;
  journals a `fundamentals_refresh` row (symbols checked, refreshed, failures).
- Shadow-only coexistence: `ShadowBroker` reads nothing from the account, so the new run
  `portfolio-accruals` (`--shadow-only`, account 1 keys, cores 4-5, `tmp/start-portfolio.sh`
  generalised with a `CONFIG`/`RUN` variable) runs beside `portfolio`.
- Data root bootstrap: `data/ml-broad` already holds `1Day`, `1DayRaw`, SPY/QQQ and its own
  `calendar.json` (research download of 2026-12-27, checked identical to `data/ml`'s calendar over
  the development range); the live refresh extends it in place under its own per-root lock. The
  start script runs one refresh before the first session.
- No websocket: the portfolio runner is a scheduled runner (REST bars and snapshots); the plan
  verifies this and, if any streaming path exists, disables it for this run rather than
  subscribing 493 names.
- Fallback names stay on the ML universe (its documented default) even though the run's symbol
  list is the S&P 500: books are 493 (accruals) + 68 (fallback); startup asset checks loop per
  symbol under the broker's rate limit.
- `_make_sleeve` raising on an unknown kind is a defensive change the real run inherits at its
  next restart; a test parses `configs/portfolio-paper.toml` so the real run's config is known to
  pass.

### Config

`configs/portfolio-accruals.toml`: `symbols` from `configs/sp500-2026-12-26.txt` (the runner reads a
`symbols_file` key, new, default none), `data_root = "data/ml-broad"`, `half_spread_default_bps =
5.0`, sleeves `[sleeves.accruals] top = 25, fraction = 0.40, validation_series =
"artifacts/portfolio/accruals-oos"`, `[sleeves.fallback]`, `[multiday_drawdown] accruals = 0.10,
fallback = 0.10`, allocator weekday Monday, `shadow_when_unfunded = true`.

### Operations

- Start after merge: `SHADOW=1 CONFIG=configs/portfolio-accruals.toml RUN=portfolio-accruals
  tmp/start-portfolio.sh`; report with `scripts/paper_report.py --run portfolio-accruals`.
- Promotion to the real run is a separate owner decision after at least five clean shadow
  sessions; it needs a new run name for the real run (config hash) and is not part of this spec.
- Record in `CLAUDE.local.md`, `docs/operations.md` (sleeve kinds table, refresh step),
  `docs/project-history.md`.

## Constraints

- Development bars only for validation (`simulate` refuses 2025+); fundamentals point in time.
- Never touch the running `portfolio`, `momentum` or `news-picks` processes or their state.
- $0; EDGAR rate limit 5 req/s; paper account 1 keys; no secrets in files.
- Tests need no network or market data; the sleeve, refresh step and config parsing are unit
  tested with synthetic data and fake clients.

## Left to the builder

File layout inside the constraints above, the worker-thread mechanics, the exact journal row
schema for the refresh step, and the batching helper for REST calls.

## Answers recorded from the builder check (2026-12-28)

Seven planning questions were settled above: shadow sessions are a pre-check and never paper
evidence (the paper route starts at Phase B; the allocator is untouched); `Horizon.weeks`, no new
enum value; `data/ml-broad` is bootstrapped and refreshed in place under its own lock; no websocket
subscription (REST only, verified by the plan); the fallback keeps the ML universe; the weekly
refresh triggers on the first session seen in an ISO week with its cursor in the shared manifest;
`_make_sleeve` raising on unknown kinds ships with a test on the real run's config.
