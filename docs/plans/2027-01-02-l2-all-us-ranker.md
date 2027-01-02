# Plan: family L2 rankers on the all-US panel (2027-01-02)

Implements [the pre-registration](../specs/2027-01-02-l2-all-us-ranker-preregistration.md)
(issue #105). Every choice below was fixed before any return on the all-US panel was computed.
Code: `hft/ml/l2_all_us.py` (pure functions), `scripts/l2_all_us.py` (commands), tests
`tests/test_l2_all_us.py`. Artifacts: `artifacts/l2-all-us/` (git-ignored).

## Phase 1: data, features and coverage (no returns)

1. **FINRA short interest.** Probe the API history. The earliest settlement date is
   2017-12-29, which is after 2015, so the two short-interest features are dropped and the
   drop is disclosed. The control that drops short interest is identical to the trials and
   is not run.
2. **Universe.** Start from the manifest files of `data/us-all`. Drop names flagged
   `ticker_reuse_suspected` or `type_unknown` and count them. Cut each series after
   `last_volume_date` from `audit.json` (stale tail) and after `delisted_date` when set.
   Bars with zero or missing volume count as missing (no open, not tradable).
3. **Prices.** Returns use the adjusted columns. Price filters and dollar volume use raw
   `close x volume`. The half-cent cost floor uses the raw open.
4. **Tiers** on each session d, from data through d - 1. A name is eligible when it has a bar
   on d, a raw close at d - 1 of at least $3, a 63-session median raw dollar volume (rows
   d-63..d-1, at least 21 valid rows) of at least $5 million, and, in the literal
   pre-registered universe, no delisting date within 63 sessions after d. Sessions past
   2022-12-30 are counted as business days. Eligible names are ranked by that median: ranks
   1-2,000 form tier A and ranks 2,001-5,000 form tier B. A causal universe without the
   delisting-window rule is built as well, because that rule reads the future delisting
   date. It is a control, not a trial.
5. **Fundamentals.** FSDS 10-K fiscal tables for every CIK (`hft.ml.fsds` on
   `data/fsds`), plus a second extraction from the same zips for equity
   (`StockholdersEquity`, with the non-controlling-interest total as fallback) and shares.
   Shares come from the same accession and fiscal end, in the order
   `CommonStockSharesOutstanding`, `dei:EntityCommonStockSharesOutstanding`,
   `WeightedAverageNumberOfSharesOutstandingBasic`. The universe's `cik` maps names to
   tables, one CIK per name. The usability and staleness rules are `factor_matrix`'s: usable
   from the second session after filing, and stale after 548 days. Factors: accruals,
   gp_a, roa and asset growth (as `factor_values`), book to market (equity over shares x
   raw close at d-1 x the Tiingo split factor accumulated since the filing), and net share
   issuance over 12 months (this year's shares over the previous fiscal year's, same share
   source, split-adjusted by the Tiingo split factors between the two filings, minus 1).
   The one-year change of each factor is its value at d minus its value at d - 252.
6. **Price features** (bars through d - 1): `ret_21`, `ret_63`, `ret_126_skip21`,
   `ret_252_skip21`, `vol_63`, `low_max_21`, `dvol_63` (the tier-ranking median),
   `max_dd_252`, `idio_vol_63` (the residual standard deviation of daily returns on the tier
   equal-weight return, over 63 rows with at least 40 valid), and `amihud_63` (the mean of
   |r| over dollar volume). That gives 22 features. Each is rank-normalised per date within
   the tier, as the centred percentile (rank - 1) / (n - 1) - 0.5.
7. **Targets.** `open[d+h] / open[d] - 1` (the first finite open at or after d + h) minus the
   tier equal-weight mean of the same quantity, then rank-transformed per date within the
   tier. If the name has no bar after d before d + h, the exit is its last adjusted close x
   (1 - 0.30). A target whose exit lies past 2022-12-30 is NaN.
8. **Coverage before returns.** For each year and tier: rows, names per date, missing shares
   per feature and the FSDS join rate (the share of tier rows with a CIK, with a fiscal
   table and with usable accruals). These go in `docs/l2-all-us-ranker-results.md` and are
   committed before phase 2.

## Phase 2: models, gate, portfolios

9. **Walk-forward** by test year 2015-2022: `hft.ml.folds.purged_yearly_splits` (conventions
   v2, #103) on the bar calendar with `label_horizon=h` and `embargo_sessions=63`. Training
   uses tier rows from 2010-01-01 with a finite target. To bound compute, it uses every fifth
   session (session index mod 5 == 0). That choice is fixed here; predictions cover every
   test session. Each year gets one fit and is never refit.
10. **Models.** Ridge: closed form on the 0-imputed centred ranks with an intercept and
    alpha 1.0, no indicators. LightGBM: `objective=regression`, 300 trees, `max_depth` 4,
    learning rate 0.05, `feature_fraction` 0.7, all else default, seed 1, deterministic, 8
    threads, NaN passed natively. Both fit the centred rank target.
11. **IC gate** (`hft.ml.ic_gate`): the per-date Spearman rank IC of the prediction
    against the raw excess target, on tier rows of every test session. Yearly means over
    2015-2022 give the year-block t-statistic. A variant passes the gate when t >= 3. A
    variant that fails still gets a portfolio series, because the PBO over the 8 model
    variants needs all of them, but its verdict is forced to "IC gate fail" and `passed` to
    false.
12. **Book.** Rebalance on the first session of every month of 2015-2022. Score = the
    prediction on that session among tier names. Buy names in the top 10% by score. A held
    name stays while it is in the top 30% and has held fewer than `h/21` monthly periods.
    After that it stays only if it re-qualifies in the top 10%, which is a costless
    continuation. Held names without a bar on the rebalance day cannot trade and keep their
    drifted weight. All other held names are reset to equal weight. Costs are charged on
    |weight change| at the tier's per-side cost: A is 5 bp (10 bp below a $10 raw open), B is
    20 bp, raised to the half-cent floor, plus 1 bp slippage (`per_row_costs`). Weights
    drift daily on open-to-open returns over a forward-filled adjusted open. On the first
    session after a name's last bar the position is marked to the last adjusted close x
    (1 + terminal) and becomes cash until the next rebalance. Terminal is -30% for the trials
    and -55% or -100% for the sensitivity controls.
13. **Benchmark.** The tier equal-weight holding: every tier name on each rebalance date
    at equal weight, held to the next rebalance, cost-free, with the same terminal rule.
14. **Series and statistics.** Daily book net returns against the daily benchmark through
    `hft.ml.wave2.write_variant(hold=1, per_fold_3x=False)`, with yearly folds 2015-2022.
    The 3x series reruns the book at triple costs. Trades are the book's round trips (entry
    to exit or to the end of the data). The sleeve-style ledger units are per day. The full
    deflated Sharpe (`deflated_sharpe_full`) is reported next to the ledger form.
15. **Trials (12).** Ridge and LightGBM, in tiers A and B, at hold 63 and hold 21. The
    accruals decile book (score = -accruals, top 10% / 30% band, hold 63) and the accruals
    top-25 book (enter the 25 lowest-accrual names, band of 75, hold 63) in tiers A and B.
16. **Controls** (not trials). The shuffled-target null for each model and tier at hold 63;
    the tier holding with costs; momentum 126/21 as a top-10% book at hold 21 in each tier;
    terminal -55% and -100% for all 12 trials; and the causal universe for all 12 trials,
    scored with the same models, which were fitted on the literal universe.
17. **Summary.** `summarize --expected 12` gives the ledger DSR at `ledger_trials() + 12`
    and the full DSR. The PBO uses CSCV over the 8 model variants' daily series (16
    blocks), with the 12-variant PBO reported next to it. A trial is a candidate when it
    passes, has a ledger-form DSR of at least 0.9 and the 8-model PBO is below 0.5.
    `--record` is left to the controller.

## Changes fixed before any return (07:40-08:05 ET)

- **Panel sessions.** Features and targets are stored for every fifth session plus each
  month's first session, from 2010. That covers the training rows (every fifth session)
  and the rebalance rows. The IC gate is scored on the same panel sessions of 2015-2022,
  not on every session.
- **Tier B is empty as pre-registered.** Only 1,377 (2012) to 2,240 (2022) names pass the
  $3 price and $5 million volume floors, so tier A holds all of them. Tier B has no names
  before 2020 and 2-281 per session after that. Proposed **Amendment 1**, written before any
  return and sent to the controller: tier A unchanged, tier B = the names after tier A that
  pass the $3 floor, the delisting-window rule and a $1 million median-dollar-volume floor
  (up to 3,000). That gives about 600-1,100 names per session. The pre-registered
  (literal) tier-B trials are still run and recorded as specified. The Amendment 1 tier-B
  trials run next to them, with `amendment: 1` in their configs. The controller chooses
  the trial set (`summarize --trial-set literal|amend1`).
- **Tier index.** The tier equal-weight index behind `idio_vol_63` uses the Amendment 1
  tiers in every universe. Its tier A is the pre-registered one, and its tier B has names in
  every year.
- **Look-ahead in the delisting rule.** The pre-registered exclusion of names within 63
  sessions of their delisting date reads the future delisting date. The trials keep it. The
  causal controls (`control-causal-*`) drop it and keep the -30% terminal charge.
- **Memory.** Features are streamed one at a time into the panels. The build's peak RSS is
  5.3 GB, down from 9.8 GB in the first run, which was discarded.

## Limits

Wall cap 6 hours from 07:37 ET. Heavy jobs run on cores 0-3,6-9 with an RSS below 8 GiB.
Nothing after 2022-12-30 is read.

## Controller rulings and second run (2027-01-02, after the first run)

The rulings reached the implementer after the first run (08:10 ET). The spec carries them as
Amendments 1 and 2, with that timing disclosed.

- **Trials.** Tier A runs in the causal universe, with no delisting-date exclusion at
  decision time. Tier B runs in the causal universe with the $1M floor. The look-ahead
  universes (pre-registered rule) are controls (`control-lookahead-*`). The pre-registered
  tier B is not run: it has no data. There are still 12 trials.
- **Models** are trained on the causal trial panels and also score the look-ahead control
  panels. The `idio_vol_63` tier index uses the causal Amendment 2 tiers in every universe.
- **Accepted as proposed:** the daily-marked book with `write_variant(hold=1)`, re-qualifying
  after h/21 monthly periods; ridge alpha 1.0 on 0-imputed ranks; LightGBM L2 regression on
  the centred rank target; and series for gate-failed variants with the verdict forced to
  "IC gate fail", a label the ledger row also prints.
- **IC sessions.** The ruling accepted "IC on all test sessions". This implementation
  scores the IC on the panel sessions of 2015-2022: every fifth session plus month starts,
  about 60 dates a year. The gate's unit is the yearly mean, and this difference is
  disclosed.
- **Verdict.** `comparison.json` is authoritative and uses the pre-registered rule (ledger
  DSR and the 8-model PBO). The verdict is also written into each trial's summary.
- **Controls.** Terminal -55% and -100% for every trial, in the causal universe; the
  look-ahead universe for every trial; shuffled-target nulls; tier holding; momentum.
- The first run's artifacts move to `artifacts/l2-all-us/run1-superseded/`.
