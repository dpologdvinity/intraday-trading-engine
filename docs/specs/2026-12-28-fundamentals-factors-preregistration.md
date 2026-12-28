# Pre-registration: fundamentals factors from XBRL filings on the broad universe (2026-12-28)

Owner delegated all research decisions (2026-12-25, reaffirmed 2026-12-27/28). Every choice below
is the agent's call, written and committed before any factor value is joined to a price. Uses the
companyfacts cache built for the earnings-drift test (`data/earnings/companyfacts/`, 490 files,
sha-verified on read); no new data is downloaded.

## Why

Every daily-bar information source tried so far (prices, volume, headlines, earnings events) fails
the funding gate. Reported fundamentals are the one source on disk that no ledger row has used.
Three documented cross-sectional factors are cheap to compute from the cache, have low turnover
(so the cost model stops mattering), and have known priors:

| Factor | Definition (annual 10-K facts) | Literature | Sign |
| --- | --- | --- | --- |
| Gross profitability | (revenue − cost of revenue) / total assets, or `GrossProfit` / assets | Novy-Marx (2013) | high is good |
| Return on assets | net income / total assets | Fama-French (2015) profitability | high is good |
| Accruals | (net income − operating cash flow) / total assets | Sloan (1996) | low is good |
| Asset growth | total assets / prior-year total assets − 1 | Cooper, Gulen, Schill (2008) | low is good |

Prior, stated up front: long-only, large-cap, 2016-2022, these factors carry Sharpe ratios of
roughly 0.5-0.8 in the literature, and the value-type anomalies were weak in exactly these years.
With the ledger at 350 trials the deflated-Sharpe gate needs about twice that. A clean failure is
the expected result and would close the daily-bar fundamentals lever. The test is run because it is
the last untested information source and costs half a day.

## Data (development years only)

- **Prices:** `data/ml-broad` (SIP `1Day` adjusted, `1DayRaw` factors for the half-cent floor),
  sessions `data/ml/calendar.json`; entries 2016-2022 only; exits after 2022-12-31 dropped;
  holdout 2023-2024 and the test years never read.
- **Fundamentals:** `us-gaap` facts from the cache. Concept aliases, tried in order:
  revenue `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`, `SalesRevenueNet`,
  `RevenuesNetOfInterestExpense`; cost of revenue `CostOfRevenue`, `CostOfGoodsAndServicesSold`,
  `CostOfGoodsSold`, `CostOfServices`; gross profit `GrossProfit`; assets `Assets`; net income
  `NetIncomeLoss`, `ProfitLoss`; operating cash flow `NetCashProvidedByUsedInOperatingActivities`,
  `...ContinuingOperations`. Flows: 10-K facts with a 350-380 day span; stocks (assets): 10-K
  instant facts at the fiscal year end. Facts are keyed on their period `end` date (never on
  `fy`/`fp`, which label the filing year); the fiscal year label is the `end` year, and ends within
  10 days of each other (52/53-week calendars) are one fiscal year. Only form exactly `10-K`
  counts (no 10-K/A, 10-Q, S-1 or transition reports). Each fiscal year has ONE representative
  filing: the earliest 10-K (by `filed`, then accession) whose latest period end is that fiscal
  end; every concept's value for that year is taken from that filing, and a concept absent from
  it is missing for that year (no imputation from other filings). Restatements are never used.
- **Point in time:** a fiscal year's values become usable, all together, at the open of the SECOND
  session after the representative 10-K's `filed` date (companyfacts carries dates, not times; one
  extra session is the margin). Until then the previous fiscal year's values stand, for at most
  548 days after that fiscal end; a name whose latest usable fiscal end is older than that is
  unranked. Prior-year assets for asset growth come from the same filing when it reports them
  (the comparative column), else from the previous fiscal year's representative value. Fiscal
  years 2014 and 2015 are read for history (facts only; prices start in 2016).
- **Coverage recorded before any return** (counts only, from an ad hoc scan of annual facts under
  any 10-K/20-F/40-F form, 2014-2022; informational, it locks nothing): names with at least eight
  of nine fiscal years are 372 (revenue), 245 (cost of revenue), 153 (gross profit), 425 (assets),
  421 (net income), 429 (operating cash flow). The committed extraction (10-K only, representative
  filing) records its own counts in the results doc; a difference is expected, not a defect.
  Names without a factor value on a day are simply outside that day's ranking (no imputation).
- **Costs:** per side `max(half_spread_bp, half-cent floor on the traded open) + 1 bp` (5 bp default
  half-spread outside the ML universe), 3x stress on both sides; entries and exits at the open.

## Signals and portfolio

- Each session d, every name with a usable value gets a cross-sectional percentile rank of the
  factor among the names that have THAT factor that day (0 worst to 1 best, sign-adjusted so 1 is
  always "good"); the sets differ by factor (gross profitability covers fewer names) and that is
  accepted and disclosed. The composite is the mean of a name's available factor percentiles (at
  least two), re-ranked to a percentile. Momentum rank = percentile of the 126/21 lookback return
  (`momentum lookback=126 skip=21`, the ledger's standing lead) among names with the history; a
  name without it is excluded from the momentum-combined variants only.
- **Entry rule:** at the open of session d, buy the top 25 names by score among those ranked
  that day (`top=25`, 5% of 493), equal weight; exit at the open of d + 63. Entries every session,
  so cohorts overlap exactly as the idea harness's rules do.
- **Variants (10):** score = factor rank for {gross profitability, return on assets, accruals,
  asset growth, composite} where composite = mean of the four available ranks (at least two
  required); and score = mean(factor rank, momentum rank) for the same five. Hold 63 for all.
- **Controls (reported, not trials):** equal-weight gross holding over the same windows (the
  benchmark); momentum-only top 25 hold 63 on the same days (isolates the factor contribution);
  the composite at hold 21 (so the hold choice is visible).

## Statistics and pass rule

`hft/ml/wave2.py` with `write_variant(hold=63, per_fold_3x=False)` and `pbo_per_session=True`
(the hold-21 control is control-flagged and outside the PBO), entry-day cohort basis: Sharpe ×
sqrt(252/63), block bootstrap of the pooled
excess over gross holding with block 63 at 98.75%, 3x mean per trade, deflated Sharpe at
`ledger_trials() + 10`, CSCV PBO (16 blocks) over the 10 variants on the per-session-held basis.
Pass (ledger listing): CI low > 0, pooled 3x net > 0, excess > 0. Allocator candidate: DSR >= 0.9
and PBO < 0.5, then the one-time holdout through the registry. Ledger rows: rule-row layout,
idea cell `fundamentals <id> <name>`, signal cell `sleeve`, marker ` [broad:sp500-2026-12-26]`.
`summarize --record` runs exactly once.

## What a result means

Candidate: a sleeve spec (the live runner sizes any symbol list; the fundamentals refresh is one
companyfacts call per name per quarter). Pass below the gate or fail: record it and close the
daily-bar fundamentals lever; research effort moves to the paper runs' forward evidence.

## Compute and cost

$0; CPU minutes (factor extraction over 490 cached files, ten hold-63 evaluations). Artifacts
`artifacts/fundamentals/` (sleeve layout), results `docs/fundamentals-factors-results.md`, history
entry, ledger rows. Nothing frozen or deployed by this spec.

## Answers recorded from the builder check (2026-12-28, before any run)

Nine planning questions were settled above as pre-set rules: facts keyed on period `end` (not
`fy`/`fp`), 52/53-week ends merged within 10 days; form exactly `10-K`; one representative filing
per fiscal year with all concepts switching together and no cross-filing imputation; a 548-day
staleness limit; the coverage counts are informational and the extraction records its own; per-factor
ranking sets with the composite re-ranked; momentum-combined variants exclude names without 126-day
history; hold 63 reaches Sharpe, block, PBO and DSR through the scorer's explicit arguments with the
hold-21 control outside the PBO; fiscal years 2014-2015 are read for history. Nothing is left to be
decided after results exist.

## Amendment (2026-12-28, before any run)

1. Alias resolution is per representative filing, not per company: for each fiscal year, within
   its representative accession, each concept takes the first alias in the order above that has a
   qualifying fact for that fiscal end (within 10 days). Reason: filers switched revenue tags
   around 2018 (ASC 606); a per-company rule blanked revenue for most years of such names (AAPL
   tags `Revenues` only in its 2018 10-K).
2. Facts missing `filed` or `accn` are skipped.
3. When a filing lacks the prior-year assets comparative, the previous fiscal year's value is used
   only if that fiscal end is within 365 +/- 10 days before this end; otherwise prior assets are
   missing ("previous fiscal year" means the fiscal end about one year earlier).
