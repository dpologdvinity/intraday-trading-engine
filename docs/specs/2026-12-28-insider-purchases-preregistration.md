# Pre-registration: insider open-market purchases on the broad universe (2026-12-28)

Owner delegated all research decisions (2026-12-25, reaffirmed 2026-12-28: "keep making progress").
Every choice below is the agent's call, written and committed before any insider event is joined to
a price. Reuses the event pipeline of the earnings-drift test
(`2026-12-28-earnings-drift-broad-preregistration.md`): day-0/day-1 timing, hold-h matrices, the
wave-2 scorer and its ledger conventions.

## Why

Every price-derived, headline, earnings-event and fundamentals signal on daily bars has been tested
and closed (ledger: 360 trials, best DSR 0.73). Insider transactions are the one remaining free,
public, event-dated information source with a long and specific literature: open-market
purchases by officers and directors predict returns over the following one to three months
(Lakonishok and Lee 2001; Jeng, Metrick and Zeckhauser 2003: purchases are informative, sales are
not), and the effect concentrates in "opportunistic" rather than routine, calendar-driven trades
(Cohen, Malloy and Pomorski 2012). Prior, stated up front: the literature's effect is strongest in
small caps; on S&P 500 names it is weaker and may be gone. A clean failure closes the lever.

## Data (development entries 2016-2022 only)

- **Transactions:** the SEC Insider Transactions Data Sets (one zip per quarter,
  `https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/<yyyy>q<n>_form345.zip`),
  quarters 2013q1-2022q4 (2013-2015 only as history for the routine classification below). Tables
  used: SUBMISSION (ACCESSION_NUMBER, FILING_DATE, DOCUMENT_TYPE, ISSUERCIK, ISSUERTRADINGSYMBOL),
  REPORTINGOWNER (RPTOWNERCIK, RPTOWNER_RELATIONSHIP), NONDERIV_TRANS (TRANS_DATE, TRANS_CODE,
  TRANS_ACQUIRED_DISP_CD, TRANS_SHARES, TRANS_PRICEPERSHARE). Cache `data/insider/` (git-ignored)
  with a manifest (sha256 per zip, download date); parsed events in `data/insider/events.parquet`.
- **Issuer match:** by ISSUERCIK against each universe symbol's CIK from the SEC ticker map
  (`company_tickers.json`, as the earnings fetch cached it: all 493 symbols mapped, 0 skipped), not
  by the free-text trading symbol. Issuers whose CIK changed in a reorganisation are matched only
  under the current CIK (disclosed; counted via the control's coverage).
- **Event time:** the Form 4's EDGAR `acceptanceDateTime` (UTC) from the submissions API, fetched
  for all universe CIKs with the existing fetcher extended to form `4` (older `files` pages
  included; every page is fetched, no cap, about 3,000 requests at 5 req/s); cache
  `data/earnings/edgar-form4-broad.parquet`. Day 0 = first session whose close is strictly after the
  acceptance; entry = open of day 1 = the session after day 0 (identical to the earnings test). A
  filing with no acceptance record is dropped and counted; if more than 1% of qualifying filings
  lack one, the run stops and the gap is investigated before any return is computed.
- **Qualifying purchase:** DOCUMENT_TYPE `4` (never `4/A`), TRANS_CODE `P`, TRANS_ACQUIRED_DISP_CD
  `A`, TRANS_PRICEPERSHARE > 0, FILING_DATE − TRANS_DATE ≤ 30 days, and the filing lists at least
  one reporting owner whose RPTOWNER_RELATIONSHIP contains `Officer` or `Director` (a filing whose
  owners are all ten-percent owners is excluded). Transactions are keyed by filing, so a joint
  filing's qualifying owners are all its Officer/Director owners (by RPTOWNERCIK). A filing with
  any such P/A line qualifies regardless of other lines (no net-buy test); purchase value = the sum
  of its qualifying P/A lines' shares × price. Originals stay in even if later amended (causal);
  `4/A` are never events. One filing = one event; the same issuer's events landing on the same
  day 1 collapse to one pick, while events on different days start overlapping cohorts exactly as
  the idea harness's rules do (a symbol can sit in several cohorts).
- **Prices and costs:** `data/ml-broad` SIP daily bars, `data/ml/calendar.json` checked identical;
  per side `max(half_spread_bp, half-cent floor on the traded open) + 1 bp`, 5 bp default outside
  the ML universe, 3x stress on both sides; exits after 2022-12-31 dropped; holdout and test years
  never read.
- **Counts recorded before any return:** events per year, distinct issuers, routine/opportunistic
  split, value distribution.

## Rules (8 variants)

- **A. Any insider purchase:** every qualifying event; hold {21, 63}. 2 variants.
- **B. Opportunistic purchases (Cohen-Malloy-Pomorski):** classification per reporting owner
  (RPTOWNERCIK) at the same issuer, following the paper: an owner is *classifiable* only if they
  had at least one open-market trade (TRANS_CODE `P` or `S`) at that issuer in each of the three
  preceding calendar years; a classifiable owner is *routine* if those trades include one in the
  same calendar month as the current purchase in each of the three preceding years, else
  *opportunistic*. Unclassifiable owners are EXCLUDED from rule B (the paper's convention; counted
  and disclosed). A filing qualifies for B if at least one of its qualifying owners is
  opportunistic. Hold {21, 63}. 2 variants.
- **C. Conviction filters (on the rule-A event set, not B):** (i) filing purchase value (summed as
  above) ≥ $100,000; (ii) cluster: at least two distinct qualifying owner CIKs across at least two
  distinct filings of the same issuer whose day 1 falls within 5 sessions (a joint filing counts
  as one filing; the later filing's day 1 is the entry; no value threshold). Each at hold {21, 63}.
  4 variants.
- Equal weight within a day's cohort; entries every session an event lands.

## Controls (reported, not trials)

- Every original Form 4 filing of a universe issuer (any transaction, any owner; `4/A` excluded)
  as one event at its day 1 with the same same-day collapse, hold 21 (the "any insider filing"
  control).
- Insider open-market SALES (TRANS_CODE `S`, disposed) at day 1, hold 21: expected ≈ 0 excess per
  the literature; reported for contrast (long-only cannot trade the short side).
- Equal-weight gross holding over the same windows (the benchmark).

## Statistics and pass rule

`hft/ml/wave2.py` on the entry-day cohort basis: Sharpe × sqrt(252/hold), block bootstrap of the
pooled excess over gross holding with block max(3, hold) at 98.75%, pooled 3x mean per trade,
deflated Sharpe at `ledger_trials() + 8`, CSCV PBO (16 blocks) over the 8 variants on the
per-session-held basis. Pass (ledger listing): CI low > 0, pooled 3x > 0, excess > 0. Allocator
candidate: DSR >= 0.9 and PBO < 0.5, then the one-time holdout through the registry. Ledger rows:
rule-row layout, idea cell `insider <id> <name>`, signal `sleeve`, marker
` [broad:sp500-2026-12-26]`; `summarize --record` once.

## What a result means

Candidate: a sleeve spec (live events from the same bulk files, published quarterly, plus daily
EDGAR submissions for recent filings) and the holdout run. Pass below the gate or fail: record it
and close the insider lever for long-only daily execution under these costs.

## Compute and cost

$0: 40 quarterly zips (~500 MB), ~1,500 submissions requests at 5 req/s (≈ 5 min), CPU minutes.
Artifacts `artifacts/insider/` (sleeve layout), results `docs/insider-purchases-results.md`,
history entry, ledger rows. Nothing frozen or deployed by this spec.

## Answers recorded from the builder check (2026-12-28, before any run)

Eight planning questions were settled above as pre-set rules: joint filings (owner set = all
Officer/Director owners on the filing; clusters need two distinct owner CIKs across two filings);
the routine test follows Cohen-Malloy-Pomorski exactly (P or S trades, three preceding years,
unclassifiable owners excluded from B, which corrects the draft's "treated as opportunistic");
C filters run on the A set with the value summed per filing and no threshold on clusters; repeat
events start overlapping cohorts (harness convention); mixed filings qualify on any P/A line,
originals stay in, 4/A never; CIKs from the SEC ticker map (all 493 mapped); all submissions pages
fetched with a 1% missing-acceptance stop rule; the control counts one event per original Form 4.
Nothing is left to be decided after results exist.
