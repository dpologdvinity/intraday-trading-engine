# Pre-registration: post-earnings drift on the broad universe (2026-12-28)

Owner delegated all research decisions (2026-12-25, reaffirmed 2026-12-27). Every choice below is
the agent's call, written and committed before any price around a broad-universe earnings event
is looked at. Follow-up to experiment 22 (`2026-11-12-earnings-drift-preregistration.md`,
`docs/earnings-drift-results.md`), which this document does not repeat or re-open.

## Why again

Experiment 22 tested two five-session rules on the 60-stock ML universe (2,068 events). The
announcement-return rule pointed the right way in both periods (+15 bp development, +44 bp
holdout per trade) but its holdout interval included zero: about 120 trades a year cannot
separate tens of basis points from luck. Its holdout is spent for that rule at that hold on
those names and is not re-observed here. Three things are new:

1. **Breadth.** The 493 current S&P 500 names (`configs/sp500-2026-12-26.txt`, data in
   `data/ml-broad`) give roughly 1,900 Item 2.02 events a year, seven times the power.
2. **Horizon.** The drift literature measures 60 trading days; experiment 22 stopped at 5. Holds
   of 5, 21 and 42 sessions are tested, 21 and 42 being where a cost of ~3 bp per side stops
   mattering.
3. **Surprise from the filings themselves.** A standardized unexpected earnings (SUE) measure
   from XBRL `EarningsPerShareDiluted` facts, needing no headlines or consensus data.

The prior stays weak and is stated up front: Martineau (2022) finds the drift gone in large
stocks since about 2006. Survivorship is also stated: today's constituents applied back to 2016
inflate absolute returns, so every statistic is the excess over equal-weight holding of the same
names over the same opens. A clean failure is the expected outcome and is recorded as such.

## Data (development years only)

- **Prices:** `data/ml-broad` (Alpaca SIP daily bars, adjusted `1Day` for returns, `1DayRaw` for
  the half-cent floor), sessions from `data/ml/calendar.json`, 2016-2022 entries only. Holdout
  2023-2024 and the test years are never read by this evaluation; the existing `_guard`/split
  machinery applies. Exits that would fall after 2022-12-31 are dropped, as in experiment 22.
- **Events:** SEC EDGAR 8-K filings with Item 2.02 from the free submissions API, via
  `hft/ml/earnings.py` extended to a symbol list and to the older `files` pages (the `recent`
  block holds 1,000 filings). CIKs from `company_tickers.json`; former registrants are not
  chased for the broad universe (a name with no filings simply has no events). 8-K/A amendments
  are not events. Acceptance times are UTC. Cache: `data/earnings/edgar-8k-broad.parquet`
  (git-ignored; manifest with sha256 and fetch date). Event time t = acceptance time.
- **EPS facts (rule B):** `https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`,
  `us-gaap:EarningsPerShareDiluted`, cached under `data/earnings/companyfacts/` with a manifest.
  Only facts whose `start`-`end` span is 80-100 days (quarters) are used; the fourth fiscal
  quarter, which exists only as an annual figure, is not derived and produces no rule-B event.
  Facts from 2012-01-01 on are fetched so that 2016 events have a SUE history. Each quarter q
  is represented by its FIRST filing (earliest `acceptanceDateTime`, then accession number) that
  reports q as the current quarter; the seasonal difference for q is taken WITHIN that filing
  (current quarter minus the year-ago quarter as restated in that same filing, so both sit on one
  share basis), in percentage units of the year-ago |EPS| (floored at $0.05). Restated values of
  q in later filings are never used.
- **Costs:** per side `max(half_spread_bp, half-cent floor on the traded open) + 1 bp`; names in
  the ML universe keep their estimate, every other name the 5 bp default; 3x stress multiplies
  both sides. Entries and exits at the daily open.

Counts (events per year, names covered, rule-B coverage) are computed and recorded before any
return is computed; they are not part of the pass rule.

## Rule A: announcement-return proxy (as experiment 22's rule 2, longer holds)

- Day 0 is the first session whose close is after t. The announcement return is the close-to-close
  return of day 0 minus the equal-weight average of the same return over every name with both
  closes.
- Entry at the open of day 1 when the announcement return exceeds a threshold; exit at the open of
  day 1 + h. Variants: threshold {0, +2%} x hold {5, 21, 42} = 6. Same-name, same-entry
  duplicates make one trade. Equal weight within a day's cohort.

## Rule B: filings-based surprise (SUE)

- Event: the 8-K Item 2.02 filing. The surprise uses the EPS value that the SAME fiscal quarter's
  10-Q later reports (first-filed fact), because the press release attached to that 8-K
  (exhibit 99.1) carries the same GAAP diluted EPS. This is the as-reported convention of the
  literature and is a disclosed assumption: a 10-Q figure that differs from the release is a
  labelling error, not look-ahead in the price sense, and an audit of 30 random events against
  the release text is recorded (count only) before the run.
- SUE = seasonal difference in percentage units, divided by the standard deviation of the name's
  previous eight VALID seasonal differences (fourth-quarter gaps are skipped, not counted; at
  least six valid differences required, else no event).
- Entry at the open of day 1 (day 0 and day 1 exactly as in rule A: a 10:00 ET acceptance makes
  that session day 0 and the next open the entry; a 16:30 ET acceptance makes the next session
  day 0 and the open after it the entry; the 10-Q control uses the same definition) when SUE
  exceeds {1, 2}; hold {21, 42}.
  4 variants. Events whose 10-Q is filed after the entry open are still events (the value is
  from the release); events with no matching quarter fact produce no trade.

## Controls (reported, not scored)

- Every event bought at the rule-A entry regardless of surprise (no-surprise control), hold 21.
- Terciles of the announcement return and of SUE with the mean excess per trade of each.
- The same rule-A variants on the 60-name ML universe, development years, for comparability with
  experiment 22. Order of operations: the hold-5, threshold-0 reproduction runs FIRST; if its
  development mean differs from experiment 22's +14.9 bp/trade by more than 5 bp, the pipeline
  difference is investigated and any fix recorded as a dated amendment before a single
  broad-universe return is computed. It never stops the experiment.
- A fundamentals-only variant of rule B entered at the 10-Q acceptance instead of the 8-K
  (information certainly public), hold 21, SUE > 1.

## Statistics and pass rule

Scored with `hft/ml/wave2.py` on the entry-day cohort basis the idea harness uses: Sharpe
annualised by `sqrt(252/hold)`, moving-block bootstrap of the pooled excess over holding with
block `max(3, hold)` at the 98.75% level, mean at 3x costs per trade, deflated Sharpe at
`ledger_trials() + 10` (10 variants; controls are not trials), CSCV PBO over the 10 variants.
Holding (the excess benchmark) is the gross equal-weight return of every broad name with both
opens over the same entry and exit opens (`hold21.holding_series` generalised to hold h); rule
A's cross-sectional demeaning is signal construction, not the benchmark. The PBO matrix holds
all 10 variants (rules A and B together, one family) with each entry day's value equal to the
cohort return divided by the hold (return per session held) and idle days as NaN, so series
with different holds are comparable; `hold21_matrices` is generalised to a `hold` argument.
Pass (ledger listing): CI low > 0, 3x net > 0, excess > 0. Allocator candidate: DSR >= 0.9 and
PBO < 0.5, then a holdout run through the one-time registry, never before. Ledger rows carry the
rule-row layout, signal `earnings_drift`, marker ` [broad:sp500-2026-12-26]`.

## What a result means

- Candidate: write the sleeve spec (live events from the same EDGAR API; the portfolio runner
  already sizes any symbol list) and request the holdout run.
- Pass below the gate or fail: record it; the earnings lever is closed for long-only daily
  execution under these costs. The miss side (shorting) stays out of scope.

## Compute and cost

$0. EDGAR: about 1,500 submissions requests and 493 companyfacts documents at 5 req/s (one
hour at most, cached once). Evaluation: CPU minutes. Artifacts in `artifacts/earnings-broad/`
(sleeve layout), results in `docs/earnings-drift-broad-results.md`, history entry, ledger rows.

## Answers recorded from the builder check (2026-12-28, before any run)

The eight questions a planning reviewer raised were settled above as pre-set rules: the rule-B
audit threshold (3 of 30) and its fallback; the single-filing basis for each seasonal
difference with restated year-ago values from that same filing; the eight-valid-difference
window skipping fourth-quarter gaps; the per-session-held PBO basis across holds and one matrix
for both rules; the gross equal-weight benchmark; the day 0 / day 1 definition for mid-session
and after-close filings; the reproduction check running first with a 5 bp investigation trigger;
first-filed by acceptance time then accession. Nothing is left to be decided after results exist.

## Correction recorded before recording results (2026-12-28)

Appended before any result exists; the pre-registered text above is unchanged. Parameters,
grid, pass rule and trial count are unchanged.

- Ledger rows carry the signal `sleeve`, not `earnings_drift`: the ledger parser accepts only
  registered harness signals, and `earnings_drift` must not be registered for a rule that is
  not a harness rule. The idea cell starts with `earnings`.
- The session calendar comes from `data/ml/calendar.json` (`run --calendar-root`), checked
  identical to the broad root's calendar over the bars' dates when that file exists.
- The rule-B 8-K match is the first Item 2.02 8-K accepted after the quarter end. A
  preliminary-results 8-K could match ahead of the actual release; the pre-set audit covers it.
- `summarize --record` runs exactly once, after the final scoring.
