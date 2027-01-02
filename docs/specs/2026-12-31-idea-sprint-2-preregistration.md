# Pre-registration: idea sprint 2, new fundamental, text and universe tests (2026-12-31)

Owner instruction (2026-12-31): keep making progress and trying new things until profitable. Owner
delegated all decisions. Rules fixed before any return is computed; every (rule, parameters) pair
is a ledger trial. Data root `data/ml-broad` (493 names), development years 2016-2022, costs,
statistics, pass rule and gate exactly as sprint 1 (`2026-12-31-idea-sprint-preregistration.md`).
Point-in-time rule for every filing-derived value: usable from the open of the SECOND session
after the filing date (as the fundamentals pre-registration). `--record` once per family.

## Family D: net share issuance (5 trials)

Shares outstanding from the companyfacts cache: `dei:EntityCommonStockSharesOutstanding` (cover
page) per 10-Q/10-K, falling back to `us-gaap:CommonStockSharesOutstanding`; first-filed value per
period end, split-adjusted by the bars' adjustment factors when the ratio to the previous value
exceeds 1.5 or is below 0.67 with a matching factor change. Score at session d = -(shares_latest /
shares_12_months_earlier - 1), i.e. repurchasers rank highest (Pontiff-Woodgate; Daniel-Titman);
names without a value 12 months earlier are unranked. Variants: top {25, 50} x hold {21, 63} = 4;
plus `issuance+momentum`: mean of the issuance percentile and the momentum 126/21 percentile, top
25, hold 63 = 1. Controls: holding; momentum 126/21 top 10 hold 21.

## Family E: earnings press-release similarity, "lazy prices" on 8-K exhibits (4 trials)

For each Item 2.02 8-K in the earnings cache, fetch the primary document (press release) at 5
req/s into `data/earnings/docs-2-02/` (first 14,000 by acceptance order if more exist; cap
disclosed). Text = HTML stripped, lower-cased alphabetic tokens of 3+ characters, numbers removed.
Score = cosine similarity of term-frequency vectors between a name's release and its previous
release (Cohen-Malloy-Nguyen: little change is good); entry at day 1 after the 8-K (earnings-test
timing). Variants: top {25, 50} by similarity among that day's events... since few names report
on one day, ranking is cross-sectional over the trailing 63 sessions of events: a release is a
pick when its similarity is in the top {25%, 50%} of releases in the prior 63 sessions; hold
{21, 63} = 4. Controls: every release (no filter) at day 1 hold 21; the bottom 25% (changers).

## Family F: value ratios (4 trials)

Annual 10-K facts (fundamentals pipeline, representative filing, per-filing aliases): book equity
`StockholdersEquity` (fallback `StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest`),
net income (existing aliases), operating cash flow (existing) minus capital expenditure
(`PaymentsToAcquirePropertyPlantAndEquipment`). Market cap at session d = close[d-1] x shares
(family D series). Scores: book-to-market, earnings yield, free-cash-flow yield, and their mean
percentile (at least two). Each top 25, hold 63 = 4 trials. Expected to fail (2016-2022 was a
weak period for value); run to close the lever. Controls as family D.

## Family H: point-in-time universe (2 trials, data quality for issue #63)

Reconstruct S&P 500 membership intervals from the Wikipedia "List of S&P 500 companies" current
table and its "Selected changes" table (free), saved with the fetch date as
`data/ml-broad/membership.json` (symbol, start, end). Coverage is recorded first: the share of
historical members per year for which `data/ml-broad` has bars (delisted names are usually
missing from the free feed and are disclosed as a residual survivorship bias). Then the two
ledger-passing rules are re-run with picks restricted to names that were members on the entry
date: momentum 126/21 top 10 hold 21 and accruals top 25 hold 63 (2 trials). Deliverable: a
`--point-in-time` option in the harness loader/picks and the coverage table in the results doc.
Ticker-identity check: names whose first bar predates the current company's listing (SN, TKO, VRT,
...) are excluded from the PIT universe and listed.

## What a result means

As sprint 1. Results: `docs/idea-sprint-2-results.md`, history entry, ledger rows (15 trials).
