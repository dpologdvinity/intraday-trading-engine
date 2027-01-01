# Pre-registration: low accruals on an extended, survivorship-reduced panel (family J, 2026-12-31)

Owner instruction (2026-12-31): get to profitable faster; keys for Tiingo and FRED provided. Agent's
reasoning: low accruals is the one signal that survives the point-in-time membership mask (sprint 2
family H: +293 bp per trade, Sharpe 1.25, DSR 0.60 on 2016-2022). Its deflated Sharpe is limited by
seven years of data. This test extends the sample to 2010-2022 with prices that include delisted
names and fundamentals that include delisted filers, without changing the rule. Written before any
long-panel accruals return is computed. Owner delegated all decisions.

## Data (local only, never committed)

- Prices: `data/tiingo/` (Tiingo end-of-day, adjusted and raw fields, 959 symbols covering current
  S&P names, historical members and SPY snapshot names, 1998 onward; the ten suspect single-row
  histories are treated as missing) for 2010-01-01..2015-12-31, stitched with `data/ml-broad` SIP
  bars from 2016-01-04 under the family-I overlap rule (Tiingo vs SIP close ratio within 1% on
  >= 95% of overlapping sessions 2016-01..2022-12; failures excluded and listed). Raw (unadjusted)
  Tiingo closes feed the half-cent floor; adjusted closes feed returns. Holdout 2023-2024 and the
  test years are never read.
- Fundamentals: SEC Financial Statement Data Sets quarterly zips 2009q1..2022q4 (`sub`, `num`, `tag`
  tables) downloaded to `data/fsds/` with a manifest. Annual 10-K facts per the fundamentals
  pre-registration (representative filing = earliest 10-K per fiscal year by filed then accession;
  per-filing alias resolution; facts keyed on period end; 52/53-week ends merged within 10 days;
  usable from the SECOND session after the filing date; 548-day staleness). Accruals = (net income
  - operating cash flow) / total assets with the same aliases as `hft/ml/fundamentals.py`. CIKs map
  to tickers through `sub.txt` (cik, name) joined to Tiingo's supported-tickers list and the SPY
  snapshot names; unmatched filers are counted and listed. Where a name already has companyfacts
  values (current constituents), the FSDS value must match within 1% on >= 95% of shared fiscal
  years, recorded as a consistency check before any return.
- Membership 2010-2022: yearly SPY snapshots (2010-2015, whole calendar year, lag disclosed) and
  the Wikipedia-derived intervals (2016-2022), with the family-H exclusion rules.
- Coverage recorded before any return: per year, members, members with bars, members with an
  accruals value; FSDS-vs-companyfacts consistency; unmatched CIKs.

## Rules (2 trials) and controls

1. `accruals-top25-h63-pit-ext`: lowest-accruals percentile, top 25, hold 63, daily entries,
   2010-01-04..2022-12-30 under the membership mask (the ledger's accruals rule, unchanged).
2. `accruals-top25-h21-pit-ext`: the same at hold 21 (so the verdict does not hinge on one hold).

Controls (not trials): PIT equal-weight holding; both rules on 2010-2015 only and on 2016-2022
only; the unmasked current-constituent version; momentum 126/21 top 10 hold 21 on the same panel
(data-source check against family I, not a trial).

## Statistics and pass rule

Harness conventions; folds by calendar year 2010-2022 (13 folds); deflated Sharpe at
`ledger_trials() + 2`; bootstrap 98.75%; 3x per trade (`per_fold_3x=False`); PBO not estimable
from two variants. Pass: CI low > 0, 3x > 0, excess over PIT holding > 0. Candidate: DSR >= 0.9.
`--record` once.

## What a result means

Candidate: the accruals sleeve becomes the first research-funded sleeve (holdout registry step,
then the allocator's cap through its own rules). Pass below the gate: accruals stays the primary
probation sleeve and the forward paper record decides. Fail: the accruals edge is a 2016-2022
artefact and the live run falls back to the trend-filtered holding sleeve only.

## Amendment 1 (2027-01-01, written after the pre-registered trials ran; motivated by the review finding that names without a bar on the entry day occupy percentile slots, leaving 9-22 holdings instead of 25)

The two pre-registered trials ran on 2026-12-31 and failed; their ledger rows are recorded and
nothing here changes them. This amendment adds two new, post-hoc trials. It was written and
committed before either of them ran.

New trials (2):

3. `accruals-top25-h63-pit-ext-tradable`: trial 1 with one change: before `factor_percentile`,
   the accruals value is set to missing for every name without a bar (no open) on the entry
   day, so a name that cannot be traded that day takes no rank.
4. `accruals-top25-h21-pit-ext-tradable`: trial 2 with the same change.

Data corrections from the same code review, applied to the amendment run only (names and SEC
registrant data, counted before the run; the pre-registered run stands as computed):

- Snapshot years: a name-based identity pass is overruled when the member name and the Tiingo
  name resolve to two different SEC registrants. Seven member years flip to failed: APO
  2011-2012 (Apollo Group vs Apollo Global Management), COO 2012 (Cooper Industries vs Cooper
  Companies), DLTR 2010-2011 (Family Dollar vs Dollar Tree), JHG 2010-2011 (Janus Capital vs
  Janus Henderson). WBA 2010-2014 gets an identity override: Walgreen's 2014 holding-company
  reorganisation is one stock, as for GOOGL.
- Snapshot years: the "ticker candidate, name matches" CIK branch needs a name score of at
  least 0.9. On this data it changes no assignment; the two cases it targets (COO 2012, DLTR
  2011) are removed by the identity check above.
- A member year whose identity fails gets no CIK: 248 symbol-year cells of 25 tickers, so
  UAL 2010-2014 no longer carries United Technologies' CIK into the ranking pool.

Controls: the pre-registered set, re-run on the corrected data, each accruals control with the
tradable pool: PIT holding at hold 63 and 21; both rules on 2010-2015 only and on 2016-2022
only; the unmasked current-constituent version; momentum 126/21 top 10 hold 21; both rules
ranked among mask names only.

Statistics and pass rule: unchanged. DSR at the current ledger count + 2 = 430; the ledger
already holds the two pre-registered rows. PBO is not estimable from two variants. Pass: CI
low > 0, 3x > 0, excess over PIT holding > 0. Candidate: pass and DSR >= 0.9. The
controller runs `--record` once and marks the rows post-hoc. Artifacts go to
`artifacts/accruals-ext/amendment-1/`.

What a result means for the live run:

- Candidate: post-hoc evidence does not fund the sleeve by itself. The original spec's
  holdout registry step comes first; until then the pass-below-gate outcome applies.
- Pass below the gate: accruals stays the evidence-tier sleeve in portfolio-v2 and the
  forward paper record decides.
- Fail: the live run falls back to the fallback sleeve plus cash yield only.
