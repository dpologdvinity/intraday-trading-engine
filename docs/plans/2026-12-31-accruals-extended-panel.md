# Plan: low accruals on the extended survivorship-reduced panel (family J)

Implements [the pre-registration](../specs/2026-12-31-accruals-extended-panel-preregistration.md)
(issue #80). Written before any code and before any long-panel accruals return. Every rule
below that could depend on the data is fixed here; later changes are bug fixes only and are
logged in the progress ledger (`.superpowers/sdd/2026-12-31-accruals-extended-panel/`).

Data stays local and is never committed: `data/fsds/` (SEC Financial Statement Data Sets),
`data/tiingo/meta.json` (Tiingo ticker metadata), `data/tiingo-long/` (the stitched panel),
`artifacts/accruals-ext/` (coverage, consistency, variants). No research path reads a price
after 2022-12-30: Tiingo parquet reads filter on the date column at load.

## Task 1: FSDS download and extraction (`hft/ml/fsds.py`, `scripts/fsds_download.py`)

- Quarterly zips `https://www.sec.gov/files/dera/data/financial-statement-data-sets/<q>.zip`,
  2009q1..2022q4 (URL pattern verified with HEAD requests on 2009q1, 2015q2, 2022q4). The
  User-Agent comes from `SEC_EDGAR_USER_AGENT` (never printed); requests are spaced at
  least 1 s apart; bounded retries on 429/5xx. Files land in `data/fsds/raw/<q>.zip` via a
  temp file; `data/fsds/raw/manifest.json` records url, sha256, bytes, last-modified and
  fetched_at. Idempotent: a zip whose sha256 matches the manifest is not fetched again.
- `sub.txt`: every row with `form == "10-K"` (no 10-K/A, 10-KT) is kept with adsh, cik,
  name, former, changed, sic, fye, period, fy, fp, filed, accepted, afs, prevrpt and the
  quarter, into `data/fsds/sub.parquet`. Filing-time names (`name`, `former`) feed the CIK
  map and the identity checks.
- `num.txt` is streamed in blocks with `pyarrow.csv` (tab-separated, quoting off), keeping
  rows whose adsh is a kept 10-K, whose tag is an alias in `hft.ml.fundamentals.CONCEPTS`
  (all six concepts, a superset of the three accruals components, so the per-accession
  "latest period end" that picks the representative filing sees the same facts as the
  companyfacts extraction), `version` starting with `us-gaap/`, `uom == "USD"`, empty
  `coreg` (consolidated entity) and empty `segments` (no dimensions), `qtrs == 4` for flows
  and `qtrs == 0` for assets. Output `data/fsds/num-selected.parquet`; process RSS stays
  far below 8 GiB.
- `ddate` in FSDS is the period end rounded to the nearest month end (FSDS readme), unlike
  the exact companyfacts `end`: disclosed; it shifts the 548-day staleness by at most about
  15 days and does not affect the representative-filing choice.
- Fiscal tables per CIK: FSDS rows become `AnnualFact`s (end = ddate, filed from sub.txt,
  accession = adsh, alias rank) and go through `hft.ml.fundamentals.fiscal_table`
  unchanged, with `since = 2007-01-01` so every fiscal year that can feed a 2010 decision
  is kept. Usability (second session after `filed`), 548-day staleness and the 10-day
  52/53-week merge are the existing code. Accruals = `factor_values(...)["accruals"]`.
- Tests (`tests/test_fsds.py`): a tiny synthetic zip (sub/num/tag/pre) checks the row
  filters, 10-K selection, streaming in small blocks, and the fiscal table and accruals.

## Task 2: Tiingo metadata (`hft/ml/tiingo.py`: `fetch_metadata`)

- `GET /tiingo/daily/<ticker>` for every panel symbol with a Tiingo file, through the
  existing `TiingoClient` (2 requests/s, token from `TIINGO_API_KEY` loaded in a subshell,
  never printed). Cached in `data/tiingo/meta.json` (ticker, name, startDate, endDate,
  exchangeCode, fetched_at); idempotent. Test with a fake transport.

## Task 3: CIK map and identity (`hft/ml/cik_map.py`, `configs/accruals-ext-overrides.json`)

Name rule `same_entity(a, b)` (stricter than `long_history.same_company`, whose shared-token
rule accepts three of the family-I review's acquirer cases: Symbol/Zebra Technologies,
Reynolds American/British American Tobacco, Tribune Media/Nexstar Media). Tokens are
`long_history._tokens`; GENERIC industry words (technologies, media, american, energy,
resources, pharmaceuticals, financial, group words, ...) are then removed. Two names are
the same entity when their distinctive squashed forms are equal, one is a prefix of the
other (shorter side at least 4 characters), they share a distinctive token of at least 4
characters, or their difflib ratio is at least 0.85; when either side has no distinctive
token the full squashed forms are compared the same way.

Membership names per (ticker, year): the accepted SPY snapshot rows (2010-2015) and, for
2016-2022, the Wikipedia constituents and changes tables already cached in `data/ml-broad`
(Security columns).

Identity per (ticker, member year), checked for every year the ticker is a member:
1. `same_entity(member name, Tiingo metadata name)`, or
2. the same SEC registrant: a CIK whose 10-K filing-time names (FSDS `name`/`former`)
   match the member name in that year (filed within year-1..year+1) also carries a name
   matching the Tiingo name (a rename keeps the CIK: Ingersoll-Rand/Trane, Facebook/Meta), or
3. an override entry in `configs/accruals-ext-overrides.json` (reason required).
A failing (ticker, year) masks that ticker's member sessions of the year; every failure is
counted and listed in the results doc. Years with no Tiingo bars need no check.

CIK per (ticker, member year), first that applies: override; the ticker's companyfacts CIK
(the 8-K table `data/earnings/edgar-8k-broad.parquet`) or SEC `company_tickers.json` CIK
(one fetch, cached in `data/fsds/`) when that CIK filed a 10-K in year-1..year whose
filing-time name matches the member name; otherwise the unique CIK whose 10-K filing-time
name in year-1..year matches the member name (several: prefer a ticker candidate, else the
one with a 10-K filed inside the year; still several: unmatched). A symbol's fiscal table
is the union of its CIKs' FSDS fiscal years (ends within 10 days keep the earliest filed).
The ticker's companyfacts CIK also applies outside member years when its FSDS names match
the Tiingo name (whole-panel ranking and the unmasked control). Unmatched (ticker, year)
rows are counted and listed; the override file fixes the largest unmatched or
identity-failed names by snapshot weight, decided from names only, before any return.

Tests (`tests/test_cik_map.py`): the name rule on the review cases and on renames, CIK
selection order, ambiguity, overrides.

## Task 4: panel (`hft/ml/tiingo_panel.py`, `scripts/accruals_extended.py build`)

- Symbols: current constituents with `data/ml-broad` bars, accepted snapshot members
  2010-2015 and `membership.json` members overlapping 2016-2022.
- Tiingo rows 2009-01-01..2015-12-31 (2009 is warmup for the momentum control; no fold uses
  it). Adjusted fields feed `1Day`, raw fields feed `1DayRaw` (raw closes are the traded
  prices behind the half-cent floor and the sub-$1 mask). The ten suspect single-row
  histories (EQR AMBC PSKY IAC SBEV SLE BBBY KLG PEAK WRK) are missing.
- SIP `data/ml-broad` year files 2016-2022 are copied byte for byte (`write_symbol`). A
  symbol with SIP bars passes the family-I `overlap_check` of Tiingo adjusted vs SIP
  closes on 2016-01-04..2022-12-30 (1% on >= 95% of >= 100 sessions) or its Tiingo rows
  are dropped (listed). Amendment (before any return, from the build): `overlap_check` also
  fails a series with more than three one-day ratio jumps, a limit tuned on family I's
  470-session window; on this 1,762-session window one-day bad prints alone exceed it for
  35 same-company series (BAC, CVX, NKE, TJX: at least 99.8% of sessions within 1%). The
  pre-registration states the rule as 1% on 95% only, so the step limit is recorded, not
  applied (`tiingo_panel.overlap_passes`); both failure lists are in `build.json`.
  Second amendment (same build, before any return): the seam ratio is established only when
  more than half of its 20 sessions lie within 1% of it (a median's breakdown point);
  otherwise the Tiingo rows are dropped and listed (`seam_not_established`: APTV, whose
  first SIP sessions of 2016 sit 3.6 times the later level). The stitch multiplies the Tiingo
  adjusted prices by the seam ratio: the median SIP/Tiingo close ratio of the first 20
  overlapping sessions (the ratio at the 2015/2016 seam); the check's own scale and the
  seam ratio are both recorded and their gap is disclosed.
- As pre-registered, Tiingo supplies 2010-2015 only: a symbol without SIP bars has no bars
  after 2015-12-31 (its late-2015 entries have no exit and are untradable; counted).
- Calendar: Tiingo sessions before 2016 (family-I `session_dates`) and the SIP calendar
  from 2016. Membership: `membership_intervals(snapshot years 2010-2015, membership.json)`.
  `build.json` records overlap results, seam ratios and the drops.

## Task 5: coverage and consistency before any return (`scripts/accruals_extended.py
identity`, `coverage`)

- PIT mask = member & identity verified & not excluded entirely (family-H rule on the SIP
  years: a traded close below $1) & not dead (zero-volume stretch + 20 sessions) & not a
  pre-2016 member session whose raw Tiingo close is below $1.
- Coverage per year 2010-2022: members (and snapshot rows), members with bars, identity
  exclusions, members with an accruals value on at least one member session, unmatched
  CIKs, and the mean daily count of mask names with an accruals value.
- Consistency: for every symbol with both a companyfacts table
  (`artifacts/fundamentals/fiscal-tables.json`) and FSDS fiscal years of the same CIK,
  fiscal years are paired by representative accession. A component (net income, CFO,
  assets) agrees when both values are finite and differ by at most 1% of the larger
  magnitude, or both are missing; a year agrees when all three do. The check passes when
  at least 95% of paired years agree. Written to `artifacts/accruals-ext/consistency.json`.
  If it fails, the cause is investigated; an extraction bug is fixed; if no bug explains
  it, no return is computed and the lead is told.
- `docs/accruals-extended-panel-results.md` gets the data, identity, mapping, consistency
  and coverage sections with the results table marked pending, and is committed; only then
  does `run` execute.

## Task 6: trials, controls, summary (`scripts/accruals_extended.py run`, `summarize`)

Method `accruals_ext`; folds by calendar year 2010-2022; `write_variant(per_fold_3x=False)`.
Ranking exactly as family H's trial: percentile over every panel name with a value
(`factor_percentile`, low accruals best), `top_picks(..., 25)`, then `& mask`; the holding
benchmark is restricted to the mask. Trials: `accruals-top25-h63-pit-ext`,
`accruals-top25-h21-pit-ext`. Controls (config `control: true`, not trials): PIT
equal-weight holding at hold 63 and 21; both rules on 2010-2015 only and 2016-2022 only;
both rules unmasked on the current constituents; momentum 126/21 top 10 hold 21 under the
mask (data-source check against family I); and, added for the family-I review finding (c),
both rules ranked among mask names only. Summary: `wave2_summarize(method="accruals_ext",
expected=2, pbo_per_session=True)`; DSR at `ledger_trials() + 2`; PBO not estimable from
two variants. Verdict per the spec: pass = CI low > 0, pooled 3x > 0 and excess > 0;
candidate = pass and DSR >= 0.9. The share of whole-panel picks removed by the mask is
reported per year. `--record` is never run here (the controller records once).

Heavy steps run as `nohup taskset -c 0-3,6-9 ... > tmp/accruals-ext-<step>.log 2>&1 &`
(never cores 4-5: the paper bots).

## Task 7: docs and PR

Results table and disclosures in the results doc, `docs/project-history.md` entry, README
results link. Rebase on master when PR #78 is merged, push `research/accruals-ext`, open
the PR (`Closes #80`).

## Checks

`.venv/bin/ruff check` and `ruff format --check` on touched paths; focused tests
`tests/test_fsds.py tests/test_cik_map.py tests/test_tiingo_panel.py tests/test_tiingo.py
tests/test_long_history.py`.
