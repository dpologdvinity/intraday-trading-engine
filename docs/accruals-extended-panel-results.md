# Low accruals on the extended, survivorship-reduced panel 2010-2022 (family J): results

Pre-registration: [docs/specs/2026-12-31-accruals-extended-panel-preregistration.md](specs/2026-12-31-accruals-extended-panel-preregistration.md).
Plan: [docs/plans/2026-12-31-accruals-extended-panel.md](plans/2026-12-31-accruals-extended-panel.md).
Issue #80. Code: `hft/ml/fsds.py`, `hft/ml/cik_map.py`, `hft/ml/tiingo_panel.py`,
`scripts/fsds_download.py`, `scripts/accruals_extended.py`, overrides
`configs/accruals-ext-overrides.json`. Data (`data/fsds/`, `data/tiingo/`, `data/tiingo-long/`)
and artifacts (`artifacts/accruals-ext/`) stay local.

**Status: the data, identity, mapping, consistency and coverage sections below were written
and committed before any long-panel accruals return was computed. The results table is
pending.**

## Data

### Fundamentals: SEC Financial Statement Data Sets (FSDS)

- 56 quarterly zips 2009q1..2022q4, 4.14 GB, downloaded with the `SEC_EDGAR_USER_AGENT`
  User-Agent at one request per second; `data/fsds/raw/manifest.json` records url, sha256,
  size, last-modified and fetch time. 2009q1 holds headers only (the XBRL phase-in starts with
  periods after June 2009).
- Kept: 71,677 `10-K` submissions (no 10-K/A, 10-KT) and 872,613 facts: the six
  `hft.ml.fundamentals.CONCEPTS` alias sets (a superset of the three accruals components, so
  the representative-filing choice sees the same facts as the companyfacts extraction),
  us-gaap version, USD, consolidated (`coreg` empty), undimensioned (`segments` empty), four
  quarters for flows and instants for assets. 57 rows of 2022q4 `num.txt` whose quoted
  `segments` value holds tab characters were skipped and counted (dimensioned facts, excluded
  by the rules anyway); any other malformed row raises. Extraction: 4.6 min, 1.6 GB max RSS.
- Fiscal tables per CIK come from `hft.ml.fundamentals.fiscal_table` unchanged
  (representative filing = earliest 10-K per fiscal year by filed then accession, per-filing
  alias resolution, 10-day 52/53-week merge); usable from the second session after `filed`;
  548-day staleness. FSDS rounds period ends (`ddate`) to the nearest month end, unlike the
  exact companyfacts `end`: this shifts the staleness cut-off by at most about 15 days and
  does not affect which filing represents a fiscal year.

### Prices: Tiingo 2009-2015 stitched to SIP 2016-2022 (`data/tiingo-long`)

- Symbols: the union of the 493 current constituents with SIP bars and the 507 accepted
  2010-2015 SPY-snapshot member tickers, 663 names. Tiingo rows 2009-01-01..2015-12-31 exist
  for 571 of them (1,762 sessions, no stray dates); 2009 is warmup for the momentum control.
  Missing from Tiingo: ATGE, AXA, BAT, BIG, BK, BMC, CEIX, IGT, KOCH, MNK, MRK.DE, NTCO, SIE,
  SKG, SMSN, SRSQ, TLAB, VSCO, WFR (Bank of New York Mellon has no `BK` file and its `BNY`
  history fails the overlap check). Suspect single-row histories in the union, treated as
  missing: BBBY, EQR, IAC, KLG, PEAK, PSKY, WRK.
- Returns use Tiingo's split- and dividend-adjusted fields times the seam ratio; Tiingo's raw
  (unadjusted) closes are the traded prices behind the half-cent cost floor and the sub-$1
  member-session mask (`load_bars` derives the factor from the `1DayRaw` rows; tested).
- Overlap rule on 2016-01-04..2022-12-30, as pre-registered: the Tiingo/SIP close ratio within
  1% of its level on at least 95% of at least 100 sessions. Failures (Tiingo rows dropped, SIP
  bars kept): BNY, COR, DD, DOC, FRT, IFF, JCI, SMCI. Plan amendment made before any return:
  family I's `overlap_check` also limits one-day ratio jumps to three, tuned on a 470-session
  window; on this 1,762-session window one-day bad prints alone exceed it for 35 same-company
  series (BAC, CVX, NKE, TJX: at least 99.8% of sessions within 1%), so that limit is recorded
  (43 names, `build.json`) and not applied.
- Seam: the Tiingo prices are scaled by the median SIP/Tiingo ratio of the first 20 common
  sessions of 2016. A seam is established when more than half of those sessions lie within 1%
  of it; APTV's is not (its first SIP sessions of 2016 sit 3.6 times the later level) and its
  Tiingo rows are dropped (second amendment, before any return). For the 439 stitched names the
  seam ratio differs from the check's level by a median 0.01%, a 95th percentile 0.11% and at
  most 0.94% (slow drifts between the two sources' dividend adjustments; the seam ratio is the
  local one).
- Written: 611 symbols, of which 439 have Tiingo and SIP rows, 123 Tiingo rows only and 49
  SIP rows only.
- As pre-registered, Tiingo supplies 2010-2015 only. A name without SIP bars (not a current
  constituent) has no bars after 2015-12-31, so its late-2015 entries have no exit and are
  untradable, and the 2016-2022 segment keeps family H's coverage (current constituents only).

### Membership

2010-2015: the accepted rows of the September-30 SPY holdings snapshots, member for the whole
calendar year (changes inside a year are up to 12 months late), with the family-I acceptance
rule. 2016-2022: `data/ml-broad/membership.json` (Wikipedia). Family-H exclusions: EXE and SN
excluded entirely (a SIP traded close below $1); 277 member sessions masked as dead bars
(zero-volume stretches plus 20 sessions); pre-2016 member sessions whose raw Tiingo close is
below $1 are masked.

## Identity (review finding a)

Each (ticker, member year) with Tiingo bars is checked: the member's snapshot company name
against Tiingo's metadata name for the ticker (`data/tiingo/meta.json`), then through the SEC
registrant (a CIK whose 10-K filing-time names match the member name in year-1..year+1 and
also carry the Tiingo name: a rename keeps the CIK), then through a committed override. The
name rule `same_entity` removes generic industry words before comparing; family I's
`same_company` accepts any shared word of three letters and so matches Symbol Technologies
with Zebra Technologies, Reynolds American with British American Tobacco and Tribune Media
with Nexstar Media Group (tests). SIP years (2016-2022) keep family H's rules.

| member years with Tiingo bars | by name | same registrant | override | failed |
| ---: | ---: | ---: | ---: | ---: |
| 2,293 | 2,067 | 88 | 49 | 89 |

Failed (masked; 22,400 member sessions), 25 tickers: the member is an acquired company listed
under its acquirer's ticker, a mislabelled snapshot row, or a reused ticker. UAL (United
Technologies mislabelled as UAL; the bars are United Airlines'), BAYRY (Monsanto / Bayer), RTX
(Raytheon and Rockwell Collins; the bars are United Technologies'), BTI (Reynolds American),
AZN (Alexion), SNY (Genzyme), ENB (Spectra Energy), TAK (Baxalta), TEVA (Watson), AMD (Xilinx),
LVMUY (Tiffany), GIL (Hanesbrands), KMTUY (Joy Global), HPE (Juniper), OVV (Newfield), AIQUY
(Airgas), GPN (Total System Services), FANG (QEP Resources), TDY (FLIR), BMO (Marshall &
Ilsley), TRP (Columbia Pipeline), UNFI (Supervalu), CPWR (Compuware; the ticker now belongs
to Ocean Thermal Energy), MRVL (QLogic), RAND (Monster Worldwide; now Rand Capital).

Identity overrides (names and SEC registrants only, decided before any return, ranked by
snapshot weight): GOOGL 2010-2014 (Alphabet is Google's 2015 holding-company successor), SLB
2010-2015 (Schlumberger renamed), APA 2010-2015 (Apache's 2021 holding company), PNC 2010 and
LUMN 2010 (a glued snapshot name; CenturyLink renamed), ELV 2015 (Anthem renamed), BXP
2010-2015, GEN 2010-2015 (Symantec), BFH 2014-2015 (Alliance Data Systems), ATI 2010-2014
(Allegheny Technologies), CPPRQ 2010-2013 (J.C. Penney) and RVTY 2010-2015 (PerkinElmer).
Every entry and its reason is in `configs/accruals-ext-overrides.json`.

## CIK mapping

One CIK per (symbol, year) feeds the accruals matrix, so a reused ticker never mixes two
registrants' filings in one year. Order: override; a ticker candidate (the companyfacts 8-K
table, then SEC `company_tickers.json`, fetched once) whose 10-K filing-time name in
year-1..year matches the member name; a ticker candidate that filed in the window and carries
the name on another filing (a rename); for Wikipedia years, whose names are current names, a
ticker candidate with a 10-K in the window (family H's mapping); otherwise the unique
best-scoring name match, which must score at least 0.9 (below it the winners were wrong on the
real data: Range Resources to Ranger Gold, Phillips 66 to Phillips-Van Heusen, Welltower to
Well Power). A member year with several names (acquired companies under the acquirer's
ticker: Exxon, Pioneer and Denbury under XOM) keeps the names that match the bars' entity.
Non-member years use the symbol's companyfacts CIK when its FSDS names match, else its latest
member-year CIK. Registrant overrides: PNC 2010, LUMN 2010, ATI 2010-2014, WBD 2010-2015
(Discovery), CTRA 2014-2015 (Cabot Oil & Gas), NLSN 2013-2014 and APA 2016-2021 (Apache).

| CIK decision (all 6,409 member years) | member years |
| --- | ---: |
| override | 23 |
| ticker candidate, name matches | 4,907 |
| ticker candidate, name on another filing | 92 |
| ticker candidate with a 10-K in the window (Wikipedia years) | 80 |
| best name match (score >= 0.9) | 1,014 |
| tied best names, one filed inside the year | 6 |
| unmatched: ambiguous | 15 |
| unmatched: weak name match (< 0.9) | 110 |
| unmatched: no matching 10-K name | 162 |
| total | 6,409 |

Most unmatched member years with bars lose no data: the registrant has no FSDS 10-K in the
window (the 2010 rows of companies whose first XBRL 10-K came in 2011, spin-offs and listings
in their first year). The per-year "mapping gap" column counts the ones where a registrant the
ticker maps to in another year did file in the window (data lost); LIN 2016-2017 and VTRS 2016
inherit Praxair's and Mylan's index history and are left unmatched, as in family H.

## Consistency check (before any return)

For every symbol with a companyfacts table (`artifacts/fundamentals/fiscal-tables.json`) and
FSDS fiscal years of the same CIK, fiscal years are paired by representative accession; a
component (net income, CFO, assets) agrees within 1% of the larger magnitude or when both are
missing, and a year agrees when all three do.

| paired fiscal years | agreeing | share | net income | CFO | assets | result |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4,091 | 4,085 | 99.85% | 99.85% | 99.95% | 100.00% | pass (>= 95%) |

Unpaired companyfacts years: 1,901 were filed after 2022q4 (outside the data sets), 17 were filed by 2022 without an FSDS fiscal year, 0 had another representative accession. Symbols whose companyfacts CIK has no FSDS 10-K (a registrant created after 2022 or a recent listing): APO, BG, BLK, CEG, CRH, FERG, GEHC, GEV, RDDT, SN, SNDK, SOLV, SW, TKO, VLTO, XOM.

The six disagreements: CRL 2015; ETR 2018; EXE 2021; IBKR 2014; MGM 2013; VTRS 2019 (net income attributable to the parent in one source and including noncontrolling interests in the other, and two shell-company rows with zero or missing values).

## Coverage (before any return)

Members: tickers with a spell in the year (2010-2015 also the snapshot's company rows);
with bars: at least one bar in the year; usable: at least one bar on a mask session;
with accruals: at least one mask session with a bar and an accruals value; identity
failures and unmatched CIKs as above; daily: the mean number of mask names with a bar and
with a bar and an accruals value per session, and the minimum of the latter.

| year | snapshot rows | members | with bars | usable | with accruals | identity failed | unmatched CIK | mapping gap | daily mask names | daily with accruals | min daily with accruals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2010 | 500 | 421 | 360 | 344 | 265 | 16 | 73 | 0 | 344.0 | 212.8 | 16 |
| 2011 | 500 | 424 | 368 | 353 | 347 | 15 | 2 | 0 | 351.6 | 318.9 | 266 |
| 2012 | 499 | 429 | 380 | 366 | 360 | 14 | 2 | 0 | 365.0 | 348.4 | 338 |
| 2013 | 500 | 431 | 386 | 372 | 360 | 14 | 2 | 1 | 371.5 | 357.0 | 350 |
| 2014 | 503 | 435 | 392 | 378 | 365 | 14 | 3 | 0 | 377.0 | 360.9 | 356 |
| 2015 | 505 | 444 | 407 | 391 | 378 | 16 | 5 | 2 | 390.0 | 374.4 | 369 |
| 2016 | - | 533 | 347 | 347 | 334 | 0 | 4 | 2 | 340.0 | 326.1 | 313 |
| 2017 | - | 533 | 368 | 368 | 355 | 0 | 3 | 1 | 357.7 | 339.0 | 330 |
| 2018 | - | 529 | 380 | 380 | 364 | 0 | 2 | 0 | 371.9 | 355.2 | 346 |
| 2019 | - | 530 | 398 | 398 | 386 | 0 | 2 | 1 | 385.4 | 370.8 | 360 |
| 2020 | - | 522 | 409 | 409 | 399 | 0 | 2 | 0 | 403.5 | 388.1 | 384 |
| 2021 | - | 524 | 418 | 418 | 410 | 0 | 0 | 0 | 414.6 | 404.8 | 388 |
| 2022 | - | 522 | 432 | 432 | 427 | 0 | 0 | 0 | 423.7 | 417.6 | 409 |

Mapping gaps (data lost): ABBV 2013, DOW 2019, KHC 2015, LIN 2016, LIN 2017, TGNA 2015, VTRS 2016.

2016-2022 member counts include the members without SIP bars (names that left the index before 2026 and are not current constituents); as pre-registered they have no bars after 2015, so those years keep family H's coverage.

2010 is thin early in the year: FSDS holds almost no 10-K for fiscal 2008, so until the
fiscal-2009 10-Ks of the largest filers arrive (February-March 2010) few names have a value
(minimum 16 names on a session); the ranking needs at least 5 names per session.

## Ranking universe (review finding c)

As family H's trial: the accruals percentile is computed over every panel name with a value
on the session (members and non-members), the lowest 25 are picked and the pick is then
restricted to the mask (`picks & mask`; the holding benchmark is restricted to the mask too).
The share of whole-panel picks that the mask removes, per year, is reported with the results;
a control ranks among mask names only.

## Results

PENDING: computed only after this document is committed.
