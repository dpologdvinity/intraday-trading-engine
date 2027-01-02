# Low accruals on the extended panel 2010-2022 (partially survivorship-reduced), family J: results

Pre-registration: [docs/specs/2026-12-31-accruals-extended-panel-preregistration.md](specs/2026-12-31-accruals-extended-panel-preregistration.md).
Plan: [docs/plans/2026-12-31-accruals-extended-panel.md](plans/2026-12-31-accruals-extended-panel.md).
Issue #80. Code: `hft/ml/fsds.py`, `hft/ml/cik_map.py`, `hft/ml/tiingo_panel.py`,
`scripts/fsds_download.py`, `scripts/accruals_extended.py`, overrides
`configs/accruals-ext-overrides.json`. Data (`data/fsds/`, `data/tiingo/`, `data/tiingo-long/`)
and artifacts (`artifacts/accruals-ext/`) stay local.

**Pre-registered verdict: FAIL.** Both pre-registered trials miss the pass rule: the 98.75% interval of the
excess over point-in-time holding includes zero (hold 63: +182.1 bp per trade, interval -7.2
to +409.9, Sharpe 0.88, DSR 0.56 at 428 trials; hold 21: +52.1 bp, -24.8 to +139.9, Sharpe
0.79, DSR 0.44). The data, identity, mapping, consistency and coverage sections were committed
in the commit "docs(research): family J data, identity, mapping, consistency and coverage
before any return" (originally f0e4105; author time 2026-12-31 21:07 ET, kept by later
rebases) before any long-panel accruals return was computed; the run started after it and
the results were added after.

**Amendment 1 (post-hoc, tradable ranking pool):** hold 63 passes below the gate
(+183.8 bp, interval +42.2 to +358.7,
Sharpe 1.03, DSR 0.75 at 430 trials) and hold 21 fails (interval
-4.1 to +109.5).

The survivorship reduction is weaker than the spec intended. The SPY snapshots list
acquired companies under the acquirer's current ticker, so the 2010-2015 segment is still
largely conditioned on survival to late 2015.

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

DSR at 428 trials (ledger trials + 2, the ledger holding family K's five rows recorded on master while this PR was open; at run time it was 423, which gives the same two-decimal DSR for both trials) for every row; 98.75% moving-block bootstrap interval of the excess over PIT holding; 3x = pooled net at three times the costs; all per trade in bp. PBO is not estimable from two variants (the summary's CSCV value over two columns is not reported).

| row | trades | net | excess | CI low | CI high | 3x | Sharpe | DSR | ledger rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| trial 1: top 25, hold 63 | 38,203 | +552.8 | +182.1 | -7.2 | +409.9 | +515.0 | 0.88 | 0.56 | fail |
| trial 2: top 25, hold 21 | 38,699 | +179.0 | +52.1 | -24.8 | +139.9 | +155.4 | 0.79 | 0.44 | fail |
| control: PIT equal-weight holding, hold 63 (after costs) | 1,200,170 | +359.4 | -11.2 | -11.3 | -11.2 | +325.0 | 0.99 | 0.70 | fail |
| control: PIT equal-weight holding, hold 21 (after costs) | 1,221,536 | +115.7 | -11.3 | -11.3 | -11.2 | +92.1 | 0.84 | 0.51 | fail |
| control: hold 63, 2010-2015 only | 22,998 | +467.0 | +108.6 | -73.6 | +323.5 | +445.5 | 0.97 | 0.27 | fail |
| control: hold 21, 2010-2015 only | 23,081 | +141.7 | +25.5 | -40.7 | +101.0 | +120.3 | 0.86 | 0.19 | fail |
| control: hold 63, 2016-2022 only | 15,205 | +628.9 | +247.4 | -72.6 | +620.3 | +574.5 | 0.86 | 0.22 | fail |
| control: hold 21, 2016-2022 only | 15,618 | +211.3 | +75.2 | -56.3 | +220.3 | +185.4 | 0.79 | 0.18 | fail |
| control: hold 63, unmasked current constituents | 79,385 | +695.1 | +255.3 | +107.5 | +439.1 | +650.2 | 1.28 | 0.94 | pass |
| control: hold 21, unmasked current constituents | 80,435 | +223.2 | +73.6 | +22.0 | +130.7 | +198.4 | 1.18 | 0.89 | pass |
| control: momentum 126/21 top 10 hold 21 (data-source check) | 15,866 | +162.6 | +35.6 | -48.7 | +121.7 | +140.2 | 0.72 | 0.33 | fail |
| control: hold 63, ranked among mask names only | 70,505 | +532.8 | +162.1 | +22.8 | +334.5 | +496.3 | 1.02 | 0.73 | pass |
| control: hold 21, ranked among mask names only | 71,809 | +171.2 | +44.3 | -2.8 | +100.3 | +147.9 | 0.93 | 0.62 | fail |

Excess over PIT holding per calendar year (bp per trade):

| trial | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| accruals-top25-h63 | +203 | +133 | -180 | +544 | -50 | -2 | +296 | -297 | +416 | -53 | +705 | +601 | -2 |
| accruals-top25-h21 | +21 | +31 | -38 | +160 | -20 | -2 | +156 | -107 | +96 | +82 | +142 | +172 | -24 |

Ranking universe (review finding c). The trials rank every panel name with a value, as family H's trial did, and then keep the mask names. Per year, the share of whole-panel picks the mask removes and, as a post-hoc descriptive count (no returns, not a control), why (`scripts/accruals_extended.py picks`, `artifacts/accruals-ext/pick-diagnostic.json`):

| year | removed | no bar that day | bar, not a member | member, masked | names kept per day |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2010 | 12% | 0% | 12% | 0% | 21.8 |
| 2011 | 22% | 0% | 18% | 5% | 19.4 |
| 2012 | 43% | 2% | 40% | 1% | 14.2 |
| 2013 | 45% | 0% | 41% | 4% | 13.8 |
| 2014 | 41% | 0% | 37% | 4% | 14.8 |
| 2015 | 60% | 3% | 56% | 1% | 10.0 |
| 2016 | 50% | 18% | 32% | 0% | 12.5 |
| 2017 | 37% | 11% | 26% | 0% | 15.8 |
| 2018 | 54% | 21% | 33% | 0% | 11.5 |
| 2019 | 60% | 28% | 32% | 0% | 10.1 |
| 2020 | 55% | 30% | 26% | 0% | 11.1 |
| 2021 | 55% | 35% | 20% | 0% | 11.3 |
| 2022 | 64% | 19% | 45% | 0% | 9.1 |

## Reading

- Pre-registered verdict: fail. Per the spec, "the accruals edge is a 2016-2022 artefact and
  the live run falls back to the trend-filtered holding sleeve only". Both point estimates are
  positive, with 3x costs positive, but 11 of the 26 trial-years lose to holding (6 of 13
  at hold 63, 5 of 13 at hold 21) and the intervals include zero.
- The extension years add little: 2010-2015 alone gives +108.6 bp at hold 63 (interval -73.6
  to +323.5).
- The 2016-2022 control also fails here (+247.4 bp, interval -72.6 to +620.3), where family H
  passed on the same years (+293 bp, interval +103 to +542, Sharpe 1.25). The trial ranks
  every panel name with a value and then keeps the members, as family H's trial did. This
  panel holds many names without a bar or outside the index on the day (former members that
  still file 10-Ks, future members in 2010-2015), so the trial keeps 9 to 22 names a day
  instead of 25 (table above), and the interval widens.
- Ranked among mask names only (a control, about 22 names a day), hold 63 passes the ledger
  rule: +162.1 bp, interval +22.8 to +334.5, Sharpe 1.02, DSR 0.73, below the 0.9 gate. Hold 21
  does not (interval low -2.8). Testing that ranking as a trial needs its own
  pre-registration; this document does not change the verdict.
- Survivorship still inflates: the unmasked current-constituent control reaches Sharpe 1.28 and
  DSR 0.94 at hold 63, against 0.88 and 0.56 for the trial.
- Data-source check: momentum 126/21 top 10 hold 21 under the mask gives +35.6 bp (interval
  -48.7 to +121.7, DSR 0.33), in line with family I's +55 bp (-21 to +138) on 2001-2022. The
  Tiingo panel does not change momentum's picture.

## Amendment 1 (post-hoc)

Defined in the pre-registration's Amendment 1 (written 2027-01-01 after the pre-registered trials
ran, committed before this run; artifacts `artifacts/accruals-ext/amendment-1/`). The two new
trials differ from the pre-registered ones in one rule: accruals are set to missing for names
without a bar on the entry day before the percentile. The run also uses the review's data
corrections:

- 7 member years fail identity that passed before: APO 2011-2012, COO 2012, DLTR 2010-2011 and
  JHG 2010-2011. WBA 2010-2014 got an override (Walgreen's holding-company reorganisation).
- 248 symbol-year cells of 25 identity-failed tickers lose their CIK
  (UAL, RTX, BAYRY and others).
- The stricter "ticker candidate, name matches" branch changes no assignment.
- Identity-failed member sessions rise from 22,400 to 24,160. Usable members in 2010-2012 fall
  to 2010 342, 2011 350, 2012 364.
- Consistency is unchanged (99.85%).

The corrections change 2,163 pick cells of the pre-registered
construction (44,158 to 46,321 picks). The tradable pool then
holds 52,955. The remaining gap to 25 names a day comes from
non-members with bars, which the family-H design also ranks and masks.

| year | pick cells changed by the corrections | names a day, pre-registered | after the corrections | tradable pool | share removed by the mask (tradable pool) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2010 | 194 | 21.8 | 22.6 | 22.4 | 8% |
| 2011 | 166 | 19.4 | 20.1 | 20.1 | 20% |
| 2012 | 330 | 14.2 | 15.6 | 15.6 | 38% |
| 2013 | 301 | 13.8 | 15.0 | 15.0 | 40% |
| 2014 | 321 | 14.8 | 16.0 | 16.0 | 36% |
| 2015 | 465 | 10.0 | 11.8 | 11.9 | 53% |
| 2016 | 171 | 12.5 | 13.2 | 15.0 | 40% |
| 2017 | 184 | 15.8 | 16.5 | 16.8 | 33% |
| 2018 | 3 | 11.5 | 11.5 | 15.6 | 38% |
| 2019 | 0 | 10.1 | 10.1 | 14.5 | 42% |
| 2020 | 0 | 11.1 | 11.1 | 15.6 | 38% |
| 2021 | 0 | 11.3 | 11.3 | 18.7 | 25% |
| 2022 | 28 | 9.1 | 9.2 | 13.2 | 47% |

DSR at 430 trials (ledger count + 2, the two pre-registered rows recorded). PBO is not
estimable from two variants. At 430 the pre-registered trials' DSRs stay 0.56 and 0.44.

| row | trades | net | excess | CI low | CI high | 3x | Sharpe | DSR | ledger rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| trial 3: top 25, hold 63, tradable pool | 51,961 | +554.1 | +183.8 | +42.2 | +358.7 | +515.3 | 1.03 | 0.75 | pass |
| trial 4: top 25, hold 21, tradable pool | 52,619 | +175.2 | +48.3 | -4.1 | +109.5 | +151.7 | 0.93 | 0.63 | fail |
| control: PIT equal-weight holding, hold 63 (after costs) | 1,198,470 | +359.1 | -11.2 | -11.3 | -11.2 | +324.7 | 0.99 | 0.70 | fail |
| control: PIT equal-weight holding, hold 21 (after costs) | 1,219,836 | +115.6 | -11.3 | -11.3 | -11.2 | +92.0 | 0.84 | 0.51 | fail |
| control: hold 63, 2010-2015 only | 25,221 | +442.1 | +84.3 | -74.0 | +280.6 | +420.4 | 0.94 | 0.24 | fail |
| control: hold 21, 2010-2015 only | 25,334 | +136.3 | +20.2 | -41.0 | +91.4 | +114.7 | 0.84 | 0.17 | fail |
| control: hold 63, 2016-2022 only | 26,740 | +653.7 | +272.2 | +61.4 | +536.7 | +596.6 | 1.12 | 0.46 | pass |
| control: hold 21, 2016-2022 only | 27,285 | +208.9 | +72.8 | -5.7 | +167.2 | +183.5 | 1.00 | 0.35 | fail |
| control: hold 63, unmasked current constituents | 80,055 | +691.3 | +251.5 | +108.0 | +431.6 | +646.5 | 1.28 | 0.94 | pass |
| control: hold 21, unmasked current constituents | 81,105 | +222.5 | +73.0 | +22.0 | +129.3 | +197.7 | 1.18 | 0.89 | pass |
| control: momentum 126/21 top 10 hold 21 | 15,797 | +162.0 | +35.0 | -50.0 | +121.5 | +139.5 | 0.71 | 0.33 | fail |
| control: hold 63, ranked among mask names only | 79,628 | +514.8 | +144.4 | +13.5 | +305.3 | +478.7 | 1.00 | 0.71 | pass |
| control: hold 21, ranked among mask names only | 80,932 | +163.0 | +36.1 | -7.7 | +88.5 | +139.8 | 0.90 | 0.59 | fail |

Excess over PIT holding per calendar year (bp per trade):

| trial | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| accruals-top25-h63 tradable | +178 | +123 | -181 | +510 | -106 | -20 | +238 | -64 | +356 | -16 | +929 | +439 | -63 |
| accruals-top25-h21 tradable | +16 | +29 | -37 | +168 | -46 | -9 | +87 | -40 | +78 | +35 | +251 | +115 | -26 |

Reading:

- Hold 63 passes the ledger rule below the gate: +183.8 bp per trade,
  interval +42.2 to +358.7, 3x +515.3,
  Sharpe 1.03, DSR 0.75. Per the amendment, this keeps accruals as
  the evidence-tier sleeve in portfolio-v2, with the forward paper record deciding. It is a
  post-hoc pass. It does not turn the pre-registered fail into a pass.
- Hold 21 fails: interval -4.1 to +109.5. 6 of 13
  years lose to holding at hold 63 and 5 of 13 at hold 21.
- The extension years add no significant evidence: 2010-2015 alone fails at both holds
  (hold 63: +84.3 bp, interval -74.0 to +280.6). 2016-2022 alone passes at hold 63 (+272.2 bp,
  interval +61.4 to +536.7), as family H did. The amended result rests on the same years
  family H tested, with a partly survivorship-reduced 2010-2015 added.
- Survivorship still inflates the unmasked current-constituent control: Sharpe 1.28, DSR 0.94.

## Disclosures and limitations

- As pre-registered, Tiingo supplies 2010-2015 only. Members without SIP bars have no bars after
  2015, so 2016-2022 keeps family H's current-constituent coverage, and entries of such names in
  late 2015 have no exit (untradable).
- The trials' whole-panel ranking counts names that cannot be traded that day (no bar), mostly
  in 2016-2022 (11% to 35% of picks). Family H's panel (current constituents only) hardly had
  such names. The pick counts in the table are a post-hoc description, not a trial or control.
- Plan amendments before any return: the overlap rule is the pre-registered 1%/95% rule
  without family I's three-step limit (43 names would otherwise have failed, 35 of them
  same-company series), and a seam must hold a majority of its 20 sessions (APTV dropped).
- Identity: the stricter `same_entity` rule replaces `same_company`, 12 identity and 7
  registrant overrides were set from names and SEC registrant data before any return, and 25
  tickers (89 member years) are excluded. United Technologies is missing from 2010-2015 (the
  snapshot data files it under UAL) and Bank of New York Mellon has no Tiingo history.
- FSDS period ends are month-end rounded. Early 2010 is thin (minimum 16 names with a value on
  a session), because fiscal-2008 10-Ks predate XBRL.
- PBO is not estimable from two variants. The run took 77 s at 1.3 GB RSS; the panel build
  took 3 min at 0.7 GB; the FSDS extraction took 4.6 min at 1.6 GB.
- Survivorship (review finding 2): the 2010-2015 segment is still conditioned on survival to
  late 2015. The SPY snapshots list acquired companies under the acquirer's current ticker
  (Genzyme under SNY, Heinz under KHC, Sprint under TMUS, EMC under DELL, Bard under BDX), so
  those rows fail identity or have no bars. Only 1 of the 123 non-current Tiingo series
  (CPWR) ends before 2015. In 2010, 344 of 421 members are usable (342 after Amendment 1).
  The all-US panel now being downloaded (`data/us-all`, point-in-time listing status) is the
  route to a real fix.
- Delistings inside a hold: `hft/ml/hold21.py` (line 65) drops any trade whose exit open is
  missing, so a delisting during the hold removes the trade from both the trial and the
  benchmark.
- Share classes: GOOG/GOOGL, NWS/NWSA and FOX/FOXA share a CIK and an accruals value, so both
  classes can be picked at once, as in family H.
- The September-30 snapshot is applied to the whole calendar year.
- Residual identity case: the snapshots list old Chubb Corp. under CB for 2010-2015, but CB's
  bars are ACE Limited's (ACE adopted the Chubb name in 2016). Names cannot separate the two,
  so CB is left as in the pre-registered run.
- Optional delisting sources (Massive/Polygon, Alpha Vantage) were not used; the Tiingo
  metadata names were sufficient for the identity rules.
- The controller records the ledger rows; `--record` was not run here. The pre-registered rows
  are recorded; the amendment rows are to be marked post-hoc.
