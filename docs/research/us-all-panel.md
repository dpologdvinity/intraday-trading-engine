# All-US daily panel 2010-2022 (`data/us-all`)

Raw data for machine-learning family L2 of the [January 2027 program](../specs/2026-12-31-ml-program-2027.md):
US common stocks listed at any time from 2010-01-01 to 2022-12-31, delisted names included, as
Tiingo end-of-day parquet files. Tracking issue: #85. This is a data job. It makes no research
claim and computes no returns. The data is git-ignored; this page records how it was built, what
it holds and where it is weak.

**The panel is survivorship-reduced, not survivorship-free.** It holds 4,277 delisted names (52% of
the files), but Tiingo has no ticker or no prices for many delisted names, and it serves only the
latest holder of a reused ticker. The share of delisted names that is missing is largest for
2010-2014. See [Known weaknesses](#known-weaknesses) before drawing conclusions from early years.

## What is in `data/us-all/`

| File | Content |
| --- | --- |
| `<TICKER>.parquet` | Daily bars of one name, exactly as Tiingo returned them (`hft.ml.tiingo.PRICE_SCHEMA`). Named by the Tiingo ticker (`BRK-B`), not the repo's dotted form (`BRK.B`). |
| `manifest.json` | One entry per stored file: rows, first and last date, sha256, fetch time, Tiingo exchange and listing span; plus `skipped` and `failed` names and the requested window. The only reliable file list. |
| `universe.json` | Every US-listed stock the sources show: type, exchange, IPO and delisting dates with their sources, flags, `in_panel`. Built by `hft/ml/us_universe.py`. |
| `audit.json` | Per-file facts: rows in the window, last traded date, stale tail, gaps, trading after delisting, hidden history. |
| `summary.json` | Counts by exchange, type, listing decade, delisting status and failures; audit totals; snapshot coverage. |
| `supported_tickers.parquet` | Tiingo's ticker list at download time. Not a price file: always list files through the manifest. |

Bars run from 2009-01-02, one year before the window so that 2010 features have a lookback, to
2022-12-30. Nothing after 2022-12-31 is on disk, so the 2023-2024 holdout and later years stay
unread by construction. Extending the panel needs its own universe, because names listed after
2022 are not in this one (`--end` with `--refresh` re-downloads the same names).

Columns: `open high low close volume` are as traded (not split adjusted). `adjOpen` to
`adjVolume` are split and dividend adjusted as of the download date, 2026-12-31, so they include
corporate actions after 2022 (AAPL on 2014-06-05: close 647.35, adjClose 20.24). `divCash` and
`splitFactor` are the daily events. Use raw `close` for price-level rules and cost floors, and
adjusted prices only through ratios.

## Sources

| Source | Used for | Requests | Cache |
| --- | --- | --- | --- |
| Tiingo `supported_tickers` | which tickers exist, exchange, first and last date per row; all prices | 1 list, 17 probes, a 40-name smoke run, 8,477 price requests, paced at 2 per second | `data/us-all/` |
| Massive (ex Polygon.io) `/v3/reference/tickers` | security type, CIK, composite FIGI, primary exchange, delisting time | 14 pages active, 24 pages delisted, 1 types call, 3 probes; 12 s apart | `data/massive/` |
| Alpha Vantage `LISTING_STATUS` | listings at 2010-01-04 and each year end 2010-2022; the delisted list | 16 of the 20 allowed in 24 h | `data/alphavantage/` |

Alpha Vantage refuses dates before 2010-01-01 ("Invalid data parameter"), so 2009-12-31 was tried
once, rejected and replaced by 2010-01-04. Massive returns one record per ticker: no ticker is in
both its active and its delisted list, so ticker reuse cannot be read from Massive.

Massive type codes seen (`OS` never appeared; 6,728 delisted records have no type):

| List | Codes and counts |
| --- | --- |
| Active, 13,257 | ETF 5,665, CS 5,269, PFD 417, WARRANT 405, ADRC 376, FUND 327, UNIT 294, SP 153, RIGHT 118, ETS 106, ETV 90, ETN 37 |
| Delisted, 23,862 | CS 6,776, none 6,728, SP 2,016, WARRANT 1,925, PFD 1,837, ETF 1,794, UNIT 1,166, RIGHT 397, INDEX 396, ADRC 318, FUND 241, ETN 214, ETS 27, ADRP 15, ETV 7, ADRR 5 |

## Universe rules

1. **Candidate.** A Tiingo row with asset type Stock and currency USD whose span overlaps
   2010-01-01..2022-12-31 (43,155 such rows in the list; 33,720 tickers overlap the window).
2. **US listing.** Keep the ticker when its Tiingo exchange is NYSE, NASDAQ, NYSE ARCA, NYSE MKT,
   AMEX, BATS, NYSE NAT or blank, or when Alpha Vantage shows a US-exchange stock at a snapshot or in
   its delisted list, or when Massive has a delisted common-stock record on a US exchange. The last
   two rescue names Tiingo now labels OTC because they left an exchange (432 panel names, flag
   `listing_via_reference_sources`). An active Massive record alone never rescues a name: it has no
   listing date and may belong to a later holder of the ticker.
3. **Type.** In order: the Massive code for the ticker (dashes become dots, `ABR-P-A` becomes
   `ABRpA`); the spelling of the ticker (`-P-` preferred, `-WS` warrant, `-W` when issued, `-U` unit,
   `-R` right, test symbols, bond coupons, a SPAC `U/W/R` suffix on a known four-letter root); Alpha
   Vantage's ETF label; the security name (`6.0% Notes Due`, `WTS EXP`, `SPONSORED ADR`); else
   `unknown`. With several Massive codes for one ticker, `CS` wins. Of the 4,624 names left out, 4,209
   were typed by Massive, 305 by ticker spelling and 110 by name.
4. **Panel.** Type `CS` or `unknown` stays (an unknown type is no evidence either way). Everything
   else stays in `universe.json` with `excluded: type:<kind>`. A name whose price series belongs to
   an ETF or fund that later took the ticker is excluded as `served_other_asset` (4 names).
5. **Delisting.** The date of the holder whose prices Tiingo serves. Chosen in the order Massive
   `delisted_utc`, Alpha Vantage `delistingDate`, Tiingo's last date (when before 2026-12-01). A date
   before the served row starts belongs to an earlier holder and is kept in
   `delisting_earlier_holder`, never chosen. While Tiingo still lists the served row as trading, only
   Massive can mark it delisted. All candidates are kept in `delisting_candidates`.
6. **IPO date.** Alpha Vantage's IPO date of the served holder (the latest one not after the served
   row's start plus 30 days), else Tiingo's first date.

## Counts

| Step | Names |
| --- | --- |
| Universe (US-listed stocks any source shows, window 2010-2022) | 13,101 |
| Left out by type: warrant 1,143, unit 994, preferred 938, ADR 508, structured product 378, ETF/ETN/fund 233, right 151, when-issued 139, note 67, test 66, other 7 | 4,624 |
| Panel: common stock 7,626 plus unknown type 851 | 8,477 |
| Stored as files (15.6 million rows, 0.92 GB) | 8,249 |
| Tiingo served no rows: earlier holder hidden or served row outside the window 178, listed without prices 49, HTTP 404 1 | 227 + 1 |
| Failed | 0 |
| `verify` | 8,249 files, 0 problems |

Stored names by exchange (Tiingo's label, or the US listing found by Alpha Vantage or Massive):

| NASDAQ | NYSE | AMEX | NYSE MKT | BATS | NYSE ARCA | NYSE NAT | blank | OTC or Pink |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5,090 | 2,869 | 157 | 110 | 6 | 2 | 1 | 11 | 3 |

Stored names by decade of first listing: 1960s 9, 1970s 79, 1980s 476, 1990s 1,611, 2000s 1,520,
2010s 2,749, 2020s 1,805.

Delisting of the stored names: 4,277 delisted (51.9%): 2,724 by 2022-12-31, 1,551 in 2023-2026, 2 without
a date; 3,972 still listed at the 2026-12-31 list date. The 2,616 files whose last traded bar lies
more than 30 days before 2022-12-31 are the names that stopped trading inside the window.

What share of the names listed on a date has bars near that date (names Alpha Vantage lists at the
snapshot, in the panel, with a stored bar within 10 days):

| 2010-01 | 2010-12 | 2012-12 | 2014-12 | 2016-12 | 2018-12 | 2020-12 | 2022-12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 94.7% | 94.6% | 94.4% | 94.6% | 94.7% | 95.4% | 96.6% | 97.3% |

All 14 snapshots are in `summary.json`. The missing 3-6% are the hidden earlier holders and the names
without prices below.

## Known weaknesses

1. **Tiingo hides the earlier holder of a reused ticker.** For a ticker used by two companies the
   supported list has one row each, but the price endpoint returns only the row that ends last
   (probed on MON, AAC and ACB, then tested on the whole panel). 412 panel names have such a
   hidden row (`tiingo_history_shadowed`); of the 235 stored ones, 234 lack the earlier holder's bars.
   Monsanto is not in the panel: the file `MON` holds Monument Circle Acquisition from 2021-03-16. 179 names have a
   served row that lies outside the window; 178 returned no rows (American Addiction Centers under
   `AAC`) and the exception, WNS, returned its full history. `audit.json` says per file whether the hidden
   history is present (`hidden_history_present`).
2. **Tiingo has no ticker for many delisted names, mostly before 2015.** Massive lists these
   common-stock delistings on US exchanges in the window; Tiingo has a ticker for the share shown
   (renames, closed-end funds typed `CS`, SPAC shells and when-issued lines are counted as missing,
   so the true loss is smaller):

   | Year | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
   | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
   | Massive records | 148 | 107 | 150 | 158 | 140 | 157 | 230 | 352 | 340 | 363 | 338 | 473 | 517 |
   | With a Tiingo ticker | 23 | 27 | 17 | 46 | 52 | 103 | 131 | 283 | 290 | 211 | 196 | 251 | 367 |

   Alpha Vantage cannot show this gap: all of its US stocks have Tiingo tickers, its delisting dates equal
   Tiingo's last date for 99% of names with both, and its delisted list holds only 40-143
   delistings a year before 2014. Treat 2010-2014 results with extra care.
3. **Some names are listed without prices.** 49 delisted names (for example ABDC, AVYA, BENE)
   have Tiingo metadata but an empty price series, also without date limits. 37 stored files
   hold fewer than 5 rows (`suspect_short_history` in `summary.json`), and one file (PCAP) has no bar
   inside the window.
4. **Stale tails.** After a delisting Tiingo keeps writing zero-volume rows at the last close: 706
   files have at least 5 such rows, 51,763 in total (median 9, 151 files with 60 or more, longest
   2,225). ACS, acquired in February 2010, has 258 of them. Raw files are not trimmed. Use
   `last_volume_date` from `audit.json` as the last real trade.
5. **Exchange delisting is not the end of trading.** 256 names keep trading (volume above zero) after
   their delisting date, all dated by Massive: they moved to OTC markets (Silver Bull Resources 2015,
   Provectus 2016). For an exchange-listed universe cut such a series at `delisted_date`.
6. **Delisting dates disagree often.** `delist_date_conflict` marks 1,295 panel names: exchange delisting
   versus the end of OTC trading, stale tails, and reused tickers. Massive's date was the true last
   trade in the cases checked (ACS, AACC, AATI); Alpha Vantage's and Tiingo's dates are the end of the
   stale tail. Massive decided 3,908 of the 4,354 dated delistings in the panel.
7. **Unknown types.** 851 panel names have no type: 451 have a Massive record without a type, 400 no
   Massive record. Most are genuine delisted common stocks (117 bankruptcy tickers ending in `Q`, pre-2014
   names), but a few are notes or preferreds with odd tickers. ADRs are left out (508).
8. **Listing evidence is thin for some names.** 159 panel names rest on Tiingo's own US exchange label
   alone; 432 come from Massive delisted records on US exchanges (their Tiingo label is OTC).
9. **Gaps and adjustments.** 248 files have a gap of more than 30 calendar days. `adj*` columns embed
   corporate actions up to 2026-12-31.

## Flags in `universe.json`

| Flag | Meaning | Panel names |
| --- | --- | --- |
| `type_unknown` | no Massive, spelling, Alpha Vantage or name evidence of the type | 851 |
| `delist_date_conflict` | delisting candidates differ by more than 10 days, or contradict Tiingo's status | 1,295 |
| `ticker_reuse_suspected` | any sign of two holders: several Tiingo rows, name change, relisting, earlier-holder delisting | 838 |
| `ticker_reuse_likely` | overlapping Tiingo rows, a delisting followed by a later listing, or a delisting before the served row | 454 |
| `massive_name_mismatch` | Massive's name differs from Alpha Vantage's latest name (renames included) | 422 |
| `tiingo_history_shadowed` | a Tiingo row in the window is hidden behind the served row | 412 |
| `tiingo_multi_row` | more than one Tiingo row in the window | 360 |
| `av_relisted` | Alpha Vantage lists a delisting and a later active snapshot | 191 |
| `tiingo_served_outside_window` | the served row does not overlap the window | 179 |
| `tiingo_rows_overlap` | two Tiingo rows overlap by more than 7 days | 170 |
| `av_name_change` | Alpha Vantage names differ across snapshots | 129 |
| `listing_via_reference_sources` | US listing shown only by Alpha Vantage or Massive | 432 |
| `exchange_blank` | Tiingo gives no exchange | 21 |
| `type_conflict` | Massive says common stock, Alpha Vantage says ETF (or the reverse) | 4 |
| `massive_record_before_window` | the Massive record was delisted before 2010 | 33 |

A renamed company (Facebook to Meta) looks like a name change but not like reuse; `ticker_reuse_likely`
is the stricter flag.

## Using the panel

```python
import json
from pathlib import Path
import pyarrow.parquet as pq

root = Path("data/us-all")
manifest = json.loads((root / "manifest.json").read_text())
universe = json.loads((root / "universe.json").read_text())["symbols"]
audit = json.loads((root / "audit.json").read_text())["symbols"]

for ticker, entry in manifest["symbols"].items():
    meta, facts = universe[ticker], audit[ticker]
    if meta["type"] != "CS" or "ticker_reuse_likely" in meta["flags"]:
        continue  # stricter filters are the reader's choice
    bars = pq.read_table(root / entry["file"])
    # trim the stale tail: keep dates up to facts["last_volume_date"]
    # exchange-listed only: keep dates up to meta["delisted_date"] when it is set
```

To join with panels that use the repo's dotted symbols (`data/tiingo`, `data/ml-broad`), map
`BRK.B` to `BRK-B` (`hft.ml.tiingo.tiingo_ticker`).

## Resume, verify and refresh

All commands run from the repo root. Keys come from the environment, so load them in a subshell.

```bash
( set -a; . ./.env; set +a; .venv/bin/python scripts/us_all_download.py sources )   # Massive, Alpha Vantage, Tiingo lists
.venv/bin/python scripts/us_all_download.py universe                                 # offline merge into universe.json
( set -a; . ./.env; set +a; nohup taskset -c 0-3,6-9 .venv/bin/python scripts/us_all_download.py download > tmp/us-all-download.log 2>&1 & )
.venv/bin/python scripts/us_all_download.py verify                                   # files against the manifest
.venv/bin/python scripts/us_all_download.py audit                                    # audit.json and summary.json
```

`download` is resumable. A name with a manifest entry and a file is never requested again, failed
names are retried, and a name Tiingo answered with no rows is settled (`--retry-skipped` asks again).
A burst of rate-limit errors pauses ten minutes instead of filling the manifest with failures. Tiingo
requests never exceed two per second. A different `--start` or `--end` is refused unless `--refresh` is
given; a refresh forgets every entry first, so an interrupted or partly failed refresh is finished by
running the same command again without `--refresh`.

Rerunning `sources` reuses every cached file. Add `--refresh-tiingo` for a new ticker list, or delete a
cached Massive or Alpha Vantage file to fetch it again; Alpha Vantage is limited to 20 requests per 24
hours by `data/alphavantage/requests.json`. After a new `sources` run, `universe` rebuilds
`universe.json`; compare `panel_symbols` with the manifest before downloading more.
