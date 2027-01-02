# Insider open-market purchases on the broad universe: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evaluate the eight pre-registered insider-purchase variants (rules A, B, C at holds 21/63) on the 493-name universe, development years 2016-2022, and record the result.

**Architecture:** The SEC bulk Form 3/4/5 data sets (cached zips) become a per-filing event table; EDGAR submissions supply Form 4 acceptance times; rule filters produce pick matrices; the existing event pipeline (`hft.ml.earnings_broad.evaluate_variant`, hold-h matrices) and the wave-2 scorer write artifacts, ledger rows and the PBO. One CLI drives download, counts, run and summarize.

**Tech Stack:** Python 3.12, numpy, pyarrow (TSV parsing via `pyarrow.csv`), zipfile; `hft.ml.earnings` (EdgarClient, `download_filings` extended to form `4`), `hft.ml.earnings_broad` (`load_sessions`, `resolve_sessions`, `day0_index`, `evaluate_variant`), `hft.ml.hold21.hold_matrices`, `hft.ml.wave2`; pytest with synthetic zips and fake clients.

**Spec:** `docs/specs/2026-12-28-insider-purchases-preregistration.md` (read it first, including the builder-check answers; every value below comes from it).

## Global Constraints

- Development entries 2016-2022 only (`load_bars(root, symbols, "development")`; `evaluate_variant` refuses later bars); exits after the last development session invalid; holdout/test never read.
- Data: zips 2013q1-2022q4 at `data/insider/raw/<yyyy>q<n>_form345.zip` (already being cached; manifest `data/insider/manifest.json` with sha256 per zip and download date); events `data/insider/events.parquet`; Form 4 acceptance times `data/earnings/edgar-form4-broad.parquet` (schema of `edgar-8k-broad.parquet`; `form == "4"` rows only, never `4/A`); prices `data/ml-broad`, calendar `data/ml` checked identical (`resolve_sessions`).
- Issuer match by ISSUERCIK against the universe symbol's CIK from the SEC ticker map (the `cik` column of `edgar-8k-broad.parquet`, most frequent per symbol); 0 skipped expected.
- Qualifying purchase (rule A base): DOCUMENT_TYPE `4`; a NONDERIV_TRANS line with TRANS_CODE `P`, TRANS_ACQUIRED_DISP_CD `A`, TRANS_PRICEPERSHARE > 0; FILING_DATE − TRANS_DATE ≤ 30 days; the filing has ≥ 1 REPORTINGOWNER whose RPTOWNER_RELATIONSHIP contains `Officer` or `Director`; qualifying owners = all such owners (RPTOWNERCIK); value = Σ qualifying P/A lines' shares × price; any P/A line qualifies the filing (no net-buy test); one filing = one event; same issuer same day 1 → one pick; different days → overlapping cohorts.
- Event time = Form 4 `acceptance_ns`; day 0 = first session whose close is strictly after it (`day0_index`); entry = day0 + 1; a filing without an acceptance record is dropped and counted; > 1% dropped → stop (`counts` prints the share).
- Rule B: per owner CIK at the same issuer, classifiable iff ≥ 1 open-market trade (`P` or `S`) in EACH of the three preceding calendar years (from events 2013+); routine iff those include a trade in the current purchase's calendar month in each of the three preceding years; opportunistic otherwise; unclassifiable owners excluded from B; a filing is in B iff ≥ 1 qualifying owner is opportunistic.
- Rule C (on the A set): (i) filing value ≥ 100,000; (ii) cluster = ≥ 2 distinct qualifying owner CIKs across ≥ 2 distinct filings of the issuer whose day 1 lie within 5 sessions; the later filing's day 1 is the entry; no value threshold.
- Variants (8): `insider-A-h21`, `insider-A-h63`, `insider-B-h21`, `insider-B-h63`, `insider-C-value-h21`, `insider-C-value-h63`, `insider-C-cluster-h21`, `insider-C-cluster-h63`; configs `{"method": "insider", "rule": "A"|"B"|"C-value"|"C-cluster", "hold": 21|63, "universe": "broad"}`. Controls (`control: True`): `insider-control-any4-h21` (every original Form 4 of a universe issuer, one event per filing, same collapse), `insider-control-sales-h21` (TRANS_CODE `S`, disposed, qualifying owners, same filters).
- Costs via the harness (5 bp default half-spread outside the ML universe, half-cent floor, +1 bp; 3x both sides). Scorer: `write_variant(..., hold=<hold>, per_fold_3x=False)`, `wave2_summarize(method="insider", expected=8, pbo_per_session=True)`; ledger rule-row layout, idea cell `insider <id> <name>`, signal `sleeve`, broad marker; `--record` once.
- Repo rules: ruff 100 columns, docstrings, no secrets, no absolute home paths, Conventional Commits, no Co-Authored-By; tests need no network/market data; `taskset -c 0-3,6-9`; never touch the live bots.

## Review Focus

1. A Form 4 whose SUBMISSION row says DOCUMENT_TYPE `4/A` must never become an event even if its lines qualify; pinned in Task 1 (`test_amendments_are_never_events`).
2. A joint filing with one Officer and one ten-percent-owner trust must qualify once, with the owner set containing only the Officer, and must count as ONE filing for clusters; pinned in Task 1 (`test_joint_filing_owner_set`) and Task 3 (`test_cluster_needs_two_filings`).
3. The routine classification must look only at trades dated before the current purchase's filing (no look-ahead through later-year trades); pinned in Task 3 (`test_routine_uses_only_prior_years`).
4. A filing accepted after 16:00 ET maps to day 0 = next session and entry two sessions later; one accepted at 09:00 ET maps to day 0 = that day and entry next open; pinned in Task 3 via `day0_index` reuse (`test_entry_timing_matches_earnings_convention`).
5. The TSV parsing must survive quoted fields with embedded tabs/newlines in REMARKS and non-numeric TRANS_PRICEPERSHARE (empty, footnote markers); pinned in Task 1 (`test_parses_quoted_remarks_and_blank_prices`).

---

### Task 1: insider data sets to an event table

**Files:**
- Create: `hft/ml/insider.py`
- Test: `tests/test_ml_insider.py`

**Interfaces:**
- Produces:
  - `ZIP_URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{yyyy}q{q}_form345.zip"`, `QUARTERS = [(y, q) for y in 2013..2022 for q in 1..4]`.
  - `download_insider_zips(root: Path, client: EdgarClient, *, quarters=QUARTERS) -> Path`: fetches missing zips with `client.get_text`-style raw GET (bytes; add `EdgarClient.get_bytes(url)` if `get_text` decodes), verifies non-empty, writes `root/manifest.json` (sha256, bytes, downloaded_at per zip); existing zips are kept and hashed.
  - `read_quarter(zip_path: Path) -> tuple[pa.Table, pa.Table, pa.Table]` (SUBMISSION, REPORTINGOWNER, NONDERIV_TRANS) parsed with `pyarrow.csv.read_csv` (tab delimiter, quote char `"`, all columns as string).
  - `Filing(NamedTuple)`: `accession: str, issuer_cik: int, filing_date: str, document_type: str, owners: tuple[int, ...]` (qualifying Officer/Director owner CIKs), `all_owners: tuple[int, ...]`, `purchase_value: float`, `has_purchase: bool`, `has_sale: bool`, `trans_months: tuple[tuple[int, str, str], ...]` (owner cik, code, trans_date for P/S lines).
  - `filings_from_quarter(sub, owners, trans, *, issuer_ciks: set[int]) -> list[Filing]`: applies the Global Constraints' qualifying rules (30-day staleness per line; `has_purchase` iff ≥ 1 qualifying P/A line by a qualifying owner; value summed; `document_type` kept so callers exclude `4/A`).
  - `build_events(root: Path, issuer_ciks: set[int]) -> pa.Table` → `data/insider/events.parquet` with one row per filing: accession, issuer_cik, filing_date, document_type, owners (list<int64>), all_owners, purchase_value, has_purchase, has_sale, plus a second table `trades.parquet` with one row per P/S line (accession, issuer_cik, owner_cik, code, trans_date) for the routine classification.

- [ ] **Step 1: Failing tests** — synthetic zip built in the test (small TSVs): `test_parses_quoted_remarks_and_blank_prices`, `test_amendments_are_never_events` (kept with document_type `4/A` so the caller excludes; or excluded here — choose: EXCLUDE in `filings_from_quarter` and assert), `test_joint_filing_owner_set`, `test_purchase_value_sums_qualifying_lines_only`, `test_stale_line_excluded_30_days`, `test_issuer_filter_by_cik`, `test_manifest_written_and_existing_zips_kept` (fake client).
- [ ] **Step 2: Run to verify they fail.** · **Step 3: Implement** (module docstring states every qualifying rule). · **Step 4: Run** `tests/test_ml_insider.py` → pass; ruff. · **Step 5: Commit** `feat(ml): SEC insider transaction data sets to a per-filing event table`.

### Task 2: Form 4 acceptance times

**Files:**
- Modify: `hft/ml/earnings.py` (`download_filings(..., forms: tuple[str, ...] | None = None)`: when given, store exactly those forms (e.g. `("4",)`), items empty; default behaviour unchanged), `scripts/earnings_broad.py` only if its `fetch` should expose `--forms`.
- Test: `tests/test_earnings.py`

**Interfaces:**
- Produces: `download_filings(symbols, root, client, *, file_name="edgar-form4-broad.parquet", forms=("4",))` writing the same SCHEMA with `form == "4"` rows (never `4/A`), all `files` pages followed; `read_filings(root, "edgar-form4-broad.parquet")`; a helper `acceptance_by_accession(table) -> dict[str, int]`.

- [ ] **Step 1: Failing tests** — `test_forms_filter_keeps_only_form_4_and_follows_pages`, `test_default_behaviour_unchanged_without_forms`. · **Step 2-5** as usual; commit `feat(ml): EDGAR filings fetch for arbitrary forms (Form 4 acceptance times)`.

### Task 3: rules to pick matrices

**Files:**
- Create: `hft/ml/insider_rules.py`
- Test: `tests/test_ml_insider_rules.py`

**Interfaces:**
- Consumes: Task 1 tables; Task 2 `acceptance_by_accession`; `hft.ml.earnings_broad.Sessions`, `day0_index`, `evaluate_variant`.
- Produces:
  - `Event(NamedTuple)`: `accession, symbol, issuer_cik, acceptance_ns, day1: int, owners: tuple[int, ...], value: float, filing_date: str`.
  - `events_with_timing(events: pa.Table, acceptance: dict[str, int], cik_to_symbol: dict[int, str], sessions: Sessions, *, counters: dict) -> list[Event]` (only `has_purchase` rows for the purchase rules; drops filings without acceptance, counting them; day1 = `day0_index(acceptance_ns, sessions) + 1`, dropped past the data).
  - `rule_a(events) -> list[Event]` (identity), `rule_b(events, trades: pa.Table) -> list[Event]` (opportunistic per the Global Constraints; classification uses trades with `trans_date` strictly before the event's `filing_date`), `rule_c_value(events, minimum=100_000.0)`, `rule_c_cluster(events, window=5)`, `control_any4(events_all: pa.Table, ...)`, `control_sales(...)`.
  - `picks_matrix(events, symbols, n_sessions) -> np.ndarray` (D, S) bool at each event's day1 (same-day collapse by construction).
  - `routine_counts(events, trades) -> dict` (classifiable, routine, opportunistic) for the counts step.

- [ ] **Step 1: Failing tests** — `test_entry_timing_matches_earnings_convention`, `test_routine_uses_only_prior_years`, `test_unclassifiable_excluded_from_b`, `test_cluster_needs_two_filings`, `test_value_filter_sums_per_filing`, `test_missing_acceptance_dropped_and_counted`, `test_picks_collapse_same_day`.
- [ ] **Step 2-5** as usual; commit `feat(ml): insider purchase rules A, B, C and controls to pick matrices`.

### Task 4: CLI: download, counts, run, summarize

**Files:**
- Create: `scripts/insider_purchases.py`
- Test: `tests/test_insider_purchases_script.py`

**Interfaces:**
- `download --root data/insider` (zips + manifest; idempotent), `fetch-form4 --symbols-file ... --earnings-root data/earnings` (Task 2), `counts --root data/insider --earnings-root data/earnings --symbols-file ...` (events per year, issuers, routine/opportunistic/unclassifiable, value quantiles, missing-acceptance share with the 1% verdict; writes `artifacts/insider/counts.json`; no prices), `run --root data/ml-broad --calendar-root data/ml --symbols-file ... --half-spread-default 5 --insider-root data/insider --earnings-root data/earnings --out artifacts/insider` (8 variants + 2 controls via `evaluate_variant`/`write_variant(hold=, per_fold_3x=False)`; refuses to run when the counts verdict is STOP), `summarize --out artifacts/insider --expected 8 [--record LEDGER]`.

- [ ] **Step 1: Failing tests** — `test_counts_verdict_stop_above_one_percent`, `test_run_writes_eight_variants_and_two_controls_on_synthetic_data`, `test_run_refuses_when_counts_say_stop`, `test_summarize_excludes_controls`. · **Step 2-5**; commit `feat(ml): insider-purchases CLI (download, fetch-form4, counts, run, summarize)`.

### Task 5: execution and record (controller, in order)

- [ ] `download` (zips already cached; manifest), `fetch-form4`, `counts` → record BEFORE any return; stop if > 1% missing acceptance.
- [ ] `run`, `summarize` (no record) on the final reviewed commit; `summarize --record` exactly once.
- [ ] `docs/insider-purchases-results.md`, project-history entry, README link, `CLAUDE.local.md`; commit `docs(research): insider purchases on the broad universe (results)`.
