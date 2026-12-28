# Post-earnings drift on the broad universe: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evaluate the pre-registered rules A (announcement-return proxy) and B (filings-based SUE) on the 493-name universe, development years only, and record the result honestly.

**Architecture:** EDGAR 8-K Item 2.02 filings (extended fetch) and XBRL `EarningsPerShareDiluted` facts (new cache) become per-(session, symbol) pick matrices; a generalised hold-h trade matrix turns picks into cohort series; the wave-2 scorer writes sleeve-layout artifacts, ledger rows and the PBO. One CLI drives fetch, counts, audit, reproduction, evaluation and summary.

**Tech Stack:** Python 3.12, numpy, pyarrow, existing `hft.ml.earnings` (EdgarClient, rate limit, manifests), `hft.ml.hold21`, `hft.ml.wave2`, `hft.ideas.harness.load_bars`, pytest.

**Spec:** `docs/specs/2026-12-28-earnings-drift-broad-preregistration.md` (read it first; every value below comes from it).

## Global Constraints

- Development entries 2016-2022 only; exits after 2022-12-31 dropped; holdout/test never read (`load_bars(root, symbols, "development")` and `_guard`).
- Prices: `data/ml-broad` (adjusted `1Day`, `1DayRaw` factors), sessions `data/ml/calendar.json`; reproduction on `data/ml` with the 60 ML stocks.
- Costs per side `max(half_spread_bp, half-cent floor on the traded open) + 1 bp` via `hft.ideas.harness.per_row_costs`; 5 bp default half-spread outside the ML universe; 3x multiplies both sides.
- Event time = EDGAR `acceptanceDateTime` (UTC); 8-K/A excluded; day 0 = first session whose close is strictly after t; entry = open of day 1 = the session after day 0.
- Rule B: facts from 2012-01-01; quarter facts = 80-100 day spans; quarter q represented by its first filing (acceptance time, then accession); seasonal difference within that filing in percent of max(|year-ago EPS|, 0.05); SUE z over the previous eight valid differences, at least six; audit threshold 3 of 30 → fallback to 10-Q entry.
- Statistics: `hft.ml.wave2.write_variant` with `hold`, pooled 3x (no per-fold 3x), PBO on return per session held with idle days NaN, trials `ledger_trials() + 10`, 98.75% block CI, excess over gross equal-weight holding.
- Ledger: rule-row layout, broad marker ` [broad:sp500-2026-12-26]`, idea cell starts with `earnings`.
- Repo rules: no absolute home paths, no secrets, Conventional Commits, no Co-Authored-By, ruff 100 columns, docstrings on every new module, tests need no network (fake transports) and no market data (synthetic bars).
- CPU jobs run with `taskset -c 0-3,6-9`; never touch the live bots.

## Review Focus

1. A filing accepted after 19:00 ET or on a weekend/holiday must map to the first session whose close follows it, never to a non-session; pinned in Task 4 (`test_day0_after_close_and_weekend`).
2. A 10-Q that reports several quarter facts (current, year-ago, and sometimes two years back) must pick the year-ago fact by `end` within 10 days of current end minus 365, not the oldest; pinned in Task 3 (`test_year_ago_fact_selected_by_end`).
3. Symbols in the symbol file with no bars in the broad root (missing download) or no CIK must be skipped with a count, never crash the run; pinned in Task 2 (`test_unknown_ticker_counted`) and Task 4 (`test_missing_symbol_skipped`).
4. Two 8-Ks of one name whose day-1 entries coincide (TSLA delivery reports) make one trade; pinned in Task 4 (`test_same_entry_duplicates_collapse`).
5. A trade whose exit open would be after the last development session is dropped, and so is a day-1 that is past the last session; pinned in Task 1 (`test_exit_beyond_data_invalid`) and Task 4.

---

### Task 1: generalised hold-h trade matrices

**Files:**
- Modify: `hft/ml/hold21.py` (add `hold_matrices`, keep `hold21_matrices` as a wrapper; `holding_series` unchanged)
- Test: `tests/test_ml_hold21.py`

**Interfaces:**
- Produces: `hold_matrices(bars: Bars, half_spreads: np.ndarray, *, hold: int, multiple: float = 1.0) -> Hold21` where `gross[d] = opens[d+hold]/opens[d] - 1`, `cost_exit[d]` is the per-side cost at row `d+hold`, `valid[d]` False when `d+hold >= D` or any price is NaN. `Hold21` gains a field `hold: int`. `hold21_matrices(...)` returns `hold_matrices(..., hold=HOLD)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_hold_matrices_hold5_reads_open_five_sessions_later(synthetic_bars):
    h = hold_matrices(synthetic_bars, np.full(S, 2.0), hold=5)
    d = 3
    assert h.hold == 5
    assert h.gross[d, 0] == pytest.approx(synthetic_bars.opens[d + 5, 0] / synthetic_bars.opens[d, 0] - 1)
    assert not h.valid[len(synthetic_bars.dates) - 5 :].any()   # test_exit_beyond_data_invalid

def test_hold21_wrapper_is_identical(synthetic_bars):
    a = hold21_matrices(synthetic_bars, np.full(S, 2.0))
    b = hold_matrices(synthetic_bars, np.full(S, 2.0), hold=21)
    np.testing.assert_array_equal(a.net, b.net); assert a.hold == 21
```

- [ ] **Step 2: Run to verify they fail** — `.venv/bin/python -m pytest -q tests/test_ml_hold21.py -k "hold5 or wrapper"` → ImportError / TypeError.
- [ ] **Step 3: Implement** `hold_matrices` by parametrising the existing body (`HOLD` → `hold`); add `hold` to `Hold21`; make `hold21_matrices` call it. Update the module docstring (hold-h, not only 21).
- [ ] **Step 4: Run** `tests/test_ml_hold21.py tests/test_ml_wave2.py tests/test_ml_meta_label.py tests/test_ml_rank_train.py` → all pass.
- [ ] **Step 5: Commit** `feat(ml): hold-h trade matrices (hold21_matrices becomes a wrapper)`.

### Task 2: EDGAR 8-K fetch for a symbol list

**Files:**
- Modify: `hft/ml/earnings.py` (`download_filings` gains `file_name`; CIK lookup tolerant; counts)
- Create: `scripts/earnings_broad.py` (CLI skeleton with `fetch` and `counts` subcommands; later tasks add `audit`, `reproduce`, `run`, `summarize`)
- Test: `tests/test_earnings.py`, `tests/test_earnings_broad_script.py`

**Interfaces:**
- Produces: `download_filings(symbols, root, client, *, file_name: str = FILE_NAME, with_reports: bool = False) -> Path` (cache `root/<file_name>` + `<file_name>.manifest.json` with sha256, fetch date, symbol count, skipped symbols); with `with_reports=True` the table also holds every `10-Q` and `10-K` filing (items empty) so the 10-Q-entry control has acceptance times; `read_filings(root, file_name=FILE_NAME) -> pa.Table` (schema unchanged: symbol, cik, accession, form, items, acceptance_ns, filing_date; 8-K/A never present); `earnings_8k(filings: pa.Table) -> pa.Table` filters `form == "8-K"`; `event_counts(filings: pa.Table) -> dict[int, int]` 8-K events per filing year.
- CLI: `python scripts/earnings_broad.py fetch --symbols-file configs/sp500-2026-12-26.txt --earnings-root data/earnings --name edgar-8k-broad --with-reports` and `counts --name edgar-8k-broad` (prints events per year and names covered; no prices).

- [ ] **Step 1: Failing tests** — `test_unknown_ticker_counted` (a symbol absent from the ticker map is listed under `skipped` in the manifest, the others fetched), `test_older_files_pages_followed` (a fake submissions payload whose `filings.files` lists one older page; both pages' Item 2.02 8-Ks appear once), `test_file_name_separates_caches` (default and `edgar-8k-broad` caches coexist), `test_with_reports_keeps_10q_rows_and_earnings_8k_filters_them`, `test_counts_cli_prints_years` (fake cache → one line per year).
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** (fake transport pattern as in the existing tests; `REQUESTS_PER_SECOND` unchanged; former-CIK map only consulted for ML-universe names).
- [ ] **Step 4: Run** `tests/test_earnings.py tests/test_earnings_broad_script.py tests/test_earnings_drift_script.py` → pass; ruff.
- [ ] **Step 5: Commit** `feat(ml): EDGAR 8-K fetch for any symbol list with a named cache`.

### Task 3: XBRL EPS facts and SUE

**Files:**
- Create: `hft/ml/earnings_sue.py`
- Test: `tests/test_earnings_sue.py`

**Interfaces:**
- Produces:
  - `download_companyfacts(symbols, root, client, *, since: date = date(2012, 1, 1)) -> Path` caching `root/companyfacts/CIK##########.json.gz` + `companyfacts.manifest.json` (sha256 per file, fetch date, skipped symbols).
  - `EpsFact(NamedTuple)`: `end: str, start: str, val: float, filed_ns: int, accession: str, form: str`; `quarter_facts(payload: dict, since: date) -> list[EpsFact]` keeps `us-gaap:EarningsPerShareDiluted` `USD/shares` facts whose span is 80-100 days.
  - `SeasonalDiff(NamedTuple)`: `end: str, filed_ns: int, accession: str, pct: float`; `seasonal_differences(facts) -> list[SeasonalDiff]`: for each quarter end q, the representative filing = min over filings containing q as the latest quarter end of (filed_ns, accession); year-ago fact = that filing's fact with `end` within 10 days of q minus 365 days; `pct = (cur - prior) / max(abs(prior), 0.05)`; no year-ago fact → no difference.
  - `SueEvent(NamedTuple)`: `end: str, filed_ns: int, accession: str, pct: float, z: float`; `sue_events(diffs, *, window: int = 8, minimum: int = 6) -> list[SueEvent]` with `z = pct / std(previous valid diffs[-window:], ddof=1)`, requiring at least `minimum` previous valid differences; std 0 → no event.
  - Companyfacts carries only the `filed` date, so `filed_ns` is midnight UTC of `filed`; the 10-Q-entry control (Task 4, `entry="10q"`) looks up the acceptance time by `accession` in the Task 2 table (`with_reports=True`), falling back to `filed_ns` + 21:00 UTC when the accession is absent (counted).

- [ ] **Step 1: Failing tests** — `test_quarter_facts_filters_ytd_and_annual` (365-day and 180-day spans dropped), `test_first_filing_represents_quarter_and_restatements_ignored` (AAPL-like: 4.99 first filed, 1.25 restated later → pct uses 4.99 vs the same filing's year-ago 4.18, never 1.25), `test_year_ago_fact_selected_by_end`, `test_sue_skips_q4_gaps_and_needs_six` (series with Q4 missing: eight valid differences span more than two years; with five previous → no event), `test_sue_zero_std_no_event`, `test_manifest_lists_skipped_cik`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** with the module docstring stating the single-filing basis, the 0.05 floor and the UTC midnight convention for `filed`.
- [ ] **Step 4: Run** `tests/test_earnings_sue.py` → pass; ruff.
- [ ] **Step 5: Commit** `feat(ml): XBRL EPS facts and standardized unexpected earnings`.

### Task 4: event pipeline to pick matrices

**Files:**
- Create: `hft/ml/earnings_broad.py`
- Test: `tests/test_earnings_broad.py`

**Interfaces:**
- Consumes: Task 1 `hold_matrices`, Task 2 `read_filings`, Task 3 `sue_events`, `hft.ml.earnings.first_close_after`, `hft.ml.download.load_calendar`, `hft.ideas.harness.load_bars`, `hft.ml.sleeve_search.universe_half_spreads`.
- Produces:
  - `Sessions(NamedTuple)`: `dates: np.ndarray, open_ns: np.ndarray, close_ns: np.ndarray` aligned to `bars.dates`; `load_sessions(calendar_root: Path, bars: Bars) -> Sessions`.
  - `day0_index(acceptance_ns: int, sessions: Sessions) -> int | None` (first session whose close is strictly after t; None past the data).
  - `announcement_returns(filings: pa.Table, bars: Bars, sessions: Sessions) -> np.ndarray` (D, S), NaN except day-0 cells holding the close-to-close return of day 0 minus the equal-weight mean of that return over names with both closes.
  - `rule_a_picks(ann: np.ndarray, threshold: float) -> np.ndarray` (D, S) bool: True at row day0+1 where `ann > threshold` (threshold 0.0 or 0.02); a row beyond D-1 is dropped.
  - `rule_b_picks(sue: dict[str, list[SueEvent]], filings: pa.Table, bars: Bars, sessions: Sessions, z_min: float, *, entry: str = "8k") -> np.ndarray`: for each SUE event, the matching 8-K = the first Item 2.02 filing of that name accepted after the quarter `end` and before the SUE filing's `filed_ns` + 1 day (entry "8k"), or the 10-Q acceptance itself (entry "10q", via the submissions table); pick at day0+1 when `z > z_min`.
  - `control_picks(filings, bars, sessions) -> np.ndarray` every event at day0+1.
  - `evaluate_variant(bars, half_spreads, picks, *, hold: int) -> tuple[dict[int, FoldResult], np.ndarray, np.ndarray]`: one `FoldResult` per development year (2016..2022) from `hold_matrices` at 1x and 3x, `cohort_series`, `holding_series`, `active` = rows with a pick and a finite net; returns (folds, pooled daily, pooled dates). Same-name, same-row duplicates are one pick by construction (bool matrix).
  - `tercile_report(values_by_event, excess_by_event) -> dict` for the reported-only controls.

- [ ] **Step 1: Failing tests** (synthetic 6-name, 300-session bars; filings built in the test): `test_day0_after_close_and_weekend` (Friday 20:30Z → day 0 Monday; 10:00 ET → same day), `test_announcement_return_is_demeaned`, `test_rule_a_entry_is_day1_open`, `test_same_entry_duplicates_collapse`, `test_missing_symbol_skipped` (filing for a name not in bars is ignored with a counter), `test_rule_b_matches_first_8k_after_quarter_end`, `test_evaluate_variant_folds_by_year_and_drops_late_exits`, `test_control_picks_every_event`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** (module docstring: definitions of day 0/day 1 with the two spec examples).
- [ ] **Step 4: Run** `tests/test_earnings_broad.py` → pass; ruff.
- [ ] **Step 5: Commit** `feat(ml): earnings-drift event pipeline (rules A and B, controls) on hold-h matrices`.

### Task 5: scorer adaptations

**Files:**
- Modify: `hft/ml/wave2.py` (`write_variant(..., per_fold_3x: bool = True)`, `pbo_matrix(out, variants, *, per_session: bool = False)`, `wave2_summarize(..., pbo_per_session: bool = False)`, `ledger_row` for method `earnings`)
- Test: `tests/test_ml_wave2.py`

**Interfaces:**
- Produces: with `per_fold_3x=False` the pass rule is `ci_low > 0 and pooled net_bp_3x > 0 and excess_bp > 0` (summary records `per_fold_3x`); with `per_session=True` each variant's PBO series is `oos-daily / config["hold"]` with idle days NaN; `ledger_row("earnings", ...)` uses the rule-row layout, idea cell `earnings <id> <name>`, signal cell `earnings_drift` if `"earnings_drift" in hft.ideas.signals.REGISTRY` else `sleeve`, broad marker from `config["universe"] == "broad"`; the row must parse with `hft.ideas.proposer.parse_ledger`.

- [ ] **Step 1: Failing tests** — `test_pooled_3x_rule_when_per_fold_disabled` (one negative fold, pooled positive → passed True only with the flag), `test_pbo_matrix_per_session_divides_by_hold` (hold 5 and 21 variants: values equal cohort/hold, NaN on idle days), `test_earnings_ledger_row_parses_and_marks_broad`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement**; existing callers keep defaults (behaviour unchanged, verified by the existing tests).
- [ ] **Step 4: Run** `tests/test_ml_wave2.py tests/test_ml_meta_label.py tests/test_ml_rank_train.py tests/test_ml_xsec_train.py tests/test_ideas_proposer.py` → pass.
- [ ] **Step 5: Commit** `feat(ml): wave-2 scorer options for event rules (pooled 3x, per-session PBO, earnings rows)`.

### Task 6: CLI: audit, reproduce, run, summarize

**Files:**
- Modify: `scripts/earnings_broad.py` (subcommands `audit`, `reproduce`, `run`, `summarize`)
- Test: `tests/test_earnings_broad_script.py`

**Interfaces:**
- `audit --earnings-root data/earnings --symbols-file ... --sample 30 --seed 0 --out artifacts/earnings-broad/audit.json`: samples 30 rule-B events (seed 0), downloads each matching 8-K's primary document and exhibits via `EdgarClient` (index JSON at `https://www.sec.gov/Archives/edgar/data/<cik>/<accession-no-dashes>/index.json`), reports for each whether the 10-Q diluted EPS value (formatted `%.2f`, also `(x.xx)` for losses) appears within 300 characters of the word "diluted" (case-insensitive) in any document; writes counts `matched`, `unmatched`, `unreadable`, and the pre-set verdict `rule_b_entry = "8k"` if unmatched < 3 else `"10q"`. Documents go under `tmp/edgar-audit/` and are never committed.
- `reproduce --root data/ml --earnings-root data/earnings --out artifacts/earnings-broad/reproduce`: rule A threshold 0 hold 5 on the 60 ML stocks (existing `edgar-8k.parquet`, development), prints the mean excess per trade and `|mean - 14.9| <= 5` as `WITHIN_TRIGGER` or `INVESTIGATE`; writes the six rule-A variants for the ML universe as controls (`config["universe"] = "ml"`, `config["control"] = True`).
- `run --root data/ml-broad --symbols-file configs/sp500-2026-12-26.txt --half-spread-default 5 --earnings-root data/earnings --name edgar-8k-broad --out artifacts/earnings-broad --rule-b-entry {8k,10q} [--variants ...]`: the 10 variants (configs: `method="earnings", rule="A"|"B", threshold|z_min, hold, universe="broad", entry`), plus controls (`control=True`: no-surprise hold 21, 10-Q-entry SUE>1 hold 21, terciles json) which `wave2_summarize` excludes from the trial set via `config["control"]`.
- `summarize --out artifacts/earnings-broad --expected 10 [--record docs/research/idea-ledger.md]`: `wave2_summarize(method="earnings", expected=10, pbo_per_session=True)` over non-control variants; prints the table and the controls block (terciles, reproduction result).

- [ ] **Step 1: Failing tests** — `test_audit_counts_and_verdict` (fake transport serving two documents; 1 unmatched → "8k"; 3 → "10q"), `test_run_writes_ten_variants_and_controls_on_synthetic_data` (synthetic root with the broad layout written by the test; filings fixture; controls flagged), `test_summarize_excludes_controls_from_trials`, `test_reproduce_prints_trigger_line`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** (the `run` entry reads `rule_b_entry` from `audit.json` when `--rule-b-entry` is omitted and refuses to run rule B without an audit file).
- [ ] **Step 4: Run** `tests/test_earnings_broad_script.py tests/test_earnings_broad.py` → pass; ruff; `ruff format --check`.
- [ ] **Step 5: Commit** `feat(ml): earnings-drift CLI (fetch, counts, audit, reproduce, run, summarize)`.

### Task 7: execution and record (controller, in order)

- [ ] `fetch` broad 8-Ks and `download_companyfacts` (one-off, cached; about an hour at 5 req/s); `counts` → record the coverage table in the results doc skeleton BEFORE any return is computed.
- [ ] `audit` → record matched/unmatched and the verdict.
- [ ] `reproduce` → record the hold-5 figure and WITHIN_TRIGGER/INVESTIGATE; if INVESTIGATE, amend the spec (dated) before `run`.
- [ ] `run` (broad) then `summarize --record`.
- [ ] Write `docs/earnings-drift-broad-results.md` (coverage, audit, reproduction, 10-variant table, controls, PBO, disclosures, decision), project-history entry, README results link, `CLAUDE.local.md` note; commit `docs(research): earnings drift on the broad universe (results)`.
