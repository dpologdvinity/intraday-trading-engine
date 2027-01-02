# Fundamentals factors on the broad universe: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evaluate the ten pre-registered fundamentals-factor variants (hold 63) on the 493-name universe, development years only, from the cached companyfacts, and record the result.

**Architecture:** One new module turns each company's companyfacts JSON into a point-in-time table of annual 10-K values and factor scores; a second layer ranks factors cross-sectionally per session and builds pick matrices; the existing event pipeline (`evaluate_variant`, hold-h matrices) and wave-2 scorer produce artifacts, ledger rows and the PBO. One CLI drives extract, run and summarize.

**Tech Stack:** Python 3.12, numpy, pyarrow; `hft.ml.earnings_sue.read_companyfacts`, `hft.ml.earnings_broad.evaluate_variant`/`load_sessions`, `hft.ml.hold21.hold_matrices`, `hft.ml.xsec_features.rank_normalise`, `hft.ideas.signals._lookback_return`, `hft.ml.wave2`; pytest.

**Spec:** `docs/specs/2026-12-28-fundamentals-factors-preregistration.md` (read it first, including the builder-check answers; every value below comes from it).

## Global Constraints

- Development entries 2016-2022 only (`load_bars(root, symbols, "development")`; `evaluate_variant` refuses later bars); exits after the last development session invalid; holdout/test never read.
- Prices `data/ml-broad` (adjusted `1Day`, `1DayRaw` factors), sessions `data/ml/calendar.json` checked identical to the broad root's (reuse `scripts/earnings_broad.py` `resolve_sessions`); fundamentals ONLY from `data/earnings/companyfacts/` via `read_companyfacts` (sha-verified); no network.
- Facts keyed on period `end`; fiscal year = `end` year, ends within 10 days merged; form exactly `10-K`; one representative filing per fiscal year (earliest 10-K by `filed` then accession whose latest annual period end is that fiscal end); all concepts from that filing, none imputed across filings; first-filed only.
- Point in time: usable from the open of the SECOND session strictly after the `filed` date; stale after 548 days from the fiscal end; prior-year assets from the same filing's comparative else the previous fiscal year's representative value; fiscal years 2014-2015 read for history.
- Concept alias order exactly as the spec lists; gross profitability = (revenue − cost of revenue)/assets when both exist else `GrossProfit`/assets; ROA = net income/assets; accruals = (net income − operating cash flow)/assets (low good); asset growth = assets/prior assets − 1 (low good); assets ≤ 0 or a missing component → NaN.
- Ranks: per-factor percentile among names with that factor that day (sign-adjusted, 1 = good); composite = mean of ≥ 2 available factor percentiles, re-ranked; momentum percentile of `_lookback_return(closes, 126, 21)`; combined score = mean(factor percentile, momentum percentile), names without momentum history excluded from combined variants only; top 25 by score each session, equal weight, hold 63.
- Variants (10): `{gp_a, roa, accruals, asset_growth, composite}` × `{solo, momentum}`; controls (`control=True`): momentum-only top 25 hold 63; composite solo hold 21. Costs via the harness (5 bp default half-spread outside the ML universe, half-cent floor, +1 bp, 3x both sides).
- Scorer: `write_variant(..., hold=63, per_fold_3x=False)`, `wave2_summarize(method="fundamentals", expected=10, pbo_per_session=True)`; rule-row ledger layout, idea cell `fundamentals <id> <name>`, signal `sleeve`, broad marker; `--record` once.
- Repo rules: ruff 100 columns, docstrings, no secrets, no absolute home paths, Conventional Commits, no Co-Authored-By; tests need no network/market data; `taskset -c 0-3,6-9`; never touch the live bots.

## Review Focus

1. A company that changed its fiscal year end (two annual ends less than a year apart, or a 10-K/T transition report) must yield one representative filing per end and never a negative asset-growth denominator from the short period; pinned in Task 1 (`test_fiscal_year_change_keeps_each_end_once`).
2. A 10-K filed on a Friday or before a holiday: usable index = index of the first session strictly after the filed date, plus one; pinned in Task 2 (`test_usable_from_second_session_after_filing_over_a_weekend`).
3. A foreign filer with only 20-F/40-F facts has no 10-K and must be unranked with a counted reason, not crash; pinned in Task 1 (`test_no_10k_means_no_fiscal_rows`).
4. Stale data: a name whose last 10-K is older than 548 days from its fiscal end drops out of the ranking that day; pinned in Task 2 (`test_stale_values_drop_out`).
5. Ranking sets differ by factor; the composite requires at least two factors and re-ranks; a name with only one factor is excluded from the composite but ranked in that factor's solo variant; pinned in Task 3 (`test_composite_needs_two_factors_and_reranks`).

---

### Task 1: annual 10-K facts and the fiscal-year table

**Files:**
- Create: `hft/ml/fundamentals.py`
- Test: `tests/test_ml_fundamentals.py`

**Interfaces:**
- Consumes: `hft.ml.earnings_sue.read_companyfacts(root, cik) -> dict` (payload with `facts["us-gaap"][concept]["units"][unit]` rows having `start?`, `end`, `val`, `accn`, `form`, `filed`).
- Produces:
  - `CONCEPTS: dict[str, tuple[str, ...]]` with keys `revenue`, `cogs`, `gross_profit`, `assets`, `net_income`, `cfo` and the spec's alias tuples in order; `FLOW = {"revenue","cogs","gross_profit","net_income","cfo"}`, `INSTANT = {"assets"}`.
  - `AnnualFact(NamedTuple)`: `concept: str, end: str, val: float, filed: str, accession: str`.
  - `annual_facts(payload: dict, *, since: date = date(2013, 1, 1)) -> list[AnnualFact]`: form exactly `10-K`; flows with a 350-380 day span, instants (no `start`) at any end; `end >= since`; first alias that has any qualifying fact wins per concept (per company, not per year); unit `USD`.
  - `FiscalYear(NamedTuple)`: `end: str, filed: str, accession: str, values: dict[str, float]` (NaN for a missing concept), `prior_assets: float`.
  - `fiscal_table(facts: list[AnnualFact]) -> list[FiscalYear]`: fiscal ends merged within 10 days; representative filing = earliest (`filed`, accession) among 10-K filings whose latest annual `end` (over all concepts in that accession) is that fiscal end; `values` from that accession only; `prior_assets` = the same accession's `assets` instant with `end` within 10 days of end − 365, else the previous FiscalYear's `values["assets"]`, else NaN; sorted by end.
  - `extraction_counts(tables: dict[str, list[FiscalYear]]) -> dict` (names with ≥ 8 fiscal years per concept, names with no 10-K).

- [ ] **Step 1: Failing tests** — `test_annual_facts_filters_form_span_and_unit` (10-Q and 10-K/A rows dropped; a 180-day flow dropped; an instant kept), `test_alias_order_is_per_company` (a company with both `Revenues` and `RevenueFromContract...` uses `Revenues` for every year), `test_fiscal_table_uses_the_first_10k_only` (a later 10-K restating the same end is ignored; the comparative in a later 10-K never replaces a value), `test_fiscal_year_change_keeps_each_end_once`, `test_no_10k_means_no_fiscal_rows`, `test_prior_assets_from_same_filing_then_previous_year`, `test_52_53_week_ends_merge_within_10_days`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** with a module docstring stating the representative-filing rule, the alias order, the 10-day merge and the no-imputation rule.
- [ ] **Step 4: Run** `tests/test_ml_fundamentals.py` → pass; ruff check/format.
- [ ] **Step 5: Commit** `feat(ml): annual 10-K facts and fiscal-year table from companyfacts`.

### Task 2: factor values and point-in-time matrices

**Files:**
- Modify: `hft/ml/fundamentals.py`
- Test: `tests/test_ml_fundamentals.py`

**Interfaces:**
- Consumes: Task 1 `FiscalYear`; `hft.ml.earnings_broad.Sessions` (`dates`, `open_ns`, `close_ns`).
- Produces:
  - `FACTORS = ("gp_a", "roa", "accruals", "asset_growth")`, `GOOD_HIGH = {"gp_a": True, "roa": True, "accruals": False, "asset_growth": False}`.
  - `factor_values(year: FiscalYear) -> dict[str, float]` per the Global Constraints formulas (NaN rules).
  - `usable_index(filed: str, dates: np.ndarray) -> int | None`: index of the first session date strictly after `filed`, plus one; None past the data.
  - `factor_matrix(tables: dict[str, list[FiscalYear]], symbols: tuple[str, ...], dates: np.ndarray, factor: str, *, max_age_days: int = 548) -> np.ndarray` (D, S) float, NaN where no usable, non-stale value: for each session the latest fiscal year with `usable_index <= d` and `end` within `max_age_days` of the session date.

- [ ] **Step 1: Failing tests** — `test_factor_values_formulas_and_nan_rules` (gp_a via revenue−cogs, via GrossProfit fallback, assets ≤ 0 → NaN, missing cfo → accruals NaN), `test_usable_from_second_session_after_filing_over_a_weekend`, `test_factor_matrix_switches_all_at_once_and_holds_previous` (the day before the usable index still shows last year's value), `test_stale_values_drop_out`, `test_symbol_without_table_is_all_nan`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/test_ml_fundamentals.py` → pass; ruff.
- [ ] **Step 5: Commit** `feat(ml): point-in-time fundamentals factor matrices`.

### Task 3: ranks, composite, momentum combination, picks

**Files:**
- Create: `hft/ml/fundamentals_rank.py`
- Test: `tests/test_ml_fundamentals_rank.py`

**Interfaces:**
- Consumes: `hft.ml.xsec_features.rank_normalise(x, valid, *, min_names=5) -> (D,S)` percentiles in [0,1] over valid names per row; `hft.ideas.signals._lookback_return(closes, 126, 21)`; Task 2 `factor_matrix`, `GOOD_HIGH`.
- Produces:
  - `factor_percentile(matrix: np.ndarray, factor: str) -> np.ndarray` (D,S): `rank_normalise` over finite cells, flipped (`1 - p`) when `GOOD_HIGH[factor]` is False; NaN where the input is NaN.
  - `composite_percentile(percentiles: dict[str, np.ndarray], *, minimum: int = 2) -> np.ndarray`: mean over available factors per cell where at least `minimum` are finite, then re-ranked with `rank_normalise`.
  - `momentum_percentile(bars: Bars) -> np.ndarray`: percentile of `_lookback_return(bars.closes, 126, 21)`.
  - `combined_score(factor_p: np.ndarray, momentum_p: np.ndarray) -> np.ndarray`: mean where both finite, NaN otherwise.
  - `top_picks(score: np.ndarray, top: int = 25) -> np.ndarray` (D,S) bool: the `top` largest finite scores per row (fewer when fewer are finite; ties by column order).

- [ ] **Step 1: Failing tests** — `test_factor_percentile_flips_low_good_factors`, `test_composite_needs_two_factors_and_reranks`, `test_momentum_percentile_uses_126_21_lookback`, `test_combined_score_requires_both`, `test_top_picks_25_or_fewer`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** (module docstring: ranking sets differ by factor; the composite re-ranks).
- [ ] **Step 4: Run** `tests/test_ml_fundamentals_rank.py` → pass; ruff.
- [ ] **Step 5: Commit** `feat(ml): fundamentals percentile ranks, composite and momentum combination`.

### Task 4: CLI: extract, run, summarize

**Files:**
- Create: `scripts/fundamentals_factors.py`
- Modify: `hft/ml/wave2.py` only if `ledger_row("fundamentals", ...)` does not already produce the rule-row layout with idea cell `fundamentals <id> <name>` and signal `sleeve` (generalise the `earnings` branch to any non-sleeve method; test it)
- Test: `tests/test_fundamentals_factors_script.py`, `tests/test_ml_wave2.py` (if modified)

**Interfaces:**
- Consumes: Tasks 1-3; `hft.ml.earnings_broad.evaluate_variant(bars, half_spreads, picks, *, hold) -> (folds, daily, dates)`, `load_sessions`; `scripts/earnings_broad.py` `resolve_sessions` (import or copy the calendar-identity check); `hft.ideas.harness.load_bars`; `hft.ml.sleeve_search.universe_half_spreads`; `hft.ml.universe.read_symbol_file`; `hft.ml.earnings.read_filings`/`cik` column of `data/earnings/edgar-8k-broad.parquet` for symbol→CIK (one CIK per symbol, most frequent); `hft.ml.wave2.write_variant`, `wave2_summarize`, `write_json_atomic`.
- Produces:
  - `extract --earnings-root data/earnings --symbols-file configs/sp500-2026-12-26.txt --out artifacts/fundamentals`: writes `fiscal-tables.json` (per symbol: list of FiscalYear rows with values and prior_assets) and `extraction-counts.json`; prints the counts (names per concept with ≥ 8 fiscal years; names without a 10-K). No prices read.
  - `run --root data/ml-broad --calendar-root data/ml --symbols-file ... --half-spread-default 5 --out artifacts/fundamentals [--variants ...]`: builds the matrices from `fiscal-tables.json`, the 10 variants (configs `{"method": "fundamentals", "factor": <name>, "with_momentum": bool, "top": 25, "hold": 63, "universe": "broad"}`, names `fund-<factor>-solo-h63` / `fund-<factor>-mom-h63`) and the two controls (`{"method": "fundamentals", "factor": "momentum", "with_momentum": False, "top": 25, "hold": 63, "control": True}` named `fund-control-momentum-h63`; composite solo hold 21 with `control: True` named `fund-control-composite-h21`); writes `counters.json` (names ranked per factor per year, calendar root, skipped symbols).
  - `summarize --out artifacts/fundamentals --expected 10 [--record LEDGER]`: `wave2_summarize(method="fundamentals", expected=10, pbo_per_session=True)`; prints the table and the controls block.

- [ ] **Step 1: Failing tests** — `test_extract_writes_tables_and_counts` (two fake companyfacts files under a temp earnings root with a manifest written via `download_companyfacts`-compatible layout; counts match), `test_run_writes_ten_variants_and_two_controls_on_synthetic_data` (synthetic bars via monkeypatched `load_bars`; fiscal tables fixture; control flags; hold 63 in every variant summary, 21 in the control), `test_summarize_excludes_controls_and_uses_hold_63_for_pbo`, `test_fundamentals_ledger_row_parses` (if wave2 is touched).
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** (small functions per subcommand; `run` refuses a missing `fiscal-tables.json`).
- [ ] **Step 4: Run** `tests/test_fundamentals_factors_script.py tests/test_ml_fundamentals.py tests/test_ml_fundamentals_rank.py tests/test_ml_wave2.py` → pass; ruff check/format.
- [ ] **Step 5: Commit** `feat(ml): fundamentals-factor CLI (extract, run, summarize)`.

### Task 5: execution and record (controller, in order)

- [ ] `extract` → record `extraction-counts.json` in the results doc skeleton before any return is computed.
- [ ] `run` then `summarize` (no record) on the final reviewed commit; `summarize --record docs/research/idea-ledger.md` exactly once.
- [ ] Write `docs/fundamentals-factors-results.md` (coverage, 10-variant table, controls, PBO, disclosures, decision), project-history entry, README link, `CLAUDE.local.md` note; commit `docs(research): fundamentals factors on the broad universe (results)`.
