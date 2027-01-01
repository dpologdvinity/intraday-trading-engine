# Long-only index timing (family K): implementation plan (2026-12-31)

**Goal:** implement the five pre-registered SPY timing rules, their controls and the ledger-rule
scoring exactly as written, record the data checks before any return is computed, then run once.

**Spec:** `docs/specs/2026-12-31-index-timing-preregistration.md` (issue #83).

## Global constraints

Development window 1993-02-01..2022-12-30 only: every series is sliced at 2022-12-30 right
after loading, so holdout (2023-2024) and test rows never enter a computation. Data stays in
`data/` and results in `artifacts/index-timing/` (never committed). Heavy jobs run with
`taskset -c 0-3,6-9` (cores 4-5 belong to the paper bots). `summarize --record` is run once,
by the controller, after review. Tests are synthetic and offline.

## Tasks

1. **Tiingo SPY/QQQ download.** Reuse `scripts/tiingo_download.py download` with
   `--start 1993-01-01`. The manifest's global `start` only describes the latest run, so
   each symbol entry gains `requested_start`/`requested_end` (older entries are backfilled
   from the global values they were downloaded with). Test in `tests/test_ml_tiingo.py`.
2. **FOMC calendar.** `hft/ml/fomc.py`: fetch the Fed's historical year pages (linked from
   `fomc_historical_year.htm`) and `fomccalendars.htm` (recent years), parse every meeting
   heading, keep scheduled meetings (announcement = last day of a two-day meeting), exclude
   and count unscheduled meetings, conference calls, notation votes and cancelled meetings,
   and cache `data/fomc/dates.json` (URLs, sha256, fetch time) plus the raw pages.
   `scripts/index_timing.py fomc` runs it. Tests on synthetic HTML in `tests/test_fomc.py`.
3. **Rules and statistics.** `hft/ml/index_timing.py`: session calendar, per-session night
   and day exposure masks for the five rules and the intraday control, cost charging on
   every position change (max(0.5 bp, half a cent / raw price) times the cost multiple; no
   slippage term, since the spec lists only the half-spread and the floor), gross/net daily
   series, per-window trade returns, placebo
   window draws, scoring (excess vs buy-and-hold, 98.75% block bootstrap, 3x excess,
   Sharpe, Sharpe-difference interval, DSR, per-year folds) and the CSCV PBO matrix.
   Tests in `tests/test_index_timing.py` (month-end windows with holidays, FOMC alignment,
   cost accounting, placebo counts, no row after 2022-12-30).
4. **Data checks, committed before the run.** `scripts/index_timing.py check` writes the
   session counts, open/close sanity counts, FOMC counts per year with exceptions, the
   session-membership check of every announcement day and the spread note;
   `docs/index-timing-results.md` records them and is committed first.
5. **Run and summarize.** `scripts/index_timing.py run` writes one variant folder per trial
   and control plus `summary.json`; `summarize --expected 5` prints the tables (never
   `--record` here). Ledger rows use the daily-series (`sleeve`) layout.
6. **Record the results.** Results table, per-fold table, placebo percentiles, QQQ
   controls, PBO and the verdict in the results doc; `docs/project-history.md` entry and
   README link; review, push, PR (`Closes #83`), one CI wait.
