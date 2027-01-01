# Long-only index timing on SPY (family K): results

Evaluation of the [pre-registered index timing test](specs/2026-12-31-index-timing-preregistration.md)
(issue #83): five long-only timing rules on SPY over 1993-02..2022-12 (overnight-only,
turn-of-month, two pre-FOMC windows, overnight plus windows), scored against buy-and-hold SPY
after costs.

```bash
.venv/bin/python scripts/index_timing.py fomc       # Fed calendars -> data/fomc/dates.json
.venv/bin/python scripts/index_timing.py check      # data checks below (no returns)
taskset -c 0-3,6-9 .venv/bin/python scripts/index_timing.py run
.venv/bin/python scripts/index_timing.py summarize --expected 5
```

Artifacts are in `artifacts/index-timing/` and data in `data/tiingo/` and `data/fomc/` (never
committed). Every price series is cut at 2022-12-30 inside the parquet reader, so the holdout
(2023-2024) and the test years were not read.

**Status:** data checks and method recorded before any return in this family was computed.
Results follow below once the single run is done.

## Data checks (recorded before the run)

### Prices

Tiingo end-of-day bars, downloaded 2027-01-01 01:43 UTC with the repository's Tiingo client
(`scripts/tiingo_download.py download --start 1993-01-01`), full history per symbol; the files
also hold rows after 2022, which the loader never returns.

| Check | SPY | QQQ |
| --- | --- | --- |
| Rows through 2022-12-30 | 7,536 (from 1993-01-29) | 5,994 (from 1999-03-10) |
| Series sessions | 7,535 (1993-02-01 to 2022-12-30) | 5,993 (1999-03-11 to 2022-12-30) |
| Missing or non-positive prices | 0 | 0 |
| Open or close outside the day's low-high range | 0 | 0 |
| Open and close adjustment factors differ | 0 | 0 |
| Zero-volume or flat (open = high = low = close) bars | 0 | 0 |
| Open equal to the previous raw close | 154 (33 in 1993, 24 in 1994, at most 10 a year from 1995) | 89 (15 in 1999, at most 10 a year after) |
| Gaps over four calendar days | 2001-09-10..09-17, 2006-12-29..2007-01-03, 2012-10-26..10-31 | same three |

- Sessions per year run from 248 to 254 outside 1993 (234 sessions from SPY's inception on
  1993-01-29). No month has fewer than 15 sessions.
- QQQ's sessions are exactly SPY's sessions from QQQ's first day, so both use one calendar.
- The calendar ends on 2022-12-30, the last session of 2022, so month-end positions at the
  end of the window are complete.
- The open-equals-previous-close counts fall as quotes move from fractions to cents. They fit
  price discreteness more than vendor fills, but they cannot be told apart here and are
  disclosed.
- No reserved final-test session belongs to SPY or QQQ (the 30 reserved sessions are MCD).

### FOMC calendar

Fetched 2027-01-01 from the Federal Reserve's public pages: the per-year historical pages
1994-2020 linked from `fomc_historical_year.htm`, and `fomccalendars.htm` for 2021-2022. No
page refused scripted access. Pages, sha256 and fetch times are in `data/fomc/raw/pages.json`.

- 231 scheduled announcement days: 8 in every year from 1994 to 2022 except 2020, which has 7
  (the scheduled 2020-03-17/18 meeting was cancelled after the unscheduled 2020-03-15 cut).
- The announcement day is the last day of the meeting, so the second day of a two-day meeting.
- Excluded and counted: 35 conference calls, 5 unscheduled meetings (2013-10-16, 2014-03-04,
  2019-10-04, 2020-03-02, 2020-03-15), 4 notation votes (2020), the cancelled 2020 meeting,
  and one special meeting (2003-09-15). The special meeting links only an agenda and a
  transcript; every regular meeting page links a staff forecast (Greenbook, Bluebook or
  Tealbook), and the regular meeting was the next day.
- Every announcement day is a SPY session. Weekdays: 85 Tuesdays, 137 Wednesdays, 8 Thursdays,
  1 Friday (1994-02-04).
- 87 of the 231 announcement days fall inside a turn-of-month window.
- The turn-of-month window covers 72 sessions in every full year, 28.6% of the series.

### Costs and fees

- One order costs 0.5 bp or half a cent per share at the raw price, whichever is larger. On
  SPY that is 1.15 bp at the lowest raw close ($43.41, 1993) and 0.5 bp from about $100 a share.
  The 3x check triples it.
- The spec lists only the half-spread and the floor. The harness's 1 bp slippage term is not
  added; the 3x check (1.5 bp per side at the 0.5 bp level) equals the harness's own 1x cost.
- The 2016-2022 SPY quote spread was **not measured**: no SPY quotes are cached (the local
  SPY data are bars). The pre-registered 0.5 bp is used unchanged.
- No fees are charged, as pre-registered. Alpaca paper and live trades carry no commission;
  sells carry regulatory fees (SEC, FINRA TAF, CAT), which the paper runner books.

## Method

- **Segments.** Each session has a night (previous close to open) and a day (open to close).
  A rule sets the exposure of each segment to fully long or cash. Adjusted prices give the
  returns, so a night held across an ex-dividend date earns the dividend.
- **Orders.** A change of exposure is one market order at the close (15:59) or the open
  (09:31); the daily bar's close and open stand in for those fills. A buy is charged to the
  session it enters and a sell to the session it leaves.
- **Series edges.** Every rule starts in cash at the close before the first series session.
  Positions open on 2022-12-30 are marked at that close without a sale, like buy-and-hold.
- **Turn-of-month.** The last three and first three sessions of each month are long. The
  month positions use the realized session calendar, so the few unscheduled closures (for
  example 2012-10-29/30) move a window edge with hindsight. The first window is cut by SPY's
  inception: the rule buys at the 1993-01-29 close for the first three February sessions.
- **Daily series.** Cash days are zero-return days. Excess is the rule's net return minus
  buy-and-hold's on every session; buy-and-hold pays its one entry order.
- **Ledger rule (primary).** The 98.75% moving-block bootstrap interval (21-session blocks,
  10,000 resamples) of the mean daily excess must sit above zero, and the mean excess at 3x
  costs must be positive.
- **Deflated Sharpe.** The ledger's Sharpe is the annualised Sharpe of the daily excess
  series, as in the combination and tranche tests (`hft.portfolio.series_stats`). It is
  deflated at `ledger_trials() + 5`, counted when the rows are recorded. The strategy's own
  Sharpe and its deflated value are reported for information.
- **PBO.** The CSCV runs on the five trials' daily excess series in 16 blocks.
- **Candidate.** A trial is a candidate when it passes, its DSR is at least 0.9 and the PBO
  is below 0.5.
- **Secondary.** The strategy's Sharpe minus buy-and-hold's comes with a paired block
  bootstrap interval (same blocks for both series). It cannot pass a trial.
- **Placebo windows.** For turn-of-month and both pre-FOMC rules: 1,000 draws, each placing the
  rule's in-year window runs (same count and lengths per calendar year) at random, never
  touching. The real rule's mean excess is reported as a percentile of the draws.
- **QQQ.** The five rules run on QQQ from 1999-03-11 against buy-and-hold QQQ, on SPY's
  calendar. They are controls and cannot make a trial pass.

### Disclosed sub-period, fixed before the run

Before 2001 SPY was quoted in fractions of a dollar, so the true 1993-2000 spread was likely
wider than the cost model; the rules that trade daily are exposed the most. For each trial,
the mean excess and its interval over 2002-2022 (the first full decimal years onward) are
reported next to the full-window result. This split is a disclosure; it does not change any
verdict.

### Prior looks at the same data

The October 2026 [overnight auction test](overnight-auction-results.md) measured overnight and
intraday returns of SPY, QQQ, IWM and DIA over 2016-2024, holdout years included. The
overnight rule here is therefore not new to this data after 2016, and the 2023-2024 holdout is
not unseen for it.

## Results

Pending the single run.
