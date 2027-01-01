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

**Verdict: all five trials fail the ledger rule.** No rule beats buy-and-hold SPY after costs;
the best, overnight plus windows, trails it by 0.11 bp a day with an interval from -2.14 to
+1.93 bp. The calendar effects are real in the returns (each window beats 93% to 99.9% of
random windows of the same shape), but they are too small to pay for the days spent in cash
or the daily round trips. Per the spec, the timing lever is closed.

The data checks and the method below were committed before any return in this family was
computed (commits `4f998f2` and `a5878e7`); the single run followed on `a5878e7`.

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
| Open equal to the previous raw close | 154 (33 in 1993, 24 in 1994, 12 in 1995, at most 10 a year after) | 89 (15 in 1999, at most 10 a year after) |
| Gaps over four calendar days | 2001-09-10..09-17, 2006-12-29..2007-01-03, 2012-10-26..10-31 | same three |

- Sessions per year run from 248 to 254 outside 1993 (234 sessions from SPY's inception on
  1993-01-29). No month has fewer than 15 sessions.
- QQQ's sessions are exactly SPY's sessions from QQQ's first day, so both use one calendar.
- The calendar ends on 2022-12-30, the last session of 2022, so month-end positions at the
  end of the window are complete.
- The open-equals-previous-close counts fall as quotes move from fractions to cents. Before
  2001 price discreteness explains part of them. After that they are mostly carried prices: in
  2016-2017, 18 of the 19 such Tiingo opens differ from the Alpaca SIP open (`data/ml-broad`)
  by $0.10 to $1.98, so the vendor copied the previous close into the open. The repository
  treats a carried price as no executable quote, so a pre-declared sensitivity drops these
  sessions (below).
- Price check against the Alpaca SIP daily bars, 2016-2017 (503 sessions): Tiingo's open
  differs from the SIP open by more than one cent on 43 sessions (the 18 carried opens
  included). Closes differ by more than one cent on 255 sessions, at most $0.21, which fits
  an official closing-auction price against the SIP bar's last trade.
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
- The SPY quote spread was measured on a fixed sample with the repository's read-only
  Alpaca client (`scripts/index_timing.py spread`, 2027-01-01 02:14 UTC). The sample is the
  first session on or after the 15th of February, May, August and November, 2016-2022 (28
  sessions), from the order times 09:31:00 and 15:59:00. Each quote update counts once.
- Consolidated (SIP) quotes, 10 seconds from each order time: the median half-spread is
  0.18 bp at 09:31 (interquartile range 0.12 to 0.25) and 0.15 bp at 15:59 (0.12 to 0.18),
  about half a cent on a $190-$480 share. The pre-registered 0.5 bp is 2-4 times that.
- IEX's own book (the spec's "Alpaca/IEX" source), one minute from each order time: Alpaca's
  IEX quote archive is dense only from 2022 (45 of the 56 windows had no two-sided quote).
  In 2022 the median half-spread was 9.8 bp at 09:31 and 0.50 bp at 15:59. IEX's book is
  thin just after the open; a market order trades at the national best quote instead.
- The pre-registered 0.5 bp with the half-cent floor is used unchanged.

| Year | SIP 09:31 half-spread, bp | SIP 15:59 half-spread, bp |
| --- | ---: | ---: |
| 2016 | 0.24 | 0.23 |
| 2017 | 0.20 | 0.20 |
| 2018 | 0.19 | 0.18 |
| 2019 | 0.18 | 0.18 |
| 2020 | 0.18 | 0.15 |
| 2021 | 0.12 | 0.11 |
| 2022 | 0.25 | 0.13 |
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
- **PBO.** The CSCV runs on the five trials' daily excess series, split into 16 equal
  blocks of sessions (about 470 each). The per-fold table uses calendar years; the PBO does
  not.
- **Candidate.** A trial is a candidate when it passes, its DSR is at least 0.9 and the PBO
  is below 0.5.
- **Secondary.** The strategy's Sharpe minus buy-and-hold's comes with a paired block
  bootstrap interval (same blocks for both series). It cannot pass a trial.
- **Placebo windows.** For turn-of-month and both pre-FOMC rules: 1,000 draws, each placing the
  rule's in-year window runs (same count and lengths per calendar year) at random, never
  touching. The real rule's mean excess is reported as a percentile of the draws. The
  December-January turn-of-month window is split at New Year into its two in-year parts of
  3 sessions, so each year keeps its own count and lengths; placed apart, those two parts
  pay one more round trip a year than the real window.
- **Round trips.** The ledger's trade count, per-trade net and positive share are per round
  trip (one run of consecutive long segments), not per day.
- **QQQ.** The five rules run on QQQ from 1999-03-11 against buy-and-hold QQQ, on SPY's
  calendar. They are controls and cannot make a trial pass.

### Reading rules fixed before the run

Both rules only tighten the spec: they can demote a passing trial, never promote one.

- **Early data.** Before 2001 SPY was quoted in fractions of a dollar, so its half-spread was
  roughly 3-7 bp, not the modelled 0.5-1.15 bp. The rules that trade twice a day are exposed
  the most, and a full-window pass could come from that era alone. For each trial the mean
  excess and its interval over 2002-2022 (the first full decimal years onward) are reported.
  A trial that passes on the full window but whose 2002-2022 interval does not lie above
  zero is recorded as **pass-on-early-data-only** and leads to no paper step.
- **Carried opens.** The mean excess and its interval are also reported without the sessions
  whose Tiingo open equals the previous close (154 for SPY). A trial that passes but whose
  interval without those sessions does not lie above zero is recorded as
  **pass-on-suspect-opens** and leads to no paper step.
- Otherwise a passing trial reads as the spec says: a candidate (DSR at least 0.9 and PBO
  below 0.5) or a pass below the gate.

### Prior looks at the same data

The October 2026 [overnight auction test](overnight-auction-results.md) measured overnight and
intraday returns of SPY, QQQ, IWM and DIA over 2016-2024, holdout years included. The
overnight rule here is therefore not new to this data after 2016, and the 2023-2024 holdout is
not unseen for it.

## Results

One run on 2026-12-31 at 21:18 ET; the output is `artifacts/index-timing/summary.json`.
7,535 sessions, 1993-02-01 to 2022-12-30. The DSR uses 426 trials (`ledger_trials()` 421 plus
these 5); the controller's recording recomputes it at the ledger count of that moment.

### Trials (SPY)

Excess is the rule's net return minus buy-and-hold's, in bp per session over every session.
IR is the annualised Sharpe of that daily excess (the ledger's Sharpe and the DSR input).

| Trial | Excess bp/day | 98.75% interval | 3x excess | IR | Sharpe | Sharpe minus buy-and-hold (interval) | DSR | Verdict |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | --- |
| overnight-only | -1.49 | -3.91 to +0.94 | -3.76 | -0.24 | 0.67 | +0.09 (-0.31 to +0.50) | 0.00 | fail |
| turn-of-month | -2.05 | -4.67 to +0.62 | -2.15 | -0.32 | 0.58 | +0.01 (-0.43 to +0.43) | 0.00 | fail |
| pre-fomc-a | -3.49 | -6.28 to -0.51 | -3.55 | -0.47 | 0.63 | +0.06 (-0.51 to +0.60) | 0.00 | fail |
| pre-fomc-b | -3.90 | -6.77 to -0.93 | -3.97 | -0.53 | 0.29 | -0.29 (-0.90 to +0.24) | 0.00 | fail |
| overnight-plus-windows | -0.11 | -2.14 to +1.93 | -1.69 | -0.02 | 0.77 | +0.19 (-0.12 to +0.50) | 0.00 | fail |

Buy-and-hold SPY: +4.32 bp per session, Sharpe 0.58, $1 grew to $15.17.

- No trial's interval lies above zero and every 3x excess is negative, so all five fail.
  Nothing is a candidate and nothing passes below the gate; neither pre-run tightening had a
  pass to demote.
- PBO is 0.002. It is not evidence of skill: the trials rank by how much of the day they hold
  SPY, and that ranking is stable in every split.
- Every Sharpe-difference interval includes zero, so the spec's "risk improvement" reading
  does not hold either, and no leveraged-ETF study is motivated.
- The DSR on each rule's own Sharpe, reported for information only, is 0.74 for
  overnight-only, 0.57 for turn-of-month, 0.67 and 0.07 for the two pre-FOMC windows and 0.88
  for overnight plus windows. None reaches 0.9.

Where the returns come from, at 1x costs:

| Trial | Gross bp/day | Costs bp/day | Net bp/day | Days long (night / day) | Round trips | Net per round trip | Positive share | $1 became |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| overnight-only | 3.97 | 1.13 | 2.83 | 100% / 0% | 7,535 | +2.8 bp | 0.55 | $7.11 |
| turn-of-month | 2.33 | 0.05 | 2.28 | 29% / 29% | 360 | +47.0 bp | 0.62 | $4.80 |
| pre-fomc-a | 0.87 | 0.03 | 0.84 | 3% / 3% | 231 | +27.2 bp | 0.56 | $1.85 |
| pre-fomc-b | 0.45 | 0.03 | 0.42 | 3% / 3% | 231 | +13.7 bp | 0.56 | $1.34 |
| overnight-plus-windows | 5.00 | 0.79 | 4.21 | 100% / 31% | 5,238 | +6.0 bp | 0.55 | $17.91 |

- The night carries almost all of SPY's return: 3.97 of 4.32 bp a session before costs. The
  intraday-only control earns 0.35 bp before costs and -0.79 bp after.
- Overnight plus windows earns more than buy-and-hold before costs (+0.68 bp a session) and
  loses 0.11 bp after them.
- It also compounded further ($17.91 against $15.17) because it carried less volatility. That
  comparison is outside the pre-registered rule, and at 3x costs its excess falls to -1.69 bp
  a session.

### Placebo windows

Mean excess of the real rule against 1,000 random placements of the same windows.

| Rule | Real, bp/day | Placebo mean | Placebo 5th to 95th percentile | Real rule's percentile |
| --- | ---: | ---: | --- | ---: |
| turn-of-month | -2.05 | -3.15 | -4.09 to -2.18 | 96.9 |
| pre-fomc-a | -3.49 | -4.23 | -4.62 to -3.86 | 99.9 |
| pre-fomc-b | -3.90 | -4.23 | -4.65 to -3.87 | 92.9 |

- The announcement-day window beats all but one random draw. Its 0.74 bp a session over the
  placebo mean is about 24 bp per announcement day, the size of the published pre-FOMC drift.
- The turn-of-month window beats 96.9% of the draws, about 3.9 bp per window session.
- These are effects in the returns, not in the strategies: each rule still trails
  buy-and-hold, because it sits in cash on the other 71% to 97% of sessions.

### Reading rules and sensitivities

| Trial | 2002-2022 excess (interval) | Without the 154 carried opens (interval) |
| --- | --- | --- |
| overnight-only | -2.00 (-4.85 to +0.86) | -1.35 (-3.86 to +1.18) |
| turn-of-month | -1.74 (-4.88 to +1.44) | -1.94 (-4.76 to +0.82) |
| pre-fomc-a | -2.82 (-6.33 to +0.83) | -3.40 (-6.33 to -0.34) |
| pre-fomc-b | -3.71 (-7.14 to -0.07) | -3.83 (-6.75 to -0.78) |
| overnight-plus-windows | -0.43 (-2.92 to +2.01) | +0.07 (-2.12 to +2.24) |

Both views agree with the full window: no interval lies above zero.

### Controls (not trials)

| Control | Sessions | Excess bp/day | 98.75% interval | 3x excess | Sharpe | Buy-and-hold Sharpe |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| intraday-only (SPY) | 7,535 | -5.11 | -6.79 to -3.31 | -7.38 | -0.13 | 0.58 |
| qqq-overnight-only | 5,993 | -0.06 | -4.07 to +4.17 | -3.61 | 0.76 | 0.41 |
| qqq-turn-of-month | 5,993 | -2.49 | -6.70 to +1.69 | -2.66 | 0.34 | 0.41 |
| qqq-pre-fomc-a | 5,993 | -3.39 | -8.05 to +1.52 | -3.51 | 0.57 | 0.41 |
| qqq-pre-fomc-b | 5,993 | -4.05 | -8.96 to +1.03 | -4.16 | 0.25 | 0.41 |
| qqq-overnight-plus-windows | 5,993 | +0.69 | -2.67 to +3.99 | -1.77 | 0.66 | 0.41 |
| qqq-intraday-only | 5,993 | -8.00 | -10.90 to -4.99 | -11.55 | -0.37 | 0.41 |

QQQ (1999-03-11 to 2022-12-30, buy-and-hold +4.54 bp a session) tells the same story. Its
night earns more than its whole day before costs (6.25 against 4.54 bp), but its lower share
price makes the half-cent floor bind, and the daily round trips cost 1.78 bp a session.

### Per calendar year

Excess over buy-and-hold in bp per session; buy-and-hold's own mean for reference.

| Year | Buy-and-hold | overnight-only | turn-of-month | pre-fomc-a | pre-fomc-b | overnight-plus-windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1993 | +3.72 | -0.39 | -1.89 | -3.72 | -3.72 | +0.64 |
| 1994 | +0.38 | +0.87 | -1.29 | -0.72 | +0.11 | -0.07 |
| 1995 | +12.94 | -11.94 | -6.68 | -11.25 | -13.29 | -4.66 |
| 1996 | +8.35 | -2.62 | -6.16 | -7.48 | -8.63 | -1.81 |
| 1997 | +12.22 | -1.70 | -3.02 | -12.79 | -9.21 | +2.66 |
| 1998 | +10.99 | -1.89 | -13.27 | -9.40 | -9.13 | -6.58 |
| 1999 | +8.01 | +6.03 | -2.43 | -6.16 | -5.73 | +6.67 |
| 2000 | -2.93 | +11.54 | +5.81 | +3.13 | +5.33 | +11.96 |
| 2001 | -4.07 | -2.56 | +4.30 | +3.26 | +5.32 | -3.16 |
| 2002 | -8.27 | +3.43 | +2.71 | +8.68 | +3.93 | -0.11 |
| 2003 | +10.39 | -8.58 | -3.07 | -8.74 | -8.62 | -2.25 |
| 2004 | +4.28 | -2.74 | -0.65 | -3.52 | -4.53 | +0.48 |
| 2005 | +2.08 | +2.84 | +0.83 | -2.25 | -1.95 | +3.79 |
| 2006 | +6.06 | -3.17 | -2.67 | -5.68 | -5.79 | -0.26 |
| 2007 | +2.50 | +2.30 | -1.63 | -0.58 | -1.10 | +3.37 |
| 2008 | -14.77 | +8.87 | +12.33 | +19.35 | +16.12 | +10.85 |
| 2009 | +10.69 | -8.49 | -11.28 | -7.05 | -9.53 | -7.84 |
| 2010 | +6.20 | -4.06 | -0.29 | -5.65 | -6.83 | -1.92 |
| 2011 | +1.79 | -0.48 | +1.99 | -1.15 | -5.47 | +0.31 |
| 2012 | +6.26 | -4.82 | -1.89 | -4.27 | -6.22 | -0.50 |
| 2013 | +11.36 | -6.97 | -7.72 | -11.20 | -10.65 | -3.89 |
| 2014 | +5.26 | -2.06 | -4.73 | -4.70 | -4.22 | -1.08 |
| 2015 | +0.97 | -0.01 | -1.04 | +0.10 | -0.13 | -0.17 |
| 2016 | +4.84 | -6.44 | -3.94 | -5.21 | -4.41 | -4.50 |
| 2017 | +7.92 | -3.33 | -5.17 | -7.62 | -7.63 | -2.12 |
| 2018 | -1.28 | +5.88 | +0.65 | -0.06 | +2.00 | +3.56 |
| 2019 | +11.10 | -6.44 | -8.68 | -11.01 | -10.79 | -6.45 |
| 2020 | +8.89 | -3.30 | -3.23 | -6.98 | -7.62 | +0.64 |
| 2021 | +10.37 | -4.83 | -10.72 | -10.23 | -10.92 | -6.74 |
| 2022 | -6.82 | +0.49 | +11.60 | +8.44 | +6.44 | +5.91 |

The rules win in falling years (2000-2002, 2008, 2018, 2022) and lose in rising ones, which is
what cash exposure does. Overnight plus windows beats buy-and-hold in 12 of 30 years.

## Decision

Fail, as the spec defines it: no trial passes the ledger rule, so the timing lever is closed
and no paper or leveraged-ETF study follows. The controller records the five trial rows (no
controls) once, with `summarize --expected 5 --record`, at the ledger count of that moment.

## Limitations

- The daily bar's open and close stand in for 09:31 and 15:59 market orders; neither is the
  price such an order gets.
- The 1993-2000 costs are likely understated (fractional quotes), which favours the daily
  round-trip rules; they fail anyway.
- 154 SPY opens are carried prices or ties; the sensitivity without them agrees.
- The realized calendar places a few month-end windows with hindsight after unscheduled
  closures.
- The 2016-2024 overnight returns had been looked at before (see above).
