# Pre-registration: long-only index timing effects (family K, 2026-12-31)

Owner instruction (2026-12-31): the research has not tried hard enough to be as profitable as a
day trader or quant. Agent's reasoning: every family so far selects stocks inside the S&P 500 on
7-22 years of data, where survivorship and statistical power limit what can be proven. Index-level
timing effects documented in the literature (overnight return premium: Lou, Polk and Skouras 2019;
turn-of-month: Lakonishok and Smidt 1988, McConnell and Xu 2008; pre-FOMC announcement drift:
Lucca and Moench 2015) are long-only, trade one liquid ETF with costs near one basis point, and
have about 30 years of clean daily data with no survivorship problem. Written before any return
in this family is computed. Owner delegated all decisions.

## Data

- SPY daily bars (Tiingo, open/high/low/close and adjusted fields; from 1993-02 onward) through
  2022-12-30; `data/tiingo/SPY.parquet` (downloaded if absent with the existing client). Raw
  closes feed the half-cent floor; adjusted open/close feed returns: overnight return =
  adjOpen_t / adjClose_{t-1} - 1, intraday return = adjClose_t / adjOpen_t - 1.
- QQQ (from 1999-03) is a disclosed robustness control only; it cannot make a trial pass.
- Scheduled FOMC announcement dates 1994-2022 from the Federal Reserve's published calendars
  (fetched once, cached in `data/fomc/dates.json` with the source URLs; unscheduled meetings
  excluded and counted). Two-day meetings use the second (announcement) day.
- Trading calendar from the SPY bars. Holdout 2023-2024 and the test years are never read.

## Rules (5 trials, all on SPY, development window 1993-02..2022-12)

1. `overnight-only`: buy at every close, sell at the next open (market orders 15:59 / 09:31).
2. `turn-of-month`: long from the close of the 4th-to-last session of each month through the close
   of the 3rd session of the next month; cash otherwise.
3. `pre-fomc-a`: long from the close of the session before a scheduled FOMC announcement day to the
   close of the announcement day.
4. `pre-fomc-b`: long from the close two sessions before the announcement day to the close of the
   session before it (the pure pre-announcement day).
5. `overnight-plus-windows`: long every night; also long during the day inside the turn-of-month
   and pre-FOMC (rule 3) windows; flat intraday otherwise.

Controls (not trials): buy-and-hold SPY; `intraday-only` (the mirror of rule 1); placebo windows
for rules 2-4 (random windows of the same length and count per year, 1,000 draws, reported as the
percentile of the real rule); QQQ versions of all five.

## Costs

Half-spread 0.5 bp per side for SPY (conservative against the usual one-cent spread on a
$100-$480 share; the measured 2016-2022 Alpaca/IEX quote spread is recorded alongside) plus the
half-cent-per-share floor on raw prices; the harness's 3x-cost check; no other fees (paper and
live fee schedules are recorded for disclosure).

## Statistics and pass rule

Daily strategy return series (cash earns zero). Folds by calendar year (30 folds). Primary, the
ledger rule: excess over buy-and-hold SPY after costs, block bootstrap 98.75% CI low > 0, 3x-cost
excess > 0. Deflated Sharpe at `ledger_trials() + 5`; PBO by the CSCV on the five variants.
Candidate: DSR >= 0.9 and PBO < 0.5. Secondary (disclosed, cannot pass a trial by itself): the
strategy's Sharpe minus buy-and-hold's Sharpe with a bootstrap CI; a positive Sharpe difference
with non-positive excess is a risk improvement, not a return improvement, and only motivates a
separate leveraged-ETF implementation study. `--record` once for the family.

## What a result means

Candidate: pre-register the paper implementation (orders at 15:59/09:31, SPY, the rolling guard)
and the leveraged-ETF sizing study. Pass below the gate: forward paper evidence on the plain ETF
only. Fail: the timing lever is closed and the record says so.

## Amendment (2026-12-31, before any return in this family)

A pre-run review noted that SPY was quoted in fractions of a dollar before 2001, so its
half-spread was roughly 3-7 bp rather than the modelled 0.5-1.15 bp, and the rules that trade
twice a day could pass on that era alone. Tightening, fixed before the run: a trial that passes
on the full window but whose 2002-2022 sub-period excess interval includes zero (or lies below
it) is recorded as pass-on-early-data-only and leads to no paper step. Likewise, a trial that
passes but not once the sessions with a carried open (Tiingo open equal to the previous close,
a vendor fill in 18 of 19 checked 2016-2017 cases) are dropped is recorded as
pass-on-suspect-opens and leads to no paper step. Neither rule can promote a trial.
