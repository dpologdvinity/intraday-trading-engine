# Pre-registration: closed-end fund discount reversion, long-only (family M, 2027-01-02)

From the survey (docs/research/2026-12-31-small-capital-trading-survey.md) and the feasibility memo
(docs/research/2027-01-02-kalshi-cef-feasibility.md). Written before any discount series or return
is computed. Owner delegated all decisions.

## Data (local only, never committed)

- Universe: US exchange-listed traditional closed-end funds (no interval funds, BDCs, SPACs or
  ETFs) as listed by Tiingo's supported-tickers file with a matching NAV series under the
  `X<ticker>X` symbol. Names are taken as of each decision date from the Tiingo listing dates
  (start and end), so funds that later liquidated or merged stay in the sample while listed.
  Funds whose NAV series has fewer than 252 sessions or more than 10% missing days in the trailing
  year are excluded on that date and counted.
- Prices: Tiingo daily bars (raw close for costs, adjusted for returns; distributions reinvested
  through the adjusted series); NAV: the Tiingo NAV series, aligned by date. Development window
  2010-01-04..2022-12-30; holdout 2023-2024 and the test years never read.
- A NAV symbol mapping audit is run and committed before any return: share of funds with a NAV
  series, spot check of 30 mappings against sponsor NAVs, and the list of excluded names.
- Costs: half-spread 15 bp per side (conservative for mid-size funds; 25 bp for funds below $20
  million of trailing 63-day dollar volume) plus the half-cent floor; the repository's 3x-cost
  check; execution at the close of t+1 because NAVs post after midnight.

## Rules (4 trials)

Discount = price / NAV - 1. Z-score = (discount - 252-session mean) / 252-session standard
deviation, computed with data through t.
1. `cef-z2-h63`: enter long at the close of t+1 when z(t) <= -2; exit when z >= 0 or after 63
   sessions; at most 10 funds, equal weight, no more than 3 in one sector (Tiingo/sponsor sector).
2. `cef-z2-h126`: the same with a 126-session maximum hold.
3. `cef-z15-h63`: entry at z <= -1.5, exit at z >= 0 or 63 sessions.
4. `cef-rank-top10-h63`: monthly, the 10 funds with the widest discount relative to their own
   252-session mean (no z threshold), hold 63 sessions.

Controls (not trials): equal-weight basket of all eligible funds (the benchmark for excess);
each fund's own NAV return over the held window (price-NAV convergence vs NAV drift); random
entries matched by date and count; the 2022 rate-shock year alone; a version excluding funds
under activist campaigns if a free list is available (disclosed otherwise).

## Statistics and pass rule

Entry-day cohort series per the harness; folds by calendar year 2011-2022; block bootstrap
98.75%; 3x costs; deflated Sharpe at `ledger_trials() + 4` in the ledger form and the full form
(conventions v2); CSCV PBO across the 4 variants. Pass: interval low > 0, 3x > 0, excess over the
equal-weight CEF basket > 0. Candidate: DSR >= 0.9 (ledger form) and PBO < 0.5. `--record` once
by the controller.

## What a result means

Candidate: a CEF sleeve spec follows (holdout step, probation in the paper portfolio; Alpaca
tradability check of the fund list). Pass below the gate: forward paper evidence only, as a
shadow sleeve. Fail: the lever is closed. Depends on an active Tiingo subscription for the NAV
download (owner item).
