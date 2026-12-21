# Pre-registration: corrected-cost sleeve re-run

Written and committed before any run under the corrected costs. It follows
[the sleeve-search pre-registration](2026-12-22-sleeve-search-preregistration.md) and
closes issue #21. That earlier run and its results stay as the record; this run is a new
experiment that adds rows to the idea ledger and never replaces old ones.

## Question

The first sleeve search and the first dry runs priced every per-share cost (the half-cent
spread floor and the $0.005 auction fee) on split- and dividend-adjusted prices. For
names that later split, early adjusted prices sit far below the prices actually traded
(NVDA in 2016: about $0.78 adjusted, about $32 traded), so those costs were overstated in
basis points and the bias was pessimistic. Do the sleeve search, the momentum row and the
portfolio dry runs change when the same costs are measured on the traded price?

## What changes, and nothing else

Per-share costs use the traded price instead of the adjusted price:

    factor = raw close / adjusted close,    traded price = adjusted price * factor

The raw close comes from the unadjusted daily bars in `data/ml/1DayRaw` (issue #21,
`hft.ml.download --raw-daily`), matched to the adjusted bars by New York session date. An
open and a close of the same session share that session's factor. A session without a
usable raw close borrows the factor of the nearest earlier session that has one, or 1.0
when none precedes it (a symbol with no raw bars is priced as adjusted, as before).

- Intraday: both legs belong to one session, so one factor prices the open-based
  half-cent floor on entry and exit.
- Overnight: the entry at the close uses that session's factor. The exit at the next open
  uses the NEXT session's factor, because a split between the two legs changes the share
  count and not the return. The per-share auction fee is divided by the traded price of
  each leg.
- Decision cost (the selection margin) uses only prices known at entry: the entry
  session's factor, never the next session's.
- Gross returns stay on adjusted prices, which are scale-free.

Everything else is unchanged from the sleeve-search pre-registration: the 36-variant
grid of `hft.ml.sleeve_search.GRID`, features, target definition, seed 0, 4 LightGBM
threads, round cap and early stopping, development years only (2016-2022) with the 2022
year cap on every read, the four walk-forward folds (2019-2022) with the 21-session
embargo, the half-spread estimates, the 1 bp slippage, the unresolved-position handling,
the pass rule, the PBO rule and the freeze rule. No variant is added, dropped or
re-parameterised after the results are seen; a crashed variant is rerun unchanged.

## 3x stress, stated correctly

The first pre-registration said the 3x run reprices the selected trades without
re-choosing them. That is not what the code does. `hft.ml.sleeve_train` re-selects the
trades at 3x: a name is traded only when its predicted net return clears 3 times the
decision cost times the variant's margin multiple (`cost_3x` in the margin comparison),
and the realised returns are then scored at 3x costs. So the 3x total is a stricter
strategy at triple costs, not the 1x trade set repriced. This re-run keeps that code and
states it accurately.

## Pass rule, PBO and freeze rule

Unchanged. A variant passes only if the mean of the four folds' daily differences to
holding is above 0, the validation-year total at 3x costs is above 0 in every fold, and
the deflated Sharpe from the mean fold Sharpe is above 0.5. The probability of backtest
overfitting (`hft.ml.rl_train.pbo`, 16 blocks, over the 36 variants' pooled out-of-sample
daily returns) must be below 0.5 for any freeze. The frozen set is the up to three
passing variants with the highest mean daily difference, or empty. If anything is
frozen, the holdout (2023-2024) is still unspent; spending it needs the owner's go-ahead
and a separate commit after the development results are published.

## Trials

The deflated Sharpe counts every idea ever tried. The ledger now has 37 rows (the
momentum row and the 36 earlier sleeve rows) on top of the 124 earlier ML variants, so
161 trials before this run.

- Momentum row (`--signal momentum --param lookback=252 --param skip=21 --param top=10
  --hold 21`, development split): 161 + 1 = 162 trials.
- Sleeve grid: the ledger then has 38 rows, so 162 + 36 = 198 trials for every variant of
  the new grid.
- Dry runs: the portfolio backtest counts the ledger rows at run time, so it reports 198 trials.

The old rows are not edited. The new rows repeat the old names, so a reader tells them
apart by position: the first 37 ledger rows used the adjusted-price floor, and every row
after them was written by this re-run. The row date is the run date, which can be
2026-12-21 or 2026-12-22 depending on when the runs finish.

## Runs, in order

1. `scripts/try_idea.py --signal momentum --param lookback=252 --param skip=21
   --param top=10 --hold 21 --record`
2. `scripts/sleeve_search.py --root data/ml --out artifacts/sleeves-rawfloor --threads 4`
   (a new output directory; the old `artifacts/sleeves` stays untouched)
3. `scripts/portfolio_backtest.py --root data/ml --split development`
4. The series dry run with the best variant of the new grid (frozen if any variant is
   frozen, else the best by mean daily difference, labelled not frozen and not a
   candidate), written to `docs/portfolio-backtest-series-results.md`.

Alongside the runs, `hft.ideas.harness.factor_fallbacks` reports, per symbol, the traded
development sessions whose factor was borrowed or defaulted. Those counts are reported
with the results.

## Limits

- All limits of the sleeve-search pre-registration still apply: four short validation
  years, overlapping training windows, tree models only, the deflated Sharpe taken from
  the mean fold Sharpe, and cost-free transfers between sleeves in the dry run.
- The same data and the same 36 variants are scored again, so this is a second look at the
  same development years, not new evidence; the trial count above accounts for it.
- The earlier ML search, RL search and analyst-upgrade results
  ([ML day trader](../ml-daytrader-results.md), [analyst upgrade](../analyst-upgrade-results.md))
  were produced under the adjusted-price floor and are not rerun. The standalone
  historical scripts that read `data/daily-bars` (`intraday_momentum.py`,
  `overnight_auction.py`, `multiday_rules.py`) are unchanged and their published results
  stand.
- Results go to `docs/sleeve-search-results.md` and the two dry-run documents either way.
