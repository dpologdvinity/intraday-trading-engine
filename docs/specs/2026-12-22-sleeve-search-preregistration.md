# Pre-registration: sleeve search

Written and committed before `scripts/sleeve_search.py` is run on real data. Part of
plan 2 of the [multi-horizon profit system](2026-12-21-multi-horizon-profit-system-design.md).

## Question

Can a cost-aware tree model, refit every year, trade the whole 68-name universe either
intraday (open to close) or overnight (close to next open) and earn more per day than
holding the same names, after costs, in development years it has not trained on? The
answer decides which model sleeves, if any, are frozen for the one holdout run.

## Rule set

The 36 variants of `hft.ml.sleeve_search.GRID`, fixed before the run:

- Horizon: intraday, overnight.
- Margin multiple: 1.0, 1.5, 2.0. A name is traded when the predicted net return is at
  least this multiple of its round-trip decision cost.
- Names per day: all that clear the margin, or the 5 or 10 highest predictions.
- LightGBM parameters: library defaults of `hft.ml.models.train_lightgbm`, or
  `num_leaves=15`, `min_data_in_leaf=400`.

Inputs are the 21 daily features of `hft.ml.features.daily_frame` plus a constant horizon
flag. The target is the net label: gross return minus the round-trip cost. Seed 0, 4
LightGBM threads, a 2000-round cap with early stopping on the last 15% of training days.
Nothing in the grid changes after the run starts. A variant that crashes is rerun
unchanged; a variant is never added, dropped or re-parameterised after seeing results.

## Data and folds

Development years only (2016-2022; 68 symbols, daily bars). Bars and features are read
with a 2022 year cap, so holdout (2023-2024) and test (2025+) files are never opened.
Walk-forward folds validate 2019, 2020, 2021 and 2022. Each fold trains on every earlier
session minus a 21-session embargo before the validation year, and scores that year once.

## Costs

- Intraday: entry and exit both at the row's open-based side cost, which is the
  symbol's estimated half-spread (raised to a half-cent floor) plus 1 bp slippage.
- Overnight: market-on-close entry and market-on-open exit through the auctions. Each
  side costs 1 bp slippage plus $0.005 per share, as in `scripts/overnight_auction.py`,
  with no spread, because auction orders cross none. The selection margin is priced at the
  decision close, so the next open never influences which names are bought; realised
  returns price the exit at the actual open.
- Stress: the same predictions rescored at 3x costs (the 3x run reprices the selected
  trades; it does not re-choose them).
- Caveat: bars are split- and dividend-adjusted, so the per-share fee and half-cent floor
  measured against early adjusted prices are overstated in basis points (issue #21).
  Costs are pessimistic for names that later split; the bias is not corrected here.
- A selected name with no exit price (no next open) stays in the book at a 0.0 return and
  is reported as unresolved.

## Statistics and pass rule

Per fold, `hft.ml.evaluate.report`: trades, net return per trade, the daily difference
to holding the equal-weight universe over the same horizon, a bootstrap interval and the
Sharpe ratio. A variant's development score is the mean of the four folds' daily
differences, and its Sharpe is the mean fold Sharpe. A variant passes only if all hold:

1. The mean daily difference to holding is above 0.
2. The validation-year total return at 3x costs is above 0 in every fold.
3. The deflated Sharpe, computed from the mean fold Sharpe over the pooled out-of-sample
   days, is above 0.5. Trials are the idea-ledger count at run time (125: 124 earlier ML
   variants plus the one row already there) plus these 36, so 161.

Every variant, pass or fail, is appended to the idea ledger.

## Freeze rule

The probability of backtest overfitting (PBO, `hft.ml.rl_train.pbo`: combinatorially
symmetric cross-validation, 16 blocks) is computed over the 36 variants' pooled
out-of-sample daily returns.

- PBO must be below 0.5 for any freeze. At 0.5 or above, or with no PBO estimate, no
  variant is frozen, whatever passed.
- With PBO below 0.5, the frozen set is the up to three passing variants with the highest
  mean daily difference. If none passed, the frozen set is empty.
- The holdout (2023-2024) is run once, by Task 7, on the frozen set only, after this file
  and the development results are committed. An empty frozen set means no holdout run.
- The development dry run of the portfolio backtest repeats with the frozen variants'
  out-of-sample series as series sleeves. If the frozen set is empty, it uses the single
  best variant by mean daily difference, labelled as not frozen and not a candidate.

## Limits

- Four validation years are one short, regime-specific sample (2020 and 2022 are
  unusual), and the folds' training windows overlap, so the folds are not independent.
- Tree models only; the neural and GPU variants belong to a later plan.
- The deflated Sharpe uses the mean fold Sharpe, not a Sharpe of the pooled series.
- The daily difference compares a sleeve that trades few names with an all-universe
  holding return, so a sleeve in cash on most days can lose to holding even when its
  trades are profitable. That is the stated test: the sleeve must beat holding.
- Transfers between sleeves are cost-free in the portfolio dry run.
- Results go to `docs/sleeve-search-results.md` either way.
