# Sleeve search: development results

Evaluation of the [pre-registered sleeve search](specs/2026-12-22-sleeve-search-preregistration.md). **No variant passed, so no sleeve is frozen and the holdout is not run.** Every one of the 36 variants trails holding the same names in mean daily return, and none is positive at 3x costs in all four validation years. The best variant per horizon, by mean daily difference to holding:

| Horizon | Best variant | Daily difference | Mean Sharpe | Deflated Sharpe | Folds positive at 3x | Passed |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Intraday | intraday-m2-topall-nl15-md400 (`bd0dcfd46726`) | -2.28 bp/day | 0.21 | 0.01 | 0 / 4 | no |
| Overnight | overnight-m1-top10-default (`7905787292cb`) | -1.41 bp/day | 0.24 | 0.01 | 2 / 4 | no |

The probability of backtest overfitting (PBO) of the grid is 0.34, below the 0.5 freeze limit, which is moot because nothing passed. The deflated Sharpe (DSR) counts 161 trials. The best DSR of any variant is 0.08, against the 0.5 needed.

**Update:** the same grid re-run with per-share costs on traded prices is in [Corrected costs (2026-12-21)](#corrected-costs-2026-12-21). It also finds no passing variant. The tables and numbers on this page above that section are the first run, with the adjusted-price cost floor.

The pre-registration file is dated 2026-12-22 in its name, but it was committed on 2026-12-21 (commit a190b2c), before the run.

```bash
.venv/bin/python scripts/sleeve_search.py --root data/ml --out artifacts/sleeves --threads 4
```

## Scope

Development years only (2016-01-04 to 2022-12-30, 68 symbols, daily bars); the holdout and test years are never opened. Four walk-forward folds validate 2019, 2020, 2021 and 2022. Each fold trains on all earlier sessions minus a 21-session embargo and scores its year once, so the pooled out-of-sample series has 1008 sessions. Each variant is a LightGBM model on the 21 daily features plus a horizon flag, refit every year, predicting the return net of round-trip costs. It buys every name whose predicted net return clears a multiple of its decision cost (optionally only the top 5 or 10 names that day) and holds each for one session, equal weight. Holding is the equal-weight return of the whole universe over the same horizon, before costs. The run took 3 minutes 25 seconds of wall time on CPU cores 0-3 and 6-9 with 4 LightGBM threads, and the log is complete (36 of 36).

## Grid

36 variants: horizon (intraday, overnight) x margin multiple (1.0, 1.5, 2.0) x names per day (all, 5, 10) x LightGBM parameters (defaults, or 15 leaves with at least 400 rows per leaf). A trade needs the predicted net return to be at least the margin multiple times the cost it must clear. Pass rule, fixed before the run: a mean daily difference to holding above 0 bp, a validation-year total return above 0% at 3x costs in every fold, and a deflated Sharpe above 0.5, computed from the mean fold Sharpe over the pooled out-of-sample days. A freeze additionally needs a PBO below 0.5.

Costs: intraday pays each symbol's half-spread (floored at half a cent) plus 1 bp slippage on both sides. Overnight uses market-on-close entries and market-on-open exits, each side costing 1 bp slippage plus $0.005 per share and no spread, because auction orders cross none. This is the convention of `scripts/overnight_auction.py`. The 3x run re-selects with a 3x margin and realises returns at 3x costs, so it trades less; a fold with no trade has a 3x total of exactly 0%, which does not count as positive.

Deviation from the pre-registration: its Costs section says the 3x run "reprices the selected trades; it does not re-choose them". That sentence was wrong about the code, which had been committed before the run. The code re-selects at the 3x margin, as described above. The pass rule, the grid and the data are as registered. The error was found after the run log had been read, and the registration file is left as committed.

## Intraday: best variant

intraday-m2-topall-nl15-md400 (`bd0dcfd46726`): -2.28 bp/day, mean Sharpe 0.21, DSR 0.01.

| Year | Trades | Net bp/trade | Daily difference bp/day | Sleeve total | Holding total | 3x total | Unresolved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019 | 0 | +0.0 | -6.5 | +0.0% | +17.1% | +0.0% | 0 |
| 2020 | 0 | +0.0 | -0.8 | +0.0% | -0.1% | +0.0% | 0 |
| 2021 | 666 | -0.1 | -0.4 | +3.3% | +3.6% | -1.0% | 0 |
| 2022 | 3242 | -10.7 | -1.4 | -1.6% | +0.8% | -6.8% | 0 |

The model made no trade in 2019 or 2020 at the 2.0x margin, so those years score 0% against holding's +17.1% and -0.1%. In 2021 it matched holding closely (+3.3% against +3.6%) and in 2022 it lost 1.6% where holding gained 0.8%. It traded on 102 of 1008 sessions. At 3x costs it loses in 2021 and 2022.

## Overnight: best variant

overnight-m1-top10-default (`7905787292cb`): -1.41 bp/day, mean Sharpe 0.24, DSR 0.01.

| Year | Trades | Net bp/trade | Daily difference bp/day | Sleeve total | Holding total | 3x total | Unresolved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019 | 359 | +16.3 | -1.5 | +16.4% | +20.7% | +0.3% | 0 |
| 2020 | 1302 | +12.4 | +5.5 | +46.5% | +29.0% | +8.1% | 0 |
| 2021 | 50 | -26.4 | -11.5 | -1.3% | +31.3% | +0.0% | 0 |
| 2022 | 1439 | -15.2 | +1.8 | -14.2% | -17.7% | -12.5% | 10 |

It earned +16.3 and +12.4 bp per trade net in 2019 and 2020 and beat holding in 2020 (+46.5% against +29.0%) and in 2022 (-14.2% against -17.7%, a year both lost). It trailed holding in 2019 (+16.4% against +20.7%) and in 2021, where 50 trades at -26.4 bp each left it at -1.3% while holding gained +31.3%. It also lost 15.2 bp per trade in 2022. Over 2021-2022 its pooled return is -15.3%. It traded on 395 of 1008 sessions. The 10 unresolved positions are not halts. They are the ten entries of the final row, 2022-12-30, whose exit open falls in 2023, past the development year cap. They stay in the book at 0.0%, and that convention also drops the entry cost they paid.

## All 36 variants

| Variant | Id | Trades | Daily difference bp/day | Mean Sharpe | DSR | Folds positive at 3x | Passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| intraday-m1-topall-default | 7e5bd5300f44 | 5405 | -3.92 | -0.05 | 0.00 | 2 / 4 | no |
| intraday-m1-topall-nl15-md400 | ac509589becc | 5617 | -4.57 | -0.04 | 0.00 | 1 / 4 | no |
| intraday-m1-top5-default | 68be0cdc6c93 | 644 | -3.57 | -0.02 | 0.00 | 2 / 4 | no |
| intraday-m1-top5-nl15-md400 | 4fd45f419a36 | 589 | -4.84 | 0.03 | 0.00 | 1 / 4 | no |
| intraday-m1-top10-default | af93792f5c19 | 1213 | -4.20 | -0.06 | 0.00 | 2 / 4 | no |
| intraday-m1-top10-nl15-md400 | 0c41c25a5b4f | 1106 | -5.00 | -0.03 | 0.00 | 1 / 4 | no |
| intraday-m1.5-topall-default | 5d79f29a203d | 4245 | -2.65 | 0.19 | 0.01 | 2 / 4 | no |
| intraday-m1.5-topall-nl15-md400 | e55f605af0fe | 4578 | -3.66 | -0.25 | 0.00 | 1 / 4 | no |
| intraday-m1.5-top5-default | c76ca155160a | 541 | -3.30 | 0.10 | 0.01 | 2 / 4 | no |
| intraday-m1.5-top5-nl15-md400 | c360ef129216 | 497 | -3.92 | -0.17 | 0.00 | 1 / 4 | no |
| intraday-m1.5-top10-default | 4fedd8d03e08 | 1020 | -3.15 | 0.15 | 0.01 | 2 / 4 | no |
| intraday-m1.5-top10-nl15-md400 | 970f9568b09a | 921 | -4.00 | -0.20 | 0.00 | 1 / 4 | no |
| intraday-m2-topall-default | 55c8abead22c | 2750 | -3.72 | -0.04 | 0.00 | 2 / 4 | no |
| intraday-m2-topall-nl15-md400 | bd0dcfd46726 | 3908 | -2.28 | 0.21 | 0.01 | 0 / 4 | no |
| intraday-m2-top5-default | ca66ef8eb4f2 | 351 | -3.55 | 0.04 | 0.00 | 2 / 4 | no |
| intraday-m2-top5-nl15-md400 | 3e33e8ee429c | 440 | -2.60 | 0.17 | 0.01 | 0 / 4 | no |
| intraday-m2-top10-default | 54856dbf16e4 | 649 | -3.58 | 0.04 | 0.00 | 2 / 4 | no |
| intraday-m2-top10-nl15-md400 | c62da6b773fd | 820 | -2.61 | 0.22 | 0.01 | 0 / 4 | no |
| overnight-m1-topall-default | 12ebabbbfcae | 14482 | -2.03 | 0.22 | 0.01 | 1 / 4 | no |
| overnight-m1-topall-nl15-md400 | acef0723bd9c | 11939 | -6.00 | -0.06 | 0.00 | 3 / 4 | no |
| overnight-m1-top5-default | db4efa55bbf4 | 1692 | -1.72 | 0.05 | 0.00 | 2 / 4 | no |
| overnight-m1-top5-nl15-md400 | 31f5ca1aac39 | 1545 | -5.58 | -0.19 | 0.00 | 3 / 4 | no |
| overnight-m1-top10-default | 7905787292cb | 3150 | -1.41 | 0.24 | 0.01 | 2 / 4 | no |
| overnight-m1-top10-nl15-md400 | bf0faa549186 | 2807 | -5.08 | 0.08 | 0.01 | 3 / 4 | no |
| overnight-m1.5-topall-default | adaebfe4c423 | 11838 | -3.82 | 0.42 | 0.03 | 2 / 4 | no |
| overnight-m1.5-topall-nl15-md400 | 47194b8f9290 | 9496 | -2.61 | 0.49 | 0.04 | 1 / 4 | no |
| overnight-m1.5-top5-default | 1d008b13f61f | 1438 | -2.91 | 0.44 | 0.04 | 2 / 4 | no |
| overnight-m1.5-top5-nl15-md400 | cf709ab90873 | 1277 | -1.52 | 0.56 | 0.06 | 1 / 4 | no |
| overnight-m1.5-top10-default | bbd054d122f2 | 2689 | -3.01 | 0.47 | 0.04 | 2 / 4 | no |
| overnight-m1.5-top10-nl15-md400 | 4685fbc13ea0 | 2284 | -1.63 | 0.64 | 0.08 | 1 / 4 | no |
| overnight-m2-topall-default | cdc832fd30fd | 10005 | -4.41 | 0.15 | 0.01 | 1 / 4 | no |
| overnight-m2-topall-nl15-md400 | 54fc37c8be8b | 7710 | -5.39 | 0.36 | 0.02 | 1 / 4 | no |
| overnight-m2-top5-default | f6674fdb83c6 | 1278 | -2.99 | 0.22 | 0.01 | 1 / 4 | no |
| overnight-m2-top5-nl15-md400 | 7cffcf8e6fda | 1024 | -4.97 | 0.32 | 0.02 | 1 / 4 | no |
| overnight-m2-top10-default | 57ba6c164297 | 2379 | -3.82 | 0.13 | 0.01 | 1 / 4 | no |
| overnight-m2-top10-nl15-md400 | d2005d415b18 | 1872 | -4.96 | 0.42 | 0.03 | 1 / 4 | no |

Across the grid, 0 of 36 variants have a positive mean daily difference, 0 are positive at 3x in all four folds, and no variant has a deflated Sharpe above 0.08. Many folds have no trade at 3x, which is why so many 3x totals are exactly 0%. A variant in cash scores 0% on those days while holding earns its return, so a sleeve that trades little falls behind in a rising year, as the best overnight variant did in 2021 (-1.3% against +31.3%).

## Portfolio dry run with and without the series sleeve

No variant is frozen, so this run uses the single best variant by mean daily difference, `7905787292cb` (overnight-m1-top10-default), as a series sleeve. It is a development-years diagnostic. It is not a frozen candidate and its holdout is not run. The same development dry run of the [portfolio core](portfolio-backtest-results.md) (momentum sleeve and trend-filtered fallback, criteria over 2021-2022, $5,000 budget, 68 symbols) was repeated with and without it. The with-series run has its own [results document](portfolio-backtest-series-results.md), so it does not overwrite the main dry run.

```bash
.venv/bin/python scripts/portfolio_backtest.py --root data/ml --split development
.venv/bin/python scripts/portfolio_backtest.py --root data/ml --split development --series artifacts/sleeves/7905787292cb
```

Each series value is booked on the bar row after its date. An overnight return dated d is realised at the open of the next session, so the allocator deciding at the open of d must not see it. The first version of this diagnostic booked it on the row of d itself and reported +0.7% at 1x; the numbers below are from the corrected backtester.

| Measure | Without series (1x / 3x) | With series (1x / 3x) |
| --- | ---: | ---: |
| Total return 2021-2022 | +1.3% / +1.1% | +0.6% / +0.4% |
| Months positive / total | 10 of 24 / 10 of 24 | 11 of 24 / 10 of 24 |
| Stress year 2022 | -21.7% / -21.8% | -21.1% / -21.3% |
| Maximum drawdown | 25.0% / 25.1% | 24.3% / 24.4% |
| Sharpe | 0.13 / 0.12 | 0.11 / 0.10 |
| Deflated Sharpe | 0.01 / 0.01 | 0.01 / 0.01 |
| Result | FAIL | FAIL |

In the last 12 allocation rows the allocator gives the series sleeve its 5% probation weight, so it moved the portfolio by little: total return fell from +1.3% to +0.6%, one more month was positive at 1x costs, and 2022 improved by 0.6 percentage points. Both runs fail the rule (20 positive months, a positive 2022, a deflated Sharpe above 0.5). The without-series numbers are the earlier dry run repeated; only the trial count changed, from 126 to 162, because the ledger now holds the 36 sleeve rows. The 3x run does not reprice the series, whose costs are the sleeve search's own 1x costs (its 3x result is in the tables above).

## Limitations

- Bars are split- and dividend-adjusted, so the per-share fee and the half-cent floor are overstated for names that later split (issue #21). Costs are pessimistic for those names early in the sample. The sections above keep that first result as the record; the [corrected-cost re-run](#corrected-costs-2026-12-21) below prices the floor on traded prices.
- The overnight cost is the `scripts/overnight_auction.py` convention: 1 bp slippage plus $0.005 per share per side, no spread. It is an assumption of this study, not a measured fill cost.
- Trees only. Early stopping can end a fit after very few boosting rounds (5 in the 2019 fold of the best overnight variant). Neural variants belong to a later plan.
- Transfers between sleeves and the daily blend of weights are cost-free in the portfolio dry run.
- Unresolved exits (a selected name with no next open) stay in the book at 0.0%. In this grid they are all final-row entries on 2022-12-30, cut off by the development year cap, not halts. The 0.0 convention drops the entry cost those trades paid, so it flatters them slightly.
- The deflated Sharpe uses the mean fold Sharpe and the pooled number of out-of-sample days, not the Sharpe of the pooled series. It counts the 161 ledger and grid trials; the dry run adds one trial per portfolio sleeve on top of the ledger rows, which already include the grid, a slight double count.
- Four validation years, one of them 2020, are a short sample, and folds that share training years are not independent.
- The comparison is against holding all 68 names, which gained over most of these years; a sleeve that is in cash on most sessions falls behind that by construction, so the test is demanding for low-turnover variants.
- A PBO of 0.34 means that in that share of the 16-block splits the variant that was best in the selection half ranked at or below the median in the other half. It measures selection stability, not an edge, and the variants as a group trail holding.

## Decision

Nothing is frozen and the holdout (2023-2024) is not run for these sleeves. The result goes to the [idea ledger](research/idea-ledger.md) as 36 sleeve rows. Under the registered freeze rule the frozen set is empty, so the one-time holdout script has no sleeves to run.

## Holdout

The 2023-2024 holdout was not spent. The frozen set is empty, so `scripts/sleeve_holdout.py` printed "frozen set is empty; nothing to run", exited 0 and wrote no `holdout.json`. The script is ready for a future grid that freezes a variant. It refuses to run unless the pre-registration is committed and unmodified, the holdout has not been spent, the grid PBO is below 0.5 and every frozen fold file matches its recorded hash. "Spent" means either `artifacts/sleeves/holdout.json` or the registry entry `.state/sleeve-holdout.json` exists. The script writes that entry before it reads any holdout bar and stamps it finished after `holdout.json` is written, so the one-time property does not rest on git-ignored artifacts alone. It then refits each frozen variant on 2016-2022 (minus the 21-session embargo), scores 2023-2024 once at 1x and 3x costs and writes `holdout.json` last. `run_grid` also now enforces the registered PBO rule itself: a PBO of 0.5 or higher, or no estimate, leaves the frozen set empty and sets `frozen_blocked_by_pbo`. This grid's PBO was 0.34, so the rule did not change its outcome. `artifacts/sleeves/summary.json` predates that flag, because the grid ran before commit 198f114, so the flag is absent from it. The holdout script checks the PBO value itself and refuses a missing estimate. Momentum's 2023-2024 holdout was already observed in experiment 19, so any portfolio holdout that includes it is not fresh for that sleeve.

## Corrected costs (2026-12-21)

The first run priced the half-cent floor and the $0.005 auction fee on split- and
dividend-adjusted prices (issue #21). The [corrected-cost re-run](specs/2026-12-22-corrected-costs-rerun-preregistration.md)
repeats the same 36 variants, folds, pass rule and freeze rule with those costs on the
traded price (adjusted price times each session's raw-to-adjusted close factor; the
overnight exit uses the next session's factor). It was pre-registered in commit `5a743b2`
before any run, writes to `artifacts/sleeves-rawfloor`, and counts 198 trials. The run
took place on 2026-12-21; the pre-registration file name carries 2026-12-22, as the plan
for issue #21 does, but both were committed on 2026-12-21 before the run. The first
result stays as the record above. Development years only; the holdout was not read.

**Result: no variant passes, nothing is frozen, and the holdout stays unspent.** All 36
variants still trail holding in mean daily difference, and none is positive at 3x costs
in all four validation years. The PBO of the new grid is 0.71, above the 0.5 freeze limit
(it was 0.34), so a freeze would have been blocked even for a passing variant. The best
deflated Sharpe of any variant is 0.05 (0.08 before), against the 0.5 needed.

The two variants that were best before, and the best per horizon now (daily difference to
holding, mean Sharpe over the four folds, deflated Sharpe, folds with a positive 3x total):

| Variant | Run | Daily difference | Mean Sharpe | DSR | Folds positive at 3x | Trades |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| intraday-m2-topall-nl15-md400 (`bd0dcfd46726`) | first | -2.28 bp/day | 0.21 | 0.01 | 0 / 4 | 3908 |
| | corrected | -3.88 bp/day | -0.26 | 0.00 | 0 / 4 | 5529 |
| overnight-m1-top10-default (`7905787292cb`) | first | -1.41 bp/day | 0.24 | 0.01 | 2 / 4 | 3150 |
| | corrected | -2.93 bp/day | 0.06 | 0.00 | 2 / 4 | 5383 |
| intraday-m1-top5-default (`68be0cdc6c93`), new best intraday | first | -3.57 bp/day | -0.02 | 0.00 | 2 / 4 | 644 |
| | corrected | -0.54 bp/day | 0.55 | 0.05 | 2 / 4 | 1076 |
| overnight-m1-top5-default (`db4efa55bbf4`), new best overnight | first | -1.72 bp/day | 0.05 | 0.00 | 2 / 4 | 1692 |
| | corrected | -2.22 bp/day | 0.10 | 0.01 | 2 / 4 | 2778 |

What changed across the grid:

- **Intraday.** The mean daily difference over the 18 variants moved from -3.62 to -3.08
  bp/day, and 13 of 18 improved. The best variant is now a different one, and its -0.54
  bp/day is the closest any variant comes to holding. It is still below zero, and its
  validation years are not all positive at 3x.
- **Overnight.** The mean moved from -3.55 to -4.80 bp/day and only 2 of 18 improved.
  Three variants had three of four folds positive at 3x before; none does now.
- **Why the old bests moved.** Lower costs change both the training target and the
  selection margin, so every model picks different trades; the two old bests trade 41%
  and 71% more. The ranking of the first run therefore did not survive the correction:
  the best variant per horizon changed, and the old bests now rank 17th and 10th of 36.
  This run did not test why individual variants rose or fell.

Factor fallbacks: over the 68-symbol development bars (1762 sessions, 112,584 traded
symbol-sessions), no session needed a borrowed or defaulted factor, so every cost used a
measured raw close. A factor that differs from 1 by more than 0.1% applied to 105,769 of
the 112,584 traded symbol-sessions (93.9%) across 61 of the 68 symbols, ranging from 0.21
to 41.2; the 0.1% tolerance leaves the count unchanged, so float noise does not inflate it.

The portfolio dry runs barely move. Without a series sleeve the 1x result is unchanged at
the precision shown (+1.3%, 10 of 24 months, 2022 at -21.7%, [results](portfolio-backtest-results.md)).
With the new best variant as a series sleeve it is +1.4% at 1x and +1.2% at 3x, 10 of 24
months positive and 2022 at -21.3% (previously +0.6% with the old best variant,
[results](portfolio-backtest-series-results.md)). Both still fail.

Scope of the correction: the earlier ML search, RL search and analyst-upgrade results
([ML day trader](ml-daytrader-results.md), [analyst upgrade](analyst-upgrade-results.md))
were produced under the adjusted-price floor and were not rerun. Their code now takes the
minute-bar factor against the minute series itself (raw daily close over the session's
last minute close), because the minute bars, downloaded once on 2026-10-08, are not on the
re-adjusted daily bars' basis: on development sessions 25 of the 65 symbols with minute
data differ from their daily closes by more than 0.5% (median), most of them dividend
payers by 0.5% to 3%, and PDBC by 62%. The standalone
historical scripts that read `data/daily-bars` are unchanged. The momentum row in the
[idea ledger](research/idea-ledger.md) was rerun: +190.3 bp per 21-session hold (CI
+31.8 to +353.2) against +189.4 bp before, deflated Sharpe 0.33 (162 trials) against
0.36 (125 trials).

Limitations beyond those above: the correction removes a bias but is a second look at
the same development years with the same 36 variants, so it is not independent evidence,
and the grid's rank changes (best intraday and overnight variants swapped) show how
unstable these small differences are. PBO of 0.71 says the variant that wins in one half
of the sample usually ranks at or below the median in the other half.
