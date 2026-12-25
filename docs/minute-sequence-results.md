# Minute-bar sequence sleeve: results

**Status: run 2026-12-25; the grid FAILS the pre-registered rule. Nothing is frozen.** The
design and every rule below were fixed in
[the specification](specs/2026-12-25-minute-sequence-sleeve-design.md) before any result existed.
Output was collected from Kaggle kernel `kaitlynbassford/hft-seq-search` (T4) on 2026-12-25;
all 8 variants ran, none skipped or failed. Sources: `artifacts/seq-search/summary.json` and the
per-variant `fold-<year>-metrics.json` files.

## Method

A GRU or CNN reads the last 120 one-minute bars (five causal channels) of a symbol and predicts
the return of holding for H minutes **net of the round-trip cost on the traded price**. The model
is refit for each walk-forward validation year 2019 to 2022 (training from 2016, 21-session
embargo, early stopping on the last 15% of training sessions). Decisions come every 5 minutes,
with at most two round trips per symbol-day. Development years only: 2023 and later are never read.

## Costs

Round trip = 2 x (floored half spread + slippage) in basis points, with the half-cent floor
applied to the traded (unadjusted) price. The 3x stress re-selects and realises trades at three
times the cost.

## Pass rule

Mean daily difference to holding > 0 bp over folds; every fold's 3x total return > 0; deflated
Sharpe > 0.5 at 300 trials; a freeze additionally needs PBO < 0.5 over the 8-variant matrix and a
seed 1 and 2 re-run. A pass funds nothing by itself.

## Grid

| # | Variant | Id | Model | Horizon (min) | Gate k | Result |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | seq-gru-h15-k1.0 | 1ae73485d91f | gru | 15 | 1.0 | FAIL |
| 1 | seq-gru-h15-k2.0 | 4c97590ac8d0 | gru | 15 | 2.0 | FAIL |
| 2 | seq-gru-h60-k1.0 | 3e3f30340a10 | gru | 60 | 1.0 | FAIL |
| 3 | seq-gru-h60-k2.0 | a6a97e923802 | gru | 60 | 2.0 | FAIL |
| 4 | seq-cnn-h15-k1.0 | af75df96998c | cnn | 15 | 1.0 | FAIL |
| 5 | seq-cnn-h15-k2.0 | fe76214c20e8 | cnn | 15 | 2.0 | FAIL |
| 6 | seq-cnn-h60-k1.0 | ef874fe81d71 | cnn | 60 | 1.0 | FAIL |
| 7 | seq-cnn-h60-k2.0 | b20ce5caba83 | cnn | 60 | 2.0 | FAIL |

Gate k enters when the prediction is at least k times the round-trip cost; the two gates of a
model and horizon share one trained model (16 fits for 8 variants).

## Results

Trades are totals over 1008 out-of-sample days (2019 to 2022). The mean daily difference is the
mean over folds of strategy minus holding, in bp per day. The pass rule needs all three of a
positive mean difference, every fold positive at 3x costs, and DSR above 0.5.

| Variant | Id | Trades | Mean daily diff (bp/day) | Mean fold Sharpe | DSR (300 trials) | Folds > 0 at 3x | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seq-gru-h15-k1.0 | 1ae73485d91f | 62 | -2.00 | 0.34 | 0.013 | 0 / 4 | FAIL |
| seq-gru-h15-k2.0 | 4c97590ac8d0 | 0 | -2.93 | 0.00 | 0.002 | 0 / 4 | FAIL |
| seq-gru-h60-k1.0 | 3e3f30340a10 | 2 | -2.23 | 0.35 | 0.014 | 0 / 4 | FAIL |
| seq-gru-h60-k2.0 | a6a97e923802 | 0 | -2.93 | 0.00 | 0.002 | 0 / 4 | FAIL |
| seq-cnn-h15-k1.0 | af75df96998c | 6 | -3.70 | -0.22 | 0.000 | 0 / 4 | FAIL |
| seq-cnn-h15-k2.0 | fe76214c20e8 | 2 | -3.27 | -0.24 | 0.000 | 0 / 4 | FAIL |
| seq-cnn-h60-k1.0 | ef874fe81d71 | 2798 | +2.17 | 1.35 | 0.425 | 1 / 4 | FAIL |
| seq-cnn-h60-k2.0 | b20ce5caba83 | 993 | -1.01 | 0.31 | 0.012 | 1 / 4 | FAIL |

Pooled PBO is 0.162 over 16 blocks, below the 0.5 freeze limit, but no variant passed so
nothing was eligible. PBO is low because six of eight variants are almost flat (0 to 62 trades),
so their rankings barely change between blocks; it says nothing good about the two active
variants. `summary.json` reports `frozen: []` and `frozen_blocked_by_pbo: false`.

Seven variants fail the mean-difference rule outright (-1.0 to -3.7 bp/day). The flat ones sit
near -2.9 bp/day, which is the cost of not holding in a period when holding gained. The
GRU nets and the 15-minute CNN rarely predicted a return above the round-trip cost; the GRU at
gate 2 never traded.

### The two active CNN variants (h60)

`seq-cnn-h60-k1.0` (ef874fe81d71), the only variant with a positive mean difference:

| Fold | Trades | Sharpe | Total at 1x | Holding total | Daily diff (bp) | 3x total | Random-matched daily diff (bp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2019 | 15 | 1.52 | +3.2% | +14.2% | -4.28 | 0.0% | -6.5 |
| 2020 | 12 | 0.83 | +3.4% | +4.1% | -0.99 | 0.0% | +0.2 |
| 2021 | 1299 | 0.67 | +8.9% | +7.0% | +0.83 | +17.5% | -30.8 |
| 2022 | 1472 | 2.40 | +40.5% | -0.1% | +13.12 | -17.5% | -26.6 |

`seq-cnn-h60-k2.0` (b20ce5caba83):

| Fold | Trades | Sharpe | Total at 1x | Holding total | Daily diff (bp) | 3x total | Random-matched daily diff (bp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2019 | 0 | 0.00 | 0.0% | +14.2% | -5.52 | 0.0% | -5.5 |
| 2020 | 0 | 0.00 | 0.0% | +4.1% | -2.37 | 0.0% | -2.4 |
| 2021 | 559 | 0.48 | +5.8% | +7.0% | -0.35 | +36.8% | -30.1 |
| 2022 | 434 | 0.77 | +12.1% | -0.1% | +4.21 | -7.7% | -25.2 |

Both fail "every fold 3x total > 0": 2019 and 2020 had almost no trades (a 3x total of 0 is not
above 0) and 2022 is negative at 3x. The 2021 and 2022 random-matched controls (20 random-entry
draws at the same trade count) lose heavily (-50.5% total in 2021 and -47.7% in 2022 for the k1.0 variant), so
the model's entries are better than random entries at matched counts. At 1x costs the k1.0
variant beats holding in 2021 and 2022 but not in 2019 and 2020 (15 and 12 trades), and its DSR
of 0.42 is below 0.5.

Kernel wall seconds per variant (T4): gru-h15-k1.0 726, gru-h15-k2.0 117, gru-h60-k1.0 476,
gru-h60-k2.0 114, cnn-h15-k1.0 384, cnn-h15-k2.0 114, cnn-h60-k1.0 493, cnn-h60-k2.0 108. The
k2.0 gate reuses its sibling's fit, hence the short times.

## Interpretation

A regression target that already subtracts the round-trip cost rarely predicts a positive
number above that cost, so most variants stay flat. Where the CNN did trade (2021 to 2022, h60),
its entries beat random entries, but the gain over holding is concentrated in 2022, turns negative
at 3x costs, and the pooled DSR (0.42) is below the 0.5 bar at 300
trials. One seed per variant means even the +2 bp/day mean is not distinguishable from noise.

## Decision

FAILS the pre-registered rule; nothing frozen; no seed re-run; holdout and test years
unopened. The intraday sequence branch is closed under these costs unless a new idea is
pre-registered.

## Controls

Holding the same names before costs; a random-entry baseline matched on trade count per fold;
the earlier best intraday tree (-0.54 bp/day) for context.

## Disclosures

These were added after pre-registration from a code review. They change no rule or constant.

- **Skipped entries favour the strategy.** The spec skips an entry whose entry or exit open is
  missing. That conditions on a future fact and avoids illiquid exits. Each fold reports
  `skipped_no_exit / (trades + skipped_no_exit)`. The share reaches about 19.5% for thin ETFs
  (VLUE, PDBC) in 2016-18 and is about 0.01% for the median symbol. A non-binding sensitivity run
  that exits at the next finite open is a follow-up.
- **Holding is measured differently.** Holding ends at the open of the last tradeable minute, 5
  minutes before the close, with simple returns. The strategy sums log returns.
- **The gate is on the net prediction.** The model predicts the return net of cost, so k = 1
  means a predicted gross return of at least twice the round-trip cost.
- **Implementation choices.** `PATIENCE = 2` (early stopping) and `RANDOM_DRAWS = 20` (random
  baseline) were chosen in the implementation, not in the spec.
- **One test statistic.** Only the pooled deflated Sharpe at the final trial count is the test
  statistic. Fold-level deflated Sharpe values are run-time values.
- **Effective universe.** The universe has 65 symbols with data through 2022. NBIS, SNDK and CRWV
  have none; DELL and PLTR are partial.
- **Survivorship and static costs.** The universe was chosen in 2026 and the 2026 half-spread
  estimates are applied back to 2016. Holding shares both biases.
- **Cost-factor fallbacks.** The count of traded sessions without a `1DayRaw` factor
  (`factor_fallback_sessions` in each `config.json`) is 0 for all 8 variants.
- **Filled-in numbers.** Trials used: 300. Effective universe: 65 symbols. Skip share per fold,
  `skipped_no_exit / (trades + skipped_no_exit)`: 0% for every fold of every variant except
  `seq-cnn-h60-k1.0` 2021 (4 skipped of 1303, 0.31%) and 2022 (1 of 1473, 0.07%); skipped
  entries total 0 to 5 per variant, so they cannot explain the result.

## Limitations

One seed per variant; development years only (2019 to 2022, four folds); IEX/SIP minute bars
with a modelled spread, not real fills; a pass here is a precondition for a holdout test, not
evidence of profit; the grid is a small slice of possible sequence models.
