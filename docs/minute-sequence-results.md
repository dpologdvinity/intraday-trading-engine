# Minute-bar sequence sleeve: results

**Status: pre-registered, not yet run.** The design and every rule below are fixed in
[the specification](specs/2026-12-25-minute-sequence-sleeve-design.md) before any result exists.
The kernel has not been pushed; this page is a skeleton until the output is collected (the
trial count is at least 300 and follows the idea ledger automatically) with
`scripts/collect_kaggle.sh --summarizer hft.ml.seq_train --expected 8 kaitlynbassford/hft-seq-search artifacts/seq-search`.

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
| 0 | seq-gru-h15-k1.0 | 1ae73485d91f | gru | 15 | 1.0 | pending |
| 1 | seq-gru-h15-k2.0 | 4c97590ac8d0 | gru | 15 | 2.0 | pending |
| 2 | seq-gru-h60-k1.0 | 3e3f30340a10 | gru | 60 | 1.0 | pending |
| 3 | seq-gru-h60-k2.0 | a6a97e923802 | gru | 60 | 2.0 | pending |
| 4 | seq-cnn-h15-k1.0 | af75df96998c | cnn | 15 | 1.0 | pending |
| 5 | seq-cnn-h15-k2.0 | fe76214c20e8 | cnn | 15 | 2.0 | pending |
| 6 | seq-cnn-h60-k1.0 | ef874fe81d71 | cnn | 60 | 1.0 | pending |
| 7 | seq-cnn-h60-k2.0 | b20ce5caba83 | cnn | 60 | 2.0 | pending |

Gate k enters when the prediction is at least k times the round-trip cost; the two gates of a
model and horizon share one trained model (16 fits for 8 variants).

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
  (`factor_fallback_sessions` in each `config.json`) will be reported here.

## Limitations

One seed per variant; development years only (2019 to 2022, four folds); IEX/SIP minute bars
with a modelled spread, not real fills; a pass here is a precondition for a holdout test, not
evidence of profit; the grid is a small slice of possible sequence models.
