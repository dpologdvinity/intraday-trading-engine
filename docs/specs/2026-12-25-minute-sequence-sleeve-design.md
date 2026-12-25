# Minute-bar sequence sleeve: design and pre-registration (2026-12-25)

Phase 4 of the [multi-horizon profit system](2026-12-21-multi-horizon-profit-system-design.md)
("sequence variants"). The owner delegated every decision on 2026-12-25 ("approve everything,
make all the decisions"), so the choices below are the agent's calls, recorded before the run.
Phase 3 found no intraday signal in daily-feature trees; the spec gates sequence models on a
signal existing, and the owner's standing rule is that an 80% chance of failure is still worth
one bounded, honest test. This is that test.

## What is new versus earlier intraday work

| Earlier attempt | Weakness this design removes |
| --- | --- |
| 84-variant minute nets (2026-10) | MSE on the GROSS log return, cost applied only as a post-hoc margin; one round trip a day; trained once on 2016-2022 with early stopping on 2022 (no walk-forward); 60-minute lookback; adjusted prices for the half-cent floor |
| RL Track A (2026-11, re-run 2026-12) | Policy gradient on 4-5 decisions a day, high variance, 26 GPU hours for 16 configs; one round trip a day |
| Daily-feature intraday trees (plan 2/3) | Daily inputs only, open-to-close holding |

Here: the training target is the return **net of the round-trip cost on the traded price**, the
model is refit per walk-forward year with a 21-session embargo, decisions come every 5 minutes
with up to two round trips per symbol-day, the lookback is 120 minutes, and the evaluation emits
the same `oos-daily.npy` series the sleeve plumbing already scores (DSR, PBO, 3x stress).

## Sleeve

- **Universe**: the 68 development symbols (`sleeve_search.universe_symbols()`), SIP 1-minute
  bars (`data/ml/1Min`), regular session only.
- **Inputs**: the 5 causal minute channels of `hft/ml/features.py` (`return`,
  `relative_volume`, `vwap_distance`, `time_of_day`, `opening_gap`) over the last L = 120
  minutes (zero-padded before the session open; no cross-session windows).
- **Decision grid**: minutes 4, 9, 14, ... (every 5th minute, like `rl_env.py`); no new entry
  after `last_minute - H - 5`.
- **Target** at decision minute m for horizon H: `y = 1e4 * log(open[m+1+H] / open[m+1]) -
  rt_cost_bp`, where `rt_cost_bp = 2 * (half_spread_bp_floored + SLIPPAGE_BPS)` with the
  half-cent floor evaluated on the traded price (`minute_session_factors`). Rows with a missing
  entry or exit open are dropped. Units: basis points, net.
- **Model**: `MinuteGRU` or `MinuteCNN` (`hft/ml/models.py`), width 64, 5 channels, Huber loss
  (delta 50 bp) on the net target, AdamW (lr 1e-3, weight decay 1e-4), mixed precision, batch
  2048, at most 8 epochs with early stopping on the last 15% of training sessions (by session,
  never by row). Training windows are sampled: 20 decision minutes per symbol-session.
- **Input scaling**: inputs scaled by the fixed `CHANNEL_SCALE` of `rl_env` ([1e3, 1, 1e2,
  1, 1e2], not fitted); decided before any run.
- **Trading rule** (evaluation): at each decision minute with no open position in the symbol,
  enter at `open[m+1]` when `pred >= k * rt_cost_bp`; exit at `open[m+1+H]`; at most T = 2
  round trips per symbol-session; realised trade return = gross log return minus `rt_cost_bp`.
- **Daily series**: a session's return is the mean over symbols that traded of the symbol's
  summed net trade returns; 0 when nothing traded. Holding is the equal-weight open-to-close
  return of the universe (before costs), as in the sleeve rule.
- **3x stress**: re-select with `pred >= k * 3 * rt_cost_bp` and realise at 3x costs.

## Walk-forward and splits

- Development only: folds validate 2019, 2020, 2021, 2022; each trains on all earlier
  sessions from 2016 minus a 21-**session** embargo (the daily `yearly_folds` embargo is in
  rows; the minute loader converts sessions to rows). Rows dated 2023 or later are never read
  for training or scoring; reserved final-test sessions are refused as everywhere else.
- Holdout 2023-2024 is opened only through `scripts/sleeve_holdout.py` (registry, one time) and
  only for a variant that passes below. Test years 2025+ stay closed.

## Grid (fixed before the run)

| Axis | Values |
| --- | --- |
| model | GRU, CNN |
| horizon H (minutes) | 15, 60 |
| gate k | 1.0, 2.0 (a post-hoc decision on the same predictions, no extra training) |

8 variants, 4 trainings per variant-model-horizon pair (16 fits). Budget: one Kaggle T4 session,
wall cap 6 hours; the notebook skips what will not fit and writes `not-run.json`. Seeds: one
(0); a passing variant is re-run with seeds 1 and 2 before any holdout.

## Pass rule (the sleeve rule, unchanged)

Mean over folds of the daily difference to holding > 0 bp; every fold's 3x total return > 0;
deflated Sharpe > 0.5 computed from the mean fold Sharpe over the pooled out-of-sample days
with **trials = 292 (ledger today) + 8** = 300. A freeze additionally needs PBO < 0.5 over the
8-variant matrix (16 blocks). A pass funds nothing by itself: the allocator's gate (DSR >= 0.9
and PBO < 0.5, or paper evidence) still applies.

## Controls reported alongside

Holding (above); a random-entry baseline matched on trade count per fold (as `rl_train`'s
`random_matched`); the earlier best intraday tree (-0.54 bp/day) for context. Disclosed with the results (added
after pre-registration, no rule changed): the per-fold share of entries skipped because the entry
or exit open is missing (a skip that conditions on a future fact and favours the strategy), and
that holding ends at the open of the last tradeable minute with simple returns while the strategy
sums log returns.

## Artifacts

`artifacts/seq-search/<variant>/{config.json, fold-<year>-metrics.json, oos-daily.npy,
oos-dates.npy, summary.json}` and `artifacts/seq-search/summary.json`; one ledger row per
variant; results in `docs/minute-sequence-results.md`; a project-history entry. Nothing is
frozen or deployed by this spec; live integration of an intraday sleeve is its own plan. Each variant's `config.json` also
records `factor_fallback_sessions`, the traded sessions without a `1DayRaw` cost factor.

## Cost and risk

Zero dollars (Kaggle GPU quota, shared with other projects). Failure mode: another honest
negative result that closes the "sequence net on minute bars" branch under the stated costs.
