# Pre-registration: bounded reinforcement-learning re-run under traded-price costs

Written and committed before the refreshed data package is uploaded and before the
kernel is pushed. It follows [the RL design](2026-11-11-rl-daytrader-design.md) and the
[corrected-cost re-run](2026-12-22-corrected-costs-rerun-preregistration.md). The 16
original results ([ML day trader](../ml-daytrader-results.md), trials 109 to 124) stay as
the record. This run adds trials and never replaces old ones.

## Question

The RL search priced the half-cent tick floor on split- and dividend-adjusted prices, so
early sessions of names that later split were overcharged in basis points. Both RL
environments now take the floor at the traded price (`hft.ml.rl_env`: Track A uses the
minute-basis factors, Track B the daily-basis factors, both built by `load_inputs` from
`data/ml/1DayRaw` and the re-downloaded `1Min`). Does the best of the earlier RL
configurations change its verdict when it is trained and scored under those costs?

## This is a re-observation, not fresh evidence

The scored period of the RL search, 2023 to 2024, was already spent: all 16 original
configurations were evaluated on it (experiments 109 to 124) and the best one was picked
from those numbers. The four configurations below are chosen because they were the
strongest or the most informative there, so selecting them uses what that period
showed. A pass on the same years would not be out-of-sample evidence and would not
justify spending the test years (2025 onward, still unseen). The deflated Sharpe count
below is the only guard for this, and it is a partial one. Even a pass here changes only
the verdict on cost handling. Freezing anything for the test years needs the owner's
go-ahead and a new pre-registration.

## Configurations, exactly four

| Configuration | Why it is included | Earlier result (adjusted-price floor) |
| --- | --- | --- |
| `B-conv-rich-dsr` | best of the original search | +51.9%, Sharpe 1.93 |
| `B-conv-rich-log` | same encoder with the plain log-return reward | +46.2%, Sharpe 1.65 |
| `B-gru-rich-dsr` | other encoder, same inputs and reward | +50.4%, Sharpe 1.82 |
| `A-conv-rich-dsr` | the intraday track, where the price floor matters most | -18.4%, Sharpe -1.56 |

Holding the same 68 symbols over 2023 to 2024 returned +97.2%, Sharpe 2.04. Nothing else
is added, dropped or re-parameterised after results are seen. A crashed configuration is
rerun unchanged.

## What stays unchanged

Everything except the cost floor: the environments, the observation windows, the PPO
settings per track (Track A 50 million decisions, Track B 20 million), 3 seeds per
configuration (seeds 0 to 2) ensembled, early stopping on 2022, validation on 2023 to
2024, the test years never loaded, the baselines (buy at the open and sell at the close,
random trades with matched timing), the news model as a comparison, and the 3x cost
stress. The code is the repository head at upload time, recorded in each `result.json`.

## Pass rule

Unchanged from the original search. The best configuration by Sharpe passes only if all
six checks hold:

1. the 95% interval of the daily edge over holding is above zero;
2. it beats every baseline, and its total is positive;
3. it beats the news model's validation total;
4. deflated Sharpe at least 0.95;
5. the probability of backtest overfitting (`hft.ml.rl_train.pbo`, 16 blocks) is below 0.2;
6. the total is positive at 3x costs.

All four configurations must finish. PBO is computed over the four configurations' daily
returns, a smaller pool than the original 16, so it is a weaker test and is read with
that limit stated.

## Trials

`ledger_trials` reports 234 trials: the 124 earlier ML and RL variants plus the 110 rows
of the idea ledger. This run's deflated Sharpe therefore uses 234 + 4 = 238 trials. The kernel computes each configuration's own report with the old
constant of 124. The summary step recomputes the deflated Sharpe at 238 from the saved
daily returns and states both numbers. The 238 is the one that decides the check. GPU
results are not entered in the idea ledger.

## Run and bounds

- Kaggle kernel `kaitlynbassford/hft-rl-rawfloor`, one T4 GPU, datasets `hft-ml-data` and
  `hft-ml-code` refreshed from the current `data/ml` (manifest fingerprint c16d22548496,
  including `1DayRaw`) and the committed code.
- Wall-time cap: 9 hours of kernel time, below Kaggle's 12-hour GPU limit. The original
  kernels took about 4,870 s for a Track B convolution configuration, 1,710 s for a Track
  B GRU configuration and 12,520 s for a Track A convolution configuration, so the four
  need about 6.7 hours with 3 seeds and the default decisions. No reduction of seeds or
  decisions is planned. The notebook runs the Track B configurations first and starts a
  configuration only if its earlier duration still fits in the cap. A configuration that
  does not fit is reported as not run, and then the check "all four finished" fails and
  the run does not pass.
- Output: `artifacts/rl-search-rawfloor/` (collected with `scripts/collect_kaggle.sh`;
  the old `artifacts/rl-search/` stays untouched). Results go to
  `docs/ml-daytrader-results.md` and `docs/project-history.md`, whatever they show.

## Limits

- The same validation years are scored again; see the re-observation section.
- Training is not bit-reproducible on a GPU, so a repeated run of the same configuration
  can differ a little. The original three-seed ensemble limits but does not remove this.
- Only the floor changes, so any difference to the earlier numbers is mostly the cost
  correction plus training noise. The two cannot be separated with one run each.
- Minute-bar prices on a different adjustment basis than daily bars (issue #28) are
  handled by the minute-basis factors; the basis check is reported with the results.
