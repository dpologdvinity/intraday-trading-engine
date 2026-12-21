# Portfolio backtest: results

This is the development dry run of the portfolio core: the momentum and sleeve-68be0cdc6c93 sleeves and a trend-filtered fallback (five lowest-spread names, cash below the 200-session trend), blended daily by the evidence-based allocator. Bars run from 2016-01-04 to 2022-12-30 on 68 symbols with open-to-open returns, each symbol's half-spread plus 1 bp slippage per side, and a $5,000 budget (returns are budget-independent with fractional shares). The criteria are measured over 2021-2022, with 2022 as the stress year, and the deflated Sharpe counts 200 trials. The last 12 allocation rows are shown below.

```bash
.venv/bin/python scripts/portfolio_backtest.py --root data/ml --split development --series artifacts/sleeves-rawfloor/68be0cdc6c93 --out docs/portfolio-backtest-series-results.md
```

## Summary

| Measure | 1x costs | 3x costs |
| --- | ---: | ---: |
| Total return 2021-2022 | +1.4% | +1.2% |
| Annualised return | +0.7% | +0.6% |
| Months positive / total | 10 / 24 | 10 / 24 |
| Stress year 2022 | -21.3% | -21.4% |
| Maximum drawdown | 24.4% | 24.5% |
| Sharpe | 0.13 | 0.12 |
| Deflated Sharpe | 0.00 | 0.00 |
| Unresolved positions | 0 | 0 |

**Result: FAIL.** The rule needs, at 1x costs, at least 20 positive calendar months over 2021-2022, a positive 2022 return and a deflated Sharpe above 0.5, and the 3x-cost run must have a positive total return. At 1x costs the criteria give FAIL; the 3x run returns +1.2%.

References over the same sessions (reference, not a gate):

- Holding the same symbols equal weight: +12.8%.
- Fallback sleeve alone: +0.5%.

## Last 12 allocations

| Date | momentum | sleeve-68be0cdc6c93 | fallback |
| --- | ---: | ---: | ---: |
| 2022-10-06 | 5.0% | 5.0% | 90.0% |
| 2022-10-13 | 5.0% | 5.0% | 90.0% |
| 2022-10-20 | 5.0% | 5.0% | 90.0% |
| 2022-10-27 | 5.0% | 5.0% | 90.0% |
| 2022-11-03 | 5.0% | 5.0% | 90.0% |
| 2022-11-10 | 5.0% | 5.0% | 90.0% |
| 2022-11-17 | 5.0% | 5.0% | 90.0% |
| 2022-11-25 | 5.0% | 5.0% | 90.0% |
| 2022-12-02 | 5.0% | 5.0% | 90.0% |
| 2022-12-09 | 5.0% | 5.0% | 90.0% |
| 2022-12-16 | 5.0% | 5.0% | 90.0% |
| 2022-12-23 | 5.0% | 5.0% | 90.0% |

## Limitations

- Transfers between sleeves and the daily blend of sleeve weights are cost-free here; only trades inside each sleeve's own book are charged. The real portfolio pays for that rebalancing.
- The 3x run reprices the same decisions: the edge gate keeps its 1x estimate, so 3x costs stress the realised returns, not the choice of trades.
- Development years only: the holdout run is deferred to plan 2, after the sleeve set is frozen.
- The 2023-2024 holdout is not fresh for the momentum sleeve: the same 12-1 momentum rule was already evaluated on those years in experiment 19 ([longer-horizons results](longer-horizons-results.md)). The plan 2 holdout run is a fresh test only for the fallback and the allocator. The sleeve's claimed edge comes from that study's development years only.
- The momentum sleeve's edge claim failed its own confidence interval in that study; this run measures it, it does not confirm it.
- Per-share costs use the traded price: the adjusted price times each session's raw-to-adjusted close factor from the unadjusted bars in `1DayRaw`, so the half-cent spread floor and the edge gate no longer inflate for names that later split (NVDA early in 2016 pays about 1.6 bp per side, not over 60 bp). Gross returns stay on adjusted prices. The earlier version of this document used adjusted prices for the floor (issue #21); the [corrected-cost pre-registration](specs/2026-12-22-corrected-costs-rerun-preregistration.md) describes the change.
- Series sleeves replay precomputed out-of-sample returns (2019-2022) with the costs of the sleeve search at 1x. The 3x run does not reprice them, so its stress applies only to the momentum sleeve and the fallback; the series' own 3x result and whether the variant is frozen are in the [sleeve search results](sleeve-search-results.md).
- Each series value is booked on the bar row after its date, the first open-to-open interval that ends after it was realised, so the allocator never sees a return before it happened. The value dated on the last bar row has no next row and is dropped.
- The allocator here sees only backtest returns, never paper results.
- A sleeve with no probability of backtest overfitting (PBO) estimate counts as passing the PBO test. Plan 3 must require a PBO estimate before a sleeve gets paper funding.
- The defund rule reduces to a negative 40-session paper mean, and a sleeve at weight 0 builds no paper record, so a defunded sleeve can never recover. Plan 3 adds shadow tracking, which evaluates defunded sleeves on paper prices without capital, before paper evidence is wired into the allocator.
