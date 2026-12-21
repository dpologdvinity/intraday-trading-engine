# Portfolio backtest: results

This is the development dry run of the portfolio core: the momentum sleeve and a trend-filtered fallback (five lowest-spread names, cash below the 200-session trend), blended daily by the evidence-based allocator. Bars run from 2016-01-04 to 2022-12-30 on 68 symbols with open-to-open returns, each symbol's half-spread plus 1 bp slippage per side, and a $5,000 budget (returns are budget-independent with fractional shares). The criteria are measured over 2021-2022, with 2022 as the stress year, and the deflated Sharpe counts 125 trials. The final allocator weights are shown below.

```bash
.venv/bin/python scripts/portfolio_backtest.py --root data/ml --split development --out docs/portfolio-backtest-results.md
```

## Summary

| Measure | 1x costs | 3x costs |
| --- | ---: | ---: |
| Total return 2021-2022 | +1.3% | +1.1% |
| Annualised return | +0.7% | +0.5% |
| Months positive / total | 10 / 24 | 10 / 24 |
| Stress year 2022 | -21.7% | -21.8% |
| Maximum drawdown | 25.0% | 25.1% |
| Sharpe | 0.13 | 0.12 |
| Deflated Sharpe | 0.01 | 0.01 |
| Unresolved positions | 0 | 0 |

**Result: FAIL.** The rule needs, at 1x costs, at least 20 positive calendar months over 2021-2022, a positive 2022 return and a deflated Sharpe above 0.5, and the 3x-cost run must have a positive total return. At 1x costs the criteria give FAIL; the 3x run returns +1.1%.

References over the same sessions (reference, not a gate):

- Holding the same symbols equal weight: +12.8%.
- Fallback sleeve alone: +0.5%.

## Last 12 allocations

| Date | momentum | fallback |
| --- | ---: | ---: |
| 2022-10-06 | 5.0% | 95.0% |
| 2022-10-13 | 5.0% | 95.0% |
| 2022-10-20 | 5.0% | 95.0% |
| 2022-10-27 | 5.0% | 95.0% |
| 2022-11-03 | 5.0% | 95.0% |
| 2022-11-10 | 5.0% | 95.0% |
| 2022-11-17 | 5.0% | 95.0% |
| 2022-11-25 | 5.0% | 95.0% |
| 2022-12-02 | 5.0% | 95.0% |
| 2022-12-09 | 5.0% | 95.0% |
| 2022-12-16 | 5.0% | 95.0% |
| 2022-12-23 | 5.0% | 95.0% |

## Limitations

- Transfers between sleeves and the daily blend of sleeve weights are cost-free here; only trades inside each sleeve's own book are charged. The real portfolio pays for that rebalancing.
- The 3x run reprices the same decisions: the edge gate keeps its 1x estimate, so 3x costs stress the realised returns, not the choice of trades.
- Development years only: the holdout run is deferred to plan 2, after the sleeve set is frozen.
- The allocator here sees only backtest returns, never paper results.
- The momentum sleeve's edge claim failed its own confidence interval ([longer-horizons results](longer-horizons-results.md)); this run measures it, it does not confirm it.
