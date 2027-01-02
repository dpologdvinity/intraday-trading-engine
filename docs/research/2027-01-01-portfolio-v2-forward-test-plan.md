# Forward test plan: portfolio-v2 low-accruals sleeve

Plan `portfolio-v2-accruals`, prepared 2026-12-31 for observation from 2027-01-05. Status
UNDERPOWERED and PROSPECTIVE: no forward outcome has been seen. Plan SHA-256
`fb247f6c9a9670bb92093a286621d20835d62e5e8ba37159302be66edf554fe4`. Files:
`artifacts/forward-test/portfolio-v2/` (not committed).

## Question and unit

Does the sleeve (25 lowest-accruals names of the 493-name list, equal weight, monthly rebalance,
about $2,000) earn more per month, net of costs, than the equal-weight gross return of the same
names? The unit is one monthly outcome of the whole sleeve. The 25 names share market, sector and
factor moves, so they add few independent trades. Shadow months, while the allocator holds the
sleeve at weight 0, count.

## Assumptions

- **Backtest effect:** +81 bp a month (3.9 bp a session, 9.7% a year). Source:
  `artifacts/combo/series.npz`, +100.6 bp a month over 71 months, times 0.805, the point-in-time
  to unmasked ratio in `artifacts/sprint-h/` (+292.5 over +363.6 bp per trade).
- **Worthwhile effect:** +40.5 bp a month, half. Judgement: about 400 trials chose this rule and
  delisted members are missing from the data.
- **Spread:** 382 bp a month, 95% interval 328 to 458, from the same 71 months. Lag-1
  autocorrelation is 0.11, so months count as independent. A lower point-in-time spread would cut
  the counts below by about 30%.

## Sample for 80% power, one-sided 5%

| True effect | Independent monthly outcomes | Sessions | Years |
| --- | ---: | ---: | ---: |
| Backtest, +81 bp | 139 | 2,900 | 11.6 |
| Half, +40.5 bp | 551 | 11,600 | 46 |

Splitting alpha across the three looks below raises these to 199 and 787. The cap of 260 weeks
(56 complete months) is the owner's choice. In that time the test detects only +155 bp a month,
1.9 times the backtest. The simulated chance that it ever supports the effect is 35% if the
backtest is true, 14% if half and 4% if there is none. Most runs end undecided.

## What 30 sessions show

Thirty sessions are 1.4 monthly outcomes, and the plan needs 23 before it tests anything. The
30-session excess is positive 60% of the time if the backtest is true, 55% if half and 50% if
there is no edge. A one-sided 5% test on those sessions flags the edge in 9%, 6% and 4% of runs.

## Looks and stop rules

Looks fall at 23, 40 and 56 monthly outcomes, about January 2029, July 2030 and December 2031,
each at alpha 0.0167. Monthly reviews check coverage, risk limits and operating metrics and show
no effect estimate. Thresholds below use the planned spread.

| Look | Success if mean monthly excess is above | Futility if below |
| --- | ---: | ---: |
| 1 | +181 bp | -140 bp |
| 2 | +133 bp | -93 bp |
| 3 | +111 bp | -71 bp |

- **Success** closes the test and opens a separate review. It never promotes the sleeve.
- **Futility** is an upper confidence limit below +40.5 bp. It stops this test.
- **Risk:** a sleeve drawdown above 40% stops the test for review.
- **Data:** complete months below 90%, overall or in a 52-week window, pause testing.
- **End:** an undecided test at 260 weeks closes as inconclusive, which does not show no effect.
- The allocator's defund rule is not a test stop. In the backtest, a 40-session stretch with a
  negative net return occurred in 95% of first years.

## For the owner

Thirty paper sessions can show that the run is operationally sound: it buys 25 names, rebalances,
fills, reconciles with the broker, refreshes data, respects its guards and pays costs near the
backtest's 5 bp half-spread. They cannot show a statistical edge. On $2,000, a typical month moves
the excess by about $76 against an expected $16, and the sleeve trailed its basket in two of six
backtest years. If the edge is real, 30 sessions still show a negative excess four times in ten.
Making money proves nothing, because the plain basket was up in 73% of 30-session windows in those
years. Confirming the backtest would take about 12 years.
