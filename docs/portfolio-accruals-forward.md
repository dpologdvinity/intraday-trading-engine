# Paper forward record: `portfolio-accruals`

Generated each trading day from the run's hash-chained journals by
`scripts/paper_report.py --run portfolio-accruals --markdown`. Paper fills are simulated by the
broker; results over a few days cannot establish an edge.

| Session | Sleeve | Picks | Stock | Bought | Sold | Net $ | bp |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 2026-12-28 | - | - | - | | | | |
| 2026-12-29 | - | - | - | | | | |
| 2026-12-30 | - | - | - | | | | |
| 2026-12-31 | | bot not running | - | | | | |

| Session | Net $ | Return on invested | Cumulative $ |
| --- | ---: | ---: | ---: |

Total +0.00 over 0 trades on 0 sessions.

## Sleeves

| Sleeve | Trades | Net $ | Capital | Return on capital | Win days | Win-day share | Multi-day guard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| accruals | 0 | +0.00 | - | - | 0 | - | no halt |
| fallback | 0 | +0.00 | - | - | 0 | - | no halt |
| Portfolio | 0 | +0.00 | - | - | 0 | - | - |

Net $ is realised on completed trades. Capital is the sleeve's allocator capital at
its newest mark (applied weight x total budget). Return on capital chains the session
marks: each link is the change in the sleeve's marked profit over the larger of the
previous mark's capital and held value, as in the multi-day guard's return index.
The portfolio row chains all sleeves' links by the session they end in. A win day is
an exit day with a positive net; the share is of that sleeve's exit days. The
multi-day guard column is the saved state's halt of new entries (exits still run),
with the sleeve's return index versus the peak the halt began at.

## Allocator weights

| Session | accruals | fallback |
| --- | ---: | ---: |
| 2026-12-28 | 5.0% | 95.0% |
| 2027-01-04 | 5.0% | 95.0% |

Reasons of the latest allocation (2027-01-04):

- accruals: probation

Weights are the applied ones, clipped to each sleeve's fraction.

## Monthly

| Month | Net $ | Return on capital |
| --- | ---: | ---: |

Net $ is realised on completed trades. The return chains the portfolio's session
marks that end in the month (same definition as the sleeve table); '-' means fewer
than two marks.
