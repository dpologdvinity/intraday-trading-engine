# Paper forward record: `portfolio`

Generated each trading day from the run's hash-chained journals by
`scripts/paper_report.py --run portfolio --markdown`. Paper fills are simulated by the
broker; results over a few days cannot establish an edge.

| Session | Sleeve | Picks | Stock | Bought | Sold | Net $ | bp |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 2026-12-29 | momentum | AMD, DELL, LITE, MU, NBIS, SNDK, STX, TXN, WDC, XOM | AMD | 479.27 | - | open | |
| 2026-12-29 | momentum | AMD, DELL, LITE, MU, NBIS, SNDK, STX, TXN, WDC, XOM | DELL | 360.75 | - | open | |
| 2026-12-29 | momentum | AMD, DELL, LITE, MU, NBIS, SNDK, STX, TXN, WDC, XOM | LITE | 632.27 | - | open | |
| 2026-12-29 | momentum | AMD, DELL, LITE, MU, NBIS, SNDK, STX, TXN, WDC, XOM | MU | 741.63 | - | open | |
| 2026-12-29 | momentum | AMD, DELL, LITE, MU, NBIS, SNDK, STX, TXN, WDC, XOM | NBIS | 94.67 | - | open | |
| 2026-12-29 | momentum | AMD, DELL, LITE, MU, NBIS, SNDK, STX, TXN, WDC, XOM | SNDK | 87.33 | - | open | |
| 2026-12-29 | momentum | AMD, DELL, LITE, MU, NBIS, SNDK, STX, TXN, WDC, XOM | STX | 606.47 | - | open | |
| 2026-12-29 | momentum | AMD, DELL, LITE, MU, NBIS, SNDK, STX, TXN, WDC, XOM | TXN | 292.70 | - | open | |
| 2026-12-29 | momentum | AMD, DELL, LITE, MU, NBIS, SNDK, STX, TXN, WDC, XOM | WDC | 360.57 | - | open | |
| 2026-12-29 | momentum | AMD, DELL, LITE, MU, NBIS, SNDK, STX, TXN, WDC, XOM | XOM | 162.10 | - | open | |

| Session | Net $ | Return on invested | Cumulative $ |
| --- | ---: | ---: | ---: |

Total +0.00 over 0 trades on 0 sessions.

## Sleeves

| Sleeve | Trades | Net $ | Capital | Return on capital | Win days | Win-day share | Multi-day guard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| fallback | 0 | +0.00 | 4750.00 | - | 0 | - | no halt |
| momentum | 0 | +0.00 | 250.00 | - | 0 | - | no halt |
| Portfolio | 0 | +0.00 | 5000.00 | - | 0 | - | - |

Net $ is realised on completed trades. Capital is the sleeve's allocator capital at
its newest mark (applied weight x total budget). Return on capital chains the session
marks: each link is the change in the sleeve's marked profit over the larger of the
previous mark's capital and held value, as in the multi-day guard's return index.
The portfolio row chains all sleeves' links by the session they end in. A win day is
an exit day with a positive net; the share is of that sleeve's exit days. The
multi-day guard column is the saved state's halt of new entries (exits still run),
with the sleeve's return index versus the peak the halt began at.

## Allocator weights

| Session | fallback | momentum |
| --- | ---: | ---: |
| 2026-12-29 | 95.0% | 5.0% |

Reasons of the latest allocation (2026-12-29):

- momentum: probation

Weights are the applied ones, clipped to each sleeve's fraction.

## Monthly

| Month | Net $ | Return on capital |
| --- | ---: | ---: |
| 2026-12 | +0.00 | - |

Net $ is realised on completed trades. The return chains the portfolio's session
marks that end in the month (same definition as the sleeve table); '-' means fewer
than two marks.

## Open positions

| Sleeve | Symbol | Entered | Sessions | Quantity | Entry | Last | Unrealised % | Unrealised $ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| momentum | AMD | 2026-12-29 | 1 | 0.051718 | 479.27 | 479.27 | +0.00% | +0.00 |
| momentum | DELL | 2026-12-29 | 1 | 0.068528 | 360.75 | 360.75 | +0.00% | +0.00 |
| momentum | LITE | 2026-12-29 | 1 | 0.039272 | 632.27 | 632.27 | +0.00% | +0.00 |
| momentum | MU | 2026-12-29 | 1 | 0.03342 | 741.63 | 741.63 | +0.00% | +0.00 |
| momentum | NBIS | 2026-12-29 | 1 | 0.262522 | 94.67 | 94.67 | +0.00% | +0.00 |
| momentum | SNDK | 2026-12-29 | 1 | 0.283768 | 87.33 | 87.33 | +0.00% | +0.00 |
| momentum | STX | 2026-12-29 | 1 | 0.041141 | 606.47 | 606.47 | +0.00% | +0.00 |
| momentum | TXN | 2026-12-29 | 1 | 0.084725 | 292.70 | 292.70 | +0.00% | +0.00 |
| momentum | WDC | 2026-12-29 | 1 | 0.069108 | 360.57 | 360.57 | +0.00% | +0.00 |
| momentum | XOM | 2026-12-29 | 1 | 0.152774 | 162.10 | 162.10 | +0.00% | +0.00 |

Unrealised +0.00% (+0.00) on 248.19; marks from each stock's newest equity row, latest 2026-12-29.
