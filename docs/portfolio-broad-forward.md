# Paper forward record: `portfolio-broad`

Generated each trading day from the run's hash-chained journals by
`scripts/paper_report.py --run portfolio-broad --markdown`. Paper fills are simulated by the
broker; results over a few days cannot establish an edge.

| Session | Sleeve | Picks | Stock | Bought | Sold | Net $ | bp |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 2026-12-29 | - | - | - | | | | |
| 2026-12-30 | momentum | AMD, DELL, HPE, LITE, MPC, MRNA, MU, OKTA, SNDK, STX | AMD | 484.30 | - | open | |
| 2026-12-30 | momentum | AMD, DELL, HPE, LITE, MPC, MRNA, MU, OKTA, SNDK, STX | DELL | 361.97 | - | open | |
| 2026-12-30 | momentum | AMD, DELL, HPE, LITE, MPC, MRNA, MU, OKTA, SNDK, STX | HPE | 49.46 | - | open | |
| 2026-12-30 | momentum | AMD, DELL, HPE, LITE, MPC, MRNA, MU, OKTA, SNDK, STX | LITE | 631.44 | - | open | |
| 2026-12-30 | momentum | AMD, DELL, HPE, LITE, MPC, MRNA, MU, OKTA, SNDK, STX | MPC | 373.75 | - | open | |
| 2026-12-30 | momentum | AMD, DELL, HPE, LITE, MPC, MRNA, MU, OKTA, SNDK, STX | MRNA | 254.30 | - | open | |
| 2026-12-30 | momentum | AMD, DELL, HPE, LITE, MPC, MRNA, MU, OKTA, SNDK, STX | MU | 719.24 | - | open | |
| 2026-12-30 | momentum | AMD, DELL, HPE, LITE, MPC, MRNA, MU, OKTA, SNDK, STX | OKTA | 251.46 | - | open | |
| 2026-12-30 | momentum | AMD, DELL, HPE, LITE, MPC, MRNA, MU, OKTA, SNDK, STX | SNDK | 89.19 | - | open | |
| 2026-12-30 | momentum | AMD, DELL, HPE, LITE, MPC, MRNA, MU, OKTA, SNDK, STX | STX | 608.99 | - | open | |
| 2026-12-31 | - | - | - | | | | |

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
| 2027-01-04 | 95.0% | 5.0% |

Reasons of the latest allocation (2027-01-04):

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
| momentum | AMD | 2026-12-30 | 2 | 0.051108 | 484.30 | 484.30 | +0.00% | +0.00 |
| momentum | DELL | 2026-12-30 | 2 | 0.068508 | 361.97 | 361.97 | +0.00% | +0.00 |
| momentum | HPE | 2026-12-30 | 2 | 0.501002 | 49.46 | 49.46 | +0.00% | +0.00 |
| momentum | LITE | 2026-12-30 | 2 | 0.03951 | 631.44 | 631.44 | +0.00% | +0.00 |
| momentum | MPC | 2026-12-30 | 2 | 0.066374 | 373.75 | 373.75 | +0.00% | +0.00 |
| momentum | MRNA | 2026-12-30 | 2 | 0.097553 | 254.30 | 254.30 | +0.00% | +0.00 |
| momentum | MU | 2026-12-30 | 2 | 0.034491 | 719.24 | 719.24 | +0.00% | +0.00 |
| momentum | OKTA | 2026-12-30 | 2 | 0.099407 | 251.46 | 251.46 | +0.00% | +0.00 |
| momentum | SNDK | 2026-12-30 | 2 | 0.277839 | 89.19 | 89.19 | +0.00% | +0.00 |
| momentum | STX | 2026-12-30 | 2 | 0.040698 | 608.99 | 608.99 | +0.00% | +0.00 |

Unrealised +0.00% (+0.00) on 248.26; marks from each stock's newest equity row, latest 2026-12-30.
