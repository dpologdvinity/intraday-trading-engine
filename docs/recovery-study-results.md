# Drawdown recovery study: results

Evaluation of the [pre-registered study](specs/2026-12-21-recovery-study-preregistration.md). Development years only (2016-01-04 to 2022-12-30, 1762 sessions, 68 symbols). Equity curves are open-to-open and compounded with no costs; costs shift a curve's level by a few basis points a month and do not change the shape of its drawdowns materially. The momentum curve is flat until its first 252-session lookback exists.

```bash
.venv/bin/python scripts/recovery_study.py --root data/ml --out docs/recovery-study-results.md
```

An episode runs from the first session below the running peak until a new peak. It counts once for a depth it reached and is recovered if the peak returned within the horizon, in sessions, of first reaching that depth. Open episodes at the end count as not recovered. Depths with no episodes are omitted.

## Equal-weight universe

Maximum drawdown 34.5%.

| Depth | Episodes | Recovered in 20 | Recovered in 60 | Recovered in 120 | Share in 60 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2% | 41 | 30 | 37 | 40 | 90% |
| 3% | 22 | 12 | 19 | 21 | 86% |
| 4% | 15 | 6 | 12 | 14 | 80% |
| 5% | 11 | 2 | 8 | 10 | 73% |
| 6% | 10 | 2 | 7 | 9 | 70% |
| 7% | 10 | 2 | 7 | 9 | 70% |
| 8% | 9 | 1 | 6 | 8 | 67% |
| 9% | 7 | 0 | 4 | 6 | 57% |
| 10% | 5 | 0 | 2 | 4 | 40% |
| 11% | 4 | 0 | 1 | 3 | 25% |
| 12% | 4 | 0 | 1 | 3 | 25% |
| 13% | 4 | 0 | 1 | 3 | 25% |
| 14% | 3 | 0 | 0 | 2 | 0% |
| 15% | 3 | 0 | 0 | 2 | 0% |
| 16% | 3 | 0 | 0 | 2 | 0% |
| 17% | 3 | 0 | 0 | 2 | 0% |
| 18% | 3 | 0 | 0 | 2 | 0% |
| 19% | 3 | 0 | 0 | 2 | 0% |
| 20% | 3 | 0 | 0 | 2 | 0% |

**Guard limit: 10%** (rule: first depth with fewer than half recovered in 60 sessions, rounded down; 20% if none).

## Momentum top 10

Maximum drawdown 33.8%.

| Depth | Episodes | Recovered in 20 | Recovered in 60 | Recovered in 120 | Share in 60 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2% | 33 | 21 | 27 | 31 | 82% |
| 3% | 25 | 13 | 19 | 23 | 76% |
| 4% | 18 | 6 | 12 | 16 | 67% |
| 5% | 16 | 5 | 10 | 14 | 62% |
| 6% | 13 | 2 | 7 | 11 | 54% |
| 7% | 12 | 1 | 6 | 10 | 50% |
| 8% | 11 | 2 | 5 | 9 | 45% |
| 9% | 10 | 1 | 5 | 8 | 50% |
| 10% | 9 | 1 | 4 | 7 | 44% |
| 11% | 6 | 0 | 2 | 4 | 33% |
| 12% | 6 | 0 | 2 | 4 | 33% |
| 13% | 6 | 0 | 2 | 4 | 33% |
| 14% | 6 | 0 | 2 | 4 | 33% |
| 15% | 4 | 0 | 1 | 2 | 25% |
| 16% | 4 | 0 | 1 | 2 | 25% |
| 17% | 3 | 0 | 0 | 1 | 0% |
| 18% | 3 | 0 | 0 | 1 | 0% |
| 19% | 3 | 0 | 0 | 1 | 0% |
| 20% | 3 | 0 | 0 | 1 | 0% |

**Guard limit: 8%** (rule: first depth with fewer than half recovered in 60 sessions, rounded down; 20% if none).

## Lowest half-spread proxy

Maximum drawdown 36.8%.

| Depth | Episodes | Recovered in 20 | Recovered in 60 | Recovered in 120 | Share in 60 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2% | 54 | 41 | 49 | 52 | 91% |
| 3% | 42 | 31 | 37 | 40 | 88% |
| 4% | 25 | 14 | 21 | 23 | 84% |
| 5% | 19 | 8 | 16 | 17 | 84% |
| 6% | 17 | 6 | 14 | 15 | 82% |
| 7% | 12 | 2 | 9 | 10 | 75% |
| 8% | 11 | 2 | 8 | 9 | 73% |
| 9% | 10 | 1 | 7 | 8 | 70% |
| 10% | 9 | 0 | 6 | 7 | 67% |
| 11% | 7 | 0 | 4 | 5 | 57% |
| 12% | 6 | 0 | 3 | 4 | 50% |
| 13% | 6 | 0 | 3 | 4 | 50% |
| 14% | 6 | 0 | 3 | 4 | 50% |
| 15% | 6 | 0 | 3 | 4 | 50% |
| 16% | 5 | 0 | 2 | 3 | 40% |
| 17% | 4 | 0 | 2 | 2 | 50% |
| 18% | 4 | 0 | 2 | 2 | 50% |
| 19% | 4 | 0 | 2 | 2 | 50% |
| 20% | 3 | 0 | 1 | 1 | 33% |

**Guard limit: 16%** (rule: first depth with fewer than half recovered in 60 sessions, rounded down; 20% if none).

## Decision

Derived multi-day limits: Equal-weight universe 10%, Momentum top 10 8%, Lowest half-spread proxy 16%. Deeper rows rest on few episodes (the counts are shown), and the curves overlap in time, so the three limits are one body of evidence, not three. The daily 2% halt and the intraday 5% latch are unchanged by this study.
