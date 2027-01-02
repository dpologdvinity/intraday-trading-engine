# Idea loop: first cycle results

The first run of the [idea loop](research/loop-playbook.md) on the development years. **36
ideas ran and 19 passed the absolute rule, 2 of those only as market beta. Nothing meets the
funding bar: the best deflated Sharpe ratio (DSR) is 0.67, against the 0.9 the allocator
needs.** The passes are on the 2016-2022 development sample. They are research results, not
funding, and no holdout or test year was read. Buying every name at every open with a
21-session hold passes the same absolute rule (+165.0 bp per trade, lower end +44.0 bp, DSR
0.44), so a pass alone says little; see the holding reference below.

The full report is [loop-reports/2026-12-22-seed1.md](research/loop-reports/2026-12-22-seed1.md),
and every row is in the [idea ledger](research/idea-ledger.md).

```bash
taskset -c 0-3,6-9 .venv/bin/python scripts/idea_loop.py --root data/ml --cycles 3 \
    --proposals-per-cycle 12 --budget-seconds 1200 --seed 1
```

## Scope and caps

Daily bars of the 68-name universe, development years 2016-2022 only, signal families as
fixed in the [pre-registration](specs/2026-12-22-idea-loop-signals-preregistration.md), costs
from the idea harness (half-spread, half-cent floor and 1 bp slippage per side, on traded
prices). Caps: 3 cycles, 12 proposals per cycle, 1200 s budget. The run stopped because the
cycles were used up, not because of the budget. The run was made on the evening of
2026-12-21 New York time.

A pass needs the lower end of the 98.75% moving-block bootstrap interval of the entry-day
mean to be above 0 bp and the mean at 3x costs to be above 0 bp. DSR counted 199 to 234
trials: the 124 earlier variants, every ledger row so far and the idea itself.

## Session summary

| Signal | Ideas | Passed | Beta only |
| --- | ---: | ---: | ---: |
| momentum | 9 | 7 | 0 |
| regime (wrapping another signal) | 25 | 11 | 1 |
| dual_momentum | 1 | 0 | 0 |
| turn_of_month | 1 | 1 | 1 |
| Total | 36 | 19 | 2 |

By hold: 14 of 16 ideas with a 21-session hold passed, 5 of 12 with a 5-session hold, and
none of 8 with a 1-session hold. Short holds did not clear costs. The two beta-only passes are a
regime-wrapped low_vol idea (-20.5 bp excess) and turn_of_month (-6.1 bp excess), whose
net means are +19.7 and +176.2 bp per trade but trail equal-weight holding.

## Holding reference (not a trial)

The `always` signal buys every name at every open. It ran once per hold on the same
development bars, costs and trial count (234 trials) as the loop's last idea. It is a
yardstick: it is not a ledger row and does not count as a trial. Loop reports now carry
this table for the holds each session used.

| hold (sessions) | net bp/trade | 98.75% CI bp | 3x net bp | Sharpe | DSR |
| --- | --- | --- | --- | --- | --- |
| 1 | +1.5 | -5.9 to +8.8 | -10.7 | 0.18 | 0.01 |
| 5 | +32.0 | +2.3 to +62.9 | +19.8 | 0.81 | 0.25 |
| 21 | +165.0 | +44.0 to +286.9 | +152.8 | 1.02 | 0.44 |

At holds 5 and 21 plain holding passes the absolute rule. Its excess over the cost-free
equal-weight benchmark is -6.1 bp at every hold, which is the cost of trading. A loop row
beats holding only through its excess, not through its pass. DSR here is computed on
absolute development returns and is not comparable to the allocator's out-of-sample
deflated Sharpe gate (0.9).

## Best rows

Net bp/trade is the mean return per entered name over the hold. For a 21-session hold it is
a 21-session return, not a daily one. Excess is net minus the cost-free equal-weight
benchmark over the same entries.

Ledger top 5 by lower confidence end (development), as the first report ranked them.
Later reports rank this table by annualised Sharpe ratio, positive excess first, because
bp per trade grows with the hold:

| idea | signal | params | hold (sessions) | n | net bp/trade | CI low bp | 3x net bp | DSR | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| momentum lookback=126 skip=21 top=5 hold=21 | momentum | lookback=126, skip=21, top=5 | 21 | 7965 | +326.6 | +135.9 | +313.5 | 0.67 | pass |
| momentum lookback=126 skip=21 top=10 hold=21 | momentum | lookback=126, skip=21, top=10 | 21 | 15930 | +250.1 | +99.9 | +237.3 | 0.65 | pass |
| regime inner=dual_momentum inner_params={"lookback":126,"skip":21,"top":10} window=100 hold=21 | regime | inner=dual_momentum, inner_params={"lookback":126,"skip":21,"top":10}, window=100 | 21 | 12312 | +251.0 | +84.3 | +237.9 | 0.51 | pass |
| regime inner=momentum inner_params={"lookback":126,"skip":21,"top":10} window=100 hold=21 | regime | inner=momentum, inner_params={"lookback":126,"skip":21,"top":10}, window=100 | 21 | 12330 | +251.0 | +84.3 | +237.8 | 0.51 | pass |
| regime inner=dual_momentum inner_params={"lookback":126,"skip":21,"top":10} window=200 hold=21 | regime | inner=dual_momentum, inner_params={"lookback":126,"skip":21,"top":10}, window=200 | 21 | 12470 | +261.8 | +79.9 | +248.8 | 0.54 | pass |

Session rows by excess over equal-weight holding (top 5):

| idea | signal | params | hold (sessions) | n | net bp/trade | CI low bp | 3x net bp | excess bp (vs equal weight) | DSR | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| momentum lookback=126 skip=21 top=5 hold=21 | momentum | lookback=126, skip=21, top=5 | 21 | 7965 | +326.6 | +135.9 | +313.5 | +167.2 | 0.67 | pass |
| regime inner=momentum inner_params={"lookback":126,"skip":0,"top":5} window=200 hold=21 | regime | inner=momentum, inner_params={"lookback":126,"skip":0,"top":5}, window=200 | 21 | 6235 | +303.7 | +75.1 | +290.5 | +138.3 | 0.45 | pass |
| regime inner=dual_momentum inner_params={"lookback":126,"skip":21,"top":10} window=100 hold=21 | regime | inner=dual_momentum, inner_params={"lookback":126,"skip":21,"top":10}, window=100 | 21 | 12312 | +251.0 | +84.3 | +237.9 | +102.5 | 0.51 | pass |
| regime inner=momentum inner_params={"lookback":126,"skip":21,"top":10} window=100 hold=21 | regime | inner=momentum, inner_params={"lookback":126,"skip":21,"top":10}, window=100 | 21 | 12330 | +251.0 | +84.3 | +237.8 | +102.4 | 0.51 | pass |
| regime inner=dual_momentum inner_params={"lookback":126,"skip":21,"top":10} window=200 hold=21 | regime | inner=dual_momentum, inner_params={"lookback":126,"skip":21,"top":10}, window=200 | 21 | 12470 | +261.8 | +79.9 | +248.8 | +96.4 | 0.54 | pass |

The best row, momentum with lookback 126, skip 21, top 5 and a 21-session hold, earned
+326.6 bp per trade (interval +135.9 to +531.5 bp, +313.5 bp at 3x costs, +167.2 bp excess)
over 7,965 entries, with a DSR of 0.67 at about 214 trials. That is below the 0.9 funding
bar, so it is not funded and not frozen.

## What did not pass

- No idea with a 1-session hold passed; the best is +3.6 bp per trade with a lower end of
  -6.8 bp.
- dual_momentum (lookback 252, skip 21, top 10, hold 5) fails: +41.6 bp, lower end -1.5 bp.
- Of 11 regime-wrapped reversal and low_vol ideas, one reversal idea passed with positive
  excess (+37.1 bp, hold 21) and one low_vol idea passed as beta only; the rest failed.
- Plain breakout, low_vol and reversal ideas did not run in this session. The proposer
  then drew a third of each cycle's specs as neighbours of the best ledger rows, which were
  momentum rows, a third as regime wrappers and a third uniformly over all specs. 192 of
  the 288 specs are regime wrappers, so the random third was mostly regime too, and the
  36 specs covered only part of the space.

## Least-tried families

Ledger rows per proposable family after the first cycle: breakout 0, low_vol 0, reversal
0, dual_momentum 1, turn_of_month 1, momentum 11, regime 25. The next sessions start with
the families at the top of this list (`scripts/idea_loop.py --families breakout low_vol
reversal`).

## Search policy change

The search policy changed after the first cycle. Commit c6e4333 made neighbour seeds favour
rows with positive excess over equal-weight holding. Commit e6024e7 ranks seeds and the
reports' first top-5 table by Sharpe ratio instead of lower interval end, draws the random
third family first and then a spec within the family, and adds `--families`. The first
cycle's 36 rows were produced under the earlier policy: seeds ranked by lower interval end
and a random third uniform over all specs.

## Broad-universe follow-up

The pre-registered S&P 500 momentum variants also fail the 0.9 DSR gate (best 0.64, PBO 0.234): see [broad-universe momentum results](broad-universe-momentum-results.md).

## Limitations

- **Absolute pass rule.** In a rising development sample most long-only 21-session ideas
  pass. The pass count measures that more than skill; use the excess column.
- **Near-duplicates.** Regime-wrapped variants that share an inner signal share most of their
  entries. All five top ledger rows use lookback 126 and skip 21, and the two
  window-100 regime rows share the same net mean (+251.0 bp) and lower end (+84.3 bp). The count of passes overstates the number of independent
  findings.
- **Dates.** The 36 loop rows and the report file carry the UTC date 2026-12-22. The run was
  on the evening of 2026-12-21 New York time. The ledger is append-only, so the dates stay.
  Later loop runs use New York dates.
- **Per-idea results.** The run did not save its per-idea results; the excess table in the
  report's addendum was rebuilt from the 36 ledger rows.
- **Deferred family.** `earnings_drift` is not implemented: the signal interface receives
  only bars, with no filing dates.
- **Sample.** One run, one seed, development years only. No holdout was read, and the
  deflated Sharpe counts trials but not the near-duplicate structure.
- **Survivorship.** The universe is today's 68 names, so results on it are likely inflated
  by survivorship: names that fell out of the market before today are missing.
