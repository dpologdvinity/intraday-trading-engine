# Fundamentals factors on the broad universe: results

Evaluation of the [pre-registered rules](specs/2026-12-28-fundamentals-factors-preregistration.md)
on 493 current S&P 500 names, 2016-2022 development years only. Four documented factors come
from annual 10-K facts in the SEC companyfacts cache: gross profitability (gp_a), return on
assets (roa), accruals (low is good) and asset growth (low is good), plus a composite of the four.
Each variant buys the top 25 names by factor rank, or by the mean of factor rank and 126/21
momentum rank, at the open and exits 63 sessions later. Net returns pay half-spread, a half-cent
floor and 1 bp per side; excess is net minus the gross equal-weight holding return over the same
opens, on the entry-day cohort basis of `hft/ml/wave2.py`.

```bash
.venv/bin/python scripts/fundamentals_factors.py extract | run | summarize --record
```

Artifacts are in `artifacts/fundamentals/`. The holdout (2023-2024) and test years were not read.

## Coverage, recorded before any return

| Item | Value |
| --- | ---: |
| Symbols requested / with companyfacts / skipped | 493 / 492 / 1 |
| Names without a 10-K | 1 |

Names with at least eight fiscal years of each concept, from the committed extraction
(10-K only, one representative filing per fiscal year):

| Concept | Extraction | Spec's ad hoc pre-scan |
| --- | ---: | ---: |
| Revenue | 425 | 372 |
| Cost of revenue | 260 | 245 |
| Gross profit | 171 | 153 |
| Total assets | 456 | 425 |
| Net income | 450 | 421 |
| Operating cash flow | 454 | 429 |

The extraction counts are higher because of the dated amendment made before any run: aliases
resolve per representative filing, not per company. Filers switched revenue tags around 2018
(AAPL tags `Revenues` only in its 2018 10-K), and a per-company rule blanked revenue for most
years of such names.

Names ranked per factor, 2016 to 2022 (`counters.json`):

| Factor | 2016 | 2022 |
| --- | ---: | ---: |
| Gross profitability | 262 | 286 |
| Return on assets | 419 | 470 |
| Accruals | 419 | 470 |
| Asset growth | 431 | 475 |
| Composite | 429 | 473 |

Gross profitability ranks 260 to 290 names against 420 to 475 for the others, because many
filers report neither gross profit nor cost of revenue.

## Ten variants

Intervals are the 98.75% moving-block bootstrap interval of the pooled excess over holding,
block 63 sessions, in bp per trade. Sharpe is the cohort Sharpe times sqrt(252/63). DSR is at 360
trials. The pre-registered rule: interval low above zero, 3x net above zero, excess above zero.

| Variant | Trades | Net bp | Interval | 3x net | Excess | Sharpe | DSR | Rule |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| accruals, solo | 42,450 | +802.7 | +144.3 to +664.2 | +734.1 | +363.6 | 1.37 | 0.73 | pass |
| accruals + momentum | 38,775 | +725.0 | +115.7 to +509.7 | +705.1 | +313.5 | 1.32 | 0.63 | pass |
| gp_a + momentum | 38,775 | +549.6 | -62.7 to +338.7 | +511.8 | +138.1 | 1.19 | 0.50 | fail |
| composite, solo | 42,450 | +481.2 | -67.7 to +149.5 | +437.4 | +42.1 | 1.12 | 0.48 | fail |
| composite + momentum | 38,775 | +482.6 | -68.8 to +201.7 | +471.9 | +71.1 | 1.11 | 0.42 | fail |
| gp_a, solo | 42,450 | +445.2 | -155.5 to +156.4 | +401.6 | +6.1 | 1.04 | 0.40 | fail |
| asset growth, solo | 41,956 | +519.5 | -115.6 to +292.5 | +475.1 | +80.4 | 1.01 | 0.37 | fail |
| asset growth + momentum | 38,775 | +525.9 | -61.8 to +290.3 | +511.1 | +114.3 | 1.07 | 0.39 | fail |
| roa + momentum | 38,775 | +469.6 | -177.4 to +244.9 | +451.2 | +58.1 | 1.03 | 0.35 | fail |
| roa, solo | 42,450 | +410.8 | -189.9 to +136.6 | +361.2 | -28.3 | 0.99 | 0.35 | fail |

Two variants pass the ledger rule. Accruals solo has the highest DSR of any ledger row, above the
broad-universe momentum lead at 0.67. Neither reaches the 0.9 gate, and PBO over the ten variants
is 0.58, above the 0.5 limit. By the pre-registered rule this is a pass below the gate and not an
allocator candidate. The eight failing variants all have a negative interval low, and the best of
them, gp_a + momentum, has DSR 0.50.

## Controls (reported, not trials)

| Control | Trades | Net bp | Interval | Excess bp | Rule |
| --- | ---: | ---: | --- | ---: | --- |
| Momentum only, top 25, hold 63 | 38,775 | +718.2 | +51 to +539 | +306.6 | pass |
| Composite, hold 21 | 43,500 | +158.3 | -35 to +37 | +3.8 | fail |

Momentum alone, with no fundamentals, gives +306.6 bp of excess at hold 63. That is the hold-63
cousin of the ledger's momentum lead, and it matches accruals + momentum (+313.5). So most of the
accruals + momentum result is momentum. Accruals solo adds about +57 bp over that control with no
momentum input at all. The composite at hold 21 earns +3.8 bp, against +42.1 at hold 63.

## What this means

Low accruals, meaning operating cash flow well above net income, is the only fundamentals signal
that separates from holding in these years. That agrees with Sloan (1996). Combining it with
momentum does not improve on accruals alone. Profitability, return on assets, asset growth and the
composite do not separate from holding: every interval includes zero. Turnover is low, so costs
barely matter, and 3x nets stay within about 70 bp of the 1x nets.

PBO of 0.58 means that picking the best of these ten variants in-sample is unreliable, even
though accruals leads on every measure here. The accruals result is one signal out of five
tested, each in two forms, and the gate exists for that reason.

## Decision

Per the pre-registration, this records the result and closes the daily-bar fundamentals lever.
Nothing was frozen or deployed, and the holdout and test years remain unread.

Controller note, not a decision: low accruals is now the strongest row in the idea ledger. A
probation sleeve for forward paper evidence would be a separate owner decision and would need its
own sleeve spec.

## Disclosures

- **Development years only.** The 2023-2024 holdout and the test years were not read.
- **Survivorship.** The universe is today's S&P 500 constituents. Quality-type factors such as
  accruals and profitability benefit from this: names that deteriorated and left the index are
  absent, so the factor results are likely flattered.
- **Benchmark.** Excess is against gross holding, which is stricter than a net benchmark.
- **Costs.** 5 bp default half-spread outside the ML universe, a half-cent floor and 1 bp slippage
  per side, with 3x stress on both sides.
- **Data rules.** As-filed 10-K values only, first-filed filing per fiscal year, no restatements.
  Values become usable at the open of the second session after the filing date, and stay usable
  for at most 548 days after the fiscal year end.
- **Per-filing aliases.** The amendment changed alias resolution from per company to per
  representative filing before any run, so the coverage counts above differ from the pre-scan.
- **Untradable picks.** Zero in every variant. The solo variants hold 42,450 trades, which is
  1,698 entry days times 25; asset growth has 41,956 because it needs a prior-year assets value, so on early
  sessions fewer than 25 names carry a score and the cohort is smaller; the untradable count is still zero.
- **Ranked sets differ.** Gross profitability ranks about 260 to 350 names, the others about 420
  to 475.
- **PBO.** 0.58 over the ten variants, per-session basis; the two controls are outside it.
- **Trials.** 360 at recording time. The ledger signal cell is `sleeve`.
- **Code state.** Numbers come from the run on commit 26d6f06. The later hygiene commit changed
  tests, docstrings and counters only; the scoring modules are byte-identical.
