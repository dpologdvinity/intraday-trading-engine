# Research wave 2: results (2026-12-27)

Pre-registration: [docs/specs/2026-12-27-research-wave-2-design.md](specs/2026-12-27-research-wave-2-design.md)
(committed before any run, with its two dated correction lines). Plan:
[docs/plans/2026-12-27-research-wave-2.md](plans/2026-12-27-research-wave-2.md). The 16 CPU rows
are in the [idea ledger](research/idea-ledger.md) (dated 2026-12-27; names start with `meta`,
`rank` or `volmom`; broad-universe rows end ` [broad:sp500-2026-12-26]`).

## Question

Three cheap CPU levers were still untested on daily bars: a second model that filters momentum
entries (A), a cross-sectional ranking model instead of per-name regression (B), and scaling the
momentum sleeve's exposure by realised volatility (C). Method D (a cross-sectional transformer
on GPU) is still running, see Pending.

## Status

| Method | Variants | Verdict |
| --- | --- | --- |
| A. Meta-labelled momentum | 6 | all fail the wave-2 rule and the funding gate |
| B. Cross-sectional LightGBM ranking | 8 | all fail the wave-2 rule and the funding gate |
| C. Volatility-managed momentum | 2 + unscaled control | both fail; control fails too |
| D. Cross-sectional daily net | 4 Kaggle + 8 Colab | pending |

Nothing reached the allocator candidate bar (DSR 0.9 and PBO below 0.5), so no seed re-run was
started and nothing was frozen or deployed.

## A. Meta-labelled momentum (6 variants)

Primary: momentum 126/21, top 10, hold 21. Extra pass condition: a higher DSR than the
unfiltered momentum on the same universe. Folds 2019-2022; costs per the spec.

| variant | trades | net bp/trade | 98.75% CI bp | 3x net | excess bp | Sharpe | DSR (318 trials) | DSR gain vs control |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| broad tau 0.55 | 9870 | +351.0 | +13.8 to +393.3 | +324.7 | +191.8 | 1.24 | 0.32 | 0.000 |
| broad size by p | 9870 | +351.0 | +13.7 to +393.1 | +324.6 | +191.8 | 1.24 | 0.32 | -0.000 |
| broad tau 0.65 | 574 | +257.9 | -13.7 to +820.4 | +236.7 | +310.0 | 0.83 | 0.01 | -0.309 |
| ml tau 0.55 | 9524 | +240.5 | -59.7 to +208.2 | +222.4 | +71.2 | 1.09 | 0.22 | +0.009 |
| ml size by p | 9870 | +238.4 | -63.2 to +207.7 | +220.4 | +69.2 | 1.09 | 0.22 | +0.005 |
| ml tau 0.65 | 4602 | +145.0 | -131.1 to +182.1 | +129.1 | +16.7 | 0.76 | 0.05 | -0.166 |

- The best DSR gain over the unfiltered control is +0.009 (ml, tau 0.55), which is noise. On the
  broad universe tau 0.55 and size-by-p reproduce the control's Sharpe to three decimals, so the
  classifier removes almost nothing there. The broad variants clear CI low, 3x and excess, but
  fail the added DSR condition.
- tau 0.65 destroys value: DSR gain -0.17 (ml) and -0.31 (broad). On the broad universe it
  trades on 128 of 1008 days and its CI includes zero.
- PBO over the six variants: 0.64 (threshold 0.5).

## B. Cross-sectional ranking (8 variants)

Rank-normalised features, hold 21, equal weight, versus gross equal-weight holding of the same
universe. Every L2 regression variant is the twin of a lambdarank variant.

| variant | trades | net bp/trade | 98.75% CI bp | 3x net | excess bp | Sharpe | DSR (326 trials) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ml l2 top 10 | 9870 | +217.0 | -28.9 to +127.0 | +195.7 | +47.7 | 0.87 | 0.11 |
| ml lambdarank top 10 | 9870 | +190.5 | -44.2 to +93.1 | +170.1 | +21.2 | 0.80 | 0.09 |
| ml l2 top 25 | 24675 | +184.3 | -25.9 to +56.6 | +164.0 | +15.0 | 0.83 | 0.10 |
| ml lambdarank top 25 | 24675 | +194.8 | -9.5 to +62.3 | +175.1 | +25.6 | 0.91 | 0.13 |
| broad l2 top 10 | 9870 | +165.7 | -115.1 to +126.6 | +132.9 | +6.5 | 0.59 | 0.04 |
| broad lambdarank top 10 | 9870 | +172.3 | -163.6 to +170.7 | +138.6 | +13.1 | 0.57 | 0.04 |
| broad l2 top 25 | 24675 | +181.4 | -55.6 to +113.5 | +150.1 | +22.2 | 0.78 | 0.08 |
| broad lambdarank top 25 | 24675 | +193.2 | -84.1 to +140.0 | +162.5 | +33.9 | 0.74 | 0.07 |

- All eight have positive excess over gross holding (+6.5 to +47.7 bp/trade) and positive 3x
  net, but every CI low is negative, Sharpe is 0.57 to 0.91 and DSR is 0.04 to 0.13.
- Lambdarank is not better than its L2 twin: it has the higher DSR in one of four pairs
  (ml top 25) and the higher excess in three of four, with differences inside the CI width.
- PBO over the eight variants: 0.47.

## C. Volatility-managed momentum (2 variants + control)

Scale factor `min(1, target / 63-session realised vol)` at each month-start decision, 68-name
universe, daily series from the portfolio backtester, scored on 1008 development days.

| series | net bp/day | 98.75% CI | 3x net bp/day | excess bp/day | Sharpe | DSR (328 trials) |
| --- | --- | --- | --- | --- | --- | --- |
| unscaled control | +10.6 | -5.3 to +10.4 | +10.4 | +2.6 | 0.89 | n/a |
| target 10% vol | +3.3 | -12.7 to +3.2 | +3.2 | -4.8 | 0.74 | 0.08 |
| target 15% vol | +5.0 | -10.0 to +4.1 | +4.9 | -3.0 | 0.76 | 0.08 |

Scaling to 10% or 15% lowers both return and Sharpe and turns the excess over holding negative.
The unscaled control itself fails: its CI includes zero. PBO over the two variants: 0.05, which
only says the two targets behave alike.

## Pending: D. Cross-sectional daily net

The Kaggle base grid (4 variants, kernel `kaitlynbassford/hft-xsec-search`) and the Colab heavy
grid (8 variants, `scripts/xsec_colab.py` through the `colab` CLI) are running. Collection and
the pooled 12-variant score follow [docs/research/colab-runbook.md](research/colab-runbook.md):

```bash
scripts/collect_kaggle.sh --summarizer hft.ml.xsec_train --expected 12 \
    kaitlynbassford/hft-xsec-search artifacts/wave2/xsec
# copy finished Colab variant folders into artifacts/wave2/xsec/, then:
.venv/bin/python -m hft.ml.xsec_train --out artifacts/wave2/xsec --summarize --record docs/research/idea-ledger.md
```

| variant | source | trades | net bp/trade | 98.75% CI bp | 3x net | excess bp | Sharpe | DSR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| to be filled after collection | | | | | | | | |

## Disclosures

- Trial counts at recording time (ledger plus variants): 318 (A), 326 (B), 328 (C). The summary
  commands now print 334, 336 and 330 because the 16 rows were appended afterwards; the
  deflated Sharpe in the ledger uses the recording-time counts.
- Development years 2016-2022 only. Holdout 2023-2024 and the test years were not read.
- The broad universe is today's S&P 500 constituents applied back to 2016 (survivorship), with a
  5 bp default half-spread for names outside the ML universe.
- The benchmark is gross equal-weight holding of the same universe, which is stricter than a
  net benchmark.
- Hold-21 cohort statistics mirror the idea harness (one series point per day, the mean of that
  day's entries). A first run on commit 8dd7d6d had the same verdicts. The review fixes added the
  stop-set embargo and pooled excess; most numbers moved slightly, but meta ml tau 0.65 excess
  moved from +112.6 to +16.7 bp and meta broad tau 0.65 from +167.3 to +310.0 bp, and PBO moved
  from 0.68 to 0.64 (A) and from 0.75 to 0.47 (B).
- Ledger conventions: A and B rows use the `sleeve` signal cell with bp/trade cells; C rows are
  sleeve rows with bp/day cells and hold "1". The unscaled control has no ledger row.
- Nothing was frozen or deployed.

## What this means

The three CPU levers do not add to plain momentum under these costs. The filter and the ranker
leave a positive but statistically indistinguishable edge over holding, with DSR far below the
0.9 gate, and volatility scaling cuts return more than it cuts risk. The meta-labelling,
learning-to-rank and volatility-managed levers are closed. The cross-sectional net verdict waits
for the GPU runs.
