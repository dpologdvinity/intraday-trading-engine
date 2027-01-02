# Idea loop playbook

How the daily-bar idea loop runs, how to read its report, and why a pass is not funding.
The agent steps for adding a family are in the
[idea-loop skill](../../.agents/skills/idea-loop/SKILL.md). The first run is in
[idea loop results](../idea-loop-results.md).

## How a cycle works

```bash
taskset -c 0-3,6-9 .venv/bin/python scripts/idea_loop.py --root data/ml --cycles 3 \
    --proposals-per-cycle 12 --budget-seconds 1200 --seed 1
```

1. **Propose.** `hft.ideas.proposer.propose` reads the ledger and returns up to
   `--proposals-per-cycle` specs that no ledger row has tried. Specs come only from the
   parameter spaces `SPACES` in `hft/ideas/signals.py`, which are pre-registered in
   [the signal families pre-registration](../specs/2026-12-22-idea-loop-signals-preregistration.md).
   About a third of each cycle are neighbours of the five best development rows in the
   ledger (rows with positive excess over equal-weight holding first, each group ranked by
   annualised Sharpe ratio), a third are regime wrappers and a third are random. A random
   draw picks a family uniformly, then an untried spec within it, so the 192 regime
   wrappers among the 288 specs do not crowd out the plain families. `--families NAME ...`
   restricts all three thirds to the named families. `--seed` makes the draw reproducible.
   The holding reference `always` is never proposed.
2. **Run.** Each spec runs through the idea harness on the development split (2016-2022)
   with the shared cost model: each name's half-spread, a half-cent floor and 1 bp slippage
   per side, all priced on the traded (unadjusted) price. Bars load once per run.
3. **Append.** Each result is appended to [idea-ledger.md](idea-ledger.md) as soon as it
   finishes, so a crash loses at most the idea in progress. Rows are never edited.
4. **Report.** The loop writes `docs/research/loop-reports/<date>-seed<seed>.md` (a numeric
   suffix if the file exists). Dates are New York dates. If the run stops on an exception,
   a partial report is still written and the rows appended before it stay. `--dry-run`
   prints the report and writes no ledger row and no file.

## Caps and what stops a run

| Cap | Default | Flag |
| --- | --- | --- |
| Cycles | 3 | `--cycles` |
| Proposals per cycle | 12 | `--proposals-per-cycle` |
| Wall-clock budget | 1200 s | `--budget-seconds` |

The report names the stop reason. `cycles`: all cycles ran. `budget`: the time budget was
spent, checked before each idea, so a run can stop mid-cycle. `proposals`: the proposer had
nothing untried left in the declared spaces. A budget stop is not restarted in the same
session. Only the development split is read; the holdout and test years are refused.

## How to read a report

- **Absolute pass versus excess.** A row passes when the lower end of its 98.75%
  moving-block bootstrap interval of the entry-day mean is above 0 bp and the mean at 3x
  costs is above 0 bp. That rule is absolute: in a rising market, buying almost anything
  passes. The excess column is the net mean minus the cost-free equal-weight benchmark over
  the same entries. It is reported, not gated.
- **Beta only.** A pass with excess of 0 bp or less is market exposure, not an edge. The
  report flags it "pass (beta only)" and counts it separately.
- **Trial counts and deflated Sharpe.** The deflated Sharpe ratio (DSR) of each row counts
  the 124 earlier variants plus every ledger row so far plus the row itself, so it falls as
  the ledger grows. The report states the range used. Rows of one report share most of that
  count. Ledger DSRs are run-time values at different trial counts, so DSRs of rows from
  different runs are not directly comparable.
- **Near-duplicates.** Regime-wrapped variants that share an inner signal often share
  entries and statistics (two rows of the first run share a net mean of +251.0 bp and a lower end of +84.3 bp). They are fewer
  independent trials than their count, which inflates the apparent number of passes.
- **Units.** Net bp/trade is the mean return per entered name over the hold, in basis
  points. For a 21-session hold it is a 21-session return, not a daily one.
- **Holding reference.** The report runs `always` (buy every name at every open) at each
  hold the session used, on the same bars, costs and trial count. It is not a ledger row
  and not a trial. Plain holding with a 21-session hold passes the absolute rule, so a pass
  at that hold means little on its own. The reference's DSR is computed on absolute
  development returns and is not comparable to the allocator's out-of-sample gate (0.9).
- **Two top-5 tables.** One ranks the ledger's development rows by annualised Sharpe
  ratio, positive excess first, and still shows the lower confidence end. The other ranks
  them by excess over equal weight. Compare them: a high lower end with low excess is
  mostly beta. Bp per trade grows with the hold, so the lower end alone favours 21-session
  holds.
- **Positive excess is a point estimate.** Reading "probation" as "a pass with positive
  excess" has no interval on the excess: the excess is a mean with no confidence bound, so a
  small positive excess can be noise.

## Funding is not passing

A loop pass is a research result on the development sample. Capital comes from the
portfolio allocator (`hft/portfolio/allocator.py`), which sees only out-of-sample return
series:

- Funded needs a validation series of at least 20 days with DSR at least 0.9 and a
  probability of backtest overfitting (PBO) below 0.5, or at least 20 paper sessions with a
  positive sum.
- Probation (5% weight) needs a positive validation mean without that evidence.
- A loop row has no PBO and no paper record. Turning a row into a sleeve needs a
  pre-registered sleeve test, a holdout run that has not been spent, and then paper
  sessions on the broker paper account. Rule-strategy paper runs never count as
  graduation evidence.

## Scheduling a cycle

The loop is run by hand or by an agent following the skill. If the owner wants it on a
timer, this example line runs it at 22:00 ET on weekdays, after market hours, on the
research cores 0-3 and 6-9 (cores 4-5 belong to the paper bots). It is NOT installed by
this repository and needs the machine clock in New York time or an adjusted hour:

```cron
0 22 * * 1-5 cd ~/git/hft && nohup taskset -c 0-3,6-9 .venv/bin/python scripts/idea_loop.py --root data/ml --seed $(date +\%j) > tmp/idea-loop.log 2>&1 &
```

Every scheduled run appends ledger rows and raises later trial counts, so schedule it only
while there are pre-registered families left to try. Stop it when two cycles in a row
produce no pass with positive excess.

## GPU hand-off

The loop is CPU-only. Work that needs a GPU is a separate pre-registered job. The first
one is the bounded reinforcement-learning re-run under traded-price costs
([pre-registration](../specs/2026-12-22-rl-rerun-preregistration.md)). The steps are:

1. Commit the pre-registration alone.
2. Package the data and code with `python -m hft.ml.package --data data/ml --out
   dist/kaggle`. The data zip holds the bars, `1DayRaw`, news and the calendar, and never
   `.env`, `.state/`, `logs/` or `tmp/`.
3. Upload new versions of the private datasets `kaitlynbassford/hft-ml-data` and
   `kaitlynbassford/hft-ml-code` with `kaggle datasets version -p <dir> -m <note>`, where
   `<dir>` holds one zip and a `dataset-metadata.json` naming the existing slug.
4. Push the kernel (`notebooks/kaggle_rl.ipynb` with a `kernel-metadata.json` that names
   both datasets and `enable_gpu: true`) with `kaggle kernels push -p <dir>`. It runs for
   hours, so do not wait for it.
5. When the kernel finishes, collect and summarise it:

```bash
scripts/collect_kaggle.sh --trials 238 --expected 4 kaitlynbassford/hft-rl-rawfloor
```

The script downloads the kernel output into `artifacts/rl-search-rawfloor/` and runs
`python -m hft.ml.rl_train --summarize`, which writes `summary.json` there itself. The
script also tees the printed summary to the same file, a belt-and-braces copy of the same
bytes. It refuses to overwrite an existing summary without `--force`, and a failed summary
leaves no `summary.json` behind. The
`--trials` and `--expected` values are the ones the pre-registration fixes. Record the
verdict in `docs/ml-daytrader-results.md` and `docs/project-history.md`.

GPU results never enter the idea ledger and never reopen the spent 2023-2024 holdout.
Minute-bar sequence sleeves, the other GPU family, wait for a later plan.

## Broad universe runs

`scripts/try_idea.py` and the downloader can work on a symbol list outside the 68-name ML
universe (for example the S&P 500 list `configs/sp500-2026-12-26.txt`) in a separate data root,
so `data/ml` and its manifest stay untouched. Tickers with no data are logged and skipped.
Symbols outside the universe cost `--half-spread-default` bp per side (the pre-registration
in `docs/specs/2026-12-26-broad-universe-momentum-preregistration.md` fixes 5), and the ledger
idea name carries a ` [broad:<file stem>]` marker. The development split stays the default;
`data/` is git-ignored.

```
set -a; . ./.env; set +a   # never print
.venv/bin/python -m hft.ml.download --timeframe 1Day --root data/ml-broad --symbols-file configs/sp500-2026-12-26.txt --allow-outside-universe
.venv/bin/python -m hft.ml.download --raw-daily --root data/ml-broad --symbols-file configs/sp500-2026-12-26.txt --allow-outside-universe
.venv/bin/python scripts/try_idea.py --root data/ml-broad --symbols-file configs/sp500-2026-12-26.txt --half-spread-default 5 --signal momentum --param lookback=126 --param skip=21 --param top=25 --hold 21 --record
```

## Evaluation conventions v2

Families pre-registered from 2027-01-03 onward use three additions from the
[quantitative methods review](2027-01-02-quant-methods-review.md) (section 4, issue #103).
Every family recorded before that date keeps its conventions. The defaults of every
existing function are unchanged, so old results reproduce exactly. A pre-registration
states that it uses conventions v2.

1. **Full deflated Sharpe ratio.** `hft.ml.evaluate.deflated_sharpe_full(sharpe, n_obs,
   skew, kurt, trials, periods_per_year)` is the Bailey and Lopez de Prado (2014)
   expression with the skewness and Pearson kurtosis of the return series
   (`return_moments`). The expected maximum Sharpe under N trials uses the
   Euler-Mascheroni form. With skew 0 and kurtosis 3 it equals the old `deflated_sharpe`.
   Negative skew and fat tails lower a deflated Sharpe above 0.5. Pass `dsr="full"` to
   `hft.ml.wave2.wave2_summarize` or `hft.portfolio.series_stats.score_series`. Both
   numbers then appear in the summary, the 0.9 gate reads the full one, and wave-2 ledger
   rows print "<full> full, <normal> normal (N trials)". The Sharpe and the moments share
   one period basis. For a wave-2 cohort series held h sessions that basis is the cohort,
   with 252 / h periods a year. Cohorts entered on consecutive days overlap, so the
   observation count is the effective days / h (`hft.ml.wave2.full_dsr`). With normal
   moments this stays within about 0.01 of the old deflated Sharpe. The meta-label
   control's gain uses the same basis, with the variant's moments when the control's are
   not stored.
2. **Purge and embargo in sessions.** `hft.ml.folds.purged_yearly_splits(entry, calendar,
   years, label_horizon=h, embargo_sessions=e)` counts sessions, not panel rows. A
   training row before the test year must exit (entry + h) and clear the embargo
   (entry + e) before the year's first session. With `train_after=True`, rows after the
   year train only from e sessions after its last session. An embargo shorter than the
   label horizon raises an error (`check_embargo`). The default embargo stays 21 sessions,
   so a 63-session label needs `embargo_sessions=63`. Entries and label exits on or after
   2023-01-01 are refused. `yearly_folds` and `hold21.fold_rows` accept an optional
   `label_horizon` for the same check. `yearly_folds` counts its embargo in rows, so on a
   panel with several rows per session the check compares sessions with rows and is too
   weak; use `purged_yearly_splits` there. `ranker.walk_forward_splits` and
   `ranker_ext.walk_forward_splits` take an optional `embargo_sessions`, checked against
   their own label horizon (`horizon` or `hold`). Left unset, they keep family G's 21
   sessions and family L1's purge by the hold.
3. **Rank-IC gate before any portfolio.** `hft.ml.ic_gate.rank_ic_report(predictions,
   forward_excess, dates)` averages the per-date Spearman rank IC by calendar year and
   computes a year-block t-statistic over the years. `passes_ic_gate(report,
   t_threshold=3.0)` needs t above 3.0 (Harvey, Liu and Zhu) over at least 3 years.
   Rankers that fail the gate build no portfolio. The family L2 pre-registration wires the
   gate into its script; the L1 script does not use it.
