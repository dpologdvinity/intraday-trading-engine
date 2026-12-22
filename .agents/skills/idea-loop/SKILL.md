---
name: idea-loop
description: Extend the daily-bar idea loop with a new signal family. Use when a new loop report exists in docs/research/loop-reports or the owner asks for new idea families.
---

# Idea loop

The loop (`scripts/idea_loop.py`) proposes untried specs from the declared parameter spaces
in `hft/ideas/signals.py`, runs them on the development split, appends each result to
`docs/research/idea-ledger.md` and writes a report to `docs/research/loop-reports/`. This
skill is how an agent adds the next family and runs the loop once. How a cycle works and how
to read a report is in [docs/research/loop-playbook.md](../../../docs/research/loop-playbook.md).

## When to use

- A new report exists in `docs/research/loop-reports/` that nobody has acted on.
- The owner asks for new idea families.

## Rules

- Pre-register FIRST. The rule, the parameter space, the split, the costs and the pass rule go
  in a section of `docs/specs/` and are committed alone before any code or run.
- Development split only (2016-2022). Never run the holdout, the final test or `--holdout`.
- Never call a ledger pass "fundable", "frozen" or "validated". A pass is a research result;
  funding is the allocator's decision (deflated Sharpe at least 0.9 AND PBO below 0.5, or a long
  enough positive paper record).
- The loop does not edit costs, the pass rule or the parameter spaces after results are seen.
  A new candidate value is a new, separately pre-registered family or space.
- The ledger is append-only. Never edit or delete a row; a rerun is a new row.
- Every family needs the causal poison test: poison all rows from day d onward and check the
  signal up to d is unchanged (`tests/test_ideas_signals.py` runs it for every `REGISTRY` entry).
- Never print or commit secrets, never touch `tmp/*.pid` or the paper bots, and write `~`
  instead of the absolute home path in files and commit messages.

## Steps

1. Read the latest report in `docs/research/loop-reports/`: the caps and stop reason, the trial
   counts, the holding reference, the two top-5 tables, the beta-only flags and "Least-tried
   families".
2. Choose one of two paths. One path per session.
   - **Least-tried existing families.** If a family in "Least-tried families" is already in
     `SPACES`, its space is already pre-registered: skip to step 5 and run the loop with
     `--families <name> [<name> ...]` for those families.
   - **New families.** For a family that is not implemented yet (for example the deferred
     `earnings_drift`, or a stub in `docs/research/*.md`), do steps 3 and 4 first, then
     step 5.
3. Write its pre-registration section in `docs/specs/` and commit it alone
   (`docs(specs): ...`).
4. Implement the family in `hft/ideas/signals.py`: the signal function, its `REGISTRY`,
   `REQUIRED_PARAMS` and `SPACES` entries, and `_REGIME_INNER` if it can be an inner signal of
   `regime`. Add tests, including the causal poison test, and run
   `.venv/bin/python -m pytest -q tests/test_ideas_signals.py tests/test_ideas_proposer.py`
   plus `ruff check` and `ruff format --check` on the touched files.
5. Run the loop once with the default caps, pinned to the research cores:
   `taskset -c 0-3,6-9 .venv/bin/python scripts/idea_loop.py --root data/ml --seed <n>`,
   adding `--families <name> ...` to restrict it. Never use cores 4-5 (paper bots). Do not
   rerun it in the same session.
6. Commit the ledger rows and the report, then append a dated entry (idea, method, result,
   decision) to `docs/project-history.md`.

## Stop conditions

- No family has a pass with positive excess over equal-weight holding (not beta only) for two
  cycles in a row: stop and report to the owner instead of proposing more variants.
- The report says "Stopped by: budget": report it and do not restart in the same session.
- The proposer has nothing untried left: report that the declared spaces are exhausted.

## What a good report looks like

- The first sentence states the outcome with units: how many ideas ran, how many passed, how
  many of those are beta only, and the best row's net bp per trade, lower interval end and
  deflated Sharpe with its trial count.
- It says plainly whether anything meets the funding bar (deflated Sharpe at least 0.9).
- It names near-duplicate rows instead of counting them as independent finds.
- It lists limitations (development sample only, absolute pass rule) and what was not run.
