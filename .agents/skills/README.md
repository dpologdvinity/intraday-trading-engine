# Agent skills

Process skills used by coding agents in this repository. Codex reads them from
`.agents/skills/`; `.claude/skills/` holds symlinks to the same directories.

| Skill | Use it for |
| --- | --- |
| `investigate-first` | Ambiguous failures: rank hypotheses by evidence before editing. |
| `surgical-patch` | Bug fixes at the narrowest responsible layer, with a regression test. |
| `safe-refactor` | Structural changes bracketed by verification, behavior preserved. |
| `lean-build` | Feature work with a strict scope and an explicit stop condition. |
| `verify-and-stop` | Validation-only tasks: the smallest proof set, then stop. |
| `idea-loop` | Adding a signal family to the daily-bar idea loop and running one pre-registered cycle. |

## Attribution

The five process skills above, other than `idea-loop`, are unmodified copies from
[Caveman](https://github.com/JuliusBrussee/caveman) 3.0.0, Copyright 2026 Julius Brussee,
licensed under the Apache License 2.0 (see [LICENSE](LICENSE)). `idea-loop` is written for
this repository and is MIT-licensed like the rest of it.

- `colab-operator/`: operate Google Colab runtimes from the `colab` CLI (bundled skill of `google-colab-cli`; ADC auth, sessions, exec, run). Used for the wave-2 GPU runs on the owner's Colab Pro.

## Third-party skills (audited 2026-12-31)

The owner enabled the `trading-skills-backtesting` plugin (source
[tradermonty/claude-trading-skills](https://github.com/tradermonty/claude-trading-skills), MIT,
v0.1.0) in the project settings. A read-only audit of all 35 skills (489 files, 185 Python, no
binaries, no hooks, no auto-run, no network except two opt-in skills, no instruction-injection
patterns) found them safe to use selectively. Rules for agents in this repository:

- Approved for use: `trading-strategy-auditor`, `forward-test-designer`,
  `residual-edge-analyzer` (stdlib only, offline); with a small JSON adapter also
  `lookahead-bias-tester`, `strategy-robustness-tester`, `strategy-ablation-analyzer`,
  `portfolio-ledger-reconciler`, `strategy-portfolio-analyzer`; `quant-method-selector` as a
  checklist.
- Never use: `manifoldbt-backtester` (downloads an unpinned proprietary compiled engine),
  `mt5-robot-tester` (Windows MetaTrader, can touch a live account), the Jev/TypeSafe options of
  `ai-trade-opportunity-ranker` and `ai-judgment-backtester` (paid external API),
  `genetic-strategy-search` (adds trials that raise the deflated-Sharpe bar),
  `edge-candidate-agent` (runs user commands in an external repo).
- Point every skill's output directory at `tmp/` or `artifacts/`, never `.state/` or `logs/`,
  and review each command before running it: the skills declare no `allowed-tools`.
- A skill's statistics never replace the repository's pre-registered pass rules; they are extra
  evidence recorded alongside them.

## statistical-power (project-level, added 2027-01-02)

`statistical-power/` is an unmodified copy of the `statistical-power` skill (v1.3) from
[K-Dense Scientific Agent Skills](https://github.com/K-Dense-AI/scientific-agent-skills)
v2.72.0, MIT license, Copyright K-Dense Inc. (see the license line in its SKILL.md). It is kept
in this repository only (not at user level) for sample-size and power calculations when planning
paper tests and pre-registrations, next to the audited `forward-test-designer`. Its scripts need
statsmodels, pandas and matplotlib, which are not in the project venv: run them in a separate
`uv venv` under `tmp/`. The skill pre-approves Bash; point its outputs at `tmp/` or `artifacts/`.
