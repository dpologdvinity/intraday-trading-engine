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
