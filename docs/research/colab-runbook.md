# Colab runbook: wave-2 cross-sectional net (method D heavy run)

The Colab grid of `hft.ml.xsec_train` (`--grid colab`: the four base variants with width
128, up to 24 epochs, seeds 1 and 2, 8 runs) runs on a Colab Pro VM driven from this
machine with the official `colab` CLI. The VM executes `scripts/xsec_colab.py`, which
installs only missing packages, downloads the private Kaggle data dataset, runs the grid
under a 10 h cap and rewrites `/content/xsec-colab-results.zip` after every variant. Spec:
`docs/specs/2026-12-27-research-wave-2-design.md`, section D (see its 2026-12-27
correction: the agent runs this through the `colab` CLI, results land in
`artifacts/wave2/xsec/`, and no `hft-colab-results` Kaggle dataset is used).

## Before the session

1. Commit the code to run. Build the uploads (the data zip must hold `ml-broad`):

   ```bash
   .venv/bin/python -m hft.ml.package --data data/ml --extra-root data/ml-broad --out dist/kaggle
   ```

2. Make sure `kaitlynbassford/hft-ml-data` on Kaggle is the version built with
   `--extra-root data/ml-broad` (the runner refuses data without `ml-broad`, `1DayRaw`,
   `1Day/SPY` or `1Day/QQQ`).

## Controller sequence

```bash
colab --auth=adc new -s hft-xsec --gpu A100          # fallback: --gpu L4
colab upload -s hft-xsec dist/kaggle/hft-ml-code.zip /content/hft-ml-code.zip
colab upload -s hft-xsec ~/.kaggle/access_token /content/access_token   # or kaggle.json
colab exec -s hft-xsec --timeout 0 -f scripts/xsec_colab.py
colab download -s hft-xsec /content/xsec-colab-results.zip tmp/xsec-colab-results.zip
colab stop -s hft-xsec
```

`--timeout 0` matters: `colab exec` otherwise fails after 30 s without output, and one
variant can train silently for longer than that. Options go through environment
variables, because `exec` runs the file inside the kernel:
`colab exec ... --env XSEC_CAP_HOURS=4` (also `XSEC_VARIANT_SECONDS`, `XSEC_DEVICE`,
`XSEC_SKIP_SETUP=1` to rerun the grid on an already prepared VM). Re-executing after a
dropped connection skips the code unpack, the data download and every finished variant.

The credentials file is copied to `~/.kaggle/` on the VM with mode 600 and is never
printed. Nothing secret is stored in this repository.

## Resume and partial results

The runner rewrites `/content/xsec-colab-results.zip` after every variant, so a preempted
or stopped VM still leaves the finished variants collectable: download the zip first.
On a re-exec it skips every variant whose `summary.json` in `/content/xsec-colab/`
parses and holds `source` (the final write; summaries are written atomically). A
truncated or incomplete one is treated as unfinished: its folder is removed and the
variant re-runs. The previous `run-status.json` is merged: the original `started_at` is
kept, `failed` and wall times accumulate, and the 10 h cap counts from the first start.

A preempted VM loses `/content`. To resume on a new VM, download the partial zip first
(if the old session still answers), then re-upload it before the exec; the runner
unpacks `/content/xsec-colab-results.zip` into `/content/xsec-colab/` when that folder
is missing:

```bash
colab download -s hft-xsec /content/xsec-colab-results.zip tmp/xsec-colab-results.zip
colab stop -s hft-xsec
colab --auth=adc new -s hft-xsec --gpu A100          # fallback: --gpu L4
colab upload -s hft-xsec dist/kaggle/hft-ml-code.zip /content/hft-ml-code.zip
colab upload -s hft-xsec ~/.kaggle/access_token /content/access_token
colab upload -s hft-xsec tmp/xsec-colab-results.zip /content/xsec-colab-results.zip
colab exec -s hft-xsec --timeout 0 -f scripts/xsec_colab.py
``` `run-status.json` records `started_at`, `finished_at`, the variant
list, the done list, `not_run`, `failed`, wall times, the package versions and the CUDA
device name.

Dependencies: only packages that are missing on the VM are installed (pyarrow, scipy,
lightgbm at the pins in `requirements-*.txt`, and the Kaggle CLI). numpy and torch are
never installed or upgraded, because Colab ships matching CUDA builds; the versions that
actually ran are in `run-status.json`.

## Collection

Both sources go into one folder, `artifacts/wave2/xsec/`, and are scored together (each
variant's `config.json` names its `source`: `kaggle` or `colab`):

```bash
# Kaggle base grid (4 variants; the summary stays partial until the Colab grid joins)
scripts/collect_kaggle.sh --summarizer hft.ml.xsec_train --expected 12 \
    kaitlynbassford/hft-xsec-search artifacts/wave2/xsec
# Colab heavy grid (8 variants): copy only FINISHED variant folders (with summary.json)
mkdir -p tmp/xsec-colab && unzip -q -o tmp/xsec-colab-results.zip -d tmp/xsec-colab
for d in tmp/xsec-colab/xsec-colab/*/; do
  [ -f "$d/summary.json" ] && cp -r "$d" artifacts/wave2/xsec/
done
cp tmp/xsec-colab/xsec-colab/run-status.json artifacts/wave2/xsec/colab-run-status.json
# pooled score of all 12 (summary.json, PBO, table with the source column)
.venv/bin/python -m hft.ml.xsec_train --out artifacts/wave2/xsec --summarize
```

`--summarize` expects 12 variants by default; PBO is computed only when all 12 are
present. The spec scores the Colab runs together with the Kaggle base grid; a candidate
needs a seed-stable pass. Record ledger rows once, after the pooled summary, with
`--record docs/research/idea-ledger.md`.

## Cost

Colab Pro compute units are spent while the VM exists, idle or not. Always run
`colab stop -s hft-xsec` (or `colab stop --all`) as soon as the zip is downloaded or the
run fails, and check `colab sessions` afterwards. An A100 burns units several times
faster than an L4; `colab usage` shows the rate and balance.
