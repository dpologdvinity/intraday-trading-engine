# Colab runbook: wave-2 cross-sectional net (method D heavy run)

The Colab grid of `hft.ml.xsec_train` (`--grid colab`: the four base variants with width
128, up to 24 epochs, seeds 1 and 2, 8 runs) runs on a Colab Pro VM driven from this
machine with the official `colab` CLI. The VM executes `scripts/xsec_colab.py`, which
installs the pinned packages, downloads the private Kaggle data dataset, runs the grid
under a 10 h cap and always writes `/content/xsec-colab-results.zip`. Spec:
`docs/specs/2026-12-27-research-wave-2-design.md`, section D.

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
dropped connection skips the code unpack and data download that already happened; the
grid itself restarts, so collect the zip first if any variant finished.

The credentials file is copied to `~/.kaggle/` on the VM with mode 600 and is never
printed. Nothing secret is stored in this repository.

## After the session

Unpack the zip into `artifacts/wave2/xsec-colab/` and score it:

```bash
mkdir -p artifacts/wave2 && unzip -q tmp/xsec-colab-results.zip -d artifacts/wave2
.venv/bin/python -m hft.ml.xsec_train --out artifacts/wave2/xsec-colab --summarize --grid colab
```

`run-status.json` lists variants that were not run or failed. The spec scores the Colab
runs together with the Kaggle base grid; a candidate needs a seed-stable pass.

## Cost

Colab Pro compute units are spent while the VM exists, idle or not. Always run
`colab stop -s hft-xsec` (or `colab stop --all`) as soon as the zip is downloaded or the
run fails, and check `colab sessions` afterwards. An A100 burns units several times
faster than an L4; `colab usage` shows the rate and balance.
