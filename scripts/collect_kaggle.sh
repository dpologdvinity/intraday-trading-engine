#!/usr/bin/env bash
# Collect a finished Kaggle RL kernel into artifacts/ and summarise it.
#
#   scripts/collect_kaggle.sh [--force] [--dry-run] [--trials N] [--expected N] \
#       [--summarizer MODULE] <kernel-slug> [dest-dir]
#
# Downloads the kernel output (`kaggle kernels output`), unpacks the results zip it holds
# (the single `*-results.zip`, e.g. `rl-rawfloor-results.zip`, whose single top-level directory holds one folder per
# configuration) into <dest-dir> (default artifacts/rl-search-rawfloor), then runs
#   python -m MODULE --out <dest-dir> --summarize [--trials N] [--expected N]
# (MODULE is --summarizer, default hft.ml.rl_train; the sequence grid uses hft.ml.seq_train,
# the wave-2 cross-sectional net hft.ml.xsec_train with its xsec-results.zip)
# and tees the printed summary to <dest-dir>/summary.json for the default rl_train (which
# also writes that file itself; the tee keeps the guard live whatever PYTHON runs). Other
# summarizers write summary.json themselves, so their output goes to <dest-dir>/summary.stdout.
# If the summary step fails, an empty tee file is removed so it cannot block a retry. Refuses when
# <dest-dir>/summary.json already exists unless --force is given. --dry-run prints the
# commands without running them. KAGGLE and PYTHON override the executables.
#
# For the bounded RL re-run (docs/specs/2026-12-22-rl-rerun-preregistration.md):
#   scripts/collect_kaggle.sh --trials 238 --expected 4 kaitlynbassford/hft-rl-rawfloor
set -euo pipefail

force=0
dry=0
trials=""
expected=""
summarizer="hft.ml.rl_train"
positional=()
while [ $# -gt 0 ]; do
  case "$1" in
    --force) force=1 ;;
    --dry-run) dry=1 ;;
    --trials) trials="${2:?--trials needs a number}"; shift ;;
    --expected) expected="${2:?--expected needs a number}"; shift ;;
    --summarizer) summarizer="${2:?--summarizer needs a module}"; shift ;;
    -h | --help) sed -n '2,20p' "$0"; exit 0 ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) positional+=("$1") ;;
  esac
  shift
done
if [ "${#positional[@]}" -lt 1 ] || [ "${#positional[@]}" -gt 2 ]; then
  echo "usage: $0 [--force] [--dry-run] [--trials N] [--expected N] [--summarizer MODULE] <kernel-slug> [dest-dir]" >&2
  exit 2
fi
kernel="${positional[0]}"
dest="${positional[1]:-artifacts/rl-search-rawfloor}"

cd "$(dirname "$0")/.."
kaggle="${KAGGLE:-kaggle}"
python="${PYTHON:-.venv/bin/python}"
tee_file="$dest/summary.json"
[ "$summarizer" = "hft.ml.rl_train" ] || tee_file="$dest/summary.stdout"
summarize=("$python" -m "$summarizer" --out "$dest" --summarize)
[ -n "$trials" ] && summarize+=(--trials "$trials")
[ -n "$expected" ] && summarize+=(--expected "$expected")

if [ -e "$dest/summary.json" ] && [ "$force" -eq 0 ]; then
  echo "refusing: $dest/summary.json exists (use --force to overwrite)" >&2
  exit 1
fi

if [ "$dry" -eq 1 ]; then
  echo "mkdir -p $dest"
  echo "$kaggle kernels output $kernel -p <tmpdir>"
  echo "unzip -q <tmpdir>/*-results.zip -d <tmpdir>/unpacked"
  echo "cp -R <tmpdir>/unpacked/<top-level-dir>/. $dest/"
  echo "${summarize[*]} | tee \"$tee_file\""
  exit 0
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
"$kaggle" kernels output "$kernel" -p "$work/output" > /dev/null
zips=("$work"/output/*-results.zip)
if [ ! -e "${zips[0]}" ]; then
  echo "no results zip in the kernel output (did the kernel finish?)" >&2
  exit 1
fi
if [ "${#zips[@]}" -ne 1 ]; then
  echo "expected one *-results.zip in the kernel output, found ${#zips[@]}" >&2
  exit 1
fi
mkdir -p "$work/unpacked" "$dest"
unzip -q "${zips[0]}" -d "$work/unpacked"
top=("$work"/unpacked/*/)
if [ "${#top[@]}" -ne 1 ]; then
  echo "expected one top-level directory in ${zips[0]##*/}" >&2
  exit 1
fi
cp -R "${top[0]}." "$dest/"
[ -e "$dest/not-run.json" ] && echo "not run (time cap): $(cat "$dest/not-run.json")"
[ -e "$dest/run-status.json" ] && echo "run status (not run, failed): $(cat "$dest/run-status.json")"
if ! "${summarize[@]}" | tee "$tee_file"; then
  [ -s "$tee_file" ] || rm -f "$tee_file"
  echo "summary failed; nothing kept in $tee_file" >&2
  exit 1
fi
