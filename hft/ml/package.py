"""Build the two Kaggle uploads: the downloaded market data and this code.

    .venv/bin/python -m hft.ml.package --data data/ml --out dist/kaggle \\
        [--extra-root data/ml-broad ...]

Writes `hft-ml-data.zip` (daily, unadjusted daily and minute bars, news and the exchange calendar;
never `.env`, `.state/`, `logs/` or `tmp/`) and
`hft-ml-code.zip` (the committed source tree from `git archive HEAD`), each with a
SHA-256 in `uploads.json`. Each `--extra-root` (e.g. the wave-2 broad universe) ships
under `hft-ml-data/<basename>/` with its own `manifest.json`; the zip's top manifest covers
its files too, so the unpacked copy verifies as a whole. Upload both as private Kaggle datasets, attach them to
`notebooks/kaggle_train.ipynb`, turn on a GPU and run all cells.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

from .datasets import data_manifest, is_private, write_data_manifest
from .train import code_commit

ROOT = Path(__file__).resolve().parents[2]


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _data_files(root: Path) -> list[tuple[Path, Path]]:
    """`(path, relative)` of every packaged file under `root` (bars and JSON, no secrets)."""
    return [
        (path, path.relative_to(root))
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.suffix in (".parquet", ".json")
        and not is_private(path.relative_to(root))
    ]


EXTRA_LAST_YEAR = 2022  # extra roots ship development years only


def _development_only(relative: Path) -> bool:
    """False for a year file (`<year>.parquet`/`.json`) after `EXTRA_LAST_YEAR`."""
    stem = relative.stem
    return not (stem.isdigit() and len(stem) == 4 and int(stem) > EXTRA_LAST_YEAR)


def package_data(data, target, extra_roots: Sequence[Path] = ()) -> Path:
    """Zip `data` (and each extra root under its basename) into `target/hft-ml-data/`.

    `data/manifest.json` is rewritten for `data` alone, so the local copy keeps verifying;
    inside the zip the top manifest also lists every extra root's files under its basename
    and each extra root gets its own `manifest.json` (no file in an extra root is written).
    Extra roots ship only year files through `EXTRA_LAST_YEAR` (development years); the
    main root is packaged whole, as before, because its own loaders guard later years.
    """
    data = Path(data)
    extras = [Path(e) for e in extra_roots]
    for root in (data, *extras):
        if not (root / "calendar.json").exists():
            raise ValueError(f"{root} has no calendar.json; run hft.ml.download first")
    for extra in extras:
        if (data / extra.name).exists() or [e.name for e in extras].count(extra.name) > 1:
            raise ValueError(f"extra root name {extra.name!r} clashes with an existing folder")
    write_data_manifest(data)  # training refuses any copy whose files differ from this
    top = data_manifest(data)
    prefix = Path("hft-ml-data")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:  # Parquet is compressed
        for path, relative in _data_files(data):
            if relative != Path("manifest.json"):
                archive.write(path, prefix / relative)
        for extra in extras:
            inner = {k: v for k, v in data_manifest(extra).items() if _development_only(Path(k))}
            top.update({f"{extra.name}/{k}": v for k, v in inner.items() if k != "calendar.json"})
            for path, relative in _data_files(extra):
                if relative != Path("manifest.json") and _development_only(relative):
                    archive.write(path, prefix / extra.name / relative)
            text = json.dumps(inner, indent=1, sort_keys=True) + "\n"
            archive.writestr(str(prefix / extra.name / "manifest.json"), text)
        archive.writestr(
            str(prefix / "manifest.json"), json.dumps(top, indent=1, sort_keys=True) + "\n"
        )
    return target


def package_code(target) -> Path:
    subprocess.run(
        ["git", "archive", "--format=zip", "--prefix=hft-ml-code/", "-o", str(target), "HEAD"],
        cwd=ROOT,
        check=True,
    )
    with zipfile.ZipFile(target, "a") as archive:  # no .git on Kaggle: record the version
        archive.writestr("hft-ml-code/COMMIT", code_commit() + "\n")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "ml")
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "kaggle")
    parser.add_argument(
        "--extra-root",
        type=Path,
        action="append",
        default=[],
        help="another download root shipped under hft-ml-data/<basename>/ (repeatable)",
    )
    args = parser.parse_args(argv)
    for extra in args.extra_root:
        if (args.data / extra.name).exists():
            parser.error(f"--extra-root {extra.name!r} clashes with a folder of --data")
    args.out.mkdir(parents=True, exist_ok=True)
    built = [
        package_data(args.data, args.out / "hft-ml-data.zip", args.extra_root),
        package_code(args.out / "hft-ml-code.zip"),
    ]
    manifest = {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)} for p in built}
    (args.out / "uploads.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
