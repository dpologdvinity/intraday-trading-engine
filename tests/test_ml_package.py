import json
import zipfile

import pytest

from hft.ml.package import package_data


def test_data_package_holds_bars_and_calendar_only(tmp_path):
    data = tmp_path / "ml"
    (data / "1Min" / "NVDA").mkdir(parents=True)
    (data / "1Min" / "NVDA" / "2020.parquet").write_bytes(b"x")
    (data / "1Min" / "NVDA" / "2020.parquet.tmp").write_bytes(b"partial")
    (data / "calendar.json").write_text(json.dumps([]))
    target = package_data(data, tmp_path / "data.zip")
    names = zipfile.ZipFile(target).namelist()
    assert sorted(names) == [
        "hft-ml-data/1Min/NVDA/2020.parquet",
        "hft-ml-data/calendar.json",
        "hft-ml-data/manifest.json",  # training checks every file against it
    ]


def test_data_without_a_calendar_is_refused(tmp_path):
    with pytest.raises(ValueError, match="calendar"):
        package_data(tmp_path, tmp_path / "data.zip")


def test_changed_data_is_refused_once_it_has_a_manifest(tmp_path):
    from hft.ml.datasets import data_fingerprint, write_data_manifest

    (tmp_path / "1Day" / "SPY").mkdir(parents=True)
    bars = tmp_path / "1Day" / "SPY" / "2020.parquet"
    bars.write_bytes(b"a")
    (tmp_path / "calendar.json").write_text("[]")
    before = data_fingerprint(tmp_path)  # no manifest yet: just a hash
    write_data_manifest(tmp_path)
    assert data_fingerprint(tmp_path) == before
    bars.write_bytes(b"b")
    with pytest.raises(ValueError, match="manifest"):
        data_fingerprint(tmp_path)


def test_data_package_includes_raw_daily_and_leaves_out_private_dirs(tmp_path):
    """`1DayRaw` carries the traded-price factors; secrets and run state never ship."""
    data = tmp_path / "ml"
    (data / "1DayRaw" / "NVDA").mkdir(parents=True)
    (data / "1DayRaw" / "NVDA" / "2020.parquet").write_bytes(b"raw")
    (data / "calendar.json").write_text("[]")
    for private in (".state", "logs", "tmp"):
        (data / private).mkdir()
        (data / private / "leak.json").write_text("{}")
        (data / private / "leak.parquet").write_bytes(b"x")
    (data / ".env").write_text("SECRET=1")
    names = zipfile.ZipFile(package_data(data, tmp_path / "data.zip")).namelist()
    assert "hft-ml-data/1DayRaw/NVDA/2020.parquet" in names
    assert "hft-ml-data/calendar.json" in names
    for name in names:
        parts = name.split("/")
        assert not {".state", "logs", "tmp", ".env"} & set(parts), name


def test_code_package_is_the_committed_tree_without_private_files(tmp_path):
    """`git archive HEAD` cannot hold untracked files; assert on the listing anyway."""
    from hft.ml.package import package_code

    names = zipfile.ZipFile(package_code(tmp_path / "code.zip")).namelist()
    assert "hft-ml-code/hft/ml/rl_train.py" in names
    assert "hft-ml-code/COMMIT" in names
    for name in names:
        parts = name.split("/")[1:]
        assert not {".env", ".state", "logs", "tmp", "data", "artifacts"} & set(parts[:1]), name
        assert ".env" not in parts, name


def test_extra_root_is_packaged_under_its_basename_and_covered_by_the_manifest(tmp_path):
    """`--extra-root data/ml-broad` ships the broad universe for the wave-2 GPU net."""
    from hft.ml.datasets import data_manifest
    from hft.ml.package import main

    data = tmp_path / "ml"
    (data / "1Day" / "NVDA").mkdir(parents=True)
    (data / "1Day" / "NVDA" / "2020.parquet").write_bytes(b"ml")
    (data / "calendar.json").write_text("[]")
    broad = tmp_path / "ml-broad"
    (broad / "1Day" / "SPY").mkdir(parents=True)
    (broad / "1Day" / "SPY" / "2020.parquet").write_bytes(b"spy")
    (broad / "calendar.json").write_text("[]")
    (broad / ".env").write_text("SECRET=1")
    local_before = data_manifest(data)
    target = package_data(data, tmp_path / "data.zip", extra_roots=[broad])
    with zipfile.ZipFile(target) as archive:
        names = archive.namelist()
        top = json.loads(archive.read("hft-ml-data/manifest.json"))
        inner = json.loads(archive.read("hft-ml-data/ml-broad/manifest.json"))
    assert "hft-ml-data/ml-broad/1Day/SPY/2020.parquet" in names
    assert "hft-ml-data/ml-broad/calendar.json" in names
    assert not any(".env" in n for n in names)
    assert "ml-broad/1Day/SPY/2020.parquet" in top and "1Day/NVDA/2020.parquet" in top
    assert inner == data_manifest(broad)
    # the local manifest of the main root still describes only that root
    assert json.loads((data / "manifest.json").read_text()) == local_before
    assert not (broad / "manifest.json").exists()
    # the unpacked copy verifies against its manifest
    from hft.ml.datasets import data_fingerprint

    zipfile.ZipFile(target).extractall(tmp_path / "unpacked")
    data_fingerprint(tmp_path / "unpacked" / "hft-ml-data")
    data_fingerprint(tmp_path / "unpacked" / "hft-ml-data" / "ml-broad")
    out = tmp_path / "dist"
    with pytest.raises(SystemExit):  # an extra root named like an existing folder is refused
        main(["--data", str(data), "--out", str(out), "--extra-root", str(data / "1Day")])


def test_extra_root_without_calendar_is_refused(tmp_path):
    data = tmp_path / "ml"
    data.mkdir()
    (data / "calendar.json").write_text("[]")
    (tmp_path / "broad").mkdir()
    with pytest.raises(ValueError, match="calendar"):
        package_data(data, tmp_path / "d.zip", extra_roots=[tmp_path / "broad"])


def test_extra_root_ships_development_years_only(tmp_path):
    """A 2023 (holdout) year file in an extra root never enters the zip or its manifest."""
    from hft.ml.datasets import data_fingerprint

    data = tmp_path / "ml"
    (data / "1Day" / "NVDA").mkdir(parents=True)
    (data / "1Day" / "NVDA" / "2020.parquet").write_bytes(b"ml")
    (data / "calendar.json").write_text("[]")
    broad = tmp_path / "ml-broad"
    (broad / "1Day" / "SPY").mkdir(parents=True)
    for year in (2022, 2023):
        (broad / "1Day" / "SPY" / f"{year}.parquet").write_bytes(str(year).encode())
        (broad / "1Day" / "SPY" / f"{year}.json").write_text("{}")
    (broad / "calendar.json").write_text("[]")
    target = package_data(data, tmp_path / "data.zip", extra_roots=[broad])
    with zipfile.ZipFile(target) as archive:
        names = archive.namelist()
        top = json.loads(archive.read("hft-ml-data/manifest.json"))
        inner = json.loads(archive.read("hft-ml-data/ml-broad/manifest.json"))
    assert "hft-ml-data/ml-broad/1Day/SPY/2022.parquet" in names
    assert not any("2023" in n for n in names)
    assert not any("2023" in k for k in (*top, *inner))
    zipfile.ZipFile(target).extractall(tmp_path / "unpacked")
    data_fingerprint(tmp_path / "unpacked" / "hft-ml-data" / "ml-broad")
