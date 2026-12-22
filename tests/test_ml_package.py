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
