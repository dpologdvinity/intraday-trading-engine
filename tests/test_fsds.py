"""Tests for `hft.ml.fsds`: download manifest, 10-K extraction filters and fiscal tables.

Every input is a tiny synthetic FSDS zip written by the test; no network access."""

import io
import json
import math
import urllib.error
import zipfile
from datetime import date
from pathlib import Path

import pyarrow as pa
import pytest

from hft.ml import fsds
from hft.ml.fundamentals import factor_values

SUB_COLUMNS = [
    "adsh",
    "cik",
    "name",
    "sic",
    "countryba",
    "stprba",
    "cityba",
    "zipba",
    "bas1",
    "bas2",
    "baph",
    "countryma",
    "stprma",
    "cityma",
    "zipma",
    "mas1",
    "mas2",
    "countryinc",
    "stprinc",
    "ein",
    "former",
    "changed",
    "afs",
    "wksi",
    "fye",
    "form",
    "period",
    "fy",
    "fp",
    "filed",
    "accepted",
    "prevrpt",
    "detail",
    "instance",
    "nciks",
    "aciks",
]
SUB_HEADER = "\t".join(SUB_COLUMNS)
NUM_HEADER = "adsh\ttag\tversion\tddate\tqtrs\tuom\tsegments\tcoreg\tvalue\tfootnote"


def _sub_row(adsh: str, cik: int, name: str, form: str, filed: str, former: str = "") -> str:
    values = {
        "adsh": adsh,
        "cik": str(cik),
        "name": name,
        "former": former,
        "form": form,
        "period": "20191231",
        "fy": "2019",
        "fp": "FY",
        "filed": filed,
        "accepted": f"{filed[:4]}-{filed[4:6]}-{filed[6:]} 16:05:00.0",
        "prevrpt": "0",
    }
    return "\t".join(values.get(c, "") for c in SUB_COLUMNS)


def _num_row(adsh, tag, ddate, qtrs, value, *, version="us-gaap/2019", uom="USD", seg="", co=""):
    return "\t".join([adsh, tag, version, ddate, str(qtrs), uom, seg, co, str(value), ""])


def _zip(path: Path, subs: list[str], nums: list[str]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("sub.txt", "\n".join([SUB_HEADER, *subs]) + "\n")
        archive.writestr("num.txt", "\n".join([NUM_HEADER, *nums]) + "\n")
        archive.writestr("tag.txt", "tag\tversion\n")
        archive.writestr("pre.txt", "adsh\treport\n")
    return path


K1 = "0000000001-20-000001"  # a 10-K of CIK 1
Q1 = "0000000001-20-000002"  # a 10-Q of CIK 1
A1 = "0000000001-20-000003"  # a 10-K/A of CIK 1


def _quarter(tmp_path: Path) -> Path:
    subs = [
        _sub_row(K1, 1, "ACME CORP", "10-K", "20200220", former="ACME INC"),
        _sub_row(Q1, 1, "ACME CORP", "10-Q", "20200505"),
        _sub_row(A1, 1, "ACME CORP", "10-K/A", "20200601"),
    ]
    nums = [
        _num_row(K1, "NetIncomeLoss", "20191231", 4, 120),
        _num_row(K1, "NetIncomeLoss", "20181231", 4, 100),  # comparative year
        _num_row(K1, "NetCashProvidedByUsedInOperatingActivities", "20191231", 4, 150),
        _num_row(K1, "Assets", "20191231", 0, 1000),
        _num_row(K1, "Assets", "20181231", 0, 900),
        _num_row(K1, "ProfitLoss", "20191231", 4, 125),  # a lower-ranked alias
        _num_row(K1, "NetIncomeLoss", "20191231", 1, 30),  # one quarter: dropped
        _num_row(K1, "Assets", "20191231", 4, 5),  # an instant with a duration: dropped
        _num_row(K1, "Assets", "20191231", 0, 7, seg="Segment=East;"),  # dimensioned
        _num_row(K1, "Assets", "20191231", 0, 8, co="SubsidiaryCo"),  # co-registrant
        _num_row(K1, "Assets", "20191231", 0, 9, uom="EUR"),  # not USD
        _num_row(K1, "Assets", "20191231", 0, 11, version=K1),  # custom tag
        _num_row(K1, "Liabilities", "20191231", 0, 400),  # tag outside the concepts
        _num_row(K1, "Assets", "20191231", 0, 3, seg='"Investment=X\tName\tTerms;"'),  # tabs
        _num_row(Q1, "Assets", "20200331", 0, 1100),  # a 10-Q fact: dropped
        _num_row(A1, "Assets", "20191231", 0, 999),  # a 10-K/A fact: dropped
    ]
    return _zip(tmp_path / "2020q1.zip", subs, nums)


def test_quarter_names_span_and_validation():
    assert fsds.quarter_names("2009q3", "2010q2") == ["2009q3", "2009q4", "2010q1", "2010q2"]
    assert len(fsds.quarter_names()) == 56
    with pytest.raises(ValueError):
        fsds.quarter_names("2010q1", "2009q4")
    with pytest.raises(ValueError):
        fsds.quarter_names("2010q5", "2011q1")


def test_read_sub_keeps_only_10k(tmp_path):
    sub = fsds.read_sub(_quarter(tmp_path), "2020q1")
    assert sub["adsh"].to_pylist() == [K1]
    assert sub["cik"].to_pylist() == [1]
    assert sub["former"].to_pylist() == ["ACME INC"]
    assert sub["quarter"].to_pylist() == ["2020q1"]


@pytest.mark.parametrize("block_size", [256, fsds.BLOCK_SIZE])
def test_read_num_filters_and_streams(tmp_path, block_size):
    path = _quarter(tmp_path)
    sub = fsds.read_sub(path, "2020q1")
    num, skipped = fsds.read_num(path, sub["adsh"].combine_chunks(), block_size=block_size)
    assert skipped == 1  # the quoted-segments row with tabs
    kept = sorted(zip(num["tag"].to_pylist(), num["ddate"].to_pylist(), num["value"].to_pylist()))
    assert kept == [
        ("Assets", "20181231", 900.0),
        ("Assets", "20191231", 1000.0),
        ("NetCashProvidedByUsedInOperatingActivities", "20191231", 150.0),
        ("NetIncomeLoss", "20181231", 100.0),
        ("NetIncomeLoss", "20191231", 120.0),
        ("ProfitLoss", "20191231", 125.0),
    ]


def test_extract_and_fiscal_table(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _quarter(raw)
    result = fsds.extract(raw, tmp_path / "out", ["2020q1"])
    assert result["quarters"]["2020q1"] == {
        "sub_10k": 1,
        "num_kept": 6,
        "num_skipped_quoted_segments": 1,
    }
    sub, num = fsds.read_extracted(tmp_path / "out")
    facts = fsds.annual_facts_by_cik(sub, num, since=date(2007, 1, 1))
    tables = fsds.fiscal_tables(facts)
    (year,) = tables[1]  # one representative filing: the 2019 fiscal year
    assert (year.end, year.filed, year.accession) == ("2019-12-31", "2020-02-20", K1)
    assert year.values["net_income"] == 120.0  # NetIncomeLoss outranks ProfitLoss
    assert year.prior_assets == 900.0
    assert math.isclose(factor_values(year)["accruals"], (120 - 150) / 1000)
    assert math.isnan(year.values["revenue"])
    names = fsds.filer_names(sub)
    assert names[1] == [("2020-02-20", "ACME CORP", "ACME INC")]
    saved = json.loads((tmp_path / "out" / "extract.json").read_text())
    assert saved["sub.parquet"]["rows"] == 1


def test_since_drops_old_period_ends(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _quarter(raw)
    fsds.extract(raw, tmp_path / "out", ["2020q1"])
    sub, num = fsds.read_extracted(tmp_path / "out")
    facts = fsds.annual_facts_by_cik(sub, num, since=date(2019, 6, 1))
    assert {f.end for f in facts[1]} == {"2019-12-31"}


class _FakeSec:
    """Transport stub: serves zip bytes per URL, optionally failing first."""

    def __init__(self, payloads: dict[str, bytes], fail_first: int = 0, code: int = 503):
        self.payloads, self.fail_first, self.code = payloads, fail_first, code
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url: str, headers: dict[str, str], sink) -> dict[str, str]:
        self.calls.append((url, dict(headers)))
        if len(self.calls) <= self.fail_first:
            raise urllib.error.HTTPError(url, self.code, "busy", {}, io.BytesIO(b""))
        sink.write(self.payloads[url])
        return {"last_modified": "Fri, 27 Dec 2024 17:56:04 GMT"}


def _zip_bytes(tmp_path: Path) -> bytes:
    return _quarter(tmp_path).read_bytes()


def test_download_writes_manifest_and_is_idempotent(tmp_path):
    payload = _zip_bytes(tmp_path)
    url = fsds.quarter_url("2020q1")
    fake = _FakeSec({url: payload})
    slept: list[float] = []
    raw = tmp_path / "raw"
    manifest = fsds.download_quarters(
        ["2020q1"], raw, "research contact@example.com", transport=fake, sleep=slept.append
    )
    entry = manifest["quarters"]["2020q1"]
    assert entry["bytes"] == len(payload) and entry["url"] == url
    assert fake.calls[0][1]["User-Agent"] == "research contact@example.com"
    again = fsds.download_quarters(
        ["2020q1"], raw, "research contact@example.com", transport=fake, sleep=slept.append
    )
    assert len(fake.calls) == 1  # sha256 matched: no second request
    assert again["quarters"]["2020q1"]["sha256"] == entry["sha256"]
    text = (raw / "manifest.json").read_text()
    assert "contact@example.com" not in text  # the User-Agent never reaches a file


def test_download_retries_then_succeeds(tmp_path):
    url = fsds.quarter_url("2020q1")
    fake = _FakeSec({url: _zip_bytes(tmp_path)}, fail_first=2)
    slept: list[float] = []
    fsds.download_quarters(["2020q1"], tmp_path / "raw", "ua", transport=fake, sleep=slept.append)
    assert len(fake.calls) == 3
    assert slept[:1] == [fsds.BACKOFF_FIRST]


def test_download_requires_user_agent_and_rejects_non_zip(tmp_path):
    with pytest.raises(fsds.FsdsError):
        fsds.download_quarters(["2020q1"], tmp_path, " ")
    url = fsds.quarter_url("2020q1")
    fake = _FakeSec({url: b"<html>blocked</html>"})
    with pytest.raises(fsds.FsdsError, match="not a zip"):
        fsds.download_quarters(["2020q1"], tmp_path, "ua", transport=fake, sleep=lambda s: None)
    assert not (tmp_path / "2020q1.zip").exists()


def test_download_gives_up_on_client_error(tmp_path):
    url = fsds.quarter_url("2020q1")
    fake = _FakeSec({url: b""}, fail_first=9, code=403)
    with pytest.raises(fsds.FsdsError) as error:
        fsds.download_quarters(["2020q1"], tmp_path, "ua", transport=fake, sleep=lambda s: None)
    assert error.value.status == 403 and len(fake.calls) == 1
    assert json.loads((tmp_path / "manifest.json").read_text())["failed"]["2020q1"]["status"] == 403


def test_select_num_on_empty_table():
    empty = pa.table({c: pa.array([], pa.string()) for c in fsds.NUM_COLUMNS})
    empty = empty.set_column(4, "qtrs", pa.array([], pa.int64()))
    empty = empty.set_column(8, "value", pa.array([], pa.float64()))
    assert fsds.select_num(empty, pa.array([K1])).num_rows == 0


def test_other_malformed_rows_still_raise(tmp_path):
    bad = _num_row(K1, "Assets", "20191231", 0, 1) + "\textra"  # 11 columns, no quotes
    path = _zip(tmp_path / "bad.zip", [_sub_row(K1, 1, "ACME", "10-K", "20200220")], [bad])
    with pytest.raises(Exception, match="column"):
        fsds.read_num(path, pa.array([K1]))
