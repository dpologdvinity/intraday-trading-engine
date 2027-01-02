"""Tests for hft.ml.insider: SEC insider data sets to a per-filing event table (no network)."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from hft.ml import insider
from hft.ml.insider import build_events, download_insider_zips, filings_from_quarter, read_quarter

SUB_HEAD = [
    "ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERTRADINGSYMBOL",
    "REMARKS",
]  # fmt: skip
OWN_HEAD = ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"]
TR_HEAD = [
    "ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_ACQUIRED_DISP_CD", "TRANS_SHARES",
    "TRANS_PRICEPERSHARE",
]  # fmt: skip


def tsv(head, rows):
    return "\n".join(["\t".join(head)] + ["\t".join(r) for r in rows]) + "\n"


def make_zip(sub=(), owners=(), trans=()) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("SUBMISSION.tsv", tsv(SUB_HEAD, sub))
        archive.writestr("REPORTINGOWNER.tsv", tsv(OWN_HEAD, owners))
        archive.writestr("NONDERIV_TRANS.tsv", tsv(TR_HEAD, trans))
        archive.writestr("FOOTNOTES.tsv", "ignored\n")
    return buffer.getvalue()


def sub(acc, filed="15-MAR-2016", doc="4", cik="0000001000", remarks=""):
    return [acc, filed, doc, cik, "AAA", remarks]


def trade(acc, date="10-MAR-2016", code="P", ad="A", shares="100", price="10.0"):
    return [acc, date, code, ad, shares, price]


def run(sub_rows, owner_rows, trans_rows, ciks=frozenset({1000})):
    """Event filings parsed from an in-memory quarterly zip."""
    tables = read_quarter(io.BytesIO(make_zip(sub_rows, owner_rows, trans_rows)))
    return filings_from_quarter(*tables, issuer_ciks=set(ciks))


def test_parses_quoted_remarks_and_blank_prices():
    rows = [sub("A1", remarks='"line one\ttabbed\nline two"')]
    owners = [["A1", "0000000007", "Officer"]]
    trans = [trade("A1", price=""), trade("A1", shares="5", price="2.5")]
    (filing,) = run(rows, owners, trans)
    assert filing.purchase_value == 12.5  # blank-price line does not qualify
    assert filing.has_purchase and not filing.has_sale
    assert filing.owners == (7,) and filing.issuer_cik == 1000
    assert filing.filing_date == "2016-03-15" and filing.document_type == "4"


def test_blank_or_nonnumeric_price_alone_is_no_purchase():
    owners = [["A1", "7", "Director"]]
    for bad in ("", "abc", "0", "-1"):
        (filing,) = run([sub("A1")], owners, [trade("A1", price=bad)])
        assert not filing.has_purchase and filing.purchase_value == 0.0


def test_amendments_are_never_events():
    owners = [["A1", "7", "Officer"], ["A2", "7", "Officer"]]
    rows = [sub("A1", doc="4/A"), sub("A2", doc="4")]
    filings = run(rows, owners, [trade("A1"), trade("A2")])
    assert [f.accession for f in filings] == ["A2"]


def test_joint_filing_owner_set():
    owners = [
        ["A1", "0000000007", "Officer,Director"],
        ["A1", "0000000008", "director"],
        ["A1", "0000000009", "TenPercentOwner"],
    ]
    (filing,) = run([sub("A1")], owners, [trade("A1", code="P"), trade("A1", code="S", ad="D")])
    assert filing.owners == (7, 8)
    assert filing.all_owners == (7, 8, 9)
    assert filing.has_purchase and filing.has_sale
    # (owner, code, trans_date, qualifying purchase line)
    assert sorted(filing.trans_months) == [
        (7, "P", "2016-03-10", True), (7, "S", "2016-03-10", False),
        (8, "P", "2016-03-10", True), (8, "S", "2016-03-10", False),
    ]  # fmt: skip


def test_ten_percent_owner_only_filing_is_not_an_event():
    assert run([sub("A1")], [["A1", "9", "TenPercentOwner"]], [trade("A1")]) == []


def test_purchase_value_sums_qualifying_lines_only():
    owners = [["A1", "7", "Officer"]]
    trans = [
        trade("A1", shares="100", price="10"),  # 1000
        trade("A1", shares="50", price="4"),  # 200
        trade("A1", code="A", price="9"),  # award, not a purchase
        trade("A1", ad="D"),  # P but disposed
        trade("A1", date="01-JAN-2016"),  # stale
        trade("A1", price="0"),
        trade("A1", shares="0", price="10"),  # no shares
        trade("A1", shares="-5", price="10"),  # negative shares
    ]
    (filing,) = run([sub("A1")], owners, trans)
    assert filing.purchase_value == 1200.0


def test_zero_shares_alone_is_no_purchase():
    owners = [["A1", "7", "Officer"]]
    for bad in ("0", "-5"):
        (filing,) = run([sub("A1")], owners, [trade("A1", shares=bad)])
        assert not filing.has_purchase and filing.purchase_value == 0.0
        assert [m[3] for m in filing.trans_months] == [False]


def test_header_is_decoded_like_the_body():
    # A latin1 column name must match its column_types entry, so the leading zeros survive.
    data = "ACCESSION_NUMBER\tCAT\xc9\nA1\t007\n".encode("latin1")
    table = insider._read_tsv(data)
    assert table.column_names == ["ACCESSION_NUMBER", "CAT\xc9"]
    assert table.column("CAT\xc9").to_pylist() == ["007"]


def test_stale_line_excluded_30_days():
    owners = [["A1", "7", "Officer"]]
    # filed 15-MAR-2016: 30 days earlier is 14-FEB-2016 (2016 leap year)
    (ok,) = run([sub("A1")], owners, [trade("A1", date="14-FEB-2016")])
    assert ok.has_purchase
    (late,) = run([sub("A1")], owners, [trade("A1", date="13-FEB-2016")])
    assert not late.has_purchase and late.purchase_value == 0.0


def test_stale_and_blank_date_lines_stay_in_trades_unqualified():
    owners = [["A1", "7", "Officer"]]
    trans = [
        trade("A1"),
        trade("A1", date="01-JAN-2016"),  # stale (> 30 days)
        trade("A1", date=""),  # blank date
        trade("A1", code="S", ad="D", date="01-JAN-2016"),
    ]
    (filing,) = run([sub("A1")], owners, trans)
    assert sorted(filing.trans_months) == [
        (7, "P", "", False), (7, "P", "2016-01-01", False), (7, "P", "2016-03-10", True),
        (7, "S", "2016-01-01", False),
    ]  # fmt: skip


def test_issuer_filter_by_cik():
    owners = [["A1", "7", "Officer"], ["A2", "7", "Officer"]]
    rows = [sub("A1", cik="0000001000"), sub("A2", cik="0000002000")]
    filings = run(rows, owners, [trade("A1"), trade("A2")])
    assert [f.accession for f in filings] == ["A1"]


class FakeClient:
    def __init__(self, payload: bytes):
        self.payload, self.urls = payload, []

    def get_bytes(self, url):
        self.urls.append(url)
        return self.payload


def test_manifest_written_and_existing_zips_kept(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    kept = raw / "2016q1_form345.zip"
    kept.write_bytes(b"old")
    client = FakeClient(make_zip())
    root = download_insider_zips(tmp_path, client, quarters=[(2016, 1), (2016, 2)])
    assert root == tmp_path
    assert kept.read_bytes() == b"old"
    assert client.urls == [insider.ZIP_URL.format(yyyy=2016, q=2)]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert set(manifest["zips"]) == {"2016q1_form345.zip", "2016q2_form345.zip"}
    entry = manifest["zips"]["2016q1_form345.zip"]
    assert entry["bytes"] == 3 and len(entry["sha256"]) == 64 and entry["downloaded_at"]


def test_zip_hash_is_streamed(tmp_path: Path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    body = make_zip()
    (raw / "2016q1_form345.zip").write_bytes(body)

    def refuse(self):
        raise AssertionError("zip must be hashed in a stream, not read whole")

    monkeypatch.setattr(Path, "read_bytes", refuse)
    download_insider_zips(tmp_path, FakeClient(b"x"), quarters=[(2016, 1)])
    entry = json.loads((tmp_path / "manifest.json").read_text())["zips"]["2016q1_form345.zip"]
    assert entry["sha256"] == hashlib.sha256(body).hexdigest() and entry["bytes"] == len(body)


def test_empty_download_is_rejected(tmp_path: Path):
    with pytest.raises(RuntimeError):
        download_insider_zips(tmp_path, FakeClient(b""), quarters=[(2016, 1)])
    assert not (tmp_path / "raw" / "2016q1_form345.zip").exists()


def test_build_events_writes_events_and_trades(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    owners = [["A1", "7", "Officer"], ["A1", "8", "Director"], ["A2", "7", "Officer"]]
    rows = [sub("A1"), sub("A2", cik="0000002000")]
    trans = [trade("A1"), trade("A1", code="S", ad="D"), trade("A1", code="M"), trade("A2")]
    (raw / "2016q1_form345.zip").write_bytes(make_zip(rows, owners, trans))
    events = build_events(tmp_path, {1000})
    assert events.num_rows == 1
    row = events.to_pylist()[0]
    assert row["accession"] == "A1" and row["owners"] == [7, 8] and row["has_sale"]
    stored = pq.read_table(tmp_path / "events.parquet")
    assert stored.num_rows == 1
    trades = pq.read_table(tmp_path / "trades.parquet").to_pylist()
    assert sorted((t["owner_cik"], t["code"]) for t in trades) == [
        (7, "P"), (7, "S"), (8, "P"), (8, "S"),
    ]  # fmt: skip
    assert {t["accession"] for t in trades} == {"A1"}
    assert {t["filing_date"] for t in trades} == {"2016-03-15"}
    assert {(t["code"], t["qualifying"]) for t in trades} == {("P", True), ("S", False)}
