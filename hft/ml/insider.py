"""SEC Insider Transactions Data Sets turned into a per-filing event table.

Source: one `<yyyy>q<n>_form345.zip` per quarter (2013q1-2022q4). Used tables are
SUBMISSION, REPORTINGOWNER and NONDERIV_TRANS (tab-delimited, quoted fields may hold
tabs and newlines, every column read as string). Dates are `DD-MON-YYYY` in the files
and ISO `YYYY-MM-DD` in the output.

Qualifying rules (pre-registered in docs/specs/2026-12-28-insider-purchases-preregistration.md):

* Only DOCUMENT_TYPE `4` filings are kept. `4/A` amendments are excluded outright, so
  `Filing.document_type` is always `4`. Originals stay in even if later amended.
* Issuer filter: ISSUERCIK must be in the caller's `issuer_ciks`.
* A *qualifying owner* is a REPORTINGOWNER row of the filing whose RPTOWNER_RELATIONSHIP
  contains `Officer` or `Director` (case-insensitive substring). A filing with no such
  owner is not an event, even if its lines qualify (ten-percent-owner-only filings).
* Transactions are keyed by accession, not by owner, so a filing's qualifying owners are
  all its Officer/Director owners.
* A *qualifying purchase line* has TRANS_CODE `P`, TRANS_ACQUIRED_DISP_CD `A`,
  TRANS_PRICEPERSHARE > 0 and TRANS_SHARES > 0 (blank or non-numeric values mean the
  line does not qualify), and FILING_DATE - TRANS_DATE <= 30 days (a blank or unparsable
  TRANS_DATE does not qualify; a trade dated after the filing is not stale).
* `has_purchase` iff the filing has at least one qualifying purchase line;
  `purchase_value` = sum of qualifying lines' TRANS_SHARES x TRANS_PRICEPERSHARE.
* `has_sale` iff at least one line has TRANS_CODE `S` and TRANS_ACQUIRED_DISP_CD `D`
  (no staleness or price test).
* `trades.parquet` holds every P or S line of an event filing, once per qualifying
  owner (accession, issuer_cik, owner_cik, code, trans_date, filing_date, qualifying), for
  the later routine-versus-opportunistic classification. Lines are kept whatever their
  age: a stale (> 30 days) or blank-date P line stays in the table with `qualifying`
  False (blank dates are stored as ""; the rules ignore unparsable dates in the history),
  and so does every S line. `qualifying` is True only for the P lines that count toward
  `has_purchase` (price > 0, shares > 0, acquired, within the staleness limit).
  `filing_date` is the filing's own FILING_DATE (ISO, as in events), so the rules can
  keep only history reported before an event.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import BinaryIO, NamedTuple

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from hft.ml.earnings import EdgarClient
from hft.ml.wave2 import write_json_atomic

ZIP_URL = (
    "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/"
    "{yyyy}q{q}_form345.zip"
)
QUARTERS: list[tuple[int, int]] = [(y, q) for y in range(2013, 2023) for q in range(1, 5)]
MAX_STALENESS_DAYS = 30
_MONTHS = {
    m: i
    for i, m in enumerate(
        ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1
    )
}


class Filing(NamedTuple):
    """One Form 4 of a universe issuer with at least one Officer/Director owner."""

    accession: str
    issuer_cik: int
    filing_date: str  # ISO
    document_type: str  # always "4"
    owners: tuple[int, ...]  # qualifying Officer/Director owner CIKs, sorted
    all_owners: tuple[int, ...]  # every reporting owner CIK, sorted
    purchase_value: float
    has_purchase: bool
    has_sale: bool
    # (owner cik, code, trans_date or "", qualifying purchase line) of every P/S line
    trans_months: tuple[tuple[int, str, str, bool], ...]


def download_insider_zips(
    root: Path, client: EdgarClient, *, quarters: Sequence[tuple[int, int]] = QUARTERS
) -> Path:
    """Fetch missing quarterly zips into `root/raw/` and write `root/manifest.json`.

    Existing zips are kept (and hashed). A download is written to a `.part` file and
    renamed, and an empty body raises RuntimeError. The manifest holds sha256, bytes
    and download time per zip (the time is kept from an earlier manifest if present).
    """
    root = Path(root)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    previous = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text()).get("zips", {})
    zips = {}
    for year, quarter in quarters:
        name = f"{year}q{quarter}_form345.zip"
        path = raw / name
        stamp = previous.get(name, {}).get("downloaded_at")
        if not path.exists():
            body = client.get_bytes(ZIP_URL.format(yyyy=year, q=quarter))
            if not body:
                raise RuntimeError(f"empty download for {name}")
            part = path.with_name(f"{name}.part")
            part.write_bytes(body)
            os.replace(part, path)
            stamp = datetime.now(UTC).isoformat(timespec="seconds")
        with open(path, "rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        zips[name] = {
            "sha256": digest,
            "bytes": path.stat().st_size,
            "downloaded_at": stamp
            or datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds"),
        }
    write_json_atomic(manifest_path, {"source": ZIP_URL, "zips": zips}, indent=2, sort_keys=True)
    return root


def _read_tsv(data: bytes) -> pa.Table:
    """Parse one tab-delimited member with every column a nullable string."""
    header = data.split(b"\n", 1)[0].decode("latin1").rstrip("\r")
    names = header.split("\t")
    return pacsv.read_csv(
        io.BytesIO(data),
        read_options=pacsv.ReadOptions(encoding="latin1"),
        parse_options=pacsv.ParseOptions(delimiter="\t", quote_char='"', newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(
            column_types={n: pa.string() for n in names}, strings_can_be_null=True
        ),
    )


def read_quarter(zip_path: Path | BinaryIO) -> tuple[pa.Table, pa.Table, pa.Table]:
    """(SUBMISSION, REPORTINGOWNER, NONDERIV_TRANS) of one quarterly zip, all-string columns."""
    with zipfile.ZipFile(zip_path) as archive:
        return tuple(  # type: ignore[return-value]
            _read_tsv(archive.read(f"{name}.tsv"))
            for name in ("SUBMISSION", "REPORTINGOWNER", "NONDERIV_TRANS")
        )


def _day(text: str | None) -> date | None:
    """`DD-MON-YYYY` (also ISO) to a date; None when blank or malformed."""
    if not text:
        return None
    try:
        day, month, year = text.strip().split("-")
        return date(int(year), _MONTHS[month.upper()], int(day))
    except (ValueError, KeyError):
        try:
            return date.fromisoformat(text.strip())
        except ValueError:
            return None


def _number(text: str | None) -> float | None:
    try:
        value = float(text) if text else None
    except ValueError:
        return None
    return value if value is not None and math.isfinite(value) else None


def _cik(text: str | None) -> int | None:
    try:
        return int(text) if text else None
    except ValueError:
        return None


def filings_from_quarter(
    sub: pa.Table, owners: pa.Table, trans: pa.Table, *, issuer_ciks: set[int]
) -> list[Filing]:
    """Event filings of one quarter under the module's qualifying rules, in accession order."""
    wanted: dict[str, tuple[int, date | None]] = {}
    for row in sub.select(
        ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"]
    ).to_pylist():
        cik = _cik(row["ISSUERCIK"])
        if row["DOCUMENT_TYPE"] != "4" or cik not in issuer_ciks:
            continue
        wanted[row["ACCESSION_NUMBER"]] = (cik, _day(row["FILING_DATE"]))
    qualifying: dict[str, set[int]] = defaultdict(set)
    everyone: dict[str, set[int]] = defaultdict(set)
    for row in owners.select(
        ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"]
    ).to_pylist():
        acc = row["ACCESSION_NUMBER"]
        cik = _cik(row["RPTOWNERCIK"])
        if acc not in wanted or cik is None:
            continue
        everyone[acc].add(cik)
        relation = (row["RPTOWNER_RELATIONSHIP"] or "").lower()
        if "officer" in relation or "director" in relation:
            qualifying[acc].add(cik)
    value: dict[str, float] = defaultdict(float)
    bought: set[str] = set()
    sold: set[str] = set()
    lines: dict[str, list[tuple[str, str, bool]]] = defaultdict(list)
    columns = [
        "ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_ACQUIRED_DISP_CD",
        "TRANS_SHARES", "TRANS_PRICEPERSHARE",
    ]  # fmt: skip
    for row in trans.select(columns).to_pylist():
        acc = row["ACCESSION_NUMBER"]
        if acc not in wanted or not qualifying.get(acc):
            continue
        code, direction = row["TRANS_CODE"], row["TRANS_ACQUIRED_DISP_CD"]
        trade_day = _day(row["TRANS_DATE"])
        if code == "S" and direction == "D":
            sold.add(acc)
        qualifies = False
        if code == "P" and direction == "A":
            shares, price = _number(row["TRANS_SHARES"]), _number(row["TRANS_PRICEPERSHARE"])
            filed = wanted[acc][1]
            qualifies = (
                shares is not None
                and price is not None
                and shares > 0
                and price > 0
                and trade_day is not None
                and filed is not None
                and (filed - trade_day).days <= MAX_STALENESS_DAYS
            )
            if qualifies:
                value[acc] += shares * price
                bought.add(acc)
        if code in ("P", "S"):
            lines[acc].append((code, trade_day.isoformat() if trade_day else "", qualifies))
    result = []
    for acc in sorted(wanted):
        if not qualifying.get(acc):
            continue
        cik, filed = wanted[acc]
        owner_ciks = tuple(sorted(qualifying[acc]))
        result.append(
            Filing(
                accession=acc,
                issuer_cik=cik,
                filing_date=filed.isoformat() if filed else "",
                document_type="4",
                owners=owner_ciks,
                all_owners=tuple(sorted(everyone[acc])),
                purchase_value=value.get(acc, 0.0),
                has_purchase=acc in bought,
                has_sale=acc in sold,
                trans_months=tuple(
                    (owner, code, day, ok) for owner in owner_ciks for code, day, ok in lines[acc]
                ),
            )
        )
    return result


EVENT_SCHEMA = pa.schema(
    [
        ("accession", pa.string()),
        ("issuer_cik", pa.int64()),
        ("filing_date", pa.string()),
        ("document_type", pa.string()),
        ("owners", pa.list_(pa.int64())),
        ("all_owners", pa.list_(pa.int64())),
        ("purchase_value", pa.float64()),
        ("has_purchase", pa.bool_()),
        ("has_sale", pa.bool_()),
    ]
)
TRADE_SCHEMA = pa.schema(
    [
        ("accession", pa.string()),
        ("issuer_cik", pa.int64()),
        ("owner_cik", pa.int64()),
        ("code", pa.string()),
        ("trans_date", pa.string()),
        ("filing_date", pa.string()),
        ("qualifying", pa.bool_()),
    ]
)


def build_events(root: Path, issuer_ciks: set[int]) -> pa.Table:
    """Parse every `root/raw/*_form345.zip`; write `events.parquet` and `trades.parquet`.

    One event row per qualifying filing (see module docstring); `trades.parquet` has one
    row per P/S line and qualifying owner. Returns the events table, sorted by
    filing date and accession.
    """
    root = Path(root)
    filings: list[Filing] = []
    for path in sorted((root / "raw").glob("*_form345.zip")):
        filings += filings_from_quarter(*read_quarter(path), issuer_ciks=issuer_ciks)
    filings.sort(key=lambda f: (f.filing_date, f.accession))
    events = pa.Table.from_pylist(
        [
            {
                "accession": f.accession,
                "issuer_cik": f.issuer_cik,
                "filing_date": f.filing_date,
                "document_type": f.document_type,
                "owners": list(f.owners),
                "all_owners": list(f.all_owners),
                "purchase_value": f.purchase_value,
                "has_purchase": f.has_purchase,
                "has_sale": f.has_sale,
            }
            for f in filings
        ],
        schema=EVENT_SCHEMA,
    )
    trades = pa.Table.from_pylist(
        [
            {
                "accession": f.accession,
                "issuer_cik": f.issuer_cik,
                "owner_cik": owner,
                "code": code,
                "trans_date": day,
                "filing_date": f.filing_date,
                "qualifying": ok,
            }
            for f in filings
            for owner, code, day, ok in f.trans_months
        ],
        schema=TRADE_SCHEMA,
    )
    pq.write_table(events, root / "events.parquet")
    pq.write_table(trades, root / "trades.parquet")
    return events
