"""SEC Financial Statement Data Sets (FSDS): download, 10-K extraction and fiscal tables.

Data acquisition and parsing only; nothing here reads prices or computes returns. Implements
the fundamentals side of docs/specs/2026-12-31-accruals-extended-panel-preregistration.md
(family J): annual 10-K facts for every XBRL filer, including filers that later delisted,
in the same `hft.ml.fundamentals.FiscalYear` shape as the companyfacts extraction, so the
existing accruals code runs unchanged.

Source: quarterly zips `financial-statement-data-sets/<yyyy>q<n>.zip` on www.sec.gov, each
with tab-separated `sub.txt` (one row per submission), `num.txt` (one row per numeric fact),
`tag.txt` and `pre.txt` (the last two are not used). Field meanings follow the FSDS readme
shipped in every zip:

* `sub.txt`: `adsh` (accession), `cik`, `name` (registrant name as of the filing), `former`
  (most recent former name), `changed`, `form`, `period`, `fy`, `fp`, `filed` (yyyymmdd),
  `accepted` (yyyy-mm-dd hh:mm:ss.s), `prevrpt`, ...
* `num.txt`: `adsh`, `tag`, `version` (`us-gaap/<year>` for a standard tag, else the
  accession that defined a custom tag), `ddate` (period end, ROUNDED TO THE NEAREST MONTH
  END), `qtrs` (duration in quarters, 0 for an instant), `uom`, `segments` (axis/member
  tags; empty for the undimensioned total), `coreg` (empty for the consolidated entity),
  `value`, `footnote`.

Extraction rules (plan docs/plans/2026-12-31-accruals-extended-panel.md, Task 1):

* submissions: `form == "10-K"` exactly (no 10-K/A, 10-KT);
* facts: tag in the aliases of `hft.ml.fundamentals.CONCEPTS` (all six concepts), standard
  us-gaap version, `uom == "USD"`, empty `coreg` and `segments`, `qtrs == 4` for flows and
  `qtrs == 0` for the assets instant;
* fiscal tables: the facts become `AnnualFact`s keyed on `ddate` and go through
  `hft.ml.fundamentals.fiscal_table` (representative filing = earliest 10-K per fiscal year
  by filed then accession, per-filing alias resolution, 10-day merge of 52/53-week ends).

`num.txt` is streamed in blocks (`pyarrow.csv.open_csv`), so memory stays bounded.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import BinaryIO

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .fundamentals import CONCEPTS, FLOW, INSTANT, AnnualFact, FiscalYear, fiscal_table
from .wave2 import write_json_atomic

HOST = "www.sec.gov"
BASE_URL = f"https://{HOST}/files/dera/data/financial-statement-data-sets"
FIRST_QUARTER = "2009q1"
LAST_QUARTER = "2022q4"
MIN_INTERVAL = 1.0  # seconds between requests (the SEC allows 10/s; this is far below)
ATTEMPTS = 5
BACKOFF_FIRST = 5.0
BACKOFF_MAX = 60.0
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
CHUNK = 1 << 20
BLOCK_SIZE = 32 << 20  # bytes per streamed CSV block of num.txt
FORM = "10-K"
SINCE = date(2007, 1, 1)  # period ends before this are dropped (none can feed 2010 decisions)

SUB_COLUMNS = (
    "adsh",
    "cik",
    "name",
    "former",
    "changed",
    "sic",
    "fye",
    "form",
    "period",
    "fy",
    "fp",
    "filed",
    "accepted",
    "afs",
    "prevrpt",
)
NUM_COLUMNS = ("adsh", "tag", "version", "ddate", "qtrs", "uom", "segments", "coreg", "value")
# tag -> (canonical concept, alias rank) for every alias of every concept.
TAGS: dict[str, tuple[str, int]] = {
    alias: (concept, rank)
    for concept, aliases in CONCEPTS.items()
    for rank, alias in enumerate(aliases)
}

Transport = Callable[[str, dict[str, str], BinaryIO], dict[str, str]]


class FsdsError(RuntimeError):
    """A failed FSDS request or an unusable zip (`status` 0 for connection errors)."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


# quarters and download --------------------------------------------------------------------


def quarter_names(first: str = FIRST_QUARTER, last: str = LAST_QUARTER) -> list[str]:
    """`yyyyqN` names from `first` to `last` inclusive (`2009q1` .. `2022q4`)."""

    def parse(text: str) -> tuple[int, int]:
        year, quarter = text.lower().split("q")
        if not 1 <= int(quarter) <= 4:
            raise ValueError(f"bad quarter {text!r}")
        return int(year), int(quarter)

    y, q = parse(first)
    end = parse(last)
    if (y, q) > end:
        raise ValueError(f"{first} is after {last}")
    out = []
    while (y, q) <= end:
        out.append(f"{y}q{q}")
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    return out


def quarter_url(quarter: str) -> str:
    """Download URL of one quarterly zip."""
    return f"{BASE_URL}/{quarter}.zip"


def _transport(url: str, headers: dict[str, str], sink: BinaryIO) -> dict[str, str]:
    """GET `url` into `sink` in chunks; returns selected response headers."""
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        sink.writelines(iter(lambda: response.read(CHUNK), b""))
        return {"last_modified": response.headers.get("Last-Modified", "")}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_manifest(raw_dir: Path) -> dict:
    """The download manifest (`{"quarters": {...}}`), or an empty one."""
    path = Path(raw_dir) / "manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"quarters": {}, "failed": {}}


def download_quarters(
    quarters: Iterable[str],
    raw_dir: Path,
    user_agent: str,
    *,
    interval: float = MIN_INTERVAL,
    transport: Transport | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = lambda message: None,
) -> dict:
    """Fetch each quarterly zip into `raw_dir/<q>.zip` and return the manifest.

    The User-Agent is required (SEC fair-access policy) and is only ever placed in a request
    header, never in a message or file. Requests are spaced at least `interval` seconds
    apart; 429/5xx and connection errors are retried with doubling back-off. A zip whose
    manifest sha256 matches the file on disk is skipped without a request. Each file is
    written to a temp name, checked as a zip and then renamed; the manifest is rewritten
    after every quarter, so an interrupted run resumes.
    """
    if not user_agent or not user_agent.strip():
        raise FsdsError("a descriptive User-Agent is required (set SEC_EDGAR_USER_AGENT)")
    get = transport or _transport
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(raw_dir)
    headers = {"User-Agent": user_agent, "Accept-Encoding": "identity"}
    last = -1e9
    for quarter in quarters:
        url = quarter_url(quarter)
        if urllib.parse.urlsplit(url).netloc != HOST:  # pragma: no cover - constant URL
            raise FsdsError("refusing a request outside www.sec.gov")
        path = raw_dir / f"{quarter}.zip"
        entry = manifest["quarters"].get(quarter)
        if entry and path.exists() and _sha256(path) == entry["sha256"]:
            continue
        temp = path.with_name(f".{path.name}.tmp")
        meta: dict[str, str] = {}  # response headers of the successful attempt
        for attempt in range(ATTEMPTS):
            wait = last + interval - clock()
            if wait > 0:
                sleep(wait)
            last = clock()
            final = attempt == ATTEMPTS - 1
            try:
                with temp.open("wb") as sink:
                    meta = get(url, headers, sink)
                break
            except urllib.error.HTTPError as error:
                if error.code not in RETRY_STATUS or final:
                    temp.unlink(missing_ok=True)
                    manifest["failed"][quarter] = {"status": error.code, "at": _now()}
                    _flush(raw_dir, manifest)
                    raise FsdsError(
                        f"SEC answered {error.code} for {quarter}", error.code
                    ) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if final:
                    temp.unlink(missing_ok=True)
                    manifest["failed"][quarter] = {"status": 0, "at": _now()}
                    _flush(raw_dir, manifest)
                    raise FsdsError(
                        f"network error for {quarter}: {type(error).__name__}"
                    ) from None
            sleep(min(BACKOFF_FIRST * 2**attempt, BACKOFF_MAX))
        if not zipfile.is_zipfile(temp):
            temp.unlink(missing_ok=True)
            raise FsdsError(f"{quarter}: the response is not a zip file")
        temp.replace(path)
        manifest["quarters"][quarter] = {
            "url": url,
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
            "last_modified": meta.get("last_modified", ""),
            "fetched_at": _now(),
        }
        manifest["failed"].pop(quarter, None)
        _flush(raw_dir, manifest)
        log(f"{quarter}: {path.stat().st_size} bytes")
    return manifest


def _flush(raw_dir: Path, manifest: dict) -> None:
    manifest["updated_at"] = _now()
    write_json_atomic(Path(raw_dir) / "manifest.json", manifest, indent=1, sort_keys=True)


# parsing ------------------------------------------------------------------------------------


def _options(columns: Iterable[str], numeric: dict[str, pa.DataType] | None = None):
    """CSV read/parse/convert options for a tab-separated FSDS table (quoting off)."""
    numeric = numeric or {}
    names = list(columns)
    types = {c: numeric.get(c, pa.string()) for c in names}
    return (
        pacsv.ReadOptions(block_size=BLOCK_SIZE),
        pacsv.ParseOptions(delimiter="\t", quote_char=False, newlines_in_values=False),
        pacsv.ConvertOptions(
            include_columns=names,
            include_missing_columns=True,
            column_types=types,
            strings_can_be_null=True,
        ),
    )


def _member(archive: zipfile.ZipFile, name: str) -> str:
    for candidate in archive.namelist():
        if candidate.rsplit("/", 1)[-1] == name:
            return candidate
    raise FsdsError(f"{archive.filename}: no {name}")


def read_sub(zip_path: Path, quarter: str, *, form: str = FORM) -> pa.Table:
    """`sub.txt` rows with `form` exactly `form`, `SUB_COLUMNS` plus the quarter name.

    `cik` is int64; the rest are strings (nulls for empty fields)."""
    read, parse, convert = _options(SUB_COLUMNS, {"cik": pa.int64()})
    with zipfile.ZipFile(zip_path) as archive, archive.open(_member(archive, "sub.txt")) as fh:
        table = pacsv.read_csv(fh, read_options=read, parse_options=parse, convert_options=convert)
    table = table.filter(pc.equal(table["form"], form))
    table = table.select(list(SUB_COLUMNS))
    return table.append_column("quarter", pa.array([quarter] * table.num_rows, pa.string()))


class QuotedSegmentRows:
    """`invalid_row_handler` for `num.txt`: skip the rows whose quoted `segments` value holds
    tab characters (the parser runs with quoting off, so such a row has too many columns).

    They are dimensioned facts (a non-empty `segments`), which the extraction excludes
    anyway; they are counted in `skipped`. Any other malformed row raises."""

    def __init__(self) -> None:
        self.skipped = 0

    def __call__(self, row) -> str:
        fields = (row.text or "").split("\t")
        if len(fields) > 7 and fields[6].startswith('"'):
            self.skipped += 1
            return "skip"
        return "error"


def _num_blocks(
    zip_path: Path, block_size: int = BLOCK_SIZE, handler: QuotedSegmentRows | None = None
) -> Iterator[pa.RecordBatch]:
    """Stream `num.txt` as record batches of `NUM_COLUMNS` (qtrs int64, value float64)."""
    _, parse, convert = _options(NUM_COLUMNS, {"qtrs": pa.int64(), "value": pa.float64()})
    read = pacsv.ReadOptions(block_size=block_size)
    parse = pacsv.ParseOptions(
        delimiter="\t",
        quote_char=False,
        newlines_in_values=False,
        invalid_row_handler=handler or QuotedSegmentRows(),
    )
    with zipfile.ZipFile(zip_path) as archive, archive.open(_member(archive, "num.txt")) as fh:
        reader = pacsv.open_csv(
            io.BufferedReader(fh, CHUNK),  # a buffered stream over the deflated member
            read_options=read,
            parse_options=parse,
            convert_options=convert,
        )
        yield from reader


def _blank(column: pa.ChunkedArray | pa.Array) -> pa.Array:
    """True where a string column is null or empty (`pc.or_` would propagate the null)."""
    return pc.fill_null(pc.equal(column, ""), True)


def select_num(batch: pa.RecordBatch | pa.Table, adsh: pa.Array) -> pa.Table:
    """Rows of a `num.txt` batch kept by the extraction rules (see the module docstring).

    `adsh` holds the accessions of the kept 10-K submissions."""
    table = pa.Table.from_batches([batch]) if isinstance(batch, pa.RecordBatch) else batch
    flow_tags = pa.array(sorted(t for t, (c, _) in TAGS.items() if c in FLOW))
    instant_tags = pa.array(sorted(t for t, (c, _) in TAGS.items() if c in INSTANT))
    tag, qtrs = table["tag"], table["qtrs"]
    keep = pc.and_(
        pc.or_(
            pc.and_(pc.is_in(tag, value_set=flow_tags), pc.equal(qtrs, 4)),
            pc.and_(pc.is_in(tag, value_set=instant_tags), pc.equal(qtrs, 0)),
        ),
        pc.is_in(table["adsh"], value_set=adsh),
    )
    keep = pc.and_(keep, pc.starts_with(table["version"], "us-gaap/"))
    keep = pc.and_(keep, pc.equal(table["uom"], "USD"))
    keep = pc.and_(keep, _blank(table["coreg"]))
    keep = pc.and_(keep, _blank(table["segments"]))
    keep = pc.and_(keep, pc.is_valid(table["value"]))
    keep = pc.fill_null(keep, False)
    out = table.filter(keep)
    return out.select(["adsh", "tag", "version", "ddate", "qtrs", "uom", "value"])


def read_num(
    zip_path: Path, adsh: pa.Array, *, block_size: int = BLOCK_SIZE
) -> tuple[pa.Table, int]:
    """`(kept rows, skipped rows)` of one zip's `num.txt`, streamed block by block; the
    skipped rows are the quoted-segments rows of `QuotedSegmentRows`."""
    handler = QuotedSegmentRows()
    parts = [select_num(batch, adsh) for batch in _num_blocks(zip_path, block_size, handler)]
    if not parts:
        empty = {c: pa.array([], pa.string()) for c in ("adsh", "tag", "version", "ddate")}
        empty |= {"qtrs": pa.array([], pa.int64()), "uom": pa.array([], pa.string())}
        return pa.table(empty | {"value": pa.array([], pa.float64())}), handler.skipped
    return pa.concat_tables(parts), handler.skipped


def extract(
    raw_dir: Path,
    out_dir: Path,
    quarters: Iterable[str],
    *,
    block_size: int = BLOCK_SIZE,
    log: Callable[[str], None] = lambda message: None,
) -> dict:
    """Write `out_dir/sub.parquet` (10-K submissions) and `out_dir/num-selected.parquet`
    (kept facts, with the quarter) from the zips in `raw_dir`; return the counts, also
    written to `out_dir/extract.json` with the sha256 of both outputs and of each zip."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subs, nums, counts = [], [], {}
    for quarter in quarters:
        path = raw_dir / f"{quarter}.zip"
        if not path.exists():
            raise FsdsError(f"{path} is missing; run the download first")
        sub = read_sub(path, quarter)
        num, skipped = read_num(path, sub["adsh"].combine_chunks(), block_size=block_size)
        num = num.append_column("quarter", pa.array([quarter] * num.num_rows, pa.string()))
        subs.append(sub)
        nums.append(num)
        counts[quarter] = {"sub_10k": sub.num_rows, "num_kept": num.num_rows}
        if skipped:
            counts[quarter]["num_skipped_quoted_segments"] = skipped
        log(f"{quarter}: {sub.num_rows} 10-K submissions, {num.num_rows} facts kept")
    sub_all = pa.concat_tables(subs) if subs else None
    num_all = pa.concat_tables(nums) if nums else None
    result = {"quarters": counts, "extracted_at": _now()}
    for name, table in (("sub.parquet", sub_all), ("num-selected.parquet", num_all)):
        if table is None:
            continue
        temp = out_dir / f".{name}.tmp"
        pq.write_table(table, temp)
        temp.replace(out_dir / name)
        result[name] = {"rows": table.num_rows, "sha256": _sha256(out_dir / name)}
    manifest = load_manifest(raw_dir)
    result["zips"] = {q: manifest["quarters"].get(q, {}).get("sha256") for q in counts}
    write_json_atomic(out_dir / "extract.json", result, indent=1, sort_keys=True)
    return result


# facts and fiscal tables --------------------------------------------------------------------


def _iso(yyyymmdd: str) -> str:
    """`20190930` -> `2019-09-30`."""
    text = str(yyyymmdd).strip()
    return f"{text[:4]}-{text[4:6]}-{text[6:8]}"


def annual_facts_by_cik(
    sub: pa.Table, num: pa.Table, *, since: date = SINCE
) -> dict[int, list[AnnualFact]]:
    """`AnnualFact`s per CIK from the extracted tables (10-K facts of the kept tags).

    The fact's `filed` and accession come from its submission; `end` is the (month-end
    rounded) `ddate`; `rank` is the alias position in `CONCEPTS`. Facts with a period end
    before `since` or of a submission missing from `sub` are dropped."""
    info = {
        a: (int(c), _iso(f))
        for a, c, f in zip(
            sub["adsh"].to_pylist(), sub["cik"].to_pylist(), sub["filed"].to_pylist(), strict=True
        )
        if a and c is not None and f
    }
    cutoff = since.isoformat()
    out: dict[int, list[AnnualFact]] = {}
    cols = [num[c].to_pylist() for c in ("adsh", "tag", "ddate", "value")]
    for adsh, tag, ddate, value in zip(*cols, strict=True):
        if adsh not in info or tag not in TAGS or not ddate or value is None:
            continue
        end = _iso(ddate)
        if end < cutoff:
            continue
        cik, filed = info[adsh]
        concept, rank = TAGS[tag]
        out.setdefault(cik, []).append(AnnualFact(concept, end, float(value), filed, adsh, rank))
    return out


def fiscal_tables(facts: dict[int, list[AnnualFact]]) -> dict[int, list[FiscalYear]]:
    """`hft.ml.fundamentals.fiscal_table` per CIK (the companyfacts rules, unchanged)."""
    return {cik: fiscal_table(rows) for cik, rows in facts.items()}


def read_extracted(out_dir: Path) -> tuple[pa.Table, pa.Table]:
    """`(sub, num)` tables written by `extract`."""
    out_dir = Path(out_dir)
    return pq.read_table(out_dir / "sub.parquet"), pq.read_table(out_dir / "num-selected.parquet")


def accepted_dates(sub: pa.Table) -> dict[str, str]:
    """Accession -> acceptance datetime text (recorded next to `filed`; not used for timing)."""
    return {
        a: (t or "")
        for a, t in zip(sub["adsh"].to_pylist(), sub["accepted"].to_pylist(), strict=True)
    }


def filer_names(sub: pa.Table) -> dict[int, list[tuple[str, str, str]]]:
    """CIK -> `(filed ISO, name, former)` of every 10-K submission, sorted by filing date."""
    out: dict[int, list[tuple[str, str, str]]] = {}
    rows = zip(
        sub["cik"].to_pylist(),
        sub["filed"].to_pylist(),
        sub["name"].to_pylist(),
        sub["former"].to_pylist(),
        strict=True,
    )
    for cik, filed, name, former in rows:
        if cik is None or not filed:
            continue
        out.setdefault(int(cik), []).append((_iso(filed), name or "", former or ""))
    for values in out.values():
        values.sort()
    return out
