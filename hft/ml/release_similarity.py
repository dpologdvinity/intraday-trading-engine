"""Earnings press-release similarity ("lazy prices") rules of idea-sprint family E.

Pre-registration: docs/specs/2026-12-31-idea-sprint-2-preregistration.md, "Family E". The
rule follows Cohen-Malloy-Nguyen: a release that changed little from the name's previous
release is a good sign.

* Candidates: every Item 2.02 8-K of the universe accepted in `[CANDIDATE_START, until]`
  (acceptance order, unique accessions, first `DOC_CAP`); the primary document of each is
  fetched into `data/earnings/docs-2-02/` as `<accession>.txt.gz`.
* Text: HTML tags and entities removed, lower-cased, alphabetic tokens of 3+ characters
  (every digit, hence every number, splits or ends a token and is dropped).
* Score: cosine similarity of raw term-frequency vectors between a release and the same
  name's previous release in acceptance order. A first release, a release whose own or
  previous document is missing or has no tokens, has no score (counted, never imputed).
* Picks: a scored release is a pick at day 1 (entry = open of the session after day 0, the
  earnings-test timing) when its similarity is in the top `pct` of the scored releases of
  the trailing window: scored releases accepted strictly before its own acceptance whose
  day 0 is at most `WINDOW_SESSIONS` sessions before its own day 0. A window with fewer
  than `MIN_WINDOW` releases makes no pick (only the first weeks of 2016). Controls: every
  scored release, and the bottom 25% (the "changers").

Only filing metadata and document text are read, never prices.
"""

import bisect
import gzip
import re
import urllib.error
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np

from .earnings import EdgarError
from .earnings_broad import Sessions, _count, _mark, day0_index
from .sprint_events import Filing, doc_path, doc_url, has_item, strip_markup

DOC_CAP = 14_000
CANDIDATE_START = "2015-06-01"
WINDOW_SESSIONS = 63
MIN_WINDOW = 20
ITEM_CODE = "2.02"
MISSING_CODES = (403, 404)
_ENTITY = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")
_WORD = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class Scored:
    """A release that has a similarity to the same name's previous release."""

    symbol: str
    accession: str
    acceptance_ns: int
    similarity: float


def tokens(raw: str) -> list[str]:
    """Alphabetic tokens of 3+ characters of `raw` after removing tags and entities.

    >>> tokens("<p>Revenue &amp; 2024 up 5%</p>")
    ['revenue']
    """
    text = _ENTITY.sub(" ", strip_markup(raw)).lower()
    return [w for w in _WORD.findall(text) if len(w) >= 3]


def term_frequency(raw: str) -> Counter:
    """Raw term-frequency vector of a document."""
    return Counter(tokens(raw))


def cosine(a: Counter, b: Counter) -> float:
    """Cosine similarity of two term-frequency vectors; NaN when either is empty."""
    na = sqrt(sum(v * v for v in a.values()))
    nb = sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(v * large.get(k, 0) for k, v in small.items())
    return dot / (na * nb)


def release_candidates(
    filings: Iterable[Filing],
    *,
    until_ns: int,
    start_ns: int,
    cap: int = DOC_CAP,
) -> tuple[list[Filing], int]:
    """First `cap` unique-accession Item 2.02 8-Ks accepted in `[start_ns, until_ns]` that name
    a primary document (acceptance order), and how many qualified in all."""
    seen: set[str] = set()
    rows = []
    for f in sorted(filings, key=lambda r: (r.acceptance_ns, r.accession, r.symbol)):
        if f.form != "8-K" or not has_item(f, (ITEM_CODE,)) or not f.primary_document:
            continue
        if not start_ns <= f.acceptance_ns <= until_ns or f.accession in seen:
            continue
        seen.add(f.accession)
        rows.append(f)
    return rows[:cap], len(rows)


def releases(filings: Iterable[Filing], covered: set[str]) -> list[Filing]:
    """Item 2.02 8-K rows (one per symbol and accession) whose accession is in `covered`
    (the capped candidates), ordered by acceptance."""
    seen: set[tuple[str, str]] = set()
    rows = []
    for f in sorted(filings, key=lambda r: (r.acceptance_ns, r.accession, r.symbol)):
        key = (f.symbol, f.accession)
        if f.form != "8-K" or not has_item(f, (ITEM_CODE,)) or f.accession not in covered:
            continue
        if key in seen:
            continue
        seen.add(key)
        rows.append(f)
    return rows


def is_missing_error(error: EdgarError) -> bool:
    """True only for an HTTP 404/403 answer (the document does not exist or is not public).

    Any other failure (429/5xx after retries, network errors) is transient and must not be
    recorded as a missing document (issue #69).
    """
    cause = error.__cause__
    return isinstance(cause, urllib.error.HTTPError) and cause.code in MISSING_CODES


def read_text(docs_dir: Path, accession: str) -> str | None:
    """Cached document text, or None when absent or marked `.missing`."""
    path = doc_path(docs_dir, accession)
    if not path.exists():
        return None
    return gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace")


def fetch_one(client, docs_dir: Path, filing: Filing) -> str:
    """Fetch and cache one document: 'cached', 'fetched' or 'missing'.

    A `.missing` marker is written only for HTTP 404/403; every other error propagates so a
    re-run retries the document.
    """
    path = doc_path(docs_dir, filing.accession)
    marker = path.with_suffix(".missing")
    if path.exists() or marker.exists():
        return "cached"
    try:
        text = client.get_text(doc_url(filing))
    except EdgarError as error:
        if not is_missing_error(error):
            raise
        marker.write_text(str(error)[:200])
        return "missing"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(gzip.compress(text.encode("utf-8")))
    tmp.replace(path)
    return "fetched"


def score_releases(
    rows: list[Filing], docs_dir: Path, counters: dict | None = None, *, reader=read_text
) -> list[Scored]:
    """Similarity of each release to its name's previous release (acceptance order).

    `rows` must be ordered by acceptance. Unscored releases are counted: `first_release`,
    `missing_doc`, `empty_doc` (own or previous document), never imputed.
    """
    previous: dict[str, Counter | None] = {}
    out: list[Scored] = []
    for f in rows:
        text = reader(docs_dir, f.accession)
        vector = term_frequency(text) if text is not None else None
        if text is None:
            _count(counters, "missing_doc")
        elif not vector:
            _count(counters, "empty_doc")
            vector = None
        if f.symbol not in previous:
            _count(counters, "first_release")
        else:
            prior = previous[f.symbol]
            if vector is not None and prior is not None:
                out.append(Scored(f.symbol, f.accession, f.acceptance_ns, cosine(vector, prior)))
            else:
                _count(counters, "unpaired_missing_or_empty")
        previous[f.symbol] = vector
    return out


def trailing_selection(
    scored: list[Scored],
    sessions: Sessions,
    *,
    pct: float,
    side: str = "top",
    counters: dict | None = None,
) -> list[Scored]:
    """Scored releases in the top (or bottom) `pct` of the trailing window.

    Window = scored releases accepted strictly before the release whose day 0 is at most
    `WINDOW_SESSIONS` before its own. Top: similarity >= the (1 - pct) quantile of the
    window; bottom: <= the `pct` quantile. Only earlier releases enter the window.
    """
    ordered = sorted(scored, key=lambda s: (s.acceptance_ns, s.accession, s.symbol))
    acceptance = [s.acceptance_ns for s in ordered]
    day0 = [day0_index(s.acceptance_ns, sessions) for s in ordered]
    sims = np.array([s.similarity for s in ordered], float)
    out = []
    for i, s in enumerate(ordered):
        if day0[i] is None:
            _count(counters, "no_day0")
            continue
        end = bisect.bisect_left(acceptance, s.acceptance_ns)  # strictly earlier releases
        floor = day0[i] - WINDOW_SESSIONS
        start = end
        while start > 0 and day0[start - 1] is not None and day0[start - 1] >= floor:
            start -= 1
        window = sims[start:end]
        if window.size < MIN_WINDOW:
            _count(counters, "thin_window")
            continue
        if side == "top":
            keep = s.similarity >= np.quantile(window, 1.0 - pct)
        else:
            keep = s.similarity <= np.quantile(window, pct)
        if keep:
            out.append(s)
    return out


def day1_matrix(selected: Iterable[Scored], bars, sessions: Sessions, counters: dict | None = None):
    """(D, S) bool at day 0 + 1 of each release (the earnings-test timing).

    Releases accepted before the first session are dropped and counted (`before_window`).
    """
    col = {s: i for i, s in enumerate(bars.symbols)}
    picks = np.zeros((len(bars.dates), len(bars.symbols)), bool)
    for s in selected:
        if s.symbol not in col:
            _count(counters, "skipped_symbols")
            continue
        if s.acceptance_ns < int(sessions.open_ns[0]):
            _count(counters, "before_window")
            continue
        d0 = day0_index(s.acceptance_ns, sessions)
        if d0 is None:
            _count(counters, "no_day0")
            continue
        _mark(picks, d0, col[s.symbol])
    return picks
