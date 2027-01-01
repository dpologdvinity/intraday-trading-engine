"""Entity identity and CIK mapping for the family-J extended panel (names only, no prices).

Implements Task 3 of docs/plans/2026-12-31-accruals-extended-panel.md. Three questions per
(ticker, member year):

1. Identity: do the ticker's Tiingo bars belong to the company that was the index member?
   The member's name (SPY snapshot row 2010-2015, Wikipedia table 2016-2022) is compared
   with Tiingo's metadata name for the ticker (`same_entity`), then through the SEC
   registrant (a rename keeps the CIK: a CIK whose 10-K filing-time names match both), then
   through a committed override.
2. CIK: which SEC registrant's 10-K facts are the member's fundamentals? A ticker candidate
   (companyfacts 8-K table, SEC `company_tickers.json`) whose filing-time names match the
   member name, else the unique registrant whose 10-K filing-time name matches, else an
   override; ambiguous or absent matches are unmatched.
3. Which names failed: every failure is returned with its reason for the results doc.

`same_entity` is stricter than `hft.ml.long_history.same_company`: the latter accepts any
shared token of three or more letters, so it matches Symbol Technologies with Zebra
Technologies, Reynolds American with British American Tobacco and Tribune Media with
Nexstar Media Group (three of the family-I review's acquirer cases). Here GENERIC industry
words are removed first; the remaining distinctive tokens must agree.
"""

from __future__ import annotations

import difflib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .long_history import ANCHOR_YEARS, NON_TICKERS, _tokens, same_company
from .membership import Interval, html_tables, parse_constituents, parse_date
from .membership import _ticker as wiki_ticker

# Industry and geography words that two unrelated companies often share.
GENERIC = frozenset(
    [
        "technologies",
        "technology",
        "tech",
        "systems",
        "system",
        "solutions",
        "software",
        "semiconductor",
        "semiconductors",
        "electronics",
        "devices",
        "instruments",
        "media",
        "communications",
        "communication",
        "entertainment",
        "broadcasting",
        "networks",
        "network",
        "telecom",
        "telecommunications",
        "wireless",
        "cable",
        "energy",
        "resources",
        "petroleum",
        "oil",
        "gas",
        "power",
        "electric",
        "utilities",
        "utility",
        "pipeline",
        "partners",
        "pharmaceuticals",
        "pharmaceutical",
        "pharma",
        "therapeutics",
        "biosciences",
        "bioscience",
        "health",
        "healthcare",
        "medical",
        "labs",
        "laboratories",
        "sciences",
        "scientific",
        "financial",
        "finance",
        "bancorp",
        "bancshares",
        "bank",
        "banks",
        "banking",
        "capital",
        "trust",
        "insurance",
        "assurance",
        "investments",
        "investment",
        "securities",
        "services",
        "service",
        "american",
        "america",
        "national",
        "united",
        "general",
        "first",
        "global",
        "world",
        "worldwide",
        "north",
        "south",
        "western",
        "eastern",
        "pacific",
        "atlantic",
        "us",
        "usa",
        "industries",
        "industrial",
        "manufacturing",
        "products",
        "brands",
        "enterprises",
        "stores",
        "foods",
        "food",
        "restaurants",
        "realty",
        "properties",
        "reit",
        "motors",
        "airlines",
        "companies",
        "corp",
        "inc",
        "co",
    ]
)
MIN_SHARED = 4  # a shared distinctive token must have at least this many characters
MIN_PREFIX = 4  # the shorter squashed form of a prefix match
RATIO = 0.85  # difflib ratio of the squashed forms
# A name-only registrant match needs at least this `name_score`: below it the winners were
# wrong on the real data (Range Resources -> Ranger Gold 0.58, Phillips 66 -> Phillips-Van
# Heusen 0.59, Welltower -> Well Power 0.89), typically when the true registrant had no
# 10-K in the window (XBRL phase-in, a company listed that year).
MIN_SCORE = 0.9


def distinctive(name: str) -> list[str]:
    """`_tokens(name)` without GENERIC words (order kept)."""
    return [t for t in _tokens(name) if t not in GENERIC]


def _unglue(squashed: str) -> str:
    """A squashed form without a leading "the" glued to the name ("TheCoca-ColaCo.")."""
    return squashed[3:] if squashed.startswith("the") and len(squashed) > 6 else squashed


def _close(a: str, b: str) -> bool:
    """Squashed forms equal, one a prefix of the other, or a difflib ratio >= RATIO (a
    leading glued "the" is ignored)."""
    a, b = _unglue(a), _unglue(b)
    if not a or not b:
        return False
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    if len(short) >= MIN_PREFIX and long_.startswith(short):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= RATIO


def same_entity(a: str, b: str) -> bool:
    """Heuristic: two company names describe the same company (see the module docstring).

    Distinctive tokens (GENERIC words removed): a shared token of at least `MIN_SHARED`
    characters, or close squashed forms. When either side has no distinctive token, the
    full squashed token forms are compared with the same closeness rule.
    """
    da, db = distinctive(a), distinctive(b)
    if da and db:
        if {t for t in da if len(t) >= MIN_SHARED} & {t for t in db if len(t) >= MIN_SHARED}:
            return True
        return _close("".join(da), "".join(db))
    return _close("".join(_tokens(a)), "".join(_tokens(b)))


LEGAL = frozenset({"companies", "incorporated", "limited", "public"})  # beyond _STOP


def _score_form(name: str) -> str:
    """Squashed tokens without legal-form words (and a leading glued "the")."""
    return _unglue("".join(t for t in _tokens(name) if t not in LEGAL))


def name_score(a: str, b: str) -> float:
    """Similarity in [0, 1] of two names' squashed token forms (legal-form words removed,
    industry words kept): ranks the `same_entity` matches, so "Apple Inc." prefers Apple
    Inc. (1.0) over Apple Hospitality REIT (0.4), and "Patterson Cos." prefers Patterson
    Companies over Patterson-UTI Energy."""
    sa, sb = _score_form(a), _score_form(b)
    if not sa or not sb:
        return 0.0
    return difflib.SequenceMatcher(None, sa, sb).ratio()


def best_registrants(
    index: FilerIndex, names: Iterable[str], first_year: int, last_year: int
) -> tuple[set[int], dict[int, float]]:
    """`(winners, scores)`: the CIKs with the top score over `names` in the filing window
    (ties kept; none when the top score is below `MIN_SCORE`) and every loosely matching
    (`same_entity`) CIK's score."""
    scores: dict[int, float] = {}
    for name in names:
        for cik, score in index.scored(name, first_year, last_year).items():
            scores[cik] = max(scores.get(cik, 0.0), score)
    if not scores:
        return set(), scores
    top = max(scores.values())
    if top < MIN_SCORE:
        return set(), scores
    return {c for c, s in scores.items() if s >= top - 1e-9}, scores


# member names -------------------------------------------------------------------------------


@dataclass(frozen=True)
class MemberYear:
    """One ticker's membership in one calendar year with the member's company names."""

    ticker: str
    year: int
    names: tuple[str, ...]
    source: str  # "snapshot" (2010-2015) or "wikipedia" (2016-2022)
    weight: float = 0.0  # SPY snapshot weight in percent (0 for Wikipedia years)


def snapshot_members(
    snapshots: Mapping[int, list[tuple[str, str]]],
    weights: Mapping[int, dict[tuple[str, str], float]],
    years: Iterable[int],
    anchors: Iterable[int] = ANCHOR_YEARS,
) -> list[MemberYear]:
    """Member years from the SPY snapshots with the ACCEPTED company names of each year.

    A row is accepted exactly as in `long_history.snapshot_membership`: a real ticker whose
    company resembles (`same_company`) one of the ticker's names in the latest snapshot
    year (among `years` and `anchors`) that lists it. Successor-mapped rows (Motorola
    Mobility under GOOGL in 2011) are left out, so they never feed the CIK search."""
    years = tuple(years)
    latest: dict[str, list[str]] = {}
    for year in sorted(set(years) | set(anchors)):
        by_ticker: dict[str, list[str]] = defaultdict(list)
        for company, ticker in snapshots.get(year, []):
            by_ticker[ticker].append(company)
        latest.update(by_ticker)
    out = []
    for year in years:
        accepted: dict[str, list[str]] = defaultdict(list)
        for company, ticker in snapshots.get(year, []):
            if ticker in NON_TICKERS:
                continue
            if any(same_company(company, anchor) for anchor in latest.get(ticker, [])):
                accepted[ticker].append(company)
        for ticker in sorted(accepted):
            names = tuple(dict.fromkeys(accepted[ticker]))
            weight = sum(weights.get(year, {}).get((c, ticker), 0.0) for c in names)
            out.append(MemberYear(ticker, year, names, "snapshot", weight))
    return out


@dataclass(frozen=True)
class ChangeName:
    """One Wikipedia changes-table row with the securities' names."""

    date: str
    added: str | None
    added_name: str
    removed: str | None
    removed_name: str


def parse_change_names(history_html: str) -> list[ChangeName]:
    """Rows of the Wikipedia changes table (`id="changes"`) with the security names
    (columns after span expansion: date, added ticker, added security, removed ticker,
    removed security, reason); rows without a parseable date are skipped."""
    rows = html_tables(history_html, ["changes"]).get("changes") or []
    out = []
    for row in rows:
        if not row or all(header for _, header in row) or len(row) < 5:
            continue
        day = parse_date(row[0][0])
        if day is None:
            continue
        added, removed = wiki_ticker(row[1][0]), wiki_ticker(row[3][0])
        if added or removed:
            out.append(ChangeName(day, added, row[2][0].strip(), removed, row[4][0].strip()))
    return out


def parse_constituent_names(current_html: str) -> dict[str, str]:
    """Ticker -> Security of the current constituents table (`parse_constituents`)."""
    return {c.symbol: c.security.strip() for c in parse_constituents(current_html)}


def wikipedia_members(
    intervals: Mapping[str, Sequence[Interval]],
    changes: Sequence[ChangeName],
    current: Mapping[str, str],
    years: Iterable[int],
) -> list[MemberYear]:
    """Member years 2016-2022 from `membership.json` intervals with their names.

    An interval's names are the change rows that added the ticker on its start date or
    removed it on its end date, plus the current constituents' Security when it is open;
    when none is found, every name the tables give the ticker is used."""
    by_ticker: dict[str, set[str]] = defaultdict(set)
    added: dict[tuple[str, str], str] = {}
    removed: dict[tuple[str, str], str] = {}
    for c in changes:
        if c.added and c.added_name:
            by_ticker[c.added].add(c.added_name)
            added[(c.added, c.date)] = c.added_name
        if c.removed and c.removed_name:
            by_ticker[c.removed].add(c.removed_name)
            removed[(c.removed, c.date)] = c.removed_name
    for ticker, name in current.items():
        by_ticker[ticker].add(name)
    out = []
    for year in years:
        first, last = f"{year}-01-01", f"{year}-12-31"
        for ticker, spells in intervals.items():
            names: list[str] = []
            hit = False
            for s in spells:
                if not (s.start <= last and (s.end is None or s.end > first)):
                    continue
                hit = True
                if (ticker, s.start) in added:
                    names.append(added[(ticker, s.start)])
                if s.end is not None and (ticker, s.end) in removed:
                    names.append(removed[(ticker, s.end)])
                if s.end is None and ticker in current:
                    names.append(current[ticker])
            if not hit:
                continue
            if not names:
                names = sorted(by_ticker.get(ticker, ()))
            out.append(MemberYear(ticker, year, tuple(dict.fromkeys(names)), "wikipedia"))
    return out


# SEC registrants --------------------------------------------------------------------------


class FilerIndex:
    """10-K filing-time names per CIK (`hft.ml.fsds.filer_names`) with a token index."""

    def __init__(self, names: Mapping[int, Sequence[tuple[str, str, str]]]):
        self.names = {int(c): list(v) for c, v in names.items()}
        self._by_key: dict[str, set[int]] = defaultdict(set)
        for cik, rows in self.names.items():
            for _, name, former in rows:
                for text in (name, former):
                    for key in self._keys(text):
                        self._by_key[key].add(cik)

    @staticmethod
    def _keys(name: str) -> set[str]:
        """Lookup keys: distinctive tokens, the squashed prefix and the full-form prefix."""
        if not name:
            return set()
        tokens = distinctive(name)
        keys = {f"t:{t}" for t in tokens if len(t) >= MIN_SHARED}
        squashed = "".join(tokens)
        if squashed:
            keys.add(f"p:{squashed[:MIN_PREFIX]}")
        full = "".join(_tokens(name))
        if full:
            keys.add(f"f:{full[:MIN_PREFIX]}")
            keys.add(f"f:{_unglue(full)[:MIN_PREFIX]}")
        return keys

    def candidates(self, name: str) -> set[int]:
        """CIKs sharing a lookup key with `name` (a superset of the `same_entity` matches)."""
        out: set[int] = set()
        for key in self._keys(name):
            out |= self._by_key.get(key, set())
        return out

    def matches(self, name: str, first_year: int, last_year: int) -> set[int]:
        """CIKs with a 10-K filed in `first_year..last_year` whose filing-time name or former
        name is `same_entity` with `name`."""
        out = set()
        for cik in self.candidates(name):
            for filed, filer, former in self.names[cik]:
                if not first_year <= int(filed[:4]) <= last_year:
                    continue
                if same_entity(name, filer) or (former and same_entity(name, former)):
                    out.add(cik)
                    break
        return out

    def scored(self, name: str, first_year: int, last_year: int) -> dict[int, float]:
        """CIK -> best `name_score` of its `same_entity` filing-time (or former) names on
        10-Ks filed in `first_year..last_year`; CIKs without such a name are absent."""
        out: dict[int, float] = {}
        for cik in self.candidates(name):
            best = 0.0
            for filed, filer, former in self.names[cik]:
                if not first_year <= int(filed[:4]) <= last_year:
                    continue
                for text in (filer, former):
                    if text and same_entity(name, text):
                        best = max(best, name_score(name, text))
            if best > 0:
                out[cik] = best
        return out

    def best_score(
        self,
        cik: int,
        names: Iterable[str],
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> float:
        """Best `name_score` between `names` and the `same_entity` filing-time (or former)
        names of `cik`, on filings in `first_year..last_year` (every filing when None)."""
        names = list(names)
        best = 0.0
        for filed, filer, former in self.names.get(int(cik), ()):
            year = int(filed[:4])
            bounded = first_year is not None and last_year is not None
            if bounded and not first_year <= year <= last_year:
                continue
            for text in (filer, former):
                if not text:
                    continue
                for name in names:
                    if same_entity(name, text):
                        best = max(best, name_score(name, text))
        return best

    def names_match(self, cik: int, name: str) -> bool:
        """True when any filing-time name (or former name) of `cik` matches `name`."""
        return any(
            same_entity(name, filer) or (former and same_entity(name, former))
            for _, filer, former in self.names.get(int(cik), ())
        )

    def filed_years(self, cik: int) -> set[int]:
        """Calendar years with a 10-K filing of `cik`."""
        return {int(filed[:4]) for filed, _, _ in self.names.get(int(cik), ())}


# overrides --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Overrides:
    """Committed manual decisions (`configs/accruals-ext-overrides.json`), names only.

    `identity[(ticker, year)]` and `cik[(ticker, year)]` carry the reason; `cik` also the
    registrant. `exclude[(ticker, year)]` forces an identity failure.
    """

    identity: dict[tuple[str, int], str] = field(default_factory=dict)
    cik: dict[tuple[str, int], tuple[int, str]] = field(default_factory=dict)
    exclude: dict[tuple[str, int], str] = field(default_factory=dict)


def _years(entry: dict) -> range:
    first, last = entry["years"]
    return range(int(first), int(last) + 1)


def load_overrides(path: Path | None) -> Overrides:
    """Parse the override file (missing file: no overrides). Every entry needs a reason."""
    if path is None or not Path(path).exists():
        return Overrides()
    raw = json.loads(Path(path).read_text())
    out = Overrides()
    for kind in ("identity", "cik", "exclude"):
        for entry in raw.get(kind, []):
            if not entry.get("reason"):
                raise ValueError(f"override without a reason: {entry}")
            for year in _years(entry):
                key = (entry["ticker"].upper(), year)
                if kind == "cik":
                    out.cik[key] = (int(entry["cik"]), entry["reason"])
                else:
                    getattr(out, kind)[key] = entry["reason"]
    return out


# decisions ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """Identity and CIK decision for one member year."""

    ticker: str
    year: int
    identity: bool
    identity_reason: str
    cik: int | None
    cik_reason: str


def check_identity(
    member: MemberYear, tiingo_name: str | None, index: FilerIndex, overrides: Overrides
) -> tuple[bool, str]:
    """`(ok, reason)`: do the ticker's Tiingo bars belong to `member` (see the module)?

    Snapshot years (Amendment 1 of the pre-registration): a name match is overruled when the
    two names resolve to different SEC registrants (`different_registrants`), and the
    registrant route needs a `name_score` of at least `MIN_SCORE` for the Tiingo name."""
    key = (member.ticker, member.year)
    if key in overrides.exclude:
        return False, f"override exclude: {overrides.exclude[key]}"
    if key in overrides.identity:
        return True, f"override: {overrides.identity[key]}"
    if not tiingo_name:
        return False, "no Tiingo name"
    overruled = False
    for name in member.names:
        if not same_entity(name, tiingo_name):
            continue
        if member.source == "snapshot" and different_registrants(
            index, name, tiingo_name, member.year
        ):
            overruled = True  # Family Dollar / Dollar Tree share "dollar", not a registrant
            continue
        return True, "name"
    for name in member.names:
        winners, _ = best_registrants(index, [name], member.year - 1, member.year + 1)
        for cik in sorted(winners):
            if index.best_score(cik, [tiingo_name]) >= MIN_SCORE:
                return True, f"registrant {cik}"
    return False, "names resolve to different registrants" if overruled else "names differ"


def different_registrants(index: FilerIndex, member_name: str, tiingo_name: str, year: int) -> bool:
    """True when both names resolve (`best_registrants`, score >= `MIN_SCORE`) and to no
    common registrant: the member name on 10-Ks filed in year-1..year+1, the Tiingo name
    on any filing. A loose `same_entity` match (a shared word such as "dollar" or "cooper")
    is then not evidence of one company. Unresolved names never overrule."""
    member, _ = best_registrants(index, [member_name], year - 1, year + 1)
    bars, _ = best_registrants(index, [tiingo_name], 0, 9999)
    return bool(member and bars and not member & bars)


def assign_cik(
    member: MemberYear,
    ticker_ciks: Sequence[int],
    index: FilerIndex,
    overrides: Overrides,
    tiingo_name: str | None = None,
) -> tuple[int | None, str]:
    """`(cik, reason)` of the member year's registrant, or `(None, reason)` when unmatched.

    Order: override; a ticker candidate with a matching 10-K name filed in year-1..year;
    a ticker candidate that filed a 10-K in the window and carries the name on another
    filing (a rename: CVS Caremark / CVS Health in 2014); for Wikipedia years (CURRENT
    names) a ticker candidate with a 10-K in the window (family H's mapping); the unique
    best-scoring name match (`best_registrants`); among tied winners the one with a 10-K
    filed inside the year; otherwise unmatched.

    A member year with several names (the snapshots list acquired companies under the
    acquirer's current ticker: Exxon, Pioneer and Denbury under XOM) keeps only the names
    that match `tiingo_name`, the entity behind the ticker's bars, when any does."""
    key = (member.ticker, member.year)
    if key in overrides.cik:
        cik, reason = overrides.cik[key]
        return cik, f"override: {reason}"
    names = list(member.names)
    if len(names) > 1 and tiingo_name:
        matching = [n for n in names if same_entity(n, tiingo_name)]
        names = matching or names
    window = (member.year - 1, member.year)
    winners, scores = best_registrants(index, names, *window)
    in_window = set(range(window[0], window[1] + 1))
    # Snapshot names are time-specific (Amendment 1): the "name matches" branch needs a
    # name score of at least MIN_SCORE (Cooper Industries vs Cooper Companies, Family Dollar
    # vs Dollar Tree share one word). The rename branch is unchanged; a member year whose
    # identity then fails gets no CIK in the accruals matrix (scripts/accruals_extended.py).
    strong = member.source == "snapshot"
    for cik in ticker_ciks:
        if cik in scores and (not strong or scores[cik] >= MIN_SCORE):
            return int(cik), "ticker candidate, name matches"
    for cik in ticker_ciks:
        if index.filed_years(cik) & in_window and any(index.names_match(cik, n) for n in names):
            return int(cik), "ticker candidate, name on another filing (rename)"
    if member.source == "wikipedia":
        # Wikipedia names are current names (Cencora, Revvity, "IBM"); the SIP bars are the
        # current ticker's history, so the current registrant stands, as in family H.
        for cik in ticker_ciks:
            if index.filed_years(cik) & in_window:
                return int(cik), "ticker candidate with a 10-K in the window (current name)"
    if len(winners) == 1:
        return int(next(iter(winners))), "best name match"
    if len(winners) > 1:
        inside = {c for c in winners if member.year in index.filed_years(c)}
        if len(inside) == 1:
            return int(next(iter(inside))), "best name match filing inside the year"
        return None, f"ambiguous: {sorted(winners)[:6]}"
    if scores:
        return None, f"weak name match (best {max(scores.values()):.2f} < {MIN_SCORE})"
    return None, "no registrant with a matching 10-K name"


def decide(
    members: Iterable[MemberYear],
    tiingo_names: Mapping[str, str],
    ticker_ciks: Mapping[str, Sequence[int]],
    index: FilerIndex,
    overrides: Overrides,
) -> list[Verdict]:
    """Identity and CIK verdicts for every member year."""
    out = []
    for m in members:
        ok, why = check_identity(m, tiingo_names.get(m.ticker), index, overrides)
        cik, cik_why = assign_cik(
            m, ticker_ciks.get(m.ticker, ()), index, overrides, tiingo_names.get(m.ticker)
        )
        out.append(Verdict(m.ticker, m.year, ok, why, cik, cik_why))
    return out


def ticker_ciks_from(
    companyfacts: Mapping[str, Sequence[int]], sec_tickers: Mapping[str, int]
) -> dict[str, list[int]]:
    """Ticker -> candidate CIKs: the companyfacts (8-K table) CIKs first, then SEC's."""
    out: dict[str, list[int]] = defaultdict(list)
    for ticker, ciks in companyfacts.items():
        out[ticker.upper()].extend(int(c) for c in ciks)
    for ticker, cik in sec_tickers.items():
        key = ticker.upper().replace("-", ".")
        if int(cik) not in out[key]:
            out[key].append(int(cik))
    return dict(out)


def read_sec_tickers(path: Path) -> dict[str, int]:
    """SEC `company_tickers.json` as ticker -> CIK (the first row of a ticker wins)."""
    raw = json.loads(Path(path).read_text())
    out: dict[str, int] = {}
    for row in raw.values():
        out.setdefault(str(row["ticker"]).upper(), int(row["cik_str"]))
    return out
