"""Closed-end fund discount reversion, long-only (family M).

Pre-registration: docs/specs/2027-01-02-cef-discount-preregistration.md. Data findings:
docs/research/2027-01-02-kalshi-cef-feasibility.md section B. Everything here is pure
logic on arrays; downloads and file layout live in `scripts/cef_discount.py`.

Universe rules (`nav_candidates`, `name_exclusion`):

* A NAV series is a Tiingo supported-ticker row on exchange `NMFQS` (Nasdaq's mutual-fund
  quotation service) whose ticker is `X<base>X` with `base` one to four letters. Nasdaq
  gives exchange-listed closed-end funds NAV symbols of this form.
* The fund's price ticker is `base`, listed by Tiingo on a US exchange (`US_EXCHANGES`)
  as a `Stock` or an `ETF` (Tiingo files closed-end funds under both types), with a
  listing window that overlaps the download window.
* Sector groups come from the NAV series name (`sector_of`, fallback the price name).
* Names (Tiingo metadata of the price ticker) that match the BDC, SPAC, interval or
  tender-offer, or ETF/ETN patterns in `EXCLUDE_PATTERNS` are excluded and listed. A
  pattern match on the NAV series name is not used: those names describe the NAV quote.
* Identity (mapping audit, `audit_fund`): the price and NAV series must share at least
  `MIN_NAV_SESSIONS` dates, and at most `AUDIT_OUTSIDE_SHARE` of the shared dates may
  have a discount outside +-`DISCOUNT_BOUND`. A reused ticker (an operating company on a
  fund's old symbol) usually fails this check because its price bears no relation to the
  NAV. Funds whose price and NAV names share no evidence (`name_evidence`) are decided one
  by one in `configs/cef-identity-overrides.json` (keep or exclude, with the reason).

Series rules (`panel_signals`):

* discount d(t) = raw close(t) / raw NAV(t) - 1. A day is missing when the price or the
  NAV is absent or non-positive, when |d| > `DISCOUNT_BOUND`, when the NAV repeats the
  previous NAV for more than `STALE_RUN` consecutive rows (a carried, stale NAV), or when
  the NAV moved more than `NAV_JUMP` from the previous valid day while the discount moved
  more than `DISCOUNT_JUMP` (the price did not follow: a data spike). A split or a real
  crash moves price and NAV together and is kept.
* eligible(t): at least `MIN_NAV_SESSIONS` valid NAV observations through t, at most
  `MAX_MISSING` of the trailing `WINDOW` sessions missing (no valid discount), d(t)
  valid and a positive window standard deviation.
* z(t) = (d(t) - mean of the valid d over the trailing `WINDOW` sessions ending at t)
  / their standard deviation (ddof 1). Data through t only.

Execution (`simulate_threshold`, `simulate_rank`): a signal on t executes at the close of
t+1 (NAVs post after midnight). A row is tradable for a fund when its raw close is
positive and its volume is positive. Costs per side: the half-spread (15 bp, or 25 bp when
the trailing 63-session dollar volume through t is below $20 million) raised to half a cent
at the traded price. Returns use the adjusted close (distributions reinvested). A fund
that stops trading before its exit leaves at its last close. A trade whose exit row falls
after the last development row (2022-12-30) is unresolved and dropped (counted).

The benchmark of every trade is the equal-weight basket of all funds eligible on its signal
day and tradable on its entry row, held cost-free over the trade's own window.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .wave2 import FoldResult

METHOD = "cef"
EXPECTED = 4
DOWNLOAD_START = "2009-01-01"  # one year of history before the 2010 development start
DEV_FIRST = "2010-01-04"
DEV_END = "2022-12-30"  # last development session; holdout 2023-2024 is never read
FOLD_YEARS = tuple(range(2011, 2023))
WINDOW = 252
MIN_NAV_SESSIONS = 252
MAX_MISSING = 0.10
DISCOUNT_BOUND = 0.60
NAV_JUMP = 0.20
DISCOUNT_JUMP = 0.10
STALE_RUN = 5
AUDIT_OUTSIDE_SHARE = 0.02
HALF_SPREAD_BP = 15.0
SMALL_HALF_SPREAD_BP = 25.0
SMALL_DOLLAR_VOLUME = 20e6  # trailing 63-session dollar volume (sum), dollars
DV_WINDOW = 63
TICK = 0.01
MAX_POSITIONS = 10
SECTOR_CAP = 3
TOP = 10
US_EXCHANGES = frozenset({"NYSE", "NASDAQ", "NYSE MKT", "NYSEMKT", "AMEX", "NYSE ARCA", "BATS"})
PRICE_TYPES = frozenset({"Stock", "ETF"})
NAV_PATTERN = re.compile(r"^X([A-Z]{1,4})X$")

# Name patterns (case-insensitive) that exclude a fund; the key is the reason.
EXCLUDE_PATTERNS: dict[str, re.Pattern] = {
    "bdc": re.compile(
        r"\bBDC\b|business development|capital corp(oration)?\b|investment corp(oration)?\b"
        r"|lending corp",
        re.IGNORECASE,
    ),
    "spac": re.compile(r"acquisition (corp|co\b|company)|\bSPAC\b|blank check", re.IGNORECASE),
    "interval": re.compile(r"\binterval\b|tender offer", re.IGNORECASE),
    "etf": re.compile(
        r"\bETF\b|\bETN\b|exchange[- ]traded|\biShares\b|\bSPDR\b|PowerShares|ProShares"
        r"|Direxion",
        re.IGNORECASE,
    ),
}

# Sector groups from fund names (first match wins); Tiingo has no sector field for funds.
# The NAV series name is used first: it names the fund, while the price ticker's name can
# belong to a later holder of a reused ticker.
SECTOR_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("municipal", re.compile(r"muni|\bmun\b|tax[- ]?free|tax[- ]?exempt", re.IGNORECASE)),
    (
        "loan",
        re.compile(r"senior (loan|floating)|floating[- ]rate|\bloans?\b|\bCLO\b", re.IGNORECASE),
    ),
    ("option", re.compile(r"option|buy[- ]?write|covered call|premium", re.IGNORECASE)),
    (
        "bond",
        re.compile(
            r"\bdebt\b|\bbond|credit|high[- ]?yield|mortgage|fixed income|treasury|government"
            r"|preferred|corporate|multi[- ]?sector|strategic income|global income"
            r"|markets income|term trust",
            re.IGNORECASE,
        ),
    ),
    (
        "equity",
        re.compile(
            r"equity|dividend|stock|growth|value|utilit|infrastructure|energy|\bMLP\b|midstream"
            r"|real estate|realty|\bREIT|health|\btech|science|gold|resource|natural"
            r"|small[- ]cap|china|india|japan|korea|mexico|emerging|europe|asia|latin|world",
            re.IGNORECASE,
        ),
    ),
    ("bond", re.compile(r"income|yield|rate|securities|inflation|duration", re.IGNORECASE)),
)
OTHER_SECTOR = "other"


# -- universe --------------------------------------------------------------------------------


def _overlaps(row: dict, first: str, last: str) -> bool:
    """True when the supported row's [startDate, endDate] meets [first, last]."""
    start, end = row.get("startDate") or "", row.get("endDate") or ""
    return bool(start and end and start <= last and end >= first)


def nav_candidates(
    rows: Iterable[dict], first: str = DOWNLOAD_START, last: str = DEV_END
) -> tuple[list[dict], dict[str, int]]:
    """Candidate funds `{base, nav, price_rows, nav_row}` and the counts of each rule.

    `rows` are Tiingo supported-ticker rows. A candidate needs an `X<base>X` NMFQS NAV row
    and a US-exchange Stock/ETF row for `base`, both overlapping [first, last].
    """
    by_ticker: dict[str, list[dict]] = {}
    navs = []
    for row in rows:
        ticker = (row.get("ticker") or "").upper()
        by_ticker.setdefault(ticker, []).append(row)
        if row.get("exchange") == "NMFQS" and NAV_PATTERN.match(ticker):
            navs.append(row)
    counts = {"nav_symbols": len(navs), "no_listed_price": 0, "outside_window": 0}
    out = []
    for nav in sorted(navs, key=lambda r: r["ticker"].upper()):
        base = NAV_PATTERN.match(nav["ticker"].upper()).group(1)
        listed = [
            r
            for r in by_ticker.get(base, [])
            if r.get("exchange") in US_EXCHANGES and r.get("assetType") in PRICE_TYPES
        ]
        if not listed:
            counts["no_listed_price"] += 1
            continue
        inside = [r for r in listed if _overlaps(r, first, last)]
        if not inside or not _overlaps(nav, first, last):
            counts["outside_window"] += 1
            continue
        out.append(
            {"base": base, "nav": nav["ticker"].upper(), "price_rows": inside, "nav_row": nav}
        )
    counts["candidates"] = len(out)
    return out, counts


def name_exclusion(name: str | None) -> str | None:
    """The first `EXCLUDE_PATTERNS` reason matching `name`, else None."""
    for reason, pattern in EXCLUDE_PATTERNS.items():
        if name and pattern.search(name):
            return reason
    return None


def sector_of(name: str | None) -> str:
    """Sector group of a fund name by `SECTOR_PATTERNS` (first match), else `other`."""
    for sector, pattern in SECTOR_PATTERNS:
        if name and pattern.search(name):
            return sector
    return OTHER_SECTOR


def stale_mask(nav: np.ndarray, run: int = STALE_RUN) -> np.ndarray:
    """True on rows whose NAV repeats the previous positive NAV for more than `run` rows."""
    nav = np.asarray(nav, float)
    out = np.zeros(len(nav), bool)
    previous, repeats = np.nan, 0
    for i, value in enumerate(nav):
        if not (np.isfinite(value) and value > 0):
            continue
        repeats = repeats + 1 if value == previous else 0
        out[i] = repeats > run
        previous = value
    return out


def discount_series(close: np.ndarray, nav: np.ndarray) -> np.ndarray:
    """Discount per row with the day-level missing rules (NaN where missing).

    `close` and `nav` are raw values on the same rows (NaN where absent). The spike rule
    compares each day with the previous day that kept a valid discount.
    """
    close = np.asarray(close, float)
    nav = np.asarray(nav, float)
    ok = np.isfinite(close) & np.isfinite(nav) & (close > 0) & (nav > 0) & ~stale_mask(nav)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(ok, close / nav - 1.0, np.nan)
    raw[np.abs(raw) > DISCOUNT_BOUND] = np.nan
    disc = np.full(len(raw), np.nan)
    prev_nav, prev_disc = np.nan, np.nan
    for i in np.flatnonzero(np.isfinite(raw)):
        if (
            np.isfinite(prev_nav)
            and abs(nav[i] / prev_nav - 1.0) > NAV_JUMP
            and abs(raw[i] - prev_disc) > DISCOUNT_JUMP
        ):
            continue
        disc[i] = raw[i]
        prev_nav, prev_disc = nav[i], raw[i]
    return disc


def name_evidence(price_name: str | None, nav_name: str | None) -> bool | None:
    """True when a name token (4+ letters, not a generic word) of one name appears, by its
    first five letters, inside the other name with spaces and punctuation removed (NAV names
    are abbreviated: "FlahertyCrumrineClaymr"). None when either name is missing."""
    if not price_name or not nav_name:
        return None
    generic = {"FUND", "TRUST", "INCOME", "CLASS", "COMMON", "SHARES", "CORP", "INCORPORATED"}

    def squash(text: str) -> str:
        return "".join(ch for ch in text.upper() if ch.isalnum())

    def tokens(text: str) -> list[str]:
        words = "".join(ch if ch.isalnum() else " " for ch in text.upper()).split()
        return [w[:5] for w in words if len(w) >= 4 and w not in generic]

    a, b = squash(price_name), squash(nav_name)
    return any(t in b for t in tokens(price_name)) or any(t in a for t in tokens(nav_name))


def audit_fund(close: np.ndarray, nav: np.ndarray) -> dict:
    """Mapping-audit numbers of one fund on shared rows, and whether it passes.

    `shared`: rows with a positive price and NAV; `outside`: shared rows with |d| >
    `DISCOUNT_BOUND`; `lag_corr`: correlations of daily log price changes with daily log NAV
    changes at lags -1, 0, +1 (aligned series peak at 0; stale bond NAVs lag the price);
    `nav_jumps`: shared days removed by the spike rule; `stale_nav_days`: shared days
    removed as stale NAVs. It passes with enough shared dates, few discounts outside the
    bound and spike removals on at most `AUDIT_OUTSIDE_SHARE` of the shared dates.
    """
    close = np.asarray(close, float)
    nav = np.asarray(nav, float)
    shared = np.isfinite(close) & np.isfinite(nav) & (close > 0) & (nav > 0)
    n = int(shared.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(shared, close / nav - 1.0, np.nan)
    outside = int((np.abs(raw[shared]) > DISCOUNT_BOUND).sum()) if n else 0
    disc = discount_series(close, nav)
    stale = int((stale_mask(nav) & shared).sum())
    inside = shared & ~stale_mask(nav) & (np.abs(np.where(shared, raw, 0.0)) <= DISCOUNT_BOUND)
    jumps = int((inside & ~np.isfinite(disc)).sum())
    corr = {}
    rows = np.flatnonzero(shared)
    if len(rows) > 30:
        lp, ln = np.log(close[rows]), np.log(nav[rows])
        dp, dn = np.diff(lp), np.diff(ln)
        for lag in (-1, 0, 1):
            a, b = (dp[lag:], dn[: len(dn) - lag]) if lag >= 0 else (dp[:lag], dn[-lag:])
            ok = np.isfinite(a) & np.isfinite(b)
            corr[str(lag)] = (
                float(np.corrcoef(a[ok], b[ok])[0, 1])
                if ok.sum() > 30 and a[ok].std() > 0 and b[ok].std() > 0
                else None
            )
    valid = disc[np.isfinite(disc)]
    passed = (
        n >= MIN_NAV_SESSIONS
        and outside / n <= AUDIT_OUTSIDE_SHARE
        and jumps / n <= AUDIT_OUTSIDE_SHARE
    )
    return {
        "shared": n,
        "outside": outside,
        "outside_share": outside / n if n else None,
        "nav_jumps": jumps,
        "stale_nav_days": stale,
        "median_discount": float(np.median(valid)) if len(valid) else None,
        "min_discount": float(valid.min()) if len(valid) else None,
        "max_discount": float(valid.max()) if len(valid) else None,
        "lag_corr": corr,
        "passed": bool(passed),
    }


# -- signals ---------------------------------------------------------------------------------


@dataclass
class Panel:
    """Aligned (D, S) matrices of the audited funds on the development sessions."""

    dates: np.ndarray  # (D,) ISO date strings
    symbols: list[str]
    sectors: list[str]
    close: np.ndarray  # raw close
    adj: np.ndarray  # adjusted close (distributions reinvested)
    volume: np.ndarray  # raw volume
    nav: np.ndarray  # raw NAV
    nav_adj: np.ndarray  # adjusted NAV (Tiingo adjClose of the NAV series)

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.symbols))
        for name in ("close", "adj", "volume", "nav", "nav_adj"):
            value = np.asarray(getattr(self, name), float)
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
            setattr(self, name, value)
        if len(self.dates) and str(self.dates[-1]) > DEV_END:
            raise ValueError(f"development rows only: last date {self.dates[-1]} > {DEV_END}")
        if len(self.sectors) != len(self.symbols):
            raise ValueError("one sector per symbol")


@dataclass
class Signals:
    """Discount, z-score, relative discount, eligibility and tradability (D, S)."""

    discount: np.ndarray
    z: np.ndarray
    relative: np.ndarray  # d(t) - trailing mean
    eligible: np.ndarray
    tradable: np.ndarray
    half_spread_bp: np.ndarray
    last_row: np.ndarray  # (S,) last row with a positive close, -1 when none
    counts: dict = field(default_factory=dict)


def _trailing_sum(values: np.ndarray, window: int) -> np.ndarray:
    """Sum over the trailing `window` rows ending at each row (inclusive), axis 0."""
    c = np.cumsum(np.vstack([np.zeros((1, values.shape[1])), values]), axis=0)
    out = c[1:].copy()
    out[window:] -= c[1 : len(c) - window]
    return out


def panel_signals(panel: Panel, window: int = WINDOW) -> Signals:
    """Discount, z(t), eligibility and costs with data through t only."""
    days, names = panel.close.shape
    disc = (
        np.column_stack([discount_series(panel.close[:, j], panel.nav[:, j]) for j in range(names)])
        if names
        else np.empty((days, 0))
    )
    have = np.isfinite(disc)
    x = np.where(have, disc, 0.0)
    n = _trailing_sum(have.astype(float), window)
    s1 = _trailing_sum(x, window)
    s2 = _trailing_sum(x * x, window)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / n
        var = (s2 - n * mean * mean) / (n - 1)
    var = np.where(var > 0, var, np.nan)
    std = np.sqrt(var)
    nav_ok = np.isfinite(panel.nav) & (panel.nav > 0)
    nav_count = np.cumsum(nav_ok, axis=0)
    rows = np.arange(days)[:, None]
    full = rows >= window - 1
    eligible = (
        have
        & full
        & (nav_count >= MIN_NAV_SESSIONS)
        & (n >= np.ceil((1 - MAX_MISSING) * window))
        & np.isfinite(std)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(eligible, (disc - mean) / std, np.nan)
        relative = np.where(eligible, disc - mean, np.nan)
    tradable = np.isfinite(panel.close) & (panel.close > 0) & np.isfinite(panel.volume)
    tradable &= panel.volume > 0
    dollars = np.where(tradable, panel.close * panel.volume, 0.0)
    dv = _trailing_sum(dollars, DV_WINDOW)
    half = np.where(dv < SMALL_DOLLAR_VOLUME, SMALL_HALF_SPREAD_BP, HALF_SPREAD_BP)
    priced = np.isfinite(panel.close) & (panel.close > 0)
    last_row = np.array(
        [int(np.flatnonzero(priced[:, j])[-1]) if priced[:, j].any() else -1 for j in range(names)]
    )
    counts = {
        "fund_days_priced": int(priced.sum()),
        "fund_days_discount": int(have.sum()),
        "fund_days_eligible": int(eligible.sum()),
    }
    return Signals(disc, z, relative, eligible, tradable, half, last_row, counts)


def side_cost(half_spread_bp: float, price: float, multiple: float = 1.0) -> float:
    """Cost of one buy or sell as a fraction: the half-spread raised to half a cent."""
    return max(half_spread_bp / 1e4, TICK / 2 / price) * multiple


# -- trades ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Trade:
    """One position: signal row, entry row, exit row, fund column and why it left."""

    signal: int
    entry: int
    exit: int
    column: int
    reason: str  # "z", "max_hold", "delisted"


def _next_tradable(sig: Signals, column: int, row: int, last: int) -> int | None:
    """First row >= `row` and <= `last` where the fund is tradable, else None."""
    for r in range(row, last + 1):
        if sig.tradable[r, column]:
            return r
    return None


def exit_row(
    sig: Signals, column: int, entry: int, max_hold: int, *, z_exit: bool = True
) -> tuple[int | None, str]:
    """Exit row of a position entered at the close of `entry`, and the reason.

    z exit: the first s >= entry with z(s) >= 0 exits at the close of the next tradable row
    after s. Max hold: the close of row entry + max_hold (or the next tradable row). A fund
    whose last priced row comes first leaves at that row ("delisted"). None: the exit falls
    after the panel's last row (unresolved).
    """
    days = sig.z.shape[0]
    last_priced = int(sig.last_row[column])
    cap = entry + max_hold
    planned, reason = cap, "max_hold"
    if z_exit:
        top = min(cap - 1, days - 1, last_priced)
        for s in range(entry, top + 1):
            value = sig.z[s, column]
            if np.isfinite(value) and value >= 0:
                planned, reason = s + 1, "z"
                break
    if planned > last_priced:
        if last_priced < days - 1:
            return last_priced, "delisted"
        return None, reason
    row = _next_tradable(sig, column, planned, last_priced)
    if row is None:
        if last_priced < days - 1:
            return last_priced, "delisted"
        return None, reason
    return row, reason


def simulate_threshold(
    panel: Panel,
    sig: Signals,
    threshold: float,
    max_hold: int,
    *,
    first_entry: int,
    max_positions: int = MAX_POSITIONS,
    sector_cap: int = SECTOR_CAP,
) -> tuple[list[Trade], int]:
    """Trades of the z-threshold rule and the number of unresolved (late) positions.

    Each signal row t (entries at t+1 >= `first_entry`): candidates are eligible funds with
    z(t) <= threshold, not held at t+1, tradable at t+1; most negative z first (ties by
    column). A position occupies its slot through its exit row inclusive, so a slot freed
    at the close of x is reused from x+1. At most `sector_cap` open positions per sector.
    """
    days = panel.close.shape[0]
    open_: list[tuple[int, int]] = []  # (exit row or days for unresolved, column)
    trades: list[Trade] = []
    late = 0
    for t in range(max(first_entry - 1, 0), days - 1):
        r = t + 1
        open_ = [(x, c) for x, c in open_ if x >= r]
        if len(open_) >= max_positions:
            continue
        z = sig.z[t]
        cand = np.flatnonzero(sig.eligible[t] & (z <= threshold) & sig.tradable[r])
        if not cand.size:
            continue
        held = {c for _, c in open_}
        by_sector: dict[str, int] = {}
        for _, c in open_:
            by_sector[panel.sectors[c]] = by_sector.get(panel.sectors[c], 0) + 1
        for c in sorted(cand.tolist(), key=lambda j: (z[j], j)):
            if len(open_) >= max_positions:
                break
            sector = panel.sectors[c]
            if c in held or by_sector.get(sector, 0) >= sector_cap:
                continue
            x, reason = exit_row(sig, c, r, max_hold)
            held.add(c)
            by_sector[sector] = by_sector.get(sector, 0) + 1
            if x is None:
                late += 1
                open_.append((days, c))
                continue
            open_.append((x, c))
            trades.append(Trade(t, r, x, c, reason))
    return trades, late


def month_starts(dates: Sequence[str]) -> list[int]:
    """Rows that are the first session of their calendar month."""
    out = []
    for i, d in enumerate(dates):
        if i == 0 or str(d)[:7] != str(dates[i - 1])[:7]:
            out.append(i)
    return out


def simulate_rank(
    panel: Panel, sig: Signals, hold: int, *, first_entry: int, top: int = TOP
) -> tuple[list[Trade], int]:
    """Trades of the monthly rank rule: on each month's first session t, the `top` eligible
    funds tradable at t+1 with the most negative d(t) - trailing mean; entry at the close of
    t+1, exit after `hold` sessions (no z exit). Cohorts overlap; no sector cap."""
    days = panel.close.shape[0]
    trades: list[Trade] = []
    late = 0
    for t in month_starts(panel.dates):
        r = t + 1
        if r < first_entry or r >= days:
            continue
        rel = sig.relative[t]
        cand = np.flatnonzero(sig.eligible[t] & sig.tradable[r] & np.isfinite(rel))
        for c in sorted(cand.tolist(), key=lambda j: (rel[j], j))[:top]:
            x, reason = exit_row(sig, c, r, hold, z_exit=False)
            if x is None:
                late += 1
                continue
            trades.append(Trade(t, r, x, c, reason))
    return trades, late


# -- evaluation ------------------------------------------------------------------------------


def forward_filled(values: np.ndarray) -> np.ndarray:
    """Forward-fill positive values down each column (a delisted fund keeps its last value)."""
    values = np.asarray(values, float)
    out = np.where(np.isfinite(values) & (values > 0), values, np.nan)
    for j in range(out.shape[1]):
        col = out[:, j]
        ok = np.isfinite(col)
        if not ok.any():
            continue
        idx = np.where(ok, np.arange(len(col)), 0)
        np.maximum.accumulate(idx, out=idx)
        filled = col[idx]
        filled[: np.flatnonzero(ok)[0]] = np.nan
        out[:, j] = filled
    return out


def trade_returns(
    panel: Panel, sig: Signals, trades: Sequence[Trade], multiple: float = 1.0
) -> np.ndarray:
    """Net return of each trade at `multiple` x costs (entry and exit sides)."""
    out = np.empty(len(trades))
    for i, tr in enumerate(trades):
        c = tr.column
        gross = panel.adj[tr.exit, c] / panel.adj[tr.entry, c] - 1.0
        cost_in = side_cost(sig.half_spread_bp[tr.signal, c], panel.close[tr.entry, c], multiple)
        cost_out = side_cost(sig.half_spread_bp[tr.exit - 1, c], panel.close[tr.exit, c], multiple)
        out[i] = gross - cost_in - cost_out
    return out


def _implied_nav_growth(
    filled: dict[str, np.ndarray], entry: int, exit_: int, cols: np.ndarray
) -> np.ndarray:
    """NAV total-return growth implied by the price: adjusted price growth divided by the
    growth of the raw price/NAV ratio. Raw prices and raw NAVs split together, so the result
    is split-free; Tiingo's adjusted NAV is not (it ignores the 2020 reverse splits of
    several MLP funds). Approximation: distributions are reinvested at the price, not at
    NAV, so for a fund at a discount d the NAV return is overstated by about the
    distribution yield times |d| / (1 + d)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        price = filled["adj"][exit_, cols] / filled["adj"][entry, cols]
        ratio_in = filled["close"][entry, cols] / filled["nav"][entry, cols]
        ratio_out = filled["close"][exit_, cols] / filled["nav"][exit_, cols]
        return price / (ratio_out / ratio_in)


def _filled(panel: Panel) -> dict[str, np.ndarray]:
    return {k: forward_filled(getattr(panel, k)) for k in ("adj", "close", "nav")}


def basket_returns(
    panel: Panel, sig: Signals, trades: Sequence[Trade], *, nav: bool = False
) -> np.ndarray:
    """Cost-free equal-weight basket return over each trade's window.

    The basket holds every fund eligible on the trade's signal row and tradable on its
    entry row, from the entry close to the exit close (a fund delisted in between keeps
    its last close). `nav=True` gives the basket's NAV total return instead, implied per
    fund by `_implied_nav_growth`.
    """
    filled = _filled(panel)
    out = np.empty(len(trades))
    cache: dict[tuple[int, int], float] = {}
    for i, tr in enumerate(trades):
        key = (tr.signal, tr.exit)
        if key not in cache:
            members = np.flatnonzero(sig.eligible[tr.signal] & sig.tradable[tr.entry])
            if nav:
                growth = _implied_nav_growth(filled, tr.entry, tr.exit, members)
            else:
                growth = filled["adj"][tr.exit, members] / filled["adj"][tr.entry, members]
            ok = np.isfinite(growth) & (growth > 0)
            cache[key] = float(np.mean(growth[ok] - 1.0)) if ok.any() else np.nan
        out[i] = cache[key]
    return out


def nav_returns(panel: Panel, trades: Sequence[Trade]) -> np.ndarray:
    """Each trade's own NAV total return over its window (`_implied_nav_growth`)."""
    filled = _filled(panel)
    return np.array(
        [
            _implied_nav_growth(filled, t.entry, t.exit, np.array([t.column]))[0] - 1.0
            for t in trades
        ],
        float,
    )


def evaluate(
    panel: Panel,
    sig: Signals,
    trades: Sequence[Trade],
    *,
    years: Sequence[int] = FOLD_YEARS,
    late: int = 0,
) -> tuple[dict[int, FoldResult], np.ndarray, np.ndarray]:
    """Fold results by the calendar year of each trade's entry row, pooled series and dates.

    Row r's cohort value is the mean net of trades entered at the close of r (0 when none;
    `active` marks rows with an entry). The holding value is the mean basket return of the
    same trades; 3x uses three times both sides' costs.
    """
    if any(int(y) > int(DEV_END[:4]) for y in years):
        raise ValueError(f"fold years must end by {DEV_END[:4]}")
    days = len(panel.dates)
    net = trade_returns(panel, sig, trades)
    net3 = trade_returns(panel, sig, trades, 3.0)
    base = basket_returns(panel, sig, trades)
    entry = np.array([t.entry for t in trades], int)
    ok = np.isfinite(net) & np.isfinite(base)
    sums = {k: np.zeros(days) for k in ("net", "net3", "base")}
    count = np.zeros(days)
    for key, values in (("net", net), ("net3", net3), ("base", base)):
        np.add.at(sums[key], entry[ok], values[ok])
    np.add.at(count, entry[ok], 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cohort = {k: np.where(count > 0, v / count, 0.0) for k, v in sums.items()}
    row_years = np.array([int(str(d)[:4]) for d in panel.dates])
    reasons = np.array([t.reason for t in trades])
    holds = np.array([t.exit - t.entry for t in trades], int)
    folds: dict[int, FoldResult] = {}
    for year in years:
        rows = np.flatnonzero(row_years == year)
        if rows.size == 0:
            continue
        in_year = ok & np.isin(entry, rows)
        folds[year] = FoldResult(
            daily=cohort["net"][rows],
            holding=cohort["base"][rows],
            trades=net[in_year],
            net_3x=cohort["net3"][rows],
            active=count[rows] > 0,
            extra={
                "trades": int(in_year.sum()),
                "exits": {
                    k: int((reasons[in_year] == k).sum()) for k in ("z", "max_hold", "delisted")
                },
                "mean_hold_sessions": float(holds[in_year].mean()) if in_year.any() else None,
                "dropped_non_finite": int((~ok & np.isin(entry, rows)).sum()),
            },
        )
    if folds:
        first = min(folds)
        folds[first].extra["unresolved_late"] = int(late)
    dates = (
        np.concatenate([np.asarray(panel.dates)[row_years == y] for y in folds])
        if folds
        else np.empty(0, str)
    )
    daily = np.concatenate([f.daily for f in folds.values()]) if folds else np.empty(0)
    return folds, daily, dates


def random_matched(
    panel: Panel, sig: Signals, trades: Sequence[Trade], rng: np.random.Generator
) -> list[Trade]:
    """Random entries matched by date and count: each trade is replaced by a random fund
    eligible on its signal row and tradable on its entry row, held the same number of
    sessions (shorter if that fund stops trading first; dropped past the last row)."""
    days = panel.close.shape[0]
    out = []
    for tr in trades:
        pool = np.flatnonzero(sig.eligible[tr.signal] & sig.tradable[tr.entry])
        if not pool.size:
            continue
        c = int(rng.choice(pool))
        x = tr.entry + (tr.exit - tr.entry)
        last = int(sig.last_row[c])
        if x >= days:
            continue
        reason = "max_hold"
        if x > last:
            x, reason = last, "delisted"
        else:
            row = _next_tradable(sig, c, x, last)
            x, reason = (row, reason) if row is not None else (last, "delisted")
        if x <= tr.entry:
            continue
        out.append(Trade(tr.signal, tr.entry, x, c, reason))
    return out
