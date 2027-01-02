"""Family N: passive Kalshi bids held to settlement, replayed on public trade prints.

Pre-registration: docs/specs/2027-01-02-kalshi-maker-preregistration.md (frozen policy, three
fill models, five trials, controls, statistics). The cache comes from
`hft.ml.kalshi_history`; `scripts/kalshi_maker.py` runs and summarizes. Research only.

Policy (spec, with the readings fixed before any return was computed; each is disclosed in
docs/kalshi-maker-results.md):

- Decision points of a market: the first print strictly after `open_time + 1 h`; then, on
  every later New York calendar day, the first print strictly after 14:00 ET on that day
  (a day without such a print has no decision). Prints after `close_time` are ignored.
- At a decision print with yes price p the quoter bids on the outcome whose last traded
  price (p for yes, 1 - p for no) lies in the band ([0.50, 0.95], or [0.70, 0.90] for
  `mid70`), yes first when both qualify (p = 0.50), one cent below that price, for 10
  contracts. Prints sharing a timestamp are one simultaneous sweep (the public data has no
  sequence within it): the decision reads the sweep's final price (`decision_price`), and
  the bid can fill only on prints strictly after the decision instant, up to and including
  every print at the market's next decision instant. It is then cancelled at no cost
  whether or not a new bid is placed; the last bid rests to the market's last print.
- Budget (per trial): placed notional (bid x 10) at most $500 per New York calendar day and
  resting notional (bid x unfilled contracts of live bids) at most $5,000 at any decision.
  Within a day candidates are admitted in listing order (`open_time`, then ticker), so the
  earliest-listed markets keep their bids when a cap binds.
- Fills are at the bid. A print's price is read on the bid's outcome (the no price of a no
  bid). Optimistic: the first print at or below the bid fills the remaining lot. Base: a
  print strictly below fills the remaining lot; a print at the bid fills 50% of its size.
  Pessimistic: only prints strictly below fill, at 25% of their size. Quantities may be
  fractional (expected fills); every partial fill is one execution for the fee.
- Maker fee per execution: round-up to a centicent of M x 0.0175 x C x P x (1 - P), M from
  the fee schedule (`maker_multiplier`, 0 when the series is not listed). The stress run
  charges round-up(0.07 x C x P x (1 - P)) to every execution instead.
- Every fill is held to settlement: net = settlement value of the outcome - bid - fees.

Statistics: the unit is one settled lot (the filled part of one bid); lots are clustered by
event. The mean net return per contract is the ratio sum(net) / sum(contracts). Its 98.75%
interval is a moving-block bootstrap over event clusters (events ordered by settlement
time, blocks of `ceil(n ** (1/3))` consecutive events, 10,000 resamples), written here
because the wave-2 helpers bootstrap daily cohorts, not clusters. Monthly returns are
sum(net) / sum(cost) of the lots settling in a month (idle months NaN); the DSR uses their
Sharpe (x sqrt 12) in the full form (skew, kurtosis) and the normal form, at
`ledger_trials() + 5`; PBO is CSCV across the five trials' monthly base-model returns.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from . import kalshi_history as kh
from .evaluate import deflated_sharpe_full, return_moments
from .rl_train import pbo

NEW_YORK = ZoneInfo("America/New_York")
LEVEL = 98.75
RESAMPLES = 10_000
LOT = 10.0
TICK = 100  # one cent in centicents
CC = 10_000  # centicents per dollar
DAY_CAP = 500.0
TOTAL_CAP = 5_000.0
MAKER_RATE = 0.0175
TAKER_RATE = 0.07
FIRST_HOUR = 3_600.0
AFTERNOON = 14 * 3_600.0
MODELS = ("optimistic", "base", "pessimistic")
PRIMARY = {"Economics": "econ", "Financials": "fin", "Climate and Weather": "weather"}
SECONDARY = {"Sports": "sports"}
DSR_GATE = 0.9
PBO_LIMIT = 0.5
PBO_BLOCKS = 12
BLOCKS = (("2021-22", 2021, 2022), ("2023", 2023, 2023), ("2024H1", 2024, 2024))
HALVES = (("2021-22", 2021, 2022), ("2023-24", 2023, 2024))
# Series tags that mark a single-company market (the spec excludes them). Fixed from the
# tags of the traded Financials series before any return was computed.
SINGLE_NAME_TAGS = frozenset({"Company news", "Company metrics", "CEOs", "Companies"})


def single_name_series(series_meta: list[dict]) -> frozenset[str]:
    """Tickers of series whose tags mark a single-company market."""
    return frozenset(
        s["ticker"] for s in series_meta if SINGLE_NAME_TAGS & set(s.get("tags") or [])
    )


@dataclass(frozen=True)
class Trial:
    """One pre-registered trial (or the sports control): categories and the price band."""

    name: str
    groups: tuple[str, ...]
    lo: float = 0.50
    hi: float = 0.95
    control: bool = False


TRIALS = (
    Trial("kalshi-maker-econ", ("econ",)),
    Trial("kalshi-maker-fin", ("fin",)),
    Trial("kalshi-maker-weather", ("weather",)),
    Trial("kalshi-maker-all3", ("econ", "fin", "weather")),
    Trial("kalshi-maker-mid70", ("econ", "fin", "weather"), 0.70, 0.90),
)
SPORTS = Trial("kalshi-maker-sports", ("sports",), control=True)


# -- fees -------------------------------------------------------------------------------------


def round_up_centicent(value: float) -> float:
    """`value` dollars rounded up to the next centicent (USD 0.0001), as the schedule states."""
    return math.ceil(value * CC - 1e-9) / CC


def fee(contracts: float, price: float, rate: float, multiplier: float = 1.0) -> float:
    """round-up(M x rate x C x P x (1 - P)) in dollars; 0 when the multiplier is 0."""
    if multiplier <= 0 or contracts <= 0:
        return 0.0
    return round_up_centicent(multiplier * rate * contracts * price * (1.0 - price))


def maker_multiplier(fees: dict, series: str | None, ticker: str) -> float:
    """Maker multiplier of a market: its event's series, or its ticker prefix with `KX`."""
    listed = fees.get("series", {})
    prefix = ticker.split("-", 1)[0]
    names = [series or "", prefix, prefix if prefix.startswith("KX") else "KX" + prefix]
    return max((float(listed[n]["maker_multiplier"]) for n in names if n in listed), default=0.0)


# -- markets ----------------------------------------------------------------------------------


@dataclass
class Market:
    """A settled binary market of the universe with its prints in time order.

    Prints that share a timestamp (one taker order sweeping several levels) carry no
    sequence in the public data, so they are treated as simultaneous: `taker_yes` (True
    when the taker bought yes; None when unknown) lets a decision read the sweep's final
    price (see `decision_price`).
    """

    ticker: str
    event: str
    series: str
    group: str
    open_ts: float
    close_ts: float
    settle_ts: float
    value: float  # settlement value of YES in dollars
    maker_mult: float
    ts: np.ndarray = field(repr=False)
    yes_cc: np.ndarray = field(repr=False)  # yes price, centicents
    size: np.ndarray = field(repr=False)
    taker_yes: np.ndarray | None = field(default=None, repr=False)


def _utc_offset_seconds(timestamp: int) -> float:
    """New York's UTC offset in seconds at `timestamp` (an aware datetime always has one)."""
    offset = datetime.fromtimestamp(timestamp, NEW_YORK).utcoffset()
    if offset is None:
        raise ValueError("New York time zone returned no UTC offset")
    return offset.total_seconds()


def et_day_and_seconds(ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """New York calendar-day number and seconds after local midnight of each timestamp."""
    hours = np.floor(ts / 3600.0).astype(np.int64)
    uniq, inverse = np.unique(hours, return_inverse=True)
    offsets = np.array([_utc_offset_seconds(int(h) * 3600) for h in uniq])
    local = ts + offsets[inverse]
    day = np.floor(local / 86_400.0)
    return day.astype(np.int64), local - day * 86_400.0


def decision_indices(m: Market) -> np.ndarray:
    """Print indices of the market's decision points (see the module docstring)."""
    if not len(m.ts):
        return np.zeros(0, np.int64)
    first = np.nonzero(m.ts > m.open_ts + FIRST_HOUR)[0]
    if not len(first):
        return np.zeros(0, np.int64)
    k0 = int(first[0])
    day, seconds = et_day_and_seconds(m.ts)
    later = np.nonzero((day > day[k0]) & (seconds > AFTERNOON))[0]
    _, pick = np.unique(day[later], return_index=True)
    return np.concatenate([[k0], later[pick]]).astype(np.int64)


def decision_price(m: Market, k: int) -> int:
    """Last traded yes price (centicents) at decision print `k`, treating ties as one sweep.

    All prints at `ts[k]` happened at the same instant. A sweep by yes-buying takers ends at
    its highest yes price and one by no-buying takers at its lowest; a sweep with both
    taker sides (or no side data) reads its largest print (the first in load order on
    ties).
    """
    lo = int(np.searchsorted(m.ts, m.ts[k], side="left"))
    hi = int(np.searchsorted(m.ts, m.ts[k], side="right"))
    prices = m.yes_cc[lo:hi]
    if hi - lo == 1:
        return int(prices[0])
    if m.taker_yes is not None:
        sides = m.taker_yes[lo:hi]
        if sides.all():
            return int(prices.max())
        if not sides.any():
            return int(prices.min())
    return int(prices[int(np.argmax(m.size[lo:hi]))])


@dataclass
class Bid:
    """One candidate resting bid and its fills under each model."""

    market: int
    listing: tuple
    day: int
    start_ts: float
    end_ts: float
    side: int  # +1 yes, -1 no
    bid_cc: int
    fills: dict[str, list[tuple[float, float]]]  # model -> [(ts, contracts)]

    @property
    def price(self) -> float:
        """Bid price in dollars."""
        return self.bid_cc / CC


def outcome_prices(m: Market, side: int) -> np.ndarray:
    """Print prices (centicents) on the bid's outcome: yes prices, or 1 - yes for no."""
    return m.yes_cc if side > 0 else CC - m.yes_cc


def simulate_fills(
    q_cc: np.ndarray, size: np.ndarray, ts: np.ndarray, bid_cc: int, model: str
) -> list[tuple[float, float]]:
    """Fills `[(ts, contracts)]` of a `LOT` bid at `bid_cc` over prints `q_cc` (outcome side)."""
    remaining, out = LOT, []
    for i in np.nonzero(q_cc <= bid_cc)[0]:
        below = q_cc[i] < bid_cc
        if model == "optimistic":
            qty = remaining
        elif model == "base":
            qty = remaining if below else min(remaining, 0.5 * float(size[i]))
        elif model == "pessimistic":
            if not below:
                continue
            qty = min(remaining, 0.25 * float(size[i]))
        else:
            raise ValueError(f"unknown fill model {model!r}")
        if qty <= 0:
            continue
        out.append((float(ts[i]), qty))
        remaining -= qty
        if remaining <= 1e-12:
            break
    return out


def candidate_bids(markets: list[Market], lo: float, hi: float) -> list[Bid]:
    """Every decision's candidate bid (before the budget) with its fills per model."""
    lo_cc, hi_cc = round(lo * CC), round(hi * CC)
    bids: list[Bid] = []
    for mi, m in enumerate(markets):
        decisions = decision_indices(m)
        if not len(decisions):
            continue
        day, _ = et_day_and_seconds(m.ts[decisions])
        for n, k in enumerate(decisions):
            p = decision_price(m, int(k))
            if lo_cc <= p <= hi_cc:
                side, price = 1, p
            elif lo_cc <= CC - p <= hi_cc:
                side, price = -1, CC - p
            else:
                continue
            bid_cc = price - TICK
            if bid_cc <= 0:
                continue
            j = int(decisions[n + 1]) if n + 1 < len(decisions) else len(m.ts) - 1
            end_ts = float(m.ts[j])
            # strictly after the decision instant, through every print of the next one
            lo_i = int(np.searchsorted(m.ts, m.ts[k], side="right"))
            hi_i = int(np.searchsorted(m.ts, end_ts, side="right"))
            window = slice(lo_i, hi_i)
            q = outcome_prices(m, side)[window]
            fills = {
                model: simulate_fills(q, m.size[window], m.ts[window], bid_cc, model)
                for model in MODELS
            }
            bids.append(
                Bid(
                    mi,
                    (m.open_ts, m.ticker),
                    int(day[n]),
                    float(m.ts[k]),
                    end_ts,
                    side,
                    bid_cc,
                    fills,
                )
            )
    return bids


def filled_by(bid: Bid, model: str, t: float) -> float:
    """Contracts of `bid` filled at or before `t` under `model`."""
    return sum(q for ts, q in bid.fills[model] if ts <= t)


def admit(
    bids: list[Bid], model: str, day_cap: float = DAY_CAP, total_cap: float = TOTAL_CAP
) -> list[int]:
    """Indices of the bids the budget admits under `model` (see the module docstring)."""
    by_day: dict[int, list[int]] = defaultdict(list)
    for i, b in enumerate(bids):
        by_day[b.day].append(i)
    admitted: list[int] = []
    live: list[int] = []
    for day in sorted(by_day):
        placed = 0.0
        day_start = min(bids[i].start_ts for i in by_day[day])
        live = [i for i in live if bids[i].end_ts > day_start]
        for i in sorted(by_day[day], key=lambda i: bids[i].listing):
            b = bids[i]
            notional = b.price * LOT
            if placed + notional > day_cap + 1e-9:
                continue
            resting = sum(
                bids[j].price * (LOT - filled_by(bids[j], model, b.start_ts))
                for j in live
                if bids[j].start_ts <= b.start_ts < bids[j].end_ts
            )
            if resting + notional > total_cap + 1e-9:
                continue
            placed += notional
            admitted.append(i)
            live.append(i)
    return admitted


# -- lots and statistics ----------------------------------------------------------------------


@dataclass
class Lots:
    """Filled lots: one row per bid with a fill (arrays aligned)."""

    event: np.ndarray
    settle_ts: np.ndarray
    contracts: np.ndarray
    cost: np.ndarray
    payoff: np.ndarray
    maker_fee: np.ndarray
    taker_fee: np.ndarray

    @property
    def gross(self) -> np.ndarray:
        """Payoff minus cost per lot, before fees (dollars)."""
        return self.payoff - self.cost

    def net(self, stress: bool = False) -> np.ndarray:
        """Net per lot: gross minus the maker fee, or the taker fee under `stress`."""
        return self.gross - (self.taker_fee if stress else self.maker_fee)

    def __len__(self) -> int:
        """Number of lots."""
        return len(self.contracts)

    def subset(self, mask: np.ndarray) -> Lots:
        """The lots selected by a boolean `mask`."""
        return Lots(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))


def lots_of(markets: list[Market], bids: list[Bid], picks, model: str, *, fills=None) -> Lots:
    """Lots of the admitted bids `picks` under `model` (`fills` overrides the fill lists)."""
    rows = []
    for n, i in enumerate(picks):
        b = bids[i]
        fl = b.fills[model] if fills is None else fills[n]
        qty = sum(q for _, q in fl)
        if qty <= 0:
            continue
        m = markets[b.market]
        value = m.value if b.side > 0 else 1.0 - m.value
        p = b.price
        rows.append(
            (
                m.event,
                m.settle_ts,
                qty,
                qty * p,
                qty * value,
                sum(fee(q, p, MAKER_RATE, m.maker_mult) for _, q in fl),
                sum(fee(q, p, TAKER_RATE, 1.0) for _, q in fl),
            )
        )
    if not rows:
        return Lots(*(np.zeros(0) for _ in range(7)))
    cols = list(zip(*rows, strict=True))
    return Lots(np.array(cols[0], dtype=object), *(np.array(c, float) for c in cols[1:]))


def cluster_block_interval(
    lots: Lots, values: np.ndarray, rng: np.random.Generator, level: float = LEVEL
) -> tuple[float, float, int]:
    """Moving-block bootstrap over event clusters of sum(values) / sum(contracts).

    Events are ordered by settlement time (ties by name); `ceil(n ** (1/3))` consecutive
    events form a block. Returns `(low, high, block)`; NaN bounds below two events.
    """
    if not len(lots):
        return math.nan, math.nan, 0
    order = sorted(
        {e: t for e, t in zip(lots.event, lots.settle_ts, strict=True)}.items(),
        key=lambda kv: (kv[1], kv[0]),
    )
    index = {e: n for n, (e, _) in enumerate(order)}
    codes = np.array([index[e] for e in lots.event])
    num = np.bincount(codes, weights=values, minlength=len(order))
    den = np.bincount(codes, weights=lots.contracts, minlength=len(order))
    n = len(order)
    if n < 2:
        return math.nan, math.nan, 1
    block = max(1, math.ceil(n ** (1 / 3)))
    count = -(-n // block)
    means = np.empty(RESAMPLES)
    done = 0
    while done < RESAMPLES:
        chunk = min(500, RESAMPLES - done)
        starts = rng.integers(0, n - block + 1, size=(chunk, count))
        idx = (starts[..., None] + np.arange(block)).reshape(chunk, -1)[:, :n]
        means[done : done + chunk] = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
        done += chunk
    tail = (100 - level) / 2
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high), block


def months_of(ts: np.ndarray) -> np.ndarray:
    """Month index (0 = 2021-07) of settlement timestamps, in UTC."""
    out = []
    for t in ts:
        d = datetime.fromtimestamp(float(t), UTC)
        out.append((d.year - kh.DEV_START.year) * 12 + d.month - kh.DEV_START.month)
    return np.array(out, np.int64)


N_MONTHS = (kh.DEV_END.year - kh.DEV_START.year) * 12 + kh.DEV_END.month - kh.DEV_START.month + 1


def monthly_returns(lots: Lots, net: np.ndarray) -> np.ndarray:
    """sum(net) / sum(cost) per settlement month; NaN for months with no lot."""
    out = np.full(N_MONTHS, np.nan)
    if not len(lots):
        return out
    month = np.clip(months_of(lots.settle_ts), 0, N_MONTHS - 1)
    num = np.bincount(month, weights=net, minlength=N_MONTHS)
    den = np.bincount(month, weights=lots.cost, minlength=N_MONTHS)
    active = den > 0
    out[active] = num[active] / den[active]
    return out


def sharpe_monthly(series: np.ndarray) -> float:
    """Annualised Sharpe (x sqrt 12) of the finite monthly values; 0 below two or at zero spread."""
    x = series[np.isfinite(series)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return 0.0
    return float(x.mean() / x.std(ddof=1) * math.sqrt(12))


def dsr_pair(series: np.ndarray, trials: int) -> tuple[float, float]:
    """(full, normal) deflated Sharpe of a monthly series at `trials` (12 periods a year)."""
    x = series[np.isfinite(series)]
    if len(x) < 3:
        return 0.0, 0.0
    sharpe = sharpe_monthly(series)
    skew, kurt = return_moments(x)
    try:
        full = deflated_sharpe_full(sharpe, len(x), skew, kurt, trials, 12)
    except ValueError:
        full = 0.0
    normal = deflated_sharpe_full(sharpe, len(x), 0.0, 3.0, trials, 12)
    return float(full), float(normal)


def kish(lots: Lots) -> float:
    """Kish effective number of event clusters, weights = contracts per event."""
    if not len(lots):
        return 0.0
    sums: dict = defaultdict(float)
    for e, c in zip(lots.event, lots.contracts, strict=True):
        sums[e] += c
    w = np.array(list(sums.values()))
    return float(w.sum() ** 2 / (w**2).sum())


def year_of(ts: np.ndarray) -> np.ndarray:
    """UTC calendar year of each timestamp."""
    return np.array([datetime.fromtimestamp(float(t), UTC).year for t in ts], np.int64)


def lot_stats(lots: Lots, rng: np.random.Generator, *, stress: bool = False) -> dict:
    """Mean net per contract with the event-cluster interval, counts and return per dollar."""
    net = lots.net(stress)
    contracts = float(lots.contracts.sum())
    low, high, block = cluster_block_interval(lots, net, rng)
    events = len(set(lots.event.tolist())) if len(lots) else 0
    return {
        "lots": len(lots),
        "contracts": contracts,
        "events": events,
        "kish_events": kish(lots),
        "block": block,
        "mean_c": float(net.sum() / contracts * 100) if contracts else math.nan,
        "ci_low_c": low * 100,
        "ci_high_c": high * 100,
        "gross_c": float(lots.gross.sum() / contracts * 100) if contracts else math.nan,
        "fees_c": float((lots.taker_fee if stress else lots.maker_fee).sum() / contracts * 100)
        if contracts
        else math.nan,
        "return_per_dollar": float(net.sum() / lots.cost.sum()) if len(lots) else math.nan,
        "avg_price": float(lots.cost.sum() / contracts) if contracts else math.nan,
        "hit_rate": float((net > 0).mean()) if len(lots) else math.nan,
    }


def blocks_of(lots: Lots, spans=BLOCKS) -> dict:
    """Mean net per contract (cents) in each calendar span of settlement years."""
    if not len(lots):
        return {name: math.nan for name, _, _ in spans}
    years = year_of(lots.settle_ts)
    out = {}
    for name, first, last in spans:
        mask = (years >= first) & (years <= last)
        c = lots.contracts[mask].sum()
        out[name] = float(lots.net()[mask].sum() / c * 100) if c else math.nan
    return out


def passes(stats: dict[str, dict], blocks: dict) -> bool:
    """Spec pass rule: base interval low > 0, pessimistic mean > 0, >= 2 of 3 blocks > 0."""
    base, pess = stats["base"], stats["pessimistic"]
    positive = sum(1 for v in blocks.values() if np.isfinite(v) and v > 0)
    return bool(
        np.isfinite(base["ci_low_c"])
        and base["ci_low_c"] > 0
        and np.isfinite(pess["mean_c"])
        and pess["mean_c"] > 0
        and positive >= 2
    )


# -- controls ---------------------------------------------------------------------------------


MATCH_CC = 200  # price-matched random control: side price within 2 cents of the original


def random_fills(
    markets: list[Market],
    bids: list[Bid],
    picks,
    model: str,
    rng: np.random.Generator,
    *,
    matched: bool = False,
):
    """Random bids at the times (and lifetimes) of the admitted bids `picks`.

    For each admitted bid a market of the same trial universe that is open at the bid's
    start and prints after it is drawn uniformly (the original market included).

    - literal (`matched=False`, the pre-registered reading): a random side, and the bid
      rests at the original bid price. On a market whose side trades far below that price
      this pays far above the market, so the control mostly measures overpaying.
    - price-matched (`matched=True`, added after the first run and disclosed): only a side
      whose last print before the start is within `MATCH_CC` of the original reference
      price (bid + 1 cent) qualifies, and the bid rests one cent below that side's last
      print, as the policy would. Up to 256 draws; a bid with no qualifying draw is skipped.

    Returns `(pseudo bids, fill lists)` aligned for `lots_of`.
    """
    opens = np.array([m.open_ts + FIRST_HOUR for m in markets])
    lasts = np.array([m.ts[-1] if len(m.ts) else -np.inf for m in markets])
    by_open = np.argsort(opens, kind="stable")
    sorted_opens = opens[by_open]
    pseudo, fills = [], []
    for i in picks:
        b = bids[i]
        prefix = int(np.searchsorted(sorted_opens, b.start_ts, side="right"))
        if not prefix:
            continue
        # rejection sampling from the markets already open; uniform over the pool
        draws = by_open[rng.integers(0, prefix, size=256)]
        draws = draws[lasts[draws] > b.start_ts]
        choice = None
        for mi in draws:
            m = markets[int(mi)]
            if not matched:
                choice = (int(mi), 1 if rng.random() < 0.5 else -1, b.bid_cc)
                break
            last = int(np.searchsorted(m.ts, b.start_ts, side="right")) - 1
            if last < 0:
                continue
            sides = [1, -1] if rng.random() < 0.5 else [-1, 1]
            for side in sides:
                q = int(outcome_prices(m, side)[last])
                if abs(q - (b.bid_cc + TICK)) <= MATCH_CC and q - TICK > 0:
                    choice = (int(mi), side, q - TICK)
                    break
            if choice:
                break
        if choice is None:
            continue
        mi, side, bid_cc = choice
        m = markets[mi]
        lo = int(np.searchsorted(m.ts, b.start_ts, side="right"))
        hi = int(np.searchsorted(m.ts, b.end_ts, side="right"))
        window = slice(lo, hi)
        fl = simulate_fills(
            outcome_prices(m, side)[window], m.size[window], m.ts[window], bid_cc, model
        )
        pseudo.append(Bid(mi, b.listing, b.day, b.start_ts, b.end_ts, side, bid_cc, {}))
        fills.append(fl)
    return pseudo, fills


def taker_stats(lots: Lots, rng: np.random.Generator) -> dict:
    """The takers on the other side of every fill: -gross - taker fee, per contract."""
    if not len(lots):
        return {"mean_c": math.nan, "ci_low_c": math.nan, "ci_high_c": math.nan}
    net = -lots.gross - lots.taker_fee
    low, high, _ = cluster_block_interval(lots, net, rng)
    return {
        "mean_c": float(net.sum() / lots.contracts.sum() * 100),
        "ci_low_c": low * 100,
        "ci_high_c": high * 100,
        "contracts": float(lots.contracts.sum()),
    }


# -- loading ----------------------------------------------------------------------------------


def classify(series_meta: dict, events: dict, ticker: str, event: str) -> tuple[str, str]:
    """`(series ticker, category)`: the event's current series category, else the ticker
    prefix's series category, else the event's own (deprecated) category."""
    ev = events.get(event) or {}
    series = ev.get("series_ticker") or ""
    prefix = ticker.split("-", 1)[0]
    for name in (series, prefix):
        if name in series_meta and series_meta[name].get("category"):
            return series or prefix, series_meta[name]["category"]
    return series or prefix, ev.get("category") or ""


def load_universe(root: Path, fees: dict, exclude_series: frozenset[str] = frozenset()) -> dict:
    """Markets of the development window with category, outcome and eligibility reason.

    Returns `{ticker: row}`; `row["reason"]` is "" for an eligible market, otherwise why it
    is left out (missing row, not binary, opens before the window, closes after it, not
    settled, no settlement value, excluded single-name series). No prints are read here.
    """
    series_meta = {s["ticker"]: s for s in kh.read_json(root / "series.json", [])}
    events = {e["event_ticker"]: e for e in kh.read_jsonl(root / "events.jsonl")}
    start = kh.day_bounds(kh.DEV_START)[0]
    end = kh.window_end_ts()
    out = {}
    for m in kh.read_jsonl(root / "markets.jsonl"):
        ticker = m["ticker"]
        row = {"ticker": ticker, "reason": ""}
        out[ticker] = row
        if m.get("missing"):
            row["reason"] = "no market row"
            continue
        series, category = classify(series_meta, events, ticker, m.get("event_ticker") or "")
        open_ts, close_ts = kh.parse_ts(m.get("open_time")), kh.parse_ts(m.get("close_time"))
        row.update(
            event=m.get("event_ticker") or ticker,
            series=series,
            category=category,
            group=PRIMARY.get(category) or SECONDARY.get(category) or "",
            open_ts=open_ts,
            close_ts=close_ts,
            settle_ts=kh.parse_ts(m.get("settlement_ts")),
            value=m.get("settlement_value_dollars"),
            result=m.get("result"),
            maker_mult=maker_multiplier(fees, series, ticker),
        )
        if m.get("after_window") or close_ts is None or close_ts > end:
            row["reason"] = "closes after the window"
        elif open_ts is None or open_ts < start:
            row["reason"] = "opens before the window"
        elif m.get("market_type") != "binary":
            row["reason"] = "not binary"
        elif m.get("result") not in ("yes", "no") or row["value"] is None:
            row["reason"] = "no yes/no settlement"
        elif series in exclude_series or ticker.split("-", 1)[0] in exclude_series:
            row["reason"] = "single-name series"
        value = row["value"]
        if not row["reason"] and value is not None:  # the checks above exclude None
            row["value"] = float(value)
            if row["settle_ts"] is None:
                row["settle_ts"] = close_ts
    return out


def load_markets(root: Path, universe: dict, groups: set[str]) -> list[Market]:
    """Eligible markets of `groups` with their prints (ascending time), from the day files."""
    keep = {t: r for t, r in universe.items() if not r["reason"] and r.get("group") in groups}
    prints: dict[str, list] = defaultdict(list)
    for day in kh.days():
        for t in reversed(kh.read_day(root, day)):  # served newest first
            if t["ticker"] in keep:
                prints[t["ticker"]].append(
                    (
                        kh.parse_ts(t["created_time"]),
                        round(float(t["yes_price_dollars"]) * CC),
                        float(t["count_fp"]),
                        1.0 if t.get("taker_side") == "yes" else 0.0,
                    )
                )
    markets = []
    for ticker, rows in prints.items():
        r = keep[ticker]
        rows.sort(key=lambda row: row[0])  # stable: ties keep load order, carry no sequence
        arr = np.array(rows, float)
        inside = arr[:, 0] <= r["close_ts"]
        arr = arr[inside]
        if not len(arr):
            continue
        markets.append(
            Market(
                ticker,
                r["event"],
                r["series"],
                r["group"],
                r["open_ts"],
                r["close_ts"],
                r["settle_ts"],
                r["value"],
                r["maker_mult"],
                arr[:, 0].copy(),
                arr[:, 1].astype(np.int64),
                arr[:, 2].copy(),
                arr[:, 3] > 0.5,
            )
        )
    markets.sort(key=lambda m: (m.open_ts, m.ticker))
    return markets


def universe_counts(universe: dict) -> dict:
    """Eligible markets and events per category and close year, plus exclusion reasons."""
    markets: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    events: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    reasons: dict[str, int] = defaultdict(int)
    for r in universe.values():
        reasons[r["reason"] or "eligible"] += 1
        if r["reason"]:
            continue
        year = datetime.fromtimestamp(r["close_ts"], UTC).year
        category = r["category"] or "(none)"
        markets[category][year] += 1
        events[category][year].add(r["event"])
    table = {
        cat: {
            str(y): {"markets": n, "events": len(events[cat][y])} for y, n in sorted(years.items())
        }
        for cat, years in sorted(markets.items())
    }
    return {"categories": table, "reasons": dict(reasons)}


def write_json(path: Path, value) -> None:
    """Write JSON atomically; numpy scalars, sets and dates are converted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=_jsonable, allow_nan=True))
    tmp.replace(path)


def _jsonable(value):
    """`json.dumps` fallback for numpy scalars, sets and dates."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"not JSON serialisable: {type(value)}")


__all__ = [
    "MODELS",
    "SPORTS",
    "TRIALS",
    "Trial",
    "admit",
    "blocks_of",
    "candidate_bids",
    "cluster_block_interval",
    "dsr_pair",
    "fee",
    "load_markets",
    "load_universe",
    "lot_stats",
    "lots_of",
    "monthly_returns",
    "passes",
    "pbo",
    "random_fills",
    "simulate_fills",
    "taker_stats",
    "universe_counts",
]
