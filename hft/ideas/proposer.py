"""Ledger-driven proposer: choose the next untried idea variants to run.

The idea ledger (`docs/research/idea-ledger.md`) records every idea ever tried. This
module reads it back (`parse_ledger`) and proposes new `IdeaSpec`s that are not in it
(`propose`). Only the parameter values listed in `hft.ideas.signals.SPACES`, the holds
passed in, and the registered signal families are ever proposed, so the multiple-testing
space stays the one fixed in docs/specs/2026-12-22-idea-loop-signals-preregistration.md.

A batch of `count` specs is split in thirds:

- neighbours: one parameter (or the hold) of one of the five seed rows (see below) moved
  to an adjacent value of its candidate list (an off-grid value is snapped to the nearest
  grid values on either side, and unmoved off-grid values to the nearest grid value);
- regime composites: `regime` specs, an inner family with parameters from that family's
  own space, gated by a `window` from the regime space;
- random untried specs: each draw picks a family uniformly among the families that still
  have untried specs (never `always`), then a spec uniformly among that family's untried
  specs. Drawing the family first matters: 192 of the 288 specs are `regime` wrappers, so
  a draw uniform over specs would propose `regime` about two times in three.

The seed rows are the five best development-split rows by annualised Sharpe ratio among
those with positive excess over equal-weight holding (`excess_bp > 0`); fewer than five
such rows are topped up with the remaining development rows by Sharpe ratio. The Sharpe
ratio, not the lower confidence end in bp per trade, ranks rows because bp per trade grows
with the hold, so ranking by it favours the longest hold mechanically. Beta is available
through the fallback sleeve, so exploration favours rows with positive excess.

`families` restricts every third to specs whose signal is one of the named families (a
`regime` spec counts as the `regime` family, whatever its inner signal).

When `count` is not divisible by three the remainder goes to the random third. A third
with too few untried candidates is topped up from the others. The search is deterministic
for a given ledger, seed, `holds` and `families`, and it never returns a spec whose key
(signal, parameters, hold, whatever the split or name) is already in the ledger or already
in the batch. If fewer than `count` untried specs exist it returns all of them.

Ledger `params` cells are `key=value` pairs joined by ", " (see `harness.params_cell`);
values are coerced to int, float or str, and a nested dict (a regime row's `inner_params`)
is written as compact JSON with sorted keys, which `parse_ledger` reads back into a dict.
Sleeve rows (`signal = sleeve`) carry their own units in each cell, so they are parsed
leniently: `params` is empty, and the numeric fields hold the first number of their cell
(for the interval, its lower end), in the row's own units. They never seed neighbours.
"""

import copy
import itertools
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..ml.rule_tests import SPLITS
from .harness import LEDGER_COLUMNS, IdeaSpec, param_value
from .signals import SPACES, SPRINT_FAMILIES

DEFAULT_HOLDS = (1, 5, 21)
TOP_ROWS = 5  # how many best ledger rows seed the neighbour third
# Families that are references, not ideas: the harness still runs them (buy-and-hold is the
# yardstick), but the proposer never spends a trial on them. The idea sprint's Family A
# signals are here too: that pre-registration fixes their 17 variants, so the loop must not
# add its own trials on them.
NOT_PROPOSED = ("always", *SPRINT_FAMILIES)
SLEEVE = "sleeve"

_CELL_SPLIT = re.compile(r"(?<!\\)\|")
_DATE_ROW = re.compile(r"^\|\s*\d{4}-\d{2}-\d{2}\s*\|")
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_INT = re.compile(r"[+-]?\d+")
_BROAD_MARKER = re.compile(r"\s*\[broad:[A-Za-z0-9-]*\]")  # "momentum development [broad:sp500]"
_SPLIT_MARKER = re.compile(r"\[([A-Za-z]+)\]\s*$")  # "momentum 252 [holdout]"


@dataclass(frozen=True)
class LedgerRow:
    """One ledger table row. Statistics are in the row's own units for sleeve rows."""

    date: str
    idea: str
    signal: str  # a registered family, or "sleeve"
    params: dict
    hold: int
    split: str  # "development" unless the idea name says another split
    n: int
    net_bp: float
    ci_low_bp: float
    net_bp_3x: float
    dsr: float
    verdict: str
    excess_bp: float = math.nan  # net minus the cost-free equal-weight benchmark
    sharpe: float = math.nan  # annualised Sharpe ratio of the entry-day cohort returns
    broad: bool = False  # run on a broad symbols file, not the ML universe


def _normalise(value: object) -> object:
    """JSON-able canonical form: dicts keep sorted keys, integral floats become ints."""
    if isinstance(value, dict):
        return {str(k): _normalise(v) for k, v in sorted(value.items())}
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isfinite(value) and value == int(value):
        return int(value)
    return value


def _key(signal: str, params: dict, hold: int) -> str:
    return json.dumps(
        {"signal": signal, "params": _normalise(params), "hold": _normalise(hold)},
        sort_keys=True,
        separators=(",", ":"),
    )


def spec_key(spec: IdeaSpec) -> str:
    """Canonical identity of an idea: signal, parameters (sorted, nested dicts too) and hold.

    Numbers are normalised so `1 == 1.0`. The name, split and symbols are not part of it.
    """
    return _key(spec.signal, spec.params, spec.hold)


def _first_number(text: str) -> float:
    match = _NUMBER.search(text)
    return float(match.group()) if match else math.nan


def _int_cell(text: str, default: int) -> int:
    match = _INT.fullmatch(text.strip())
    return int(match.group()) if match else default


def _coerce(text: str) -> object:
    """A parameter value from its cell text: int, float, JSON dict or the string itself."""
    text = text.strip()
    if text.startswith("{"):
        return json.loads(text)
    if _INT.fullmatch(text):
        return int(text)
    if _NUMBER.fullmatch(text):
        return float(text)
    return text


def _split_top_level(text: str) -> list[str]:
    """Split on ", " outside braces (a JSON dict value contains commas, never ", ")."""
    parts: list[str] = []
    depth, start = 0, 0
    for i, ch in enumerate(text):
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        elif ch == "," and depth == 0 and text[i + 1 : i + 2] == " ":
            parts.append(text[start:i])
            start = i + 2
    parts.append(text[start:])
    return parts


def _parse_params(cell: str) -> dict:
    cell = cell.strip()
    if cell in ("", "-"):
        return {}
    params: dict = {}
    for part in _split_top_level(cell):
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"params cell part {part!r} is not key=value")
        params[key.strip()] = _coerce(value)
    return params


def _split_of(idea: str) -> str:
    """The split an idea ran on: the ledger records it only through the idea name.

    `scripts/try_idea.py` appends a ` [<split>]` marker to the name of every run off the
    development split; that marker wins. Older rows carry no marker, so a split name as a
    whole word of the idea name is the fallback.
    """
    idea = _BROAD_MARKER.sub("", idea)  # its stem may hold split words such as "test"
    marker = _SPLIT_MARKER.search(idea)
    if marker and marker.group(1).lower() in SPLITS:
        return marker.group(1).lower()
    words = set(re.findall(r"[a-z]+", idea.lower()))
    return next((name for name in SPLITS if name in words), "development")


def _parse_row(line: str, number: int) -> LedgerRow:
    cells = [c.strip().replace("\\|", "|") for c in _CELL_SPLIT.split(line.strip())[1:-1]]
    if len(cells) != len(LEDGER_COLUMNS):
        raise ValueError(
            f"ledger line {number}: {len(cells)} cells, expected {len(LEDGER_COLUMNS)}"
        )
    date, idea, signal, params, hold, n, net, ci, _share, net3, excess, sharpe, dsr, verdict = cells
    sleeve = signal == SLEEVE
    # A sleeve interval cell reads "95%/day: a .. b bp"; the lower end is the first number
    # after the colon. A rule row's reads "a to b".
    ci_low = _first_number(ci.split(":", 1)[1] if sleeve and ":" in ci else ci)
    return LedgerRow(
        date=date,
        idea=idea,
        signal=signal,
        params={} if sleeve else _parse_params(params),
        hold=_int_cell(hold, 1),
        split=_split_of(idea),
        n=_int_cell(n, 0),
        net_bp=_first_number(net),
        ci_low_bp=ci_low,
        net_bp_3x=_first_number(net3),
        dsr=_first_number(dsr),
        verdict=verdict,
        excess_bp=_first_number(excess),
        sharpe=_first_number(sharpe),
        broad=bool(_BROAD_MARKER.search(idea)),
    )


def parse_ledger(path: Path) -> list[LedgerRow]:
    """Every data row of the idea ledger at `path`, in file order (empty if it is missing).

    Raises `ValueError`, naming the line, for a dated row that does not have the ledger's
    columns or whose `params` cell is not `key=value` pairs.
    """
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if _DATE_ROW.match(line):
            rows.append(_parse_row(line, number))
    return rows


def _spec_name(signal: str, params: dict, hold: int) -> str:
    pairs = " ".join(f"{k}={param_value(v)}" for k, v in sorted(params.items()))
    return f"{signal} {pairs} hold={hold}" if pairs else f"{signal} hold={hold}"


def _family_params(signal: str) -> list[dict]:
    """Every parameter dict of a non-regime family, from its candidate lists."""
    space = SPACES[signal]
    names = sorted(space)
    return [dict(zip(names, values)) for values in itertools.product(*(space[n] for n in names))]


def candidate_space(holds: tuple[int, ...] = DEFAULT_HOLDS) -> list[tuple[str, dict, int]]:
    """Every `(signal, params, hold)` the loop may propose, in a fixed order.

    The holding reference (`NOT_PROPOSED`) is left out.

    A regime spec pairs each `inner` family of `SPACES["regime"]["inner"]` and each of its
    own parameter dicts with each regime `window`.
    """
    out: list[tuple[str, dict, int]] = []
    for signal in SPACES:
        if signal == "regime" or signal in NOT_PROPOSED:
            continue
        out += [(signal, p, h) for p in _family_params(signal) for h in holds]
    regime = SPACES["regime"]
    for inner in regime["inner"]:
        for inner_params, window in itertools.product(_family_params(inner), regime["window"]):
            params = {"inner": inner, "inner_params": inner_params, "window": window}
            out += [("regime", params, h) for h in holds]
    return out


def _adjacent(value: object, options: list) -> list:
    """The candidates next to `value` in the sorted `options` (the nearest on each side).

    A value off the grid (a ledger row from before the space was fixed) is snapped this
    way: its neighbours are the nearest grid values below and above it, never the value
    itself, so a proposed value is always one of `options`.
    """
    try:
        ordered = sorted(options)
        below = [o for o in ordered if o < value]  # type: ignore[operator]
        above = [o for o in ordered if o > value]  # type: ignore[operator]
    except TypeError:
        return []
    return ([below[-1]] if below else []) + ([above[0]] if above else [])


def _nearest(value: object, options: list) -> object:
    """The grid value nearest `value` (the lower one on a tie); `value` if not a number."""
    if isinstance(value, bool) or not isinstance(value, int | float) or value in options:
        return value
    try:
        return min(sorted(options), key=lambda o: abs(o - value))
    except TypeError:
        return value


def _snap(signal: str, params: dict, hold: int, holds: tuple[int, ...]):
    """`params` and `hold` with every off-grid number moved to its nearest grid value."""
    space = SPACES.get(signal, {})
    out = {k: _nearest(v, space[k]) if k in space else v for k, v in params.items()}
    inner = params.get("inner")
    if signal == "regime" and isinstance(params.get("inner_params"), dict) and inner in SPACES:
        inner_space = SPACES[inner]
        out["inner_params"] = {
            k: _nearest(v, inner_space[k]) if k in inner_space else v
            for k, v in params["inner_params"].items()
        }
    return signal, out, _nearest(hold, list(holds))


def _row_neighbours(row: LedgerRow, holds: tuple[int, ...]) -> list[tuple[str, dict, int]]:
    """Specs one step from `row`: one parameter or the hold moved to an adjacent value."""
    out: list[tuple[str, dict, int]] = []
    if row.signal == "regime":
        inner = row.params.get("inner")
        inner_params = row.params.get("inner_params")
        if inner in SPACES and isinstance(inner_params, dict):
            for name, options in SPACES[inner].items():
                if name in inner_params:
                    for value in _adjacent(inner_params[name], options):
                        moved = {**row.params, "inner_params": {**inner_params, name: value}}
                        out.append(("regime", moved, row.hold))
        if "window" in row.params:
            for value in _adjacent(row.params["window"], SPACES["regime"]["window"]):
                out.append(("regime", {**row.params, "window": value}, row.hold))
    elif row.signal in SPACES:
        for name, options in SPACES[row.signal].items():
            if name in row.params:
                for value in _adjacent(row.params[name], options):
                    out.append((row.signal, {**row.params, name: value}, row.hold))
    out += [(row.signal, row.params, h) for h in _adjacent(row.hold, list(holds))]
    # The parameters a neighbour leaves unmoved snap to the grid too, so every proposal is
    # a spec of the pre-registered space even when the seed row is off-grid.
    return [_snap(*c, holds) for c in out]


def rank_rows(rows: list[LedgerRow]) -> list[LedgerRow]:
    """`rows` with a finite Sharpe ratio, best first: positive excess before the rest.

    Within each group rows are ranked by annualised Sharpe ratio (highest first); a NaN
    excess is not positive. Ties keep the input order.
    """
    by_sharpe = sorted((r for r in rows if math.isfinite(r.sharpe)), key=lambda r: -r.sharpe)
    positive = [r for r in by_sharpe if r.excess_bp > 0]
    return positive + [r for r in by_sharpe if not r.excess_bp > 0]


def seed_rows(ledger: list[LedgerRow]) -> list[LedgerRow]:
    """The (up to) `TOP_ROWS` ledger rows whose neighbours the proposer explores.

    Development-split rule rows only, ranked by `rank_rows`: rows with `excess_bp > 0`
    first by Sharpe ratio, then the others by Sharpe ratio. Ties keep file order.
    """
    rule_rows = [
        r
        for r in ledger
        if r.signal in SPACES
        and r.signal not in NOT_PROPOSED
        and r.split == "development"
        and not r.broad  # a broad-universe result says nothing about the 68-name neighbours
    ]
    return rank_rows(rule_rows)[:TOP_ROWS]


def proposable_families() -> tuple[str, ...]:
    """The signal families the proposer may spend trials on, in `SPACES` order."""
    return tuple(f for f in SPACES if f not in NOT_PROPOSED)


def _check_families(families: tuple[str, ...] | None) -> tuple[str, ...]:
    if families is None:
        return proposable_families()
    families = tuple(families)
    if not families:
        raise ValueError("families must name at least one family")
    unknown = [f for f in families if f not in proposable_families()]
    if unknown:
        raise ValueError(
            f"families not proposable: {unknown}; choose from {list(proposable_families())}"
        )
    return families


def propose(
    ledger: list[LedgerRow],
    *,
    count: int,
    seed: int,
    holds: tuple[int, ...] = DEFAULT_HOLDS,
    families: tuple[str, ...] | None = None,
) -> list[IdeaSpec]:
    """Up to `count` untried development-split specs: thirds neighbours, composites, random.

    Only development-split ledger rows seed neighbours, so holdout results never steer
    development candidates; the duplicate check covers rows of every split. `families`
    (default: every proposable family) restricts all three thirds; an unknown family, or
    the `always` reference, raises `ValueError`. See the module docstring for the rules.
    Deterministic for a given `ledger`, `seed`, `holds` and `families`.
    """
    if count < 0:
        raise ValueError("count must not be negative")
    allowed = _check_families(families)
    rng = np.random.default_rng(seed)
    space = [c for c in candidate_space(holds) if c[0] in allowed]
    # Broad-universe rows do not block the same spec on the ML universe.
    seen = {_key(r.signal, r.params, r.hold) for r in ledger if not r.broad}

    top = seed_rows(ledger)
    neighbours = [c for row in top for c in _row_neighbours(row, holds) if c[0] in allowed]
    composites = [c for c in space if c[0] == "regime"]
    third = count // 3
    shuffled = [
        [c[i] for i in rng.permutation(len(c))] if c else [] for c in (neighbours, composites)
    ]
    # The random third: one shuffled queue per family; a draw picks a family uniformly
    # among those with an untried spec left, then that family's next untried spec.
    queues: dict[str, list[tuple[str, dict, int]]] = {}
    for cand in space:
        queues.setdefault(cand[0], []).append(cand)
    queues = {f: [q[i] for i in rng.permutation(len(q))] for f, q in sorted(queues.items())}
    limits = [third, third, count - 2 * third]

    chosen: list[tuple[str, dict, int]] = []

    def take(pool: list[tuple[str, dict, int]], limit: int) -> None:
        taken = 0
        for cand in pool:
            if taken >= limit or len(chosen) >= count:
                return
            key = _key(*cand)
            if key not in seen:
                seen.add(key)
                chosen.append(cand)
                taken += 1

    def take_random(limit: int) -> None:
        for _ in range(limit):
            if len(chosen) >= count:
                return
            for queue in queues.values():  # drop specs already tried or already chosen
                while queue and _key(*queue[0]) in seen:
                    queue.pop(0)
            open_families = [f for f, q in queues.items() if q]
            if not open_families:
                return
            cand = queues[open_families[int(rng.integers(len(open_families)))]].pop(0)
            seen.add(_key(*cand))
            chosen.append(cand)

    take(shuffled[0], limits[0])
    take(shuffled[1], limits[1])
    take_random(limits[2])
    take_random(count - len(chosen))
    take(shuffled[0], count - len(chosen))
    take(shuffled[1], count - len(chosen))
    return [
        IdeaSpec(
            name=_spec_name(*c),
            signal=c[0],
            params=copy.deepcopy(c[1]),
            hold=c[2],
            split="development",
        )
        for c in chosen
    ]
