"""`hft trade --status`: per-stock state of paper runs from local files only.

Saved state keys are plain symbols (legacy runs, sleeve `"default"`) or `"sleeve/symbol"`
(sleeve runs, journals in `<run>/<sleeve>/`); every row carries its `sleeve`.

`run_summary` adds what the dashboard shows for a portfolio run: one row per sleeve (the
applied allocator weight, the sleeve's capital, its chain-linked return on that capital and
its open positions) and the latest allocation from `allocator.jsonl`. Everything is read from
saved state and journals; an unknown value is `None`, never zero.

Each stock row also carries the book's `role`: `"cash_yield"` for the book of a sleeve's
`cash_symbol` (a Treasury bill ETF holding idle sleeve capital, not a risk position), as the
portfolio runner records it in the journal's `start` row metadata, and `"risk"` for every
other book. A sleeve row's `positions` counts risk positions only.
"""

import json
import logging
import math
import re
from decimal import Decimal
from pathlib import Path

# A sleeve folder is a plain name (same rule as `hft.trading.broker.SLEEVE_NAME`).
SLEEVE_NAME = re.compile(r"[A-Za-z0-9_-]+")
# A journal is named <SYMBOL>-<run start ns>.jsonl (replays: <SYMBOL>-<YYYY-MM-DD>.jsonl);
# any other *.jsonl in a run folder (a backup, an export, `allocator.jsonl`) is not a
# journal and is skipped by every reader.
JOURNAL_NAME = re.compile(
    r"(?P<symbol>[A-Za-z0-9.]+)-(?P<start>[0-9]+|[0-9]{4}-[0-9]{2}-[0-9]{2})\.jsonl"
)
# The runners' own plain JSON-lines logs in a run folder: skipped without a warning.
RUN_LOGS = frozenset({"allocator.jsonl", "errors.jsonl"})
LOG = logging.getLogger(__name__)
# A book's role, from its journal's `start` row metadata (module docstring).
CASH_YIELD = "cash_yield"
RISK = "risk"


def start_role(row) -> str:
    """The role a journal's `start` row records: `CASH_YIELD`, else `RISK`."""
    metadata = row.get("metadata") if isinstance(row, dict) else None
    role = metadata.get("role") if isinstance(metadata, dict) else None
    return CASH_YIELD if role == CASH_YIELD else RISK


def journal_role(path: Path) -> str:
    """The role of the book a journal belongs to, read from its first (`start`) row only.

    An unreadable file or a first row that is not a `start` row reads as `RISK`.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            first = json.loads(handle.readline())
    except (OSError, ValueError):
        return RISK
    if not isinstance(first, dict) or first.get("event") != "start":
        return RISK
    return start_role(first)


def journal_symbol(path: Path) -> str:
    """The symbol of a journal named by `JOURNAL_NAME` (ValueError for any other name)."""
    match = JOURNAL_NAME.fullmatch(Path(path).name)
    if match is None:
        raise ValueError(f"not a journal name: {Path(path).name}")
    return match["symbol"]


def journal_paths(folder: Path, symbol: str | None = None, *, warn=None) -> list[Path]:
    """The journals directly in `folder` (of `symbol` only when given), sorted by name.

    Files that do not match `JOURNAL_NAME` are skipped; `warn(path)` is called for each
    (default: a log warning), except the runners' known plain logs (`RUN_LOGS`).
    """
    found = []
    for path in sorted(Path(folder).glob("*.jsonl")):
        match = JOURNAL_NAME.fullmatch(path.name)
        if match is None:
            if path.name not in RUN_LOGS:
                (warn or (lambda p: LOG.warning("skipped non-journal file %s", p.name)))(path)
            continue
        if symbol is None or match["symbol"] == symbol:
            found.append(path)
    return found


def _journals(log_dir: Path, symbol: str, sleeve: str | None = None):
    """The stock's journals, newest first (each restart of a run starts a new one).

    `sleeve` is None for the legacy layout (journals directly in the run directory).
    """
    folder = log_dir if sleeve is None else log_dir / sleeve
    return sorted(journal_paths(folder, symbol), key=lambda p: p.stat().st_mtime)[::-1]


def _last_equity_row(journals, tail):
    """The newest equity row of the stock's journals, or None."""
    from .command import tail_rows

    for rows in [tail] + [tail_rows(p) for p in journals[1:]]:
        for row in reversed(rows):
            if row.get("event") == "equity":
                return row
    return None


def _scan(root: Path, name: str):
    """(rows, weights, multiday): per-stock rows, the saved sleeve weights and the saved
    multi-day guards (`extra["portfolio"]["multiday"]`) of one run."""
    from .command import tail_rows

    state_dir, log_dir = root / ".state" / "trade" / name, root / "logs" / "trade" / name
    states = sorted(state_dir.glob("*.json"))
    if not states:
        return [], {}, {}
    state = json.loads(states[0].read_text())["state"]
    books = state["books"]
    portfolio = (state.get("extra") or {}).get("portfolio") or {}
    weights = portfolio.get("weights") or {}
    multiday = portfolio.get("multiday") or {}
    rows = []
    for key, book in books.items():
        sleeve, separator, symbol = key.rpartition("/")
        account, risk = book["account"], book["risk"]
        position, cash = Decimal(account["position"]), Decimal(account["cash"])
        budget = Decimal(account["initial_cash"])
        journals = _journals(log_dir, symbol, sleeve if separator else None)
        tail = tail_rows(journals[0]) if journals else []
        role = journal_role(journals[0]) if journals else RISK
        mark = _last_equity_row(journals, tail)
        equity = None if mark is None else Decimal(str(mark["equity"]))
        if equity is None:
            equity = cash if position == 0 else None  # a holding is never shown at zero
        status = "trading"
        if risk.get("halted"):
            status = f"halted ({risk['halted']})"
        elif any(r.get("event") == "finish" for r in tail[-3:]):
            status = "stopped"
        elif tail and tail[-1].get("event") == "gap":
            status = f"gap ({tail[-1].get('reason')})"
        rows.append(
            {
                "sleeve": sleeve if separator else "default",
                "symbol": symbol,
                "status": status,
                "budget": str(budget),
                "position": str(position.normalize()),
                "cash": str(cash.quantize(Decimal("0.01"))),
                "equity": None if equity is None else str(equity.quantize(Decimal("0.01"))),
                "profit": None
                if equity is None
                else str((equity - budget).quantize(Decimal("0.01"))),
                "pending": book["pending"] is not None,
                "updated_ns": tail[-1].get("wall_ns") if tail else None,
                "role": role,
            }
        )
    return rows, weights, multiday if isinstance(multiday, dict) else {}


def multiday_status(saved) -> dict[str, dict]:
    """Per sleeve: `halted` (the guard's reason, else None), `index` (the sleeve's return
    index), `halt_peak` (the peak the halt began at, else None) and `below_peak_pct` (the
    index versus that peak in percent points, else None), from the saved multi-day guards.

    A halt blocks only the sleeve's new entries (`hft.trading.multiday_guard`); it never
    sets a book's own `risk.halted`, so it is shown here. Unreadable entries are skipped.
    """
    result = {}
    for sleeve, entry in (saved or {}).items():
        try:
            guard = entry["guard"]
            index = Decimal(str(entry["index"]))
            peak = guard.get("halt_peak")
            peak = None if peak is None else Decimal(str(peak))
            halted = guard.get("halted")
        except (KeyError, TypeError, AttributeError, ArithmeticError, ValueError):
            continue
        below = None
        if halted and peak is not None and peak > 0:
            below = round(float((index / peak - 1) * 100), 2)
        result[sleeve] = {
            "halted": str(halted) if halted else None,
            "index": float(index),
            "halt_peak": None if peak is None else float(peak),
            "below_peak_pct": below,
        }
    return result


def load_multiday(root: Path, name: str) -> dict[str, dict]:
    """`multiday_status` of a run's saved state (empty without one)."""
    try:
        return multiday_status(_scan(root, name)[2])
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def stock_rows(root: Path, name: str):
    """Rows of per-stock status for one run, built from state and journal tails."""
    return _scan(root, name)[0]


def _weight(value):
    """A saved weight as a finite float, else None."""
    ok = type(value) in (int, float) and math.isfinite(value)
    return float(value) if ok else None


def _mark_rows(log_dir: Path, sleeve: str):
    """Every session-mark equity row of the sleeve's journals, oldest file first.

    The rows are the ones carrying `sleeve_capital` (written once per book at each session
    mark). A cheap text filter avoids parsing every journal line; the hash chain is not
    verified here (this view is read-only and the paper report verifies it), and a line cut
    short by a write in progress is skipped.
    """
    rows = []
    for path in journal_paths(log_dir / sleeve):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if '"sleeve_capital"' not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event") == "equity" and {"session", "symbol", "equity"} <= row.keys():
                rows.append(row)
    return rows


def sleeve_rows(root: Path, name: str, rows, weights, multiday=None):
    """One row per sleeve: `name`, `weight`, `budget`, `equity_pct`, `positions`, `halted`,
    `below_peak_pct`.

    `weight` is the applied allocator weight (None before any allocation). `budget` is the
    sleeve's capital at its newest session mark (the equity rows' `sleeve_capital`, the
    weight at that mark times the total budget), as dollars with cents; None until a mark
    exists. `equity_pct` is the sleeve's chain-linked return in percent points over its own
    capital, as defined in `hft.trading.sleeve_return` (the same number as the paper report;
    the construction of the multi-day guard's return index): None, never 0, when fewer than
    two marks exist or the return is otherwise unavailable. A book's own budget is the
    sleeve's whole capital, so a percent per book would overstate. `positions` counts the
    sleeve's risk books that hold shares in the saved state (a cash-yield holding is not a
    risk position; its stock row says `role` "cash_yield"). `halted` is the multi-day guard's
    halt reason (None when not halted or without a guard) and `below_peak_pct` the return
    index versus the peak the halt began at (`multiday_status` of the saved `multiday`).
    Legacy runs (only sleeve `default`) have no sleeve rows.
    """
    from .sleeve_return import chained_return, sleeve_marks

    log_dir = root / "logs" / "trade" / name
    names = {r["sleeve"] for r in rows if r["sleeve"] != "default"}
    names |= {n for n in weights if isinstance(n, str)}
    guards = multiday_status(multiday)
    result = []
    for sleeve in sorted(names):
        own = [r for r in rows if r["sleeve"] == sleeve]
        marks = sleeve_marks(_mark_rows(log_dir, sleeve)) if SLEEVE_NAME.fullmatch(sleeve) else []
        change = chained_return(marks)
        result.append(
            {
                "name": sleeve,
                "weight": _weight(weights.get(sleeve)),
                "budget": str(marks[-1].capital.quantize(Decimal("0.01"))) if marks else None,
                "equity_pct": None if change is None else round(float(change * 100), 2),
                "positions": sum(
                    Decimal(r["position"]) != 0 for r in own if r.get("role") != CASH_YIELD
                ),
                "halted": guards.get(sleeve, {}).get("halted"),
                "below_peak_pct": guards.get(sleeve, {}).get("below_peak_pct"),
            }
        )
    return result


def allocator_summary(root: Path, name: str):
    """`{last_session, reasons}` of the newest allocation, or None without a readable one."""
    path = root / "logs" / "trade" / name / "allocator.jsonl"
    last = None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a write cut short by a crash
        if isinstance(row, dict) and isinstance(row.get("session"), str):
            last = row
    if last is None:
        return None
    reasons = last.get("reasons")
    return {
        "last_session": last["session"],
        "reasons": reasons if isinstance(reasons, dict) else {},
    }


def run_summary(root: Path, name: str):
    """What the dashboard shows for one run: stocks, sleeves and the latest allocation."""
    rows, weights, multiday = _scan(root, name)
    return {
        "name": name,
        "stocks": rows,
        "sleeves": sleeve_rows(root, name, rows, weights, multiday),
        "allocator": allocator_summary(root, name),
    }


def format_status(root: Path, name=None):
    runs = [name] if name else sorted(p.name for p in (root / ".state" / "trade").glob("*"))
    if not runs:
        return "no paper trading runs yet; start one with: hft trade --paper --symbols NVDA=200 ..."
    lines = []
    for run in runs:
        rows = stock_rows(root, run)
        lines.append(f"run {run}")
        if not rows:
            lines.append("  (no saved state)")
            continue
        sleeved = any(r["sleeve"] != "default" for r in rows)
        label = f"  {'sleeve':<10}" if sleeved else ""
        lines.append(
            f"{label}  symbol  status            budget    position      equity     profit  order"
        )
        for r in rows:
            prefix = f"  {r['sleeve']:<10}" if sleeved else ""
            lines.append(
                f"{prefix}  {r['symbol']:<7} {r['status']:<16} {r['budget']:>8} "
                f"{r['position']:>11} "
                f"{r['equity'] or 'n/a':>11} {r['profit'] or 'n/a':>10}  "
                f"{'open' if r['pending'] else '-'}"
                + ("  cash yield" if r.get("role") == CASH_YIELD else "")
            )
    return "\n".join(lines)
