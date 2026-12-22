"""`hft trade --status`: per-stock state of paper runs from local files only.

Saved state keys are plain symbols (legacy runs, sleeve `"default"`) or `"sleeve/symbol"`
(sleeve runs, journals in `<run>/<sleeve>/`); every row carries its `sleeve`.

`run_summary` adds what the dashboard shows for a portfolio run: one row per sleeve (the
applied allocator weight, the sleeve's capital, its profit as a percent of that capital and
its open positions) and the latest allocation from `allocator.jsonl`. Everything is read from
saved state and journals; an unknown value is `None`, never zero.
"""

import json
import math
from decimal import Decimal
from pathlib import Path


def _journals(log_dir: Path, symbol: str, sleeve: str | None = None):
    """The stock's journals, newest first (each restart of a run starts a new one).

    `sleeve` is None for the legacy layout (journals directly in the run directory).
    """
    folder = log_dir if sleeve is None else log_dir / sleeve
    return sorted(folder.glob(f"{symbol}-*.jsonl"), key=lambda p: p.stat().st_mtime)[::-1]


def _last_equity_row(journals, tail):
    """The newest equity row of the stock's journals, or None."""
    from .command import tail_rows

    for rows in [tail] + [tail_rows(p) for p in journals[1:]]:
        for row in reversed(rows):
            if row.get("event") == "equity":
                return row
    return None


def _scan(root: Path, name: str):
    """(rows, marks, weights): per-stock rows, each book's latest mark, saved sleeve weights.

    `marks` maps `(sleeve, symbol)` to the book's newest equity row (a dict) so that the
    sleeve summary needs no second read of the journals.
    """
    from .command import tail_rows

    state_dir, log_dir = root / ".state" / "trade" / name, root / "logs" / "trade" / name
    states = sorted(state_dir.glob("*.json"))
    if not states:
        return [], {}, {}
    state = json.loads(states[0].read_text())["state"]
    books = state["books"]
    weights = ((state.get("extra") or {}).get("portfolio") or {}).get("weights") or {}
    rows, marks = [], {}
    for key, book in books.items():
        sleeve, separator, symbol = key.rpartition("/")
        account, risk = book["account"], book["risk"]
        position, cash = Decimal(account["position"]), Decimal(account["cash"])
        budget = Decimal(account["initial_cash"])
        journals = _journals(log_dir, symbol, sleeve if separator else None)
        tail = tail_rows(journals[0]) if journals else []
        mark = _last_equity_row(journals, tail)
        marks[(sleeve if separator else "default", symbol)] = mark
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
            }
        )
    return rows, marks, weights


def stock_rows(root: Path, name: str):
    """Rows of per-stock status for one run, built from state and journal tails."""
    return _scan(root, name)[0]


def _weight(value):
    """A saved weight as a finite float, else None."""
    ok = type(value) in (int, float) and math.isfinite(value)
    return float(value) if ok else None


def sleeve_rows(rows, marks, weights):
    """One row per sleeve: `name`, `weight`, `budget`, `equity_pct`, `positions`.

    `weight` is the applied allocator weight (None before any allocation). `budget` is the
    sleeve's capital at its newest session mark (the equity rows' `sleeve_capital`, which is
    the weight at that mark times the total budget), as dollars with cents, and None until
    a mark exists. `equity_pct` is the sleeve's profit over that capital in percent points:
    a flat book's profit is its cash minus its starting cash, a held book's is its latest
    equity row minus its starting cash. A book's budget is the sleeve's whole capital,
    so a percent on a single book would overstate. It is None when the capital is unknown
    or zero, or when a holding has no mark, never 0. Legacy runs (only sleeve `default`)
    have no sleeve rows.
    """
    names = {r["sleeve"] for r in rows if r["sleeve"] != "default"}
    names |= {n for n in weights if isinstance(n, str)}
    result = []
    for sleeve in sorted(names):
        own = [r for r in rows if r["sleeve"] == sleeve]
        capital = None
        newest = ""
        for row in own:
            mark = marks.get((sleeve, row["symbol"]))
            if mark and "sleeve_capital" in mark and str(mark.get("session", "")) >= newest:
                newest, capital = str(mark.get("session", "")), Decimal(str(mark["sleeve_capital"]))
        profit = Decimal(0)
        for row in own:
            if Decimal(row["position"]) == 0:
                profit += Decimal(row["cash"]) - Decimal(row["budget"])
            elif row["profit"] is None:
                profit = None
                break
            else:
                profit += Decimal(row["profit"])
        known = capital is not None and capital > 0 and profit is not None
        result.append(
            {
                "name": sleeve,
                "weight": _weight(weights.get(sleeve)),
                "budget": None if capital is None else str(capital.quantize(Decimal("0.01"))),
                "equity_pct": round(float(profit / capital * 100), 2) if known else None,
                "positions": sum(Decimal(r["position"]) != 0 for r in own),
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
    rows, marks, weights = _scan(root, name)
    return {
        "name": name,
        "stocks": rows,
        "sleeves": sleeve_rows(rows, marks, weights),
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
            )
    return "\n".join(lines)
