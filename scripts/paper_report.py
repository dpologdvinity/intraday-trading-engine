"""Summarize a paper run's completed trades from its hash-chained journals.

Reads `logs/trade/<run>/<SYMBOL>-<start_ns>.jsonl` (every restart of the run writes
a new file) and, for runs with several sleeves (strategies sharing one account),
`logs/trade/<run>/<sleeve>/<SYMBOL>-<start_ns>.jsonl`; the first layout is sleeve
"default". It verifies each hash chain, and reports per-stock and per-day results
from the broker fills recorded there, plus per-sleeve totals when there are several. For a
portfolio run it also reads `allocator.jsonl` (the run folder's plain JSON-lines allocation
log, not a journal) and the equity rows' `sleeve_capital`, and reports percent on each
sleeve's own capital, the allocator weight history and net percent per month.
Paper fills are simulated by the broker and rule-strategy runs never count as graduation
evidence.

    .venv/bin/python scripts/paper_report.py --run overnight
    .venv/bin/python scripts/paper_report.py --run news-picks --markdown docs/news-picks-forward.md
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.calendar import calendar_from_records, session_at
from hft.logs import iter_log

NEW_YORK = ZoneInfo("America/New_York")
DEFAULT_SLEEVE = "default"
# Same rule as `hft.trading.broker.SLEEVE_NAME`: a sleeve folder is a plain name.
SLEEVE_NAME = re.compile(r"[A-Za-z0-9_-]+")
# The portfolio runner's allocation log sits in the run folder next to the sleeve folders;
# it is plain JSON lines (no hash chain), so it is not a journal.
ALLOCATOR_LOG = "allocator.jsonl"


def journal_files(log_dir):
    """(sleeve, symbol, path) of every journal: legacy files first, then one folder per sleeve.

    A subfolder counts as a sleeve only when its name is a valid sleeve name and it holds
    journals, so a stray backup folder cannot add a sleeve to a legacy run's report.
    """
    log_dir = Path(log_dir)
    files = [
        (DEFAULT_SLEEVE, path.name.split("-")[0], path)
        for path in log_dir.glob("*.jsonl")
        if path.name != ALLOCATOR_LOG
    ]
    folders = sorted(p for p in log_dir.iterdir() if p.is_dir()) if log_dir.is_dir() else []
    for folder in folders:
        if SLEEVE_NAME.fullmatch(folder.name):
            files += [(folder.name, p.name.split("-")[0], p) for p in folder.glob("*.jsonl")]
    return sorted(files, key=lambda f: (f[2].parent != log_dir, str(f[2])))


def load_trades(log_dir):
    trades, seen = [], set()
    for sleeve, symbol, path in journal_files(log_dir):
        for row in iter_log(path):  # raises on a broken hash chain
            if row.get("event") != "trade":
                continue
            key = (sleeve, symbol, row["entry_ns"], row["exit_ns"])
            if key in seen:
                continue
            seen.add(key)
            trades.append(
                {
                    "sleeve": sleeve,
                    "symbol": symbol,
                    "entry_ns": row["entry_ns"],
                    "exit_ns": row["exit_ns"],
                    "pnl": Decimal(str(row["pnl"])),
                    "notional": Decimal(str(row["opening_notional"])),
                }
            )
    return trades


def load_allocations(log_dir):
    """Rows of `allocator.jsonl` in order; [] without the file.

    A line that is not a JSON object (a write cut short by a crash) is skipped.
    """
    path = Path(log_dir) / ALLOCATOR_LOG
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and "session" in row:
            rows.append(row)
    return rows


def load_capitals(log_dir):
    """{sleeve: {session: capital}} from the equity rows that carry `sleeve_capital`.

    The portfolio runner journals the sleeve's allocator capital (applied weight x total
    budget) on each book's equity row at every session mark; the books of one sleeve repeat
    the same value, so each (sleeve, session) is kept once.
    """
    capitals = defaultdict(dict)
    for sleeve, _, path in journal_files(log_dir):
        for row in iter_log(path):
            if row.get("event") == "equity" and "sleeve_capital" in row and "session" in row:
                capitals[sleeve][row["session"]] = Decimal(str(row["sleeve_capital"]))
    return dict(capitals)


def load_sessions(log_dir, windows=()):
    """{day: {"picks": [...], "sleeve_picks": {sleeve: [...]}, "fills": {(sleeve, symbol):
    [(signed quantity, price)]}}} for every day on which the run was running.

    `picks` is the latest picks row of any sleeve; `sleeve_picks` keeps each sleeve's own.

    With exchange session windows, only a journal row written during a session marks
    that session as running: a restart after the close (the machine was off all day)
    must not hide a missed session. Without windows, any row marks its New York day.
    """
    sessions = defaultdict(lambda: {"picks": None, "sleeve_picks": {}, "fills": defaultdict(list)})
    seen = set()
    for sleeve, symbol, path in journal_files(log_dir):
        for row in iter_log(path):
            if not windows:
                sessions[exit_day(row["wall_ns"])]  # any row marks the day as running
            elif window := session_at(windows, row["wall_ns"]):
                sessions[window.session_id]  # a row during the session marks it as running
            if row.get("event") == "picks":
                sessions[row["session"]]["picks"] = row["picks"]
                sessions[row["session"]]["sleeve_picks"][sleeve] = row["picks"]
            elif row.get("event") == "fill":
                execution = row["execution"]
                if execution["execution_id"] in seen:
                    continue
                seen.add(execution["execution_id"])
                day = exit_day(execution["timestamp_ns"])
                sessions[day]["fills"][(sleeve, symbol)].append(
                    (Decimal(str(execution["signed_quantity"])), Decimal(str(execution["price"])))
                )
    return sessions


def load_open_lots(log_dir):
    """Positions still held, rebuilt from the journals' fills and latest equity rows.

    A hold-the-month run has no completed trade for weeks, so the trade list alone reads as
    "no activity". Per stock this walks every fill once (duplicates from restarts are
    dropped by execution id) in time order: the open lot starts when the held quantity
    last rose from zero, its entry price is the average buy price since then, and its mark
    comes from the stock's newest equity row, (equity - cash) / position. After a split
    the equity row's quantity is the broker's, so cost is spread over that quantity.
    """
    fills, marks, seen = defaultdict(list), {}, set()
    for sleeve, symbol, path in journal_files(log_dir):
        key = (sleeve, symbol)
        for row in iter_log(path):
            if row.get("event") == "fill":
                execution = row["execution"]
                if execution["execution_id"] not in seen:
                    seen.add(execution["execution_id"])
                    fills[key].append(
                        (
                            execution["timestamp_ns"],
                            Decimal(str(execution["signed_quantity"])),
                            Decimal(str(execution["price"])),
                        )
                    )
            elif row.get("event") == "equity" and Decimal(str(row["position"])) > 0:
                if key not in marks or row["wall_ns"] >= marks[key][0]:
                    equity, cash, position = (
                        Decimal(str(row[k])) for k in ("equity", "cash", "position")
                    )
                    marks[key] = (row["wall_ns"], position, (equity - cash) / position)
    lots = []
    for (sleeve, symbol), rows in sorted(fills.items()):
        held, cost, entered_ns, last_ns = Decimal(0), Decimal(0), 0, 0
        for stamp, quantity, price in sorted(rows):
            if quantity > 0:
                if held == 0:
                    cost, entered_ns = Decimal(0), stamp
                cost += quantity * price
                held += quantity
            elif held > 0:
                cost -= cost * (-quantity) / held  # a sale removes its share of the cost
                held += quantity
            last_ns = stamp
        if held <= 0:
            continue
        mark_ns, mark_quantity, mark = marks.get((sleeve, symbol), (0, None, None))
        if mark is not None and mark_ns >= last_ns:  # an equity row newer than the last fill
            held = mark_quantity
        else:
            mark = None
        entry = cost / held
        lots.append(
            {
                "sleeve": sleeve,
                "symbol": symbol,
                "entered": exit_day(entered_ns),
                "quantity": held,
                "entry_price": entry,
                "mark": mark,
                "marked": exit_day(mark_ns) if mark is not None else None,
                "pnl": held * (mark - entry) if mark is not None else None,
                "pct": float((mark / entry - 1) * 100) if mark is not None else None,
            }
        )
    return lots


def _quantity(value):
    return f"{value.normalize():f}"


def _lot_line(lot, sessions=None):
    """One open lot as a text line (percent first); a lot with no mark says so."""
    prefix = f"{lot['symbol']:<7}"
    prefix += f" {lot['entered']}" + (f" {sessions:>4}" if sessions is not None else "")
    text = f"{prefix} {_quantity(lot['quantity']):>12} {lot['entry_price']:>9.2f}"
    if lot["mark"] is None:
        return f"{text}  no mark yet"
    return f"{text} {lot['mark']:>9.2f} {lot['pct']:>+8.2f}% {lot['pnl']:>+9.2f}"


def _sessions_in_position(lot, days, last_day):
    """Market sessions from the entry day through the run's newest journal day."""
    return sum(lot["entered"] <= d <= last_day for d in days)


def _average(fills, sign):
    rows = [(q, p) for q, p in fills if q * sign > 0]
    quantity = sum((abs(q) for q, _ in rows), Decimal(0))
    return sum((abs(q) * p for q, p in rows), Decimal(0)) / quantity if quantity else None


def markdown(run, trades, sessions, market_days=(), open_lots=(), allocations=(), capitals=None):
    """Daily forward record: picks, average fill prices and results per session.

    Market days (session dates, YYYY-MM-DD) from the run's first journal day through
    its last one that are missing from `sessions` (no journal row during the session,
    see `load_sessions`) are listed as "bot not running". Stocks bought and not yet sold
    are listed as "open" on their buy day and, with `open_lots` (see `load_open_lots`),
    in an "Open positions" table with unrealised results.

    With `allocations` (`load_allocations`) or `capitals` (`load_capitals`), the run is a
    portfolio run: the sleeve table reports percent on each sleeve's allocator capital and
    is followed by the allocator weight history and a monthly table. Without them the
    output is unchanged.
    """
    by_day = defaultdict(list)
    for t in trades:
        by_day[exit_day(t["exit_ns"])].append(t)
    sleeves = {t.get("sleeve", DEFAULT_SLEEVE) for t in trades}
    sleeves |= {lot.get("sleeve", DEFAULT_SLEEVE) for lot in open_lots}
    for session in sessions.values():
        sleeves |= {sleeve for sleeve, _ in session["fills"]}
    capitals = capitals or {}
    portfolio_run = bool(allocations) or bool(capitals)
    if portfolio_run:
        sleeves |= set(capitals)
        for row in allocations:
            sleeves |= set(_applied_weights(row))
    # Several sleeves (always for a portfolio run): rows say which sleeve they belong to.
    by_sleeve = len(sleeves) > 1 or portfolio_run
    sleeve_head = " Sleeve |" if by_sleeve else ""
    lines = [
        f"# Paper forward record: `{run}`",
        "",
        "Generated each trading day from the run's hash-chained journals by",
        f"`scripts/paper_report.py --run {run} --markdown`. Paper fills are simulated by the",
        "broker; results over a few days cannot establish an edge.",
        "",
        f"| Session |{sleeve_head} Picks | Stock | Bought | Sold | Net $ | bp |",
        ("| --- | --- " if by_sleeve else "| --- ") + "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    total, days = Decimal(0), []
    first, today = min(sessions, default=""), exit_day(time.time_ns())
    shown = {d for d in sessions if d in set(market_days) or sessions[d]["picks"] is not None}
    shown |= {d for d in market_days if first <= d <= today} | set(by_day)
    for day in sorted(shown):
        if day not in sessions and day not in by_day:
            gap = " |" if by_sleeve else ""
            lines.append(f"| {day} |{gap} bot not running | - | | | | |")
            continue
        session = sessions.get(day, {"picks": None, "fills": {}})

        def picks_of(sleeve, session=session):
            """The sleeve's own picks (the run's only picks row without several sleeves)."""
            found = session.get("sleeve_picks", {}).get(sleeve) if by_sleeve else session["picks"]
            return ", ".join(found) if found is not None else "-"

        def lead(sleeve, session=session, day=day):
            """The row's leading cells: session, then sleeve and picks."""
            return f"| {day} |{f' {sleeve} |' if by_sleeve else ''} {picks_of(sleeve)} |"

        rows = sorted(
            by_day.get(day, []), key=lambda t: (t.get("sleeve", DEFAULT_SLEEVE), t["symbol"])
        )
        closed = {(t.get("sleeve", DEFAULT_SLEEVE), t["symbol"]) for t in rows}
        held = [  # bought (net) on this day and not completed in it: still open
            key
            for key, fills in sorted(session["fills"].items())
            if key not in closed and sum(q for q, _ in fills) > 0
        ]
        if not rows and not held:
            if by_sleeve:
                lines.append(f"| {day} | - | - | - | | | | |")
            else:
                lines.append(f"| {day} | {picks_of(DEFAULT_SLEEVE) or 'none'} | - | | | | |")
            continue
        if rows:
            net = sum(t["pnl"] for t in rows)
            total += net
            days.append((day, net, sum(t["notional"] for t in rows)))
        for t in rows:
            sleeve = t.get("sleeve", DEFAULT_SLEEVE)
            fills = session["fills"].get((sleeve, t["symbol"]), [])
            bought, sold = _average(fills, 1), _average(fills, -1)
            lines.append(
                f"{lead(sleeve)} {t['symbol']} | "
                f"{f'{bought:.2f}' if bought else '-'} | {f'{sold:.2f}' if sold else '-'} | "
                f"{t['pnl']:+.2f} | {t['pnl'] / t['notional'] * 10_000:+.0f} |"
            )
        for sleeve, symbol in held:
            bought = _average(session["fills"][(sleeve, symbol)], 1)
            lines.append(f"{lead(sleeve)} {symbol} | {bought:.2f} | - | open | |")
    lines += [
        "",
        "| Session | Net $ | Return on invested | Cumulative $ |",
        "| --- | ---: | ---: | ---: |",
    ]
    running = Decimal(0)
    for day, net, notional in days:
        running += net
        lines.append(f"| {day} | {net:+.2f} | {net / notional * 100:+.2f}% | {running:+.2f} |")
    lines += ["", f"Total {total:+.2f} over {len(trades)} trades on {len(days)} sessions.", ""]
    if portfolio_run:
        lines += _portfolio_section(trades, sorted(sleeves), capitals)
        lines += _allocator_section(allocations)
        lines += _monthly_section(trades, capitals)
    elif by_sleeve:
        lines += _sleeve_section(trades, sorted(sleeves))
    if open_lots:
        calendar = list(market_days) or [d for d in sorted(sessions) if _weekday(d)]
        last_day = max(sessions, default="")
        lines += [
            "## Open positions",
            "",
            ("| Sleeve " if by_sleeve else "")
            + "| Symbol | Entered | Sessions | Quantity | Entry | Last | Unrealised % "
            + "| Unrealised $ |",
            ("| --- " if by_sleeve else "")
            + "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for lot in open_lots:
            count = _sessions_in_position(lot, calendar, last_day)
            last = f"{lot['mark']:.2f}" if lot["mark"] is not None else "-"
            pct = f"{lot['pct']:+.2f}%" if lot["mark"] is not None else "-"
            usd = f"{lot['pnl']:+.2f}" if lot["mark"] is not None else "-"
            owner = f"| {lot.get('sleeve', DEFAULT_SLEEVE)} " if by_sleeve else ""
            lines.append(
                f"{owner}| {lot['symbol']} | {lot['entered']} | {count} | "
                f"{_quantity(lot['quantity'])} | {lot['entry_price']:.2f} | {last} | "
                f"{pct} | {usd} |"
            )
        marked = [lot for lot in open_lots if lot["mark"] is not None]
        if marked:
            cost = sum(lot["quantity"] * lot["entry_price"] for lot in marked)
            pnl = sum(lot["pnl"] for lot in marked)
            as_of = max(lot["marked"] for lot in marked)
            lines += [
                "",
                (
                    f"Unrealised {float(pnl / cost) * 100:+.2f}% ({pnl:+.2f}) on {cost:.2f}; "
                    f"marks from each stock's newest equity row, latest {as_of}."
                ),
                "",
            ]
    return "\n".join(lines)


def _sleeve_row(label, trades):
    """One table row: trades, net $, net % of the summed opening notional, winning exit days."""
    net = sum((t["pnl"] for t in trades), Decimal(0))
    notional = sum((t["notional"] for t in trades), Decimal(0))
    by_day = defaultdict(Decimal)
    for t in trades:
        by_day[exit_day(t["exit_ns"])] += t["pnl"]
    pct = f"{net / notional * 100:+.2f}%" if notional else "-"
    wins = sum(pnl > 0 for pnl in by_day.values())
    return f"| {label} | {len(trades)} | {net:+.2f} | {pct} | {wins} |"


def _sleeve_section(trades, sleeves):
    """Per-sleeve results and a portfolio total, for runs with more than one sleeve."""
    lines = [
        "## Sleeves",
        "",
        "| Sleeve | Trades | Net $ | Net % | Win days |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for sleeve in sleeves:
        lines.append(
            _sleeve_row(sleeve, [t for t in trades if t.get("sleeve", DEFAULT_SLEEVE) == sleeve])
        )
    lines += [
        _sleeve_row("Portfolio", trades),
        "",
        "Net % is net $ over the summed opening notional of the trades; a win day is an exit",
        "day with a positive net.",
        "",
    ]
    return lines


def _applied_weights(row):
    """The weights an allocation row applied (clipped to each sleeve's fraction).

    Older rows without the applied weights fall back to the allocator's own weights plus
    its fallback remainder.
    """
    applied = (row.get("evidence") or {}).get("applied_weights")
    if isinstance(applied, dict):
        return applied
    return {**(row.get("weights") or {}), "fallback": row.get("fallback", 0.0)}


def _mean_capital(by_session):
    """Average capital over the marked sessions, or None when none is positive."""
    values = list(by_session.values())
    mean = sum(values, Decimal(0)) / len(values) if values else Decimal(0)
    return mean if mean > 0 else None


def _portfolio_row(label, trades, capital):
    """Trades, net $, capital, net % of capital, win days and their share of exit days."""
    net = sum((t["pnl"] for t in trades), Decimal(0))
    by_day = defaultdict(Decimal)
    for t in trades:
        by_day[exit_day(t["exit_ns"])] += t["pnl"]
    wins = sum(pnl > 0 for pnl in by_day.values())
    share = f"{wins / len(by_day) * 100:.0f}%" if by_day else "-"
    cap = f"{capital:.2f}" if capital else "-"
    pct = f"{net / capital * 100:+.2f}%" if capital else "-"
    return f"| {label} | {len(trades)} | {net:+.2f} | {cap} | {pct} | {wins} | {share} |"


def _portfolio_section(trades, sleeves, capitals):
    """Per-sleeve results on each sleeve's own capital, then the portfolio.

    A book's own cash is the sleeve's whole capital, so a percent on the book would
    overstate; the capital here is the sleeve's allocator capital averaged over the
    sessions it was marked. A sleeve without a mark has no capital and shows "-".
    """
    lines = [
        "## Sleeves",
        "",
        "| Sleeve | Trades | Net $ | Capital | Net % of capital | Win days | Win-day share |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    known = []
    for sleeve in sleeves:
        capital = _mean_capital(capitals.get(sleeve, {}))
        known.append(capital or Decimal(0))
        own = [t for t in trades if t.get("sleeve", DEFAULT_SLEEVE) == sleeve]
        lines.append(_portfolio_row(sleeve, own, capital))
    lines += [
        _portfolio_row("Portfolio", trades, sum(known, Decimal(0)) or None),
        "",
        "Net $ is realised on completed trades. Capital is the sleeve's allocator capital",
        "(applied weight x total budget) averaged over its marked sessions; the portfolio",
        "capital is the sum over sleeves with a mark. A win day is an exit day with a",
        "positive net; the share is of that sleeve's exit days.",
        "",
    ]
    return lines


def _allocator_section(allocations):
    """One row per allocation session: the applied weight of every sleeve, then the reasons."""
    if not allocations:
        return ["## Allocator weights", "", "No allocation recorded yet.", ""]
    names = sorted({name for row in allocations for name in _applied_weights(row)})
    lines = [
        "## Allocator weights",
        "",
        "| Session | " + " | ".join(names) + " |",
        "| --- " + "| ---: " * len(names) + "|",
    ]
    for row in allocations:
        weights = _applied_weights(row)
        cells = [f"{weights[n] * 100:.1f}%" if n in weights else "-" for n in names]
        lines.append(f"| {row['session']} | " + " | ".join(cells) + " |")
    latest = allocations[-1]
    lines += ["", f"Reasons of the latest allocation ({latest['session']}):", ""]
    reasons = latest.get("reasons") or {}
    lines += [f"- {name}: {reasons[name]}" for name in sorted(reasons)] or ["- none recorded"]
    lines += ["", "Weights are the applied ones, clipped to each sleeve's fraction.", ""]
    return lines


def _monthly_section(trades, capitals):
    """Net $ per exit month over the portfolio's capital, averaged over the month's marks."""
    net = defaultdict(Decimal)
    for t in trades:
        net[exit_day(t["exit_ns"])[:7]] += t["pnl"]
    totals = defaultdict(Decimal)  # session -> capital of all sleeves marked that session
    for by_session in capitals.values():
        for session, capital in by_session.items():
            totals[session] += capital
    months = defaultdict(list)
    for session, capital in totals.items():
        months[session[:7]].append(capital)
    lines = [
        "## Monthly",
        "",
        "| Month | Net $ | Capital | Net % |",
        "| --- | ---: | ---: | ---: |",
    ]
    for month in sorted(set(net) | set(months)):
        values = months.get(month)
        capital = sum(values, Decimal(0)) / len(values) if values else Decimal(0)
        cap = f"{capital:.2f}" if capital > 0 else "-"
        pct = f"{net[month] / capital * 100:+.2f}%" if capital > 0 else "-"
        lines.append(f"| {month} | {net[month]:+.2f} | {cap} | {pct} |")
    lines += [
        "",
        "Percent is realised net over the portfolio's allocator capital, averaged over the",
        "month's marked sessions; months do not compound here.",
        "",
    ]
    return lines


def _weekday(day):
    return datetime.fromisoformat(day).weekday() < 5


def exit_day(ns):
    return datetime.fromtimestamp(ns / 1e9, UTC).astimezone(NEW_YORK).date().isoformat()


def report(trades, open_lots=()):
    """Completed trades per stock and exit day, then the positions still held."""
    text = _closed_report(trades)
    if not open_lots:
        return text
    lines = [text, "", "open positions (unrealised, last equity row)"]
    lines.append("stock    entered         quantity     entry      last  unreal %  unreal $")
    lines += [_lot_line(lot) for lot in open_lots]
    return "\n".join(lines)


def _closed_report(trades):
    if not trades:
        return "no completed trades yet"
    lines = ["stock   trades   net $    mean bp/trade   winners"]
    by_symbol = defaultdict(list)
    for t in trades:
        by_symbol[t["symbol"]].append(t)
    for symbol, rows in sorted(by_symbol.items()):
        pnl = sum(r["pnl"] for r in rows)
        bp = sum(r["pnl"] / r["notional"] for r in rows) / len(rows) * 10_000
        wins = sum(r["pnl"] > 0 for r in rows)
        lines.append(f"{symbol:<7} {len(rows):>6} {pnl:>+8.2f} {bp:>+15.2f} {wins:>9}")
    lines.append("")
    lines.append("exit day     trades   net $   mean bp/trade")
    by_day = defaultdict(list)
    for t in trades:
        by_day[exit_day(t["exit_ns"])].append(t)
    for day, rows in sorted(by_day.items()):
        pnl = sum(r["pnl"] for r in rows)
        bp = sum(r["pnl"] / r["notional"] for r in rows) / len(rows) * 10_000
        lines.append(f"{day}  {len(rows):>6} {pnl:>+7.2f} {bp:>+15.2f}")
    total = sum(t["pnl"] for t in trades)
    days = len(by_day)
    lines.append("")
    lines.append(f"total {total:+.2f} over {len(trades)} trades on {days} exit days")
    lines.append("Broker-simulated paper fills; a few days cannot establish an edge.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run name under logs/trade/")
    parser.add_argument("--logs", type=Path, default=ROOT / "logs" / "trade")
    parser.add_argument("--markdown", type=Path, help="also write a daily forward record here")
    args = parser.parse_args()
    trades = load_trades(args.logs / args.run)
    open_lots = load_open_lots(args.logs / args.run)
    print(report(trades, open_lots))
    if args.markdown:
        try:
            from hft.runtime import fetch_calendar

            windows = calendar_from_records(fetch_calendar())
        except (RuntimeError, OSError, KeyError, TypeError, ValueError) as error:
            print(f"warning: no market calendar ({error}); missed days are not listed")
            windows = []
        sessions = load_sessions(args.logs / args.run, windows)
        market_days = [w.session_id for w in windows]
        text = markdown(
            args.run,
            trades,
            sessions,
            market_days,
            open_lots,
            load_allocations(args.logs / args.run),
            load_capitals(args.logs / args.run),
        )
        args.markdown.write_text(text)


if __name__ == "__main__":
    main()
