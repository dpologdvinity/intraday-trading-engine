import importlib.util
import json
from pathlib import Path

from hft.calendar import calendar_from_records
from hft.logs import EventLog

NS = 1_000_000_000
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "paper_report.py"


def _module():
    spec = importlib.util.spec_from_file_location("paper_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_counts_each_trade_once_across_restarts(tmp_path):
    entry, exit_ = 1_759_867_200 * NS, 1_759_930_200 * NS  # 2025-10-07 20:00, 13:30 next day UTC
    for start in (1, 2):  # a restart journals the same trade again only if it re-reads it
        log = EventLog(tmp_path / f"KO-{start}.jsonl")
        log.write("start", event_ns=start)
        log.write(
            "trade",
            event_ns=exit_,
            entry_ns=entry,
            exit_ns=exit_,
            pnl="1.50",
            opening_notional="500",
        )
        log.close()
    log = EventLog(tmp_path / "BAC-1.jsonl")
    log.write("start", event_ns=1)
    log.write(
        "trade", event_ns=exit_, entry_ns=entry, exit_ns=exit_, pnl="-0.50", opening_notional="500"
    )
    log.close()
    module = _module()
    trades = module.load_trades(tmp_path)
    assert len(trades) == 2
    text = module.report(trades)
    assert "KO" in text and "+30.00" in text  # 1.50 on 500 = 30 bp
    assert "2025-10-08" in text
    assert "total +1.00 over 2 trades on 1 exit days" in text


def test_markdown_lists_picks_fill_prices_and_cumulative_results(tmp_path):
    entry, exit_ = 1_759_930_260 * NS, 1_759_952_100 * NS  # 2025-10-08 09:31 and 15:35 ET
    log = EventLog(tmp_path / "KO-1.jsonl")
    log.write("start", event_ns=1)
    log.write("picks", event_ns=entry, session="2025-10-08", picks=["KO", "BAC"], picked=True)
    for execution_id, quantity, price, stamp in (
        ("b1", "3", "60", entry),
        ("b2", "1", "64", entry),
        ("b2", "1", "64", entry),  # journaled twice after a restart: counted once
        ("s1", "-4", "62", exit_),
    ):
        log.write(
            "fill",
            event_ns=stamp,
            execution={
                "execution_id": execution_id,
                "signed_quantity": quantity,
                "price": price,
                "timestamp_ns": stamp,
            },
        )
    log.write(
        "trade", event_ns=exit_, entry_ns=entry, exit_ns=exit_, pnl="4", opening_notional="244"
    )
    log.close()
    module = _module()
    text = module.markdown("demo", module.load_trades(tmp_path), module.load_sessions(tmp_path))
    assert "| 2025-10-08 | KO, BAC | KO | 61.00 | 62.00 | +4.00 | +164 |" in text
    assert "| 2025-10-08 | +4.00 | +1.64% | +4.00 |" in text


def test_markdown_lists_market_days_without_journal_rows_as_not_running(tmp_path):
    days = {"2025-10-06": 1_759_757_400, "2025-10-08": 1_759_930_200}  # 09:30 ET
    for name, day in (("1", "2025-10-06"), ("2", "2025-10-08")):
        log = EventLog(tmp_path / f"KO-{name}.jsonl", clock=lambda d=day: days[d] * NS)
        log.write("start", event_ns=1)
        log.write("picks", event_ns=1, session=day, picks=[], picked=False)
        log.close()
    module = _module()
    market = ["2025-10-03", "2025-10-06", "2025-10-07", "2025-10-08"]
    text = module.markdown("demo", [], module.load_sessions(tmp_path), market)
    assert "| 2025-10-07 | bot not running |" in text
    assert "| 2025-10-06 | none |" in text and "| 2025-10-08 | none |" in text
    assert "2025-10-03" not in text  # before the run started


def test_markdown_counts_only_rows_inside_the_session_as_running(tmp_path):
    """A restart after the close (the machine was off all session) is not a session run."""
    records = [{"date": d, "open": "09:30", "close": "16:00"} for d in ("2025-10-06", "2025-10-07")]
    windows = calendar_from_records(records)
    stamps = iter(
        [
            windows[0].open_ns + 60 * NS,  # 2025-10-06 09:31 ET: running
            windows[1].close_ns + 7 * 3600 * NS,  # 2025-10-07 23:00 ET: restarted after the close
        ]
    )
    log = EventLog(tmp_path / "KO-1.jsonl", clock=lambda: next(stamps))
    log.write("start", event_ns=1)
    log.write("start", event_ns=1)
    log.close()
    module = _module()
    sessions = module.load_sessions(tmp_path, windows)
    text = module.markdown("demo", [], sessions, [w.session_id for w in windows])
    assert "| 2025-10-06 | - |" in text
    assert "| 2025-10-07 | bot not running |" in text


def _write_hold_the_month_journals(tmp_path):
    """SNDK bought in two fills on 2025-10-08 and still held on 2025-10-10, KO bought and
    sold on the 8th: only SNDK is an open lot."""
    day8, day10 = 1_759_930_260 * NS, 1_760_103_000 * NS  # 2025-10-08 09:31, 10-10 09:30 ET
    log = EventLog(tmp_path / "SNDK-1.jsonl", clock=lambda: day10)
    log.write("start", event_ns=1)
    for execution_id, quantity, price, stamp in (
        ("b1", "3", "60", day8),
        ("b2", "1", "64", day8 + 5 * NS),
        ("b2", "1", "64", day8 + 5 * NS),  # journaled twice after a restart: counted once
    ):
        log.write(
            "fill",
            event_ns=stamp,
            execution={
                "execution_id": execution_id,
                "signed_quantity": quantity,
                "price": price,
                "timestamp_ns": stamp,
            },
        )
    log.write("equity", event_ns=day10, equity="1000", cash="750", position="4")  # mark 62.50
    log.close()
    log = EventLog(tmp_path / "KO-1.jsonl", clock=lambda: day10)
    log.write("start", event_ns=1)
    for execution_id, quantity, stamp in (("k1", "2", day8), ("k2", "-2", day8 + 60 * NS)):
        log.write(
            "fill",
            event_ns=stamp,
            execution={
                "execution_id": execution_id,
                "signed_quantity": quantity,
                "price": "50",
                "timestamp_ns": stamp,
            },
        )
    log.close()


def test_open_lots_show_held_positions_with_unrealised_pnl(tmp_path):
    """The momentum run bought ten stocks on 2026-12-09 and held them for the month, yet its
    forward record showed zero activity because only completed round trips were listed."""
    _write_hold_the_month_journals(tmp_path)
    module = _module()
    lots = module.load_open_lots(tmp_path)
    assert [lot["symbol"] for lot in lots] == ["SNDK"]
    lot = lots[0]
    assert (lot["entered"], lot["quantity"], lot["entry_price"]) == ("2025-10-08", 4, 61)
    assert lot["mark"] == 62.5 and lot["marked"] == "2025-10-10"
    assert lot["pnl"] == 6 and round(lot["pct"], 4) == round(1.5 / 61 * 100, 4)


def test_report_and_markdown_list_open_lots_percent_first(tmp_path):
    _write_hold_the_month_journals(tmp_path)
    module = _module()
    lots = module.load_open_lots(tmp_path)
    market = ["2025-10-08", "2025-10-09", "2025-10-10"]
    text = module.report([], lots)
    assert "no completed trades yet" in text
    assert "SNDK" in text and "+2.46%" in text and "+6.00" in text
    sessions = module.load_sessions(tmp_path)
    markdown = module.markdown("demo", [], sessions, market, lots)
    assert (
        "| Symbol | Entered | Sessions | Quantity | Entry | Last | Unrealised % | Unrealised $ |"
        in (markdown)
    )
    assert "| SNDK | 2025-10-08 | 3 | 4 | 61.00 | 62.50 | +2.46% | +6.00 |" in markdown
    assert "Unrealised +2.46% (+6.00) on 244.00; marks from each stock's newest" in markdown
    assert "latest 2025-10-10." in markdown
    assert "KO" not in markdown.split("Open positions")[1]  # closed lots are not open
    # The session table says what was bought even though nothing has closed.
    assert "| 2025-10-08 | - | SNDK | 61.00 | - | open | |" in markdown


def test_an_open_lot_without_a_mark_still_lists_its_cost(tmp_path):
    log = EventLog(tmp_path / "AMD-1.jsonl")
    log.write("start", event_ns=1)
    stamp = 1_759_930_260 * NS
    log.write(
        "fill",
        event_ns=stamp,
        execution={
            "execution_id": "a1",
            "signed_quantity": "2",
            "price": "100",
            "timestamp_ns": stamp,
        },
    )
    log.close()
    module = _module()
    lots = module.load_open_lots(tmp_path)
    assert lots[0]["mark"] is None and lots[0]["pct"] is None
    text = module.report([], lots)
    assert "AMD" in text and "no mark yet" in text


GOLDEN_LEGACY_MARKDOWN = (
    "# Paper forward record: `demo`\n\nGenerated each trading day from the run's hash-chained "
    "journals by\n`scripts/paper_report.py --run demo --markdown`. Paper fills are simulated by "
    "the\nbroker; results over a few days cannot establish an edge.\n\n"
    "| Session | Picks | Stock | Bought | Sold | Net $ | bp |\n"
    "| --- | --- | --- | ---: | ---: | ---: | ---: |\n"
    "| 2025-10-08 | KO, BAC | BAC | - | - | +4.00 | +164 |\n"
    "| 2025-10-08 | KO, BAC | SNDK | 61.00 | - | open | |\n\n"
    "| Session | Net $ | Return on invested | Cumulative $ |\n| --- | ---: | ---: | ---: |\n"
    "| 2025-10-08 | +4.00 | +1.64% | +4.00 |\n\n"
    "Total +4.00 over 1 trades on 1 sessions.\n\n## Open positions\n\n"
    "| Symbol | Entered | Sessions | Quantity | Entry | Last | Unrealised % | Unrealised $ |\n"
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    "| SNDK | 2025-10-08 | 3 | 4 | 61.00 | 62.50 | +2.46% | +6.00 |\n\n"
    "Unrealised +2.46% (+6.00) on 244.00; marks from each stock's newest equity row, "
    "latest 2025-10-10.\n"
)


def test_markdown_lists_market_days_only_up_to_the_given_today(tmp_path):
    """The same journals render the same text for any `today` that adds no market day, and
    a later `today` adds only the missed market day (weekend dates add nothing)."""
    _write_hold_the_month_journals(tmp_path)
    module = _module()
    sessions, lots = module.load_sessions(tmp_path), module.load_open_lots(tmp_path)
    days = ["2025-10-08", "2025-10-09", "2025-10-10", "2025-10-13"]

    def render(today):
        return module.markdown("demo", [], sessions, days, lots, today=today)

    friday, saturday, sunday, monday = (
        render(d) for d in ("2025-10-10", "2025-10-11", "2025-10-12", "2025-10-13")
    )
    assert friday == saturday == sunday
    assert "2025-10-13 | bot not running" not in sunday
    assert "| 2025-10-13 | bot not running" in monday


def _write_trade(path, symbol, entry, exit_, pnl, notional="244"):
    log = EventLog(path)
    log.write("start", event_ns=1)
    log.write(
        "trade", event_ns=exit_, entry_ns=entry, exit_ns=exit_, pnl=pnl, opening_notional=notional
    )
    log.close()


def test_legacy_single_sleeve_markdown_is_unchanged(tmp_path):
    """A pre-sleeve run's forward record must stay byte-identical (golden text)."""
    _write_hold_the_month_journals(tmp_path)
    entry, exit_ = 1_759_930_260 * NS, 1_759_952_100 * NS
    # Pinned journal clock (the 9th): a real-clock row would mark today's date as a session
    # and change the open-position session count with the day the test runs.
    log = EventLog(tmp_path / "BAC-1.jsonl", clock=lambda: 1_760_038_500 * NS)
    log.write("start", event_ns=1)
    log.write("picks", event_ns=entry, session="2025-10-08", picks=["KO", "BAC"], picked=True)
    log.write(
        "trade", event_ns=exit_, entry_ns=entry, exit_ns=exit_, pnl="4", opening_notional="244"
    )
    log.close()
    module = _module()
    trades = module.load_trades(tmp_path)
    assert {t["sleeve"] for t in trades} == {"default"}
    text = module.markdown(
        "demo", trades, module.load_sessions(tmp_path), (), module.load_open_lots(tmp_path)
    )
    assert text == GOLDEN_LEGACY_MARKDOWN


def test_paper_report_reads_sleeve_layout_and_totals_per_sleeve(tmp_path):
    day8, day9, day10 = 1_759_952_100 * NS, 1_760_038_500 * NS, 1_760_124_900 * NS
    entry = day8 - 3600 * NS
    # Sleeve "alpha" wins on two days, "beta" loses once and holds an open KO lot; both
    # trade KO, so the symbol alone cannot identify a trade.
    _write_trade(tmp_path / "alpha" / "KO-1.jsonl", "KO", entry, day8, "4")
    _write_trade(tmp_path / "alpha" / "KO-2.jsonl", "KO", entry + NS * 86400, day9, "2")
    _write_trade(tmp_path / "beta" / "KO-1.jsonl", "KO", entry, day8, "-1")
    log = EventLog(tmp_path / "beta" / "BAC-1.jsonl", clock=lambda: day10)
    log.write("start", event_ns=1, sleeve="beta")
    log.write(
        "fill",
        event_ns=day9,
        execution={
            "execution_id": "x1",
            "signed_quantity": "2",
            "price": "50",
            "timestamp_ns": day9,
        },
    )
    log.write("equity", event_ns=day10, equity="1000", cash="898", position="2")
    log.close()
    module = _module()
    trades = module.load_trades(tmp_path)
    assert sorted((t["sleeve"], t["symbol"], t["pnl"]) for t in trades) == [
        ("alpha", "KO", 2),
        ("alpha", "KO", 4),
        ("beta", "KO", -1),
    ]
    lots = module.load_open_lots(tmp_path)
    assert [(lot["sleeve"], lot["symbol"]) for lot in lots] == [("beta", "BAC")]
    sessions = module.load_sessions(tmp_path)
    assert sessions["2025-10-09"]["fills"][("beta", "BAC")]
    text = module.markdown("demo", trades, sessions, (), lots)
    assert "| Sleeve | Trades | Net $ | Net % | Win days |" in text
    assert "| alpha | 2 | +6.00 | +1.23% | 2 |" in text
    assert "| beta | 1 | -1.00 | -0.41% | 0 |" in text
    assert "| Portfolio | 3 | +5.00 | +0.68% | 2 |" in text
    assert "| Sleeve | Symbol |" in text  # open positions say which sleeve holds the lot


def _write_day_journal(path, sleeve, symbol, fills, trade=None, picks=None):
    """A sleeve journal for 2025-10-08: optional picks row, fills (id, qty, price, ns), trade."""
    log = EventLog(path, clock=lambda: 1_759_952_100 * NS)
    log.write("start", event_ns=1, sleeve=sleeve)
    if picks is not None:
        log.write("picks", event_ns=fills[0][3], session="2025-10-08", picks=picks, picked=True)
    for execution_id, quantity, price, stamp in fills:
        log.write(
            "fill",
            event_ns=stamp,
            execution={
                "execution_id": execution_id,
                "signed_quantity": quantity,
                "price": price,
                "timestamp_ns": stamp,
            },
        )
    if trade:
        entry, exit_, pnl = trade
        log.write(
            "trade", event_ns=exit_, entry_ns=entry, exit_ns=exit_, pnl=pnl, opening_notional="100"
        )
    log.close()


def test_markdown_keeps_sleeves_apart_when_two_trade_the_same_stock_on_one_day(tmp_path):
    buy, sell = 1_759_930_260 * NS, 1_759_952_100 * NS  # 2025-10-08 09:31 and 15:35 ET
    # alpha buys and sells KO the same day; beta only buys KO (still open) at another price.
    _write_day_journal(
        tmp_path / "alpha" / "KO-1.jsonl",
        "alpha",
        "KO",
        [("a1", "2", "50", buy), ("a2", "-2", "52", sell)],
        trade=(buy, sell, "4"),
        picks=["KO"],
    )
    _write_day_journal(
        tmp_path / "beta" / "KO-1.jsonl", "beta", "KO", [("b1", "1", "60", buy)], picks=["BAC"]
    )
    module = _module()
    trades = module.load_trades(tmp_path)
    sessions = module.load_sessions(tmp_path)
    assert sessions["2025-10-08"]["sleeve_picks"] == {"alpha": ["KO"], "beta": ["BAC"]}
    text = module.markdown("demo", trades, sessions, (), module.load_open_lots(tmp_path))
    assert "| Session | Sleeve | Picks | Stock | Bought | Sold | Net $ | bp |" in text
    assert "| 2025-10-08 | alpha | KO | KO | 50.00 | 52.00 | +4.00 | +400 |" in text
    assert "| 2025-10-08 | beta | BAC | KO | 60.00 | - | open | |" in text


def test_stray_subfolders_do_not_add_sleeves_to_a_legacy_report(tmp_path):
    _write_hold_the_month_journals(tmp_path)
    module = _module()
    plain = module.markdown(
        "demo", module.load_trades(tmp_path), module.load_sessions(tmp_path), (), []
    )
    (tmp_path / "backup").mkdir()  # no journals
    (tmp_path / "backup" / "notes.txt").write_text("x")
    (tmp_path / "old.2025").mkdir()  # not a sleeve name, even with a journal inside
    _write_trade(tmp_path / "old.2025" / "KO-1.jsonl", "KO", 1, 2, "9")
    assert {sleeve for sleeve, _, _ in module.journal_files(tmp_path)} == {"default"}
    again = module.markdown(
        "demo", module.load_trades(tmp_path), module.load_sessions(tmp_path), (), []
    )
    assert again == plain


def _write_allocator(path, rows):
    """`allocator.jsonl` as the portfolio runner writes it: plain JSON lines, no hash chain."""
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def _write_capital(path, sleeve, symbol, marks):
    """A sleeve journal with one mark row per session: {session: (equity, capital)}."""
    log = EventLog(path, clock=lambda: 1_760_124_900 * NS)
    log.write("start", event_ns=1, sleeve=sleeve)
    for session, (equity, capital) in marks.items():
        log.write(
            "equity",
            event_ns=1_759_952_100 * NS,
            symbol=symbol,
            equity=equity,
            cash="100",
            position="0",
            session=session,
            sleeve_capital=capital,
        )
    log.close()


ALLOCATIONS = [
    {
        "session": "2025-10-06",
        "weights": {"momentum": 0.0},
        "fallback": 1.0,
        "reasons": {"momentum": "no validation evidence"},
        "evidence": {"applied_weights": {"fallback": 1.0, "momentum": 0.0}},
    },
    {
        "session": "2025-10-13",
        "weights": {"momentum": 0.4},
        "fallback": 0.6,
        "reasons": {"momentum": "kelly weight 0.4"},
        "evidence": {"applied_weights": {"fallback": 0.6, "momentum": 0.4}},
    },
]


def _write_portfolio_run(tmp_path):
    day8, day9 = 1_759_952_100 * NS, 1_760_038_500 * NS
    entry = day8 - 3600 * NS
    _write_trade(tmp_path / "fallback" / "KO-1.jsonl", "KO", entry, day8, "4")
    _write_trade(tmp_path / "fallback" / "KO-2.jsonl", "KO", entry + NS * 86400, day9, "2")
    _write_trade(tmp_path / "momentum" / "KO-1.jsonl", "KO", entry, day8, "-1")
    # Marked profit +6 on capital 3000 (fallback) and -1 on 2000 (momentum).
    marks = {"2025-10-08": ("100", "3000"), "2025-10-09": ("106", "3000")}
    _write_capital(tmp_path / "fallback" / "KO-3.jsonl", "fallback", "KO", marks)
    marks = {"2025-10-08": ("100", "2000"), "2025-10-09": ("99", "2000")}
    _write_capital(tmp_path / "momentum" / "KO-3.jsonl", "momentum", "KO", marks)
    _write_allocator(tmp_path / "allocator.jsonl", ALLOCATIONS)


def test_allocator_log_in_the_run_folder_is_not_read_as_a_journal(tmp_path):
    """allocator.jsonl is plain JSON lines: the journal readers must skip it, not fail on it."""
    _write_portfolio_run(tmp_path)
    module = _module()
    assert "allocator.jsonl" not in {p.name for _, _, p in module.journal_files(tmp_path)}
    assert len(module.load_trades(tmp_path)) == 3
    module.load_sessions(tmp_path)
    module.load_open_lots(tmp_path)
    rows = module.load_allocations(tmp_path)
    assert [r["session"] for r in rows] == ["2025-10-06", "2025-10-13"]


def test_load_allocations_skips_a_torn_last_line_and_a_missing_file(tmp_path):
    module = _module()
    assert module.load_allocations(tmp_path) == []
    (tmp_path / "allocator.jsonl").write_text(
        json.dumps(ALLOCATIONS[0]) + '\n{"session": "2025-10-13", "wei'
    )
    assert [r["session"] for r in module.load_allocations(tmp_path)] == ["2025-10-06"]


def test_load_marks_reads_the_mark_rows_of_each_sleeve(tmp_path):
    _write_portfolio_run(tmp_path)
    marks = _module().load_marks(tmp_path)
    assert {s: [(m.session, m.capital, m.equity) for m in found] for s, found in marks.items()} == {
        "fallback": [("2025-10-08", 3000, 100), ("2025-10-09", 3000, 106)],
        "momentum": [("2025-10-08", 2000, 100), ("2025-10-09", 2000, 99)],
    }


def test_portfolio_markdown_reports_chain_linked_returns_weights_and_months(tmp_path):
    _write_portfolio_run(tmp_path)
    module = _module()
    text = module.markdown(
        "portfolio",
        module.load_trades(tmp_path),
        module.load_sessions(tmp_path),
        (),
        module.load_open_lots(tmp_path),
        allocations=module.load_allocations(tmp_path),
        marks=module.load_marks(tmp_path),
    )
    head = (
        "| Sleeve | Trades | Net $ | Capital | Return on capital | Win days | Win-day share "
        "| Multi-day guard |"
    )
    assert head in text
    assert "| fallback | 2 | +6.00 | 3000.00 | +0.20% | 2 | 100% | no halt |" in text
    assert "| momentum | 1 | -1.00 | 2000.00 | -0.05% | 0 | 0% | no halt |" in text
    # Portfolio link: (+6 - 1) over 3000 + 2000.
    assert "| Portfolio | 3 | +5.00 | 5000.00 | +0.10% | 2 | 100% | - |" in text
    assert "## Allocator weights" in text
    assert "| Session | fallback | momentum |" in text
    assert "| 2025-10-06 | 100.0% | 0.0% |" in text
    assert "| 2025-10-13 | 60.0% | 40.0% |" in text
    assert "- momentum: kelly weight 0.4" in text
    assert "| Month | Net $ | Return on capital |" in text
    assert "| 2025-10 | +5.00 | +0.10% |" in text


def test_portfolio_return_after_a_weight_change_matches_the_dashboard_definition(tmp_path):
    """Capital doubles between marks 1 and 2: each link uses the previous mark's capital."""
    day8, day9 = 1_759_952_100 * NS, 1_760_038_500 * NS
    _write_trade(tmp_path / "alpha" / "KO-1.jsonl", "KO", day8 - 3600 * NS, day9, "-10")
    marks = {
        "2025-10-07": ("1000", "1000"),
        "2025-10-08": ("1030", "2000"),
        "2025-10-09": ("990", "2000"),
    }
    _write_capital(tmp_path / "alpha" / "KO-2.jsonl", "alpha", "KO", marks)
    module = _module()
    text = module.markdown(
        "portfolio",
        module.load_trades(tmp_path),
        module.load_sessions(tmp_path),
        (),
        (),
        allocations=ALLOCATIONS,
        marks=module.load_marks(tmp_path),
    )
    # (1 + 30/1000) x (1 - 40/2000) - 1 = +0.94%; not -10/2000 = -0.50%.
    assert "| alpha | 1 | -10.00 | 2000.00 | +0.94% | 0 | 0% | no halt |" in text
    assert "| 2025-10 | -10.00 | +0.94% |" in text


def test_portfolio_markdown_without_marks_shows_dashes_not_zero(tmp_path):
    """A sleeve without two marks has no return: it is unknown, not 0%."""
    _write_trade(
        tmp_path / "alpha" / "KO-1.jsonl", "KO", 1_759_948_500 * NS, 1_759_952_100 * NS, "4"
    )
    module = _module()
    text = module.markdown(
        "portfolio",
        module.load_trades(tmp_path),
        module.load_sessions(tmp_path),
        (),
        (),
        allocations=ALLOCATIONS,
        marks={},
    )
    assert "| alpha | 1 | +4.00 | - | - | 1 | 100% | no halt |" in text
    assert "| 2025-10 | +4.00 | - |" in text
    assert (
        "| momentum | 0 | +0.00 | - | - | 0 | - | no halt |" in text
    )  # allocated but never traded


def test_portfolio_markdown_shows_a_multi_day_halt_from_the_saved_state(tmp_path):
    """The halt blocks only new entries and never sets a book's halt: the table shows it."""
    import json

    from hft.trading.status import load_multiday

    _write_trade(
        tmp_path / "alpha" / "KO-1.jsonl", "KO", 1_759_948_500 * NS, 1_759_952_100 * NS, "4"
    )
    state_dir = tmp_path / "root" / ".state" / "trade" / "portfolio"
    state_dir.mkdir(parents=True)
    guard = {"equities": ["1", "0.9"], "last_session": "2025-10-08"}
    multiday = {
        "alpha": {
            "guard": {**guard, "halted": "multiday_drawdown", "halt_peak": "1.0"},
            "index": "0.9",
            "profit": "-10",
            "capital": "100",
        }
    }
    state = {"books": {}, "extra": {"portfolio": {"multiday": multiday}}}
    (state_dir / "x.json").write_text(json.dumps({"state": state}))
    module = _module()
    text = module.markdown(
        "portfolio",
        module.load_trades(tmp_path),
        module.load_sessions(tmp_path),
        (),
        (),
        allocations=ALLOCATIONS,
        marks={},
        multiday=load_multiday(tmp_path / "root", "portfolio"),
    )
    assert (
        "| alpha | 1 | +4.00 | - | - | 1 | 100% | entries halted (multiday_drawdown), "
        "index -10.00% vs peak |"
    ) in text
    assert "| momentum | 0 | +0.00 | - | - | 0 | - | no halt |" in text


def _write_strays(tmp_path):
    """Non-journal JSON-lines files an owner might leave in a run folder."""
    stray = json.dumps(
        {
            "event": "equity",
            "session": "2025-10-09",
            "symbol": "KO",
            "equity": "999",
            "sleeve_capital": "1",
            "position": "0",
        }
    )
    (tmp_path / "notes.jsonl").write_text("not json\n")
    (tmp_path / "momentum" / "KO-backup.jsonl").write_text(stray + "\n")
    (tmp_path / "momentum" / "export.jsonl").write_text(stray + "\n")


def test_stray_non_journal_jsonl_files_are_skipped(tmp_path, capsys):
    from hft.trading.status import _journals, _mark_rows

    _write_portfolio_run(tmp_path)
    _write_strays(tmp_path)
    module = _module()
    names = {p.name for _, _, p in module.journal_files(tmp_path)}
    assert not names & {"notes.jsonl", "KO-backup.jsonl", "export.jsonl"}
    assert "skipped" in capsys.readouterr().err
    assert len(module.load_trades(tmp_path)) == 3
    module.load_sessions(tmp_path)
    module.load_open_lots(tmp_path)
    marks = module.load_marks(tmp_path)
    assert [(m.session, m.equity) for m in marks["momentum"]] == [
        ("2025-10-08", 100),
        ("2025-10-09", 99),
    ]
    assert {p.name for p in _journals(tmp_path, "KO", "momentum")} == {"KO-1.jsonl", "KO-3.jsonl"}
    assert {r["equity"] for r in _mark_rows(tmp_path, "momentum")} == {"100", "99"}


PINNED_REASON = "forward paper evidence; not research-funded"


def _override_row(**outcome):
    """An allocator row whose accruals sleeve carries a weight override."""
    entry = {
        "weight_override": 0.4,
        "override_reason": PINNED_REASON,
        "applied": True,
        "evidence_tier": "probation",
        "evidence_weight": 0.05,
    }
    return {
        "session": "2027-01-05",
        "weights": {"accruals": 0.4},
        "fallback": 0.6,
        "reasons": {"accruals": "override", "momentum": "probation"},
        "overrides": {"accruals": {**entry, **outcome}},
        "evidence": {"applied_weights": {"accruals": 0.4, "fallback": 0.6, "momentum": 0.05}},
    }


def _reasons(module, row):
    """The bullet lines of the latest allocation's reasons in the rendered report."""
    text = module.markdown("portfolio", [], {}, (), [], allocations=[row], marks={})
    return [line for line in text.splitlines() if line.startswith("- ")]


def test_a_pinned_weight_is_reported_with_its_reason_and_the_evidence_alone():
    lines = _reasons(_module(), _override_row())
    assert lines == [
        f"- accruals: override (pinned at 40.0%; evidence alone: probation 5.0%): {PINNED_REASON}",
        "- momentum: probation",  # no override entry: the bare reason, as before
    ]


def test_an_override_that_was_not_applied_is_reported_as_such():
    row = _override_row(applied=False, evidence_tier="defunded", evidence_weight=0.0)
    row["reasons"] = {"accruals": "defunded"}
    assert _reasons(_module(), row) == [
        f"- accruals: defunded (weight override 40.0% not applied): {PINNED_REASON}"
    ]


def test_a_row_without_the_evidence_fields_still_shows_the_pin_and_its_reason():
    row = _override_row()
    del row["overrides"]["accruals"]["evidence_tier"]
    assert _reasons(_module(), row)[0] == f"- accruals: override (pinned at 40.0%): {PINNED_REASON}"


def test_malformed_override_entries_fall_back_to_the_bare_reason():
    module = _module()
    for junk in ("text", 5, {"accruals": "text"}, {"accruals": {"weight_override": "x"}}):
        row = _override_row()
        row["overrides"] = junk
        assert _reasons(module, row) == ["- accruals: override", "- momentum: probation"]


def _write_cash_yield_run(tmp_path):
    """A portfolio run whose fallback sleeve holds SGOV as its cash yield and KO as a risk lot.

    The SGOV book's `start` row says role "cash_yield", as the portfolio runner writes it. It
    bought SGOV on 2025-10-08, sold it on 10-09 (a completed round trip) and bought it again.
    """
    day8, day9, day10 = 1_759_952_100 * NS, 1_760_038_500 * NS, 1_760_124_900 * NS
    log = EventLog(tmp_path / "fallback" / "SGOV-1.jsonl", clock=lambda: day10)
    log.write("start", event_ns=1, metadata={"sleeve": "fallback", "role": "cash_yield"})
    for execution_id, quantity, price, stamp in (
        ("s1", "10", "100.40", day8),
        ("s2", "-10", "100.50", day9),
        ("s3", "9", "100.45", day10),
    ):
        log.write(
            "fill",
            event_ns=stamp,
            execution={
                "execution_id": execution_id,
                "signed_quantity": quantity,
                "price": price,
                "timestamp_ns": stamp,
            },
        )
        if execution_id == "s2":
            log.write(
                "trade",
                event_ns=day9,
                entry_ns=day8,
                exit_ns=day9,
                pnl="1.00",
                opening_notional="1004",
            )
    log.write(
        "equity",
        event_ns=day10,
        symbol="SGOV",
        equity="1000.45",
        cash="96.40",
        position="9",
        session="2025-10-10",
        sleeve_capital="1000",
    )
    log.close()
    log = EventLog(tmp_path / "fallback" / "KO-1.jsonl", clock=lambda: day10)
    log.write("start", event_ns=1, metadata={"sleeve": "fallback"})
    log.write(
        "fill",
        event_ns=day9,
        execution={
            "execution_id": "k1",
            "signed_quantity": "2",
            "price": "50",
            "timestamp_ns": day9,
        },
    )
    log.write(
        "trade", event_ns=day9, entry_ns=day8, exit_ns=day9, pnl="-2.00", opening_notional="100"
    )
    log.write("equity", event_ns=day10, equity="1000", cash="898", position="2")
    log.close()


def test_the_cash_yield_holding_is_labelled_and_kept_apart_from_risk_positions(tmp_path):
    _write_cash_yield_run(tmp_path)
    module = _module()
    trades = module.load_trades(tmp_path)
    roles = {t["symbol"]: t.get("role") for t in trades}
    assert roles == {"SGOV": "cash_yield", "KO": None}  # risk items carry no role key
    lots = module.load_open_lots(tmp_path)
    assert [(lot["symbol"], lot.get("role")) for lot in lots] == [
        ("KO", None),
        ("SGOV", "cash_yield"),
    ]
    sessions = module.load_sessions(tmp_path)
    market = ["2025-10-08", "2025-10-09", "2025-10-10"]
    marks = module.load_marks(tmp_path)
    text = module.markdown("demo", trades, sessions, market, lots, marks=marks, today="2025-10-10")
    # Session rows name the holding.
    assert "| 2025-10-08 | fallback | - | SGOV (cash yield) | 100.40 | - | open | |" in text
    assert "| 2025-10-09 | fallback | - | SGOV (cash yield) | - | 100.50 | +1.00 | +10 |" in text
    assert "| 2025-10-09 | fallback | - | KO | 50.00 | - | -2.00 | -200 |" in text
    assert "| 2025-10-10 | fallback | - | SGOV (cash yield) | 100.45 | - | open | |" in text
    # Trade totals, the sleeve table and the months count the risk trade only.
    assert "| 2025-10-09 | -2.00 | -2.00% | -2.00 |" in text
    assert "Total -2.00 over 1 trades on 1 sessions." in text
    assert "| fallback | 1 | -2.00 | 1000.00 | - | 0 | 0% | no halt |" in text
    assert "| 2025-10 | -2.00 | - |" in text
    risk, cash = text.split("## Open positions")[1].split("## Cash yield")
    assert "| fallback | KO | 2025-10-09 | 2 | 2 | 50.00 | 51.00 | +2.00% | +2.00 |" in risk
    assert "SGOV" not in risk
    assert "| fallback | SGOV | 2025-10-10 | 1 | 9 | 100.45 | 100.45 | +0.00% | +0.00 |" in cash
    assert "Realised on 1 completed cash-yield round trips: +1.00." in cash
    assert "not a risk position" in cash
    plain = module.report(trades, lots)
    closed, held = plain.split("open positions")
    assert "SGOV" not in closed and "total -2.00 over 1 trades" in closed
    risk_text, cash_text = held.split("cash yield")
    assert "KO" in risk_text and "SGOV" not in risk_text
    assert "SGOV" in cash_text and "realised on 1 completed round trips: +1.00" in cash_text
