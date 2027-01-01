import hashlib
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hft.dashboard import Dashboard, create_server


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def workspace(root):
    source = root / "data/mcd/manifest.json"
    sessions = []
    for date, price in [("2026-06-04", 234.5), ("2026-09-30", 999.0)]:
        part = source.parent / date / "trades.parquet"
        part.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"trade_price": [price]}), part)
        manifest = part.parent / "manifest.json"
        write_json(
            manifest,
            {
                "partitions": {
                    "trades": {
                        "path": "trades.parquet",
                        "sha256": hashlib.sha256(part.read_bytes()).hexdigest(),
                    }
                }
            },
        )
        sessions.append(
            {
                "session_id": date,
                "manifest": f"{date}/manifest.json",
                "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            }
        )
    write_json(source, {"status": "complete", "sessions": sessions})
    experiment = root / "artifacts/mcd/experiment.json"
    write_json(
        experiment,
        {
            "status": "frozen",
            "symbol": "MCD",
            "feed": "iex",
            "synthetic": False,
            "dataset_manifest": str(source),
            "dataset_hash": hashlib.sha256(source.read_bytes()).hexdigest(),
            "session_ids": ["2026-06-04", "2026-09-30"],
            "development": ["2026-06-04"],
            "final_test": ["2026-09-30"],
            "final_test_consumed": False,
            "folds": [{}],
            "config": {
                "initial_cash": 500,
                "timesteps": 100000,
                "seeds": [42, 43],
                "wall_seconds": 7200,
                "secret": "never-publish-this",
            },
        },
    )
    return experiment


def test_dashboard_uses_real_development_prices_and_hides_test_and_secrets(tmp_path):
    workspace(tmp_path)
    result = Dashboard(tmp_path).snapshot()
    assert result["market_history"] == [{"date": "2026-06-04", "close": 234.5}]
    assert result["dataset"]["final_test_sessions"] == 1
    assert result["training"]["status"] == "idle"
    assert result["training"]["data_validated"] is False
    assert result["training"]["paper_eligible"] is False
    assert result["training"]["steps_completed"] is None
    assert "999.0" not in json.dumps(result)
    assert "never-publish-this" not in json.dumps(result)


def test_market_history_rejects_overlapping_test_dates_before_reading(tmp_path):
    path = workspace(tmp_path)
    experiment = json.loads(path.read_text())
    experiment["development"] += experiment["final_test"]
    write_json(path, experiment)
    result = Dashboard(tmp_path).snapshot()
    assert result["market_history"] == []
    assert result["warnings"]
    assert "999.0" not in json.dumps(result)


@pytest.mark.parametrize("damage", ["trades", "manifest", "missing"])
def test_cached_market_history_detects_changed_development_files(tmp_path, damage):
    workspace(tmp_path)
    dashboard = Dashboard(tmp_path)
    assert dashboard.snapshot()["market_history"] == [{"date": "2026-06-04", "close": 234.5}]
    root = tmp_path / "data/mcd/2026-06-04"
    if damage == "trades":
        pq.write_table(pa.table({"trade_price": [1234.0]}), root / "trades.parquet")
    elif damage == "manifest":
        (root / "manifest.json").write_text("{}")
    else:
        (root / "trades.parquet").unlink()
    result = dashboard.snapshot()
    assert result["market_history"] == []
    assert result["warnings"] and result["training"]["data_validated"] is False


def test_empty_workspace_and_escaped_source_fail_closed(tmp_path):
    assert Dashboard(tmp_path).snapshot()["dataset"] is None
    experiment = workspace(tmp_path)
    data = json.loads(experiment.read_text())
    data["dataset_manifest"] = str(tmp_path.parent / ".env")
    write_json(experiment, data)
    result = Dashboard(tmp_path).snapshot()
    assert result["market_history"] == []
    assert result["warnings"]


def test_failed_coverage_is_visible_without_final_test_results(tmp_path):
    path = workspace(tmp_path)
    experiment = json.loads(path.read_text())
    experiment["experiment_hash"] = "frozen"
    write_json(path, experiment)
    write_json(
        path.parent / "diagnostics.json",
        {
            "experiment_hash": "frozen",
            "status": "insufficient-data",
            "coverage_sessions": 1,
            "development_sessions": 52,
            "coverage_complete": False,
            "feed_gaps": 935,
            "live_comparable": False,
        },
    )
    write_json(
        path.parent / "search/research.json",
        {
            "status": "insufficient-data",
            "paper_eligible": False,
            "eligibility": {"reasons": ["runtime-feed-gap"]},
            "test": {"policy": {"net_profit": 999}},
        },
    )
    result = Dashboard(tmp_path).snapshot()
    assert result["training"]["data_validated"] is False
    assert result["training"]["held_out_evaluated"] is False
    assert "five-second" in result["training"]["message"]
    assert result["runs"][0]["details"]["decision_coverage"]["feed_gaps"] == 935
    assert "result" not in result["runs"][0]["details"]


def test_paper_metrics_require_valid_real_journal_and_never_enable_trading(tmp_path):
    from hft.logs import EventLog

    workspace(tmp_path)
    path = tmp_path / "logs/dry-run/session.jsonl"
    log = EventLog(path)
    log.write(
        "start",
        source="dry-run",
        synthetic=False,
        initial_cash=100,
        account_state={"cash": "100", "position": "0"},
    )
    log.write("equity", equity="100")
    log.write("equity", equity="99")
    log.write("trade", pnl="-1")
    log.write("session", date="2026-10-02", complete=True, equity="99", position="0")
    log.close()
    dashboard = Dashboard(tmp_path)
    paper = dashboard.snapshot()["paper"]
    assert paper["metrics"]["net_profit"] == -1
    assert paper["metrics"]["max_drawdown"] == 0.01
    assert paper["metrics"]["trades"] == 1
    assert paper["sessions"][0]["cash"] == 99.0
    assert paper["sessions"][0]["position"] == 0.0
    assert paper["eligible"] is False
    path.write_text(path.read_text().replace('"equity":"99"', '"equity":"999"'))
    result = dashboard.snapshot()
    assert result["paper"]["metrics"] is None
    assert result["warnings"]


def test_restarted_paper_run_drawdown_starts_at_observed_equity(tmp_path):
    from hft.logs import EventLog

    workspace(tmp_path)
    log = EventLog(tmp_path / "logs/dry-run/restarted.jsonl")
    log.write(
        "start",
        source="dry-run",
        synthetic=False,
        initial_cash=500,
        account_state={"cash": "90", "position": "1"},
    )
    log.write("equity", equity="120")
    log.write("equity", equity="118")
    log.write("session", date="2026-10-02", complete=False, equity="90", position="1")
    log.close()
    result = Dashboard(tmp_path).snapshot()["paper"]
    assert result["metrics"]["net_profit"] is None
    assert result["metrics"]["max_drawdown"] == pytest.approx(2 / 120)
    assert result["sessions"][0]["cash"] == 90
    assert result["sessions"][0]["position"] == 1


def test_http_serves_only_built_assets_and_read_only_api(tmp_path):
    workspace(tmp_path)
    built = tmp_path / "frontend/dist"
    built.mkdir(parents=True)
    (built / "index.html").write_text("<html>HFT</html>")
    (tmp_path / ".env").write_text("SECRET=value")
    (built / "leak.txt").symlink_to(tmp_path / ".env")
    server = create_server(tmp_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/dashboard") as response:
            assert json.load(response)["read_only"] is True
            assert response.headers["Cache-Control"] == "no-store"
        assert b"HFT" in urlopen(base).read()
        for path in ("/.env", "/../.env", "/leak.txt"):
            with pytest.raises(HTTPError) as error:
                urlopen(base + path)
            assert error.value.code == 404
        for headers in ({"Host": "attacker.invalid"}, {"Origin": "https://attacker.invalid"}):
            with pytest.raises(HTTPError) as error:
                urlopen(Request(base + "/api/dashboard", headers=headers))
            assert error.value.code == 403
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + "/api/dashboard", data=b"{}", method="POST"))
        assert error.value.code == 405
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_trading_endpoint_reports_runs_read_only(tmp_path):
    workspace(tmp_path)
    built = tmp_path / "frontend/dist"
    built.mkdir(parents=True)
    (built / "index.html").write_text("<html></html>")
    state_dir = tmp_path / ".state" / "trade" / "demo"
    state_dir.mkdir(parents=True)
    book = {
        "account": {"position": "0", "cash": "200", "initial_cash": "200"},
        "risk": {"halted": "daily_loss"},
        "pending": None,
    }
    (state_dir / "x.json").write_text(json.dumps({"state": {"books": {"NVDA": book}}}))
    server = create_server(tmp_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/trading") as response:
            body = json.load(response)
        assert body["read_only"] is True
        (run,) = body["runs"]
        assert run["name"] == "demo"
        assert run["stocks"][0]["symbol"] == "NVDA"
        assert run["stocks"][0]["status"] == "halted (daily_loss)"
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + "/api/trading", headers={"Host": "attacker.invalid"}))
        assert error.value.code == 403
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + "/api/trading", data=b"{}", method="POST"))
        assert error.value.code == 405
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _portfolio_demo(root, *, allocation=True, marks=2, weights=None, multiday=None):
    """A saved portfolio run: two traded sleeves (two books each) and a series sleeve."""
    from hft.logs import EventLog

    state_dir = root / ".state" / "trade" / "demo"
    log_dir = root / "logs" / "trade" / "demo"
    state_dir.mkdir(parents=True)

    def book(position, cash, initial):
        return {
            "account": {"position": position, "cash": cash, "initial_cash": initial},
            "risk": {"halted": None},
            "pending": None,
        }

    books = {
        "fallback/KO": book("0", "3020", "3000"),
        "fallback/BAC": book("0", "3000", "3000"),
        "momentum/NVDA": book("3", "1700", "2000"),
        "momentum/AAPL": book("0", "2010", "2000"),
    }
    if weights is None:
        weights = {"fallback": 0.6, "momentum": 0.3, "oos": 0.0}
    extra = {"portfolio": {"weights": weights, "multiday": multiday or {}}}
    (state_dir / "x.json").write_text(json.dumps({"state": {"books": books, "extra": extra}}))
    # (session, sleeve, symbol, equity, cash, capital). Fallback: +20 on capital 3000 (held
    # 1500). Momentum: the weight falls (capital 2000 -> 1500) between the marks; profit
    # moves -15 + 10 = -5 on max(capital 2000, held 300) = 2000.
    marked = [
        ("2025-10-10", "fallback", "KO", "3000", "1500", "3000"),
        ("2025-10-10", "fallback", "BAC", "3000", "3000", "3000"),
        ("2025-10-10", "momentum", "NVDA", "2000", "1700", "2000"),
        ("2025-10-10", "momentum", "AAPL", "2000", "2000", "2000"),
        ("2025-10-13", "fallback", "KO", "3020", "1500", "3000"),
        ("2025-10-13", "fallback", "BAC", "3000", "3000", "3000"),
        ("2025-10-13", "momentum", "NVDA", "1985", "1700", "1500"),
        ("2025-10-13", "momentum", "AAPL", "2010", "2000", "1500"),
    ]
    if marks < 2:
        marked = [m for m in marked if m[0] == "2025-10-13"][: 4 * marks]
    for sleeve, symbol in sorted({(m[1], m[2]) for m in marked}):
        log = EventLog(log_dir / sleeve / f"{symbol}-1.jsonl", clock=lambda: 1)
        log.write("start", event_ns=1, sleeve=sleeve)
        for session, name, stock, equity, cash, capital in marked:
            if (name, stock) == (sleeve, symbol):
                log.write(
                    "equity",
                    event_ns=2,
                    symbol=symbol,
                    equity=equity,
                    cash=cash,
                    position="0",
                    session=session,
                    sleeve_capital=capital,
                )
        log.close()
    if allocation:
        row = {
            "session": "2025-10-13",
            "weights": {"momentum": 0.3},
            "fallback": 0.6,
            "reasons": {"momentum": "kelly weight 0.3"},
            "evidence": {},
        }
        (log_dir / "allocator.jsonl").write_text(json.dumps(row) + "\n")


def test_trading_reports_sleeves_with_the_chain_linked_return_on_sleeve_capital(tmp_path):
    _portfolio_demo(tmp_path)
    (run,) = Dashboard(tmp_path).trading()["runs"]
    # Momentum: -5 over the PREVIOUS mark's denominator 2000 is -0.25%, not -5 over the
    # latest capital 1500 (-0.33%). The budget is the latest capital.
    assert run["sleeves"] == [
        {
            "name": "fallback",
            "weight": 0.6,
            "budget": "3000.00",
            "equity_pct": 0.67,
            "positions": 0,
            "halted": None,
            "below_peak_pct": None,
        },
        {
            "name": "momentum",
            "weight": 0.3,
            "budget": "1500.00",
            "equity_pct": -0.25,
            "positions": 1,
            "halted": None,
            "below_peak_pct": None,
        },
        {
            "name": "oos",
            "weight": 0.0,
            "budget": None,
            "equity_pct": None,
            "positions": 0,
            "halted": None,
            "below_peak_pct": None,
        },
    ]
    assert run["allocator"] == {
        "last_session": "2025-10-13",
        "reasons": {"momentum": "kelly weight 0.3"},
    }
    assert {s["sleeve"] for s in run["stocks"]} == {"fallback", "momentum"}
    json.dumps(run, allow_nan=False)


def test_trading_sleeves_show_a_multi_day_halt_and_the_index_below_its_peak(tmp_path):
    guard = {"equities": ["1", "0.9"], "last_session": "2025-10-13"}
    _portfolio_demo(
        tmp_path,
        multiday={
            "momentum": {
                "guard": {**guard, "halted": "multiday_drawdown", "halt_peak": "1.0"},
                "index": "0.9",
                "profit": "-200",
                "capital": "2000",
            },
            "fallback": {
                "guard": {**guard, "halted": None, "halt_peak": None},
                "index": "1.01",
                "profit": "20",
                "capital": "3000",
            },
        },
    )
    payload = json.loads(json.dumps(Dashboard(tmp_path).trading(), allow_nan=False))
    by_name = {s["name"]: s for s in payload["runs"][0]["sleeves"]}
    # The halt never sets a book's risk.halted, so only the sleeve row can show it.
    assert by_name["momentum"]["halted"] == "multiday_drawdown"
    assert by_name["momentum"]["below_peak_pct"] == -10.0
    assert by_name["fallback"]["halted"] is None and by_name["fallback"]["below_peak_pct"] is None
    assert by_name["oos"]["halted"] is None


def test_trading_sleeve_percent_is_unknown_without_two_marks_not_zero(tmp_path):
    _portfolio_demo(tmp_path, allocation=False, marks=0)
    (run,) = Dashboard(tmp_path).trading()["runs"]
    assert run["allocator"] is None
    by_name = {s["name"]: s for s in run["sleeves"]}
    # No session mark yet: capital and percent are unknown, even for a flat sleeve.
    assert by_name["fallback"]["budget"] is None and by_name["fallback"]["equity_pct"] is None
    assert by_name["momentum"]["equity_pct"] is None and by_name["momentum"]["positions"] == 1


def test_trading_sleeve_with_one_mark_has_capital_but_no_percent(tmp_path):
    _portfolio_demo(tmp_path, marks=1)
    (run,) = Dashboard(tmp_path).trading()["runs"]
    fallback = {s["name"]: s for s in run["sleeves"]}["fallback"]
    assert fallback["budget"] == "3000.00" and fallback["equity_pct"] is None


def test_trading_sleeves_without_saved_weights_still_list_the_books(tmp_path):
    _portfolio_demo(tmp_path, allocation=False, marks=0, weights={})
    (run,) = Dashboard(tmp_path).trading()["runs"]
    assert [(s["name"], s["weight"]) for s in run["sleeves"]] == [
        ("fallback", None),
        ("momentum", None),
    ]


def test_trading_legacy_run_has_no_sleeves_and_no_allocator(tmp_path):
    state_dir = tmp_path / ".state" / "trade" / "old"
    state_dir.mkdir(parents=True)
    book = {
        "account": {"position": "0", "cash": "200", "initial_cash": "200"},
        "risk": {"halted": None},
        "pending": None,
    }
    (state_dir / "x.json").write_text(json.dumps({"state": {"books": {"NVDA": book}}}))
    (run,) = Dashboard(tmp_path).trading()["runs"]
    assert run["sleeves"] == [] and run["allocator"] is None


def test_trading_ignores_a_torn_allocator_log(tmp_path):
    _portfolio_demo(tmp_path, allocation=False)
    (tmp_path / "logs" / "trade" / "demo" / "allocator.jsonl").write_text('{"session": "2025-1')
    (run,) = Dashboard(tmp_path).trading()["runs"]
    assert run["allocator"] is None


def test_trading_labels_a_cash_yield_holding_apart_from_risk_positions(tmp_path):
    """The fallback's SGOV book (its journal says role "cash_yield") is a stock row with that
    role; the sleeve's position count keeps to risk positions."""
    from hft.logs import EventLog
    from hft.trading.status import format_status

    _portfolio_demo(tmp_path)
    state = tmp_path / ".state" / "trade" / "demo" / "x.json"
    saved = json.loads(state.read_text())
    saved["state"]["books"]["fallback/SGOV"] = {
        "account": {"position": "29.5", "cash": "35.25", "initial_cash": "3000"},
        "risk": {"halted": None},
        "pending": None,
    }
    state.write_text(json.dumps(saved))
    log = EventLog(
        tmp_path / "logs" / "trade" / "demo" / "fallback" / "SGOV-1.jsonl", clock=lambda: 1
    )
    log.write("start", event_ns=1, metadata={"sleeve": "fallback", "role": "cash_yield"})
    log.write("equity", event_ns=2, equity="3000.00", cash="35.25", position="29.5")
    log.close()
    (run,) = Dashboard(tmp_path).trading()["runs"]
    roles = {(s["sleeve"], s["symbol"]): s["role"] for s in run["stocks"]}
    assert roles == {
        ("fallback", "KO"): "risk",
        ("fallback", "BAC"): "risk",
        ("fallback", "SGOV"): "cash_yield",
        ("momentum", "NVDA"): "risk",
        ("momentum", "AAPL"): "risk",
    }
    sleeves = {s["name"]: s for s in run["sleeves"]}
    assert sleeves["fallback"]["positions"] == 0  # SGOV is held, but it is not a risk position
    assert sleeves["momentum"]["positions"] == 1
    text = format_status(tmp_path, "demo")
    (line,) = [row for row in text.splitlines() if "SGOV" in row]
    assert line.endswith("  cash yield")
    assert not [row for row in text.splitlines() if "KO" in row and "cash yield" in row]
    json.dumps(run, allow_nan=False)
