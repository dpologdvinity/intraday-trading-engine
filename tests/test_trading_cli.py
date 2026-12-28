import json
from decimal import Decimal

import pytest

from hft.cli import main
from hft.strategies import parse_strategy
from hft.trading.command import LIVE_REFUSAL, parse_symbols, run_identity, run_paths
from hft.trading.status import format_status


@pytest.mark.parametrize(
    "argv",
    [
        ["trade", "--symbols", "NVDA=200"],
        ["trade", "--paper", "--live", "--symbols", "NVDA=200"],
    ],
)
def test_real_money_is_refused(argv, capsys):
    assert main(argv) == 1
    assert LIVE_REFUSAL in capsys.readouterr().err


def test_symbol_budget_parsing():
    assert parse_symbols(["nvda=200", "AAPL=100.50"]) == {
        "NVDA": Decimal(200),
        "AAPL": Decimal("100.50"),
    }
    for bad in (
        ["NVDA"],
        ["NVDA=0"],
        ["NVDA=-5"],
        ["NVDA=abc"],
        ["NVDA=1", "NVDA=2"],
        ["1BAD=5"],
        [],
        [f"S{i}=1".replace("S", "A") for i in range(31)],
    ):
        with pytest.raises(ValueError):
            parse_symbols(bad)
    many = [f"A{i}=1" for i in range(68)]
    assert len(parse_symbols(many, limit=100)) == 68
    with pytest.raises(ValueError, match="1-30"):
        parse_symbols(many)


def test_run_names_are_validated(tmp_path):
    state, logs = run_paths("my-run_1", tmp_path)
    assert state == tmp_path / ".state" / "trade" / "my-run_1"
    assert logs == tmp_path / "logs" / "trade" / "my-run_1"
    for bad in ("../escape", "a/b", "", ".hidden"):
        with pytest.raises(ValueError):
            run_paths(bad, tmp_path)


def test_identity_changes_with_every_input():
    base = {
        "daily_loss": 0.02,
        "max_drawdown": 0.05,
        "max_spread_bps": 10.0,
        "engine": "cpp",
        "engine_version": "0.1.0",
        "feed": "iex",
    }
    budgets, strategy = {"NVDA": Decimal(200)}, parse_strategy("hold-day")
    reference = run_identity(budgets, strategy, **base)
    assert reference == run_identity(dict(budgets), strategy, **base)
    variants = [
        run_identity({"NVDA": Decimal(201)}, strategy, **base),
        run_identity(budgets, parse_strategy("ema-crossover"), **base),
        run_identity(budgets, strategy, **{**base, "daily_loss": 0.03}),
        run_identity(budgets, strategy, **{**base, "engine": "python"}),
        run_identity(budgets, strategy, **{**base, "max_spread_bps": 20.0}),
    ]
    assert len({reference, *variants}) == 6


def test_status_reads_state_and_journal_tail(tmp_path):
    assert "no paper trading runs" in format_status(tmp_path)
    state_dir = tmp_path / ".state" / "trade" / "demo"
    log_dir = tmp_path / "logs" / "trade" / "demo"
    state_dir.mkdir(parents=True)
    log_dir.mkdir(parents=True)
    book = {
        "account": {"position": "1.500000", "cash": "50.00", "initial_cash": "200"},
        "risk": {"halted": None},
        "pending": None,
    }
    (state_dir / "x.json").write_text(json.dumps({"state": {"books": {"NVDA": book}}}))
    journal = [{"event": "equity", "equity": "201.25", "wall_ns": 1}, {"event": "timer"}]
    (log_dir / "NVDA-1.jsonl").write_text("\n".join(json.dumps(r) for r in journal) + "\n")
    text = format_status(tmp_path, "demo")
    assert "NVDA" in text and "201.25" in text and "1.25" in text and "trading" in text


def test_multiday_status_reports_the_halt_and_the_index_versus_its_peak():
    from hft.trading.status import multiday_status

    guard = {"equities": ["1", "0.95"], "last_session": "2025-10-13"}
    saved = {
        "momentum": {
            "guard": {**guard, "halted": "multiday_drawdown", "halt_peak": "1.0"},
            "index": "0.95",
        },
        "fallback": {"guard": {**guard, "halted": None, "halt_peak": None}, "index": "1.02"},
        "broken": {"index": "1"},  # unreadable: skipped, never a false "no halt"
    }
    assert multiday_status(saved) == {
        "momentum": {
            "halted": "multiday_drawdown",
            "index": 0.95,
            "halt_peak": 1.0,
            "below_peak_pct": -5.0,
        },
        "fallback": {"halted": None, "index": 1.02, "halt_peak": None, "below_peak_pct": None},
    }
    assert multiday_status(None) == {}


def test_portfolio_symbol_cap_600_and_batching(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hft.trading import command, overnight

    assert command.PORTFOLIO_MAX_SYMBOLS == 600 and command.SCHEDULED_SYMBOLS == 100
    assert overnight.batched(list(range(250)), 100) == [
        list(range(100)),
        list(range(100, 200)),
        list(range(200, 250)),
    ]
    assert overnight.batched([], 100) == []
    with pytest.raises(ValueError):
        overnight.batched([1], 0)
    config = (command.ROOT / "configs" / "portfolio-paper.toml").read_text()

    def budgets_for(count):
        names = tmp_path / f"n{count}.txt"
        letters = "BCDEFGHIJK"
        fake = ("Q" + "".join(letters[int(d)] for d in f"{i:03d}") for i in range(count - 1))
        names.write_text("AAPL\n" + "".join(f"{name}\n" for name in fake))
        path = tmp_path / f"p{count}.toml"
        path.write_text(
            config.replace('universe = "ml"', f'symbols_file = "{names}"').replace(
                'kind = "momentum"', 'kind = "accruals"'
            )
        )
        args = SimpleNamespace(symbols=None)
        return command._portfolio_budgets(args, parse_strategy(f"portfolio:{path}"))

    _, portfolio = budgets_for(600)
    assert len(portfolio.symbols) == 600
    with pytest.raises(ValueError, match="at most 600"):
        budgets_for(601)
    # Latest trades go out 100 symbols per request.
    sent = []

    class Client:
        def get(self, url, params):
            batch = params["symbols"].split(",")
            sent.append(len(batch))
            return {"trades": {s: {"p": 1.0, "t": "2025-01-06T15:00:00Z"} for s in batch}}

    monkeypatch.setattr(overnight, "_DATA_CLIENT", Client())
    prices = overnight.last_trade_prices(list(portfolio.symbols))
    assert len(prices) == 600 and sent == [100] * 6


def test_no_stream_subscription_for_portfolio_runs():
    import ast

    from hft.trading import command

    # Portfolio runs are scheduled: handle_trade sends them to the REST-polling overnight
    # path, never to TradeRunner, the only user of the quote stream.
    assert parse_strategy("portfolio:configs/portfolio-paper.toml").is_scheduled
    for module in ("portfolio_runner", "overnight"):
        tree = ast.parse((command.ROOT / "hft" / "trading" / f"{module}.py").read_text())
        imported = {
            node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        }
        assert not any("stream" in name for name in imported), module
