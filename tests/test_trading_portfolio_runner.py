"""Tests for the portfolio paper runner: config, allocation, shadow rows, sizing, restarts.

Everything is synthetic: the fake paper exchange and clock from
`tests/test_trading_overnight.py`, hand-made daily bars, a patched daily refresh and bars
loader, so no network, no credentials and no read of the real `data/`. These tests take
the same account lock as the broker and overnight tests: run them one file at a time.
"""

import asyncio
import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest
from test_trading_overnight import DAY1, DAY2, Clock, Exchange

from hft.account import Costs
from hft.data import NS
from hft.ideas.signals import Bars
from hft.logs import EventLog
from hft.state import AccountStateStore
from hft.strategies import parse_strategy
from hft.trading.broker import PortfolioBroker
from hft.trading.budget import budget_gateway
from hft.trading.overnight import OvernightBook, OvernightConfig
from hft.trading.portfolio_config import book_budgets, load_config
from hft.trading.portfolio_runner import PortfolioRunner, ShadowBroker, at_new_york

MINUTE = 60 * NS
PRE_OPEN = DAY1.open_ns - 90 * MINUTE  # 08:00 New York
SYMBOLS = ("AAPL", "AMD", "BAC")  # real tickers, so the universe's half-spreads apply
# Latest trades: AAPL is the strongest name, BAC the second but trades at $1.40, where the
# half-cent floor alone costs 36 bp a side; AMD is the weakest.
LIVE = {"AAPL": Decimal(75), "AMD": Decimal(400), "BAC": Decimal("1.4")}

CONFIG = """
total_budget = 1000
k = 2.0
symbols = ["AAPL", "AMD", "BAC"]
allocate_weekday = 0

[multiday_drawdown]
momentum = 0.08
fallback = 0.10

[[sleeves]]
name = "fallback"
kind = "fallback"
fraction = 1.0
names = 2
trend_window = 1000   # longer than the history: the fallback stays in cash

[[sleeves]]
name = "momentum"
kind = "momentum"
fraction = 0.4
top = 2
validation_series = "series/momentum"
"""


def quotes(symbol, at):
    return LIVE[symbol]


def history(through="2024-12-31", *, factors=True) -> Bars:
    """Daily rows from 2023-12-01 through `through`, as the live loader returns them.

    Closes exist only where 12-1 momentum looks (December 2023, and from November 2024
    on). AAPL's adjusted closes are 0.50 -> 0.75 with a factor of 100 (traded $50 -> $75,
    a later split), BAC 1.00 -> 1.40 with no adjustment, AMD 400 -> 404.
    """
    end = np.datetime64(through) + np.timedelta64(1, "D")
    dates = np.arange(np.datetime64("2023-12-01"), end)
    months = dates.astype("datetime64[M]")
    closes = np.full((len(dates), 3), np.nan)
    for column, (early, late) in enumerate([(0.5, 0.75), (400.0, 404.0), (1.0, 1.4)]):
        closes[months == np.datetime64("2023-12"), column] = early
        closes[months >= np.datetime64("2024-11"), column] = late
    table = np.ones_like(closes)
    table[:, 0] = 100.0
    return Bars(
        dates.astype(str),
        closes.copy(),
        closes.copy(),
        closes.copy(),
        closes,
        np.ones_like(closes),
        SYMBOLS,
        table if factors else None,
    )


def write_series(tmp_path, daily):
    """A validation series directory in the `portfolio_backtest.py --series` layout."""
    folder = tmp_path / "series" / "momentum"
    folder.mkdir(parents=True)
    days = np.arange(
        np.datetime64("2021-01-04"), np.datetime64("2021-01-04") + np.timedelta64(len(daily), "D")
    )
    np.save(folder / "oos-daily.npy", np.asarray(daily, float))
    np.save(folder / "oos-dates.npy", days.astype(str))
    (folder / "config.json").write_text(json.dumps({"variant": "momentum", "horizon": "weeks"}))


PROBATION_SERIES = np.full(30, 0.001)  # positive but flat: probation, never DSR-funded


def make(
    tmp_path,
    clock,
    exchange,
    *,
    shadow_only=False,
    bars=history,
    calls=None,
    prices=None,
    refresh_error=None,
    fundamentals=None,
    default_refresh=False,
):
    """A broker and runner on the fake exchange; `calls` records refreshes and bar loads.

    With `refresh_error`, every daily refresh raises it (a failed morning download). With
    `default_refresh`, the runner builds its own refresh from `refresh_daily`."""
    path = tmp_path / "portfolio.toml"
    if not path.exists():
        path.write_text(CONFIG)
    portfolio = load_config(path, root=tmp_path)
    budgets = book_budgets(portfolio)
    if shadow_only:
        broker = ShadowBroker(
            exchange, budgets, Costs(0, 0), run_dir=tmp_path / "state", identity="run", clock=clock
        )
    else:
        broker = PortfolioBroker(
            exchange,
            budgets,
            Costs(0, 0),
            lambda key: budget_gateway(budgets[key]),
            run_dir=tmp_path / "state",
            identity="run",
            clock=clock,
            book_class=OvernightBook,
            total_budget=portfolio.total_budget,
        )
    config = OvernightConfig(
        "test",
        portfolio.symbols,
        budgets,
        parse_strategy(f"portfolio:{path}"),
        log_dir=tmp_path / "logs",
        run_dir=tmp_path / "state",
    )
    calls = {"refresh": [], "bars": []} if calls is None else calls

    def refresh(root, symbols, *, end):
        calls["refresh"].append((end, clock()))
        if refresh_error is not None:
            raise refresh_error

    def load(root, symbols, *, through):
        calls["bars"].append((through, clock()))
        return bars(through)

    latest = prices or quotes
    runner = PortfolioRunner(
        config,
        broker,
        [DAY1, DAY2],
        portfolio=portfolio,
        data_root=tmp_path / "data",
        log_dir=tmp_path / "logs",
        clock=clock,
        sleep=clock.sleep,
        prices=lambda symbols: {s: (latest(s, clock()), clock()) for s in symbols},
        refresh=None if default_refresh else refresh,
        load_bars=load,
        shadow_only=shadow_only,
        trials=1,
        fundamentals=fundamentals,
    )
    return broker, runner, calls


def run(broker, runner, until):
    try:
        return asyncio.run(runner.run(until_ns=until))
    finally:
        broker.close()


def rows(tmp_path, sleeve, symbol):
    found = []
    for path in sorted((tmp_path / "logs" / sleeve).glob(f"{symbol}-*.jsonl")):
        found += [json.loads(line) for line in path.read_text().splitlines()]
    return found


def allocator_rows(tmp_path):
    path = tmp_path / "logs" / "allocator.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_config_loads_the_paper_file_and_rejects_bad_settings(tmp_path):
    from hft.trading.command import ROOT, SCHEDULED_SYMBOLS

    paper = load_config(ROOT / "configs" / "portfolio-paper.toml")
    assert paper.total_budget == Decimal(5000) and paper.k == 2.0
    assert [(s.name, s.kind, s.fraction) for s in paper.sleeves] == [
        ("fallback", "fallback", 1.0),
        ("momentum", "momentum", 0.4),
    ]
    assert paper.multiday_drawdown == {"momentum": 0.08, "fallback": 0.10}
    assert paper.sleeves[1].params["top"] == 10 and paper.fallback.params["names"] == 5
    assert paper.sleeves[1].validation_series == ROOT / "artifacts/portfolio/momentum-oos"
    assert 0 < len(paper.symbols) <= SCHEDULED_SYMBOLS
    budgets = book_budgets(paper)
    assert budgets[("momentum", "AAPL")] == Decimal("2000.00")  # the sleeve's 0.40 x 5000
    assert budgets[("fallback", "AAPL")] == Decimal("5000.00")  # the fallback's 1.0 x 5000

    def broken(old, new):
        path = tmp_path / "bad.toml"
        assert old in CONFIG
        path.write_text(CONFIG.replace(old, new))
        with pytest.raises((ValueError, TypeError)):
            load_config(path, root=tmp_path)

    broken('kind = "momentum"', 'kind = "magic"')  # unknown kind
    broken('kind = "fallback"', 'kind = "momentum"\ntop = 2')  # no fallback sleeve
    broken("fraction = 0.4", "fraction = 1.5")  # fraction above 1
    broken("top = 2", "top = 2\ncolour = 1")  # unknown sleeve setting
    broken("k = 2.0", "k = 2.0\nspeed = 3")  # unknown portfolio setting
    broken("allocate_weekday = 0", 'refresh_time = "9:00"')  # not HH:MM
    broken("momentum = 0.08", "nosuch = 0.08")  # drawdown for an unknown sleeve
    broken('symbols = ["AAPL", "AMD", "BAC"]', 'symbols = ["AAPL", "AAPL"]')
    broken('symbols = ["AAPL", "AMD", "BAC"]', 'universe = "ml"\nsymbols = ["AAPL"]')
    # Two non-fallback sleeves whose fractions sum above 1.
    two = CONFIG + '\n[[sleeves]]\nname = "momentum2"\nkind = "momentum"\nfraction = 0.7\n'
    (tmp_path / "two.toml").write_text(two)
    with pytest.raises(ValueError, match="sum to"):
        load_config(tmp_path / "two.toml", root=tmp_path)


def test_runner_refreshes_once_per_session_then_rebuilds_bars(tmp_path):
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, calls = make(tmp_path, clock, exchange)
    run(broker, runner, DAY2.close_ns + 10 * MINUTE)
    assert [end for end, _ in calls["refresh"]] == [date(2025, 1, 5), date(2025, 1, 6)]
    assert [through for through, _ in calls["bars"]] == ["2025-01-05", "2025-01-06"]
    for window, (_, refreshed), (_, loaded) in zip(
        (DAY1, DAY2), calls["refresh"], calls["bars"], strict=True
    ):
        assert at_new_york(window.session_id, "08:55") <= refreshed < window.open_ns
        assert refreshed <= loaded < window.open_ns  # bars rebuilt right after the refresh
    # A restart later in the same session rebuilds the bars without downloading again.
    clock.now = DAY2.open_ns + 3 * 3600 * NS
    broker, runner, calls = make(tmp_path, clock, exchange)
    run(broker, runner, DAY2.open_ns + 3 * 3600 * NS + 5 * MINUTE)
    assert calls["refresh"] == []
    assert [through for through, _ in calls["bars"]] == ["2025-01-06"]


def test_weight_zero_sleeve_journals_shadow_rows_and_sends_no_orders(tmp_path):
    """No validation series: momentum is unfunded (weight 0) and only shadow-tracked."""
    clock = Clock(PRE_OPEN)

    def rising(symbol, at):  # AAPL opens 4% higher on the second session
        return LIVE[symbol] * (Decimal("1.04") if symbol == "AAPL" and at >= DAY2.open_ns else 1)

    exchange = Exchange(clock, rising)
    broker, runner, _ = make(tmp_path, clock, exchange, prices=rising)
    run(broker, runner, DAY2.open_ns + 40 * MINUTE)
    assert exchange.posts == []
    shadow = [r for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "shadow"]
    assert [(r["session"], r["target_weight"], r["open"]) for r in shadow] == [
        ("2025-01-06", 0.5, "75"),
        ("2025-01-07", 0.5, "78.00"),
    ]
    assert all(r["sleeve"] == "momentum" and r["symbol"] == "AAPL" for r in shadow)
    # BAC was chosen but the edge gate dropped it, so it is not shadow-held either.
    assert not [r for r in rows(tmp_path, "momentum", "BAC") if r["event"] == "shadow"]
    picks = next(r for r in rows(tmp_path, "momentum", "BAC") if r["event"] == "picks")
    assert picks["gated"] == ["BAC"] and picks["picked"] is False
    (first,) = allocator_rows(tmp_path)  # one allocation for the week
    assert first["weights"]["momentum"] == 0.0 and first["reasons"]["momentum"] == "unfunded"
    assert first["evidence"]["sleeves"]["momentum"]["validation_missing"]
    assert broker.extra["portfolio"]["weights"] == {"momentum": 0.0, "fallback": 1.0}
    quality = [r for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "quality"]
    assert sum("validation evidence is empty" in r["reason"] for r in quality) == 1
    # The shadow marks are the sleeve's tracked record, never its paper record.
    tracked = runner.paper_daily("momentum", before="2025-01-08", shadow=True)
    assert tracked == pytest.approx([0.5 * 0.04])
    assert len(runner.paper_daily("momentum", before="2025-01-08")) == 0


def test_allocator_sees_only_completed_sessions(tmp_path, monkeypatch):
    from hft.trading import portfolio_runner

    # No validation series: momentum stays at weight 0, so this run adds no equity marks
    # of its own and the seeded marks below are the whole paper record.
    journal = EventLog(tmp_path / "logs" / "momentum" / "AAPL-1.jsonl")
    for session, equity in (("2025-01-02", 200), ("2025-01-03", 210), ("2025-01-06", 260)):
        journal.write(
            "equity",
            event_ns=0,
            symbol="AAPL",
            equity=Decimal(equity),
            cash=Decimal(0),
            position=Decimal(1),
            session=session,
            sleeve_capital=Decimal(100),
        )
    shadow = {"sleeve": "momentum", "symbol": "AAPL", "target_weight": 0.5, "open": "75"}
    journal.write("shadow", session="2025-01-06", **shadow)  # the session in progress
    journal.close()
    seen = []

    def spy(evidence, config, **kwargs):
        seen.append(evidence)
        return allocate(evidence, config, **kwargs)

    allocate = portfolio_runner.allocate
    monkeypatch.setattr(portfolio_runner, "allocate", spy)
    clock = Clock(DAY1.open_ns + 30 * MINUTE)  # the 2025-01-06 session is in progress
    broker, runner, _ = make(tmp_path, clock, Exchange(clock, quotes))
    run(broker, runner, clock.now + 2 * MINUTE)
    (evidence,) = seen
    # Denominator max(capital, held value) at the first mark: (210 - 200) / max(100, 200).
    assert evidence["momentum"].paper_daily == pytest.approx([0.05])
    assert evidence["momentum"].tracked_daily == pytest.approx([0.05])
    assert len(evidence["momentum"].validation_daily) == 0
    assert "fallback" not in evidence  # the fallback takes the remainder
    # Once the session is over, its mark counts.
    later = runner.paper_daily("momentum", before="2025-01-07")
    assert later == pytest.approx([0.05, 50 / 210])  # (260 - 210) / max(100, 210)


def test_restart_mid_session_does_not_resend_attempted_entries(tmp_path):
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)

    def away(symbol, at):  # the market trades 5% above the last trade: day limits rest
        return LIVE[symbol] * Decimal("1.05")

    exchange = Exchange(clock, away)
    broker, runner, _ = make(tmp_path, clock, exchange)
    run(broker, runner, DAY1.open_ns + 20 * MINUTE)  # shutdown cancels the resting buy
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]
    saved = broker.extra["portfolio"]["attempted"]
    assert saved == {"session": "2025-01-06", "keys": [["momentum", "AAPL", "entry"]]}
    broker, runner, _ = make(tmp_path, clock, exchange)
    assert ("momentum", "AAPL", "2025-01-06", "entry") in runner.attempted
    run(broker, runner, DAY2.open_ns + 40 * MINUTE)
    # Not re-sent after the restart, nor on the next session: like the backtester, an
    # unfilled buy is dropped (its weight stays in cash) until the next decision.
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]
    assert [o["status"] for o in exchange.orders.values()] == ["canceled"]


def test_targets_sized_by_weight_times_budget_and_gated_on_traded_price(tmp_path):
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange)
    assert broker.book("momentum", "AAPL").account.initial_cash == Decimal(400)  # 0.4 x 1000
    summary = run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert broker.extra["portfolio"]["weights"]["momentum"] == pytest.approx(0.05)  # probation
    # Only AAPL: BAC's $1.40 traded price fails the gate; AAPL passes because its traded
    # price is $75 (its adjusted 0.75 would fail too).
    assert [(s, side, tif) for s, side, tif, _ in exchange.posts] == [("AAPL", "buy", "day")]
    order = next(iter(exchange.orders.values()))
    notional = Decimal(order["qty"]) * Decimal(order["limit_price"])
    assert Decimal("24.9") < notional <= Decimal(25)  # 0.5 of 0.05 x 1000
    assert order["limit_price"] == "75.75"  # 1% above the latest trade
    assert DAY1.open_ns + MINUTE <= exchange.posts[0][3] < DAY1.open_ns + 60 * MINUTE
    assert Decimal(summary["momentum/AAPL"]["position"]) > 0
    assert summary["fallback/AAPL"]["position"] == "0"
    marks = [r for r in rows(tmp_path, "momentum", "AAPL") if r.get("sleeve_capital")]
    assert [(r["session"], r["sleeve_capital"]) for r in marks] == [("2025-01-06", "50.00")]


def _bought_on_day_one(tmp_path):
    """Momentum on probation buys AAPL on the first session; the run then stops."""
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange)
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]
    clock.now = DAY2.open_ns - 90 * MINUTE  # restarted before the next session
    return clock, exchange


def test_a_sleeve_cut_to_weight_zero_sells_its_holdings_then_goes_shadow(tmp_path):
    clock, exchange = _bought_on_day_one(tmp_path)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.state["weights"]["momentum"] = 0.0  # as if this week's allocation defunded it
    summary = run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    sides = [(s, side, at) for s, side, _, at in exchange.posts]
    assert [(s, side) for s, side, _ in sides] == [("AAPL", "buy"), ("AAPL", "sell")]
    assert DAY2.open_ns + MINUTE <= sides[1][2] < DAY2.open_ns + 60 * MINUTE  # exits run
    assert Decimal(summary["momentum/AAPL"]["position"]) == 0
    shadow = [r for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "shadow"]
    assert [(r["session"], r["target_weight"]) for r in shadow] == [("2025-01-07", 0.5)]


def test_exits_run_when_the_morning_refresh_fails(tmp_path):
    """A failed download leaves no bars for the session; a defunded sleeve still sells."""
    clock, exchange = _bought_on_day_one(tmp_path)
    broker, runner, calls = make(tmp_path, clock, exchange, refresh_error=OSError("offline"))
    runner.state["weights"]["momentum"] = 0.0
    summary = run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert calls["refresh"] and calls["bars"] == []  # the refresh kept failing
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy"), ("AAPL", "sell")]
    assert Decimal(summary["momentum/AAPL"]["position"]) == 0


def test_a_buy_capped_by_the_books_cash_is_logged(tmp_path):
    (tmp_path / "portfolio.toml").write_text(CONFIG.replace("top = 2", "top = 1"))
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange)
    # This week's allocation already gave momentum its whole fraction: AAPL's target is
    # 1.0 x 0.4 x 1000 = $400, the book's entire cash, above what an entry may spend.
    runner.state["weights"] = {"momentum": 0.4, "fallback": 0.6}
    runner.state["allocation"] = {"session": "2025-01-06", "week": "2025-W02"}
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    order = next(iter(exchange.orders.values()))
    assert Decimal(order["qty"]) * Decimal(order["limit_price"]) <= Decimal(400) * Decimal("0.995")
    quality = [r["reason"] for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "quality"]
    assert sum("capped by the book's cash" in r for r in quality) == 1


def test_a_sleeve_run_needs_only_the_total_budget_in_free_cash(tmp_path):
    from hft.trading.command import ROOT

    paper = load_config(ROOT / "configs" / "portfolio-paper.toml")
    budgets = book_budgets(paper)
    assert paper.total_budget == Decimal(5000)

    def start(cash):
        clock = Clock(PRE_OPEN)
        broker = PortfolioBroker(
            Exchange(clock, quotes, cash=cash),
            budgets,
            Costs(0, 0),
            lambda key: budget_gateway(budgets[key]),
            run_dir=tmp_path / f"state-{cash}",
            identity="run",
            clock=clock,
            book_class=OvernightBook,
            total_budget=paper.total_budget,
        )
        broker.close()

    start(Decimal(5000))  # exactly the total budget: the run starts
    with pytest.raises(ValueError, match="cash"):
        start(Decimal("4999.99"))


def test_a_holding_is_trimmed_only_in_a_resizing_session(tmp_path):
    clock, exchange = _bought_on_day_one(tmp_path)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.state["weights"]["momentum"] = 0.02  # capital 20: AAPL's target is now $10
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    # Same ISO week and no new decision (the month started on day one): weights drift.
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]
    clock.now = DAY2.open_ns + 30 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.state["allocation"]["session"] = "2025-01-07"  # this session reallocated
    run(broker, runner, DAY2.open_ns + 50 * MINUTE)
    posts = [(s, side) for s, side, _, _ in exchange.posts]
    assert posts == [("AAPL", "buy"), ("AAPL", "sell")]
    sold = Decimal(list(exchange.orders.values())[-1]["qty"]) * LIVE["AAPL"]
    assert Decimal(14) < sold <= Decimal(15)  # $25 held down to the $10 target
    trims = [r for r in rows(tmp_path, "momentum", "AAPL") if r.get("step") == "trim"]
    assert len(trims) == 1


def test_adjusted_prices_alone_would_gate_out_every_target(tmp_path):
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(
        tmp_path, clock, exchange, bars=lambda through: history(through, factors=False)
    )
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert exchange.posts == []
    picks = next(r for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "picks")
    assert picks["picks"] == [] and picks["gated"] == ["AAPL", "BAC"]


class Watched(Exchange):
    """The paper account of another bot: it holds a stock and has an open order."""

    def __init__(self, clock, prices):
        super().__init__(clock, prices)
        self.positions = {"XYZ": Decimal(3)}
        self.orders["other"] = {"id": "other", "symbol": "XYZ", "status": "new", "_due": None}
        self.requests = []

    def request(self, method, path, body=None):
        self.requests.append((method, path.split("?")[0]))
        if path.startswith("/v2/calendar"):
            return [
                {"session_id": w.session_id, "open_ns": w.open_ns, "close_ns": w.close_ns}
                for w in (DAY1, DAY2)
            ]
        return super().request(method, path, body)


def test_shadow_only_flag_sends_nothing(tmp_path, monkeypatch):
    from hft.trading import command, portfolio_runner

    (tmp_path / "portfolio.toml").write_text(CONFIG)
    write_series(tmp_path, PROBATION_SERIES)  # momentum would get probation money if trading
    clock = Clock(PRE_OPEN)
    exchange = Watched(clock, quotes)
    started = {}

    async def run_until(runner):
        started["runner"] = runner
        runner.clock, runner.sleep = clock, clock.sleep
        return await runner.run(until_ns=DAY1.close_ns + 10 * MINUTE)

    monkeypatch.setattr("hft.broker.AlpacaClient", lambda mode: exchange)
    monkeypatch.setattr("hft.cli._read_credentials", lambda: None)
    monkeypatch.setattr(command, "_run_until_signal", run_until)
    monkeypatch.setattr(command, "ROOT", tmp_path)
    monkeypatch.setattr(
        command, "run_paths", lambda name: (tmp_path / "state" / name, tmp_path / "logs")
    )
    monkeypatch.setattr(
        portfolio_runner, "refresh_daily", lambda root, symbols, *, end, stop=None: None
    )
    monkeypatch.setattr(
        portfolio_runner, "load_live_bars", lambda root, s, *, through: history(through)
    )
    monkeypatch.setattr(
        portfolio_runner,
        "last_trade_prices",
        lambda symbols: {s: (quotes(s, clock()), clock()) for s in symbols},
    )
    args = SimpleNamespace(
        status=False,
        replay=None,
        live=False,
        paper=True,
        symbols=None,
        strategy=f"portfolio:{tmp_path / 'portfolio.toml'}",
        name="portfolio-shadow",
        daily_loss=0.02,
        max_drawdown=0.05,
        max_spread_bps=10.0,
        engine="auto",
        frames="python",
        shadow_only=True,
    )
    # Another bot owns the account's state lock: a shadow run must not need it.
    owner = AccountStateStore("paper-1", "broker-paper", root=tmp_path / "other")
    owner.__enter__()
    try:
        summary = command.handle_trade(args)
    finally:
        owner.__exit__()
    runner = started["runner"]
    assert isinstance(runner.broker, ShadowBroker) and runner.shadow_only
    assert {method for method, _ in exchange.requests} <= {"GET"}
    # The trading calendar is the only broker read: no positions, orders or cash.
    assert {path for _, path in exchange.requests} == {"/v2/calendar"}
    assert exchange.posts == []
    shadow = [r for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "shadow"]
    assert [(r["session"], r["target_weight"]) for r in shadow] == [("2025-01-06", 0.5)]
    (allocation,) = allocator_rows(tmp_path)
    assert allocation["reasons"]["momentum"] == "probation"
    assert allocation["evidence"]["shadow_only"] is True
    assert all(v["position"] == "0" for v in summary.values())
    # The shadow run's journals and state mark the run name: a real start under it is
    # refused before any broker is built, so the two never share state or journals.
    args.shadow_only = False
    with pytest.raises(ValueError, match="holds a shadow-only run"):
        command.handle_trade(args)
    args.shadow_only = True
    # A shadow-only flag on any other strategy is refused.
    args.strategy, args.symbols = "momentum", ["AAPL=100"]
    with pytest.raises(ValueError, match="shadow-only"):
        command.handle_trade(args)


def test_run_kind_check_keeps_shadow_and_real_runs_apart(tmp_path):
    from hft.trading.command import check_run_kind

    state, logs = tmp_path / "state", tmp_path / "logs"
    # An empty run name takes either kind.
    check_run_kind(state, logs, shadow_only=True)
    check_run_kind(state, logs, shadow_only=False)
    # A real run's saved state (broker mode, not "shadow") refuses a shadow start.
    real = AccountStateStore("paper-1", "broker-paper", root=state)
    real.save({"mode": "broker-paper", "identity": "x", "extra": {}, "books": {}})
    with pytest.raises(ValueError, match="holds a real"):
        check_run_kind(state, logs, shadow_only=True)
    check_run_kind(state, logs, shadow_only=False)  # the real run resumes
    # A shadow run's state refuses a real start, and resumes as shadow.
    shadow_state = tmp_path / "shadow-state"
    AccountStateStore("shadow:x", "shadow", root=shadow_state).save(
        {"mode": "shadow", "identity": "x", "extra": {}, "books": {}}
    )
    with pytest.raises(ValueError, match="holds a shadow-only run"):
        check_run_kind(shadow_state, logs, shadow_only=False)
    check_run_kind(shadow_state, logs, shadow_only=True)
    # Journals alone decide too: a start row with shadow_only refuses a real start.
    (logs / "momentum").mkdir(parents=True)
    log = EventLog(logs / "momentum" / "AAPL-1.jsonl", clock=lambda: 1)
    log.write("start", event_ns=1, metadata={"shadow_only": True})
    with pytest.raises(ValueError, match="holds a shadow-only run"):
        check_run_kind(tmp_path / "none", logs, shadow_only=False)
    check_run_kind(tmp_path / "none", logs, shadow_only=True)


def test_entries_missed_in_the_deciding_session_are_sent_in_the_next(tmp_path):
    """No AAPL quote all window on day one: the decision stands and AAPL is bought on day
    two (attempted once), instead of idling the sleeve until the next monthly decision."""
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange)

    def no_aapl_on_day_one(symbols):
        now = clock()
        return {s: (quotes(s, now), now) for s in symbols if s != "AAPL" or now >= DAY2.open_ns - 1}

    runner.prices = no_aapl_on_day_one
    run(broker, runner, DAY1.close_ns + 10 * MINUTE)
    assert exchange.posts == []
    decision = broker.extra["portfolio"]["decisions"]["momentum"]
    assert decision["session"] == "2025-01-06" and "AAPL" in decision["targets"]
    assert decision["entries_session"] is None
    clock.now = DAY2.open_ns - 90 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange)
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]
    assert DAY2.open_ns <= exchange.posts[0][3] < DAY2.open_ns + 60 * MINUTE
    decision = broker.extra["portfolio"]["decisions"]["momentum"]
    assert decision["entries_session"] == "2025-01-07" and decision["entered"] == ["AAPL"]


class Crash(BaseException):
    """The process dies: no handler runs and nothing is saved after this point."""


def test_a_crash_right_after_an_entry_send_never_resends_it_later(tmp_path):
    """The attempt and the decision's `entered` list reach disk in the send's own save."""
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange)
    send = runner._send

    def send_then_crash(*args, **kwargs):
        send(*args, **kwargs)
        raise Crash

    runner._send = send_then_crash
    with pytest.raises(Crash):
        run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]
    for order in exchange.orders.values():
        order["status"] = "expired"  # the buy expires unfilled
    saved = AccountStateStore(broker.account_id, exchange.mode, root=tmp_path / "state").load()
    assert saved["extra"]["portfolio"]["decisions"]["momentum"]["entered"] == ["AAPL"]
    clock.now = DAY2.open_ns - 90 * MINUTE  # restarted the next session
    broker, runner, _ = make(tmp_path, clock, exchange)
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]  # no resend


def test_a_held_name_without_a_trade_price_is_never_marked_at_its_entry_price(tmp_path):
    clock, exchange = _bought_on_day_one(tmp_path)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.state["weights"]["momentum"] = 0.05
    runner.state["marked"] = None
    runner.today_session = runner.bars_session = "2025-01-07"
    runner.today = history("2025-01-06")
    runner.last_prices = {}
    runner.prices = lambda symbols: {}  # no trade for AAPL: the mark must wait
    guard = json.dumps(runner.state["multiday"]["momentum"])
    runner._mark(DAY2, DAY2.open_ns + MINUTE)
    assert runner.state.get("marked") is None
    assert json.dumps(runner.state["multiday"]["momentum"]) == guard  # the index did not move
    runner._mark(DAY2, DAY2.open_ns + 2 * MINUTE)  # retried, noted once
    quality = [r["reason"] for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "quality"]
    assert sum("no trade price for held AAPL" in r for r in quality) == 1
    runner.last_prices = {"AAPL": (Decimal(60), clock())}  # a trade arrives: marked at it
    runner._mark(DAY2, DAY2.open_ns + 3 * MINUTE)
    broker.close()
    assert runner.state["marked"] == "2025-01-07"
    (mark,) = [
        r
        for r in rows(tmp_path, "momentum", "AAPL")
        if r["event"] == "equity" and r.get("session") == "2025-01-07"
    ]
    account = broker.book("momentum", "AAPL").account
    assert Decimal(mark["equity"]) == account.mark(Decimal(60))


def test_documented_guard_reset_command_edits_a_saved_state(tmp_path):
    """The trading spec's load-edit-save command works on a checksummed state file."""
    import subprocess
    import sys

    from hft.trading.command import ROOT

    spec = (ROOT / "docs" / "trading-spec.md").read_text()
    (line,) = [x.strip() for x in spec.splitlines() if "manual-reset" in x]
    assert line.startswith(".venv/bin/python -c ")
    run_dir = tmp_path / ".state" / "trade" / "portfolio"
    store = AccountStateStore("paper-1", "broker-paper", root=run_dir)
    multiday = {"momentum": {"index": "0.9"}, "fallback": {"index": "1"}}
    store.save({"identity": "x", "extra": {"portfolio": {"multiday": multiday}}, "books": {}})
    command = line.replace(".venv/bin/python", sys.executable, 1)
    subprocess.run(command, shell=True, cwd=tmp_path, check=True, capture_output=True)
    state = AccountStateStore("paper-1", "broker-paper", root=run_dir).load()  # checksum ok
    assert state["extra"]["portfolio"]["multiday"] == {"fallback": {"index": "1"}}


def _resized_on_day_two(tmp_path, weight, *, shadow_only=False):
    """AAPL bought for $25 on day one; day two reallocates momentum to `weight`."""
    clock, exchange = _bought_on_day_one(tmp_path)
    broker, runner, _ = make(tmp_path, clock, exchange, shadow_only=shadow_only)
    if not shadow_only:  # a shadow-only run keeps its own state and holds nothing
        runner.state["weights"]["momentum"] = weight
        runner.state["allocation"]["session"] = "2025-01-07"  # this session reallocated
    return clock, exchange, broker, runner


def test_a_held_name_below_its_band_is_topped_up_on_a_resizing_session(tmp_path):
    # Capital $100: AAPL's target is $50, the $25 held is below 75% of it.
    _, exchange, broker, runner = _resized_on_day_two(tmp_path, 0.1)
    held = broker.book("momentum", "AAPL").account.position * LIVE["AAPL"]
    assert held < Decimal("37.5")  # about $25, below 75% of the $50 target
    summary = run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy"), ("AAPL", "buy")]
    order = list(exchange.orders.values())[-1]
    notional = Decimal(order["qty"]) * Decimal(order["limit_price"])
    assert Decimal(50) - held - Decimal("0.1") < notional <= Decimal(50) - held  # want - held
    assert order["limit_price"] == "75.75"
    assert Decimal(summary["momentum/AAPL"]["position"]) * LIVE["AAPL"] > Decimal(
        "49.5"
    )  # fills at the limit
    topups = [r for r in rows(tmp_path, "momentum", "AAPL") if r.get("step") == "topup"]
    assert len(topups) == 1


def test_a_shortfall_inside_the_band_is_not_topped_up(tmp_path):
    # Target $30: $25 held is above 75% of it ($22.50).
    _, exchange, broker, runner = _resized_on_day_two(tmp_path, 0.06)
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]


def test_no_top_up_between_resizing_sessions(tmp_path):
    clock, exchange = _bought_on_day_one(tmp_path)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.state["weights"]["momentum"] = 0.1  # same week, no new decision: weights drift
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]


def test_a_halted_sleeve_gets_no_top_up_but_keeps_its_exits(tmp_path):
    clock, exchange, broker, runner = _resized_on_day_two(tmp_path, 0.1)
    guard = runner.multiday["momentum"]
    guard.halted, guard.halt_peak = "multiday_drawdown", 1e9
    decision = runner.state["decisions"]["momentum"]
    decision["targets"] = {"AAPL": 0.5, "AMD": 0.5}  # AAPL kept, so nothing exits yet
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]
    clock.now = DAY2.open_ns + 30 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange)
    assert runner.multiday["momentum"].halted is not None
    runner.state["decisions"]["momentum"]["targets"] = {"AMD": 1.0}  # AAPL dropped
    run(broker, runner, DAY2.open_ns + 50 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy"), ("AAPL", "sell")]


def test_a_shadow_only_run_journals_shadow_rows_and_sends_no_top_up(tmp_path):
    _, exchange, broker, runner = _resized_on_day_two(tmp_path, 0.1, shadow_only=True)
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy")]  # day one only
    shadow = [r for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "shadow"]
    assert [r["session"] for r in shadow] == ["2025-01-07"]


def test_a_restart_after_a_top_up_was_attempted_does_not_resend_it(tmp_path):
    def away(symbol, at):  # day two trades 5% above the last trade: the top-up rests
        return LIVE[symbol] * (Decimal("1.05") if at >= DAY2.open_ns - 90 * MINUTE else 1)

    clock, exchange, broker, runner = _resized_on_day_two(tmp_path, 0.1)
    exchange.prices = away
    runner.prices = lambda symbols: {s: (LIVE[s], clock()) for s in symbols}
    run(broker, runner, DAY2.open_ns + 20 * MINUTE)  # shutdown cancels the resting buy
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy"), ("AAPL", "buy")]
    assert ["momentum", "AAPL", "topup"] in broker.extra["portfolio"]["attempted"]["keys"]
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.prices = lambda symbols: {s: (LIVE[s], clock()) for s in symbols}
    run(broker, runner, DAY2.open_ns + 40 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("AAPL", "buy"), ("AAPL", "buy")]


def test_an_overnight_book_still_refuses_a_buy_while_long(tmp_path):
    clock, exchange = _bought_on_day_one(tmp_path)
    broker, _, _ = make(tmp_path, clock, exchange)
    broker.refresh()
    book = broker.book("momentum", "AAPL")
    assert book.account.position > 0
    decision = book.submit_order("buy", Decimal(1), "day", LIVE["AAPL"], clock(), limit=Decimal(76))
    assert (decision.allowed, decision.reason) == (False, "already_long")
    broker.close()


def _marks(tmp_path, sleeve, symbol):
    return [r for r in rows(tmp_path, sleeve, symbol) if r["event"] == "equity" and "session" in r]


def test_a_defunded_sleeve_writes_one_closing_mark_after_its_exit_fill(tmp_path):
    """The exit link (with its costs) enters `paper_daily`; nothing is marked afterwards."""
    clock, exchange = _bought_on_day_one(tmp_path)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.state["weights"]["momentum"] = 0.0
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    marks = _marks(tmp_path, "momentum", "AAPL")
    assert [(m["session"], Decimal(m["position"]) > 0) for m in marks] == [
        ("2025-01-06", False),  # marked before the buy filled
        ("2025-01-07", True),  # the session's mark, before the exit filled
        ("2025-01-07", False),  # the closing mark after the fill
    ]
    closing = marks[-1]
    account = broker.book("momentum", "AAPL").account
    assert Decimal(closing["equity"]) == account.cash and Decimal(closing["sleeve_capital"]) == 0
    assert "momentum" not in runner.state.get("closing", {})
    assert closing["session"] == "2025-01-07"
    daily = runner.paper_daily("momentum", before="2025-01-08")
    first = sum(Decimal(m["equity"]) for m in marks[:1]) + sum(
        Decimal(_marks(tmp_path, "momentum", s)[0]["equity"]) for s in ("AMD", "BAC")
    )
    total = account.cash + sum(broker.book("momentum", s).account.cash for s in ("AMD", "BAC"))
    capital = Decimal(marks[0]["sleeve_capital"])
    assert len(daily) == 1 and daily[0] == pytest.approx(float((total - first) / capital))
    before = len(_marks(tmp_path, "momentum", "AAPL"))
    runner._closing_marks(DAY2.open_ns + 40 * MINUTE)  # no second closing mark
    assert len(_marks(tmp_path, "momentum", "AAPL")) == before


def test_a_closing_mark_in_a_later_session_is_measured_on_the_last_capital(tmp_path):
    """Links divide by max(capital, held value) at their first mark (the sleeve_return rule):
    a capital-0 mark that still held is measured on what it held; a flat one starts none."""
    marks = {  # session -> symbol -> (equity, held value)
        "2025-01-06": {"AAPL": (100.0, 100.0)},
        "2025-01-07": {"AAPL": (110.0, 110.0)},
        "2025-01-08": {"AAPL": (105.0, 0.0)},
        "2025-02-03": {"AAPL": (105.0, 0.0)},  # refunded weeks later: no link across the gap
    }
    capital = {"2025-01-06": 200.0, "2025-01-07": 0.0, "2025-01-08": 0.0, "2025-02-03": 200.0}
    returns = PortfolioRunner._paper_returns(marks, capital)
    assert returns == {"2025-01-07": pytest.approx(0.05), "2025-01-08": pytest.approx(-5 / 110)}
    held_more = PortfolioRunner._paper_returns(
        {"a": {"X": (300.0, 300.0)}, "b": {"X": (330.0, 330.0)}}, {"a": 200.0, "b": 200.0}
    )
    assert held_more == {"b": pytest.approx(0.1)}  # held 300 above capital 200


def test_the_shadow_broker_client_reaches_no_mutating_endpoint(tmp_path):
    """Only GET requests pass; every other method and any other helper raises."""
    from hft.trading.portfolio_runner import ReadOnlyClient, ShadowOrderError

    class Spy:
        mode = "broker-paper"

        def __init__(self):
            self.seen = []

        def request(self, method, path, body=None):
            self.seen.append((method, path))
            return {"is_open": False}

        def submit_order(self, *args):  # a mutation helper a richer client might have
            self.seen.append(("submit", args))

    spy = Spy()
    broker = ShadowBroker(
        spy,
        {("momentum", "AAPL"): Decimal(100)},
        Costs(0, 0),
        run_dir=tmp_path,
        identity="run",
        clock=lambda: 0,
    )
    try:
        assert isinstance(broker.client, ReadOnlyClient)
        broker.refresh()
        assert broker.client.request("GET", "/v2/calendar") == {"is_open": False}
        for method in ("POST", "DELETE", "PATCH", "PUT", "get"):
            with pytest.raises(ShadowOrderError):
                broker.client.request(method, "/v2/orders", {"symbol": "AAPL"})
        with pytest.raises(ShadowOrderError):
            broker.client.request("GET", "/v2/orders", {"symbol": "AAPL"})  # a body: not a read
        with pytest.raises(ShadowOrderError):
            broker.client.submit_order("AAPL")
        assert broker.client.mode == "broker-paper"
        assert spy.seen == [("GET", "/v2/clock"), ("GET", "/v2/calendar")]
    finally:
        broker.close()


def test_a_crash_between_the_allocator_row_and_the_save_leaves_one_row(tmp_path):
    """On restart the allocation is made again (no weights were saved) but not re-logged."""
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.session_id = DAY1.session_id

    def crash():
        raise Crash

    broker.save = crash
    with pytest.raises(Crash):
        runner._allocate(DAY1.session_id)
    broker.close()
    assert [r["session"] for r in allocator_rows(tmp_path)] == ["2025-01-06"]
    clock.now += MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange)  # restarted the same morning
    assert not runner.state["weights"]  # the crash lost the applied weights
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert runner.state["weights"] and runner.state["allocation"]["session"] == "2025-01-06"
    assert [r["session"] for r in allocator_rows(tmp_path)] == ["2025-01-06"]


def test_an_allocator_row_after_a_torn_line_starts_on_its_own_line(tmp_path):
    from hft.portfolio.allocator import Allocation, AllocatorLog

    path = tmp_path / "allocator.jsonl"
    path.write_text('{"session": "2025-01-06"}\n{"sess')  # the process died mid-write
    log = AllocatorLog(path)
    assert log.sessions() == {"2025-01-06"}
    log.append("2025-01-13", Allocation({}, 1.0, {}), {})
    lines = path.read_text().splitlines()
    assert lines[1] == '{"sess' and json.loads(lines[2])["session"] == "2025-01-13"
    assert log.sessions() == {"2025-01-06", "2025-01-13"}


def test_an_unpriced_mark_refetches_and_notes_at_most_on_the_retry_cadence(tmp_path):
    """Ticking every second for two minutes with a failing quote fetch: the mark asks for a
    price once per PRICE_RETRY_NS, and the fetch error is noted at most once a minute."""
    from hft.trading.portfolio_runner import PRICE_RETRY_NS

    clock, exchange = _bought_on_day_one(tmp_path)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.state["weights"]["momentum"] = 0.05
    runner.state["marked"] = None
    runner.today_session = runner.bars_session = "2025-01-07"
    runner.today = history("2025-01-06")
    runner.last_prices = {}
    calls = []

    def failing(symbols):
        calls.append(clock())
        raise OSError("rate limited")

    runner.prices = failing
    start = DAY2.open_ns + MINUTE
    for second in range(120):
        clock.now = start + second * NS
        runner._mark(DAY2, clock.now)
    broker.close()
    assert runner.state.get("marked") is None
    assert len(calls) == 120 * NS // PRICE_RETRY_NS
    quality = [r["reason"] for r in rows(tmp_path, "momentum", "AAPL") if r["event"] == "quality"]
    assert sum(r.startswith("price: rate limited") for r in quality) == 2
    assert sum("no trade price for held AAPL" in r for r in quality) == 1


def test_a_restart_between_the_exit_fill_and_the_closing_mark_keeps_its_session(tmp_path):
    """The flag carries the exit's session: the mark lands there even before the next window."""
    clock, exchange = _bought_on_day_one(tmp_path)
    broker, runner, _ = make(tmp_path, clock, exchange)
    runner.state["weights"]["momentum"] = 0.0
    runner._closing_marks = lambda now: None  # dies before the closing mark is written
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert runner.state["closing"] == {"momentum": "2025-01-07"}
    clock.now = DAY2.close_ns + 60 * MINUTE  # restarted after the close: no window, no session
    broker, runner, _ = make(tmp_path, clock, exchange)
    assert runner.session_id is None
    runner._closing_marks(clock.now)
    broker.close()
    closing = [m for m in _marks(tmp_path, "momentum", "AAPL") if m.get("closing")]
    assert [m["session"] for m in closing] == ["2025-01-07"]
    assert runner.state["closing"] == {}


def test_a_stray_jsonl_file_does_not_decide_the_run_kind(tmp_path):
    from hft.trading.command import check_run_kind

    logs = tmp_path / "logs"
    (logs / "momentum").mkdir(parents=True)
    backup = EventLog(logs / "momentum" / "AAPL-backup.jsonl", clock=lambda: 1)
    backup.write("start", event_ns=1, metadata={"shadow_only": True})
    check_run_kind(tmp_path / "none", logs, shadow_only=False)  # not a journal: ignored


# Accruals sleeve wiring (docs/specs/2026-12-28-accruals-sleeve-design.md) -------------

# The second sleeve keeps its name `momentum` (so `write_series` and the drawdown key fit)
# but becomes an accruals sleeve.
ACCRUALS = CONFIG.replace('kind = "momentum"', 'kind = "accruals"')


def test_accruals_kind_registered_everywhere():
    from hft.trading.multiday_guard import MULTIDAY_KINDS
    from hft.trading.portfolio_config import KIND_PARAMS, KINDS, TRADED_KINDS, SleeveConfig

    assert "accruals" in KINDS and "accruals" in TRADED_KINDS and "accruals" in MULTIDAY_KINDS
    assert KIND_PARAMS["accruals"] == {"top": 25}
    sleeve = SleeveConfig("accruals", "accruals", {"fraction": 0.4}, None)
    assert sleeve.traded and sleeve.slots == 25


def test_accruals_needs_its_multiday_limit(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text(ACCRUALS.replace("momentum = 0.08\n", ""))
    with pytest.raises(ValueError, match="multiday_drawdown needs a limit"):
        load_config(path, root=tmp_path)


def test_unknown_kind_raises(tmp_path):
    clock = Clock(PRE_OPEN)
    broker, runner, _ = make(tmp_path, clock, Exchange(clock, quotes))
    try:
        bogus = SimpleNamespace(name="odd", kind="series", params={}, validation_series=None)
        with pytest.raises(ValueError, match="no live trader"):
            runner._make_sleeve(bogus)
    finally:
        broker.close()


def test_accruals_sleeve_built_from_cache_and_validation_edge(tmp_path, monkeypatch):
    from hft.portfolio.sleeves.accruals import EDGE_BPS, AccrualsSleeve
    from hft.trading import portfolio_runner

    seen = {}

    def from_cache(root, symbols, ciks):
        seen.update(root=root, symbols=tuple(symbols), ciks=ciks)
        return portfolio_runner.FactorSource({})

    monkeypatch.setattr(portfolio_runner.FactorSource, "from_cache", staticmethod(from_cache))
    monkeypatch.setattr(portfolio_runner, "filing_ciks", lambda root: {"AAPL": 320193})
    (tmp_path / "portfolio.toml").write_text(ACCRUALS)
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    broker, runner, _ = make(tmp_path, clock, Exchange(clock, quotes))
    broker.close()
    trader = runner.traders["momentum"]  # the sleeve keeps its configured name
    assert isinstance(trader, AccrualsSleeve) and trader.top == 2
    assert seen == {
        "root": portfolio_runner.EARNINGS_ROOT,
        "symbols": SYMBOLS,
        "ciks": {"AAPL": 320193},
    }
    assert trader.expected_edge_bps == EDGE_BPS  # config.json without edge_bps
    config = tmp_path / "series" / "momentum" / "config.json"
    config.write_text(json.dumps({"variant": "accruals", "edge_bps": 99.5}))
    assert portfolio_runner.validation_edge_bps(config.parent) == 99.5
    assert portfolio_runner.validation_edge_bps(None) == EDGE_BPS


def test_filing_ciks_most_frequent_and_missing_cache(tmp_path, monkeypatch):
    import pyarrow as pa

    from hft.ml import earnings
    from hft.trading.portfolio_runner import filing_ciks

    with pytest.raises(FileNotFoundError, match="edgar-8k-broad.parquet is missing"):
        filing_ciks(tmp_path)
    (tmp_path / "edgar-8k-broad.parquet").write_bytes(b"")
    table = pa.table({"symbol": ["A", "A", "A", "B", "B"], "cik": [1, 2, 2, 7, 5]})
    monkeypatch.setattr(earnings, "read_filings", lambda root, name: table)
    assert filing_ciks(tmp_path) == {"A": 2, "B": 5}  # ties go to the smallest CIK


def test_symbols_file_books_and_identity(tmp_path):
    from hft.ml.universe import UNIVERSE
    from hft.trading.command import ROOT, run_identity

    universe = {s.ticker for s in UNIVERSE}
    sp500 = (ROOT / "configs" / "sp500-2026-12-26.txt").read_text()
    names = [line for line in sp500.splitlines() if line and not line.startswith("#")]
    assert len(names) == 493
    (tmp_path / "names.txt").write_text(sp500)
    text = ACCRUALS.replace('symbols = ["AAPL", "AMD", "BAC"]', 'symbols_file = "names.txt"')
    path = tmp_path / "p.toml"
    path.write_text(text)
    config = load_config(path, root=tmp_path)
    budgets = book_budgets(config)
    accruals = {s for k, s in budgets if k == "momentum"}  # the accruals sleeve's name
    fallback = {s for k, s in budgets if k == "fallback"}
    assert len(accruals) == 493 and fallback == {s for s in names if s in universe}
    strategy = parse_strategy(f"portfolio:{path}")
    base = {
        "daily_loss": 0.02,
        "max_drawdown": 0.05,
        "max_spread_bps": 10.0,
        "engine": "python",
        "engine_version": "1",
        "feed": "iex",
    }
    before = run_identity(budgets, strategy, **base)
    (tmp_path / "names.txt").write_text(sp500 + "ZZZZ\n")  # the toml bytes are unchanged
    after = load_config(path, root=tmp_path)
    assert run_identity(book_budgets(after), strategy, **base) != before
    for clash in ('symbols = ["AAPL"]', 'universe = "ml"'):
        path.write_text(clash + "\n" + text)
        with pytest.raises(ValueError, match="one of"):
            load_config(path, root=tmp_path)


def test_data_root_and_default_spread_flow_to_runner(tmp_path):
    text = CONFIG.replace(
        "k = 2.0", 'k = 2.0\ndata_root = "broad"\nhalf_spread_default_bps = 5.0'
    ).replace('["AAPL", "AMD", "BAC"]', '["AAPL", "AMD", "BAC", "ZZZZ"]')
    path = tmp_path / "p.toml"
    path.write_text(text)
    config = load_config(path, root=tmp_path)
    assert config.data_root == tmp_path / "broad" and config.half_spread_default_bps == 5.0
    assert config.sleeve_symbols(config.fallback) == SYMBOLS  # ZZZZ is not an ML name
    budgets = book_budgets(config)
    broker = ShadowBroker(
        Exchange(Clock(PRE_OPEN), quotes),
        budgets,
        Costs(0, 0),
        run_dir=tmp_path / "state",
        identity="run",
        clock=Clock(PRE_OPEN),
    )
    try:
        runner = PortfolioRunner(
            OvernightConfig(
                "test",
                config.symbols,
                budgets,
                parse_strategy(f"portfolio:{path}"),
                log_dir=tmp_path / "logs",
                run_dir=tmp_path / "state",
            ),
            broker,
            [DAY1],
            portfolio=config,
            data_root=config.data_root,
            log_dir=tmp_path / "logs",
            shadow_only=True,
            trials=1,
        )
    finally:
        broker.close()
    assert runner.data_root == tmp_path / "broad"
    assert runner.half_spreads["ZZZZ"] == 5.0
    assert set(runner.traders["fallback"].half_spreads) == set(SYMBOLS)
    # Without the default a non-universe name has no half-spread, as before.
    path.write_text(text.replace("half_spread_default_bps = 5.0", ""))
    assert load_config(path, root=tmp_path).half_spread_default_bps is None
    path.write_text(text.replace("5.0", "-1.0"))
    with pytest.raises(ValueError, match="half_spread_default_bps"):
        load_config(path, root=tmp_path)


def test_real_run_config_unchanged():
    from hft.trading.command import ROOT

    paper = load_config(ROOT / "configs" / "portfolio-paper.toml")
    assert [(s.name, s.kind, s.fraction) for s in paper.sleeves] == [
        ("fallback", "fallback", 1.0),
        ("momentum", "momentum", 0.4),
    ]
    assert paper.total_budget == Decimal(5000)
    assert paper.data_root == ROOT / "data" / "ml" and paper.half_spread_default_bps is None
    budgets = book_budgets(paper)
    assert {s for k, s in budgets if k == "fallback"} == set(paper.symbols)
    assert {s for k, s in budgets if k == "momentum"} == set(paper.symbols)
    assert len(budgets) == 2 * len(paper.symbols) == 136


def test_accruals_config_file_parses():
    from hft.trading.command import ROOT

    config = load_config(ROOT / "configs" / "portfolio-accruals.toml")
    assert config.data_root == ROOT / "data" / "ml-broad"
    assert config.half_spread_default_bps == 5.0 and len(config.symbols) == 493
    accruals = next(s for s in config.sleeves if s.kind == "accruals")
    assert accruals.params["top"] == 25 and accruals.fraction == 0.4
    assert accruals.validation_series == ROOT / "artifacts/portfolio/accruals-oos"
    assert config.multiday_drawdown == {"accruals": 0.10, "fallback": 0.10}
    assert config.allocate_weekday == 0 and accruals.shadow_when_unfunded


def test_broad_config_file_parses():
    from hft.trading.command import ROOT

    config = load_config(ROOT / "configs" / "portfolio-broad.toml")
    assert config.data_root == ROOT / "data" / "ml-broad"
    assert config.half_spread_default_bps == 5.0 and len(config.symbols) == 493
    assert {s.kind for s in config.sleeves} == {"fallback", "momentum"}
    momentum = next(s for s in config.sleeves if s.kind == "momentum")
    assert momentum.validation_series == ROOT / "artifacts/portfolio/momentum-broad-oos"
    assert config.multiday_drawdown == {"momentum": 0.08, "fallback": 0.10}


def test_broad_126_config_file_is_the_aligned_variant_of_the_broad_config():
    from hft.portfolio.sleeves.momentum import MomentumSleeve
    from hft.trading.command import ROOT

    broad = load_config(ROOT / "configs" / "portfolio-broad.toml")
    config = load_config(ROOT / "configs" / "portfolio-broad-126.toml")
    assert config.data_root == broad.data_root and config.symbols == broad.symbols
    assert config.multiday_drawdown == broad.multiday_drawdown
    assert [s.name for s in config.sleeves] == [s.name for s in broad.sleeves]
    momentum = next(s for s in config.sleeves if s.kind == "momentum")
    assert (momentum.params["lookback"], momentum.params["skip"], momentum.params["top"]) == (
        126,
        21,
        10,
    )
    assert momentum.validation_series == ROOT / "artifacts/portfolio/momentum-broad-126-oos"
    old = next(s for s in broad.sleeves if s.kind == "momentum")
    assert "lookback" not in old.params and "skip" not in old.params  # 12-1 stays the default
    assert momentum.fraction == old.fraction
    sleeve = MomentumSleeve(
        top=momentum.params["top"],
        lookback=momentum.params.get("lookback"),
        skip=momentum.params.get("skip"),
    )
    assert (sleeve.lookback, sleeve.skip) == (126, 21)


def test_momentum_lookback_and_skip_parse_and_reach_the_live_sleeve(tmp_path):
    text = CONFIG.replace('kind = "momentum"', 'kind = "momentum"\nlookback = 126\nskip = 21')
    assert text != CONFIG
    path = tmp_path / "p.toml"
    path.write_text(text)
    config = load_config(path, root=tmp_path)
    momentum = next(s for s in config.sleeves if s.kind == "momentum")
    assert (momentum.params["lookback"], momentum.params["skip"]) == (126, 21)
    clock = Clock(PRE_OPEN)
    broker, runner, _ = make(tmp_path, clock, Exchange(clock, quotes))
    try:
        sleeve = runner._make_sleeve(momentum)
        assert (sleeve.lookback, sleeve.skip) == (126, 21) and sleeve.name == momentum.name
    finally:
        broker.close()
    for bad in (
        "lookback = 126",
        "skip = 21",
        "lookback = 0\nskip = 0",
        "lookback = 126\nskip = -1",
    ):
        path.write_text(CONFIG.replace('kind = "momentum"', f'kind = "momentum"\n{bad}'))
        with pytest.raises(ValueError):
            load_config(path, root=tmp_path)
    path.write_text(CONFIG.replace('kind = "fallback"', 'kind = "fallback"\nlookback = 126'))
    with pytest.raises(ValueError, match="unknown settings"):
        load_config(path, root=tmp_path)


@pytest.mark.parametrize("value", [float("nan"), -5.0, 0, "lots", True])
def test_edge_claim_sanity_falls_back(tmp_path, value):
    from hft.portfolio.sleeves.accruals import EDGE_BPS
    from hft.trading.portfolio_runner import validation_edge_bps

    text = json.dumps({"edge_bps": value})  # NaN is written as the JSON extension NaN
    (tmp_path / "config.json").write_text(text)
    assert validation_edge_bps(tmp_path) == EDGE_BPS


# Weekly fundamentals refresh (Task 4) ------------------------------------------------


def _accruals_runner(tmp_path, monkeypatch, fundamentals):
    """A runner with an accruals sleeve on an empty factor source and a fake refresh."""
    from hft.trading import portfolio_runner

    sources = []

    def from_cache(root, symbols, ciks):
        sources.append(root)
        return portfolio_runner.FactorSource({})

    monkeypatch.setattr(portfolio_runner.FactorSource, "from_cache", staticmethod(from_cache))
    monkeypatch.setattr(portfolio_runner, "filing_ciks", lambda root: {"AAPL": 320193})
    monkeypatch.setattr(portfolio_runner, "EARNINGS_ROOT", tmp_path / "earnings")
    (tmp_path / "portfolio.toml").write_text(ACCRUALS)
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    broker, runner, calls = make(
        tmp_path, clock, Exchange(clock, quotes), fundamentals=fundamentals
    )
    return clock, broker, runner, calls, sources


def _fundamentals_rows(tmp_path):
    path = tmp_path / "logs" / "fundamentals.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_step_due_once_per_iso_week(tmp_path, monkeypatch):
    from hft.portfolio.fundamentals_refresh import RefreshReport

    seen = []

    def fundamentals(root, symbols, ciks, *, since, stop):
        seen.append((root, tuple(symbols), ciks, since))
        return RefreshReport(1, ["AAPL"], [], "2025-01-06")

    _, broker, runner, calls, sources = _accruals_runner(tmp_path, monkeypatch, fundamentals)
    run(broker, runner, DAY2.close_ns + 60 * NS)  # DAY1 and DAY2 share ISO week 2025-W02
    assert seen == [(tmp_path / "earnings", SYMBOLS, {"AAPL": 320193}, None)]
    (row,) = _fundamentals_rows(tmp_path)
    assert row["event"] == "fundamentals_refresh" and row["session"] == DAY1.session_id
    assert row["refreshed"] == ["AAPL"] and row["cursor"] == "2025-01-06" and "error" not in row
    assert len(sources) == 2  # built once, rebuilt once after the refresh
    assert runner.state["fundamentals"]["week"] == "2025-W02"
    assert calls["refresh"]  # the bars refresh still ran first


def test_refresh_failure_sets_retry_and_keeps_running(tmp_path, monkeypatch):
    from hft.portfolio.fundamentals_refresh import RefreshReport

    attempts, decided = [], []

    def fundamentals(root, symbols, ciks, *, since, stop):
        attempts.append(since)
        if len(attempts) == 1:
            raise TimeoutError("lock busy")
        # DAY2's retry: the trade step already decided on the failure day.
        decided.append(runner.state["decisions"].get("momentum", {}).get("session"))
        return RefreshReport(1, [], [], "2025-01-07")

    _, broker, runner, _calls, sources = _accruals_runner(tmp_path, monkeypatch, fundamentals)
    run(broker, runner, DAY2.close_ns + 60 * NS)
    first, second = _fundamentals_rows(tmp_path)
    assert first["session"] == DAY1.session_id and first["error"] == "TimeoutError: lock busy"
    assert second["session"] == DAY2.session_id and "error" not in second
    assert len(attempts) == 2 and len(sources) == 2  # the failed run kept the first source
    assert decided == [DAY1.session_id]  # the trade step ran on the failure day


def test_missing_user_agent_names_the_variable(monkeypatch, tmp_path):
    from hft.ml.earnings import EdgarError
    from hft.trading import portfolio_runner

    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    with pytest.raises(EdgarError, match="SEC_EDGAR_USER_AGENT"):
        portfolio_runner._edgar_refresh(tmp_path, ["AAPL"], {"AAPL": 1}, since=None)


def test_no_accruals_sleeve_no_refresh(tmp_path):
    def fundamentals(*args, **kwargs):
        raise AssertionError("no accruals sleeve: never called")

    clock = Clock(PRE_OPEN)
    broker, runner, _ = make(tmp_path, clock, Exchange(clock, quotes), fundamentals=fundamentals)
    run(broker, runner, DAY1.close_ns + 60 * NS)
    assert _fundamentals_rows(tmp_path) == [] and "fundamentals" not in runner.state


def test_shutdown_stops_a_running_refresh(tmp_path, monkeypatch):
    import threading

    started, stops = threading.Event(), []

    def fundamentals(root, symbols, ciks, *, since, stop):
        started.set()
        stop.wait(5)
        stops.append(stop.is_set())
        raise RuntimeError("stopped")

    _, broker, runner, _calls, _sources = _accruals_runner(tmp_path, monkeypatch, fundamentals)
    run(broker, runner, DAY1.open_ns)  # pre-open only: the worker is still running at exit
    assert started.is_set() and runner.refresher is not None
    assert runner.refresher.thread.daemon
    runner.refresher.join(5)
    assert stops == [True]


def test_a_partial_refresh_still_loads_bars_and_keeps_retrying(tmp_path):
    from hft.portfolio.live_bars import PartialRefreshError

    clock = Clock(PRE_OPEN)
    error = PartialRefreshError("daily refresh failed for 1 symbols: ['BAC']", ["BAC"], 4)
    broker, runner, calls = make(tmp_path, clock, Exchange(clock, quotes), refresh_error=error)
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert len(calls["bars"]) == 1 and runner.bars is not None  # loaded once, not per retry
    assert runner.bars_session == DAY1.session_id
    assert len(calls["refresh"]) >= 3  # retried on the 10-minute cadence
    assert runner.state.get("refreshed") != DAY1.session_id
    assert not any(r["event"] == "refresh_partial" for r in rows(tmp_path, "momentum", "AAPL"))
    path = tmp_path / "logs" / "refresh.jsonl"
    partial = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(partial) == len(calls["refresh"])  # one row per retry, not per book
    assert partial[0]["session"] == DAY1.session_id and partial[0]["failed"] == ["BAC"]
    assert partial[0]["succeeded"] == 4 and partial[0]["retry_at"] > partial[0]["event_ns"]


def test_a_total_history_failure_leaves_no_bars(tmp_path):
    from hft.history import HistoryError

    clock = Clock(PRE_OPEN)
    error = HistoryError("daily refresh failed for 5 symbols")
    broker, runner, calls = make(tmp_path, clock, Exchange(clock, quotes), refresh_error=error)
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert len(calls["refresh"]) >= 3 and calls["bars"] == [] and runner.bars is None


def test_a_broker_outage_halts_the_portfolio_run_with_two_rows_per_book(tmp_path):
    """2026-12-31: eight hours of failing GETs wrote 312,400 quality rows over 550 books."""
    from test_trading_overnight import OutageExchange

    from hft.trading.overnight import RunHaltedError

    clock = Clock(PRE_OPEN)
    exchange = OutageExchange(clock, quotes)
    broker, runner, calls = make(tmp_path, clock, exchange)
    exchange.failing = -1  # every GET fails from the first tick on
    with pytest.raises(RunHaltedError):
        run(broker, runner, DAY2.close_ns)
    errors = [
        json.loads(line) for line in (tmp_path / "logs" / "errors.jsonl").read_text().splitlines()
    ]
    assert errors[-1]["event"] == "halted" and len(errors) <= 14
    assert "Temporary failure in name resolution" in errors[0]["reason"]
    for sleeve, symbol in runner.keys:
        quality = [r["reason"] for r in rows(tmp_path, sleeve, symbol) if r["event"] == "quality"]
        assert len(quality) == 2 and quality[1].startswith("halted:")
        assert rows(tmp_path, sleeve, symbol)[-1]["event"] == "finish"
    assert exchange.posts == [] and calls["refresh"] == []  # nothing ran past the broker


def test_a_stop_request_during_the_refresh_skips_the_decisions(tmp_path):
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, calls = make(tmp_path, clock, exchange)
    stopped_refresh = runner.refresh

    def refresh(root, symbols, *, end):
        from hft.portfolio.live_bars import RefreshStoppedError

        stopped_refresh(root, symbols, end=end)
        runner.request_stop()  # SIGTERM arrives while the refresh runs
        raise RefreshStoppedError("refresh stopped after 1 of 5 symbols for shutdown")

    runner.refresh = refresh
    run(broker, runner, DAY1.close_ns)
    assert len(calls["refresh"]) == 1
    assert calls["bars"] == [] and exchange.posts == []  # no decision after the stop
    assert clock() < DAY1.open_ns  # the loop ended at once, not at the run's end
    for sleeve, symbol in runner.keys:
        assert rows(tmp_path, sleeve, symbol)[-1]["event"] == "finish"


def test_the_default_refresh_passes_the_stop_flag(tmp_path, monkeypatch):
    from hft.trading import portfolio_runner

    seen = []
    monkeypatch.setattr(
        portfolio_runner,
        "refresh_daily",
        lambda root, symbols, *, end, stop: seen.append(stop()),
    )
    clock = Clock(PRE_OPEN)
    broker, runner, _calls = make(tmp_path, clock, Exchange(clock, quotes), default_refresh=True)
    try:
        runner.refresh(tmp_path, [], end=date(2025, 1, 5))
        runner.request_stop()
        runner.refresh(tmp_path, [], end=date(2025, 1, 5))
    finally:
        broker.close()
    assert seen == [False, True]


# Weight override: the forward-evidence tier (issue #81) ---------------------------------------

REASON = "forward paper evidence; not research-funded"
PIN = f'weight_override = 0.4\noverride_reason = "{REASON}"'
WITH_OVERRIDE = CONFIG.replace("top = 2", f"top = 2\n{PIN}")
assert WITH_OVERRIDE != CONFIG


def test_weight_override_parses_into_the_sleeve(tmp_path):
    from hft.portfolio.allocator import WeightOverride

    path = tmp_path / "p.toml"
    path.write_text(WITH_OVERRIDE)
    config = load_config(path, root=tmp_path)
    momentum = next(s for s in config.sleeves if s.name == "momentum")
    assert momentum.override == WeightOverride(0.4, REASON)
    assert config.fallback.override is None
    # The two keys are not kind parameters, so they never reach the sleeve constructors.
    assert momentum.params == {"top": 2, "fraction": 0.4}


def _toml(text):
    """CONFIG-based text with a second traded sleeve, for the rules across sleeves."""
    return text.replace("momentum = 0.08", "momentum = 0.08\naccruals2 = 0.10") + (
        '\n[[sleeves]]\nname = "accruals2"\nkind = "accruals"\nfraction = 0.3\n'
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        # Above the allocator cap (0.40), though within the sleeve's own fraction.
        (
            CONFIG.replace("fraction = 0.4", "fraction = 0.7").replace(
                "top = 2", 'top = 2\nweight_override = 0.5\noverride_reason = "x"'
            ),
            "above the allocator cap 0.4",
        ),
        # Each override is within the cap, but together they are not.
        (
            _toml(CONFIG.replace("fraction = 0.4", "fraction = 0.3")).replace(
                "top = 2", 'top = 2\nweight_override = 0.25\noverride_reason = "x"'
            )
            + 'weight_override = 0.25\noverride_reason = "x"\n',
            "sum to 0.5, above the allocator cap 0.4",
        ),
        # The reason is required, and not blank.
        (CONFIG.replace("top = 2", "top = 2\nweight_override = 0.4"), "needs an override_reason"),
        (
            CONFIG.replace("top = 2", 'top = 2\nweight_override = 0.4\noverride_reason = "  "'),
            "override_reason must not be empty",
        ),
        (
            CONFIG.replace("top = 2", 'top = 2\noverride_reason = "why"'),
            "override_reason without a weight_override",
        ),
        # The weight itself.
        (
            CONFIG.replace("top = 2", 'top = 2\nweight_override = 0\noverride_reason = "x"'),
            r"weight_override must be in \(0, 1\]",
        ),
        (
            CONFIG.replace("top = 2", 'top = 2\nweight_override = "0.4"\noverride_reason = "x"'),
            "weight_override must be a number",
        ),
        # The sleeve's own fraction would clip it silently.
        (
            CONFIG.replace("fraction = 0.4", "fraction = 0.3").replace(
                "top = 2", 'top = 2\nweight_override = 0.35\noverride_reason = "x"'
            ),
            "above its fraction 0.3",
        ),
        # The fallback takes the remainder; a series sleeve holds nothing.
        (
            CONFIG.replace("names = 2", 'names = 2\nweight_override = 0.2\noverride_reason = "x"'),
            "fallback sleeve takes the allocator's remainder",
        ),
        (
            CONFIG
            + '\n[[sleeves]]\nname = "idea"\nkind = "series"\nvalidation_series = "series/idea"\n'
            + 'weight_override = 0.1\noverride_reason = "x"\n',
            "holds nothing",
        ),
    ],
    ids=[
        "above-the-cap",
        "sum-above-the-cap",
        "missing-reason",
        "blank-reason",
        "reason-without-weight",
        "zero-weight",
        "text-weight",
        "above-its-fraction",
        "on-the-fallback",
        "on-a-series-sleeve",
    ],
)
def test_bad_weight_overrides_are_rejected_at_load(tmp_path, text, message):
    path = tmp_path / "bad.toml"
    path.write_text(text)
    with pytest.raises((ValueError, TypeError), match=message):
        load_config(path, root=tmp_path)


def test_overrides_exactly_at_the_cap_load(tmp_path):
    two = _toml(CONFIG.replace("fraction = 0.4", "fraction = 0.3")).replace(
        "top = 2", 'top = 2\nweight_override = 0.2\noverride_reason = "x"'
    )
    path = tmp_path / "two.toml"
    path.write_text(two + 'weight_override = 0.2\noverride_reason = "y"\n')
    config = load_config(path, root=tmp_path)
    assert [s.override.weight for s in config.sleeves if s.override] == [0.2, 0.2]
    # A smaller allocator cap tightens the same file.
    path.write_text(two + 'weight_override = 0.2\noverride_reason = "y"\n[allocator]\ncap = 0.3\n')
    with pytest.raises(ValueError, match="sum to 0.4, above the allocator cap 0.3"):
        load_config(path, root=tmp_path)


def test_overrides_that_could_push_fixed_weights_above_one_are_rejected(tmp_path):
    """Probation and override weights are never scaled, so a config may not let them exceed 1."""
    fits = _toml(WITH_OVERRIDE) + "\n[allocator]\nprobation = 0.4\n"  # 0.4 + one other x 0.4
    too_many = fits.replace("accruals2 = 0.10", "accruals2 = 0.10\naccruals3 = 0.10") + (
        '\n[[sleeves]]\nname = "accruals3"\nkind = "accruals"\nfraction = 0.2\n'
    )  # 0.4 + two others x 0.4 = 1.2
    path = tmp_path / "p.toml"
    path.write_text(fits)
    assert load_config(path, root=tmp_path).allocator.probation == 0.4
    path.write_text(too_many)
    with pytest.raises(ValueError, match="scale a pinned weight down"):
        load_config(path, root=tmp_path)
    # The same sleeves without a pin load: an evidence-only config is never refused here.
    path.write_text(too_many.replace(PIN, ""))
    assert len(load_config(path, root=tmp_path).sleeves) == 4


def test_a_weight_override_changes_the_run_identity(tmp_path):
    from hft.trading.command import run_identity

    base = {
        "daily_loss": 0.02,
        "max_drawdown": 0.05,
        "max_spread_bps": 10.0,
        "engine": "python",
        "engine_version": "1",
        "feed": "iex",
    }
    identities = []
    for name, text in (("plain", CONFIG), ("pinned", WITH_OVERRIDE)):
        path = tmp_path / f"{name}.toml"
        path.write_text(text)
        budgets = book_budgets(load_config(path, root=tmp_path))
        identities.append(
            (budgets, run_identity(budgets, parse_strategy(f"portfolio:{path}"), **base))
        )
    # The books and budgets are the same: only the file's bytes tell the two runs apart.
    assert identities[0][0] == identities[1][0]
    assert identities[0][1] != identities[1][1]


def test_a_weight_override_sizes_the_sleeve_and_is_logged(tmp_path):
    (tmp_path / "portfolio.toml").write_text(WITH_OVERRIDE)
    write_series(tmp_path, PROBATION_SERIES)  # evidence alone would give probation: 5%
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange)
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    (row,) = allocator_rows(tmp_path)
    assert row["weights"]["momentum"] == 0.4 and row["reasons"] == {"momentum": "override"}
    # The row says what the evidence alone gave: probation, from the positive validation mean.
    assert row["overrides"] == {
        "momentum": {
            "weight_override": 0.4,
            "override_reason": REASON,
            "applied": True,
            "evidence_tier": "probation",
            "evidence_weight": 0.05,
        }
    }
    assert row["evidence"]["applied_weights"] == pytest.approx({"momentum": 0.4, "fallback": 0.6})
    assert broker.extra["portfolio"]["weights"] == pytest.approx({"momentum": 0.4, "fallback": 0.6})
    # Sized from the pinned weight: 0.5 of 0.40 x 1000 (probation would be 0.5 of 0.05 x 1000).
    order = next(iter(exchange.orders.values()))
    notional = Decimal(order["qty"]) * Decimal(order["limit_price"])
    assert Decimal("199.5") < notional <= Decimal(200)
    marks = [r for r in rows(tmp_path, "momentum", "AAPL") if r.get("sleeve_capital")]
    assert [(r["session"], r["sleeve_capital"]) for r in marks] == [("2025-01-06", "400.00")]


def test_an_evidence_only_run_writes_the_original_allocator_row(tmp_path):
    write_series(tmp_path, PROBATION_SERIES)
    clock = Clock(PRE_OPEN)
    broker, runner, _ = make(tmp_path, clock, Exchange(clock, quotes))
    run(broker, runner, DAY1.open_ns + 5 * MINUTE)
    (row,) = allocator_rows(tmp_path)
    assert set(row) == {"session", "weights", "fallback", "reasons", "evidence"}
    assert row["reasons"] == {"momentum": "probation"}
    assert row["weights"]["momentum"] == pytest.approx(0.05)


def test_only_the_v2_config_carries_a_weight_override():
    from hft.trading.command import ROOT

    paths = sorted((ROOT / "configs").glob("portfolio-*.toml"))
    assert {p.name for p in paths} >= {"portfolio-accruals.toml", "portfolio-v2.toml"}
    for path in paths:
        pinned = [s.name for s in load_config(path).sleeves if s.override is not None]
        assert pinned == (["accruals"] if path.name == "portfolio-v2.toml" else []), path.name


def test_v2_config_file_is_the_accruals_config_with_a_forward_evidence_weight():
    from hft.portfolio.allocator import SleeveEvidence, allocate
    from hft.trading.command import ROOT, run_identity

    path = ROOT / "configs" / "portfolio-v2.toml"
    config = load_config(path)
    shadow_path = ROOT / "configs" / "portfolio-accruals.toml"
    shadow = load_config(shadow_path)
    assert config.data_root == ROOT / "data" / "ml-broad"
    assert config.total_budget == Decimal(5000) and config.half_spread_default_bps == 5.0
    assert len(config.symbols) == 493
    assert config.multiday_drawdown == {"accruals": 0.10, "fallback": 0.10}
    assert {s.kind for s in config.sleeves} == {"fallback", "accruals"}  # momentum is retired
    # Everything but the override is the accruals shadow run's setup.
    for field in (
        "total_budget",
        "k",
        "symbols",
        "data_root",
        "half_spread_default_bps",
        "refresh_time",
        "trade_window",
        "allocate_weekday",
        "allocator",
        "multiday_drawdown",
    ):
        assert getattr(config, field) == getattr(shadow, field), field
    assert [(s.name, s.kind, s.params, s.validation_series) for s in config.sleeves] == [
        (s.name, s.kind, s.params, s.validation_series) for s in shadow.sleeves
    ]
    accruals = next(s for s in config.sleeves if s.kind == "accruals")
    assert accruals.override is not None and accruals.override.weight == 0.40
    assert "forward paper evidence" in accruals.override.reason
    assert "not research-funded" in accruals.override.reason
    # The allocator pins accruals at the cap and leaves the fallback the 0.60 remainder.
    evidence = {"accruals": SleeveEvidence(np.full(60, 0.001), np.empty(0), 1, None)}
    allocation = allocate(evidence, config.allocator, overrides={"accruals": accruals.override})
    assert allocation.reasons == {"accruals": "override"}
    applied = {
        "accruals": min(allocation.weights["accruals"], accruals.fraction),
        "fallback": min(allocation.fallback, config.fallback.fraction),
    }
    assert applied == pytest.approx({"accruals": 0.40, "fallback": 0.60})
    assert sum(applied.values()) == pytest.approx(1.0)
    # A new run identity: different file bytes and one more book.
    base = {
        "daily_loss": 0.02,
        "max_drawdown": 0.05,
        "max_spread_bps": 10.0,
        "engine": "python",
        "engine_version": "1",
        "feed": "iex",
    }
    # The shadow run's books plus one for the fallback's cash holding (SGOV).
    assert book_budgets(config) == {**book_budgets(shadow), ("fallback", "SGOV"): Decimal(5000)}
    v2 = run_identity(book_budgets(config), parse_strategy(f"portfolio:{path}"), **base)
    old = run_identity(book_budgets(shadow), parse_strategy(f"portfolio:{shadow_path}"), **base)
    assert v2 != old


def test_v2_config_holds_idle_fallback_cash_in_sgov_under_a_new_identity(tmp_path):
    """portfolio-v2 has not started: adding the holding changes its bytes, books and identity."""
    import hashlib

    from hft.trading.command import ROOT, run_identity

    path = ROOT / "configs" / "portfolio-v2.toml"
    config = load_config(path)
    assert config.cash_symbols == {"fallback": "SGOV"}
    assert config.fallback.fraction == 1.0
    # The file before this change: the same bytes without the setting and its comment block.
    lines = path.read_text().splitlines(keepends=True)
    end = next(i for i, line in enumerate(lines) if line.startswith("cash_symbol")) + 1
    start = end - 1
    while lines[start - 1].startswith("#"):
        start -= 1  # the comment lines right above the setting
    previous = "".join(lines[:start] + lines[end:])
    digest = hashlib.sha256(previous.encode()).hexdigest()
    assert digest == "5b606c5fba3d01c90d027088bfb8c3ffa4e7256a35e78f2ba71559546e0deb2d"
    old_path = tmp_path / "portfolio-v2.toml"
    old_path.write_text(previous)
    old = load_config(old_path, root=ROOT)
    assert old.cash_symbols == {}
    books, old_books = book_budgets(config), book_budgets(old)
    assert books == {**old_books, ("fallback", "SGOV"): Decimal("5000.00")}
    base = {
        "daily_loss": 0.02,
        "max_drawdown": 0.05,
        "max_spread_bps": 10.0,
        "engine": "python",
        "engine_version": "1",
        "feed": "iex",
    }
    new_id = run_identity(books, parse_strategy(f"portfolio:{path}"), **base)
    old_id = run_identity(old_books, parse_strategy(f"portfolio:{old_path}"), **base)
    assert new_id != old_id


def test_v2_fallback_contingency_is_the_v2_config_without_its_accruals_sleeve():
    """The contingency for the 2027-01-04 restructure if the family J amendment fails: the v2
    file without the accruals sleeve, so the trend-filtered basket and its cash yield hold the
    whole budget, under a run identity of its own."""
    from hft.portfolio.allocator import allocate
    from hft.trading.command import ROOT, run_identity

    path = ROOT / "configs" / "portfolio-v2-fallback.toml"
    header = path.read_text().splitlines()[0].lower()
    assert header == (
        "# contingency for the 2027-01-04 restructure if the family j amendment fails: "
        "trend-filtered holding plus cash yield only"
    )
    config = load_config(path)
    v2 = load_config(ROOT / "configs" / "portfolio-v2.toml")
    assert [(s.name, s.kind) for s in config.sleeves] == [("fallback", "fallback")]
    fallback = config.fallback
    assert fallback.fraction == 1.0 and fallback.override is None
    assert (fallback.params, fallback.cash_symbol) == (v2.fallback.params, "SGOV")
    assert config.multiday_drawdown == {"fallback": 0.10}
    for field in (
        "total_budget",
        "k",
        "symbols",
        "data_root",
        "half_spread_default_bps",
        "refresh_time",
        "trade_window",
        "allocate_weekday",
        "allocator",
    ):
        assert getattr(config, field) == getattr(v2, field), field
    # The fallback's books of v2, the SGOV book included, and nothing else.
    books = book_budgets(config)
    assert books == {
        key: budget for key, budget in book_budgets(v2).items() if key[0] == "fallback"
    }
    assert books[("fallback", "SGOV")] == Decimal(5000)
    # No research sleeve: the allocator leaves the fallback the whole budget.
    allocation = allocate({}, config.allocator, overrides={})
    assert (allocation.weights, allocation.fallback) == ({}, 1.0)
    # A run identity of its own, unlike v2's and every other portfolio config's.
    base = {
        "daily_loss": 0.02,
        "max_drawdown": 0.05,
        "max_spread_bps": 10.0,
        "engine": "python",
        "engine_version": "1",
        "feed": "iex",
    }
    identities = {
        other.name: run_identity(
            book_budgets(load_config(other)), parse_strategy(f"portfolio:{other}"), **base
        )
        for other in sorted((ROOT / "configs").glob("portfolio-*.toml"))
    }
    assert {"portfolio-v2.toml", "portfolio-v2-fallback.toml"} <= set(identities)
    assert len(set(identities.values())) == len(identities)


def test_documented_by_hand_close_and_flat_check_call_only_the_described_endpoints(
    tmp_path, monkeypatch, capsys
):
    """The restructure procedure's Python blocks run against a fake paper client."""
    import re
    import runpy
    import textwrap

    from hft import broker as broker_module
    from hft.trading.command import ROOT

    text = (ROOT / "docs" / "operations.md").read_text()
    section = text.split("### Restructure to portfolio-v2 (2027-01-05)")[1].split("\n## ")[0]
    blocks = re.findall(r"<<'PY'\n(.*?)\n[ \t]*PY\n", section, flags=re.DOTALL)
    assert len(blocks) == 3  # list, close, flat check
    calls = []
    held = [{"symbol": "AMD", "qty": "0.1"}, {"symbol": "KO", "qty": "0.2"}]

    class Client:
        def __init__(self, mode):
            assert mode == "broker-paper"

        def request(self, method, path, body=None):
            calls.append((method, path))
            if (method, path) == ("GET", "/v2/positions"):
                return list(held)
            if (method, path) == ("GET", "/v2/orders?status=open&limit=500"):
                return []
            if (method, path) == ("GET", "/v2/account"):
                return {"cash": "100256.00"}
            if method == "DELETE" and path.startswith("/v2/positions/"):
                symbol = path.rsplit("/", 1)[1]
                held[:] = [p for p in held if p["symbol"] != symbol]
                return {"symbol": symbol, "side": "sell", "type": "market"}  # the closing order
            raise AssertionError((method, path))

    monkeypatch.setattr(broker_module, "AlpacaClient", Client)
    outputs = []
    for number, block in enumerate(blocks):
        script = tmp_path / f"block{number}.py"
        script.write_text(textwrap.dedent(block) + "\n")
        runpy.run_path(str(script))  # imports the patched `hft.broker.AlpacaClient`
        outputs.append(capsys.readouterr().out)
    assert calls == [
        ("GET", "/v2/positions"),  # block 1: the list, before anything is closed
        ("GET", "/v2/positions"),  # block 2 closes every listed position, one market order each
        ("DELETE", "/v2/positions/AMD"),
        ("DELETE", "/v2/positions/KO"),
        ("GET", "/v2/positions"),  # block 3: the flat check
        ("GET", "/v2/orders?status=open&limit=500"),
        ("GET", "/v2/account"),
    ]
    assert "[('AMD', '0.1'), ('KO', '0.2')]" in outputs[0]
    assert outputs[-1].strip() == "0 positions, 0 open orders, cash 100256.00"


# The pinned accruals sleeve after a mid-month start (the portfolio-v2 switch) ------------------

WIDE = ("AAPL", "ABBV", "ADBE", "AMD", "AMZN", "AVGO")  # ML-universe names: spreads are known
WIDE_PRICE = {"AAPL": 75, "ABBV": 150, "ADBE": 400, "AMD": 400, "AMZN": 200, "AVGO": 150}
V2_SHAPE = """
total_budget = 1000
k = 2.0
symbols = ["AAPL", "ABBV", "ADBE", "AMD", "AMZN", "AVGO"]
allocate_weekday = 0

[multiday_drawdown]
accruals = 0.10
fallback = 0.10

[[sleeves]]
name = "fallback"
kind = "fallback"
fraction = 1.0
names = 2
trend_window = 1000   # longer than the history: the fallback stays in cash

[[sleeves]]
name = "accruals"
kind = "accruals"
fraction = 0.4
top = 3
weight_override = 0.4
override_reason = "forward paper evidence; not research-funded"
"""


def wide_history(through):
    """Business-day rows from 2024-10-01 through `through` for six flat-priced names."""
    end = np.datetime64(through) + np.timedelta64(1, "D")
    days = np.arange(np.datetime64("2024-10-01"), end)
    days = days[np.is_busday(days)]
    closes = np.tile([float(WIDE_PRICE[s]) for s in WIDE], (len(days), 1))
    ones = np.ones_like(closes)
    return Bars(
        days.astype(str), closes.copy(), closes.copy(), closes.copy(), closes, ones, WIDE, None
    )


def wide_quotes(symbol, at):
    return Decimal(WIDE_PRICE[symbol])


def test_the_pinned_accruals_sleeve_buys_on_its_first_session_after_a_mid_month_start(
    tmp_path, monkeypatch
):
    """A run started mid-month decides at its first session, from the month's first row.

    Accruals emits targets on a month's first row only and `_decide` looks back `hold + 3`
    rows, so the January decision is made on 2025-01-06 from the 2025-01-01 row instead of
    waiting for February. The override pins the weight, so the sleeve trades without
    research funding: its evidence alone would leave it at weight 0.
    """
    from hft.ml.fundamentals import FiscalYear
    from hft.portfolio.fundamentals_refresh import RefreshReport
    from hft.trading import portfolio_runner

    def year(accrual):  # accruals = accrual / 100 (assets 100, cfo 0), filed before January
        values = {"revenue": np.nan, "cogs": np.nan, "gross_profit": np.nan}
        values |= {"assets": 100.0, "net_income": accrual, "cfo": 0.0}
        return FiscalYear("2024-09-30", "2024-12-01", "0001", values, 90.0)

    tables = {symbol: [year(float(i))] for i, symbol in enumerate(WIDE)}
    monkeypatch.setattr(
        portfolio_runner.FactorSource,
        "from_cache",
        staticmethod(lambda root, symbols, ciks: portfolio_runner.FactorSource(tables)),
    )
    monkeypatch.setattr(portfolio_runner, "filing_ciks", lambda root: {"AAPL": 320193})
    monkeypatch.setattr(portfolio_runner, "EARNINGS_ROOT", tmp_path / "earnings")
    (tmp_path / "portfolio.toml").write_text(V2_SHAPE)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, wide_quotes)
    broker, runner, _ = make(
        tmp_path,
        clock,
        exchange,
        bars=wide_history,
        prices=wide_quotes,
        fundamentals=lambda root, symbols, ciks, *, since, stop: RefreshReport(
            0, [], [], "2025-01-06"
        ),
    )
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    decision = runner.state["decisions"]["accruals"]
    # Monday 2025-01-06 is not the month's first session: the decision is from the 01-01 row.
    assert decision["session"] == "2025-01-06" and decision["date"] == "2025-01-01"
    assert decision["targets"] == pytest.approx({"AAPL": 1 / 3, "ABBV": 1 / 3, "ADBE": 1 / 3})
    buys = sorted(symbol for symbol, side, _, _ in exchange.posts if side == "buy")
    assert buys == ["AAPL", "ABBV", "ADBE"]
    assert broker.extra["portfolio"]["weights"]["accruals"] == 0.4
