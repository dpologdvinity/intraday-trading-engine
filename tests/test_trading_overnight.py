import asyncio
import json
from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
import pytest

from hft.account import Costs
from hft.calendar import SessionWindow
from hft.data import NS
from hft.strategies import parse_strategy
from hft.trading.broker import PortfolioBroker
from hft.trading.budget import budget_gateway
from hft.trading.overnight import OvernightBook, OvernightConfig, OvernightRunner

DAY1 = SessionWindow("2025-01-06", 1_736_173_800 * NS, 1_736_197_200 * NS)  # 14:30-21:00 UTC
DAY2 = SessionWindow("2025-01-07", DAY1.open_ns + 86_400 * NS, DAY1.close_ns + 86_400 * NS)
START = DAY1.close_ns - 3600 * NS  # 15:00 ET


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.now += int(seconds * NS)
        await asyncio.sleep(0)


class Exchange:
    """Paper account with auctions: on-close orders fill at the close, on-open orders and
    pre-open day orders at the next open, day orders immediately while the market is open."""

    mode = "broker-paper"

    def __init__(self, clock, prices, cash=Decimal(5000)):
        self.clock, self.prices, self.cash = clock, prices, cash
        self.positions, self.orders, self.posts = {}, {}, []

    def _price(self, symbol, at):
        return self.prices(symbol, at)

    def _settle(self, order):
        if order["status"] != "new":
            return
        now = self.clock()
        due = order["_due"]
        if due is None or now < due:
            return
        price = self._price(order["symbol"], due)
        if (
            order.get("limit_price")
            and order["side"] == "buy"
            and price > Decimal(order["limit_price"])
        ):
            if order["time_in_force"] != "day":
                order["status"] = "canceled"  # an on-close limit that the close missed
            return
        qty, sign = Decimal(order["qty"]), 1 if order["side"] == "buy" else -1
        self.positions[order["symbol"]] = self.positions.get(order["symbol"], 0) + sign * qty
        self.cash -= sign * qty * price
        order.update(status="filled", filled_qty=order["qty"], filled_avg_price=str(price))
        order["filled_at"] = (
            datetime.fromtimestamp(due / NS, UTC).isoformat().replace("+00:00", "Z")
        )

    def _due(self, body):
        now = self.clock()
        if body["time_in_force"] == "cls":
            return next(w.close_ns for w in (DAY1, DAY2) if w.close_ns > now)
        if body["time_in_force"] == "opg":
            return next(w.open_ns for w in (DAY1, DAY2) if w.open_ns > now)
        window = next((w for w in (DAY1, DAY2) if w.open_ns <= now < w.close_ns), None)
        if window:
            return now
        return next(w.open_ns for w in (DAY1, DAY2) if w.open_ns > now)

    def request(self, method, path, body=None):
        for order in self.orders.values():
            self._settle(order)
        if path.startswith("/v2/account/activities/"):
            return []
        if path == "/v2/account":
            return {"id": "paper-1", "status": "ACTIVE", "cash": str(self.cash)}
        if path == "/v2/clock":
            now = self.clock()
            return {"is_open": any(w.open_ns <= now < w.close_ns for w in (DAY1, DAY2))}
        if path.startswith("/v2/assets?"):
            return []  # empty bulk list: every symbol is looked up by itself
        if path.startswith("/v2/assets/"):
            return {"tradable": True, "fractionable": True, "class": "us_equity"}
        if path == "/v2/positions":
            return [{"symbol": s, "qty": str(q)} for s, q in self.positions.items() if q]
        if path.startswith("/v2/orders?"):
            return [self._public(o) for o in self.orders.values() if o["status"] == "new"]
        if method == "POST":
            self.posts.append((body["symbol"], body["side"], body["time_in_force"], self.clock()))
            order = {
                **body,
                "id": f"o{len(self.orders)}",
                "status": "new",
                "filled_qty": "0",
                "_due": self._due(body),
            }
            self.orders[order["id"]] = order
            self._settle(order)
            return self._public(order)
        if method == "DELETE":
            order = self.orders[path.rsplit("/", 1)[1]]
            if order["status"] == "new":
                order["status"] = "canceled"
            return None
        if path.startswith("/v2/orders/"):
            return self._public(self.orders[path.rsplit("/", 1)[1]])
        raise AssertionError((method, path, body))

    @staticmethod
    def _public(order):
        return {k: v for k, v in order.items() if not k.startswith("_")}


def prices(symbol, at):
    base = {"BIG": Decimal(50), "SMALL": Decimal(400)}[symbol]
    return base * (Decimal("1.02") if at >= DAY2.open_ns else 1)  # +2% overnight


def _run(tmp_path, clock, exchange, budgets, until, guard=None, quotes=None):
    broker = PortfolioBroker(
        exchange,
        budgets,
        Costs(0, 0),
        lambda s: budget_gateway(budgets[s]),
        run_dir=tmp_path / "state",
        identity="run",
        clock=clock,
        book_class=OvernightBook,
    )
    config = OvernightConfig(
        "test",
        tuple(budgets),
        budgets,
        parse_strategy("overnight-drift"),
        log_dir=tmp_path / "logs",
        run_dir=tmp_path / "state",
    )
    runner = OvernightRunner(
        config,
        broker,
        [DAY1, DAY2],
        prices=quotes or (lambda symbols: {s: (prices(s, clock()), clock()) for s in symbols}),
        clock=clock,
        sleep=clock.sleep,
    )
    if guard:
        guard(runner)
    try:
        summary = asyncio.run(runner.run(until_ns=until))
    finally:
        broker.close()
    return summary


def _rows(tmp_path, symbol):
    path = next((tmp_path / "logs").glob(f"{symbol}-*.jsonl"))
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_buys_at_the_close_and_sells_at_the_next_open(tmp_path):
    clock = Clock(START)
    exchange = Exchange(clock, prices)
    summary = _run(tmp_path, clock, exchange, {"BIG": 1000, "SMALL": 100}, DAY2.open_ns + 1800 * NS)
    sides = [(s, side, tif) for s, side, tif, _ in exchange.posts]
    assert sides == [
        ("BIG", "buy", "cls"),  # 19 whole shares use 95% of the cash: closing auction
        ("SMALL", "buy", "day"),  # under one share: fractional day order before the close
        ("BIG", "sell", "opg"),
        ("SMALL", "sell", "day"),  # fractional: day market order sent before 09:28
    ]
    times = [t for *_, t in exchange.posts]
    assert DAY1.close_ns - 15 * 60 * NS <= times[0] < DAY1.close_ns - 10 * 60 * NS
    assert DAY1.close_ns - 3 * 60 * NS <= times[1] < DAY1.close_ns - 60 * NS
    assert DAY2.open_ns - 30 * 60 * NS <= times[2] < DAY2.open_ns - 150 * NS
    assert DAY2.open_ns - 30 * 60 * NS <= times[3] < DAY2.open_ns - 150 * NS
    assert exchange.positions == {"BIG": 0, "SMALL": 0}
    assert summary["BIG"]["trades"] == 1 and summary["SMALL"]["trades"] == 1
    big = Decimal(summary["BIG"]["cash"])
    assert big == Decimal(1000) + 19 * Decimal(50) * Decimal("0.02")  # +2% on 19 shares
    assert Decimal(summary["SMALL"]["cash"]) > Decimal(100)
    rows = _rows(tmp_path, "BIG")
    assert [r["event"] for r in rows].count("trade") == 1
    assert rows[-1]["event"] == "finish"


def test_drawdown_stops_entries_but_held_stock_still_exits(tmp_path):
    clock = Clock(START)
    exchange = Exchange(clock, prices)

    def latched(runner):
        runner.guard.latched = runner.guard.halted = "account_drawdown"

    _run(tmp_path, clock, exchange, {"BIG": 1000}, DAY2.open_ns + 1800 * NS, guard=latched)
    assert exchange.posts == []
    assert any(r.get("reason") == "account_drawdown" for r in _rows(tmp_path, "BIG"))


def test_a_restart_after_the_open_sells_the_overnight_position(tmp_path):
    clock = Clock(START)
    exchange = Exchange(clock, prices)
    budgets = {"BIG": 1000}
    _run(tmp_path, clock, exchange, budgets, DAY1.close_ns + 600 * NS)  # stops overnight
    assert exchange.positions == {"BIG": 19}
    clock.now = DAY2.open_ns + 300 * NS  # missed the pre-open exit
    summary = _run(tmp_path, clock, exchange, budgets, DAY2.open_ns + 900 * NS)
    assert exchange.posts[-1][:3] == ("BIG", "sell", "day")
    assert exchange.positions == {"BIG": 0}
    assert summary["BIG"]["position"] == "0"


def test_auction_orders_must_be_whole_shares(tmp_path):
    clock = Clock(DAY1.close_ns - 900 * NS)
    broker = PortfolioBroker(
        Exchange(clock, prices),
        {"SMALL": 100},
        Costs(0, 0),
        lambda s: budget_gateway(100),
        run_dir=tmp_path / "state",
        identity="run",
        clock=clock,
        book_class=OvernightBook,
    )
    try:
        book = broker.book("SMALL")
        decision = book.submit_order("buy", "0.2", "cls", 400, clock(), limit=400)
        assert decision.reason == "fractional_auction_order"
        assert book.submit_order("buy", 1, "cls", 400, clock()).reason == "buy_needs_limit"
        assert book.submit_order("buy", 1, "cls", 400, clock(), limit=400).reason == "cash_limit"
        assert book.submit_order("buy", "0.2", "day", 400, clock(), limit=400).allowed
    finally:
        broker.close()


def test_scheduled_strategy_is_parsed_and_refused_by_bar_replay():
    from types import SimpleNamespace

    from hft.trading.command import handle_replay

    strategy = parse_strategy("overnight-drift")
    assert strategy.is_scheduled and not strategy.is_rule
    args = SimpleNamespace(
        live=False, replay="2026-10-07", symbols=["NVDA=100"], strategy="overnight-drift"
    )
    with pytest.raises(ValueError, match="multiday_rules"):
        handle_replay(args)


def test_a_latched_drawdown_survives_a_restart(tmp_path):
    clock = Clock(START)
    exchange = Exchange(clock, prices)

    def latched(runner):
        runner.guard.peak = Decimal(10_000)  # equity far below the peak: drawdown latches

    _run(tmp_path, clock, exchange, {"BIG": 1000}, DAY1.close_ns - 600 * NS, guard=latched)
    assert exchange.posts == []
    clock.now = DAY2.close_ns - 3600 * NS
    _run(tmp_path, clock, exchange, {"BIG": 1000}, DAY2.close_ns)
    assert exchange.posts == []  # still halted after the restart


def test_price_failures_are_logged_and_skip_entries_without_stopping(tmp_path):
    clock = Clock(START)
    exchange = Exchange(clock, prices)

    def broken(symbols):
        raise RuntimeError("market data unavailable")

    summary = _run(
        tmp_path, clock, exchange, {"BIG": 1000}, DAY1.close_ns + 600 * NS, quotes=broken
    )
    assert exchange.posts == [] and summary["BIG"]["position"] == "0"
    reasons = [r.get("reason") or "" for r in _rows(tmp_path, "BIG")]
    assert any("market data unavailable" in r for r in reasons)


def test_the_cli_starts_an_overnight_run_on_the_paper_account(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hft.trading import command

    clock = Clock(START)
    exchange = Exchange(clock, prices)
    started = {}

    async def run_once(runner):
        started["runner"] = runner
        return runner.summary()

    monkeypatch.setattr("hft.broker.AlpacaClient", lambda mode: exchange)
    monkeypatch.setattr("hft.cli._read_credentials", lambda: None)
    monkeypatch.setattr("hft.runtime.fetch_calendar", lambda client: [DAY1, DAY2])
    monkeypatch.setattr("hft.calendar.calendar_from_records", lambda records: list(records))
    monkeypatch.setattr(command, "_run_until_signal", run_once)
    monkeypatch.setattr(command, "ROOT", tmp_path)
    monkeypatch.setattr(
        command, "run_paths", lambda name: (tmp_path / "state" / name, tmp_path / "logs" / name)
    )
    args = SimpleNamespace(
        status=False,
        replay=None,
        live=False,
        paper=True,
        symbols=["BIG=1000", "SMALL=100"],
        strategy="overnight-drift",
        name="night",
        daily_loss=0.02,
        max_drawdown=0.05,
        max_spread_bps=10.0,
        engine="auto",
        frames="python",
    )
    summary = command.handle_trade(args)
    runner = started["runner"]
    assert type(runner).__name__ == "OvernightRunner"
    assert type(runner.broker.book("BIG")).__name__ == "OvernightBook"
    assert set(summary) == {"BIG", "SMALL"}


def test_an_on_close_fill_above_its_sizing_cap_is_kept_and_sold_at_the_open(tmp_path):
    def jumpy(symbol, at):
        if at >= DAY2.open_ns:
            return Decimal(57)
        return Decimal(56) if at >= DAY1.close_ns else Decimal(50)  # close 12% above 15:45

    clock = Clock(START)
    exchange = Exchange(clock, jumpy)
    budgets = {"BIG": 1000}
    summary = _run(
        tmp_path,
        clock,
        exchange,
        budgets,
        DAY2.open_ns + 1800 * NS,
        quotes=lambda symbols: {s: (jumpy(s, clock()), clock()) for s in symbols},
    )
    sides = [(s, side, tif) for s, side, tif, _ in exchange.posts]
    assert sides == [("BIG", "buy", "cls"), ("BIG", "sell", "opg")]
    assert exchange.positions == {"BIG": 0} and summary["BIG"]["position"] == "0"
    assert Decimal(summary["BIG"]["cash"]) == Decimal(1000) + 19 * Decimal(1)  # 56 -> 57
    reasons = [r.get("reason") or "" for r in _rows(tmp_path, "BIG")]
    assert any("more than the stock's cash" in r for r in reasons)


def test_a_daily_loss_halt_survives_a_restart_in_the_entry_window(tmp_path):
    clock = Clock(START)
    exchange = Exchange(clock, prices)

    def lost_today(runner):
        runner.guard.day_start = Decimal(10_000)  # equity is far below the day's start

    budgets = {"BIG": 1000}
    _run(tmp_path, clock, exchange, budgets, DAY1.close_ns - 12 * 60 * NS, guard=lost_today)
    assert exchange.posts == []
    # Restarted while the on-close window is still open: the halt must hold.
    _run(tmp_path, clock, exchange, budgets, DAY1.close_ns)
    assert exchange.posts == []


def test_a_contradicting_broker_report_stops_the_run(tmp_path, monkeypatch):
    from hft.broker import BrokerIntegrityError

    clock = Clock(START)
    exchange = Exchange(clock, prices)
    original = OvernightBook.poll

    def contradicted(self):
        if exchange.posts:
            raise BrokerIntegrityError("broker cumulative fill moved backward")
        return original(self)

    monkeypatch.setattr(OvernightBook, "poll", contradicted)
    with pytest.raises(BrokerIntegrityError):
        _run(tmp_path, clock, exchange, {"BIG": 1000}, DAY2.open_ns + 1800 * NS)


class FakePicker:
    def __init__(self):
        self.symbols = ["BIG", "SMALL"]
        self.refreshed, self.opens = [], []

    def refresh(self, today, calendar):
        self.refreshed.append(today)

    def pick(self, today, opens, calendar):
        self.opens.append(opens)
        return ["SMALL", "NOT-IN-RUN"]


def test_news_picks_buy_after_the_open_and_sell_before_the_close(tmp_path):
    from hft.trading.news_picks import NewsPicksRunner

    clock = Clock(START)
    exchange = Exchange(clock, prices)
    budgets = {"BIG": 1000, "SMALL": 100}
    broker = PortfolioBroker(
        exchange,
        budgets,
        Costs(0, 0),
        lambda s: budget_gateway(budgets[s]),
        run_dir=tmp_path / "state",
        identity="run",
        clock=clock,
        book_class=OvernightBook,
    )
    config = OvernightConfig(
        "test",
        tuple(budgets),
        budgets,
        parse_strategy("news-picks:/frozen"),
        log_dir=tmp_path / "logs",
        run_dir=tmp_path / "state",
    )
    picker = FakePicker()
    runner = NewsPicksRunner(
        config,
        broker,
        [DAY1, DAY2],
        picker=picker,
        clock=clock,
        sleep=clock.sleep,
        prices=lambda symbols: {s: (prices(s, clock()), clock()) for s in symbols},
    )
    try:
        summary = asyncio.run(runner.run(until_ns=DAY2.close_ns + 600 * NS))
    finally:
        broker.close()
    assert [d.isoformat() for d in picker.refreshed] == ["2025-01-07"]  # day 1's window had passed
    assert set(picker.opens[0]) >= {"BIG", "SMALL"}
    sides = [(s, side, tif) for s, side, tif, _ in exchange.posts]
    assert sides == [("SMALL", "buy", "day"), ("SMALL", "sell", "day")]
    bought, sold = exchange.posts[0][3], exchange.posts[1][3]
    assert DAY2.open_ns + 60 * NS <= bought < DAY2.open_ns + 600 * NS
    assert DAY2.close_ns - 300 * NS <= sold < DAY2.close_ns
    assert Decimal(summary["SMALL"]["position"]) == 0 and summary["SMALL"]["trades"] == 1
    rows = _rows(tmp_path, "SMALL")
    assert any(r["event"] == "picks" and r["picked"] for r in rows)


def test_last_trade_prices_batches_symbols(monkeypatch):
    from hft.trading import overnight

    calls = []

    class FakeClient:
        def get(self, url, params):
            calls.append((url, params))
            names = params["symbols"].split(",")
            return {"trades": {n: {"p": 10.5, "t": "2025-01-06T14:31:00Z"} for n in names}}

    monkeypatch.setattr(overnight, "_DATA_CLIENT", FakeClient())
    monkeypatch.setattr(overnight, "LATEST_BATCH", 2)
    prices = overnight.last_trade_prices(["AAPL", "MSFT", "KO"])
    assert [c[1]["symbols"] for c in calls] == ["AAPL,MSFT", "KO"]
    assert all(c[0].endswith("/v2/stocks/trades/latest") for c in calls)
    assert prices["KO"] == (Decimal("10.5"), 1_736_173_860 * NS)

    class Missing(FakeClient):
        def get(self, url, params):
            return {"trades": {}}

    monkeypatch.setattr(overnight, "_DATA_CLIENT", Missing())
    with pytest.raises(ValueError, match="no latest trade for AAPL"):
        overnight.last_trade_prices(["AAPL"])


def _momentum_history(month_closes):
    """Daily dates with one close per month-end row, enough for 12-1 momentum."""
    dates = np.arange(
        np.datetime64("2023-12-01"), np.datetime64("2025-01-01"), np.timedelta64(1, "D")
    )
    closes = np.full((len(dates), len(month_closes)), np.nan)
    months = dates.astype("datetime64[M]")
    for s, (early, late) in enumerate(month_closes):
        closes[months == np.datetime64("2023-12"), s] = early
        closes[months == np.datetime64("2024-11"), s] = late
        closes[months == np.datetime64("2024-12"), s] = late
    return dates, closes


def test_momentum_choice_uses_the_twelve_minus_one_window():
    from hft.trading.momentum import choose

    dates, closes = _momentum_history([(100, 110), (100, 150), (100, 90)])
    assert choose(dates, closes, np.datetime64("2025-01"), top=2) == [1, 0]
    assert choose(dates, closes, np.datetime64("2025-02"), top=2) is None  # no January bars yet


def test_momentum_choice_matches_the_backtest():
    import importlib.util
    from pathlib import Path

    from hft.trading.momentum import choose

    spec = importlib.util.spec_from_file_location(
        "longer_horizons", Path(__file__).resolve().parents[1] / "scripts" / "longer_horizons.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(1)
    dates = np.arange(
        np.datetime64("2018-01-01"), np.datetime64("2021-01-01"), np.timedelta64(1, "D")
    )
    dates = dates[np.is_busday(dates)]
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(dates), 15)), axis=0))
    for record in module.momentum(dates, prices, prices, np.zeros(15), top=5):
        month = np.datetime64(record["start"], "M")
        assert (
            choose(
                dates[dates < np.datetime64(month, "D")],
                prices[dates < np.datetime64(month, "D")],
                month,
                5,
            )
            == record["picks"]
        )


def test_momentum_buys_this_months_choice_after_the_open(tmp_path):
    from hft.trading.momentum import MomentumRunner

    clock = Clock(START)
    exchange = Exchange(clock, prices)
    budgets = {"BIG": 1000, "SMALL": 100}
    broker = PortfolioBroker(
        exchange,
        budgets,
        Costs(0, 0),
        lambda s: budget_gateway(budgets[s]),
        run_dir=tmp_path / "state",
        identity="run",
        clock=clock,
        book_class=OvernightBook,
    )
    config = OvernightConfig(
        "test",
        tuple(budgets),
        budgets,
        parse_strategy("momentum"),
        log_dir=tmp_path / "logs",
        run_dir=tmp_path / "state",
    )
    runner = MomentumRunner(
        config,
        broker,
        [DAY1, DAY2],
        data_root=tmp_path,
        closes=lambda root, symbols: _momentum_history([(100, 101), (100, 140)]),
        top=1,
        clock=clock,
        sleep=clock.sleep,
        prices=lambda symbols: {s: (prices(s, clock()), clock()) for s in symbols},
    )
    try:
        summary = asyncio.run(runner.run(until_ns=DAY2.close_ns + 600 * NS))
    finally:
        broker.close()
    assert [(s, side, tif) for s, side, tif, _ in exchange.posts] == [("SMALL", "buy", "day")]
    assert DAY2.open_ns + 60 * NS <= exchange.posts[0][3] < DAY2.open_ns + 3600 * NS
    assert Decimal(summary["SMALL"]["position"]) > 0  # held into the next session
    assert broker.extra["momentum"] == {"month": "2025-01", "symbols": ["SMALL"]}
    assert any(r["event"] == "picks" and r["picked"] for r in _rows(tmp_path, "SMALL"))


def _news_picks(tmp_path, clock, exchange, quotes=prices):
    from hft.trading.news_picks import NewsPicksRunner

    budgets = {"BIG": 1000, "SMALL": 100}
    broker = PortfolioBroker(
        exchange,
        budgets,
        Costs(0, 0),
        lambda s: budget_gateway(budgets[s]),
        run_dir=tmp_path / "state",
        identity="run",
        clock=clock,
        book_class=OvernightBook,
    )
    config = OvernightConfig(
        "test",
        tuple(budgets),
        budgets,
        parse_strategy("news-picks:/frozen"),
        log_dir=tmp_path / "logs",
        run_dir=tmp_path / "state",
    )
    runner = NewsPicksRunner(
        config,
        broker,
        [DAY1, DAY2],
        picker=FakePicker(),
        clock=clock,
        sleep=clock.sleep,
        prices=lambda symbols: {s: (quotes(s, clock()), clock()) for s in symbols},
    )
    return broker, runner


def test_news_picks_cancel_an_entry_the_market_ran_away_from(tmp_path):
    """2026-11-09: STX and WDC day limits 1% above the last trade never filled after a
    gap up; the 3-hour stuck-order rule then stopped the whole run at 12:31."""
    clock = Clock(START)

    def gapped(symbol, at):
        return prices(symbol, at) * (Decimal("1.05") if at >= DAY2.open_ns else 1)

    exchange = Exchange(clock, gapped)
    broker, runner = _news_picks(tmp_path, clock, exchange)
    try:
        summary = asyncio.run(runner.run(until_ns=DAY2.close_ns + 600 * NS))
    finally:
        broker.close()
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("SMALL", "buy")]
    order = next(iter(exchange.orders.values()))
    assert order["status"] == "canceled"
    assert Decimal(summary["SMALL"]["position"]) == 0


def test_news_picks_keep_todays_pick_after_a_restart(tmp_path):
    """2026-11-09: a restart at 12:40 sold SNDK, bought at the open, as if it were left
    over from an earlier day."""
    clock = Clock(START)
    exchange = Exchange(clock, prices)
    broker, runner = _news_picks(tmp_path, clock, exchange)
    try:
        asyncio.run(runner.run(until_ns=DAY2.open_ns + 1800 * NS))
    finally:
        broker.close()
    broker, runner = _news_picks(tmp_path, clock, exchange)
    try:
        asyncio.run(runner.run(until_ns=DAY2.close_ns + 600 * NS))
    finally:
        broker.close()
    sides = [(s, side, at) for s, side, _, at in exchange.posts]
    assert [(s, side) for s, side, _ in sides] == [("SMALL", "buy"), ("SMALL", "sell")]
    assert sides[1][2] >= DAY2.close_ns - 300 * NS


def test_momentum_cancels_a_buy_the_price_ran_away_from(tmp_path):
    from hft.trading.momentum import MomentumRunner

    clock = Clock(START)

    def gapped(symbol, at):
        return prices(symbol, at) * (Decimal("1.05") if at >= DAY2.open_ns else 1)

    exchange = Exchange(clock, gapped)
    budgets = {"BIG": 1000, "SMALL": 100}
    broker = PortfolioBroker(
        exchange,
        budgets,
        Costs(0, 0),
        lambda s: budget_gateway(budgets[s]),
        run_dir=tmp_path / "state",
        identity="run",
        clock=clock,
        book_class=OvernightBook,
    )
    config = OvernightConfig(
        "test",
        tuple(budgets),
        budgets,
        parse_strategy("momentum"),
        log_dir=tmp_path / "logs",
        run_dir=tmp_path / "state",
    )
    runner = MomentumRunner(
        config,
        broker,
        [DAY1, DAY2],
        data_root=tmp_path,
        closes=lambda root, symbols: _momentum_history([(100, 101), (100, 140)]),
        top=1,
        clock=clock,
        sleep=clock.sleep,
        prices=lambda symbols: {s: (prices(s, clock()), clock()) for s in symbols},
    )
    try:
        asyncio.run(runner.run(until_ns=DAY2.close_ns + 600 * NS))
    finally:
        broker.close()
    assert [o["status"] for o in exchange.orders.values()] == ["canceled"]


# Broker outages (2026-12-31 incident) ----------------------------------------------
# A host DNS outage made every broker GET fail from 07:01 to 14:52 ET: the run wrote a
# quality row on every one of its 550 books every 50 s (312,400 rows in a day), never
# halted, hid the exception, and a SIGTERM sent during synchronous work went unhandled.


class OutageExchange(Exchange):
    """`Exchange` whose GETs fail like a DNS outage while `failing` is > 0 (-1: forever)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.failing, self.on_get = 0, None

    def request(self, method, path, body=None):
        if method == "GET" and self.failing:
            from urllib.error import URLError

            from hft.broker import BrokerUnavailableError

            if self.on_get:
                self.on_get()
            self.failing -= 1 if self.failing > 0 else 0
            cause = URLError(OSError(-3, "Temporary failure in name resolution"))
            raise BrokerUnavailableError("GET", cause)
        return super().request(method, path, body)


def _outage_run(tmp_path, clock, exchange, until, *, start=None, **runner_kwargs):
    """A one-stock overnight runner on `exchange`; returns (runner, broker, sleeps)."""
    budgets = {"BIG": 1000}
    broker = PortfolioBroker(
        exchange,
        budgets,
        Costs(0, 0),
        lambda s: budget_gateway(budgets[s]),
        run_dir=tmp_path / "state",
        identity="run",
        clock=clock,
        book_class=OvernightBook,
    )
    config = OvernightConfig(
        "test",
        tuple(budgets),
        budgets,
        parse_strategy("overnight-drift"),
        log_dir=tmp_path / "logs",
        run_dir=tmp_path / "state",
    )
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)
        await clock.sleep(seconds)

    runner = OvernightRunner(
        config,
        broker,
        [DAY1, DAY2],
        prices=lambda symbols: {s: (prices(s, clock()), clock()) for s in symbols},
        clock=clock,
        sleep=sleep,
        **runner_kwargs,
    )
    return runner, broker, sleeps


def _run_level(tmp_path):
    path = tmp_path / "logs" / "errors.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _outage_rows(tmp_path):
    return [r for r in _rows(tmp_path, "BIG") if r["event"] == "quality"]


def test_a_short_outage_backs_off_and_recovers_with_one_run_level_row_per_step(tmp_path):
    clock = Clock(START)
    exchange = OutageExchange(clock, prices)
    runner, broker, _sleeps = _outage_run(tmp_path, clock, exchange, None)
    exchange.failing = 3
    try:
        asyncio.run(runner.run(until_ns=DAY1.close_ns + 600 * NS))
    finally:
        broker.close()
    rows = _run_level(tmp_path)
    assert [r["event"] for r in rows] == ["retry", "retry", "retry", "recovered"]
    assert [r["delay_seconds"] for r in rows[:3]] == [5.0, 10.0, 20.0]  # doubling backoff
    assert all("URLError: OSError: [Errno -3] Temporary failure" in r["reason"] for r in rows[:3])
    assert rows[3]["failures"] == 3
    assert _outage_rows(tmp_path) == []  # a 35 s blip stays out of the per-stock journals
    assert rows[3]["event_ns"] - START == 35 * NS  # waited 5 + 10 + 20 s
    sides = [(s, side, tif) for s, side, tif, _ in exchange.posts]
    assert sides == [("BIG", "buy", "cls")]  # trading resumed: the closing-auction entry


def test_an_outage_past_the_budget_halts_the_run_with_bounded_rows(tmp_path):
    from hft.trading.overnight import RunHaltedError

    clock = Clock(START)
    exchange = OutageExchange(clock, prices)
    runner, broker, _sleeps = _outage_run(tmp_path, clock, exchange, None)
    exchange.failing = -1  # never comes back
    try:
        with pytest.raises(RunHaltedError, match="halted after 30 min of errors"):
            asyncio.run(runner.run(until_ns=DAY2.close_ns))
    finally:
        broker.close()
    rows = _run_level(tmp_path)
    assert rows[-1]["event"] == "halted"
    assert len(rows) <= 14  # one row per backoff step, never one per book per cycle
    delays = [r["delay_seconds"] for r in rows if r["event"] == "retry"]
    assert delays[:7] == [5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 300.0]
    assert max(delays) == 300.0
    assert 1800 * NS <= clock() - START < 2200 * NS
    quality = [r["reason"] for r in _outage_rows(tmp_path)]
    assert len(quality) == 2  # once when the outage passes 5 minutes, once at the halt
    assert "retrying with backoff" in quality[0] and "Temporary failure" in quality[0]
    assert quality[1].startswith("halted:")
    assert _rows(tmp_path, "BIG")[-1]["event"] == "finish"
    assert exchange.posts == []  # no orders after the outage began


def test_the_error_budget_is_configurable(tmp_path):
    from hft.trading.overnight import RunHaltedError

    clock = Clock(START)
    exchange = OutageExchange(clock, prices)
    runner, broker, _sleeps = _outage_run(tmp_path, clock, exchange, None, error_budget=60.0)
    exchange.failing = -1
    try:
        with pytest.raises(RunHaltedError, match="after 1 min"):
            asyncio.run(runner.run(until_ns=DAY2.close_ns))
    finally:
        broker.close()
    assert clock() - START < 200 * NS


def test_a_stop_request_ends_the_backoff_wait_within_a_second(tmp_path):
    clock = Clock(START)
    exchange = OutageExchange(clock, prices)
    runner, broker, sleeps = _outage_run(tmp_path, clock, exchange, None)
    exchange.failing = -1
    stop_at = START + 17 * NS  # inside the third (20 s) backoff wait

    async def sleep(seconds):
        sleeps.append(seconds)
        await clock.sleep(seconds)
        if clock() >= stop_at:
            runner.request_stop()

    runner.sleep = sleep
    try:
        summary = asyncio.run(runner.run(until_ns=DAY2.close_ns))
    finally:
        broker.close()
    assert "BIG" in summary
    assert clock() - stop_at <= 1 * NS  # not the rest of the 20 s step
    assert _rows(tmp_path, "BIG")[-1]["event"] == "finish"


def test_sigterm_during_synchronous_broker_work_stops_the_run(tmp_path):
    """A SIGTERM must register while a tick blocks (refresh, DNS), not only at an await."""
    import os
    import signal

    from hft.trading import command

    clock = Clock(START)
    exchange = OutageExchange(clock, prices)
    runner, broker, _sleeps = _outage_run(tmp_path, clock, exchange, None)
    seen = []

    def kill():
        if not seen:
            os.kill(os.getpid(), signal.SIGTERM)
            seen.append(runner.stop_requested.is_set())  # set before the tick returns

    exchange.on_get, exchange.failing = kill, -1
    before = signal.getsignal(signal.SIGTERM)
    try:
        result = asyncio.run(command._run_until_signal(runner))
    finally:
        broker.close()
    assert seen == [True]
    assert result["stopped"] is True
    assert clock() - START < 10 * NS  # stopped at the first wait, no backoff cycles
    assert _rows(tmp_path, "BIG")[-1]["event"] == "finish"
    assert signal.getsignal(signal.SIGTERM) == before  # handlers restored
