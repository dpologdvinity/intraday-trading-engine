import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from hft.account import Costs
from hft.broker import AlpacaBroker, BrokerHTTPError
from hft.calendar import SessionWindow
from hft.data import NS, Quote
from hft.risk import Snapshot
from hft.sizing import SizingConfig, make_budget_intent
from hft.trading.broker import PortfolioBroker
from hft.trading.budget import budget_gateway

NOW = 1_735_830_000 * NS
SESSION = SessionWindow("2025-01-02", NOW - NS, NOW + 1000 * NS)
LIMITS = SizingConfig(slippage_bps=0, fee_per_share=0)


class Exchange:
    mode = "broker-paper"

    def __init__(self, cash="1000"):
        self.cash = Decimal(cash)
        self.positions = {}
        self.orders = {}
        self.assets = {}
        self.posts = []
        self.reject_posts = False

    def fill(self, symbol, price="100"):
        for order in self.orders.values():
            if order["symbol"] == symbol and order["status"] == "new":
                qty = Decimal(order["qty"])
                order.update(status="filled", filled_qty=order["qty"], filled_avg_price=price)
                sign = 1 if order["side"] == "buy" else -1
                self.positions[symbol] = self.positions.get(symbol, Decimal(0)) + sign * qty
                self.cash -= sign * qty * Decimal(price)

    def request(self, method, path, body=None):
        if path.startswith("/v2/account/activities/"):
            kind = path.split("/")[4].split("?")[0]
            return [
                a for a in getattr(self, "activities", []) if a["activity_type"].startswith(kind)
            ]
        if path == "/v2/account":
            return {"id": "paper-1", "status": "ACTIVE", "cash": str(self.cash)}
        if path == "/v2/clock":
            return {"is_open": True}
        if path.startswith("/v2/assets?"):
            return []  # empty bulk list: every symbol is looked up by itself
        if path.startswith("/v2/assets/"):
            symbol = path.rsplit("/", 1)[1]
            return self.assets.get(
                symbol, {"tradable": True, "fractionable": True, "class": "us_equity"}
            )
        if path == "/v2/positions":
            return [{"symbol": s, "qty": str(q)} for s, q in self.positions.items() if q]
        if path.startswith("/v2/orders?"):
            return [o for o in self.orders.values() if o["status"] == "new"]
        if method == "POST":
            self.posts.append(body["symbol"])
            if self.reject_posts:
                raise BrokerHTTPError(403, "POST")
            order = {
                **body,
                "id": f"o{len(self.orders)}",
                "filled_qty": "0",
                "filled_avg_price": None,
                "status": "new",
            }
            self.orders[order["id"]] = order
            return order
        if ":by_client_order_id?" in path:
            if self.reject_posts:
                raise BrokerHTTPError(404, "GET")
            client_id = path.split("client_order_id=")[1]
            return next(o for o in self.orders.values() if o["client_order_id"] == client_id)
        if path.startswith("/v2/orders/"):
            return self.orders[path.rsplit("/", 1)[1]]
        raise AssertionError((method, path, body))


def portfolio(tmp_path, exchange, budgets=None, identity="run-a"):
    return PortfolioBroker(
        exchange,
        budgets or {"NVDA": 300, "AAPL": 200},
        Costs(0, 0),
        lambda symbol: budget_gateway((budgets or {"NVDA": 300, "AAPL": 200})[symbol]),
        run_dir=tmp_path,
        identity=identity,
        clock=lambda: NOW,
    )


def buy(broker, symbol, action=1):
    book = broker.book(symbol)
    quote = Quote("q", NOW, NOW, Decimal("99.99"), Decimal("100.01"), Decimal(500), Decimal(500))
    intent = make_budget_intent(
        action, book.account, quote, LIMITS, NOW, budget=book.account.initial_cash, symbol=symbol
    )

    def snapshot():
        return Snapshot(
            quote,
            SESSION,
            book.account.position,
            book.account.mark(quote.mid),
            book.account.initial_cash,
            book.account.cash,
            (),
        )

    return book.submit(intent, snapshot, NOW)


def test_two_stocks_trade_independently_and_reconcile(tmp_path):
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        assert buy(broker, "NVDA").allowed and buy(broker, "AAPL").allowed
        assert exchange.posts == ["NVDA", "AAPL"]  # concurrent pending orders per stock
        exchange.fill("NVDA")
        fills = broker.poll()
        assert [s for s, _ in fills] == ["NVDA"]
        assert broker.book("NVDA").account.position > 0
        assert broker.book("AAPL").account.position == 0
        assert broker.reconcile()
    finally:
        broker.close()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda e: e.positions.update(MSFT=Decimal(1)), "flat"),
        (lambda e: setattr(e, "cash", Decimal(100)), "exceed"),
        (
            lambda e: e.assets.update(
                NVDA={"tradable": True, "fractionable": False, "class": "us_equity"}
            ),
            "fractionable",
        ),
    ],
)
def test_startup_refusals(tmp_path, change, message):
    exchange = Exchange()
    change(exchange)
    with pytest.raises(ValueError, match=message):
        portfolio(tmp_path, exchange)


def test_live_mode_is_refused(tmp_path):
    exchange = Exchange()
    exchange.mode = "live"
    with pytest.raises(ValueError, match="paper account only"):
        portfolio(tmp_path, exchange)


def test_foreign_position_and_cash_changes_fail_closed(tmp_path):
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        exchange.positions["MSFT"] = Decimal(1)
        with pytest.raises(RuntimeError, match="unexpected broker position: MSFT"):
            broker.reconcile()
        del exchange.positions["MSFT"]
        exchange.cash += 5
        with pytest.raises(RuntimeError, match="cash mismatch"):
            broker.reconcile()
    finally:
        broker.close()


def test_resume_restores_books_and_refuses_a_changed_identity(tmp_path):
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    buy(broker, "NVDA")
    exchange.fill("NVDA")
    broker.poll()
    position = broker.book("NVDA").account.position
    broker.close()
    resumed = portfolio(tmp_path, exchange)
    try:
        assert resumed.book("NVDA").account.position == position
    finally:
        resumed.close()
    with pytest.raises(ValueError, match="identity changed"):
        portfolio(tmp_path, exchange, identity="run-b")


def test_three_rejections_stop_a_stock_for_the_session(tmp_path):
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        exchange.reject_posts = True
        reasons = [buy(broker, "NVDA").reason for _ in range(4)]
        assert reasons == ["broker_rejected:403"] * 3 + ["rejection_limit"]
        assert exchange.posts == ["NVDA"] * 3
        broker.start_session()
        exchange.reject_posts = False
        assert buy(broker, "NVDA").allowed
    finally:
        broker.close()


def test_portfolio_and_single_stock_broker_share_the_account_lock(tmp_path):
    exchange = Exchange()
    broker = portfolio(tmp_path / "run", exchange)
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            AlpacaBroker(
                exchange,
                "NVDA",
                budget_gateway(300),
                Costs(0, 0),
                state_path=tmp_path / "single",
                initial_cash=300,
                clock=lambda: NOW,
            )
    finally:
        broker.close()


def test_one_failing_book_does_not_hide_another_books_fills(tmp_path, monkeypatch):
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        assert buy(broker, "NVDA").allowed and buy(broker, "AAPL").allowed
        exchange.fill("AAPL")

        def broken():
            raise RuntimeError("lookup failed")

        monkeypatch.setattr(broker.book("NVDA"), "poll", broken)
        fills = broker.poll()
        assert [s for s, _ in fills] == ["AAPL"]
        assert broker.poll_errors == {"NVDA": "lookup failed"}
    finally:
        broker.close()


def test_reconcile_allows_the_brokers_per_fill_cent_rounding(tmp_path):
    """The first paper session stopped on a $0.012 drift after eight fills: the broker
    books each fill's cash to the cent, the ledger keeps exact decimals."""
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        account = broker.book("NVDA").account
        for _ in range(3):  # each round trip leaves the broker 0.8 cents above the ledger
            account.execute(1, Decimal("100.004"), 0, NOW)
            exchange.positions["NVDA"] = Decimal(1)
            exchange.cash -= Decimal("100.00")
            account.execute(-1, Decimal("100.006"), 0, NOW)
            exchange.positions["NVDA"] = Decimal(0)
            exchange.cash += Decimal("100.01")
            assert broker.reconcile()
        exchange.cash -= Decimal("0.05")  # an unexplained charge is still caught
        with pytest.raises(RuntimeError, match="cash mismatch"):
            broker.reconcile()
    finally:
        broker.close()


def test_dividends_on_held_stocks_are_booked_instead_of_stopping(tmp_path):
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        assert broker.reconcile()
        exchange.cash += Decimal("0.42")
        exchange.activities = [
            {"id": "d1", "activity_type": "DIV", "symbol": "NVDA", "net_amount": "0.42"}
        ]
        assert broker.reconcile()
        account = broker.book("NVDA").account
        assert account.cash == Decimal(300) + Decimal("0.42")
        assert account.income[0]["source"] == "DIV:d1"
        assert broker.reconcile()  # booked once, not again
        exchange.cash += Decimal("0.42")  # the same activity cannot explain new cash
        with pytest.raises(RuntimeError, match="cash mismatch"):
            broker.reconcile()
    finally:
        broker.close()


def test_integrity_errors_are_not_hidden_by_per_book_polling(tmp_path, monkeypatch):
    from hft.broker import BrokerIntegrityError

    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:

        def contradicted():
            raise BrokerIntegrityError("broker overfill or invalid quantity")

        monkeypatch.setattr(broker.book("NVDA"), "poll", contradicted)
        with pytest.raises(BrokerIntegrityError):
            broker.poll()
    finally:
        broker.close()


def test_regulatory_fees_for_another_runs_trades_are_recorded_as_external(tmp_path):
    """The overnight run stopped at 03:46 when $0.40 of SEC and CAT fees for an
    earlier intraday run's sales were posted to the shared paper account."""
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        assert broker.reconcile()
        exchange.cash -= Decimal("0.40")
        exchange.activities = [
            {"id": "f1", "activity_type": "FEE", "date": "2026-10-08", "net_amount": "-0.39"},
            {"id": "f2", "activity_type": "FEE", "date": "2026-10-08", "net_amount": "-0.01"},
        ]
        assert broker.reconcile()
        assert [f["id"] for f in broker.extra["external_fees"]] == ["f1", "f2"]
        assert broker.book("NVDA").account.cash == Decimal(300)  # not charged to this run
        assert broker.reconcile()  # booked once
    finally:
        broker.close()


def test_fees_posted_before_a_run_started_are_not_counted_again(tmp_path):
    """news-picks stopped on 2026-10-12: the fresh run counted the 10-08 fees, already
    in its starting cash, together with the new 10-09 fees and found no match."""
    exchange = Exchange()
    exchange.activities = [
        {"id": "f1", "activity_type": "FEE", "date": "2026-10-08", "net_amount": "-0.39"},
        {"id": "f2", "activity_type": "FEE", "date": "2026-10-08", "net_amount": "-0.01"},
    ]
    broker = portfolio(tmp_path, exchange)
    try:
        assert broker.reconcile()
        exchange.cash -= Decimal("0.09")
        exchange.activities += [
            {"id": "f3", "activity_type": "FEE", "date": "2026-10-09", "net_amount": "-0.08"},
            {"id": "f4", "activity_type": "FEE", "date": "2026-10-09", "net_amount": "-0.01"},
        ]
        assert broker.reconcile()
        assert [f["id"] for f in broker.extra["external_fees"]] == ["f3", "f4"]
    finally:
        broker.close()


def test_fee_rows_that_round_differently_from_the_cash_change_are_still_booked(tmp_path):
    """news-picks stopped 2026-11-18: three fee rows (-0.01, -0.01, -0.07) summed to -0.09
    while cash fell -0.08 (the broker rounds each row), and with no fills since the last
    anchor the tolerance was zero, so a cent of rounding stopped the run."""
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        assert broker.reconcile()
        exchange.cash -= Decimal("0.08")
        exchange.activities = [
            {"id": "f1", "activity_type": "FEE", "date": "2026-10-09", "net_amount": "-0.01"},
            {"id": "f2", "activity_type": "FEE", "date": "2026-10-09", "net_amount": "-0.01"},
            {"id": "f3", "activity_type": "FEE", "date": "2026-10-09", "net_amount": "-0.07"},
        ]
        assert broker.reconcile()
    finally:
        broker.close()


def test_fees_on_days_the_run_sold_are_split_by_sale_proceeds(tmp_path):
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        for symbol, price in (("NVDA", "100"), ("AAPL", "100")):
            assert buy(broker, symbol).allowed
            exchange.fill(symbol, price)
        broker.poll()
        for symbol in ("NVDA", "AAPL"):
            assert buy(broker, symbol, action=0).allowed
            exchange.fill(symbol, "100")
        broker.poll()
        assert broker.reconcile()
        day = datetime.fromtimestamp(NOW / 1e9, UTC).astimezone(ZoneInfo("America/New_York")).date()
        before = {s: broker.book(s).account.cash for s in ("NVDA", "AAPL")}
        exchange.cash -= Decimal("0.10")
        exchange.activities = [
            {"id": "f3", "activity_type": "FEE", "date": day.isoformat(), "net_amount": "-0.10"}
        ]
        assert broker.reconcile()
        charged = {s: before[s] - broker.book(s).account.cash for s in before}
        assert sum(charged.values()) == Decimal("0.10")
        assert charged["NVDA"] > charged["AAPL"] > 0  # NVDA sold more (300 vs 200 budget)
    finally:
        broker.close()


def _hold_after_buying(exchange, broker, symbol="NVDA", quantity="1.547708", price="100"):
    """A held position the ledger and the fake broker agree on (cash included)."""
    broker.book(symbol).account.execute(Decimal(quantity), Decimal(price), 0, NOW)
    exchange.positions[symbol] = Decimal(quantity)
    exchange.cash -= Decimal(quantity) * Decimal(price)
    assert broker.reconcile()


def split_rows(symbol, before, after, key="s1"):
    """Alpaca posts two SPLIT rows per split, both executed with no cash: REMOVE carries
    the old quantity as a negative number and ADD the new one (seen on SNDK, 2026-11-30)."""
    row = {"activity_type": "SPLIT", "symbol": symbol, "net_amount": "0", "status": "executed"}
    return [
        {**row, "id": f"20261130000000000::{key}-remove", "qty": f"-{before}"},
        {**row, "id": f"20261130000000000::{key}-add", "qty": after},
    ]


SPLIT = split_rows("NVDA", "1.547708", "12.381664")


def test_a_stock_split_on_a_held_position_is_booked_instead_of_stopping(tmp_path):
    """SNDK split 8-for-1 while the November momentum book held 1.547708 shares: the
    broker then showed 12.381664, reconcile raised 'inventory mismatch' on every start
    (about 250 watchdog restarts, 2026-12-01 to 12-08) and the run never resumed."""
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        _hold_after_buying(exchange, broker)
        account = broker.book("NVDA").account
        equity = account.mark(Decimal(100))
        exchange.positions["NVDA"] = Decimal("12.381664")
        exchange.activities = SPLIT
        assert broker.reconcile()
        assert account.position == Decimal("12.381664")
        assert account.entry_price == Decimal("12.5")  # cost basis is conserved
        assert account.mark(Decimal("12.5")) == equity  # a split creates no value
        assert account.splits[0]["source"] == "SPLIT:20261130000000000::s1-remove"
        assert broker.reconcile()  # booked once
        assert broker.split_ids == {row["id"] for row in SPLIT}  # both rows consumed
        exchange.positions["NVDA"] *= 8  # the same two rows cannot explain another change
        with pytest.raises(RuntimeError, match="inventory mismatch: NVDA"):
            broker.reconcile()
        exchange.positions["NVDA"] /= 8
    finally:
        broker.close()
    # The adjusted ledger is what a restarted run resumes from.
    exchange.activities = []
    resumed = portfolio(tmp_path, exchange)
    try:
        assert resumed.book("NVDA").account.position == Decimal("12.381664")
    finally:
        resumed.close()


def test_a_split_closes_the_trade_at_the_adjusted_cost(tmp_path):
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        _hold_after_buying(exchange, broker, quantity="2", price="100")
        exchange.positions["NVDA"] = Decimal(16)
        exchange.activities = split_rows("NVDA", "2", "16")
        assert broker.reconcile()
        account = broker.book("NVDA").account
        account.execute(Decimal(-16), Decimal(14), 0, NOW)  # sells at 14 after an 8:1 split
        assert account.realized_pnl == Decimal(24)  # 2 shares bought at 100 now sell for 224
        assert account.trades[0].opening_notional == Decimal(200)
    finally:
        broker.close()


@pytest.mark.parametrize(
    ("broker_quantity", "activities", "pending"),
    [
        ("12.381664", [], False),  # same ratio but the broker reports no split: stop for review
        ("15.48", SPLIT, False),  # not an exact split ratio of the ledger quantity
        ("12.381664", split_rows("AAPL", "1.547708", "12.381664"), False),  # another stock's
        ("12.381664", SPLIT, True),  # an order is in flight: its fill would be misread
    ],
)
def test_a_quantity_mismatch_without_a_matching_split_still_stops(
    tmp_path, broker_quantity, activities, pending
):
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        _hold_after_buying(exchange, broker)
        if pending:
            assert buy(broker, "AAPL") is not None
            broker.book("NVDA").pending = broker.book("AAPL").pending
        exchange.positions["NVDA"] = Decimal(broker_quantity)
        exchange.activities = activities
        with pytest.raises(RuntimeError, match="inventory mismatch: NVDA"):
            broker.reconcile()
        assert broker.book("NVDA").account.position == Decimal("1.547708")
    finally:
        broker.close()


def test_split_rows_that_contradict_the_quantities_do_not_explain_the_change(tmp_path):
    """The rows say 1.547708 became 10, the broker holds 12.381664: not this split."""
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        _hold_after_buying(exchange, broker)
        exchange.positions["NVDA"] = Decimal("12.381664")
        exchange.activities = split_rows("NVDA", "1.547708", "10")
        with pytest.raises(RuntimeError, match="inventory mismatch: NVDA"):
            broker.reconcile()
    finally:
        broker.close()


def test_splits_before_the_run_started_do_not_explain_a_later_mismatch(tmp_path):
    exchange = Exchange()
    exchange.activities = SPLIT  # a historical split, already in the run's starting state
    broker = portfolio(tmp_path, exchange)
    try:
        _hold_after_buying(exchange, broker)
        exchange.positions["NVDA"] = Decimal("12.381664")
        with pytest.raises(RuntimeError, match="inventory mismatch: NVDA"):
            broker.reconcile()
    finally:
        broker.close()


def _drop_saved_split_ids(path):
    """Rewrite the run's state file as a version saved before `split_ids` existed."""
    import hashlib
    import json

    (file,) = path.glob("*.json")
    envelope = json.loads(file.read_text())
    del envelope["state"]["split_ids"]
    body = json.dumps(envelope["state"], sort_keys=True, separators=(",", ":"), allow_nan=False)
    envelope["sha256"] = hashlib.sha256(body.encode()).hexdigest()
    file.write_text(json.dumps(envelope))


def test_legacy_state_without_split_ids_treats_historic_splits_as_booked(tmp_path):
    """A state file saved before split ids were tracked must not let an old SPLIT row for
    a held stock explain a later exact-ratio quantity change."""
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        _hold_after_buying(exchange, broker)
        broker.save()
    finally:
        broker.close()
    _drop_saved_split_ids(tmp_path)
    exchange.activities = SPLIT  # historic, never booked in this ledger
    resumed = portfolio(tmp_path, exchange)
    try:
        assert resumed.split_ids == {row["id"] for row in SPLIT}
        exchange.positions["NVDA"] = Decimal("12.381664")
        with pytest.raises(RuntimeError, match="inventory mismatch: NVDA"):
            resumed.reconcile()
        assert resumed.book("NVDA").account.position == Decimal("1.547708")
    finally:
        resumed.close()


@pytest.mark.parametrize("keep_good_pair", [True, False])
def test_split_rows_without_an_id_stop_the_run_with_the_mismatch(tmp_path, keep_good_pair):
    """A row lacking its id cannot be recorded as booked, so it never explains a change
    (and used to raise a bare KeyError)."""
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    try:
        _hold_after_buying(exchange, broker)
        exchange.positions["NVDA"] = Decimal("12.381664")
        idless = [{k: v for k, v in row.items() if k != "id"} for row in SPLIT]
        exchange.activities = (SPLIT + idless[:1]) if keep_good_pair else idless
        with pytest.raises(RuntimeError, match="inventory mismatch: NVDA"):
            broker.reconcile()
        assert broker.split_ids == set()
    finally:
        broker.close()


# --- Sleeve-keyed books: several strategies share one paper account ---------------------


def sleeved(tmp_path, exchange, budgets=None, identity="run-a"):
    """A broker whose books are keyed (sleeve, symbol); the risk factory receives that key."""
    budgets = budgets or {("a", "NVDA"): 300, ("b", "NVDA"): 200, ("b", "AAPL"): 100}
    return PortfolioBroker(
        exchange,
        budgets,
        Costs(0, 0),
        lambda key: budget_gateway(budgets[key]),
        run_dir=tmp_path,
        identity=identity,
        clock=lambda: NOW,
    )


def buy_in(book, symbol):
    """Submit a budget buy on one book (a sleeve's or a legacy stock's)."""
    quote = Quote("q", NOW, NOW, Decimal("99.99"), Decimal("100.01"), Decimal(500), Decimal(500))
    intent = make_budget_intent(
        1, book.account, quote, LIMITS, NOW, budget=book.account.initial_cash, symbol=symbol
    )

    def snapshot():
        return Snapshot(
            quote,
            SESSION,
            book.account.position,
            book.account.mark(quote.mid),
            book.account.initial_cash,
            book.account.cash,
            (),
        )

    return book.submit(intent, snapshot, NOW)


def fill_order(exchange, order_id, price="100"):
    """Fill one resting order completely (Exchange.fill fills every order of a symbol)."""
    order = exchange.orders[order_id]
    qty = Decimal(order["qty"])
    order.update(status="filled", filled_qty=order["qty"], filled_avg_price=price)
    exchange.positions[order["symbol"]] = exchange.positions.get(order["symbol"], 0) + qty
    exchange.cash -= qty * Decimal(price)


def test_legacy_state_with_plain_symbol_keys_restores_unchanged(tmp_path):
    exchange = Exchange()
    broker = portfolio(tmp_path, exchange)
    buy(broker, "NVDA")
    exchange.fill("NVDA")
    broker.poll()
    position = broker.book("NVDA").account.position
    broker.close()
    (path,) = tmp_path.glob("*.json")
    saved = json.loads(path.read_text())["state"]["books"]
    assert set(saved) == {"NVDA", "AAPL"}  # plain symbol keys, the layout the live bots hold
    resumed = portfolio(tmp_path, exchange)
    try:
        assert set(resumed.books) == {("default", "NVDA"), ("default", "AAPL")}
        assert resumed.book("NVDA") is resumed.book("default", "NVDA")
        assert resumed.book("NVDA").account.position == position
        assert resumed.book("NVDA").sleeve == "default"
        assert resumed.reconcile()
        resumed.save()
    finally:
        resumed.close()
    assert set(json.loads(path.read_text())["state"]["books"]) == {"NVDA", "AAPL"}


def test_sleeve_state_round_trips_and_mixing_layouts_is_refused(tmp_path):
    exchange = Exchange()
    broker = sleeved(tmp_path, exchange)
    assert buy_in(broker.book("a", "NVDA"), "NVDA").allowed
    broker.close()
    (path,) = tmp_path.glob("*.json")
    assert set(json.loads(path.read_text())["state"]["books"]) == {"a/NVDA", "b/NVDA", "b/AAPL"}
    resumed = sleeved(tmp_path, exchange)
    try:
        assert resumed.book("a", "NVDA").pending is not None
        assert resumed.book("b", "NVDA").pending is None
        assert resumed.book("a", "NVDA").sleeve == "a"
    finally:
        resumed.close()
    with pytest.raises(ValueError, match="sleeve"):
        portfolio(tmp_path, exchange)  # plain-symbol budgets against a sleeve run
    with pytest.raises(ValueError, match="mix"):
        sleeved(tmp_path, exchange, budgets={("a", "NVDA"): 100, "AAPL": 100})


def test_two_sleeves_same_symbol_reconcile_against_summed_position(tmp_path):
    exchange = Exchange()
    broker = sleeved(tmp_path, exchange)
    try:
        assert buy_in(broker.book("a", "NVDA"), "NVDA").allowed
        assert buy_in(broker.book("b", "NVDA"), "NVDA").allowed
        exchange.fill("NVDA")
        broker.poll()
        total = (
            broker.book("a", "NVDA").account.position + broker.book("b", "NVDA").account.position
        )
        assert total == exchange.positions["NVDA"] > 0
        assert broker.positions_by_symbol() == {"NVDA": total, "AAPL": Decimal(0)}
        assert broker.reconcile()
        exchange.positions["NVDA"] += 1  # a mismatch belongs to the symbol, not a sleeve
        with pytest.raises(RuntimeError, match="inventory mismatch: NVDA"):
            broker.reconcile()
        exchange.positions["NVDA"] -= 1
        exchange.positions["MSFT"] = Decimal(1)
        with pytest.raises(RuntimeError, match="unexpected broker position: MSFT"):
            broker.reconcile()
    finally:
        broker.close()


def test_fill_lands_in_the_submitting_sleeves_book(tmp_path):
    exchange = Exchange()
    broker = sleeved(tmp_path, exchange)
    try:
        assert buy_in(broker.book("a", "NVDA"), "NVDA").allowed
        assert buy_in(broker.book("b", "NVDA"), "NVDA").allowed
        order_b = broker.book("b", "NVDA").pending.intent.client_order_id
        (b_id,) = [o["id"] for o in exchange.orders.values() if o["client_order_id"] == order_b]
        fill_order(exchange, b_id)
        fills = broker.poll()
        assert [key for key, _ in fills] == [("b", "NVDA")]
        assert broker.book("b", "NVDA").account.position > 0
        assert broker.book("a", "NVDA").account.position == 0
        assert broker.book("a", "NVDA").pending is not None  # sleeve a's order still rests
        assert broker.reconcile()  # an open order maps to its own sleeve's pending order
        # An open order whose id belongs to no book (or to another symbol) stops the run.
        exchange.orders[b_id].update(status="new")
        with pytest.raises(RuntimeError, match="unexpected broker order"):
            broker.reconcile()
    finally:
        broker.close()


def _hold_in(exchange, broker, sleeve, symbol, quantity, price="100"):
    broker.book(sleeve, symbol).account.execute(Decimal(quantity), Decimal(price), 0, NOW)
    exchange.positions[symbol] = exchange.positions.get(symbol, Decimal(0)) + Decimal(quantity)
    exchange.cash -= Decimal(quantity) * Decimal(price)


def test_split_and_income_booking_cover_every_sleeve_book(tmp_path):
    exchange = Exchange()
    broker = sleeved(tmp_path, exchange)
    try:
        _hold_in(exchange, broker, "a", "NVDA", "3")
        _hold_in(exchange, broker, "b", "NVDA", "1")
        assert broker.reconcile()
        a, b = broker.book("a", "NVDA").account, broker.book("b", "NVDA").account
        exchange.positions["NVDA"] = Decimal(32)  # 8-for-1 on 4 shares held across two sleeves
        exchange.activities = split_rows("NVDA", "4", "32")
        assert broker.reconcile()
        assert (a.position, b.position) == (Decimal(24), Decimal(8))
        assert a.entry_price == b.entry_price == Decimal("12.5")
        assert a.splits[0]["source"] == b.splits[0]["source"]
        assert broker.reconcile()  # booked once
        # A dividend goes to the sleeves that hold the shares, pro rata by quantity.
        exchange.cash += Decimal("0.40")
        exchange.activities = [
            *exchange.activities,
            {"id": "d1", "activity_type": "DIV", "symbol": "NVDA", "net_amount": "0.40"},
        ]
        assert broker.reconcile()
        assert Decimal(str(a.income[0]["amount"])) == Decimal("0.30")
        assert Decimal(str(b.income[0]["amount"])) == Decimal("0.10")
        assert broker.reconcile()
    finally:
        broker.close()


def test_fees_are_split_over_the_sleeves_that_sold(tmp_path):
    exchange = Exchange()
    broker = sleeved(tmp_path, exchange)
    try:
        _hold_in(exchange, broker, "a", "NVDA", "3")
        _hold_in(exchange, broker, "b", "NVDA", "1")
        assert broker.reconcile()
        stamp = NOW  # sells on the fee's date: a sold 3 at 100, b sold 1 at 100
        for sleeve, qty in (("a", "-3"), ("b", "-1")):
            broker.book(sleeve, "NVDA").account.execute(Decimal(qty), Decimal(100), 0, stamp)
        exchange.positions["NVDA"] = Decimal(0)
        exchange.cash += Decimal(400)
        day = datetime.fromtimestamp(NOW / 1e9, UTC).astimezone(ZoneInfo("America/New_York"))
        exchange.cash -= Decimal("0.04")
        exchange.activities = [
            {
                "id": "f1",
                "activity_type": "FEE",
                "net_amount": "-0.04",
                "date": day.date().isoformat(),
            }
        ]
        assert broker.reconcile()
        a, b = broker.book("a", "NVDA").account, broker.book("b", "NVDA").account
        assert Decimal(str(a.income[0]["amount"])) == Decimal("-0.03")
        assert Decimal(str(b.income[0]["amount"])) == Decimal("-0.01")
    finally:
        broker.close()


def test_journal_paths_and_start_metadata_follow_the_run_layout(tmp_path):
    log_dir = tmp_path / "logs"
    legacy = portfolio(tmp_path / "legacy", Exchange())
    try:
        book = legacy.book("NVDA")
        assert legacy.journal_path(log_dir, book, 7) == log_dir / "NVDA-7.jsonl"
        assert legacy.journal_metadata(book) == {}
    finally:
        legacy.close()
    sleeves = sleeved(tmp_path / "sleeves", Exchange())
    try:
        book = sleeves.book("b", "AAPL")
        assert sleeves.journal_path(log_dir, book, 7) == log_dir / "b" / "AAPL-7.jsonl"
        assert sleeves.journal_metadata(book) == {"sleeve": "b"}
    finally:
        sleeves.close()


@pytest.mark.parametrize("sleeve", ["", "a/b", "..", "a b", "x.y"])
def test_unsafe_sleeve_names_are_refused(tmp_path, sleeve):
    with pytest.raises(ValueError, match="sleeve name"):
        sleeved(tmp_path, Exchange(), budgets={(sleeve, "NVDA"): 100})


def test_status_rows_carry_sleeve(tmp_path):
    from hft.logs import EventLog
    from hft.trading.status import format_status, stock_rows

    root = tmp_path
    state_dir, log_dir = root / ".state" / "trade" / "demo", root / "logs" / "trade" / "demo"
    broker = sleeved(state_dir, Exchange())
    try:
        for book in broker.books.values():
            log = EventLog(broker.journal_path(log_dir, book, 5), clock=lambda: NOW)
            log.write("start", event_ns=NOW, **broker.journal_metadata(book))
            log.write("equity", event_ns=NOW, equity="150", cash="100", position="0")
            log.close()
    finally:
        broker.close()
    rows = stock_rows(root, "demo")
    assert [(r["sleeve"], r["symbol"]) for r in rows] == [
        ("a", "NVDA"),
        ("b", "NVDA"),
        ("b", "AAPL"),
    ]
    assert {(r["sleeve"], r["symbol"]): r["equity"] for r in rows}[("b", "AAPL")] == "150.00"
    assert "sleeve" in format_status(root, "demo")
    # A legacy run reports sleeve "default" and its text layout is unchanged.
    legacy_state = root / ".state" / "trade" / "old"
    old = portfolio(legacy_state, Exchange())
    old.close()
    old_rows = stock_rows(root, "old")
    assert {r["sleeve"] for r in old_rows} == {"default"}
    assert "sleeve" not in format_status(root, "old")


def test_a_split_that_leaves_a_sleeve_a_non_terminating_quantity_is_refused(tmp_path):
    """1-for-3 reverse split over sleeves holding 1 and 2 shares: 1/3 and 2/3 cannot be
    ledger quantities, so nothing is scaled or saved and the run stops for review."""
    exchange = Exchange()
    broker = sleeved(tmp_path, exchange)
    try:
        _hold_in(exchange, broker, "a", "NVDA", "1")
        _hold_in(exchange, broker, "b", "NVDA", "2")
        assert broker.reconcile()
        broker.save()
        before = {key: book.account.to_state() for key, book in broker.books.items()}
        exchange.positions["NVDA"] = Decimal(1)
        exchange.activities = split_rows("NVDA", "3", "1")
        with pytest.raises(RuntimeError, match="inventory mismatch: NVDA"):
            broker.reconcile()
        assert {key: book.account.to_state() for key, book in broker.books.items()} == before
        assert broker.split_ids == set()
        (path,) = tmp_path.glob("*.json")
        saved = json.loads(path.read_text())["state"]["books"]
        assert saved["a/NVDA"]["account"]["position"] == "1"
        assert saved["b/NVDA"]["account"]["position"] == "2"
    finally:
        broker.close()


FIXTURES = Path(__file__).parent / "fixtures"


def _resave(tmp_path, fixture, exchange):
    """Write `fixture` as a checksummed state file, restore, reconcile, save; the new state."""
    import hashlib

    from hft.state import AccountStateStore

    store = AccountStateStore("paper-1", "broker-paper", root=tmp_path)
    body = json.dumps(fixture, sort_keys=True, separators=(",", ":"), allow_nan=False)
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text(
        json.dumps({"state": fixture, "sha256": hashlib.sha256(body.encode()).hexdigest()})
    )
    broker = portfolio(tmp_path, exchange)
    try:
        assert broker.reconcile()
        broker.save()
        return broker, json.loads(store.path.read_text())["state"]
    finally:
        broker.close()


def test_checked_in_state_in_the_live_bots_format_round_trips_exactly(tmp_path):
    """The layout the legacy bots save today: plain symbol keys, booked `split_ids` and a
    populated `extra` (account guard, guard session, a runner key). Restore, reconcile and
    save must give the same JSON; the exchange still reports the booked split rows."""
    current = json.loads((FIXTURES / "portfolio-broker-state.json").read_text())
    assert set(current["books"]) == {"NVDA", "AAPL"} and current["split_ids"]
    assert {"guard", "guard_session", "momentum"} <= current["extra"].keys()
    exchange = Exchange(cash="845.229200")
    exchange.positions["NVDA"] = Decimal("12.381664")
    exchange.activities = SPLIT  # already booked: must not be applied a second time
    broker, saved = _resave(tmp_path, current, exchange)
    assert broker.book("NVDA").account.position == Decimal("12.381664")
    assert saved == current


def test_checked_in_pre_split_ids_state_migrates_by_adding_split_ids(tmp_path):
    """An older layout without `split_ids` (and an empty `extra`) restores, reconciles and
    re-saves unchanged except for the `split_ids` list the broker now always writes."""
    legacy = json.loads((FIXTURES / "portfolio-broker-legacy-state.json").read_text())
    assert "split_ids" not in legacy and set(legacy["books"]) == {"NVDA", "AAPL"}
    exchange = Exchange(cash="700.030000")
    exchange.positions["NVDA"] = Decimal("2.999700")
    broker, saved = _resave(tmp_path, legacy, exchange)
    assert broker.book("NVDA").account.position == Decimal("2.999700")
    assert saved == {**legacy, "split_ids": []}


def test_journal_readers_skip_the_run_level_error_log_without_a_warning(tmp_path):
    """`errors.jsonl` (the runners' backoff log) sits beside the legacy-layout journals."""
    from hft.trading.status import journal_paths

    for name in ("AAPL-1.jsonl", "errors.jsonl", "allocator.jsonl", "backup.jsonl"):
        (tmp_path / name).write_text("{}\n")
    warned = []
    assert [p.name for p in journal_paths(tmp_path, warn=warned.append)] == ["AAPL-1.jsonl"]
    assert [p.name for p in warned] == ["backup.jsonl"]
