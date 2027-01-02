import socket
from dataclasses import replace
from decimal import Decimal
from urllib.error import URLError

import pytest

from hft.account import Costs
from hft.broker import AlpacaBroker
from hft.calendar import SessionWindow
from hft.data import NS, Quote
from hft.risk import RiskGateway, Snapshot
from hft.sizing import SizingConfig, make_intent

NOW = 1_735_830_000 * NS


class Exchange:
    mode = "broker-paper"

    def __init__(self):
        self.cash = Decimal(1000)
        self.qty = Decimal(0)
        self.order = None
        self.posts = 0
        self.timeout = False

    def request(self, method, path, body=None):
        if path == "/v2/account":
            return {
                "id": "fixture",
                "status": "ACTIVE",
                "cash": str(self.cash),
                "non_marginable_buying_power": str(self.cash),
            }
        if path == "/v2/clock":
            return {"is_open": True}
        if path == "/v2/assets/AAPL":
            return {"tradable": True, "fractionable": True, "class": "us_equity"}
        if path == "/v2/positions":
            return [{"symbol": "AAPL", "qty": str(self.qty)}] if self.qty else []
        if path.startswith("/v2/orders?"):
            return (
                [self.order]
                if self.order and self.order["status"] not in ("filled", "canceled")
                else []
            )
        if method == "POST":
            self.posts += 1
            self.order = {
                **body,
                "id": "order",
                "filled_qty": "0",
                "filled_avg_price": None,
                "status": "new",
            }
            if self.timeout:
                raise RuntimeError("timeout")
            return self.order
        if ":by_client_order_id?" in path:
            return self.order
        if method == "DELETE":
            return None  # cancel ack is NOT terminal
        if path == "/v2/orders/order":
            return self.order
        raise AssertionError((method, path, body))


def setup(tmp_path, exchange=None, **kwargs):
    exchange = exchange or Exchange()
    broker = AlpacaBroker(
        exchange,
        "AAPL",
        RiskGateway(),
        Costs(0, 0),
        state_path=tmp_path,
        initial_cash=500,
        clock=lambda: NOW,
        **kwargs,
    )
    q = Quote("q", NOW, NOW, Decimal("99.99"), Decimal("100.01"), Decimal(10), Decimal(10))
    session = SessionWindow("2025-01-02", NOW - NS, NOW + 1000 * NS)
    snap = lambda: Snapshot(
        q,
        session,
        broker.account.position,
        broker.account.mark(q.mid),
        broker.account.initial_cash,
        broker.account.cash,
        (),
    )
    intent = make_intent(
        1, broker.account, q, SizingConfig(slippage_bps=0, fee_per_share=0), NOW, symbol="AAPL"
    )
    return exchange, broker, snap, intent


def test_partial_cumulative_fills_and_cancel_ack(tmp_path):
    exchange, broker, snap, intent = setup(tmp_path)
    try:
        assert broker.submit(intent, snap, NOW).allowed
        assert broker.account.position == 0
        exchange.order.update(filled_qty=".2", filled_avg_price="100", status="partially_filled")
        exchange.qty = Decimal(".2")
        exchange.cash = Decimal(980)
        fills = broker.poll()
        assert fills[0].signed_quantity == Decimal(".2")
        assert broker.poll() == ()
        broker.cancel()
        assert broker.pending is not None
        exchange.order.update(
            filled_qty=str(intent.quantity), filled_avg_price="100.01", status="filled"
        )
        exchange.qty = intent.quantity
        exchange.cash = Decimal(1000) - intent.quantity * Decimal("100.01")
        broker.poll()
        assert broker.pending is None
        assert broker.account.position == intent.quantity
        broker.reconcile()
    finally:
        broker.close()


def test_unknown_post_lookup_does_not_retry_and_restart_books_once(tmp_path):
    exchange = Exchange()
    exchange.timeout = True
    exchange, broker, snap, intent = setup(tmp_path, exchange)
    assert broker.submit(intent, snap, NOW).allowed
    assert exchange.posts == 1 and broker.pending
    broker.close()
    exchange.order.update(filled_qty=str(intent.quantity), filled_avg_price="100", status="filled")
    exchange.qty = intent.quantity
    exchange.cash = Decimal(1000) - intent.quantity * 100
    _, recovered, _, _ = setup(tmp_path, exchange)
    try:
        assert recovered.account.position == intent.quantity
        assert recovered.poll() == ()
        assert exchange.posts == 1
    finally:
        recovered.close()


def test_same_account_lock_even_different_state_path(tmp_path):
    exchange, first, _, _ = setup(tmp_path / "one")
    try:
        with pytest.raises(RuntimeError, match="owned"):
            setup(tmp_path / "two", exchange)
    finally:
        first.close()


def test_reject_other_positions_and_forged_live_evidence(tmp_path):
    exchange = Exchange()
    exchange.qty = Decimal(1)
    with pytest.raises(ValueError, match="flat"):
        setup(tmp_path, exchange)
    exchange = Exchange()
    exchange.mode = "live"
    with pytest.raises(ValueError, match="live"):
        setup(tmp_path, exchange, enable_live=True, evidence={"passed": True})


def test_stale_snapshot_at_send_and_limit_precision(tmp_path):
    exchange, broker, snap, intent = setup(tmp_path)
    try:
        stale = lambda: replace(snap(), quote=replace(snap().quote, event_ns=NOW - 3 * NS))
        assert not broker.submit(intent, stale, NOW).allowed
        assert exchange.posts == 0
        assert broker.submit(intent, snap, NOW).allowed
        assert Decimal(exchange.order["limit_price"]) <= intent.limit_price
        assert exchange.order["type"] == "limit"
    finally:
        broker.close()


def test_failed_cancel_can_retry_and_emergency_bypasses_stale_quote(tmp_path):
    exchange, broker, snap, intent = setup(tmp_path)
    try:
        broker.submit(intent, snap, NOW)
        original = exchange.request
        fail = [True]

        def request(method, path, body=None):
            if method == "DELETE" and fail.pop():
                raise RuntimeError("cancel timeout")
            return original(method, path, body)

        exchange.request = request
        with pytest.raises(RuntimeError, match="timeout"):
            broker.cancel()
        assert broker.pending.cancel_requested is False
        exchange.request = original
        broker.cancel()
        assert broker.pending is not None
        exchange.order["status"] = "canceled"
        broker.poll()
        exchange.qty = broker.account.position = Decimal(".1")
        stale = lambda: replace(snap(), quote=replace(snap().quote, event_ns=NOW - 10 * NS))
        exit_intent = replace(intent, side="sell", quantity=Decimal(".1"), emergency=True)
        assert broker.submit(exit_intent, stale, NOW).allowed
        assert exchange.order["type"] == "market"
    finally:
        broker.close()


def test_unknown_post_remains_durable_and_blocks_second_submission(tmp_path):
    exchange = Exchange()
    exchange.timeout = True
    exchange, broker, snap, intent = setup(tmp_path, exchange)
    original = exchange.request

    def request(method, path, body=None):
        if ":by_client_order_id?" in path:
            raise RuntimeError("lookup unavailable")
        return original(method, path, body)

    exchange.request = request
    try:
        with pytest.raises(RuntimeError, match="outcome unknown"):
            broker.submit(intent, snap, NOW)
        assert broker.store.load()["pending"]["unknown"] is True
        assert not broker.submit(intent, snap, NOW).allowed
        assert exchange.posts == 1
    finally:
        broker.close()
    with pytest.raises(RuntimeError, match="lookup unavailable"):
        setup(tmp_path, exchange)
    assert exchange.posts == 1


@pytest.mark.parametrize("asset_class", ["crypto", None])
def test_asset_class_must_explicitly_be_stock(tmp_path, asset_class):
    exchange = Exchange()
    original = exchange.request

    def request(method, path, body=None):
        if path == "/v2/assets/AAPL":
            asset = {"tradable": True, "fractionable": True}
            if asset_class is not None:
                asset["class"] = asset_class
            return asset
        return original(method, path, body)

    exchange.request = request
    with pytest.raises(ValueError, match="stock"):
        setup(tmp_path, exchange)
    assert exchange.posts == 0


def _failing_exchange(post_status, lookup_status):
    from hft.broker import BrokerHTTPError

    exchange = Exchange()
    original = exchange.request

    def request(method, path, body=None):
        if method == "POST":
            exchange.posts += 1
            raise BrokerHTTPError(post_status, "POST")
        if ":by_client_order_id?" in path:
            raise BrokerHTTPError(lookup_status, "GET")
        return original(method, path, body)

    exchange.request = request
    return exchange


def test_rejected_submission_clears_pending_and_allows_new_orders(tmp_path):
    exchange, broker, snap, intent = setup(tmp_path, _failing_exchange(422, 404))
    try:
        decision = broker.submit(intent, snap, NOW)
        assert not decision.allowed and decision.reason == "broker_rejected:422"
        assert broker.pending is None
        assert broker.store.load()["pending"] is None
        assert broker.rejections == 1
        assert not broker.submit(replace(intent, client_order_id="second"), snap, NOW).allowed
        assert exchange.posts == 2  # the account is not blocked by the first rejection
    finally:
        broker.close()


@pytest.mark.parametrize(("post", "lookup"), [(500, 404), (422, 500), (429, 404)])
def test_ambiguous_failures_keep_the_unknown_order_durable(tmp_path, post, lookup):
    _exchange, broker, snap, intent = setup(tmp_path, _failing_exchange(post, lookup))
    try:
        with pytest.raises(RuntimeError, match="outcome unknown"):
            broker.submit(intent, snap, NOW)
        assert broker.store.load()["pending"]["unknown"] is True
    finally:
        broker.close()


class _FailingTransport:
    """An opener whose every request fails with `error` (a network outage)."""

    def __init__(self, error):
        self.error, self.calls = error, 0

    def open(self, request, timeout):
        self.calls += 1
        raise self.error


@pytest.mark.parametrize(
    ("error", "cause"),
    [
        (
            URLError(socket.gaierror(-3, "Temporary failure in name resolution")),
            "URLError: gaierror: [Errno -3] Temporary failure in name resolution",
        ),
        (TimeoutError("The read operation timed out"), "TimeoutError: The read operation timed"),
        (
            ConnectionResetError(104, "Connection reset by peer"),
            "ConnectionResetError: [Errno 104]",
        ),
    ],
)
def test_an_unknown_outcome_keeps_the_underlying_exception(monkeypatch, error, cause):
    """2026-12-31: 'broker GET outcome unknown' hid the cause of an eight-hour outage."""
    from hft.broker import AlpacaClient, BrokerUnavailableError

    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "secret")
    client = AlpacaClient()
    client.transport = _FailingTransport(error)
    with pytest.raises(BrokerUnavailableError, match="outcome unknown") as raised:
        client.request("GET", "/v2/account")
    assert raised.value.method == "GET"
    assert raised.value.cause.startswith(cause)
    assert cause in str(raised.value)
    assert "secret" not in str(raised.value) and "key" not in raised.value.cause
    assert isinstance(raised.value, RuntimeError)  # existing callers still catch it
