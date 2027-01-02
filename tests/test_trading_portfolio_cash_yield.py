"""Tests for the fallback sleeve's cash-yield holding (`cash_symbol`).

Spec: docs/specs/2026-12-31-cash-yield-holding-design.md. With `cash_symbol` set, the fallback
sleeve holds its undeployed capital in that symbol (a Treasury bill ETF) while its trend filter
keeps it out of the market, sells it first whenever it buys the index basket, and never holds
both at once. Without the setting nothing changes (the rest of the suite runs unchanged).

Everything is synthetic, on the fake paper exchange and clock of the portfolio runner tests,
which take the same account lock as the broker tests: run this file on its own.
"""

from decimal import Decimal
from functools import partial

import numpy as np
import pytest
from test_trading_overnight import DAY1, DAY2, Clock, Exchange
from test_trading_portfolio_runner import (
    CONFIG,
    LIVE,
    MINUTE,
    PRE_OPEN,
    SYMBOLS,
    make,
    rows,
    run,
)

from hft.ideas.signals import Bars
from hft.strategies import parse_strategy
from hft.trading.portfolio_config import book_budgets, load_config

SECOND = MINUTE // 60
CASH_CONFIG = CONFIG.replace('kind = "fallback"\n', 'kind = "fallback"\ncash_symbol = "SGOV"\n')
# Five rows of trend: flat bars keep the index on its average (out of the market), rising
# bars put it above (in the market).
TREND_CONFIG = CASH_CONFIG.replace("trend_window = 1000", "trend_window = 5")
PRICES = {**LIVE, "SGOV": Decimal("100.50")}


def quotes(symbol, at):
    return PRICES[symbol]


def dense(through="2024-12-31", *, growth=0.0) -> Bars:
    """Daily rows from 2024-11-01 through `through` with every close known, at the latest
    trades' levels, growing by `growth` per row (0: flat, the trend filter reads cash)."""
    end = np.datetime64(through) + np.timedelta64(1, "D")
    dates = np.arange(np.datetime64("2024-11-01"), end)
    closes = np.array([75.0, 400.0, 1.4]) * (1 + growth) ** np.arange(len(dates))[:, None]
    return Bars(
        dates.astype(str),
        closes.copy(),
        closes.copy(),
        closes.copy(),
        closes,
        np.ones_like(closes),
        SYMBOLS,
        None,
    )


flat = partial(dense, growth=0.0)
rising = partial(dense, growth=0.001)  # the last close is above the 5-row average: trend up


class Recording(Exchange):
    """The fake exchange, noting the account's positions and open orders just before each
    order arrives."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.before = []  # (symbol, side, {symbol: quantity held before the order})
        self.open_before = []  # [(symbol, side) of orders still open when the order arrived]

    def request(self, method, path, body=None):
        if method == "POST":
            for order in self.orders.values():
                self._settle(order)
            held = {s: q for s, q in self.positions.items() if q}
            self.before.append((body["symbol"], body["side"], held))
            self.open_before.append(
                [(o["symbol"], o["side"]) for o in self.orders.values() if o["status"] == "new"]
            )
        return super().request(method, path, body)


class SlowCashSales(Recording):
    """Fills a sale of the cash symbol 30 seconds after it arrives; everything else at once."""

    def _due(self, body):
        due = super()._due(body)
        return due + 30 * SECOND if (body["symbol"], body["side"]) == ("SGOV", "sell") else due


def _momentum_first(text):
    """The same config with the momentum sleeve listed before the fallback."""
    head, fallback, momentum = text.split("[[sleeves]]")
    return head + "[[sleeves]]" + momentum + "\n[[sleeves]]" + fallback


def _start(tmp_path, text=CASH_CONFIG, exchange_class=Exchange, **kwargs):
    (tmp_path / "portfolio.toml").write_text(text)
    clock = Clock(PRE_OPEN)
    exchange = exchange_class(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes, **kwargs)
    return clock, exchange, broker, runner


def _next_month(runner):
    """As if the saved fallback decision were last month's: the next session decides again."""
    runner.state["decisions"]["fallback"]["date"] = "2024-12-02"


def _held(exchange, symbol):
    return Decimal(exchange.positions.get(symbol, 0))


def test_cash_symbol_parses_into_the_fallback_sleeve_and_adds_one_book(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text(CASH_CONFIG)
    config = load_config(path, root=tmp_path)
    assert config.fallback.cash_symbol == "SGOV"
    assert config.cash_symbols == {"fallback": "SGOV"}
    assert [s.cash_symbol for s in config.sleeves if s.kind != "fallback"] == [None]
    # The fallback still ranks only its ML-universe names; the holding gets its own book.
    assert config.sleeve_symbols(config.fallback) == ("AAPL", "AMD", "BAC")
    assert config.book_symbols(config.fallback) == ("AAPL", "AMD", "BAC", "SGOV")
    budgets = book_budgets(config)
    assert budgets[("fallback", "SGOV")] == Decimal("1000.00")  # the fallback's 1.0 x 1000
    assert ("momentum", "SGOV") not in budgets
    plain = tmp_path / "plain.toml"
    plain.write_text(CONFIG)
    unset = load_config(plain, root=tmp_path)
    assert unset.fallback.cash_symbol is None and unset.cash_symbols == {}
    assert set(book_budgets(config)) - set(book_budgets(unset)) == {("fallback", "SGOV")}


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ('cash_symbol = ""', "cash_symbol must be a ticker"),
        ('cash_symbol = "sgov"', "cash_symbol must be a ticker"),
        ('cash_symbol = "SG OV"', "cash_symbol must be a ticker"),
        ('cash_symbol = "$SGOV"', "cash_symbol must be a ticker"),
        ("cash_symbol = 5", "cash_symbol must be a ticker"),
        ('cash_symbol = "AAPL"', "one of the portfolio's symbols"),
    ],
)
def test_bad_cash_symbols_are_rejected_at_load(tmp_path, line, message):
    path = tmp_path / "p.toml"
    path.write_text(CONFIG.replace('kind = "fallback"\n', f'kind = "fallback"\n{line}\n'))
    with pytest.raises((ValueError, TypeError), match=message):
        load_config(path, root=tmp_path)


def test_only_the_fallback_sleeve_may_hold_a_cash_symbol(tmp_path):
    path = tmp_path / "p.toml"
    path.write_text(
        CONFIG.replace('kind = "momentum"\n', 'kind = "momentum"\ncash_symbol = "SGOV"\n')
    )
    with pytest.raises(ValueError, match="fallback sleeve only"):
        load_config(path, root=tmp_path)


def test_a_cash_symbol_changes_the_run_identity(tmp_path):
    from hft.trading.command import run_identity

    base = {
        "daily_loss": 0.02,
        "max_drawdown": 0.05,
        "max_spread_bps": 10.0,
        "engine": "python",
        "engine_version": "1",
        "feed": "iex",
    }
    identities = set()
    for name, text in (("plain", CONFIG), ("cash", CASH_CONFIG)):
        path = tmp_path / f"{name}.toml"
        path.write_text(text)
        budgets = book_budgets(load_config(path, root=tmp_path))
        identities.add(run_identity(budgets, parse_strategy(f"portfolio:{path}"), **base))
    assert len(identities) == 2


def test_the_fallback_buys_its_cash_symbol_when_flat_and_out_of_the_market(tmp_path):
    _, exchange, broker, runner = _start(tmp_path)
    assert broker.book("fallback", "SGOV").account.initial_cash == Decimal(1000)
    summary = run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    # Momentum is unfunded (no validation series): the fallback has the whole budget, its
    # trend filter is off (cash decision), so the budget goes into the T-bill ETF and nowhere else.
    assert broker.extra["portfolio"]["weights"] == {"momentum": 0.0, "fallback": 1.0}
    assert broker.extra["portfolio"]["decisions"]["fallback"]["targets"] == {}
    assert [(s, side, tif) for s, side, tif, _ in exchange.posts] == [("SGOV", "buy", "day")]
    assert DAY1.open_ns + MINUTE <= exchange.posts[0][3] < DAY1.open_ns + 60 * MINUTE
    order = next(iter(exchange.orders.values()))
    assert order["limit_price"] == "101.50"  # 1% above the latest trade, like every entry
    notional = Decimal(order["qty"]) * Decimal(order["limit_price"])
    # Capital 1.0 x 1000 equals the book's cash, so the usual 99.5% cash cap applies.
    assert Decimal(990) < notional <= Decimal(995)
    assert Decimal(summary["fallback/SGOV"]["position"]) == Decimal(order["qty"])
    start = rows(tmp_path, "fallback", "SGOV")[0]
    assert start["event"] == "start" and start["metadata"]["role"] == "cash_yield"
    assert "role" not in rows(tmp_path, "fallback", "AAPL")[0]["metadata"]
    # Held, not bought again, on the next session; marked like any holding on the sleeve's
    # capital (a session's mark comes before its orders, so the first one is still flat).
    marks = [r for r in rows(tmp_path, "fallback", "SGOV") if r.get("sleeve_capital")]
    assert [(r["session"], r["sleeve_capital"]) for r in marks] == [
        ("2025-01-06", "1000.00"),
        ("2025-01-07", "1000.00"),
    ]
    assert Decimal(marks[0]["position"]) == 0 and Decimal(marks[1]["position"]) > 0
    held = Decimal(marks[1]["equity"]) - Decimal(marks[1]["cash"])
    assert Decimal(980) < held <= Decimal(1000)


def test_the_cash_holding_is_sold_before_the_basket_is_bought(tmp_path):
    clock, exchange, broker, runner = _start(tmp_path, TREND_CONFIG, Recording, bars=flat)
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("SGOV", "buy")]
    bought = _held(exchange, "SGOV")
    assert bought > 0
    # The next month's first session: the trend filter turns on and the basket is chosen.
    clock.now = DAY2.open_ns - 90 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes, bars=rising)
    _next_month(runner)
    summary = run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    basket = broker.extra["portfolio"]["decisions"]["fallback"]["targets"]
    assert len(basket) == 2 and set(basket.values()) == {0.5}
    sides = [(s, side) for s, side, _, _ in exchange.posts]
    assert sides[:2] == [("SGOV", "buy"), ("SGOV", "sell")]
    assert sorted(sides[2:]) == sorted((s, "buy") for s in basket)
    # Sold first: every basket buy reached the exchange after the ETF position was gone.
    for symbol, side, held in exchange.before[2:]:
        assert side == "buy" and symbol in basket and "SGOV" not in held
    sell = list(exchange.orders.values())[1]
    assert sell["symbol"] == "SGOV" and Decimal(sell["qty"]) == bought
    assert sell.get("limit_price") is None  # a day market order, like every exit
    assert Decimal(summary["fallback/SGOV"]["position"]) == 0
    # Each basket name is sized on the capital, never more than the sleeve's budget in total.
    spent = sum(
        Decimal(o["qty"]) * Decimal(o["limit_price"])
        for o in exchange.orders.values()
        if o["side"] == "buy" and o["symbol"] in basket
    )
    assert Decimal(900) < spent <= Decimal(1000)


def test_the_basket_is_sold_before_the_cash_holding_is_bought(tmp_path):
    clock, exchange, broker, runner = _start(tmp_path, TREND_CONFIG, Recording, bars=rising)
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    basket = broker.extra["portfolio"]["decisions"]["fallback"]["targets"]
    assert len(basket) == 2
    assert sorted(s for s, _, _, _ in exchange.posts) == sorted(basket)  # no ETF in the market
    # The next month's first session: the trend filter is off, so the decision is cash.
    clock.now = DAY2.open_ns - 90 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes, bars=flat)
    _next_month(runner)
    summary = run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert broker.extra["portfolio"]["decisions"]["fallback"]["targets"] == {}
    sides = [(s, side) for s, side, _, _ in exchange.posts]
    assert sorted(sides[2:4]) == sorted((s, "sell") for s in basket)
    assert sides[4:] == [("SGOV", "buy")]
    symbol, side, held = exchange.before[4]
    assert (symbol, side) == ("SGOV", "buy") and not set(basket) & set(held)  # flat first
    order = list(exchange.orders.values())[4]
    assert Decimal(order["qty"]) * Decimal(order["limit_price"]) <= Decimal(1000)
    assert Decimal(summary["fallback/SGOV"]["position"]) > 0
    assert all(Decimal(summary[f"fallback/{s}"]["position"]) == 0 for s in basket)


def _weights(runner, fallback, session):
    """This session's allocation, set by hand: the fallback's weight (momentum unfunded)."""
    runner.state["weights"] = {"momentum": 0.0, "fallback": fallback}
    runner.state["allocation"] = {"session": session, "week": "2025-W02"}


def test_the_cash_holding_is_trimmed_to_a_lower_capital_and_never_exceeds_it(tmp_path):
    clock, exchange, broker, runner = _start(tmp_path)
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    held = _held(exchange, "SGOV") * PRICES["SGOV"]
    assert Decimal(980) < held <= Decimal(995)
    # A resizing session lowers the capital to 900. A risk holding 9% above its target sits
    # inside the 25% band and drifts; the cash holding is sold back down to the capital.
    clock.now = DAY2.open_ns - 90 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes)
    _weights(runner, 0.9, "2025-01-07")
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("SGOV", "buy"), ("SGOV", "sell")]
    left = _held(exchange, "SGOV") * PRICES["SGOV"]
    assert Decimal(899) < left <= Decimal("900.01")
    trims = [r for r in rows(tmp_path, "fallback", "SGOV") if r.get("step") == "trim"]
    assert len(trims) == 1


def test_the_cash_holding_is_topped_up_to_a_higher_capital_without_exceeding_it(tmp_path):
    (tmp_path / "portfolio.toml").write_text(CASH_CONFIG)
    clock = Clock(PRE_OPEN)
    exchange = Exchange(clock, quotes)
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes)
    _weights(runner, 0.6, "2025-01-06")
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    first = _held(exchange, "SGOV") * PRICES["SGOV"]
    assert Decimal(590) < first <= Decimal(600)  # capital 600, below the book's cash
    clock.now = DAY2.open_ns - 90 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes)
    _weights(runner, 1.0, "2025-01-07")
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("SGOV", "buy"), ("SGOV", "buy")]
    topups = [r for r in rows(tmp_path, "fallback", "SGOV") if r.get("step") == "topup"]
    assert len(topups) == 1
    total = _held(exchange, "SGOV") * PRICES["SGOV"]
    assert Decimal(980) < total <= Decimal(1000)


def test_a_shadow_only_run_writes_shadow_rows_for_the_cash_holding(tmp_path):
    _, exchange, broker, runner = _start(tmp_path, shadow_only=True)
    run(broker, runner, DAY2.open_ns + 40 * MINUTE)
    assert exchange.posts == []
    shadow = [r for r in rows(tmp_path, "fallback", "SGOV") if r["event"] == "shadow"]
    assert [(r["session"], r["target_weight"], r["open"]) for r in shadow] == [
        ("2025-01-06", 1.0, "100.50"),
        ("2025-01-07", 1.0, "100.50"),
    ]
    assert all(r["sleeve"] == "fallback" and r["symbol"] == "SGOV" for r in shadow)
    assert rows(tmp_path, "fallback", "SGOV")[0]["metadata"]["role"] == "cash_yield"
    # Tracked like any shadow holding: open to open, here a flat price.
    tracked = runner.paper_daily("fallback", before="2025-01-08", shadow=True)
    assert tracked == pytest.approx([0.0])


def test_a_halted_fallback_buys_no_cash_holding(tmp_path):
    _, exchange, broker, runner = _start(tmp_path)
    guard = runner.multiday["fallback"]
    guard.halted, guard.halt_peak = "multiday_drawdown", Decimal(2)  # far above the index
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert exchange.posts == []  # entries are blocked; the budget stays in plain cash


def test_an_unfilled_cash_buy_is_sent_once_per_session_and_again_the_next(tmp_path):
    """Unlike a decision's entries, the holding is a state: flat and out of the market."""
    (tmp_path / "portfolio.toml").write_text(CASH_CONFIG)
    clock = Clock(PRE_OPEN)

    def away(symbol, at):  # the ETF trades 5% above the last trade: the day limit rests
        return PRICES[symbol] * (Decimal("1.05") if at < DAY2.open_ns else 1)

    exchange = Exchange(clock, away)
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes)
    run(broker, runner, DAY1.open_ns + 20 * MINUTE)  # shutdown cancels the resting buy
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("SGOV", "buy")]
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes)
    run(broker, runner, DAY1.open_ns + 40 * MINUTE)  # a restart in the same session
    assert len(exchange.posts) == 1
    clock.now = DAY2.open_ns - 90 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes)
    summary = run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("SGOV", "buy"), ("SGOV", "buy")]
    assert [o["status"] for o in exchange.orders.values()] == ["canceled", "filled"]
    assert Decimal(summary["fallback/SGOV"]["position"]) > 0


def test_a_stale_cash_holding_trade_never_holds_up_the_account_guard(tmp_path):
    """The ETF can go half an hour without an IEX trade (2026-12-31: the first one came at
    09:58:59 ET). The guard marks it at its latest trade of any age, as the session mark does,
    so a quiet T-bill ETF cannot block the entries of every sleeve."""
    clock, exchange, broker, runner = _start(tmp_path)
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    assert _held(exchange, "SGOV") > 0
    clock.now = DAY2.open_ns - 90 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes)
    stale = DAY1.close_ns - MINUTE  # yesterday's last trade
    runner.prices = lambda symbols: {
        s: (PRICES[s], stale if s == "SGOV" else clock()) for s in symbols
    }
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert broker.extra["guard_session"] == {"session": "2025-01-07", "reason": None}
    notes = [r["reason"] for r in rows(tmp_path, "fallback", "SGOV") if r["event"] == "quality"]
    assert not [n for n in notes if "no recent price" in n]


def test_a_stale_cash_symbol_trade_still_prices_its_shadow_row(tmp_path):
    """The ETF's first IEX trade of a session often comes late. Its shadow row uses its latest
    trade of any age (as the account guard does), so a shadow record has no gap that would
    bridge sessions or charge the entry cost again."""
    _, exchange, broker, runner = _start(tmp_path, shadow_only=True)
    stale = PRE_OPEN - 60 * MINUTE  # older than any trade the window accepts as fresh
    runner.prices = lambda symbols: {
        s: (PRICES[s], stale if s == "SGOV" else runner.clock()) for s in symbols
    }
    run(broker, runner, DAY2.open_ns + 40 * MINUTE)
    assert exchange.posts == []
    shadow = [r for r in rows(tmp_path, "fallback", "SGOV") if r["event"] == "shadow"]
    assert [(r["session"], r["target_weight"], r["open"]) for r in shadow] == [
        ("2025-01-06", 1.0, "100.50"),
        ("2025-01-07", 1.0, "100.50"),
    ]
    assert runner.paper_daily("fallback", before="2025-01-08", shadow=True) == pytest.approx([0.0])


def test_other_sleeves_buy_only_after_a_cash_holding_sale_has_filled(tmp_path):
    """Sell first across the account: when a weekly allocation moves capital from the fallback
    to another sleeve, the cash holding is trimmed before that sleeve buys, whatever the config's
    sleeve order, and the buys wait until the sale has filled (an account funded at exactly its
    budget has no other cash to pay with)."""
    text = _momentum_first(CASH_CONFIG)
    assert text.index('name = "momentum"') < text.index('name = "fallback"')
    clock, exchange, broker, runner = _start(tmp_path, text, SlowCashSales)
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)  # momentum unfunded: the ETF is bought
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("SGOV", "buy")]
    clock.now = DAY2.open_ns - 90 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes)
    runner.state["weights"] = {"momentum": 0.4, "fallback": 0.6}  # this week's allocation
    runner.state["allocation"] = {"session": "2025-01-07", "week": "2025-W02"}
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [
        ("SGOV", "buy"),
        ("SGOV", "sell"),  # the trim to the fallback's new capital
        ("AAPL", "buy"),  # momentum's entry, held until the trim had filled
    ]
    assert exchange.posts[2][3] >= exchange.posts[1][3] + 30 * SECOND
    assert ("SGOV", "sell") not in exchange.open_before[2]
    left = _held(exchange, "SGOV") * PRICES["SGOV"]
    assert Decimal(599) < left <= Decimal("600.01")


def test_a_cash_holding_within_two_percent_of_its_capital_is_not_trimmed(tmp_path):
    """A week's accrued yield (or a small weight cut) leaves the holding inside the 2% band:
    no trim, so the yield is not sold every resizing session."""
    clock, exchange, broker, runner = _start(tmp_path)
    run(broker, runner, DAY1.open_ns + 30 * MINUTE)
    held = _held(exchange, "SGOV") * PRICES["SGOV"]
    clock.now = DAY2.open_ns - 90 * MINUTE
    broker, runner, _ = make(tmp_path, clock, exchange, prices=quotes)
    _weights(runner, 0.975, "2025-01-07")  # capital 975: the holding is 1.0% above it
    assert Decimal(975) < held <= Decimal(975) * Decimal("1.02")
    run(broker, runner, DAY2.open_ns + 30 * MINUTE)
    assert [(s, side) for s, side, _, _ in exchange.posts] == [("SGOV", "buy")]
