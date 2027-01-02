"""Family M (closed-end fund discounts): universe rules, z-scores, execution and exits.

Synthetic series only; no Tiingo data is read.
"""

import numpy as np
import pytest

from hft.ml import cef


def _dates(n: int, start: str = "2011-01-03") -> np.ndarray:
    days = np.arange(
        np.datetime64(start, "D"), np.datetime64(start, "D") + np.timedelta64(3 * n, "D")
    )
    days = days[np.is_busday(days)][:n]
    return days.astype(str)


def _panel(close, nav, *, volume=None, sectors=None, dates=None) -> cef.Panel:
    close = np.asarray(close, float)
    nav = np.asarray(nav, float)
    if close.ndim == 1:
        close, nav = close[:, None], nav[:, None]
    days, names = close.shape
    vol = np.full_like(close, 1e6) if volume is None else np.asarray(volume, float)
    return cef.Panel(
        dates=_dates(days) if dates is None else dates,
        symbols=[f"F{j}" for j in range(names)],
        sectors=sectors or ["bond"] * names,
        close=close,
        adj=close,
        volume=vol,
        nav=nav,
        nav_adj=nav,
    )


# -- universe ---------------------------------------------------------------------------------


def _row(ticker, exchange, asset, start="2005-01-03", end="2026-12-30"):
    return {
        "ticker": ticker,
        "exchange": exchange,
        "assetType": asset,
        "startDate": start,
        "endDate": end,
    }


def test_nav_candidates_rules():
    rows = [
        _row("XGABX", "NMFQS", "Mutual Fund"),
        _row("GAB", "NYSE", "ETF"),
        _row("XPTYX", "NMFQS", "Mutual Fund"),
        _row("PTY", "NYSE", "Stock"),
        _row("XOTCX", "NMFQS", "Mutual Fund"),
        _row("OTC", "PINK", "Stock"),  # not a US exchange listing
        _row("XOLDX", "NMFQS", "Mutual Fund", end="2008-06-30"),
        _row("OLD", "NYSE", "ETF", end="2008-06-30"),  # outside the window
        _row("XNONX", "NMFQS", "Mutual Fund"),  # no price ticker at all
        _row("XABCDEX", "NMFQS", "Mutual Fund"),  # base of 5 letters: not a NAV symbol
        _row("ABCDE", "NYSE", "Stock"),
    ]
    out, counts = cef.nav_candidates(rows)
    assert [c["base"] for c in out] == ["GAB", "PTY"]
    assert counts == {
        "nav_symbols": 5,
        "no_listed_price": 2,
        "outside_window": 1,
        "candidates": 2,
    }


@pytest.mark.parametrize(
    "name, reason",
    [
        ("Main Street Capital Corp", "bdc"),
        ("Gladstone Investment Corporation", "bdc"),
        ("First Trust Specialty Finance & Financial Opportunities Fund", None),
        ("Churchill Acquisition Corp IV", "spac"),
        ("Some Interval Fund", "interval"),
        ("iShares Core S&P 500", "etf"),
        ("Gabelli Equity Trust Inc", None),
        ("Nuveen Municipal Value Fund", None),
        (None, None),
    ],
)
def test_name_exclusion(name, reason):
    assert cef.name_exclusion(name) == reason


@pytest.mark.parametrize(
    "name, sector",
    [
        ("Nuveen AMT-Free Quality Municipal Income Fund", "municipal"),
        ("Eaton Vance Senior Floating-Rate Trust", "loan"),
        ("Nuveen S&P 500 Buy-Write Income Fund", "option"),
        ("Eaton Vance Tax-Advantaged Dividend Income Fund", "equity"),
        ("PIMCO Corporate & Income Opportunity Fund", "bond"),
        ("Morgan Stanley Emerging Markets Domestic Debt Fund Inc", "bond"),
        ("Nuveen North Carol Premium Incom Mun Fd", "municipal"),
        ("Gabelli Utility Trust", "equity"),
        ("Adams Diversified Fund", "other"),
    ],
)
def test_sector_of(name, sector):
    assert cef.sector_of(name) == sector


# -- discount, audit, z ---------------------------------------------------------------------


def test_discount_missing_rules():
    close = np.array([9.0, 9.0, np.nan, 20.0, 9.0, 9.0])
    nav = np.array([10.0, 10.0, 10.0, 10.0, 13.0, 10.0])
    d = cef.discount_series(close, nav)
    assert d[0] == pytest.approx(-0.1)
    assert np.isnan(d[2])  # no price
    assert np.isnan(d[3])  # +100% discount is outside the bound
    assert np.isnan(d[4])  # NAV jump of 30% from the last valid NAV
    assert d[5] == pytest.approx(-0.1)  # back to the last valid NAV


def test_audit_flags_unrelated_price():
    rng = np.random.default_rng(1)
    nav = 10 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    same = nav * 0.92
    other = 50 * np.exp(np.cumsum(rng.normal(0, 0.03, 400)))  # a reused ticker
    good = cef.audit_fund(same, nav)
    bad = cef.audit_fund(other, nav)
    assert good["passed"] and good["outside"] == 0
    assert good["lag_corr"]["0"] > 0.99
    assert not bad["passed"] and bad["outside_share"] > 0.5
    assert not cef.audit_fund(same[:200], nav[:200])["passed"]  # too few shared dates


def _window_panel(days: int = 300, window: int = 20):
    rng = np.random.default_rng(3)
    disc = -0.08 + 0.01 * rng.standard_normal(days)
    nav = 10.0 * np.exp(np.cumsum(0.002 * rng.standard_normal(days)))  # never stale
    close = nav * (1 + disc)
    return _panel(close, nav), disc


def test_z_uses_trailing_window_through_t(monkeypatch):
    monkeypatch.setattr(cef, "MIN_NAV_SESSIONS", 20)
    panel, disc = _window_panel()
    sig = cef.panel_signals(panel, window=20)
    t = 150
    window = disc[t - 19 : t + 1]
    expected = (disc[t] - window.mean()) / window.std(ddof=1)
    assert sig.z[t, 0] == pytest.approx(expected, rel=1e-9)
    assert sig.relative[t, 0] == pytest.approx(disc[t] - window.mean(), rel=1e-9)
    assert np.isnan(sig.z[18, 0]) and np.isfinite(sig.z[19, 0])
    # Changing a later value never changes z(t).
    close2 = panel.close.copy()
    close2[t + 1 :] *= 0.7
    sig2 = cef.panel_signals(_panel(close2, panel.nav), window=20)
    assert sig2.z[t, 0] == sig.z[t, 0]


def test_eligibility_missing_share_and_history(monkeypatch):
    monkeypatch.setattr(cef, "MIN_NAV_SESSIONS", 20)
    panel, _ = _window_panel()
    close = panel.close.copy()
    close[100:103] = np.nan  # 3 of 20 missing = 15% > 10%
    sig = cef.panel_signals(_panel(close, panel.nav), window=20)
    assert not sig.eligible[105, 0]
    assert sig.eligible[125, 0]
    monkeypatch.setattr(cef, "MIN_NAV_SESSIONS", 252)
    sig = cef.panel_signals(_panel(close, panel.nav), window=20)
    assert not sig.eligible[250, 0] and sig.eligible[260, 0]


def test_half_spread_tier_by_dollar_volume():
    panel, _ = _window_panel(days=80)
    small = _panel(panel.close, panel.nav, volume=np.full((80, 1), 1000.0))
    assert cef.panel_signals(panel, window=20).half_spread_bp[70, 0] == cef.HALF_SPREAD_BP
    assert cef.panel_signals(small, window=20).half_spread_bp[70, 0] == cef.SMALL_HALF_SPREAD_BP
    assert cef.side_cost(15.0, 100.0) == pytest.approx(15e-4)
    assert cef.side_cost(15.0, 2.0) == pytest.approx(0.0025)  # half a cent at $2
    assert cef.side_cost(15.0, 100.0, 3.0) == pytest.approx(45e-4)


# -- execution and exits ------------------------------------------------------------------------


def _signals(z: np.ndarray, *, tradable=None, last_row=None, eligible=None) -> cef.Signals:
    z = np.asarray(z, float)
    if z.ndim == 1:
        z = z[:, None]
    days, names = z.shape
    return cef.Signals(
        discount=np.zeros_like(z),
        z=z,
        relative=z.copy(),
        eligible=np.isfinite(z) if eligible is None else eligible,
        tradable=np.ones_like(z, bool) if tradable is None else tradable,
        half_spread_bp=np.full_like(z, 15.0),
        last_row=np.full(names, days - 1) if last_row is None else np.asarray(last_row),
    )


def _flat_panel(days: int, names: int = 1, sectors=None) -> cef.Panel:
    close = np.full((days, names), 10.0)
    return _panel(close, close * 1.1, sectors=sectors)


def test_entry_at_close_of_t_plus_one_and_z_exit():
    z = np.full(40, -0.5)
    z[5] = -2.5  # signal on row 5
    z[12] = 0.1  # exit signal on row 12
    trades, late = cef.simulate_threshold(_flat_panel(40), _signals(z), -2.0, 63, first_entry=0)
    assert late == 0
    assert [(t.signal, t.entry, t.exit, t.reason) for t in trades] == [(5, 6, 13, "z")]


def test_max_hold_and_unresolved_exit():
    z = np.full(100, -2.5)
    trades, late = cef.simulate_threshold(_flat_panel(100), _signals(z), -2.0, 63, first_entry=0)
    # Row 0 signal -> entry 1 -> max-hold exit at row 64; the slot is free from row 65,
    # so the next entry is at 65, whose exit (128) falls past the panel: unresolved.
    assert [(t.entry, t.exit, t.reason) for t in trades] == [(1, 64, "max_hold")]
    assert late == 1


def test_exit_waits_for_a_tradable_row_and_delisting():
    z = np.full(30, -0.5)
    z[2] = -3.0
    z[8] = 0.5
    tradable = np.ones((30, 1), bool)
    tradable[9:11] = False
    trades, _ = cef.simulate_threshold(
        _flat_panel(30), _signals(z, tradable=tradable), -2.0, 63, first_entry=0
    )
    assert [(t.entry, t.exit, t.reason) for t in trades] == [(3, 11, "z")]
    z2 = np.full(30, -0.5)
    z2[2] = -3.0
    trades, late = cef.simulate_threshold(
        _flat_panel(30), _signals(z2, last_row=[20]), -2.0, 63, first_entry=0
    )
    assert [(t.entry, t.exit, t.reason) for t in trades] == [(3, 20, "delisted")] and late == 0


def test_position_limit_and_sector_cap():
    days, names = 30, 6
    z = np.full((days, names), -0.5)
    z[4] = [-3.0, -2.9, -2.8, -2.7, -2.6, -2.5]
    sectors = ["muni", "muni", "muni", "muni", "bond", "bond"]
    panel = _flat_panel(days, names, sectors=sectors)
    trades, _ = cef.simulate_threshold(panel, _signals(z), -2.0, 10, first_entry=0)
    assert sorted(t.column for t in trades) == [0, 1, 2, 4, 5]  # fourth muni capped
    trades, _ = cef.simulate_threshold(panel, _signals(z), -2.0, 10, first_entry=0, max_positions=2)
    assert sorted(t.column for t in trades) == [0, 1]  # most negative z first


def test_no_reentry_while_held_and_first_entry():
    z = np.full(30, -2.5)
    z[10] = 0.2
    trades, _ = cef.simulate_threshold(_flat_panel(30), _signals(z), -2.0, 10, first_entry=5)
    # first entry allowed at row 5; held until the z exit at 11, re-entered from row 12.
    assert (trades[0].entry, trades[0].exit) == (5, 11)
    assert (trades[1].entry, trades[1].exit, trades[1].reason) == (12, 22, "max_hold")


def test_rank_rule_monthly_top_and_fixed_hold():
    dates = _dates(120, "2011-01-03")
    names = 12
    close = np.full((120, names), 10.0)
    panel = _panel(close, close, dates=dates)
    rel = np.tile(np.arange(names, dtype=float) * -0.01, (120, 1))
    sig = _signals(rel)
    trades, late = cef.simulate_rank(panel, sig, 63, first_entry=0)
    starts = cef.month_starts(dates)
    first = [t for t in trades if t.signal == starts[0]]
    assert len(first) == 10 and {t.column for t in first} == set(range(2, 12))
    assert all(t.entry == t.signal + 1 and t.exit == t.entry + 63 for t in trades)
    assert late == 10 * sum(1 for s in starts if s + 1 + 63 >= 120 and s + 1 < 120)


def test_returns_costs_basket_and_folds():
    days = 40
    close = np.full((days, 2), 10.0)
    close[20:, 0] = 11.0  # the traded fund gains 10%
    close[20:, 1] = 10.5  # the other eligible fund gains 5%
    panel = _panel(close, close * 1.1)
    sig = _signals(np.full((days, 2), -0.5))
    trades = [cef.Trade(5, 6, 30, 0, "z")]
    net = cef.trade_returns(panel, sig, trades)
    assert net[0] == pytest.approx(0.10 - 15e-4 - 15e-4)
    assert cef.trade_returns(panel, sig, trades, 3.0)[0] == pytest.approx(0.10 - 90e-4)
    assert cef.basket_returns(panel, sig, trades)[0] == pytest.approx((0.10 + 0.05) / 2)
    folds, daily, dates = cef.evaluate(panel, sig, trades, years=(2011,))
    f = folds[2011]
    assert f.active.sum() == 1 and f.daily[6] == pytest.approx(net[0])
    assert f.holding[6] == pytest.approx(0.075)
    assert len(daily) == len(dates) == days


def test_random_matched_keeps_dates_and_hold():
    days = 60
    panel = _flat_panel(days, 5)
    sig = _signals(np.full((days, 5), -0.5))
    trades = [cef.Trade(3, 4, 20, 0, "z"), cef.Trade(10, 11, 30, 1, "max_hold")]
    out = cef.random_matched(panel, sig, trades, np.random.default_rng(0))
    assert [(t.entry, t.exit - t.entry) for t in out] == [(4, 16), (11, 19)]


def test_panel_rejects_rows_after_development_end():
    dates = np.array(["2022-12-29", "2022-12-30", "2023-01-03"])
    with pytest.raises(ValueError, match="development rows only"):
        _panel(np.ones(3), np.ones(3), dates=dates)
    with pytest.raises(ValueError, match="fold years"):
        cef.evaluate(_flat_panel(5), _signals(np.zeros(5)), [], years=(2023,))


def test_split_moves_price_and_nav_together_and_is_kept():
    close = np.array([9.0, 9.0, 36.0, 36.0])
    nav = np.array([10.0, 10.0, 40.0, 40.1])  # a 1-for-4 reverse split on row 2
    d = cef.discount_series(close, nav)
    assert np.isfinite(d).all()
    assert cef.audit_fund(np.tile(close, 100), np.tile(nav, 100))["nav_jumps"] == 0


def test_stale_nav_runs_are_missing():
    nav = np.array([10.0, 10.1] + [10.2] * 8 + [10.3])
    close = nav * 0.9
    stale = cef.stale_mask(nav)
    # 10.2 first appears on row 2 and repeats on rows 3..9: repeats 6 and 7 are stale.
    assert np.flatnonzero(stale).tolist() == [8, 9]
    d = cef.discount_series(close, nav)
    assert np.isnan(d[8]) and np.isnan(d[9]) and np.isfinite(d[10])


@pytest.mark.parametrize(
    "price, nav, expected",
    [
        ("Flaherty & Crumrine Total Return Fund Inc", "FlahertyCrumrineClaymore Ttl Rtrn Fd", True),
        ("Caterpillar Inc", "BlackRock Capital Allocation Trust", False),
        ("E.W. Scripps Co. - Class A", "Nuveen SP 500 Dynamic Overwrite Fund", False),
        ("Nuveen Municipal Value Fund", None, None),
    ],
)
def test_name_evidence(price, nav, expected):
    assert cef.name_evidence(price, nav) is expected


def test_nav_return_is_split_free_and_splits_into_discount_change():
    days = 30
    close = np.full((days, 1), 9.0)
    nav = np.full((days, 1), 10.0)
    close[20:] = 36.0 * 1.05  # 1-for-4 reverse split on row 20, then the price gains 5%
    nav[20:] = 40.0
    panel = _panel(close, nav)
    panel.adj = np.where(np.arange(days)[:, None] >= 20, 9.0 * 1.05, 9.0)  # split-adjusted
    panel.nav_adj = nav.copy()  # an adjusted NAV that ignores the split, as Tiingo's does
    trade = [cef.Trade(4, 5, 25, 0, "z")]
    # Price +5%, discount from -10% to -5.5%: the NAV itself did not move.
    assert cef.nav_returns(panel, trade)[0] == pytest.approx(0.0, abs=1e-12)
    sig = _signals(np.full((days, 1), -0.5))
    assert cef.basket_returns(panel, sig, trade, nav=True)[0] == pytest.approx(0.0, abs=1e-12)


def test_signals_do_not_change_when_the_panel_is_truncated(monkeypatch):
    monkeypatch.setattr(cef, "MIN_NAV_SESSIONS", 20)
    rng = np.random.default_rng(7)
    days, names = 200, 3
    nav = 10 * np.exp(np.cumsum(rng.normal(0, 0.005, (days, names)), axis=0))
    close = nav * (1 - 0.08 + 0.02 * rng.standard_normal((days, names)))
    volume = rng.uniform(1e3, 1e6, (days, names))
    full = cef.panel_signals(_panel(close, nav, volume=volume), window=20)
    cut = 120
    part = cef.panel_signals(_panel(close[:cut], nav[:cut], volume=volume[:cut]), window=20)
    for name in ("z", "relative", "eligible", "half_spread_bp"):
        np.testing.assert_array_equal(getattr(part, name), getattr(full, name)[:cut])


def test_exit_cost_uses_the_tier_of_the_day_before_the_exit():
    days = 30
    close = np.full((days, 1), 10.0)
    panel = _panel(close, close * 1.1)
    sig = _signals(np.full((days, 1), -0.5))
    sig.half_spread_bp[:, 0] = 15.0
    sig.half_spread_bp[19, 0] = 25.0  # the tier known on the day before the exit row 20
    net = cef.trade_returns(panel, sig, [cef.Trade(4, 5, 20, 0, "z")])
    assert net[0] == pytest.approx(-(15e-4 + 25e-4))


def test_basket_keeps_a_delisted_funds_last_close():
    days = 30
    close = np.full((days, 2), 10.0)
    close[10, 1] = 8.0  # fund 1 falls 20% and stops trading after row 10
    close[11:, 1] = np.nan
    close[20:, 0] = 11.0
    panel = _panel(close, np.full((days, 2), 11.0))
    sig = _signals(np.full((days, 2), -0.5), last_row=[days - 1, 10])
    basket = cef.basket_returns(panel, sig, [cef.Trade(4, 5, 25, 0, "z")])
    assert basket[0] == pytest.approx((0.10 - 0.20) / 2)
