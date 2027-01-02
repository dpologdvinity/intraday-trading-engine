"""Family L2 (hft.ml.l2_all_us) on small synthetic panels: tiers and exclusions, causal
features, the terminal (delisting) charge, embargoed walk-forward rows, the IC gate input,
and the banded monthly book."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hft.ml import l2_all_us as l2
from hft.ml.fundamentals import FiscalYear


def _dates(n: int, start: str = "2014-01-01") -> np.ndarray:
    days = np.busday_offset(np.datetime64(start), np.arange(n), roll="forward")
    return days.astype("datetime64[D]").astype("U10")


def _bars(opens: np.ndarray, dates: np.ndarray | None = None, **kw) -> l2.PanelBars:
    opens = np.asarray(opens, np.float32)
    dates = _dates(opens.shape[0]) if dates is None else dates
    arrays = {k: kw.get(k, opens) for k in ("high", "low", "close", "raw_open", "raw_close")}
    volume = kw.get("volume", np.where(np.isfinite(opens), 1e6, np.nan).astype(np.float32))
    split = kw.get("split", np.where(np.isfinite(opens), 1.0, np.nan).astype(np.float32))
    names = tuple(f"S{i}" for i in range(opens.shape[1]))
    return l2.PanelBars(dates, names, opens, volume=volume, split=split, **arrays)


# tiers -----------------------------------------------------------------------------------


def test_tier_matrix_ranks_by_dollar_volume_and_applies_exclusions():
    dvol = np.array([[9e6, 8e6, 7e6, 6e6, 4e6, 10e6]])
    close = np.array([[10.0, 10.0, 2.0, 10.0, 10.0, 10.0]])
    has = np.array([[True, True, True, True, True, False]])
    to_delist = np.array([[np.inf, 63.0, np.inf, 64.0, np.inf, np.inf]])
    tier = l2.tier_matrix(dvol, close, has, to_delist, tier_a=1, tier_b=1)
    # S2 < $3, S4 < $5M, S5 no bar, S1 delists within 63 sessions; S0 then S3 by volume
    assert tier.tolist() == [[1, 0, 0, 2, 0, 0]]
    causal = l2.tier_matrix(dvol, close, has, None, tier_a=1, tier_b=1)
    assert causal.tolist() == [[1, 2, 0, 0, 0, 0]]


def test_amendment_floor_fills_tier_b_below_the_five_million_floor_only():
    dvol = np.array([[9e6, 8e6, 3e6, 2e6, 0.5e6]])
    close = np.full((1, 5), 10.0)
    has = np.ones((1, 5), bool)
    literal = l2.tier_matrix(dvol, close, has, None, tier_a=4, tier_b=2)
    assert literal.tolist() == [[1, 1, 0, 0, 0]]
    amended = l2.tier_matrix(dvol, close, has, None, tier_a=4, tier_b=2, min_dollar_volume_b=1e6)
    assert amended.tolist() == [[1, 1, 2, 2, 0]]  # tier A unchanged
    capped = l2.tier_matrix(dvol, close, has, None, tier_a=4, tier_b=1, min_dollar_volume_b=1e6)
    assert capped.tolist() == [[1, 1, 2, 0, 0]]  # the next tier_b names after A


def test_sessions_to_delisting_counts_rows_and_business_days_past_the_calendar():
    dates = _dates(5, "2022-12-23")  # ends 2022-12-29 (Thu)
    out = l2.sessions_to_delisting(dates, [dates[3], "2023-01-03", None])
    assert out[0].tolist() == [3.0, 4.0 + 3.0, math.inf]  # 12-30, 01-02, 01-03 after 12-29
    assert out[4, 0] == -1.0


# features --------------------------------------------------------------------------------


def test_window_helpers_read_only_earlier_rows():
    x = np.arange(10, dtype=float)[:, None]
    mean = l2.window_mean(x, 3, 3)
    assert np.isnan(mean[2, 0]) and mean[3, 0] == 1.0 and mean[9, 0] == 7.0
    med = l2.window_reduce(x, 3, 2, "median")
    assert med[3, 0] == 1.0 and np.isnan(med[2, 0])
    dd = l2.window_reduce(np.array([[1.0], [2.0], [1.0], [3.0], [3.0]]), 3, 3, "maxdd")
    assert dd[3, 0] == pytest.approx(-0.5)  # rows 0..2: peak 2 then 1


def test_lookback_return_skips_and_ignores_the_current_row():
    closes = np.arange(1, 31, dtype=float)[:, None]
    out = l2.lookback_return(closes, 5, 2)
    # row 10: close[7] / close[2] - 1 = 8 / 3 - 1
    assert out[10, 0] == pytest.approx(8 / 3 - 1)
    assert np.isnan(out[7, 0])


def test_ffill_and_bfill_index():
    x = np.array([[np.nan], [1.0], [np.nan], [3.0]])
    assert np.array_equal(l2.ffill(x), np.array([[np.nan], [1.0], [1.0], [3.0]]), equal_nan=True)
    assert l2.bfill_index(np.isfinite(x))[:, 0].tolist() == [1, 1, 3, 3]


def test_idio_vol_is_zero_for_a_pure_market_name():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 0.01, 200)
    r = np.column_stack([2 * m, m + rng.normal(0, 0.02, 200)])
    iv = l2.idio_vol(r, m, 63, 40)
    assert iv[150, 0] == pytest.approx(0.0, abs=1e-9)
    assert 0.015 < iv[150, 1] < 0.025


def test_fundamentals_columns_btm_and_issuance_with_a_split():
    dates = _dates(600, "2015-01-01")
    y1 = FiscalYear("2014-12-31", "2015-02-20", "a1", _values(100.0), math.nan)
    y2 = FiscalYear("2015-12-31", "2016-02-19", "a2", _values(110.0), 100.0)
    extras = {
        "a1": {"equity": 50.0, "shares": 10.0, "share_source": "CommonStockSharesOutstanding"},
        "a2": {"equity": 60.0, "shares": 24.0, "share_source": "CommonStockSharesOutstanding"},
    }
    close = np.full(600, 5.0)
    split_cum = np.ones(600)
    split_row = int(np.searchsorted(dates, "2015-06-01"))
    split_cum[split_row:] = 2.0  # 2-for-1 between the two filings
    close[split_row:] = 2.5
    out = l2.fundamentals_columns([y1, y2], extras, dates, close, split_cum)
    first = int(np.searchsorted(dates, "2015-02-20", side="right")) + 1
    assert np.isnan(out["btm"][first - 1])
    assert out["btm"][first] == pytest.approx(50.0 / (10.0 * 5.0))
    # after the split the old count is carried to new units: 20 shares x 2.5
    assert out["btm"][split_row + 1] == pytest.approx(50.0 / (20.0 * 2.5))
    second = int(np.searchsorted(dates, "2016-02-19", side="right")) + 1
    assert out["issuance"][second] == pytest.approx(24.0 / 20.0 - 1.0)
    assert np.isnan(out["issuance"][second - 1])  # the first year has no prior year
    assert out["asset_growth"][second] == pytest.approx(0.1)


def _values(assets: float) -> dict:
    return {
        "revenue": 50.0,
        "cogs": 20.0,
        "gross_profit": math.nan,
        "assets": assets,
        "net_income": 5.0,
        "cfo": 7.0,
    }


def test_year_extras_uses_the_share_source_order():
    year = FiscalYear("2015-12-31", "2016-02-19", "a", _values(1.0), math.nan)
    facts = [
        ("StockholdersEquity", "2015-12-31", 7.0),
        ("EntityCommonStockSharesOutstanding", "2016-02-10", 5.0),
        ("WeightedAverageNumberOfSharesOutstandingBasic", "2015-12-31", 4.0),
    ]
    got = l2.year_extras(year, facts)
    assert got["equity"] == 7.0 and got["shares"] == 5.0
    assert got["share_source"] == "EntityCommonStockSharesOutstanding"


# targets and terminal charge -------------------------------------------------------------


def test_forward_returns_charge_the_terminal_price_when_data_ends():
    opens = np.array([[10.0, 10.0], [11.0, 10.0], [12.0, np.nan], [13.0, np.nan]])
    bars = _bars(opens)
    out = l2.forward_returns(bars, 2, terminal=-0.3)
    assert out[0, 0] == pytest.approx(0.2)
    assert out[0, 1] == pytest.approx(10.0 * 0.7 / 10.0 - 1.0)  # ended at row 1
    assert np.isnan(out[2, 0])  # exit past the calendar


def test_forward_returns_use_the_next_bar_after_a_gap():
    opens = np.array([[10.0], [np.nan], [np.nan], [12.0], [13.0]])
    out = l2.forward_returns(_bars(opens), 1)
    assert out[0, 0] == pytest.approx(0.2)


def test_mark_returns_jump_to_the_terminal_price_then_hold_cash():
    opens = np.array([[10.0], [10.0], [np.nan], [np.nan]], np.float32)
    closes = np.array([[10.0], [8.0], [np.nan], [np.nan]], np.float32)
    bars = _bars(opens, close=closes)
    marks = l2.mark_returns(bars, -0.5)
    assert marks[0, 0] == pytest.approx(0.0)
    assert marks[1, 0] == pytest.approx(8.0 * 0.5 / 10.0 - 1.0)
    assert marks[2, 0] == 0.0 and np.isnan(marks[3, 0])


# walk-forward rows -------------------------------------------------------------------------


def test_training_rows_respect_the_purge_and_the_63_session_embargo():
    from hft.ml.l2_all_us import training_rows

    dates = _dates(700, "2014-01-01")
    rows = np.arange(0, 700, 5)
    first = int(np.flatnonzero(dates.astype("U4") == "2015")[0])
    train = training_rows(rows, dates, 2015, hold=21)
    assert rows[train].max() + 63 < first
    assert rows[train].max() + 63 + 5 >= first
    with pytest.raises(ValueError):
        training_rows(rows, dates, 2015, hold=21, embargo=10)


# book ------------------------------------------------------------------------------------


def _book_inputs(days: int = 60, names: int = 10):
    opens = np.ones((days, names))
    opens = np.cumprod(np.full((days, names), 1.001), axis=0) * np.arange(1, names + 1)
    bars = _bars(opens)
    return bars, l2.mark_returns(bars, -0.3)


def test_book_buys_the_top_decile_and_charges_costs_on_weight_changes():
    bars, marks = _book_inputs()
    score = np.tile(np.arange(10, dtype=float), (60, 1))  # S9 best
    tradable = np.isfinite(bars.open)
    costs = np.full((60, 10), 0.001)
    result = l2.simulate_book(
        score,
        tradable,
        marks,
        costs,
        np.array([0, 20, 40]),
        bars.last_row,
        hold_periods=3,
        end_row=59,
    )
    assert result.names == [1, 1, 1]
    assert result.daily[0] == pytest.approx(0.0, abs=1e-6)  # 1 unit bought
    assert result.daily[20] == pytest.approx(0.001, rel=1e-4)  # still top: no trade
    assert len(result.trades) == 1 and result.trades[0][1] == -1


def test_book_band_keeps_a_name_until_it_leaves_the_top_30_percent():
    bars, marks = _book_inputs()
    score = np.tile(np.arange(10, dtype=float), (60, 1))
    score[20:, 9] = 7.5  # falls to rank 2 of 10: inside the 30% band
    score[40:, 9] = 0.5  # out of the band
    costs = np.zeros((60, 10))
    tradable = np.isfinite(bars.open)
    result = l2.simulate_book(
        score,
        tradable,
        marks,
        costs,
        np.array([0, 20, 40]),
        bars.last_row,
        hold_periods=3,
        end_row=59,
    )
    exits = [(t[0], t[1], t[2]) for t in result.trades if t[1] != -1]
    assert (0, 40, 9) in exits
    assert result.names == [1, 2, 1]  # S8 joins at 20, S9 leaves at 40


def test_book_hold_end_requires_requalifying_in_the_top_decile():
    bars, marks = _book_inputs()
    score = np.tile(np.arange(10, dtype=float), (60, 1))
    score[20:, 9] = 7.5  # in the band, not the top decile
    costs = np.zeros((60, 10))
    result = l2.simulate_book(
        score,
        np.isfinite(bars.open),
        marks,
        costs,
        np.array([0, 20, 40]),
        bars.last_row,
        hold_periods=1,
        end_row=59,
    )
    assert any(t[:3] == (0, 20, 9) for t in result.trades)


def test_book_holds_a_delisted_slot_as_cash_and_drops_it_next_rebalance():
    opens = np.ones((40, 2)) * np.array([1.0, 2.0])
    opens[11:, 1] = np.nan  # S1 ends at row 10
    closes = opens.copy()
    bars = _bars(opens, close=closes)
    marks = l2.mark_returns(bars, -0.3)
    score = np.tile(np.array([0.0, 1.0]), (40, 1))
    score[11:, 1] = np.nan
    result = l2.simulate_book(
        score,
        np.isfinite(bars.open),
        marks,
        np.zeros((40, 2)),
        np.array([0, 20]),
        bars.last_row,
        hold_periods=3,
        end_row=39,
        top=1,
        band=1,
    )
    assert result.daily[10] == pytest.approx(-0.3)
    assert result.daily[11:20].tolist() == [0.0] * 9
    closed = [t for t in result.trades if t[2] == 1]
    assert closed and closed[0][3] == pytest.approx(-0.3)
    assert result.names[1] == 1


def test_book_cannot_trade_a_name_without_a_bar_on_the_rebalance_day():
    bars, marks = _book_inputs()
    score = np.tile(np.arange(10, dtype=float), (60, 1))
    score[20:, 9] = -1.0  # should leave ...
    tradable = np.isfinite(bars.open)
    tradable[20, 9] = False  # ... but has no bar at the rebalance
    result = l2.simulate_book(
        score,
        tradable,
        marks,
        np.zeros((60, 10)),
        np.array([0, 20, 40]),
        bars.last_row,
        hold_periods=3,
        end_row=59,
        top=2,
        band=2,
    )
    assert result.names[1] == 3  # the forced hold keeps its weight; S8 and S7 share the rest
    assert any(t[:3] == (0, 40, 9) for t in result.trades)


def test_tier_holding_holds_every_scored_name():
    bars, marks = _book_inputs()
    score = np.ones((60, 10))
    score[:, 0] = np.nan
    result = l2.simulate_book(
        score,
        np.isfinite(bars.open),
        marks,
        np.zeros((60, 10)),
        np.array([0, 20]),
        bars.last_row,
        hold_periods=1,
        end_row=59,
        hold_all=True,
    )
    assert result.names == [9, 9]
    assert result.invested[0] == pytest.approx(1.0)
    assert result.daily[5] == pytest.approx(0.001, rel=1e-4)


def test_cost_matrix_tiers_and_floor():
    raw = np.array([[20.0, 5.0, 0.2]])
    bars = _bars(raw, raw_open=raw)
    a = l2.cost_matrix(bars, "A")[0] * 1e4
    b = l2.cost_matrix(bars, "B")[0] * 1e4
    assert a[0] == pytest.approx(6.0) and a[1] == pytest.approx(11.0)
    assert a[2] == pytest.approx(0.005 / 0.2 * 1e4 + 1.0)  # half-cent floor at $0.20
    assert b[0] == pytest.approx(21.0)


def test_select_counts():
    assert l2.select_counts(0, None, None) == (0, 0)
    assert l2.select_counts(95, None, None) == (10, 28)
    assert l2.select_counts(50, 25, 75) == (25, 50)


def test_ridge_recovers_a_linear_signal():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 3))
    x[::7, 2] = np.nan
    y = 2 * x[:, 0] - x[:, 1] + 0.5
    beta = l2.fit_ridge(x, y, alpha=1e-6)
    assert beta[0] == pytest.approx(2.0, abs=1e-3) and beta[-1] == pytest.approx(0.5, abs=1e-3)


def test_shuffle_within_dates_keeps_each_date_multiset():
    rows = np.array([0, 0, 0, 5, 5])
    values = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    out = l2.shuffle_within_dates(values, rows, seed=3)
    assert sorted(out[:3][np.isfinite(out[:3])]) == [1.0, 2.0] and np.isnan(out[2])
    assert sorted(out[3:]) == [3.0, 4.0]


def test_feature_count_is_within_the_cap():
    assert len(l2.FEATURES) == 22 <= l2.MAX_FEATURES


def test_l2_ledger_rows_use_per_day_units():
    from hft.ml.wave2 import SLEEVE_METHODS

    assert "l2_all_us" in SLEEVE_METHODS


def test_price_features_at_row_d_ignore_bars_on_and_after_d():
    rng = np.random.default_rng(4)
    days, names = 320, 6
    opens = np.cumprod(1 + rng.normal(0, 0.02, (days, names)), axis=0).astype(np.float32) * 20
    volume = rng.uniform(1e5, 1e6, (days, names)).astype(np.float32)
    tier = np.ones((days, names), np.int8)
    bars = _bars(opens, volume=volume)
    d = 300
    changed = opens.copy()
    changed[d:] *= 3.0  # rows d.. change
    bars2 = _bars(changed, volume=volume * np.where(np.arange(days)[:, None] >= d, 9, 1))
    dv1, dv2 = l2.dollar_volume_median(bars), l2.dollar_volume_median(bars2)
    assert np.allclose(dv1[d], dv2[d], equal_nan=True)
    one = dict(l2.price_features_iter(bars, tier, dv1))
    two = dict(l2.price_features_iter(bars2, tier, dv2))
    for name in l2.PRICE_FEATURES:
        assert np.allclose(one[name][d], two[name][d], equal_nan=True, rtol=1e-5), name


def test_fundamentals_at_row_d_ignore_the_close_of_d():
    dates = _dates(400, "2015-01-01")
    year = FiscalYear("2014-12-31", "2015-02-20", "a1", _values(100.0), 90.0)
    extras = {"a1": {"equity": 50.0, "shares": 10.0, "share_source": "x"}}
    close = np.full(400, 5.0)
    split = np.ones(400)
    d = 200
    bumped = close.copy()
    bumped[d:] = 50.0
    a = l2.fundamentals_columns([year], extras, dates, close, split)
    b = l2.fundamentals_columns([year], extras, dates, bumped, split)
    for k in l2.FUNDAMENTALS:
        assert np.allclose(a[k][d], b[k][d], equal_nan=True), k
    assert not np.isclose(a["btm"][d + 1], b["btm"][d + 1])


def test_book_records_a_trade_that_loses_everything_at_a_100_percent_terminal():
    opens = np.ones((40, 2)) * np.array([1.0, 2.0])
    opens[11:, 1] = np.nan
    bars = _bars(opens, close=opens.copy())
    marks = l2.mark_returns(bars, -1.0)
    score = np.tile(np.array([0.0, 1.0]), (40, 1))
    score[11:, 1] = np.nan
    costs = np.full((40, 2), 0.001)
    result = l2.simulate_book(
        score,
        np.isfinite(bars.open),
        marks,
        costs,
        np.array([0, 20]),
        bars.last_row,
        hold_periods=3,
        end_row=39,
        top=1,
        band=1,
    )
    closed = [t for t in result.trades if t[2] == 1]
    assert len(closed) == 1 and closed[0][3] == pytest.approx(-1.0 - 0.001)
    assert result.daily[10] == pytest.approx(-1.0)


def test_exit_rows_follow_gaps_and_purge_training_labels_reaching_the_test_year():
    dates = _dates(400, "2014-06-02")
    opens = np.ones((400, 1))
    first = int(np.flatnonzero(dates.astype("U4") == "2015")[0])
    opens[first - 72 : first + 5, 0] = np.nan  # a long gap across the year boundary
    bars = _bars(opens)
    fwd, exits = l2.forward_returns_and_exits(bars, 21)
    entry = 5 * ((first - 80) // 5)  # a training session whose exit falls in the gap
    assert entry + 63 < first  # inside the purge and embargo, so it would train
    assert exits[entry, 0] == first + 5 and np.isfinite(fwd[entry, 0])
    rows = np.arange(0, 400, 5)
    panel_exits = exits[rows, 0]
    plain = l2.training_rows(rows, dates, 2015, hold=21, first_year=2014)
    purged = l2.training_rows(rows, dates, 2015, hold=21, first_year=2014, exits=panel_exits)
    assert set(purged) < set(plain)
    assert (panel_exits[purged] < first).all()


def test_gate_key_maps_each_model_variant_to_its_trial_universe():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.l2_all_us import UNIVERSE_NAME, gate_key, variant_plan

    plan = dict(variant_plan())
    assert gate_key(plan["l2-lightgbm-A-h21"]) == "causal:lightgbm-h21-A"
    assert gate_key(plan["control-lookahead-l2-ridge-B-h63"]) == "amend1-causal:ridge-h63-B"
    assert gate_key(plan["control-shuffled-ridge-A-h63"]) == "causal:shuffled-ridge-h63-A"
    assert gate_key(plan["l2-accruals-top25-A-h63"]) is None
    trials = [(n, c) for n, c in variant_plan() if not c.get("control")]
    assert len(trials) == 12
    # spec Amendments 1 and 2: causal trial universes; tier B only with the $1M floor
    assert {c["universe"] for _, c in trials if c["tier"] == "A"} == {UNIVERSE_NAME["causal"]}
    assert {c["universe"] for _, c in trials if c["tier"] == "B"} == {
        UNIVERSE_NAME["amend1-causal"]
    }
    lookahead = plan["control-lookahead-l2-ridge-A-h63"]
    assert lookahead["universe"] == UNIVERSE_NAME["literal"] and lookahead["control"]


def test_ledger_row_labels_a_forced_ic_gate_fail():
    from datetime import date

    from hft.ml.wave2 import ledger_row

    summary = {
        "variant": "abc",
        "name": "l2-ridge-A-h63",
        "ci_low": -1e-4,
        "ci_high": 1e-4,
        "per_trade": 0.01,
        "net_bp_3x": 1.0,
        "excess_bp": 0.5,
        "mean_sharpe": 0.5,
        "deflated_sharpe": 0.1,
        "trades": 10,
        "hold": 1,
        "passed": False,
    }
    row = ledger_row("l2_all_us", summary | {"verdict": "IC gate fail"}, {}, 446, date(2027, 1, 2))
    assert row.endswith("| fail (IC gate) |")
    assert ledger_row("l2_all_us", summary, {}, 446, date(2027, 1, 2)).endswith(
        "| fail (wave-2 rule) |"
    )


def test_apply_gate_forces_the_verdict_only_when_the_gate_fails():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.l2_all_us import apply_gate

    failed = apply_gate({"passed": True}, {"gate_passed": False})
    assert failed["passed"] is False and failed["verdict"] == "IC gate fail"
    assert failed["portfolio_passed"] is True
    kept = apply_gate({"passed": True}, {"gate_passed": True})
    assert kept["passed"] is True and "verdict" not in kept
    rule = apply_gate({"passed": False}, None)
    assert rule["ic_gate"] is None and "verdict" not in rule


def test_models_train_on_the_trial_universes():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.l2_all_us import LOOKAHEAD_UNIVERSE, TRAIN_SETS, TRIAL_UNIVERSE

    assert {(base, code) for base, code, _ in TRAIN_SETS} == {
        (u, c) for c, u in TRIAL_UNIVERSE.items()
    }
    assert all(LOOKAHEAD_UNIVERSE[code] == control for _, code, control in TRAIN_SETS)


def test_summarize_record_writes_the_12_trial_rows_once_and_no_controls(tmp_path):
    import sys
    from argparse import Namespace
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hft.ideas.harness import ledger_header
    from hft.ml.wave2 import FoldResult, write_variant
    from scripts.l2_all_us import METHOD, summarize, variant_plan

    out = tmp_path / "out"
    rng = np.random.default_rng(7)
    dates = _dates(2 * 252, "2015-01-01")
    plan = variant_plan()
    trials = [(n, c) for n, c in plan if not c.get("control")]
    controls = [(n, c) for n, c in plan if c.get("control")][:2]
    for name, config in trials + controls:
        folds = {}
        for year in (2015, 2016):
            daily = rng.normal(2e-4, 1e-2, 252)
            folds[year] = FoldResult(daily, daily * 0.9, rng.normal(0, 0.05, 20), daily, None)
        daily = np.concatenate([f.daily for f in folds.values()])
        write_variant(out, name, config, folds, daily, dates, hold=1, per_fold_3x=False)
    ledger = tmp_path / "idea-ledger.md"
    ledger.write_text(ledger_header())
    for _ in range(2):
        assert summarize(Namespace(out=out, record=ledger)) == 0
    rows = [line for line in ledger.read_text().splitlines() if f"| {METHOD} " in line]
    assert len(rows) == 12
    assert not any("control-" in line for line in rows)
    assert {line.split(" | ")[1].split(" ")[2] for line in rows} == {n for n, _ in trials}
