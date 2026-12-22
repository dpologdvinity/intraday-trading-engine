"""Tests for the daily-bar idea harness (`hft.ideas`): signals, split guard, cost model."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hft.ideas.harness import (
    IdeaResult,
    IdeaSpec,
    factor_fallbacks,
    load_bars,
    per_row_costs,
    result_row,
    run_idea,
)
from hft.ideas.signals import REGISTRY, Bars
from hft.ml.download import SCHEMA
from hft.ml.rule_tests import drift


def _business_days(start: str, count: int) -> np.ndarray:
    days = np.arange(np.datetime64(start), np.datetime64(start) + np.timedelta64(count * 2, "D"))
    return days[np.is_busday(days)][:count]


def _bars(
    drifts: list[float], days: int = 400, noise: float = 0.002, seed: int = 1, start="2016-01-04"
) -> Bars:
    """Synthetic bars: symbol s compounds `drifts[s]` per day with small noise."""
    rng = np.random.default_rng(seed)
    dates = _business_days(start, days)
    steps = 1.0 + np.asarray(drifts)[None, :] + rng.normal(0, noise, (days, len(drifts)))
    closes = 100.0 * np.cumprod(steps, axis=0)
    opens = np.vstack([closes[:1], closes[:-1]])  # open = previous close
    return Bars(
        dates=dates.astype(str),
        opens=opens,
        highs=np.maximum(opens, closes),
        lows=np.minimum(opens, closes),
        closes=closes,
        volumes=np.full_like(closes, 1e6),
        symbols=tuple(f"S{i}" for i in range(len(drifts))),
    )


def test_momentum_signal_marks_top_names_only():
    bars = _bars([0.003, 0.002, 0.001, 0.0, -0.001])
    signal = REGISTRY["momentum"](bars, {"lookback": 60, "skip": 5, "top": 2})
    assert signal.dtype == bool and signal.shape == bars.closes.shape
    eligible = signal.any(axis=1)
    assert eligible.sum() > 200
    assert (signal[eligible].sum(axis=1) == 2).all()
    assert not signal[:65].any()  # no history yet
    late = signal[200:]
    assert late[:, 0].all() and late[:, 1].all()  # the two strongest trends, every row
    assert not late[:, 2:].any()


def test_momentum_signal_uses_only_closes_before_the_entry_row():
    bars = _bars([0.003, 0.002, 0.001, 0.0, -0.001])
    params = {"lookback": 60, "skip": 0, "top": 2}
    base = REGISTRY["momentum"](bars, params)
    closes = bars.closes.copy()
    closes[150:, :] = closes[150:, ::-1]  # rewrite the future from row 150 on
    changed = REGISTRY["momentum"](bars._replace(closes=closes), params)
    assert (base[:151] == changed[:151]).all()  # row 150 enters at its open, sees up to row 149


def test_reversal_signal_marks_bottom_names():
    bars = _bars([0.003, 0.002, 0.001, 0.0, -0.001], noise=0.0002)
    signal = REGISTRY["reversal"](bars, {"lookback": 20, "bottom": 1})
    eligible = signal.any(axis=1)
    assert (signal[eligible].sum(axis=1) == 1).all()
    assert signal[100:, 4].all()  # the steadily falling name is always the loser


def test_signal_nan_rows_are_false():
    bars = _bars([0.003, 0.002, 0.001, 0.0, -0.001])
    opens, closes = bars.opens.copy(), bars.closes.copy()
    closes[:, 0] = np.nan
    opens[250:260, 1] = np.nan
    nan_bars = bars._replace(opens=opens, closes=closes)
    for name, params in (
        ("momentum", {"lookback": 60, "skip": 5, "top": 2}),
        ("reversal", {"lookback": 20, "bottom": 2}),
        ("always", {}),
    ):
        signal = REGISTRY[name](nan_bars, params)
        assert signal.dtype == bool
        assert not signal[250:260, 1].any()  # no open, no entry
        if name != "always":
            assert not signal[:, 0].any()  # no closes, never ranked
    assert REGISTRY["always"](nan_bars, {})[:, 0].all()


def test_load_bars_refuses_test_split(tmp_path):
    with pytest.raises(ValueError, match="test split is reserved"):
        load_bars(tmp_path / "does-not-exist", ["AAA"], "test")


def _write_symbol(root: Path, symbol: str, dates: np.ndarray) -> None:
    """One `<YEAR>.parquet` file per calendar year, the layout `hft.ml.download` writes."""
    folder = root / "1Day" / symbol
    folder.mkdir(parents=True)
    # Daily bars are stamped at 05:00 UTC, which is the same New York date all year.
    stamps = (dates.astype("datetime64[s]").astype("int64") + 5 * 3600) * 1_000_000_000
    n = len(dates)
    price = 100.0 + np.arange(n, dtype=float)
    table = pa.table(
        {
            "t": stamps,
            "o": price,
            "h": price + 1,
            "l": price - 1,
            "c": price + 0.5,
            "v": np.full(n, 1000.0),
            "vw": price,
            "n": np.full(n, 10, dtype="int64"),
        },
        schema=SCHEMA,
    )
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    for year in np.unique(years):
        pq.write_table(table.filter(pa.array(years == year)), folder / f"{year}.parquet")


def test_load_bars_cuts_rows_to_development_years(tmp_path):
    dates = np.concatenate([_business_days("2022-01-03", 400), _business_days("2025-01-02", 20)])
    _write_symbol(tmp_path, "AAA", dates)
    _write_symbol(tmp_path, "BBB", dates[:-5])
    bars = load_bars(tmp_path, ["AAA", "BBB"], "development")
    years = bars.dates.astype("datetime64[Y]").astype(int) + 1970
    assert years.max() == 2022 and years.min() == 2022
    assert bars.symbols == ("AAA", "BBB")
    assert bars.opens.shape == (len(bars.dates), 2) == bars.volumes.shape
    assert bars.opens.dtype == np.float64
    assert bars.dates[0] == "2022-01-03"
    assert np.isfinite(bars.opens).all()


def test_load_bars_raises_without_data_for_the_split(tmp_path):
    with pytest.raises(FileNotFoundError, match="1Day"):
        load_bars(tmp_path / "missing", ["AAA"], "development")
    (tmp_path / "1Day").mkdir()
    with pytest.raises(FileNotFoundError, match="no daily bars"):
        load_bars(tmp_path, ["AAA"], "development")
    _write_symbol(tmp_path, "AAA", _business_days("2025-01-02", 20))  # reserved years only
    with pytest.raises(FileNotFoundError, match="no daily bars"):
        load_bars(tmp_path, ["AAA"], "development")


def test_load_bars_never_opens_year_files_after_the_split(tmp_path):
    _write_symbol(tmp_path, "AAA", _business_days("2022-01-03", 300))
    for name in ("2024.parquet", "2025.parquet"):
        (tmp_path / "1Day" / "AAA" / name).write_bytes(b"not a parquet file")
    bars = load_bars(tmp_path, ["AAA"], "development")  # would fail if it read 2024 or 2025
    assert bars.dates[0] == "2022-01-03" and bars.dates[-1] < "2023"
    with pytest.raises(ValueError, match="test split is reserved"):
        load_bars(tmp_path, ["AAA"], "test")  # the guard fires before any file is read


def test_load_bars_holdout_keeps_warmup_history_and_run_idea_enters_only_in_split(tmp_path):
    dates = np.concatenate([_business_days("2021-01-04", 1000), _business_days("2025-01-02", 20)])
    _write_symbol(tmp_path, "AAA", dates)
    holdout = load_bars(tmp_path, ["AAA"], "holdout")
    years = set(holdout.dates.astype("datetime64[Y]").astype(int) + 1970)
    assert years == {2021, 2022, 2023, 2024}  # history from the start through 2024, no 2025
    development = load_bars(tmp_path, ["AAA"], "development")
    assert set(development.dates.astype("datetime64[Y]").astype(int) + 1970) == {2021, 2022}

    # 2021-2024 trends; a 40-row lookback is warm well before the holdout starts.
    bars = _bars([0.002, 0.001, 0.0], days=1000, start="2021-01-04")
    spec = IdeaSpec("trend", "momentum", {"lookback": 40, "skip": 0, "top": 1}, hold=5)
    holdout_spec = replace(spec, split="holdout")
    in_holdout = run_idea(holdout_spec, bars, half_spreads=np.zeros(3), trials=1)
    holdout_rows = (bars.dates >= "2023-01-01") & (bars.dates < "2025-01-01")
    # One entry per holdout row except the last `hold` rows, which have no exit.
    assert in_holdout.n_trades == holdout_rows.sum() - spec.hold
    in_development = run_idea(spec, bars, half_spreads=np.zeros(3), trials=1)
    development_rows = bars.dates < "2023-01-01"
    assert in_development.n_trades == development_rows.sum() - 40 - 1 - spec.hold


def test_run_idea_always_signal_has_zero_excess_before_costs():
    bars = _bars([0.001, 0.0005, 0.0, 0.0008])
    half = np.full(4, 1.5)
    spec = IdeaSpec(name="hold", signal="always", params={}, hold=1)
    result = run_idea(spec, bars, half_spreads=half, trials=1)
    assert isinstance(result, IdeaResult)
    # Excess is measured against the cost-free equal-weight benchmark, so holding
    # everything for a day loses exactly the round trip: 2 * (1.5 + 1.0) bp.
    assert result.excess_bp == pytest.approx(-5.0, abs=1e-6)
    benchmark = (bars.opens[1:] / bars.opens[:-1] - 1).mean() * 1e4
    assert result.net_bp == pytest.approx(benchmark - 5.0, abs=0.05)
    assert result.net_bp_3x == pytest.approx(benchmark - 15.0, abs=0.05)
    assert result.n_trades == 399 * 4  # the last row has no exit
    assert result.trials == 1


def test_run_idea_passes_only_when_ci_low_positive_and_3x_positive():
    trending = _bars([0.004, 0.003, 0.0, -0.001, 0.0])
    spec = IdeaSpec("trend", "momentum", {"lookback": 40, "skip": 0, "top": 2}, hold=5)
    good = run_idea(spec, trending, half_spreads=np.full(5, 1.5), trials=10)
    assert good.ci_low_bp > 0 and good.net_bp_3x > 0 and good.passed
    assert 0.0 <= good.deflated_sharpe <= 1.0 and good.sharpe > 0

    falling = _bars([-0.003, -0.002, -0.001, -0.002, -0.003])
    bad = run_idea(spec, falling, half_spreads=np.full(5, 1.5), trials=10)
    assert bad.ci_low_bp < 0 and not bad.passed

    # Edge survives 1x costs but not 3x: pass requires both.
    thin = _bars([0.0004, 0.0003, 0.0, 0.0, 0.0], noise=0.0001)
    expensive = np.full(5, 15.0)  # 80 bp gross per hold vs 32 bp (1x) and 96 bp (3x)
    spec1 = IdeaSpec("thin", "always", {}, hold=20, symbols=("S0", "S1"))
    result = run_idea(spec1, thin, half_spreads=expensive, trials=1)
    assert result.ci_low_bp > 0 and result.net_bp_3x < 0 and not result.passed


def test_run_idea_restricts_to_symbols_and_refuses_test_split():
    bars = _bars([0.001, 0.0, 0.002])
    spec = IdeaSpec("sub", "always", {}, hold=1, symbols=("S2",))
    result = run_idea(spec, bars, half_spreads=np.zeros(3), trials=1)
    assert result.n_trades == 399
    with pytest.raises(ValueError, match="test split is reserved"):
        run_idea(
            IdeaSpec("t", "always", {}, hold=1, split="test"),
            bars,
            half_spreads=np.zeros(3),
            trials=1,
        )
    with pytest.raises(ValueError, match="half_spreads"):
        run_idea(spec, bars, half_spreads=np.zeros(2), trials=1)


def test_run_idea_never_reads_rows_after_the_split():
    """Opens past 2022 are poisoned; development results must not move."""
    bars = _bars([0.002, 0.001, 0.0], days=1900, start="2016-01-04")
    spec = IdeaSpec("trend", "momentum", {"lookback": 40, "skip": 0, "top": 1}, hold=5)
    base = run_idea(spec, bars, half_spreads=np.full(3, 1.5), trials=1)
    late = bars.dates.astype("datetime64[Y]").astype(int) + 1970 >= 2023
    assert late.any()
    opens = bars.opens.copy()
    opens[late] *= 1000.0
    poisoned = run_idea(spec, bars._replace(opens=opens), half_spreads=np.full(3, 1.5), trials=1)
    assert poisoned == base


def test_result_row_is_single_line():
    spec = IdeaSpec("name|with pipe", "momentum", {"lookback": 20, "top": 3}, hold=5)
    result = IdeaResult(
        spec=spec,
        n_trades=120,
        net_bp=12.5,
        ci_low_bp=1.2,
        ci_high_bp=23.0,
        positive_share=0.55,
        net_bp_3x=3.1,
        excess_bp=4.0,
        sharpe=0.8,
        deflated_sharpe=0.7,
        trials=40,
        passed=True,
    )
    row = result_row(result, "2026-12-21")
    assert "\n" not in row and row.startswith("| 2026-12-21 |") and row.endswith("|")
    assert row.replace("\\|", "").count("|") == 15  # 14 cells, escaped pipe is text
    assert "pass" in row.lower()


def test_half_cent_floor_binds_on_low_priced_symbol():
    bars = _bars([0.0, 0.0], days=50, noise=0.0)
    flat = bars._replace(opens=np.full_like(bars.opens, 2.0), closes=np.full_like(bars.closes, 2.0))
    flat.opens[:, 1] = 200.0
    costs = per_row_costs(flat, np.array([0.5, 0.5]), 1.0)
    # Half a cent at $2.00 is 25 bp, above the 0.5 bp estimate; at $200 the estimate wins.
    assert costs[0, 0] == pytest.approx((25.0 + 1.0) / 1e4)
    assert costs[0, 1] == pytest.approx((0.5 + 1.0) / 1e4)
    assert per_row_costs(flat, np.array([0.5, 0.5]), 3.0)[0, 0] == pytest.approx(78.0 / 1e4)
    spec = IdeaSpec("cheap", "always", {}, hold=1, symbols=("S0",))
    result = run_idea(spec, flat, half_spreads=np.array([0.5, 0.5]), trials=1)
    assert result.net_bp == pytest.approx(-52.0)  # flat price: buy and sell cost 26 bp each
    assert result.excess_bp == pytest.approx(-52.0)


def test_per_row_costs_use_each_rows_price_and_skip_missing_opens():
    bars = _bars([0.0], days=10, noise=0.0)
    opens = bars.opens.copy()
    opens[:5, 0], opens[5, 0] = 2.0, np.nan  # a split-style jump: cheap, then expensive
    opens[6:, 0] = 100.0
    costs = per_row_costs(bars._replace(opens=opens), np.array([0.5]), 1.0)
    assert costs[0, 0] == pytest.approx(26.0 / 1e4) and costs[7, 0] == pytest.approx(1.5 / 1e4)
    assert np.isnan(costs[5, 0])
    assert costs[1, 0] == pytest.approx(26.0 / 1e4)  # floor from this row's price, not row 7's


def test_run_idea_statistics_share_one_cohort_basis():
    bars = _bars([0.001, 0.0005, 0.0, 0.0008, 0.002], days=300)
    spec = IdeaSpec("m", "momentum", {"lookback": 20, "skip": 0, "top": 2}, hold=3)
    result = run_idea(spec, bars, half_spreads=np.full(5, 1.5), trials=1)
    signal = REGISTRY["momentum"](bars, spec.params)
    trades = drift(bars.dates, bars.opens, signal, per_row_costs(bars, np.full(5, 1.5), 1.0), 3)
    entries = np.array([t["entry"] for t in trades])
    benchmark_bp = (
        np.mean(
            [
                np.mean([t["benchmark"] for t in trades if t["entry"] == e])
                for e in np.unique(entries)
            ]
        )
        * 1e4
    )
    assert result.excess_bp == pytest.approx(result.net_bp - benchmark_bp)
    assert result.ci_low_bp < result.net_bp < result.ci_high_bp


def test_signals_name_a_missing_required_param():
    bars = _bars([0.001, 0.0, 0.002])
    with pytest.raises(ValueError, match="needs param 'lookback'"):
        REGISTRY["momentum"](bars, {"top": 2})
    with pytest.raises(ValueError, match="needs param 'bottom'"):
        REGISTRY["reversal"](bars, {"lookback": 5})


def test_append_ledger_row_writes_header_for_missing_or_empty_file(tmp_path):
    from hft.ideas.harness import append_ledger_row, ledger_header, ledger_preamble

    missing = tmp_path / "a.md"
    append_ledger_row(missing, "| row |")
    assert missing.read_text() == ledger_preamble() + ledger_header() + "| row |\n"
    empty = tmp_path / "b.md"
    empty.write_text("\n")
    append_ledger_row(empty, "| row |")
    assert empty.read_text() == ledger_preamble() + ledger_header() + "| row |\n"
    assert "traded (unadjusted) price" in ledger_preamble()


def test_append_ledger_row_keeps_existing_text_and_adds_a_newline(tmp_path):
    from hft.ideas.harness import append_ledger_row

    path = tmp_path / "ledger.md"
    path.write_text("# Ledger\n\n| first |")  # no trailing newline
    append_ledger_row(path, "| second |")
    assert path.read_text() == "# Ledger\n\n| first |\n| second |\n"


def test_append_ledger_row_appends_in_place_without_rewriting(tmp_path, monkeypatch):
    from hft.ideas.harness import append_ledger_row, ledger_header

    path = tmp_path / "ledger.md"
    path.write_text("# Ledger\n\n" + ledger_header() + "| first |\n")

    def no_rewrite(self, *args, **kwargs):
        raise AssertionError("an existing ledger must be appended to, not rewritten")

    monkeypatch.setattr(Path, "write_text", no_rewrite)
    append_ledger_row(path, "| second |")
    assert path.read_text().endswith(ledger_header() + "| first |\n| second |\n")


def _write_raw(root: Path, symbol: str, dates: np.ndarray, scale: float) -> None:
    """`1DayRaw/<symbol>`: the `_write_symbol` bars with every price times `scale`."""
    _write_symbol(root, symbol, dates)
    (root / "1DayRaw").mkdir(exist_ok=True)
    folder = root / "1Day" / symbol
    folder.rename(root / "1DayRaw" / symbol)
    for path in (root / "1DayRaw" / symbol).glob("*.parquet"):
        table = pq.read_table(path)
        columns = {name: table.column(name).to_numpy() for name in table.column_names}
        for name in ("o", "h", "l", "c", "vw"):
            columns[name] = columns[name] * scale
        pq.write_table(pa.table(columns, schema=SCHEMA), path)


def test_load_bars_fills_factors_and_floor_uses_traded_price(tmp_path):
    dates = _business_days("2016-01-04", 20)
    adjusted_root = tmp_path / "adj"
    _write_symbol(adjusted_root, "AAA", dates)
    scratch = tmp_path / "scratch"
    _write_raw(scratch, "AAA", dates, 4.0)  # raw twin, built aside, then moved in
    (scratch / "1DayRaw").rename(adjusted_root / "1DayRaw")
    bars = load_bars(adjusted_root, ["AAA"], "development")
    assert bars.factors is not None and bars.factors.shape == bars.opens.shape
    # Raw closes are 4x the adjusted ones, so the factor is exactly 4.0 on every row.
    np.testing.assert_allclose(bars.factors, 4.0)
    with_floor = per_row_costs(bars, np.array([0.0]), 1.0)
    without = per_row_costs(bars._replace(factors=None), np.array([0.0]), 1.0)
    floor_bp = (np.array(0.005) / bars.opens[0, 0] * 1e4).item()
    assert without[0, 0] == pytest.approx((floor_bp + 1.0) / 1e4)
    assert with_floor[0, 0] == pytest.approx((floor_bp / 4.0 + 1.0) / 1e4)
    assert with_floor[0, 0] < without[0, 0]


def test_factor_fallbacks_count_traded_sessions_without_a_raw_close(tmp_path):
    dates = _business_days("2016-01-04", 20)
    _write_symbol(tmp_path, "AAA", dates)
    _write_symbol(tmp_path, "BBB", dates[5:])  # listed later: 15 traded sessions
    bars = load_bars(tmp_path, ["AAA", "BBB"], "development")
    # No 1DayRaw at all: every traded session is priced as adjusted, none before listing.
    assert factor_fallbacks(tmp_path, bars) == {"AAA": 20, "BBB": 15}
    scratch = tmp_path / "scratch"
    _write_raw(scratch, "AAA", dates[:12], 4.0)  # raw rows stop after 12 sessions
    (scratch / "1DayRaw").rename(tmp_path / "1DayRaw")
    assert factor_fallbacks(tmp_path, load_bars(tmp_path, ["AAA", "BBB"], "development")) == {
        "AAA": 8,
        "BBB": 15,
    }


def test_load_bars_without_raw_directory_has_no_factors(tmp_path):
    _write_symbol(tmp_path, "AAA", _business_days("2022-01-03", 30))
    assert load_bars(tmp_path, ["AAA"], "development").factors is None


def test_cut_and_subset_keep_factors():
    bars = _bars([0.0, 0.0], days=10)
    bars = bars._replace(factors=np.full(bars.opens.shape, 2.0))
    spec = IdeaSpec("x", "always", {}, hold=1, symbols=("S0",))
    result = run_idea(spec, bars, half_spreads=np.zeros(2), trials=1)
    # Opens near $100 at factor 2: floor is 0.5 bp per side at the traded price of $200.
    plain = run_idea(spec, bars._replace(factors=None), half_spreads=np.zeros(2), trials=1)
    assert result.net_bp > plain.net_bp
