import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from split_bars import split_factors

from hft.ml.features import MinuteData

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyst_upgrade.py"


def _module():
    spec = importlib.util.spec_from_file_location("analyst_upgrade", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_intervals_resample_whole_dates():
    module = _module()
    rng = np.random.default_rng(0)
    dates = ["d1"] * 50 + ["d2"] * 50  # two dates only: trades on a date move together
    values = [0.01] * 50 + [-0.01] * 50
    low, high = module.clustered_interval(dates, values, rng)
    assert low < 0 < high  # resampling dates, not trades, keeps the uncertainty
    out = module.summary(["a", "b", "c"], [0.002, 0.003, 0.001], rng)
    assert out["trades"] == 3 and out["mean_bp"] == 20.0 and out["passes"]


def test_day_spread_uses_minute_session_factor(monkeypatch):
    module = _module()
    symbols = [s.ticker for s in module.UNIVERSE if not s.trade_only]
    dates = np.array(["2016-03-01", "2016-03-02"], dtype="datetime64[D]")
    frame = SimpleNamespace(dates=dates, valid=np.ones((2, len(symbols)), bool))
    news = np.zeros((2, len(symbols), len(module.NEWS_FEATURES)))
    news[:, 0, module.ANALYST] = 1.0  # the first symbol has an upgrade on both days
    opens = np.full((2, 390), 25.0)  # adjusted; traded 100 before a 4:1 split on day two
    data = MinuteData(
        dates=dates,
        open=opens,
        valid=np.ones(opens.shape, bool),
        last_minute=np.full(2, 385),
        channels=np.zeros((*opens.shape, 5), np.float32),
    )
    spreads, factor_calls = [], []

    def recording_simulate_day(*args, **kwargs):
        spreads.append(kwargs["half_spread_bps"])

    def recording_factors(root, symbol, minute):
        # Minute-basis factors, one per row of that symbol's own minute store.
        factor_calls.append((symbol, minute))
        return split_factors(minute.dates, 1, "2016-03-02")[:, 0]

    for name, value in {
        "load_calendar": lambda root: [],
        "daily_frame": lambda root, names: frame,
        "read_news": lambda root: None,
        "news_features": lambda *args: news,
        "split_mask": lambda days, split: np.ones(len(days), bool),
        "minute_store": lambda root, names, calendar: {names[0]: data},
        "minute_session_factors": recording_factors,
        "_costs": lambda names: np.zeros(len(names)),  # the floor is the whole half-spread
        "_holding": lambda *args: np.zeros(2),
        "simulate_day": recording_simulate_day,
    }.items():
        monkeypatch.setattr(module, name, value)
    module.evaluate(Path("unused"), "validation")
    # Day one: 1x and 3x at traded 100 (0.5 bp); day two: after the split, 25 (2 bp).
    assert spreads == [0.5, 0.5, 2.0, 2.0]
    assert factor_calls == [(symbols[0], data)]  # once per symbol, on its minute store
