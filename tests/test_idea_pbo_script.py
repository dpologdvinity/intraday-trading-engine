"""Tests for scripts/idea_pbo.py: variant parsing, the date-aligned matrix and the PBO."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.harness import IdeaSpec, run_idea
from hft.ideas.signals import Bars

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "idea_pbo.py"


def _module():
    spec = importlib.util.spec_from_file_location("idea_pbo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bars(days: int = 400, symbols: int = 12) -> Bars:
    rng = np.random.default_rng(3)
    dates = np.arange(
        np.datetime64("2016-01-04"), np.datetime64("2016-01-04") + np.timedelta64(days * 2, "D")
    )
    dates = dates[np.is_busday(dates)][:days]
    closes = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, (days, symbols)), axis=0)
    opens = np.vstack([closes[:1], closes[:-1]])
    return Bars(
        dates.astype(str), opens, np.maximum(opens, closes), np.minimum(opens, closes),
        closes, np.full_like(closes, 1e6), tuple(f"S{i}" for i in range(symbols)),
    )  # fmt: skip


def test_parse_variant():
    assert _module().parse_variant("momentum:lookback=126,skip=21,top=10") == (
        "momentum",
        {"lookback": 126, "skip": 21, "top": 10},
    )
    with pytest.raises(ValueError):
        _module().parse_variant("nosuch:a=1")
    with pytest.raises(ValueError):
        _module().parse_variant("momentum:lookback")


def test_run_idea_exposes_daily_net_matching_its_mean():
    bars, spreads = _bars(), np.full(12, 2.0)
    spec = IdeaSpec("m", "momentum", {"lookback": 60, "skip": 5, "top": 3}, 5, "development")
    result = run_idea(spec, bars, half_spreads=spreads, trials=1)
    assert result.daily_net
    assert np.mean(list(result.daily_net.values())) * 1e4 == pytest.approx(result.net_bp)


def test_pbo_matrix_aligns_variants_by_date_and_pbo_is_a_probability():
    module = _module()
    variants = [("momentum", {"lookback": 60, "skip": 5, "top": t}) for t in (2, 3, 4)]
    matrix, labels = module.pbo_matrix(_bars(), np.full(12, 2.0), variants, 5)
    assert matrix.shape[1] == 3 and len(labels) == 3 and matrix.shape[0] > 100
    assert not np.isnan(matrix).any()
    assert 0.0 <= module.pbo(matrix, blocks=8) <= 1.0
