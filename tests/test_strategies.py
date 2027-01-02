"""Tests for strategy names and the run identity of scheduled strategies."""

from decimal import Decimal
from pathlib import Path

import pytest

from hft.strategies import SCHEDULED_STRATEGIES, parse_strategy
from hft.trading.command import run_identity

IDENTITY = {
    "daily_loss": 0.02,
    "max_drawdown": 0.05,
    "max_spread_bps": 10.0,
    "engine": "schedule",
    "engine_version": "1",
    "feed": "iex",
}


def test_parse_strategy_portfolio_prefix_and_identity_hashes_config(tmp_path):
    spec = parse_strategy("portfolio:configs/portfolio-paper.toml")
    assert spec.name == "portfolio" and spec.bundle == Path("configs/portfolio-paper.toml")
    assert spec.is_scheduled and "portfolio" in SCHEDULED_STRATEGIES
    for bare in ("portfolio", "portfolio:"):
        with pytest.raises(ValueError, match="portfolio"):
            parse_strategy(bare)
    config = tmp_path / "portfolio.toml"
    config.write_text("total_budget = 5000\n")
    strategy = parse_strategy(f"portfolio:{config}")
    budgets = {("momentum", "AAPL"): Decimal(200), ("fallback", "AAPL"): Decimal(1000)}
    first = run_identity(budgets, strategy, **IDENTITY)
    assert run_identity(budgets, strategy, **IDENTITY) == first  # deterministic
    config.write_text("total_budget = 6000\n")  # same path, different bytes
    assert run_identity(budgets, strategy, **IDENTITY) != first
    # Book budgets keyed (sleeve, symbol) are part of the identity too.
    budgets[("momentum", "AAPL")] = Decimal(300)
    assert run_identity(budgets, strategy, **IDENTITY) != first


def test_plain_symbol_identity_is_unchanged_by_sleeve_support():
    """Legacy runs hash `{symbol: budget}` exactly as before, so their state still loads."""
    import hashlib
    import json
    from dataclasses import asdict

    from hft.account import Costs
    from hft.trading.budget import budget_risk_config

    strategy = parse_strategy("momentum")
    value = {
        "budgets": {"AAPL": "100"},
        "strategy": ["momentum", "1", None],
        "engine": ["schedule", "1"],
        "risk": asdict(budget_risk_config(0.02, 0.05)),
        "max_entry_spread_bps": "10.0",
        "costs": asdict(Costs()),
        "latency_ms": 75,
        "bar_seconds": 5,
        "feed": "iex",
    }
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    expected = hashlib.sha256(text.encode()).hexdigest()
    assert run_identity({"AAPL": Decimal(100)}, strategy, **IDENTITY) == expected
