"""Decision rules that work on any stock without training."""

from dataclasses import dataclass
from pathlib import Path

RULE_STRATEGIES = frozenset({"ema-crossover", "hold-day"})
# Run on a clock (orders at set times around the open and close), not on 5 s bars.
SCHEDULED_STRATEGIES = frozenset({"overnight-drift", "news-picks", "momentum", "portfolio"})
STRATEGY_VERSION = "1"


@dataclass(frozen=True)
class StrategySpec:
    name: str
    version: str = STRATEGY_VERSION
    bundle: Path | None = None

    @property
    def is_rule(self):
        return self.name in RULE_STRATEGIES

    @property
    def is_scheduled(self):
        return self.name in SCHEDULED_STRATEGIES


def parse_strategy(text: str) -> StrategySpec:
    if text.startswith("portfolio:") and len(text) > len("portfolio:"):
        # A portfolio of sleeves described by a TOML file (hft/trading/portfolio_config.py).
        return StrategySpec("portfolio", bundle=Path(text.removeprefix("portfolio:")))
    if text == "portfolio":
        raise ValueError("a portfolio run needs its config: portfolio:<config.toml>")
    if text in RULE_STRATEGIES or text in SCHEDULED_STRATEGIES:
        return StrategySpec(text)
    if text.startswith("news-picks:") and len(text) > len("news-picks:"):
        # A frozen ML day-trader variant folder (config.json plus saved daily weights).
        return StrategySpec("news-picks", bundle=Path(text.removeprefix("news-picks:")))
    if text.startswith("model:") and len(text) > len("model:"):
        return StrategySpec("model", bundle=Path(text.removeprefix("model:")))
    raise ValueError(
        f"unknown strategy {text!r}; use ema-crossover, hold-day, overnight-drift, momentum, "
        "news-picks:<variant folder>, portfolio:<config.toml> or model:<bundle>"
    )


def rule_action(name: str, history) -> int:
    """Flat (0) or long (1) from completed bars; same rules as the research controls."""
    if name == "hold-day":
        return 1
    if name == "ema-crossover":
        from .research import ema

        closes = [b.close for b in history]
        return int(ema(closes, 5)[-1] > ema(closes, 20)[-1])
    raise ValueError(f"unknown rule strategy {name!r}")
