"""Configuration of a portfolio paper run: one TOML file names the budget, sleeves and schedule.

`--strategy portfolio:<config.toml>` reads this file. Example (`configs/portfolio-paper.toml`):

    total_budget = 5000            # dollars the whole portfolio sizes against
    k = 2.0                        # edge gate: claimed edge >= k x round-trip cost
    universe = "ml"                # or: symbols = ["AAPL", ...] or symbols_file = "x.txt"
    data_root = "data/ml"          # daily bars root (default data/ml)
    half_spread_default_bps = 5.0  # optional: half-spread of names outside the ML universe
    refresh_time = "08:55"         # New York time of the daily bar refresh
    trade_window = ["09:31", "10:30"]
    allocate_weekday = 0           # Monday: the weekly allocator step, before the open

    [allocator]                    # any `AllocatorConfig` field
    probation = 0.05

    [multiday_drawdown]            # rolling 60-session limit, required for every traded sleeve
    momentum = 0.08
    fallback = 0.10

    [[sleeves]]
    name = "fallback"
    kind = "fallback"              # momentum | fallback | series
    fraction = 1.0
    names = 5
    trend_window = 200

    [[sleeves]]
    name = "momentum"
    kind = "momentum"
    fraction = 0.40
    top = 10
    validation_series = "artifacts/portfolio/momentum-oos"

Semantics:

- `fraction` is the largest share of `total_budget` a sleeve may hold; its allocator weight
  is clipped to it. The non-fallback fractions must sum to at most 1. The single fallback
  sleeve receives the allocator's remainder, clipped to its own fraction.
- Every traded sleeve (momentum, fallback) gets one book per symbol. A book's budget is
  its sleeve's whole capital, `fraction x total_budget`, as a soft cap (see
  `book_budgets`): the books of one sleeve share that capital, so their budgets overlap.
  The broker's start check needs only `total_budget` in free cash (the non-fallback
  fractions sum to at most 1 and the fallback gets only the remainder). In a portfolio run
  the operative limits are the account-wide `AccountGuard` (daily loss on `total_budget`
  plus profit; its 5% drawdown latch is off while every traded sleeve is multi-day), the
  broker's own cash check on every buy and the per-sleeve multi-day drawdown guard. The
  per-book budget gateway limits (fractions of a book's budget) are not operative.
- The run identity hashes this file's bytes. Things it only points to are not part of
  the identity: the membership of `universe = "ml"` (`hft.ml.universe`) and the contents
  of `validation_series` directories (the evidence is expected to change).
- `validation_series` is a directory with `oos-daily.npy`, `oos-dates.npy` and
  `config.json` (the `scripts/portfolio_backtest.py --series` layout), relative to the
  repository root. It may be absent: the runner then treats the validation evidence as
  empty (the sleeve cannot be funded through the deflated Sharpe; the paper route works).
- `pbo` (optional, per sleeve) is the sleeve's estimated probability of backtest
  overfitting. Without it the deflated Sharpe cannot fund the sleeve.
- `weight_override` and `override_reason` (optional, both or neither, on a traded sleeve
  other than the fallback) pin the sleeve's allocator weight by hand: the weight replaces
  the one its evidence tier would give, and the written reason goes into every
  `allocator.jsonl` row beside it. It is an explicit paper-evidence allocation, not research
  funding (`configs/portfolio-v2.toml`). The weight is in (0, 1], at most the sleeve's own
  `fraction`, and all overrides together are at most the allocator's `cap`, so the fallback
  keeps at least `1 - cap`. Together with the probation weight of every other non-fallback
  sleeve they must also stay within 1, so the allocator never has to scale a pinned weight
  down and the logged `weight_override` is always the applied weight. A defunded sleeve still
  gets 0 (`hft.portfolio.allocator`). The
  fallback sleeve cannot carry one (it takes the remainder) and neither can a `series` sleeve
  (its weight would only sit in cash).
- `symbols_file` (one ticker per line, `hft.ml.universe.read_symbol_file`) is the third way
  to name the symbols. Its contents enter the identity through the book budgets, which
  are keyed by every `(sleeve, symbol)` book.
- `data_root` (default `data/ml`) is where the runner refreshes and loads daily bars.
  `half_spread_default_bps` (default none) prices names outside the ML universe in the
  edge gate; without it such names have no half-spread, as before.
- The fallback sleeve trades only ML-universe names (its documented default), so its
  books cover `symbols` that are in `hft.ml.universe.UNIVERSE`; other traded sleeves get
  a book for every symbol.
- `accruals` sleeves (`top`, default 25) hold the lowest-accruals names
  (`hft.portfolio.sleeves.accruals`).
- `cash_symbol` (optional, fallback sleeve only; default unset = plain cash) names a Treasury
  bill ETF (`configs/portfolio-v2.toml`: SGOV) in which the fallback holds its capital while
  its trend filter keeps it out of the market. It must be a Treasury bill or money-market ETF:
  the runner's account guard and shadow rows accept its latest trade of any age, which is safe
  only for a fund whose price moves by cents
  (`docs/specs/2026-12-31-cash-yield-holding-design.md`). It gets one more book,
  `(fallback, cash_symbol)`, with the sleeve's book budget, and it may not be one of the
  portfolio's `symbols` (the fallback never ranks it, and no other sleeve may hold it). The
  runner implements the holding; the sleeve, the allocator and the backtester know nothing of
  it. Setting it changes the file's bytes, hence the run identity.
- `series` sleeves are validation series only: they have no live trader and no books.
- `multiday_drawdown` is parsed and validated here and REQUIRED for every traded sleeve
  (momentum, fallback), because the account's 5% latch is off for multi-day sleeves and
  this limit is their only drawdown bound. `hft/trading/multiday_guard.py` enforces it (a
  rolling 60-session limit that blocks the sleeve's entries, never its exits). `series`
  sleeves hold nothing and take no limit.
"""

import math
import re
import tomllib
from dataclasses import dataclass, field, fields
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from ..portfolio.allocator import AllocatorConfig, WeightOverride, check_overrides
from .broker import SLEEVE_NAME, BookKey
from .multiday_guard import MULTIDAY_KINDS

ROOT = Path(__file__).resolve().parents[2]
SleeveKind = Literal["momentum", "fallback", "accruals", "series"]
KINDS: tuple[str, ...] = ("momentum", "fallback", "accruals", "series")
TRADED_KINDS = frozenset({"momentum", "fallback", "accruals"})
# Per-kind parameters and their defaults; `fraction` and `pbo` are accepted for every kind.
KIND_PARAMS: dict[str, dict[str, int]] = {
    "momentum": {"top": 10},
    "fallback": {"names": 5, "trend_window": 200},
    "accruals": {"top": 25},
    "series": {},
}
# Optional per-kind parameters with no default: absent unless the file sets them. The momentum
# sleeve's `lookback` and `skip` (both or neither) select the daily-lookback score instead of
# the 12-1 month-end one; `skip` may be 0.
OPTIONAL_PARAMS: dict[str, tuple[str, ...]] = {"momentum": ("lookback", "skip")}
DEFAULT_DATA_ROOT = "data/ml"  # the one default of `data_root`, relative to the root
SYMBOL = re.compile(r"[A-Z][A-Z0-9.-]{0,14}")
CLOCK_TIME = re.compile(r"([01]\d|2[0-3]):[0-5]\d")
TOP_LEVEL = frozenset(
    {
        "total_budget",
        "k",
        "universe",
        "symbols",
        "symbols_file",
        "data_root",
        "half_spread_default_bps",
        "refresh_time",
        "trade_window",
        "allocate_weekday",
        "allocator",
        "multiday_drawdown",
        "sleeves",
    }
)
SLEEVE_KEYS = frozenset(
    {
        "name",
        "kind",
        "validation_series",
        "shadow_when_unfunded",
        "weight_override",
        "override_reason",
        "cash_symbol",
    }
)
FRACTION_TOLERANCE = 1e-9
CENT = Decimal("0.01")


def _positive_int(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive whole number")
    return value


def _fraction(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    value = float(value)
    if not (math.isfinite(value) and 0 < value <= 1):
        raise ValueError(f"{name} must be in (0, 1]")
    return value


@dataclass(frozen=True)
class SleeveConfig:
    """One sleeve: `params` holds `fraction`, the optional `pbo` and the kind's parameters
    (`top` for momentum, `names` and `trend_window` for the fallback), defaults filled in.
    `override` is the optional hand-pinned allocator weight with its reason. `cash_symbol`
    (fallback only) is the ticker that holds the sleeve's capital while it is out of the
    market; None holds plain cash."""

    name: str
    kind: SleeveKind
    params: dict
    validation_series: Path | None
    shadow_when_unfunded: bool = True
    override: WeightOverride | None = None
    cash_symbol: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not SLEEVE_NAME.fullmatch(self.name):
            raise ValueError(f"invalid sleeve name: {self.name!r}")
        if self.kind not in KINDS:
            raise ValueError(f"sleeve {self.name}: unknown kind {self.kind!r}; use {KINDS}")
        optional = OPTIONAL_PARAMS.get(self.kind, ())
        allowed = {"fraction", "pbo", *KIND_PARAMS[self.kind], *optional}
        unknown = set(self.params) - allowed
        if unknown:
            raise ValueError(f"sleeve {self.name}: unknown settings {sorted(unknown)}")
        params = {**KIND_PARAMS[self.kind], "fraction": 1.0, **self.params}
        params["fraction"] = _fraction(f"sleeve {self.name}: fraction", params["fraction"])
        for key in KIND_PARAMS[self.kind]:
            params[key] = _positive_int(f"sleeve {self.name}: {key}", params[key])
        if optional:
            given = [key for key in optional if key in params]
            if given and len(given) != len(optional):
                raise ValueError(f"sleeve {self.name}: {' and '.join(optional)} go together")
            if given:
                params["lookback"] = _positive_int(
                    f"sleeve {self.name}: lookback", params["lookback"]
                )
                skip = params["skip"]
                if not isinstance(skip, int) or isinstance(skip, bool) or skip < 0:
                    raise ValueError(f"sleeve {self.name}: skip must be a whole number, 0 or more")
        if params.get("pbo") is not None:
            pbo = params["pbo"]
            if isinstance(pbo, bool) or not isinstance(pbo, (int, float)) or not 0 <= pbo <= 1:
                raise ValueError(f"sleeve {self.name}: pbo must be in [0, 1]")
            params["pbo"] = float(pbo)
        if self.kind == "series" and self.validation_series is None:
            raise ValueError(f"sleeve {self.name}: a series sleeve needs validation_series")
        if not isinstance(self.shadow_when_unfunded, bool):
            raise TypeError(f"sleeve {self.name}: shadow_when_unfunded must be true or false")
        if self.override is not None:
            self._check_override(params["fraction"])
        if self.cash_symbol is not None:
            self._check_cash_symbol()
        object.__setattr__(self, "params", params)

    def _check_cash_symbol(self) -> None:
        """A ticker (the `SYMBOL` format, so never empty), on the fallback sleeve only."""
        symbol = self.cash_symbol
        if not isinstance(symbol, str) or not SYMBOL.fullmatch(symbol):
            raise ValueError(
                f'sleeve {self.name}: cash_symbol must be a ticker like "SGOV", got {symbol!r}'
            )
        if self.kind != "fallback":
            raise ValueError(
                f"sleeve {self.name}: cash_symbol is supported on the fallback sleeve only"
            )

    def _check_override(self, fraction: float) -> None:
        """A pinned weight needs a sleeve that trades, takes no remainder and can hold it."""
        if not isinstance(self.override, WeightOverride):
            raise TypeError(f"sleeve {self.name}: override must be a WeightOverride")
        if self.kind == "fallback":
            raise ValueError(
                f"sleeve {self.name}: the fallback sleeve takes the allocator's remainder, "
                "so it cannot carry a weight_override"
            )
        if not self.traded:
            raise ValueError(
                f"sleeve {self.name}: a {self.kind} sleeve holds nothing, so a weight_override "
                "would only sit in cash"
            )
        if self.override.weight > fraction + FRACTION_TOLERANCE:
            raise ValueError(
                f"sleeve {self.name}: weight_override {self.override.weight:g} is above its "
                f"fraction {fraction:g}, which would clip it silently"
            )

    @property
    def fraction(self) -> float:
        """Largest share of the total budget this sleeve may hold."""
        return self.params["fraction"]

    @property
    def pbo(self) -> float | None:
        """Estimated probability of backtest overfitting, or None when unknown."""
        return self.params.get("pbo")

    @property
    def traded(self) -> bool:
        """True for sleeves with a live trader and books (momentum, fallback)."""
        return self.kind in TRADED_KINDS

    @property
    def slots(self) -> int:
        """Most names the sleeve holds at once (0 for series sleeves, which hold none)."""
        if self.kind in ("momentum", "accruals"):
            return self.params["top"]
        if self.kind == "fallback":
            return self.params["names"]
        return 0


@dataclass(frozen=True)
class PortfolioConfig:
    """A validated portfolio run configuration (see the module docstring)."""

    total_budget: Decimal
    k: float
    sleeves: tuple[SleeveConfig, ...]
    allocator: AllocatorConfig
    refresh_time: str = "08:55"
    trade_window: tuple[str, str] = ("09:31", "10:30")
    allocate_weekday: int = 0
    multiday_drawdown: dict[str, float] = field(default_factory=dict)
    symbols: tuple[str, ...] = ()
    data_root: Path = ROOT / DEFAULT_DATA_ROOT
    half_spread_default_bps: float | None = None

    def __post_init__(self) -> None:
        budget = self.total_budget
        if not isinstance(budget, Decimal) or not budget.is_finite() or budget <= 0:
            raise ValueError("total_budget must be a positive dollar amount")
        if isinstance(self.k, bool) or not isinstance(self.k, (int, float)):
            raise TypeError("k must be a number")
        if not (math.isfinite(self.k) and self.k >= 0):
            raise ValueError("k must be finite and not negative")
        names = [s.name for s in self.sleeves]
        if len(set(names)) != len(names):
            raise ValueError("sleeve names must be unique")
        if [s.kind for s in self.sleeves].count("fallback") != 1:
            raise ValueError(
                "a portfolio needs exactly one fallback sleeve (it gets the remainder)"
            )
        others = sum(s.fraction for s in self.sleeves if s.kind != "fallback")
        if others > 1 + FRACTION_TOLERANCE:
            raise ValueError(f"sleeve fractions other than the fallback sum to {others:g} > 1")
        pinned = {s.name: s.override for s in self.sleeves if s.override is not None}
        check_overrides(pinned, self.allocator)
        if pinned:
            # Probation and override weights are never scaled by funded overflow. Only when they
            # alone exceed 1 does the allocator scale them, and then a row's weight_override
            # would differ from the weight applied, so such a config is refused.
            probation = self.allocator.probation
            others = sum(1 for s in self.sleeves if s.kind != "fallback" and s.override is None)
            fixed = sum(item.weight for item in pinned.values()) + others * probation
            if fixed > 1 + FRACTION_TOLERANCE:
                raise ValueError(
                    f"weight overrides plus the probation weight of {others} other sleeves can "
                    f"reach {fixed:g}, above 1: the allocator would scale a pinned weight down"
                )
        for value in (self.refresh_time, *self.trade_window):
            if not isinstance(value, str) or not CLOCK_TIME.fullmatch(value):
                raise ValueError(f"times are HH:MM (New York), got {value!r}")
        if len(self.trade_window) != 2 or self.trade_window[0] >= self.trade_window[1]:
            raise ValueError("trade_window must be [start, end] with start before end")
        if self.refresh_time >= self.trade_window[0]:
            raise ValueError("refresh_time must come before the trade window")
        weekday = self.allocate_weekday
        if isinstance(weekday, bool) or not isinstance(weekday, int) or not 0 <= weekday <= 4:
            raise ValueError("allocate_weekday must be 0 (Monday) to 4 (Friday)")
        traded = {s.name for s in self.sleeves if s.traded}
        for sleeve in self.sleeves:
            multiday = sleeve.traded and sleeve.kind in MULTIDAY_KINDS
            if multiday and sleeve.name not in self.multiday_drawdown:
                raise ValueError(
                    f"multiday_drawdown needs a limit for the traded sleeve {sleeve.name!r}: "
                    "the account's 5% latch is off for multi-day sleeves, so this limit is "
                    "their only drawdown bound"
                )
        for sleeve, limit in self.multiday_drawdown.items():
            if sleeve not in traded:
                raise ValueError(f"multiday_drawdown names an unknown traded sleeve: {sleeve!r}")
            _fraction(f"multiday_drawdown.{sleeve}", limit)
            if limit >= 1:
                raise ValueError(f"multiday_drawdown.{sleeve} must be below 1")
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("the portfolio needs at least one symbol, each listed once")
        for symbol in self.symbols:
            if not isinstance(symbol, str) or not SYMBOL.fullmatch(symbol):
                raise ValueError(f"invalid symbol: {symbol!r}")

        default = self.half_spread_default_bps
        if default is not None:
            if isinstance(default, bool) or not isinstance(default, (int, float)):
                raise TypeError("half_spread_default_bps must be a number")
            if not (math.isfinite(default) and default > 0):
                raise ValueError("half_spread_default_bps must be positive")
        if not self.sleeve_symbols(self.fallback):
            raise ValueError("the fallback sleeve needs at least one ML-universe symbol")
        for sleeve, symbol in self.cash_symbols.items():
            if symbol in self.symbols:
                raise ValueError(
                    f"sleeve {sleeve}: cash_symbol {symbol} is one of the portfolio's symbols; "
                    "the cash holding needs a book of its own"
                )

    def sleeve_symbols(self, sleeve: SleeveConfig) -> tuple[str, ...]:
        """Symbols the sleeve trades: ML-universe names for the fallback, else all."""
        if sleeve.kind != "fallback":
            return self.symbols
        from ..ml.universe import UNIVERSE

        universe = {s.ticker for s in UNIVERSE}
        return tuple(s for s in self.symbols if s in universe)

    def book_symbols(self, sleeve: SleeveConfig) -> tuple[str, ...]:
        """Symbols the sleeve has books for: the ones it trades plus its `cash_symbol`."""
        cash = () if sleeve.cash_symbol is None else (sleeve.cash_symbol,)
        return self.sleeve_symbols(sleeve) + cash

    @property
    def cash_symbols(self) -> dict[str, str]:
        """Sleeve name -> `cash_symbol`, for the sleeves that set one."""
        return {s.name: s.cash_symbol for s in self.sleeves if s.cash_symbol is not None}

    @property
    def fallback(self) -> SleeveConfig:
        """The fallback sleeve, which receives the allocator's remainder."""
        return next(s for s in self.sleeves if s.kind == "fallback")


def book_budgets(config: PortfolioConfig) -> dict[BookKey, Decimal]:
    """Dollar budget per `(sleeve, symbol)` book: the sleeve's capital, `fraction x total`.

    Every traded sleeve gets a book for every symbol, because any symbol may be chosen, and
    one for its `cash_symbol` when it sets one (`PortfolioConfig.book_symbols`). Each book
    may hold up to the sleeve's whole capital (a soft cap; the books of a sleeve share it). The sum over books is therefore not the cash the run needs: the broker is
    started with `total_budget` for that, and the runner sizes positions against
    `total_budget`, never against book cash. Cents are rounded down.
    """
    budgets: dict[BookKey, Decimal] = {}
    for sleeve in config.sleeves:
        if not sleeve.traded:
            continue
        per_book = config.total_budget * Decimal(str(sleeve.fraction))
        per_book = per_book.quantize(CENT, ROUND_DOWN)
        if per_book <= 0:
            raise ValueError(f"sleeve {sleeve.name}: book budget rounds to zero")
        for symbol in config.book_symbols(sleeve):
            budgets[(sleeve.name, symbol)] = per_book
    return budgets


def _symbols(data: dict, root: Path) -> tuple[str, ...]:
    """The explicit `symbols` list, a `symbols_file`, or `universe = "ml"` for the ML
    universe's tickers (exactly one of the three)."""
    if sum(key in data for key in ("universe", "symbols", "symbols_file")) != 1:
        raise ValueError(
            'name the symbols with one of symbols = [...], symbols_file = "..." or universe = "ml"'
        )
    if "symbols_file" in data:
        from ..ml.universe import read_symbol_file

        if not isinstance(data["symbols_file"], str):
            raise TypeError("symbols_file must be a path string")
        return read_symbol_file(_resolve(data["symbols_file"], root))
    if "universe" in data:
        if data["universe"] != "ml":
            raise ValueError(f'unknown universe {data["universe"]!r}; use "ml"')
        from ..ml.universe import UNIVERSE

        return tuple(s.ticker for s in UNIVERSE if not s.trade_only)
    symbols = data["symbols"]
    if not isinstance(symbols, list):
        raise TypeError("symbols must be a list of tickers")
    return tuple(str(s).strip().upper() for s in symbols)


def _resolve(value: str, root: Path) -> Path:
    """A config path, relative ones against `root`."""
    path = Path(value)
    return path if path.is_absolute() else root / path


def _override(table: dict) -> WeightOverride | None:
    """The sleeve's `weight_override` and `override_reason` keys: both or neither."""
    name = table["name"]
    has_weight, has_reason = "weight_override" in table, "override_reason" in table
    if not has_weight and not has_reason:
        return None
    if not has_weight:
        raise ValueError(f"sleeve {name}: override_reason without a weight_override")
    if not has_reason:
        raise ValueError(
            f"sleeve {name}: weight_override needs an override_reason saying why the weight "
            "is set by hand"
        )
    try:
        return WeightOverride(table["weight_override"], table["override_reason"])
    except (TypeError, ValueError) as error:
        raise type(error)(f"sleeve {name}: {error}") from None


def _sleeve(table: object, root: Path) -> SleeveConfig:
    if not isinstance(table, dict):
        raise TypeError("each [[sleeves]] entry must be a table")
    if "name" not in table or "kind" not in table:
        raise ValueError("each sleeve needs a name and a kind")
    series = table.get("validation_series")
    if series is not None and not isinstance(series, str):
        raise ValueError(f"sleeve {table['name']}: validation_series must be a path string")
    path = None if series is None else Path(series)
    if path is not None and not path.is_absolute():
        path = root / path
    params = {k: v for k, v in table.items() if k not in SLEEVE_KEYS}
    return SleeveConfig(
        name=table["name"],
        kind=table["kind"],
        params=params,
        validation_series=path,
        shadow_when_unfunded=table.get("shadow_when_unfunded", True),
        override=_override(table),
        cash_symbol=table.get("cash_symbol"),
    )


def load_config(path: Path, *, root: Path | None = None) -> PortfolioConfig:
    """Read and validate a portfolio TOML file; relative paths resolve against `root`
    (default: the repository root). Raises `ValueError` naming the first problem
    (`TypeError` for a value of the wrong type)."""
    root = ROOT if root is None else Path(root)
    try:
        data = tomllib.loads(Path(path).read_text())
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{path}: invalid TOML: {error}") from None
    unknown = set(data) - TOP_LEVEL
    if unknown:
        raise ValueError(f"unknown portfolio settings: {sorted(unknown)}")
    try:
        total_budget = Decimal(str(data["total_budget"]))
    except KeyError:
        raise ValueError("total_budget is required") from None
    except InvalidOperation:
        raise ValueError("total_budget must be a dollar amount") from None
    allocator_table = data.get("allocator", {})
    known = {f.name for f in fields(AllocatorConfig)}
    if not isinstance(allocator_table, dict) or set(allocator_table) - known:
        raise ValueError(f"[allocator] accepts only {sorted(known)}")
    sleeves = data.get("sleeves")
    if not isinstance(sleeves, list) or not sleeves:
        raise ValueError("at least one [[sleeves]] entry is required")
    window = data.get("trade_window", ["09:31", "10:30"])
    if not isinstance(window, list) or len(window) != 2:
        raise ValueError("trade_window must be [start, end]")
    drawdown = data.get("multiday_drawdown", {})
    if not isinstance(drawdown, dict):
        raise TypeError("[multiday_drawdown] must be a table of sleeve = limit")
    return PortfolioConfig(
        total_budget=total_budget,
        k=data.get("k", 2.0),
        sleeves=tuple(_sleeve(table, root) for table in sleeves),
        allocator=AllocatorConfig(**allocator_table),
        refresh_time=data.get("refresh_time", "08:55"),
        trade_window=(window[0], window[1]),
        allocate_weekday=data.get("allocate_weekday", 0),
        multiday_drawdown=dict(drawdown),
        symbols=_symbols(data, root),
        data_root=_data_root(data.get("data_root", DEFAULT_DATA_ROOT), root),
        half_spread_default_bps=data.get("half_spread_default_bps"),
    )


def _data_root(value: object, root: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise TypeError("data_root must be a path string")
    return _resolve(value, root)
