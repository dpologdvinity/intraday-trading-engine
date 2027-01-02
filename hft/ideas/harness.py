"""Evaluate a daily-bar long-only idea on development years with the shared cost model.

`load_bars` assembles aligned daily bars from the first year through the end of the
requested split (so a holdout run keeps its warmup history) and refuses the reserved
test years. `run_idea` buys at the open of every signalled row inside the split's own
years and sells `hold` rows later (the trade model of `hft.ml.rule_tests.drift`), with
the universe half-spread plus 1 bp slippage per side.
Trades are averaged per entry day; the interval is a moving-block bootstrap of those
daily means, so overlapping holds and cross-sectional correlation are not counted as
independent evidence. An idea passes only when the interval's lower end and the mean at
3x costs are both positive. The excess against the cost-free equal-weight benchmark is
reported, not gated. Because many ideas are tried, the Sharpe ratio is deflated by the
number of trials.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..ml.download import SCHEMA
from ..ml.evaluate import TRADING_DAYS, deflated_sharpe
from ..ml.features import _day
from ..ml.fills import TICK
from ..ml.prices import adjustment_factors, traded_price
from ..ml.rule_tests import (
    LEVEL,
    SLIPPAGE_BPS,
    SPLITS,
    block_interval,
    drift,
    in_split,
    summarize,
)
from .signals import REGISTRY, Bars

PRIOR_TRIALS = 124  # variants tried before the ledger, from docs/ml-daytrader-results.md
_LEDGER_ROW = re.compile(r"^\|\s*\d{4}-\d{2}-\d{2}\s*\|")  # a ledger row starts with its date
LEDGER_COLUMNS = (
    "date",
    "idea",
    "signal",
    "params",
    "hold",
    "n",
    "net bp",
    f"{LEVEL:g}% CI bp",
    "positive share",
    "3x net bp",
    "excess bp",
    "Sharpe",
    "DSR",
    "verdict",
)


@dataclass(frozen=True)
class IdeaSpec:
    """One idea: a registered signal with parameters, a holding period and a data split."""

    name: str
    signal: str
    params: dict = field(default_factory=dict)
    hold: int = 1
    split: str = "development"
    symbols: tuple[str, ...] | None = None


@dataclass(frozen=True)
class IdeaResult:
    """Per-idea outcome. Every statistic is on the entry-day cohort basis."""

    spec: IdeaSpec
    n_trades: int
    net_bp: float
    ci_low_bp: float
    ci_high_bp: float
    positive_share: float  # share of entry-day cohorts with a positive net return
    net_bp_3x: float
    excess_bp: float  # net_bp minus the cost-free equal-weight benchmark's mean
    sharpe: float
    deflated_sharpe: float
    trials: int
    passed: bool
    # Entry date -> mean net return of the cohort entered that day (the series every statistic
    # above is computed from). Lets callers align ideas by date (CSCV PBO); not in ledger rows.
    daily_net: dict[str, float] | None = field(default=None, compare=False, repr=False)


def _guard(split: str) -> None:
    """Refuse the reserved test years and unknown split names."""
    if split == "test":
        raise ValueError("test split is reserved")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")


def _through(dates: np.ndarray, split: str) -> np.ndarray:
    """Mask of ISO dates up to and including the last year of `split`."""
    return np.array([int(d[:4]) for d in dates], dtype=int) <= SPLITS[split][1]


def _cut(bars: Bars, split: str) -> Bars:
    """Rows up to the end of the split's years; later prices never leave this function.

    Earlier rows stay: they are warmup history for signals (12-1 momentum needs a year of
    closes before its first entry). Entries are restricted to the split in `run_idea`.
    """
    keep = _through(bars.dates, split)
    return Bars(
        bars.dates[keep],
        bars.opens[keep],
        bars.highs[keep],
        bars.lows[keep],
        bars.closes[keep],
        bars.volumes[keep],
        bars.symbols,
        None if bars.factors is None else bars.factors[keep],
    )


def _year_files(folder: Path, last_year: int) -> list[Path]:
    """`<YEAR>.parquet` files in `folder` for years up to `last_year`, in year order.

    `hft.ml.download` writes one file per calendar year, so later years are skipped by
    name and never opened. Files not named after a year are not part of that layout and
    are ignored.
    """
    files = []
    for path in folder.glob("*.parquet"):
        if len(path.stem) == 4 and path.stem.isdigit() and int(path.stem) <= last_year:
            files.append(path)
    return sorted(files)


def _read_years(root: Path, symbol: str, last_year: int) -> pa.Table:
    """One symbol's daily bars from its year files up to `last_year`, sorted by time."""
    files = _year_files(Path(root) / "1Day" / symbol, last_year)
    if not files:
        return SCHEMA.empty_table()
    return pa.concat_tables([pq.read_table(f, schema=SCHEMA) for f in files]).sort_by("t")


def load_bars(root: Path, symbols: Sequence[str], split: str) -> Bars:
    """Daily bars for `symbols` on their common calendar, from the first year on record
    through the end of the split's years (development: through 2022, holdout: through
    2024). Earlier years are kept as warmup history.

    Raises `ValueError` for the reserved test split before any parquet is read, and
    `FileNotFoundError` when `root` has no `1Day` directory or no rows for the requested
    symbols in those years (a wrong `--root` must not look like an idea with no trades).
    Only year files up to the split's last year are opened. When `<root>/1DayRaw` exists,
    `Bars.factors` holds the per-session adjustment factors from `hft.ml.prices` (raw
    rows are matched to the adjusted calendar by date); otherwise it is None.
    """
    _guard(split)
    folder = Path(root) / "1Day"
    if not folder.is_dir():
        raise FileNotFoundError(f"no 1Day directory under {root}; check --root")
    names = list(symbols)
    last_year = SPLITS[split][1]
    tables = {name: _read_years(root, name, last_year) for name in names}
    days_by_name = {
        name: np.array([_day(t) for t in table.column("t").to_numpy()], dtype="datetime64[D]")
        for name, table in tables.items()
    }
    index = np.array(sorted(set().union(*map(set, days_by_name.values()))), "datetime64[D]")
    index = index[_through(index.astype(str), split)]  # defence: rows dated past the split
    if not len(index):
        raise FileNotFoundError(
            f"no daily bars under {folder} for the {len(names)} requested symbols "
            f"through {last_year}; check --root"
        )
    cube = np.full((5, len(index), len(names)), np.nan)  # o, h, l, c, v by day and symbol
    for col, name in enumerate(names):
        days, table = days_by_name[name], tables[name]
        inside = days <= index[-1]
        rows = np.searchsorted(index, days[inside])
        for k, field_name in enumerate("ohlcv"):
            cube[k, rows, col] = table.column(field_name).to_numpy()[inside]
    o, h, low, c, v = (cube[k].astype(np.float64) for k in range(5))
    factors = None
    if (Path(root) / "1DayRaw").is_dir():
        factors, _ = adjustment_factors(root, names, index.astype(str), c, until_year=last_year)
    return Bars(index.astype(str), o, h, low, c, v, tuple(names), factors)


def factor_fallbacks(root: Path, bars: Bars) -> dict[str, int]:
    """Per symbol, the traded sessions of `bars` whose cost floor has no raw factor.

    A session counts when the symbol has a finite adjusted close there but no usable
    `1DayRaw` close, so its factor is borrowed from an earlier session or is 1.0 (see
    `hft.ml.prices.adjustment_factors`). Without a `1DayRaw` directory every traded
    session counts. Only year files up to the last year in `bars.dates` are opened, so a
    development `Bars` never makes this read a later year. For reports (issue #21).
    """
    dates = np.asarray(bars.dates).astype(str)
    if not len(dates):
        return {name: 0 for name in bars.symbols}
    last_year = int(dates[-1][:4])
    _, fallback = adjustment_factors(root, bars.symbols, dates, bars.closes, until_year=last_year)
    return fallback


def _subset(
    bars: Bars, half_spreads: np.ndarray, names: tuple[str, ...] | None
) -> tuple[Bars, np.ndarray]:
    """Columns of `bars` (and their spreads) for `names`, or everything when None."""
    if names is None:
        return bars, half_spreads
    missing = [n for n in names if n not in bars.symbols]
    if missing:
        raise ValueError(f"symbols not in bars: {missing}")
    cols = [bars.symbols.index(n) for n in names]
    sliced = Bars(
        bars.dates,
        bars.opens[:, cols],
        bars.highs[:, cols],
        bars.lows[:, cols],
        bars.closes[:, cols],
        bars.volumes[:, cols],
        tuple(names),
        None if bars.factors is None else bars.factors[:, cols],
    )
    return sliced, half_spreads[cols]


def per_row_costs(bars: Bars, half_spreads: np.ndarray, multiple: float) -> np.ndarray:
    """Cost of one buy or sell as a fraction, shape (D, S), at each row's open price.

    The symbol's estimated half-spread is raised to half a cent at that row's price
    (`hft.ml.fills.TICK`), because quotes move in whole cents. Slippage is added, then
    the sum is scaled by `multiple`. NaN opens give NaN costs; those rows never trade.

    The bars are downloaded split- and dividend-adjusted, so an adjusted open can sit far
    below the price actually traded (NVDA early in 2016: about $0.78 adjusted against
    about $32 traded) and a half cent would look like 60 bp instead of 1.6 bp. When
    `bars.factors` is set (`load_bars` fills it from `1DayRaw`), the floor uses the
    traded price `traded_price(bars.opens, bars.factors)`. Opens and closes of one
    session share the same factor, so one factor array prices both sides of a trade.
    Without factors the adjusted open stands in, which overstates the cost
    (pessimistic). The minute pipelines (`hft.ml.train`, `hft.ml.rl_env` Track A) price
    minute bars, which are on another adjustment basis than `1Day`, so they use
    `hft.ml.prices.minute_session_factors` instead.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        floor = TICK / 2 / traded_price(bars.opens, bars.factors) * 1e4
    spread = np.maximum(np.asarray(half_spreads, float)[None, :], floor)
    spread = np.where(np.isnan(bars.opens), np.nan, spread)
    return (spread + SLIPPAGE_BPS) * multiple / 1e4


def _daily_means(trades: list[dict], key: str) -> np.ndarray:
    """Mean of `key` over the trades entered on each date, in date order."""
    if not trades:
        return np.empty(0)
    entries = np.array([t["entry"] for t in trades])
    values = np.array([t[key] for t in trades], float)
    _, inverse = np.unique(entries, return_inverse=True)
    return np.bincount(inverse, weights=values) / np.bincount(inverse)


def run_idea(
    spec: IdeaSpec, bars: Bars, *, half_spreads: np.ndarray, trials: int, seed: int = 0
) -> IdeaResult:
    """Backtest `spec` on `bars` and judge it.

    Rows after the spec's split are dropped; earlier rows feed the signal as warmup but
    never enter, so every trade is entered inside the split's own years.

    `half_spreads` are per-symbol estimates in bp, aligned with `bars.symbols`; the
    half-cent floor is applied per row (see `per_row_costs`). Net, excess, interval,
    positive share and Sharpe all use entry-day cohort means.
    `trials` is how many ideas were tried in total and deflates the Sharpe ratio.
    """
    _guard(spec.split)
    half_spreads = np.asarray(half_spreads, float)
    if half_spreads.shape != (len(bars.symbols),):
        raise ValueError("half_spreads must have one entry per bars symbol")
    if spec.signal not in REGISTRY:
        raise ValueError(f"unknown signal {spec.signal!r}")
    bars, half_spreads = _subset(_cut(bars, spec.split), half_spreads, spec.symbols)
    signal = REGISTRY[spec.signal](bars, spec.params)
    # Earlier rows are warmup only: entries happen inside the split's own years.
    signal = signal & in_split(bars.dates, spec.split)[:, None]
    trades = drift(
        bars.dates, bars.opens, signal, per_row_costs(bars, half_spreads, 1.0), spec.hold
    )
    trades_3x = drift(
        bars.dates, bars.opens, signal, per_row_costs(bars, half_spreads, 3.0), spec.hold
    )

    # Every statistic below is on one basis: the mean over the trades entered each day.
    net = _daily_means(trades, "net")
    entry_dates = sorted({str(t["entry"]) for t in trades})
    excess = _daily_means(trades, "excess")
    net_3x = _daily_means(trades_3x, "net")
    # Holds overlap, so neighbouring entry days are correlated: block over a full hold.
    interval = block_interval(net, np.random.default_rng(seed), block=max(3, spec.hold))
    stats = summarize("net return per entry day", net, interval)
    low, high = stats[f"ci{LEVEL}_bp"]
    sharpe = 0.0
    if len(net) > 1 and net.std(ddof=1) > 0:
        # Cohort returns span `hold` sessions, so annualize by sessions per hold.
        sharpe = float(net.mean() / net.std(ddof=1) * np.sqrt(TRADING_DAYS / spec.hold))
    nan = float("nan")
    net_bp_3x = float(net_3x.mean() * 1e4) if len(net_3x) else nan
    return IdeaResult(
        spec=spec,
        n_trades=len(trades),
        net_bp=stats["mean_bp"],
        ci_low_bp=float(low),
        ci_high_bp=float(high),
        positive_share=stats["positive_share"],
        net_bp_3x=net_bp_3x,
        excess_bp=float(excess.mean() * 1e4) if len(excess) else nan,
        sharpe=sharpe,
        deflated_sharpe=deflated_sharpe(sharpe, trials, len(net)),
        trials=trials,
        passed=bool(low > 0 and net_bp_3x > 0),
        daily_net=dict(zip(entry_dates, net.tolist(), strict=True)),
    )


def ledger_trials(path: Path) -> int:
    """Prior trials plus the table body rows already in the ledger (0 rows if no file).

    This is the trial count for deflated Sharpe ratios: every idea ever tried counts.
    """
    if not path.exists():
        return PRIOR_TRIALS
    rows = sum(1 for line in path.read_text().splitlines() if _LEDGER_ROW.match(line))
    return PRIOR_TRIALS + rows


def ledger_header() -> str:
    """The ledger's markdown table header and separator lines, newline-terminated."""
    return (
        "| " + " | ".join(LEDGER_COLUMNS) + " |\n"
        "| " + " | ".join("---" for _ in LEDGER_COLUMNS) + " |\n"
    )


SLEEVE_NOTE = (
    "Sleeve rows (`signal = sleeve`) carry their own units in each cell (bp/trade, bp/day, "
    "%/yr) and use the sleeve pass rule (mean daily difference to holding > 0, every "
    "validation year positive at 3x costs, DSR > 0.5), not the rule above."
)

COST_BASIS_NOTE = (
    "Rows written before the traded-price cost floor (issue #21, corrected-cost re-run of "
    "2026-12-21) priced the per-share cost on split- and dividend-adjusted prices, which "
    "overstates it for names that later split; later rows price it on the traded "
    "(unadjusted) price."
)


def ledger_preamble() -> str:
    """The note a fresh ledger starts with, newline-terminated, before the table header."""
    return SLEEVE_NOTE + " " + COST_BASIS_NOTE + "\n\n"


def append_ledger_row(path: Path, row: str) -> None:
    """Append one table row to the ledger at `path`, newline-terminated.

    A missing or blank file is written fresh: the sleeve-rows note (`ledger_preamble`), the
    table header (`ledger_header`) and the row. A file with content is opened in append
    mode and only the row is written (after a newline when the file does not end in one),
    so the existing text is never rewritten and a crash cannot truncate it.
    """
    text = path.read_text() if path.exists() else ""
    if not text.strip():
        path.write_text(ledger_preamble() + ledger_header() + row + "\n")
        return
    with path.open("a") as ledger:
        ledger.write(("" if text.endswith("\n") else "\n") + row + "\n")


def _cell(text: object) -> str:
    """Markdown-safe table cell: no pipes, no line breaks."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def param_value(value: object) -> str:
    """Text of one parameter value in the ledger's `params` cell.

    A nested dict (a regime row's `inner_params`) is compact JSON with sorted keys, so the
    cell round-trips through `hft.ideas.proposer.parse_ledger`; anything else is `str`.
    """
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def params_cell(params: dict) -> str:
    """The ledger's `params` cell: `key=value` pairs sorted by key and joined by ", ", or "-"."""
    return ", ".join(f"{k}={param_value(v)}" for k, v in sorted(params.items())) or "-"


def result_row(result: IdeaResult, date: str) -> str:
    """One markdown table row for a results ledger, columns as in `LEDGER_COLUMNS`.

    "net bp" is the mean `hold`-session return of the names entered each day, after
    costs, averaged over entry days; the interval is the two-sided `LEVEL` (98.75%)
    moving-block bootstrap interval of that mean; "3x net bp" repeats it at triple costs;
    "excess bp" is net minus the cost-free equal-weight benchmark over the same holds.
    """
    spec = result.spec
    params = params_cell(spec.params)
    cells = [
        date,
        spec.name,
        spec.signal,
        params,
        spec.hold,
        result.n_trades,
        f"{result.net_bp:+.1f}",
        f"{result.ci_low_bp:+.1f} to {result.ci_high_bp:+.1f}",
        f"{result.positive_share:.2f}",
        f"{result.net_bp_3x:+.1f}",
        f"{result.excess_bp:+.1f}",
        f"{result.sharpe:.2f}",
        f"{result.deflated_sharpe:.2f} ({result.trials} trials)",
        "pass" if result.passed else "fail",
    ]
    return "| " + " | ".join(_cell(c) for c in cells) + " |"
