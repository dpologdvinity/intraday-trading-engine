"""The sleeve search grid: train every variant, record each in the ledger, summarise.

`GRID` is 36 `SleeveSpec`s: horizon {intraday, overnight} x margin multiple {1.0, 1.5,
2.0} x names per day {all, 5, 10} x LightGBM params {default, smaller leaves}. `run_grid`
loads development bars and the daily feature frame once, trains each spec with
`hft.ml.sleeve_train.run_sleeve`, and writes under `out`:

    runs.jsonl    one JSON line per spec, appended as it finishes: the `run_sleeve`
                  summary without its per-fold dicts, plus a `spec` object (name,
                  horizon, margin_multiple, top, params, seed). Reruns append more lines.
    summary.json  `trials`, `pbo`, `best`, `frozen`, `frozen_blocked_by_pbo`,
                  `weights`, `threads`, `rounds`, `factor_fallbacks`
                  (see `run_grid`). Task 7 reruns the frozen variants with the same
                  `threads` and `rounds` because LightGBM weight hashes depend on them.
    <variant>/    the per-variant artifacts of `run_sleeve`.

Each spec also appends one row to the idea ledger (`hft.ideas.harness.LEDGER_COLUMNS`).
Every spec in one grid run counts as a trial for the deflated Sharpe, on top of the
ledger's earlier rows and the 124 variants tried before it (`ledger_trials`).

Development data only: bars and features are read with a year cap of 2022 (`load_bars`
and `daily_frame(until_year=2022)`), so holdout and test year files are never opened.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from hft.ideas.harness import append_ledger_row, factor_fallbacks, ledger_trials, load_bars
from hft.ml.features import DailyFrame, daily_frame
from hft.ml.labels import SleeveHorizon
from hft.ml.rl_train import pbo
from hft.ml.rule_tests import SPLITS
from hft.ml.sleeve_train import SleeveSpec, run_sleeve
from hft.ml.universe import UNIVERSE

LEDGER = Path("docs/research/idea-ledger.md")
PBO_BLOCKS = 16
PBO_LIMIT = 0.5  # a freeze needs a grid PBO below this (pre-registered freeze rule)
FROZEN_COUNT = 3  # top variants (by mean daily difference) that also passed
SMALL_LEAVES = {"num_leaves": 15, "min_data_in_leaf": 400}
PARAM_SETS: tuple[tuple[str, dict | None], ...] = (
    ("default", None),
    ("nl15-md400", SMALL_LEAVES),
)
MARGINS = (1.0, 1.5, 2.0)
TOPS: tuple[int | None, ...] = (None, 5, 10)


def spec_name(horizon: SleeveHorizon, margin: float, top: int | None, tag: str) -> str:
    """`<horizon>-m<margin>-top<top|all>-<params tag>`, e.g. `overnight-m1.5-top5-default`."""
    return f"{horizon.value}-m{margin:g}-top{'all' if top is None else top}-{tag}"


def build_grid() -> list[SleeveSpec]:
    """All 36 specs, horizon outermost then margin, top, params (so `--limit N` is a prefix)."""
    return [
        SleeveSpec(
            spec_name(horizon, margin, top, tag),
            horizon,
            margin_multiple=margin,
            top=top,
            params=dict(params) if params else None,
        )
        for horizon in (SleeveHorizon.INTRADAY, SleeveHorizon.OVERNIGHT)
        for margin in MARGINS
        for top in TOPS
        for tag, params in PARAM_SETS
    ]


GRID: list[SleeveSpec] = build_grid()


def universe_symbols() -> list[str]:
    """Tickers of the research universe that have enough history to evaluate."""
    return [s.ticker for s in UNIVERSE if not s.trade_only]


def universe_half_spreads(symbols: Sequence[str], default_bps: float | None = None) -> np.ndarray:
    """Estimated half-spread in bp for each of `symbols`, in order.

    A symbol outside the universe gets `default_bps` when given; otherwise it is a
    `KeyError`, so a typo can never silently pick a cost.
    """
    spreads = {s.ticker: s.half_spread_bps for s in UNIVERSE}
    if default_bps is None:
        return np.array([spreads[name] for name in symbols], float)
    return np.array([spreads.get(name, default_bps) for name in symbols], float)


def load_development(
    root: Path,
    symbols: Sequence[str],
    split: str = "development",
    *,
    default_bps: float | None = None,
):
    """Bars, the matching feature frame and the half-spreads for `split`, aligned.

    `default_bps` is passed to `universe_half_spreads` for names outside the research
    universe (the broad universe uses 5 bp); None keeps unknown names a `KeyError`.

    Returns `(bars, frame, half_spreads)`. Both readers open only year files through the
    split's last year (development: 2022; holdout: 2024, with earlier years as warmup
    history), so test-year files are never opened. The frame is cut to the bars' calendar
    (it also includes SPY/QQQ-only days).
    """
    bars = load_bars(root, symbols, split)
    frame = daily_frame(root, list(bars.symbols), until_year=SPLITS[split][1])
    keep = np.isin(frame.dates, np.asarray(bars.dates).astype("datetime64[D]"))
    frame = DailyFrame(
        frame.dates[keep], frame.symbols, frame.x[keep], frame.label[keep], frame.valid[keep]
    )
    if default_bps is None:
        return bars, frame, universe_half_spreads(bars.symbols)
    return bars, frame, universe_half_spreads(bars.symbols, default_bps)


def _spec_fields(spec: SleeveSpec) -> dict:
    out = asdict(spec)
    out["horizon"] = SleeveHorizon(spec.horizon).value
    return out


def _params_tag(spec: SleeveSpec) -> str:
    for tag, params in PARAM_SETS:
        if (params or None) == (spec.params or None):
            return tag
    return json.dumps(spec.params, sort_keys=True, separators=(",", ":"))


def ledger_row(spec: SleeveSpec, summary: dict, trials: int, day: date) -> str:
    """One idea-ledger row (`LEDGER_COLUMNS` order) for a finished sleeve variant.

    Every unit is written into its cell, because these rows share columns with
    `hft.ideas.harness.result_row` rows that mean other things: `net bp` is the
    per-trade net return after costs ("bp/trade"), the fold means of `per_trade` weighted
    by each fold's trades; the CI cell is the mean of the folds' 95% bootstrap bounds on
    the daily difference to holding ("95%/day", the column heading's 98.75% belongs to
    harness rows); `positive share` is the trade-weighted hit rate; `3x net bp` is the
    mean over folds of the validation-year total return at triple costs ("%/yr");
    `excess bp` is the mean daily difference to holding ("bp/day"); `Sharpe` is the mean
    fold Sharpe; the verdict is the sleeve rule (mean daily difference > 0, every fold
    positive at 3x, DSR > 0.5). Hold is 1 session; the split is development.
    """
    folds = list(summary["folds"].values())
    weights = np.array([f["trades"] for f in folds], float)
    total = weights.sum()

    def weighted(key: str) -> float:
        values = np.array([f[key] for f in folds], float)
        return float((values * weights).sum() / total) if total else 0.0

    low = float(np.mean([f["daily_difference_ci95"][0] for f in folds])) * 1e4
    high = float(np.mean([f["daily_difference_ci95"][1] for f in folds])) * 1e4
    at_3x = float(np.mean([f["at_3x"]["total"] for f in folds])) * 100.0
    top = "all" if spec.top is None else spec.top
    params = (
        f"horizon={SleeveHorizon(spec.horizon).value}, margin={spec.margin_multiple:g}, "
        f"top={top}, params={_params_tag(spec)}"
    )
    cells = [
        day.isoformat(),
        f"sleeve {summary['variant']} {spec.name}",
        "sleeve",
        params,
        1,
        summary["trades"],
        f"{weighted('per_trade') * 1e4:+.1f} bp/trade",
        f"95%/day: {low:+.1f} .. {high:+.1f} bp",
        f"{weighted('hit_rate'):.2f}",
        f"{at_3x:+.1f}%/yr",
        f"{summary['mean_daily_difference'] * 1e4:+.1f} bp/day",
        f"{summary['mean_sharpe']:.2f}",
        f"{summary['deflated_sharpe']:.2f} ({trials} trials)",
        "pass (sleeve rule)" if summary["passed"] else "fail (sleeve rule)",
    ]
    return "| " + " | ".join(str(c) for c in cells) + " |"


def oos_matrix(out: Path, variants: Sequence[str]) -> np.ndarray:
    """(days, variants) matrix of out-of-sample daily returns, aligned by date.

    Reads each variant's `oos-daily.npy` and `oos-dates.npy`; a date a variant lacks is 0.0.
    """
    dates = [np.load(out / v / "oos-dates.npy") for v in variants]
    returns = [np.load(out / v / "oos-daily.npy") for v in variants]
    calendar = np.unique(np.concatenate(dates))
    matrix = np.zeros((len(calendar), len(variants)))
    for column, (day, value) in enumerate(zip(dates, returns, strict=True)):
        matrix[np.searchsorted(calendar, day), column] = value
    return matrix


def run_grid(
    specs: Sequence[SleeveSpec],
    root: Path,
    out: Path,
    *,
    threads: int = 4,
    log: Callable[[str], object] = print,
    ledger: Path = LEDGER,
    symbols: Sequence[str] | None = None,
    rounds: int = 2000,
) -> dict:
    """Train every spec, append `runs.jsonl` lines and ledger rows, write `summary.json`.

    Bars and features are loaded once. Every spec is scored with
    `trials = ledger_trials(ledger) + len(specs)`, counted before any row is appended.
    Returns the `summary.json` dict: `trials`; `pbo` (CSCV over the specs' out-of-sample
    daily returns, 16 blocks, None with fewer than two specs or fewer days than blocks);
    `best` (variant with the highest `mean_daily_difference`); `frozen` (up to three
    variants, highest `mean_daily_difference` among those that `passed`; empty when the
    grid PBO is 0.5 or higher or could not be estimated, as the pre-registration requires);
    `frozen_blocked_by_pbo` (True in that case, whatever passed);
    `weights` (per frozen variant, the weight-file sha256 dict from its summary);
    `threads`; `rounds`; `factor_fallbacks` (per symbol, the traded sessions of the loaded
    bars whose cost floor had no `1DayRaw` factor, `hft.ideas.harness.factor_fallbacks`;
    their total is also the last line logged, so every run states its cost basis).
    """
    if not specs:
        raise ValueError("run_grid needs at least one spec")
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bars, frame, half_spreads = load_development(root, symbols or universe_symbols())
    trials = ledger_trials(ledger) + len(specs)
    summaries: list[dict] = []
    for index, spec in enumerate(specs, start=1):
        summary = run_sleeve(
            spec, bars, frame, half_spreads, out=out, threads=threads, trials=trials, rounds=rounds
        )
        summaries.append(summary)
        record = {k: v for k, v in summary.items() if k != "folds"}
        record["spec"] = _spec_fields(spec)
        with (out / "runs.jsonl").open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        append_ledger_row(ledger, ledger_row(spec, summary, trials, datetime.now(UTC).date()))
        log(
            f"[{index}/{len(specs)}] {spec.name} {summary['variant']}: "
            f"daily difference {summary['mean_daily_difference'] * 1e4:+.2f} bp, "
            f"{summary['trades']} trades, DSR {summary['deflated_sharpe']:.2f}, "
            f"{'PASS' if summary['passed'] else 'fail'}"
        )

    variants = [s["variant"] for s in summaries]
    overfit = None
    if len(variants) >= 2:
        matrix = oos_matrix(out, variants)
        if len(matrix) >= PBO_BLOCKS:
            overfit = float(pbo(matrix, blocks=PBO_BLOCKS))
    ranked = sorted(summaries, key=lambda s: s["mean_daily_difference"], reverse=True)
    # Registered freeze rule: no PBO estimate, or one at 0.5 or above, freezes nothing.
    blocked = overfit is None or overfit >= PBO_LIMIT
    frozen = [] if blocked else [s for s in ranked if s["passed"]][:FROZEN_COUNT]
    result = {
        "trials": trials,
        "pbo": overfit,
        "best": ranked[0]["variant"],
        "frozen": [s["variant"] for s in frozen],
        "frozen_blocked_by_pbo": blocked,
        "weights": {s["variant"]: s["weights"] for s in frozen},
        "threads": threads,
        "rounds": rounds,
        "factor_fallbacks": factor_fallbacks(root, bars),
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    log(f"best {result['best']}; frozen {result['frozen'] or 'none'}; pbo {overfit}")
    missing = {name: count for name, count in result["factor_fallbacks"].items() if count}
    listed = ", ".join(f"{name} {count}" for name, count in sorted(missing.items())) or "none"
    log(
        f"factor fallbacks: {sum(missing.values())} traded symbol-sessions use a borrowed or "
        f"default cost factor ({listed})"
    )
    return result
