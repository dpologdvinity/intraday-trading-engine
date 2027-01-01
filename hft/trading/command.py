"""`hft trade`: paper-trade chosen stocks every trading day until stopped."""

import asyncio
import hashlib
import json
import re
import signal
import time
from collections import deque
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from ..account import Costs
from ..strategies import STRATEGY_VERSION, parse_strategy
from .budget import budget_gateway, budget_risk_config
from .stream import MAX_SYMBOLS

SCHEDULED_SYMBOLS = 100  # REST batch size; also the cap of non-portfolio scheduled runs
# Portfolio runs poll REST in batches of 100 (`overnight.batched`) and check assets one
# symbol at a time, so their hard cap is higher. They never open the quote stream.
PORTFOLIO_MAX_SYMBOLS = 600

SYMBOL = re.compile(r"[A-Z][A-Z0-9.-]{0,14}")
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
LIVE_REFUSAL = "real money unlocks after research qualification and 30-session paper graduation"
ROOT = Path(__file__).resolve().parents[2]


def parse_symbols(items, limit=MAX_SYMBOLS) -> dict[str, Decimal]:
    budgets = {}
    for item in items or ():
        symbol, sep, amount = item.partition("=")
        symbol = symbol.strip().upper()
        if not sep or not SYMBOL.fullmatch(symbol):
            raise ValueError(f"expected SYMBOL=DOLLARS, got {item!r}")
        try:
            budget = Decimal(amount)
        except InvalidOperation:
            raise ValueError(f"invalid budget in {item!r}") from None
        if not budget.is_finite() or budget <= 0:
            raise ValueError(f"budget for {symbol} must be a positive dollar amount")
        if symbol in budgets:
            raise ValueError(f"{symbol} is listed twice")
        budgets[symbol] = budget
    if not 1 <= len(budgets) <= limit:
        raise ValueError(f"choose 1-{limit} stocks with --symbols SYMBOL=DOLLARS")
    return budgets


def run_paths(name, root=ROOT):
    if not RUN_NAME.fullmatch(name):
        raise ValueError("run name may use letters, digits, '.', '_' and '-' (max 64)")
    return root / ".state" / "trade" / name, root / "logs" / "trade" / name


def default_name(budgets, strategy):
    return "-".join(budgets)[:40] + "-" + strategy.name.replace(":", "")


def _budget_key(key) -> str:
    """A budget key as text: the symbol, or `sleeve/symbol` for a sleeve book."""
    return "/".join(key) if isinstance(key, tuple) else key


def run_identity(
    budgets, strategy, *, daily_loss, max_drawdown, max_spread_bps, engine, engine_version, feed
):
    """Hash of everything that must not change within one run (state refuses a new one).

    For `portfolio:<toml>` the config file's bytes are hashed, not what it points to: the
    membership of `universe = "ml"` and the validation series' contents are outside the
    identity (the evidence is meant to change from week to week).
    """
    bundle = None
    if strategy.name == "portfolio":
        bundle = hashlib.sha256(Path(strategy.bundle).read_bytes()).hexdigest()
    elif strategy.name == "news-picks":
        folder = Path(strategy.bundle)
        weights = sorted(p for p in folder.iterdir() if p.name.startswith("daily"))
        digest = hashlib.sha256((folder / "config.json").read_bytes())
        for path in weights:
            digest.update(path.read_bytes())
        bundle = digest.hexdigest()
    elif strategy.bundle is not None:
        bundle = hashlib.sha256((Path(strategy.bundle) / "model.onnx").read_bytes()).hexdigest()
    value = {
        "budgets": {_budget_key(s): str(b) for s, b in budgets.items()},
        "strategy": [strategy.name, strategy.version, bundle],
        "engine": [engine, engine_version],
        "risk": asdict(budget_risk_config(daily_loss, max_drawdown)),
        "max_entry_spread_bps": str(max_spread_bps),
        "costs": asdict(Costs()),
        "latency_ms": 75,
        "bar_seconds": 5,
        "feed": feed,
    }
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def handle_trade(args):
    if args.status:
        from .status import format_status

        return format_status(ROOT, args.name)
    if args.replay:
        return handle_replay(args)
    if args.live or not args.paper:
        raise ValueError(LIVE_REFUSAL)
    strategy = parse_strategy(args.strategy)
    portfolio = None
    if strategy.name == "portfolio":
        budgets, portfolio = _portfolio_budgets(args, strategy)
    else:
        if getattr(args, "shadow_only", False):
            raise ValueError("--shadow-only runs a portfolio:<config.toml> strategy only")
        # Scheduled strategies poll prices over REST, so the stream's symbol limit does not
        # apply.
        budgets = parse_symbols(
            args.symbols, SCHEDULED_SYMBOLS if strategy.is_scheduled else MAX_SYMBOLS
        )
    if strategy.version != STRATEGY_VERSION:
        raise ValueError("unsupported strategy version")
    if strategy.bundle is not None and not strategy.is_scheduled:
        from ..policy import OnnxPolicy

        if len(budgets) != 1:
            raise ValueError("a trained model trades exactly one stock")
        if OnnxPolicy(strategy.bundle).metadata["symbol"] != next(iter(budgets)):
            raise ValueError("the model was trained for a different stock")
    if portfolio is not None:
        shadow = getattr(args, "shadow_only", False)
        name = args.name or ("portfolio-shadow" if shadow else "portfolio")
    else:
        name = args.name or default_name(budgets, strategy)
    state_dir, log_dir = run_paths(name)

    from ..broker import AlpacaClient
    from ..calendar import calendar_from_records
    from ..cli import _read_credentials
    from ..market_engine import make_market_engine
    from ..runtime import fetch_calendar
    from .broker import PortfolioBroker
    from .runner import TradeConfig, TradeRunner

    _read_credentials()
    if strategy.is_scheduled:
        engine, engine_version = "schedule", STRATEGY_VERSION
    else:
        probe = make_market_engine(next(iter(budgets)), implementation=args.engine)
        engine, engine_version = probe.implementation, probe.version
    identity = run_identity(
        budgets,
        strategy,
        daily_loss=args.daily_loss,
        max_drawdown=args.max_drawdown,
        max_spread_bps=args.max_spread_bps,
        engine=engine,
        engine_version=engine_version,
        feed="iex",
    )
    client = AlpacaClient("broker-paper")
    if getattr(args, "check_assets", False):
        return check_portfolio_assets(client, portfolio)

    def calendar():
        return calendar_from_records(fetch_calendar(client))

    if strategy.is_scheduled:
        return _run_overnight(
            args, name, budgets, strategy, identity, client, calendar, portfolio=portfolio
        )
    budgets = _symbol_budgets(budgets)  # only scheduled strategies have sleeve books
    config = TradeConfig(
        name,
        tuple(budgets),
        budgets,
        strategy,
        log_dir=log_dir,
        run_dir=state_dir,
        daily_loss=args.daily_loss,
        max_drawdown=args.max_drawdown,
        engine=args.engine,
        frames=args.frames,
    )
    broker = PortfolioBroker(
        client,
        budgets,
        Costs(),
        lambda s: budget_gateway(
            budgets[s], args.daily_loss, args.max_drawdown, args.max_spread_bps
        ),
        run_dir=state_dir,
        identity=identity,
        clock=time.time_ns,
    )
    try:
        runner = TradeRunner(config, broker, calendar(), calendar_source=calendar)
        print(f"paper trading {', '.join(budgets)} as run '{name}'; Ctrl-C to stop", flush=True)
        return asyncio.run(_run_until_signal(runner))
    finally:
        broker.close()


def _symbol_budgets(budgets) -> dict[str, Decimal]:
    """The budgets of a bar-strategy run, keyed by symbol (never `(sleeve, symbol)`)."""
    if not all(isinstance(key, str) for key in budgets):
        raise ValueError("a bar strategy trades symbols, not sleeve books")
    return {key: budget for key, budget in budgets.items() if isinstance(key, str)}


def check_portfolio_assets(client, portfolio) -> str:
    """`--check-assets`: read-only check of a portfolio's symbols before a run.

    The symbols are the config's plus every sleeve's `cash_symbol` (the Treasury bill ETF
    that holds idle fallback capital), which must be fractionable like the rest. Raises
    `ValueError` naming every offender (the CLI prints it and exits 1); returns a one-line
    confirmation when all symbols can be traded.
    """
    from .broker import check_assets

    if portfolio is None:
        raise ValueError("--check-assets checks a portfolio:<config.toml> strategy only")
    symbols = tuple(dict.fromkeys((*portfolio.symbols, *portfolio.cash_symbols.values())))
    check_assets(client, symbols)
    return f"all {len(symbols)} symbols are active, tradable, fractionable stocks"


def _portfolio_budgets(args, strategy):
    """Book budgets keyed `(sleeve, symbol)` and the config of a `portfolio:<toml>` run."""
    from .portfolio_config import book_budgets, load_config

    if args.symbols:
        raise ValueError("a portfolio run takes its symbols from the config, not --symbols")
    portfolio = load_config(strategy.bundle, root=ROOT)
    budgets = book_budgets(portfolio)
    if not budgets:
        raise ValueError("the portfolio config has no traded sleeve")
    # The limit counts distinct symbols: several sleeves may hold the same stock.
    if len({symbol for _, symbol in budgets}) > PORTFOLIO_MAX_SYMBOLS:
        raise ValueError(f"a portfolio trades at most {PORTFOLIO_MAX_SYMBOLS} distinct symbols")
    return budgets, portfolio


def _saved_run_kinds(state_dir: Path, log_dir: Path) -> set[bool]:
    """Whether the run directory's saved states and journals belong to shadow runs.

    A shadow state is saved with `mode` "shadow" (`ShadowBroker.save`), a real one with the
    broker mode; a journal's first row is its `start` row, whose metadata records
    `shadow_only`. Unreadable files are skipped: they say nothing about the run's kind.
    """
    kinds: set[bool] = set()
    for path in sorted(Path(state_dir).glob("*.json")):
        try:
            state = json.loads(path.read_text())["state"]
            kinds.add(state["mode"] == "shadow")
        except (OSError, ValueError, KeyError, TypeError):
            continue
    from .status import journal_paths

    log_dir = Path(log_dir)
    folders = [log_dir, *sorted(p for p in log_dir.rglob("*") if p.is_dir())]
    # Journals only (`JOURNAL_NAME`): a stray backup or export cannot decide the run kind.
    paths = [path for folder in folders if folder.is_dir() for path in journal_paths(folder)]
    for path in paths:
        try:
            with open(path) as f:
                first = json.loads(f.readline())
        except (OSError, ValueError):
            continue
        if isinstance(first, dict) and first.get("event") == "start":
            kinds.add(bool((first.get("metadata") or {}).get("shadow_only", False)))
    return kinds


def check_run_kind(state_dir: Path, log_dir: Path, *, shadow_only: bool) -> None:
    """Refuse to mix a shadow-only run and a real run under one run name.

    They would share journals and state: shadow rows would read as paper evidence of a
    traded run, or a real run would restore a shadow run's decisions as if it held them.
    """
    kinds = _saved_run_kinds(state_dir, log_dir)
    if shadow_only and False in kinds:
        raise ValueError(
            "this run name holds a real (non-shadow) run; choose another --name for --shadow-only"
        )
    if not shadow_only and True in kinds:
        raise ValueError(
            "this run name holds a shadow-only run; choose another --name for a real start"
        )


def _run_overnight(args, name, budgets, strategy, identity, client, calendar, portfolio=None):
    from .broker import PortfolioBroker
    from .overnight import OvernightBook, OvernightConfig, OvernightRunner

    state_dir, log_dir = run_paths(name)
    shadow_only = portfolio is not None and getattr(args, "shadow_only", False)
    if portfolio is not None:
        check_run_kind(state_dir, log_dir, shadow_only=shadow_only)
    if shadow_only:
        from .portfolio_runner import ShadowBroker

        # No account lock, no reconciliation, no orders: the broker clock and quotes only.
        broker = ShadowBroker(
            client, budgets, Costs(), run_dir=state_dir, identity=identity, clock=time.time_ns
        )
    else:
        broker = PortfolioBroker(
            client,
            budgets,
            Costs(),
            lambda s: budget_gateway(budgets[s], args.daily_loss, args.max_drawdown),
            run_dir=state_dir,
            identity=identity,
            clock=time.time_ns,
            book_class=OvernightBook,
            # A portfolio's books overlap (each may hold its sleeve's capital): the account
            # needs only the total budget in free cash.
            total_budget=None if portfolio is None else portfolio.total_budget,
        )
    symbols = portfolio.symbols if portfolio is not None else tuple(budgets)
    try:
        config = OvernightConfig(
            name,
            symbols,
            budgets,
            strategy,
            log_dir=log_dir,
            run_dir=state_dir,
            daily_loss=args.daily_loss,
            max_drawdown=args.max_drawdown,
        )
        if strategy.name == "portfolio":
            from .portfolio_runner import PortfolioRunner

            if portfolio is None:
                raise ValueError("a portfolio strategy needs its loaded config")

            runner = PortfolioRunner(
                config,
                broker,
                calendar(),
                portfolio=portfolio,
                data_root=portfolio.data_root,
                log_dir=log_dir,
                calendar_source=calendar,
                shadow_only=shadow_only,
            )
            sleeves = ", ".join(s.name for s in portfolio.sleeves)
            print(
                f"portfolio paper trading as run '{name}': sleeves {sleeves} on "
                f"{len(symbols)} symbols, ${portfolio.total_budget} sized by the allocator"
                + ("; SHADOW ONLY: no orders are sent" if shadow_only else "")
                + "; Ctrl-C cancels orders",
                flush=True,
            )
        elif strategy.name == "news-picks":
            from ..ml.live import NewsPicker
            from .news_picks import NewsPicksRunner

            picker = NewsPicker(strategy.bundle, ROOT / "data" / "ml")
            runner = NewsPicksRunner(
                config, broker, calendar(), calendar_source=calendar, picker=picker
            )
            print(
                f"news-picks paper trading as run '{name}': picks at the open from "
                f"{strategy.bundle}, sells five minutes before the close; Ctrl-C cancels orders",
                flush=True,
            )
        elif strategy.name == "momentum":
            from .momentum import MomentumRunner

            runner = MomentumRunner(
                config, broker, calendar(), calendar_source=calendar, data_root=ROOT / "data" / "ml"
            )
            print(
                f"momentum paper trading as run '{name}': holds the top 10 of {len(budgets)} "
                "stocks by 12-1 momentum, rebalanced monthly; Ctrl-C cancels orders",
                flush=True,
            )
        else:
            runner = OvernightRunner(config, broker, calendar(), calendar_source=calendar)
            print(
                f"overnight paper trading {', '.join(budgets)} as run '{name}': buys near the "
                "close, sells at the next open; Ctrl-C cancels open orders and keeps positions",
                flush=True,
            )
        return asyncio.run(_run_until_signal(runner))
    finally:
        broker.close()


async def _run_until_signal(runner):
    """Run `runner` until it ends or SIGINT/SIGTERM arrives; returns its summary.

    The handlers are plain `signal.signal` handlers, not `loop.add_signal_handler`
    callbacks: those run only when the event loop regains control, and a runner's tick
    is synchronous (a 495-name bar refresh, a lock wait, slow DNS lookups), so on
    2026-12-31 a SIGTERM went unanswered for minutes. A plain handler runs in the main
    thread between bytecodes, sets the runner's stop flag (`request_stop`, which
    synchronous steps check) and schedules the task's cancellation for the next await.
    The previous handlers are restored afterwards.
    """
    task = asyncio.create_task(runner.run())
    loop = asyncio.get_running_loop()
    request_stop = getattr(runner, "request_stop", None)
    signalled = []

    def stop(signum, frame):
        signalled.append(signum)
        if request_stop is not None:
            request_stop()
        loop.call_soon_threadsafe(task.cancel)

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        summary = await task
    except asyncio.CancelledError:
        return {"stopped": True, **runner.summary()}
    else:  # the run saw the stop flag and ended before the cancellation landed
        return {"stopped": True, **summary} if signalled else summary
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def tail_rows(path, limit=200):
    """Last journal rows without reading a whole (possibly large) file."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 256 * 1024))
        lines = f.read().splitlines()[-limit:]
    rows = deque()
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # first line may be a partial row
    return list(rows)


def handle_replay(args):
    """`hft trade --replay DAY`: what the bot would have done on a past session."""
    from datetime import date

    from .replay import ensure_session, format_replay, replay_stock

    if args.live:
        raise ValueError(LIVE_REFUSAL)
    day = date.fromisoformat(args.replay).isoformat()
    budgets = parse_symbols(args.symbols)
    strategy = parse_strategy(args.strategy)
    if strategy.is_scheduled:
        raise ValueError(
            "replay runs bar strategies; overnight-drift is evaluated by scripts/multiday_rules.py"
        )
    name = args.name or f"replay-{day}-" + default_name(budgets, strategy)
    _, log_dir = run_paths(name)
    rows = []
    for symbol, budget in budgets.items():
        manifest = ensure_session(symbol, day, download=_read_only_download)
        print(f"replaying {symbol} {day} ...", flush=True)
        risk = budget_gateway(budget, args.daily_loss, args.max_drawdown, args.max_spread_bps)
        rows.append(
            replay_stock(manifest, budget, strategy, log_dir, engine=args.engine, risk=risk)
        )
    return format_replay(rows)


def _read_only_download(symbol, start, end, cache_dir):
    from ..cli import _read_credentials
    from ..history import download_sessions

    _read_credentials()
    print(f"downloading {symbol} {start} (read-only IEX history; first time only) ...", flush=True)
    return download_sessions(symbol, start, end, cache_dir)
