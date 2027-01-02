"""Series statistics shared by the sleeve scorers (combination, tranche).

All inputs are daily return series (decimal, open-to-open) aligned on one date axis.
Intervals are two-sided moving-block bootstrap intervals in return units per day.
`score_series(..., dsr="full")` adds the full deflated Sharpe (skewness and kurtosis
terms, `hft.ml.evaluate.deflated_sharpe_full`) for families pre-registered from
2027-01-03 (evaluation conventions v2); the default output is unchanged.
"""

import hashlib
import json

import numpy as np

from hft.ml.evaluate import deflated_sharpe, deflated_sharpe_full, return_moments
from hft.ml.rule_tests import block_interval

WINDOW = 126  # inverse-volatility look-back, rows
TRADING_DAYS = 252
LEVEL_PCT = 98.75  # percent, as hft.ml.wave2.LEVEL


def equal_blend(m: np.ndarray, a: np.ndarray) -> np.ndarray:
    """0.5 / 0.5 blend of two daily return series, rebalanced daily."""
    return 0.5 * np.asarray(m, float) + 0.5 * np.asarray(a, float)


def invvol_weights(m, a, dates, window: int = WINDOW) -> np.ndarray:
    """(rows, 2) inverse-volatility weights for (m, a); each row sums to 1.

    Weights are re-set on the first row of each calendar month from the standard
    deviation over rows [t - window, t - 1] (never row t or later) and held until the next
    month start. Equal weights until both series have `window` rows of history.
    """
    m, a = np.asarray(m, float), np.asarray(a, float)
    months = np.array([str(d)[:7] for d in dates])
    out = np.full((len(m), 2), 0.5)
    current = np.array([0.5, 0.5])
    for t in range(len(m)):
        if t == 0 or months[t] != months[t - 1]:
            if t >= window:
                inv = 1.0 / np.array([m[t - window : t].std(), a[t - window : t].std()])
                if np.all(np.isfinite(inv)):
                    current = inv / inv.sum()
                else:  # a zero-variance history: keep equal weights
                    current = np.array([0.5, 0.5])
            else:
                current = np.array([0.5, 0.5])
        out[t] = current
    return out


def invvol_blend(m, a, dates, window: int = WINDOW) -> np.ndarray:
    """Inverse-volatility blend of two daily series (see `invvol_weights`)."""
    w = invvol_weights(m, a, dates, window)
    return w[:, 0] * np.asarray(m, float) + w[:, 1] * np.asarray(a, float)


def sharpe(e) -> float:
    """Annualised Sharpe `mean / std * sqrt(252)` of a daily series (0 if std is 0)."""
    e = np.asarray(e, float)
    sd = float(e.std(ddof=1)) if len(e) > 1 else 0.0
    return float(e.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def block_bootstrap_ci(e, block: int = 21, level: float = LEVEL_PCT, seed: int = 0):
    """Two-sided moving-block bootstrap interval (low, high) of the mean of `e`.

    Delegates to `hft.ml.rule_tests.block_interval` (10,000 resamples, percentiles
    (100 - level) / 2 and 100 - that), with `level` in percent as wave2's `LEVEL` (98.75).
    """
    low, high = block_interval(e, np.random.default_rng(seed), block=block, level=level)
    return float(low), float(high)


def per_year_bp(dates, e) -> dict[str, float]:
    """Sum of daily excess per calendar year, in bp."""
    years = np.array([str(d)[:4] for d in dates])
    return {y: float(np.asarray(e, float)[years == y].sum() * 1e4) for y in sorted(set(years))}


def variant_id(config: dict) -> str:
    """12-hex id: sha256 of the config as sorted-key JSON."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def score_series(
    name: str,
    config: dict,
    dates,
    daily,
    daily_3x,
    holding,
    holding_3x,
    trials: int,
    *,
    dsr: str = "normal",
) -> dict:
    """Per-variant summary dict (ledger-writer keys) for a daily series against holding.

    `daily`/`daily_3x` are the variant at 1x and 3x costs, `holding`/`holding_3x` the
    equal-weight holding series. Excess is variant minus holding; `passed` needs the interval
    low above zero and a positive 3x excess. `hold` is 1 because the series is daily.

    `dsr="full"` also reports `skew`, `kurtosis` (Pearson) of the excess series and
    `deflated_sharpe_full`, with `dsr_basis: "full"`; the default "normal" writes only
    `deflated_sharpe`, as every recorded family did.
    """
    if dsr not in ("normal", "full"):
        raise ValueError(f"dsr must be 'normal' or 'full', not {dsr!r}")
    dates = np.asarray(dates).astype(str)
    daily = np.asarray(daily, float)
    e = daily - np.asarray(holding, float)
    e3 = np.asarray(daily_3x, float) - np.asarray(holding_3x, float)
    s = sharpe(e)
    low, high = block_bootstrap_ci(e)
    net3 = float(e3.mean() * 1e4)
    vid = variant_id(config)
    out = {
        "variant": vid,
        "name": name,
        "config": config,
        "hold": 1,
        "trades": len(e),
        "per_trade": float(daily.mean()),
        "net_bp": float(daily.mean() * 1e4),
        "ci_low": low,
        "ci_high": high,
        "hit_rate": float((e > 0).mean()),
        "net_bp_3x": net3,
        "excess_bp": float(e.mean() * 1e4),
        "mean_sharpe": s,
        "deflated_sharpe": float(deflated_sharpe(s, trials, len(e))),
        "passed": bool(low > 0 and net3 > 0),
        "per_year_excess_bp": per_year_bp(dates, e),
        "days": len(e),
        "first_date": str(dates[0]),
        "last_date": str(dates[-1]),
    }
    if dsr == "full":
        skew, kurt = return_moments(e)
        out["skew"], out["kurtosis"] = skew, kurt
        out["deflated_sharpe_full"] = (
            deflated_sharpe_full(s, len(e), skew, kurt, trials) if len(e) >= 2 else 0.0
        )
        out["dsr_basis"] = "full"
    return out
