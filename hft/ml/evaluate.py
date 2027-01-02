"""Score a strategy's daily returns against holding the same symbols.

The pass test is the spec's: the strategy's mean daily net return minus holding's,
with a 95% bootstrap interval over days entirely above zero. The Sharpe ratio is
also deflated for the number of variants tried (Bailey and Lopez de Prado), because
the best of many random strategies looks good by luck.

Two deflated Sharpe functions exist. `deflated_sharpe` is the one every recorded family
used: it assumes normal returns (skew 0, kurtosis 3). `deflated_sharpe_full` is the full
Bailey and Lopez de Prado (2014) expression with the skewness and kurtosis of the returns;
families pre-registered from 2027-01-03 onward report it (evaluation conventions v2 in
docs/research/loop-playbook.md). With skew 0 and kurtosis 3 the two agree exactly.
"""

import math

import numpy as np
from scipy import stats
from scipy.stats import norm

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649015329


def _drawdown(returns):
    wealth = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float((wealth / peak - 1).min()) if len(wealth) else 0.0


def _summary(returns):
    returns = np.asarray(returns, dtype=float)
    if not len(returns):
        return {"days": 0}
    std = returns.std(ddof=1) if len(returns) > 1 else 0.0
    total = float(np.prod(1 + returns) - 1)
    return {
        "days": len(returns),
        "total": total,
        "annualized": float((1 + total) ** (TRADING_DAYS / len(returns)) - 1),
        "sharpe": float(returns.mean() / std * np.sqrt(TRADING_DAYS)) if std > 0 else 0.0,
        "max_drawdown": _drawdown(returns),
    }


def deflated_sharpe(sharpe, trials, days):
    """Probability that the true (annual) Sharpe exceeds zero after picking the best of
    `trials` variants, assuming roughly normal daily returns."""
    daily = sharpe / np.sqrt(TRADING_DAYS)
    if trials > 1:
        spread = np.sqrt(1 / max(days - 1, 1))  # standard error of a daily Sharpe under zero
        expected_max = spread * (
            (1 - EULER_GAMMA) * norm.ppf(1 - 1 / trials)
            + EULER_GAMMA * norm.ppf(1 - 1 / (trials * np.e))
        )
    else:
        expected_max = 0.0
    scale = np.sqrt((1 + 0.5 * daily**2) / max(days - 1, 1))
    return float(norm.cdf((daily - expected_max) / scale))


def expected_max_sharpe(trials: int, variance: float) -> float:
    """Expected maximum of `trials` per-period Sharpe estimates with true Sharpe 0.

    The Euler-Mascheroni approximation of Bailey and Lopez de Prado (2014):
    `sqrt(variance) * ((1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e)))`, where `g` is
    the Euler-Mascheroni constant; 0 for a single trial.
    """
    if trials <= 1:
        return 0.0
    return float(
        math.sqrt(variance)
        * (
            (1 - EULER_GAMMA) * norm.ppf(1 - 1 / trials)
            + EULER_GAMMA * norm.ppf(1 - 1 / (trials * math.e))
        )
    )


def deflated_sharpe_full(
    sharpe: float,
    n_obs: float,
    skew: float,
    kurt: float,
    trials: int,
    periods_per_year: float = TRADING_DAYS,
    *,
    trial_sharpe_variance: float | None = None,
) -> float:
    """Full deflated Sharpe ratio (Bailey and Lopez de Prado 2014, equation 2).

    `sharpe` is annualised; the per-period Sharpe is `sr = sharpe / sqrt(periods_per_year)`.
    `n_obs` is the number of independent return observations (an effective, possibly
    fractional, count for overlapping returns; see `hft.ml.wave2.full_dsr`), `skew` their
    skewness and `kurt` their
    Pearson kurtosis (3 for normal returns, NOT excess kurtosis); see `return_moments`.
    The result is

        Phi((sr - SR0) * sqrt(n_obs - 1) / sqrt(1 - skew * sr + (kurt - 1) / 4 * sr^2))

    with `SR0 = expected_max_sharpe(trials, V)`. `V` is the variance of the trials'
    per-period Sharpe estimates: `trial_sharpe_variance` when it is known, otherwise the
    variance of one Sharpe estimate under a true Sharpe of 0, `1 / (n_obs - 1)` (the
    choice `deflated_sharpe` makes; under a zero Sharpe the skew and kurtosis terms of
    that variance vanish). With skew 0 and kurtosis 3 the result equals
    `deflated_sharpe(sharpe, trials, n_obs)` when `periods_per_year` is 252.

    Raises ValueError for fewer than 2 observations, trials < 1, a non-positive
    `periods_per_year`, kurtosis below 1 (impossible), non-finite inputs, a negative
    `trial_sharpe_variance`, or a non-positive variance term (no standard error exists).
    """
    values = (sharpe, skew, kurt, periods_per_year)
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("sharpe, skew, kurt and periods_per_year must be finite")
    if n_obs < 2:
        raise ValueError("n_obs must be at least 2")
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if kurt < 1:
        raise ValueError("kurt is Pearson kurtosis (normal = 3) and cannot be below 1")
    if trial_sharpe_variance is not None and not trial_sharpe_variance >= 0:
        raise ValueError("trial_sharpe_variance must be non-negative")
    sr = sharpe / math.sqrt(periods_per_year)
    variance = 1.0 / (n_obs - 1) if trial_sharpe_variance is None else trial_sharpe_variance
    benchmark = expected_max_sharpe(trials, variance)
    term = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if term <= 0:
        raise ValueError("non-positive variance term for these skew, kurtosis and Sharpe")
    return float(norm.cdf((sr - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(term)))


def return_moments(returns) -> tuple[float, float]:
    """`(skewness, Pearson kurtosis)` of the finite values of `returns`.

    Population (biased) moments, as Bailey and Lopez de Prado use them. A series with
    fewer than 3 finite values or zero variance returns the normal values `(0.0, 3.0)`,
    so it deflates like `deflated_sharpe` (its Sharpe is 0 anyway).
    """
    x = np.asarray(returns, float)
    x = x[np.isfinite(x)]
    if x.size < 3 or x.max() == x.min():
        return 0.0, 3.0
    return float(stats.skew(x)), float(stats.kurtosis(x, fisher=True) + 3.0)


def report(
    returns, holding, trades, *, trials=1, resamples=10_000, seed=0, confidence=95.0
) -> dict:
    """`returns` and `holding`: daily net returns on the same days; `trades`: per-trade
    net returns."""
    returns, holding = np.asarray(returns, float), np.asarray(holding, float)
    trades = np.asarray(trades, float)
    difference = returns - holding
    rng = np.random.default_rng(seed)
    low = high = 0.0
    if len(difference) > 1:
        means = rng.choice(difference, size=(resamples, len(difference))).mean(axis=1)
        tail = (100 - confidence) / 2
        low, high = (float(v) for v in np.percentile(means, [tail, 100 - tail]))
    strategy = _summary(returns)
    return {
        "strategy": strategy,
        "holding": _summary(holding),
        "trades": len(trades),
        "per_trade": float(trades.mean()) if len(trades) else 0.0,
        "hit_rate": float((trades > 0).mean()) if len(trades) else 0.0,
        "daily_difference": float(difference.mean()) if len(difference) else 0.0,
        "daily_difference_ci95": [low, high],
        "beats_holding": bool(low > 0),
        "deflated_sharpe": deflated_sharpe(strategy.get("sharpe", 0.0), trials, len(returns)),
        "trials": trials,
        "confidence": confidence,
    }
