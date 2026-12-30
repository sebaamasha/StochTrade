"""Performance metrics, forecast scores, block bootstrap and tests (FR-13)."""

from __future__ import annotations

import numpy as np
from scipy import stats


MIN_STD = 1e-12   # a smaller standard deviation of returns is floating-point rounding, not risk


def sharpe(returns: np.ndarray, periods_per_year: float, rf: float = 0.0) -> float:
    """Annualized Sharpe ratio; NaN when the returns do not vary (for example a strategy always in cash)."""
    r = np.asarray(returns, dtype=float) - rf
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(periods_per_year)) if sd > MIN_STD else float("nan")


def max_drawdown(equity: np.ndarray) -> float:
    e = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(e)
    return float((e / peak - 1).min())


def performance(returns: np.ndarray, equity: np.ndarray, periods_per_year: float, rf: float,
                total_costs: float, turnover: float) -> dict:
    r = np.asarray(returns, dtype=float)
    n = len(r)
    total = float(np.prod(1 + r) - 1)
    years = n / periods_per_year
    return {
        "periods": n,
        "total_return": total,
        "annual_return": float((1 + total) ** (1 / years) - 1) if years > 0 else float("nan"),
        "annual_volatility": float(r.std(ddof=1) * np.sqrt(periods_per_year)),
        "sharpe": sharpe(r, periods_per_year, rf),
        "max_drawdown": max_drawdown(equity),
        "turnover_total": float(turnover),
        "turnover_per_year": float(turnover / years) if years > 0 else float("nan"),
        "total_costs": float(total_costs),
        "final_equity": float(equity[-1]),
    }


def brier_scores(P: np.ndarray, realized: np.ndarray) -> np.ndarray:
    """Per-decision multiclass Brier score sum_j (p_tj - o_tj)^2."""
    P = np.asarray(P, dtype=float)
    O = np.zeros_like(P)
    O[np.arange(len(P)), np.asarray(realized, dtype=int)] = 1.0
    return ((P - O) ** 2).sum(axis=1)


def brier_skill(bs: np.ndarray, bs_ref: np.ndarray) -> float:
    return float(1 - np.mean(bs) / np.mean(bs_ref))


def log_score(P: np.ndarray, realized: np.ndarray, floor: float = 1e-6) -> float:
    p = np.asarray(P, dtype=float)[np.arange(len(P)), np.asarray(realized, dtype=int)]
    return float(np.log(np.clip(p, floor, 1.0)).mean())


def binomial_p_value(successes: int, n: int) -> float:
    return float(stats.binomtest(successes, n, 0.5, alternative="two-sided").pvalue)


def block_indices(n: int, block: int, resamples: int, seed: int) -> np.ndarray:
    """Moving-block bootstrap indices (resamples x n): blocks of consecutive periods."""
    rng = np.random.default_rng(seed)
    block = max(1, min(block, n))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(resamples, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(resamples, -1)[:, :n]
    return idx


def bootstrap_ci(statistic, arrays: list[np.ndarray], block: int, resamples: int, seed: int,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile CI; the same blocks are applied to every array so that dates stay aligned.

    (NaN, NaN) when the statistic is not defined in any resample.
    """
    n = len(arrays[0])
    idx = block_indices(n, block, resamples, seed)
    vals = np.array([statistic(*[a[i] for a in arrays]) for i in idx])
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    alpha = (1 - level) / 2
    return float(np.quantile(vals, alpha)), float(np.quantile(vals, 1 - alpha))
