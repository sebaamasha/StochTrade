"""State-conditional maximum-Sharpe allocation, long-only (FR-09).

The maximum-Sharpe direction solves the convex QP  min y' S y  s.t.  e' y = 1, y >= 0  with CVXPY,
then d = y / sum(y). The solver's active set is polished with the exact KKT solution on that set,
so interior solutions equal the closed-form tangency portfolio to machine precision (NFR-03).
Weights are w = s d with s = min(G, cap / max_i d_i); the rest stays in cash.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class Allocation:
    weights: np.ndarray
    direction: np.ndarray | None
    scale: float
    cash: float
    binding: str             # "gross", "cap" or "cash: no positive expected excess return"
    expected_return: float
    volatility: float
    sharpe: float | None

    def to_dict(self) -> dict:
        return {
            "weights": [float(x) for x in self.weights],
            "direction": None if self.direction is None else [float(x) for x in self.direction],
            "scale": self.scale, "cash": self.cash, "binding": self.binding,
            "expected_return": self.expected_return, "volatility": self.volatility, "sharpe": self.sharpe,
        }


def cash_allocation(m: int) -> Allocation:
    return Allocation(np.zeros(m), None, 0.0, 1.0, "cash: no positive expected excess return", 0.0, 0.0, None)


def _polish(d: np.ndarray, e: np.ndarray, S: np.ndarray) -> np.ndarray:
    active = d > 1e-7
    if not active.any():
        return d
    x = np.linalg.solve(S[np.ix_(active, active)], e[active])
    if np.all(x > 0):
        out = np.zeros_like(d)
        out[active] = x / x.sum()
        return out
    return d


def max_sharpe_direction(e: np.ndarray, S: np.ndarray) -> np.ndarray | None:
    """Long-only maximum-Sharpe direction (sums to 1), or None when no expected excess return is positive."""
    import cvxpy as cp

    e = np.asarray(e, dtype=float)
    S = np.asarray(S, dtype=float)
    if not np.any(e > 0):
        return None
    m = len(e)
    # The direction does not change when e or S is multiplied by a positive constant, so the problem
    # is rescaled first: daily returns of 1e-6 would otherwise make the solver report infeasibility.
    e_n = e / e.max()
    S_n = S / max(float(np.mean(np.diag(S))), 1e-300)
    y = cp.Variable(m, nonneg=True)
    problem = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(S_n))), [e_n @ y == 1])
    try:
        problem.solve()
        ok = y.value is not None and problem.status in ("optimal", "optimal_inaccurate")
    except cp.error.SolverError:
        ok = False
    if ok:
        d = np.clip(np.asarray(y.value, dtype=float), 0, None)
        d = d / d.sum()
    else:                                    # independent solver as a fallback; the event is rare
        d = max_sharpe_reference(e, S)
    return _polish(d, e, S)


def scale_direction(d: np.ndarray, gross: float = 1.0, cap: float | None = None) -> tuple[float, str]:
    s, binding = gross, "gross"
    if cap is not None and cap / d.max() < s:
        s, binding = cap / d.max(), "cap"
    return float(s), binding


def allocate(e: np.ndarray, S: np.ndarray, gross: float = 1.0, cap: float | None = None,
             mu: np.ndarray | None = None) -> Allocation:
    e = np.asarray(e, dtype=float)
    S = np.asarray(S, dtype=float)
    mu = e if mu is None else np.asarray(mu, dtype=float)
    d = max_sharpe_direction(e, S)
    if d is None:
        return cash_allocation(len(e))
    s, binding = scale_direction(d, gross, cap)
    w = s * d
    exp_ret = float(w @ mu)
    vol = float(np.sqrt(max(w @ S @ w, 0.0)))
    excess = float(w @ e)
    return Allocation(w, d, s, float(1 - w.sum()), binding, exp_ret, vol, excess / vol if vol > 0 else None)


# ---------------------------------------------------------------- independent references (tests)
def tangency_closed_form(e: np.ndarray, S: np.ndarray) -> np.ndarray:
    x = np.linalg.solve(np.asarray(S, dtype=float), np.asarray(e, dtype=float))
    return x / x.sum()


def max_sharpe_reference(e: np.ndarray, S: np.ndarray) -> np.ndarray | None:
    """Independent solver (SciPy SLSQP on the Sharpe ratio over the simplex) used to check CVXPY."""
    e = np.asarray(e, dtype=float)
    S = np.asarray(S, dtype=float)
    if not np.any(e > 0):
        return None
    m = len(e)

    def neg_sharpe(w):
        v = w @ S @ w
        return -(w @ e) / np.sqrt(v) if v > 0 else 0.0

    best = None
    for start in [np.full(m, 1 / m)] + [np.eye(m)[i] * 0.98 + 0.02 / m for i in range(m)]:
        res = minimize(neg_sharpe, start, method="SLSQP", bounds=[(0, 1)] * m,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                       options={"ftol": 1e-15, "maxiter": 1000})
        if best is None or res.fun < best.fun:
            best = res
    return np.clip(best.x, 0, None) / np.clip(best.x, 0, None).sum()
