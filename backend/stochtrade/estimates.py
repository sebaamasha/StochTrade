"""State-conditional return and risk estimates (FR-08)."""

from __future__ import annotations

import numpy as np

from .config import state_digits

# Ridge term keeping the covariance positive definite. The SRS gives eps = 1e-8 in the units of its
# tables (returns in percent, covariances in %^2); returns are stored here as decimals, so the same
# ridge is 1e-8 %^2 = 1e-12 in decimal units. It does not change any printed value (SRS Section 3.5).
EPSILON = 1e-12
MIN_OCCURRENCES = 5     # below this, a state's component uses its category's estimate


def pseudo_mode(x: np.ndarray) -> float:
    """Centre of the most populated histogram bin, bin width by the Freedman-Diaconis rule."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    q75, q25 = np.percentile(x, [75, 25])
    width = 2 * (q75 - q25) * len(x) ** (-1 / 3)
    if width <= 0 or x.max() == x.min():
        return float(np.median(x))
    edges = np.arange(x.min(), x.max() + width, width)
    if len(edges) < 2:
        return float(np.median(x))
    hist, edges = np.histogram(x, bins=edges)
    i = int(np.argmax(hist))
    return float((edges[i] + edges[i + 1]) / 2)


ESTIMATORS = {"mean": np.mean, "median": np.median, "pseudo_mode": pseudo_mode}


def representative_returns(states: np.ndarray, holding: np.ndarray, s: int, estimator: str = "mean",
                           min_occurrences: int = MIN_OCCURRENCES) -> np.ndarray:
    """r_j per asset: the typical holding return over training periods whose joint state was j.

    A state seen fewer than min_occurrences times uses, for each asset, the estimate over all
    training periods in which that asset was in the same category (FR-08).
    """
    states = np.asarray(states, dtype=int)
    H = np.atleast_2d(np.asarray(holding, dtype=float))
    m = H.shape[1]
    J = s ** m
    est = ESTIMATORS[estimator]
    digits = np.array([state_digits(int(c), m, s) for c in states]) if len(states) else np.zeros((0, m), int)
    overall = np.array([est(H[:, a]) if len(H) else 0.0 for a in range(m)])
    cat_est = np.zeros((m, s))
    for a in range(m):
        for c in range(s):
            sel = H[digits[:, a] == c, a] if len(states) else np.array([])
            cat_est[a, c] = est(sel) if len(sel) else overall[a]
    R = np.zeros((J, m))
    for j in range(J):
        sel = states == j
        dj = state_digits(j, m, s)
        for a in range(m):
            R[j, a] = est(H[sel, a]) if sel.sum() >= min_occurrences else cat_est[a, dj[a]]
    return R


def moments(p: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mu = sum_j p_j r_j and Sigma = sum_j p_j (r_j - mu)(r_j - mu)^T."""
    p = np.asarray(p, dtype=float)
    R = np.asarray(R, dtype=float)
    mu = p @ R
    D = R - mu
    return mu, (D * p[:, None]).T @ D


def regularise(S: np.ndarray, eps: float = EPSILON) -> tuple[np.ndarray, bool]:
    """Sigma + eps I; if the smallest eigenvalue is still not positive, clip eigenvalues at eps."""
    S2 = np.asarray(S, dtype=float) + eps * np.eye(len(S))
    S2 = (S2 + S2.T) / 2
    vals, vecs = np.linalg.eigh(S2)
    if vals.min() > 0:
        return S2, False
    vals = np.clip(vals, eps, None)
    return (vecs * vals) @ vecs.T, True


def shrink(mu: np.ndarray, S: np.ndarray, mu0: np.ndarray, S0: np.ndarray, n_c: int,
           tau: float | None) -> tuple[np.ndarray, np.ndarray, float]:
    """Optional shrinkage toward the unconditional moments, lambda = n_c / (n_c + tau) (off when tau is None)."""
    if tau is None:
        return mu, S, 1.0
    lam = 0.0 if np.isinf(tau) else n_c / (n_c + tau)
    return lam * mu + (1 - lam) * mu0, lam * S + (1 - lam) * S0, lam
