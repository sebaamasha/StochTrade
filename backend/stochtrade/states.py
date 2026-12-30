"""Period returns, categories, joint states and contexts (FR-05).

Timing (SRS FR-05, FR-10): decisions are made at the close of session t and filled at the open
of t + 1. The held period of a decision covers the adjusted opens t + 1 to t + 1 + P. Periods are
laid on a fixed grid: period q covers opens a_q = qP to a_q + P, and its decision is made at the
close of session a_q - 1. The state known at that decision is the last completed period, which
ended at the open of t - P + 1, i.e. period q - 2; the period q - 1 is still open at the decision.
So a context of order k is (S_{q-k-1}, ..., S_{q-2}), oldest first, and the transition counted for
a training decision is context(q) -> S_q (one period of gap, CONTEXT_GAP = 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Panel

CONTEXT_GAP = 1  # periods between the newest context period and the held period (FR-05 timing)


@dataclass(frozen=True)
class Periods:
    P: int
    start: np.ndarray    # a_q: session index of the opening price that starts period q
    returns: np.ndarray  # Q x m open-to-open adjusted returns (state return = holding return, open-to-open)
    valid: np.ndarray    # Q: all sessions of the period valid

    @property
    def Q(self) -> int:
        return len(self.start)

    def decision_session(self, q: int) -> int:
        return int(self.start[q]) - 1

    def fill_session(self, q: int) -> int:
        return int(self.start[q])

    def end_session(self, q: int) -> int:
        return int(self.start[q]) + self.P

    def first_decision_q(self, k: int) -> int:
        return k + CONTEXT_GAP


def make_periods(panel: Panel, P: int) -> Periods:
    T = panel.T
    starts = np.arange(0, max(T - P, 0), P)
    O = panel.adj_open
    with np.errstate(invalid="ignore", divide="ignore"):
        R = O[starts + P] / O[starts] - 1.0
    valid = np.array([bool(panel.valid[a:a + P + 1].all()) for a in starts], dtype=bool)
    valid &= np.isfinite(R).all(axis=1) if len(starts) else valid
    R = R.copy()
    R[~valid] = np.nan
    return Periods(P, starts, R, valid)


def open_to_close_returns(panel: Panel, periods: Periods) -> np.ndarray:
    """Holding return of the open-to-close scenario (Should): C̃ at the last session of the period / Õ at the fill - 1.

    The state is still defined by the open-to-open return (FR-05). C̃ = adjusted close.
    """
    a = periods.start
    with np.errstate(invalid="ignore", divide="ignore"):
        return panel.adj_close[a + periods.P - 1] / panel.adj_open[a] - 1.0


def simple_from_log(log_returns: np.ndarray) -> np.ndarray:
    """Convert log returns per observation before any averaging (FR-05)."""
    return np.expm1(np.asarray(log_returns, dtype=float))


def quantile_boundaries(x: np.ndarray, s: int) -> np.ndarray:
    """The 1/s, ..., (s-1)/s quantiles of the training returns of one asset."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        raise ValueError("no training returns to compute category boundaries")
    return np.quantile(x, [i / s for i in range(1, s)])


def assign_categories(x: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    """Category i when boundary_i <= x < boundary_{i+1}; top category includes its upper end; NaN -> -1."""
    x = np.asarray(x, dtype=float)
    cats = np.searchsorted(np.asarray(boundaries, dtype=float), x, side="right").astype(int)
    cats[~np.isfinite(x)] = -1
    return cats


def joint_codes(categories: np.ndarray, s: int) -> np.ndarray:
    """Joint-state code per row: sum_a c_a * s^(m-1-a), assets in the group's order; invalid -> -1."""
    C = np.atleast_2d(np.asarray(categories, dtype=int))
    m = C.shape[1]
    weights = s ** np.arange(m - 1, -1, -1)
    codes = C @ weights
    codes[(C < 0).any(axis=1)] = -1
    return codes


def context_at(codes: np.ndarray, q: int, k: int, gap: int = CONTEXT_GAP) -> tuple[int, ...] | None:
    """Context known at the decision of period q: the k joint states ending gap + 1 periods before q.

    Returns None when a context period is missing or invalid: an excluded period breaks the sequence.
    """
    first = q - gap - k
    if first < 0:
        return None
    ctx = tuple(np.asarray(codes[first:q - gap], dtype=int).tolist())
    if len(ctx) != k or min(ctx, default=0) < 0:
        return None
    return ctx


def transitions_from_sequence(seq: list[int], k: int, gap: int = 0) -> list[tuple[tuple[int, ...], int]]:
    """(context, next) pairs from a sequence of joint states; gap=0 means consecutive periods."""
    pairs = []
    for q in range(len(seq)):
        ctx = context_at(np.asarray(seq), q, k, gap)
        if ctx is not None and seq[q] >= 0:
            pairs.append((ctx, int(seq[q])))
    return pairs
