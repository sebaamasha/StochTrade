"""Joint-state transition model with sample support and back-off (FR-06, FR-07)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

SUPPORTED, LOW_SUPPORT, UNSUPPORTED = "supported", "low support", "unsupported"


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (FR-06)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def support_class(n_c: int, n_min: int, n_floor: int) -> str:
    if n_c >= n_min:
        return SUPPORTED
    if n_c >= n_floor:
        return LOW_SUPPORT
    return UNSUPPORTED


@dataclass(frozen=True)
class Forecast:
    p: np.ndarray            # next-state distribution actually used
    order_used: int          # k, k-1, ..., or 0 (order-0 distribution)
    n_c: int                 # support of the full-order context
    support: str             # class of the full-order context
    n_used: int              # support of the context actually used

    @property
    def backed_off(self) -> bool:
        return self.support == UNSUPPORTED


@dataclass
class ChainModel:
    """Empirical transition counts for orders 1..k and the order-0 distribution pi_j = N_j / N."""

    n_states: int
    k: int
    n_min: int = 100
    n_floor: int = 30
    counts: dict[int, dict[tuple[int, ...], np.ndarray]] = field(default_factory=dict)
    pi: np.ndarray | None = None
    N: int = 0

    @classmethod
    def fit(cls, pairs: list[tuple[tuple[int, ...], int]], n_states: int, k: int,
            n_min: int = 100, n_floor: int = 30) -> "ChainModel":
        model = cls(n_states, k, n_min, n_floor)
        model.counts = {q: {} for q in range(1, k + 1)}
        N_j = np.zeros(n_states, dtype=np.int64)
        for ctx, nxt in pairs:
            if len(ctx) != k:
                raise ValueError("context length differs from the model order")
            N_j[nxt] += 1
            for q in range(1, k + 1):
                sub = ctx[k - q:]                     # the q most recent states
                arr = model.counts[q].get(sub)
                if arr is None:
                    arr = model.counts[q][sub] = np.zeros(n_states, dtype=np.int64)
                arr[nxt] += 1
        model.N = int(N_j.sum())
        model.pi = N_j / model.N if model.N else np.full(n_states, 1.0 / n_states)
        return model

    def n_c(self, ctx: tuple[int, ...]) -> int:
        arr = self.counts.get(len(ctx), {}).get(tuple(ctx))
        return int(arr.sum()) if arr is not None else 0

    def empirical(self, ctx: tuple[int, ...]) -> np.ndarray | None:
        """p(j | c) = n_cj / n_c, or None when n_c = 0 (FR-06-D)."""
        arr = self.counts.get(len(ctx), {}).get(tuple(ctx))
        if arr is None or arr.sum() == 0:
            return None
        return arr / arr.sum()

    def predict(self, ctx: tuple[int, ...]) -> Forecast:
        """Distribution for a full-order context with the back-off rule of FR-07."""
        n_full = self.n_c(ctx)
        cls = support_class(n_full, self.n_min, self.n_floor)
        if cls != UNSUPPORTED:
            return Forecast(self.empirical(ctx), self.k, n_full, cls, n_full)
        for q in range(self.k - 1, 0, -1):            # back off to order k-1, ..., 1
            sub = tuple(ctx[self.k - q:])
            n_q = self.n_c(sub)
            if n_q >= self.n_floor:
                return Forecast(self.empirical(sub), q, n_full, cls, n_q)
        return Forecast(self.pi.copy(), 0, n_full, cls, self.N)  # finally order 0

    def table(self, ctx: tuple[int, ...]) -> list[dict]:
        """Counts, frequencies and Wilson intervals for one context (stored for SC-05)."""
        arr = self.counts.get(len(ctx), {}).get(tuple(ctx))
        n = int(arr.sum()) if arr is not None else 0
        rows = []
        for j in range(self.n_states):
            c = int(arr[j]) if arr is not None else 0
            lo, hi = wilson_interval(c, n)
            rows.append({"state": j, "count": c, "p": c / n if n else None, "ci_low": lo, "ci_high": hi})
        return rows


def chi_square_vs_order0(counts: np.ndarray, pi: np.ndarray) -> tuple[float, int, float]:
    """Chi-square test of a context's next-state counts against the order-0 distribution."""
    counts = np.asarray(counts, dtype=float)
    mask = pi > 0
    n = counts.sum()
    expected = n * pi[mask]
    stat = float(((counts[mask] - expected) ** 2 / expected).sum())
    df = int(mask.sum() - 1)
    return stat, df, float(stats.chi2.sf(stat, df))


def chi_square_report(model: ChainModel) -> dict:
    """Does the next joint state depend on the context? Tested on the training transitions (SRS Section 2.6).

    `overall` is the test of independence on the whole table of contexts and next states. Each context
    is then compared with the order-0 distribution, with Holm-adjusted p-values because many contexts
    are tested at once. A small p-value means dependence of any kind, for example volatility that
    clusters; it does not mean that the direction of returns can be predicted.
    """
    contexts = sorted(model.counts[model.k].items())
    if not contexts:
        return {"overall": None, "contexts": []}
    table = np.array([c for _, c in contexts], dtype=float)
    table = table[:, table.sum(axis=0) > 0]
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0) / table.sum()
    stat = float(((table - expected) ** 2 / expected).sum())
    df = (table.shape[0] - 1) * (table.shape[1] - 1)
    overall = {"statistic": stat, "df": df, "p_value": float(stats.chi2.sf(stat, df)) if df else None,
               "transitions": int(table.sum()), "min_expected": float(expected.min()),
               "share_expected_below_5": float((expected < 5).mean())}
    rows = []
    for ctx, counts in contexts:
        c_stat, c_df, c_p = chi_square_vs_order0(counts, model.pi)
        rows.append({"context": ctx, "n_c": int(counts.sum()), "statistic": c_stat, "df": c_df, "p_value": c_p})
    running = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p_value"])):
        running = max(running, min(1.0, row["p_value"] * (len(rows) - rank)))
        row["p_value_holm"] = running
    return {"overall": overall, "contexts": rows}


def entropy_bits(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def support_report(model: ChainModel, forecasts: list[Forecast]) -> dict:
    """Support statistics reported for every run (FR-07)."""
    full = model.counts.get(model.k, {})
    supports = np.array([int(a.sum()) for a in full.values()]) if full else np.array([0])
    n_dec = max(len(forecasts), 1)
    return {
        "observed_contexts": int(len(full)),
        "possible_contexts": int(model.n_states ** model.k),
        "support_min": int(supports.min()),
        "support_p10": float(np.percentile(supports, 10)),
        "support_median": float(np.median(supports)),
        "share_contexts_below_n_min": float((supports < model.n_min).mean()),
        "share_decisions_low_support": sum(f.support == LOW_SUPPORT for f in forecasts) / n_dec,
        "share_decisions_unsupported": sum(f.support == UNSUPPORTED for f in forecasts) / n_dec,
        "backoff_events": int(sum(f.backed_off for f in forecasts)),
        "entropy_bits": entropy_bits(model.pi),
        "entropy_max_bits": float(np.log2(model.n_states)),
    }
