"""Walk-forward folds, strategies, baselines and portfolio simulation (FR-10, FR-11, FR-12).

Information discipline (FR-11): category boundaries, counts, representative returns and moments of a
fold come only from its training decisions; a training decision is kept only if its whole holding
interval ends before the first session of the test fold (purging); the context of a test decision
comes only from periods completed before the decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import ExperimentConfig, state_digits, state_label
from .data import Panel
from .estimates import ESTIMATORS, moments, regularise, representative_returns, shrink
from .markov import ChainModel, Forecast
from .optimize import Allocation, allocate
from .rebalance import D, ZERO, CostModel, rebalance
from .states import (CONTEXT_GAP, Periods, assign_categories, context_at, joint_codes,
                     quantile_boundaries)

STRATEGIES = ("markov", "B1", "B2", "B3", "B4", "B5")
STRATEGY_NAMES = {
    "markov": "Joint-state Markov strategy",
    "B1": "B1 buy-and-hold",             # strategy_name adds the asset
    "B2": "B2 equal weight 1/N",
    "B3": "B3 optimizer without states (ablation)",
    "B4": "B4 separate chains per asset",
    "B5": "B5 placebo (shuffled training days)",
}


def benchmark_index(cfg: ExperimentConfig) -> int:
    """Asset held by B1: SPY, or the first asset of a group without SPY."""
    return cfg.symbols.index("SPY") if "SPY" in cfg.symbols else 0


def strategy_name(strategy: str, cfg: ExperimentConfig) -> str:
    return f"B1 buy-and-hold {cfg.symbols[benchmark_index(cfg)]}" if strategy == "B1" else STRATEGY_NAMES[strategy]


def iso(panel: Panel, i: int) -> str:
    return str(panel.dates[i])


# ------------------------------------------------------------------------------------ folds
@dataclass
class Fold:
    name: str
    year: int
    is_holdout: bool
    train: np.ndarray
    purged: np.ndarray
    test: np.ndarray
    unsettled_dates: list[str] = field(default_factory=list)
    #: periods that touch the locked holdout: a development fold never trains on them, nor does its placebo
    locked: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    def describe(self, panel: Panel, periods: Periods) -> dict:
        def d(qs):
            return [iso(panel, periods.decision_session(int(q))) for q in qs]
        tr, te = d(self.train), d(self.test)
        return {
            "fold": self.name, "year": self.year, "use": "final evaluation" if self.is_holdout else "model selection",
            "train_first": tr[0] if tr else None, "train_last": tr[-1] if tr else None,
            "train_decisions": len(tr), "purged": d(self.purged),
            "test_first": te[0] if te else None, "test_last": te[-1] if te else None,
            "test_decisions": len(te), "unsettled_decisions": self.unsettled_dates,
        }


def make_folds(panel: Panel, periods: Periods, cfg: ExperimentConfig, include_holdout: bool = False) -> list[Fold]:
    years = np.array([int(str(x)[:4]) for x in panel.dates])
    k, P = cfg.order, periods.P
    if periods.first_decision_q(k) >= periods.Q:      # the order is longer than the history: no context exists
        return []
    q_all = np.arange(periods.first_decision_q(k), periods.Q)
    dec = periods.start[q_all] - 1
    end = periods.start[q_all] + P
    ctx_start = periods.start[q_all - k - CONTEXT_GAP]
    h0, h1 = cfg.holdout_start_year, cfg.holdout_end_year
    in_h = (years >= h0) & (years <= h1)
    hs, he = (np.where(in_h)[0][[0, -1]] if in_h.any() else (None, None))
    overlaps_h = np.zeros(len(q_all), bool) if hs is None else (end >= hs) & (ctx_start <= he)
    locked = np.zeros(0, int) if hs is None else \
        np.where((periods.start + P >= hs) & (periods.start <= he))[0]
    data_years = sorted(set(years.tolist()))
    dev_years = [y for y in data_years if y >= cfg.first_test_year and not (h0 <= y <= h1)]
    hold_years = [y for y in data_years if h0 <= y <= h1] if include_holdout else []
    grid = np.arange(P - 1, panel.T, P)          # decision sessions on the period grid
    folds = []
    for i, Y in enumerate(dev_years + hold_years):
        is_h = Y in hold_years
        sess = np.where(years == Y)[0]
        F, L = sess[0], sess[-1]
        before = dec < F
        ok_end = end < F
        keep = before & ok_end & (np.ones_like(before) if is_h else ~overlaps_h)
        purged = before & ~ok_end & (np.ones_like(before) if is_h else ~overlaps_h)
        test = (dec >= F) & (dec <= L)
        settled_dec = set(dec[test].tolist())
        unsettled = [iso(panel, int(t)) for t in grid if F <= t <= L and int(t) not in settled_dec]
        name = f"holdout {Y}" if is_h else f"fold {i + 1}"
        folds.append(Fold(name, Y, is_h, q_all[keep], q_all[purged], q_all[test], unsettled,
                          locked[:0] if is_h else locked))
    return folds


# ------------------------------------------------------------------------------------ fitting
@dataclass
class FoldFit:
    fold: Fold
    bounds: np.ndarray            # m x (s-1)
    categories: np.ndarray        # Q x m with the fold's boundaries (actual data)
    codes: np.ndarray             # Q joint states with the fold's boundaries (actual data)
    model: ChainModel
    R: np.ndarray                 # J x m representative returns
    mu0: np.ndarray
    S0: np.ndarray
    asset_models: list            # B4: per asset (ChainModel over s states, category means)
    n_pairs: int


def fit_fold(periods: Periods, fold: Fold, cfg: ExperimentConfig, placebo_seed: int | None = None) -> FoldFit:
    s, k, m = cfg.categories, cfg.order, cfg.m
    train = fold.train
    if len(train) == 0:
        raise ValueError(f"{fold.name}: no training decisions")
    if cfg.boundary_method == "quantile":
        bounds = np.array([quantile_boundaries(periods.returns[train, a], s) for a in range(m)])
    else:
        bounds = np.tile(np.asarray(cfg.thresholds, dtype=float), (m, 1))
    C = np.column_stack([assign_categories(periods.returns[:, a], bounds[a]) for a in range(m)])
    codes = joint_codes(C, s)
    seq_C, seq_codes, seq_R = C, codes, periods.returns
    if placebo_seed is not None:                  # B5: shuffle the day order of the training era
        span = np.setdiff1d(np.arange(0, int(train.max()) + 1), fold.locked)
        perm = np.random.default_rng(placebo_seed).permutation(span)
        seq_C, seq_codes, seq_R = C.copy(), codes.copy(), periods.returns.copy()
        seq_C[span], seq_codes[span], seq_R[span] = C[perm], codes[perm], periods.returns[perm]
    pairs, H, Cn, asset_pairs = [], [], [], [[] for _ in range(m)]
    for q in train:
        ctx = context_at(seq_codes, int(q), k)
        if ctx is None or seq_codes[q] < 0:
            continue
        pairs.append((ctx, int(seq_codes[q])))
        H.append(seq_R[q])
        Cn.append(seq_C[q])
        for a in range(m):
            ca = context_at(seq_C[:, a], int(q), k)
            asset_pairs[a].append((ca, int(seq_C[q, a])))
    if not pairs:
        raise ValueError(f"{fold.name}: no training decision has a complete context for this Markov order")
    J = cfg.n_states
    model = ChainModel.fit(pairs, J, k, cfg.n_min, cfg.n_floor)
    H, Cn = np.array(H), np.array(Cn)
    R = representative_returns(np.array([p[1] for p in pairs]), H, s, cfg.estimator)
    mu0, S0 = moments(model.pi, R)
    asset_models, est = [], ESTIMATORS[cfg.estimator]
    for a in range(m):
        model_a = ChainModel.fit(asset_pairs[a], s, k, cfg.n_min, cfg.n_floor)
        cat_mean = np.array([est(H[Cn[:, a] == c, a]) if (Cn[:, a] == c).any() else est(H[:, a])
                             for c in range(s)])
        asset_models.append((model_a, cat_mean))
    return FoldFit(fold, bounds, C, codes, model, R, mu0, S0, asset_models, len(pairs))


# ------------------------------------------------------------------------------------ decisions
@dataclass
class Decision:
    q: int
    context: tuple[int, ...] | None
    forecast: Forecast | None
    p: np.ndarray | None          # joint next-state forecast used for scoring
    allocation: Allocation | None  # None: keep the previous weights
    realized: int                 # realized next joint state (-1 when not valid)
    flag: str = ""


def decide(fit: FoldFit, strategy: str, q: int, cfg: ExperimentConfig, cache: dict) -> Decision:
    k, m, s = cfg.order, cfg.m, cfg.categories
    realized = int(fit.codes[q])
    if strategy == "B2":
        return Decision(q, None, None, None, _fixed(np.full(m, 1.0 / m)), realized)
    if strategy == "B1":
        w = np.zeros(m)
        w[benchmark_index(cfg)] = 1.0
        return Decision(q, None, None, None, _fixed(w), realized)
    ctx = context_at(fit.codes, q, k)
    if ctx is None:
        return Decision(q, None, None, None, None, realized, "context period excluded: previous weights kept")
    rf = cfg.risk_free
    if strategy == "B3":
        key = (fit.fold.name, "B3")
        if key not in cache:
            S, _ = regularise(fit.S0)
            cache[key] = allocate(fit.mu0 - rf, S, cfg.gross, cfg.cap, fit.mu0)
        return Decision(q, ctx, None, fit.model.pi, cache[key], realized)
    if strategy == "B4":
        p_assets, mu = [], np.zeros(m)
        for a in range(m):
            model_a, cat_mean = fit.asset_models[a]
            ca = tuple(int(state_digits(c, m, s)[a]) for c in ctx)
            fa = model_a.predict(ca)
            p_assets.append(fa.p)
            mu[a] = fa.p @ cat_mean
        joint = np.array([np.prod([p_assets[a][d] for a, d in enumerate(state_digits(j, m, s))])
                          for j in range(cfg.n_states)])
        key = (fit.fold.name, "B4", ctx)
        if key not in cache:
            S, _ = regularise(fit.S0)
            cache[key] = allocate(mu - rf, S, cfg.gross, cfg.cap, mu)
        return Decision(q, ctx, None, joint, cache[key], realized)
    # markov and B5 (placebo) share the same estimation path
    f = fit.model.predict(ctx)
    used = ctx[k - f.order_used:] if f.order_used > 0 else ()
    key = (fit.fold.name, strategy, f.order_used, used)
    if key not in cache:
        mu, S = moments(f.p, fit.R)
        mu, S, _ = shrink(mu, S, fit.mu0, fit.S0, f.n_used, cfg.shrinkage_tau)
        S, _ = regularise(S)
        cache[key] = allocate(mu - rf, S, cfg.gross, cfg.cap, mu)
    flag = {"low support": "low support", "unsupported": f"back-off to order {f.order_used}"}.get(f.support, "")
    return Decision(q, ctx, f, f.p, cache[key], realized, flag)


def _fixed(w: np.ndarray) -> Allocation:
    return Allocation(w, w / w.sum(), float(w.sum()), float(1 - w.sum()), "fixed weights", 0.0, 0.0, None)


# ------------------------------------------------------------------------------------ simulation
@dataclass
class Simulation:
    fill_dates: list[str]
    equity: np.ndarray            # equity at each fill before trading, then the final equity
    returns: np.ndarray           # net return of each decision's holding period
    weights: list[list[float]]    # weights after each rebalance
    costs: float
    turnover: float
    trades: int


def simulate(panel: Panel, periods: Periods, decisions: list[Decision], cfg: ExperimentConfig,
             buy_and_hold: bool = False) -> Simulation:
    costs = CostModel(cfg.fee_bps, cfg.slippage_bps)
    m = cfg.m
    values = [ZERO] * m
    cash = D(cfg.budget)
    growth_cash = D(1 + cfg.risk_free)
    marked, prev = None, None     # session of the prices behind `values`; period of the previous decision
    eq, fills, weights = [], [], []
    total_cost, total_turnover, n_trades = ZERO, 0.0, 0
    bought = False
    priced = np.isfinite(panel.adj_open).all(axis=1)

    def settle(to: int) -> None:
        """Move the positions to the prices of session `to`.

        If that session is missing, the last valid session before it is used and the rest of the move is
        earned at the next valid price: no return is lost, and no later price is used early (FR-04).
        """
        nonlocal values, marked
        s = marked + int(np.flatnonzero(priced[marked:to + 1])[-1])
        g = panel.adj_open[s] / panel.adj_open[marked]
        values, marked = [v * D(x) for v, x in zip(values, g)], s

    for dec in decisions:
        fill = periods.fill_session(dec.q)
        if prev is not None:
            # The previous period is settled at its own end. That is this fill, except when a locked holdout
            # lies between two decisions: its price changes belong to no period and are not earned.
            end = periods.end_session(prev)
            if marked is not None:
                settle(end)
            if end != fill:
                marked = None
            cash = cash * growth_cash
        if priced[fill]:
            marked = fill
        equity = sum(values, ZERO) + cash
        eq.append(float(equity))
        fills.append(iso(panel, fill))
        trade = dec.allocation is not None and not (buy_and_hold and bought)
        if trade and priced[fill]:
            bought = True
            r = rebalance(values, cash, dec.allocation.weights, costs, cfg.band_points, list(panel.open[fill]))
            values, cash = r.values, r.cash
            total_cost += r.cost
            total_turnover += r.turnover
            n_trades += int(any(t != 0 for t in r.trades))
        e_after = sum(values, ZERO) + cash
        weights.append([float(v / e_after) for v in values])
        prev = dec.q
    if marked is not None:
        settle(periods.end_session(prev))
    eq.append(float(sum(values, ZERO) + cash * growth_cash))
    eq_arr = np.array(eq)
    return Simulation(fills, eq_arr, eq_arr[1:] / eq_arr[:-1] - 1, weights, float(total_cost), total_turnover, n_trades)


def context_name(ctx: tuple[int, ...] | None, cfg: ExperimentConfig) -> str:
    if ctx is None:
        return "-"
    return "/".join(state_label(c, cfg.m, cfg.categories) for c in ctx)
