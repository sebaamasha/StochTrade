"""End-to-end experiment: periods -> folds -> fitting -> strategies -> metrics -> bootstrap.

The same function serves the background job of the platform (FR-15) and the POC script.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from .backtest import (STRATEGIES, Decision, context_name, decide, fit_fold, iso, make_folds, simulate,
                       strategy_name)
from .config import ExperimentConfig, state_label
from .data import Panel
from .holdout import HoldoutLedger, HoldoutLockedError, reserved_years_in
from .markov import chi_square_report, support_report
from .metrics import (binomial_p_value, bootstrap_ci, brier_scores, brier_skill, log_score, performance,
                      sharpe)
from .states import make_periods


class Cancelled(Exception):
    """Raised by a stage callback when the owner cancelled the run (FR-15)."""


def _json_safe(x):
    """Undefined numbers (NaN, infinity) become None: they are not valid JSON and the API could not return them."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_json_safe(v) for v in x)
    return None if isinstance(x, float) and not math.isfinite(x) else x


def _noop(stage: str) -> None:
    return None


def run_experiment(panel: Panel, cfg: ExperimentConfig, include_holdout: bool = False,
                   ledger: HoldoutLedger | None = None, on_stage: Callable[[str], None] = _noop,
                   strategies: tuple[str, ...] = STRATEGIES) -> dict:
    """Run one experiment on the training folds, or on the holdout when include_holdout is set.

    With a ledger, a training run adds its configuration to the configuration count, and every
    holdout run is recorded before anything is computed on the holdout (FR-11).
    """
    t0 = time.perf_counter()
    holdout_record = None
    if include_holdout:
        if ledger is None:
            raise HoldoutLockedError("the holdout is locked: no ledger with a finalize record")
        ledger.require(cfg)

    on_stage("periods")
    periods = make_periods(panel, cfg.period)
    on_stage("folds")
    folds = make_folds(panel, periods, cfg, include_holdout=include_holdout)
    if include_holdout:                           # the final evaluation covers the holdout years only (FR-11)
        folds = [f for f in folds if f.is_holdout]
    if not folds:
        raise ValueError("no test folds: the history does not reach the first test year, or it is shorter than "
                         "the Markov order needs")
    # The lock follows the calendar, not the setting: with another holdout_start_year the reserved years
    # 2020-2025 would otherwise be evaluated as ordinary training folds (FR-11).
    reserved = reserved_years_in(f.year for f in folds)
    held = sorted({f.year for f in folds if f.is_holdout} | set(reserved))
    if held:
        if ledger is None:
            raise HoldoutLockedError(f"the holdout is locked: this run would evaluate {held[0]}-{held[-1]} "
                                     "without a finalize record")
        holdout_record = ledger.record_evaluation(cfg, held)     # also refuses without a finalize record
    fold_of = {int(t): f.name for f in folds for t in f.test}

    on_stage("fitting")
    fits = {f.name: fit_fold(periods, f, cfg) for f in folds}
    placebo = {f.name: fit_fold(periods, f, cfg, placebo_seed=cfg.seed + f.year) for f in folds} \
        if "B5" in strategies else {}

    on_stage("strategies")
    cache: dict = {}
    decisions: dict[str, list[Decision]] = {s: [] for s in strategies}
    for f in folds:
        for q in f.test:
            for s in strategies:
                fit = placebo[f.name] if s == "B5" else fits[f.name]
                decisions[s].append(decide(fit, s, int(q), cfg, cache))
    sims = {s: simulate(panel, periods, decisions[s], cfg, buy_and_hold=(s == "B1")) for s in strategies}
    # the same decisions with free trading: what the strategy earns before costs
    free = cfg.model_copy(update={"fee_bps": 0.0, "slippage_bps": 0.0})
    sims_free = {s: simulate(panel, periods, decisions[s], free, buy_and_hold=(s == "B1")) for s in strategies}

    on_stage("metrics")
    A = 252 / cfg.period
    res_strat = {}
    for s in strategies:
        sim = sims[s]
        res_strat[s] = {"name": strategy_name(s, cfg),
                        **performance(sim.returns, sim.equity, A, cfg.risk_free, sim.costs, sim.turnover)}
        before = performance(sims_free[s].returns, sims_free[s].equity, A, cfg.risk_free, 0.0, sims_free[s].turnover)
        res_strat[s]["before_costs"] = {k: before[k] for k in ("total_return", "annual_return", "sharpe")}
    if "B1" in strategies:
        b1 = sims["B1"].returns
        for s in strategies:
            wins = int((sims[s].returns > b1).sum())
            n = len(b1)
            res_strat[s]["outperformance_vs_B1"] = {"rate": wins / n, "wins": wins, "periods": n,
                                                    "p_value": binomial_p_value(wins, n) if s != "B1" else None}

    # forecast quality on decisions whose realized next state is valid (FR-13)
    scored = [i for i, d in enumerate(decisions["markov"]) if d.realized >= 0 and d.p is not None]
    realized = np.array([decisions["markov"][i].realized for i in scored])
    pi_ref = np.array([fits[fold_of[decisions["markov"][i].q]].model.pi for i in scored])
    bs_ref = brier_scores(pi_ref, realized)
    forecast = {"decisions_scored": len(scored), "reference": "order-0 distribution of each fold's training data",
                "brier_reference": float(bs_ref.mean())}
    bs_by = {}
    for s in [x for x in ("markov", "B4", "B5") if x in strategies]:
        Pm = np.array([decisions[s][i].p for i in scored])
        bs = brier_scores(Pm, realized)
        bs_by[s] = bs
        forecast[s] = {"brier": float(bs.mean()), "bss": brier_skill(bs, bs_ref), "log_score": log_score(Pm, realized)}
    persist = np.zeros((len(scored), cfg.n_states))
    for r_i, i in enumerate(scored):
        persist[r_i, decisions["markov"][i].context[-1]] = 1.0
    bs_p = brier_scores(persist, realized)
    forecast["persistence"] = {"brier": float(bs_p.mean()), "bss": brier_skill(bs_p, bs_ref)}

    on_stage("bootstrap")
    blk, B, seed = cfg.bootstrap_block, cfg.bootstrap_resamples, cfg.seed
    r_main = sims["markov"].returns
    diag = {"label": "Final evaluation on the holdout years only (FR-11)." if include_holdout else
                     "Development-period diagnostics on the training folds. The hypotheses H1-H5 are "
                     "evaluated once on the locked holdout (SRS Table 7); these numbers are not those results."}
    diag["sharpe_markov_ci"] = bootstrap_ci(lambda r: sharpe(r, A, cfg.risk_free), [r_main], blk, B, seed)
    for s in [x for x in ("B1", "B2", "B3", "B4", "B5") if x in strategies]:
        rb = sims[s].returns
        est = sharpe(r_main, A, cfg.risk_free) - sharpe(rb, A, cfg.risk_free)
        ci = bootstrap_ci(lambda a, b: sharpe(a, A, cfg.risk_free) - sharpe(b, A, cfg.risk_free), [r_main, rb], blk, B, seed)
        diag[f"sharpe_difference_vs_{s}"] = {"estimate": est, "ci95": ci}
    for s, bs in bs_by.items():
        est = brier_skill(bs, bs_ref)
        ci = bootstrap_ci(lambda a, b: brier_skill(a, b), [bs, bs_ref], blk, B, seed)
        diag[f"bss_{s}"] = {"estimate": est, "ci95": ci}

    last = folds[-1]
    markov_forecasts = [d.forecast for d in decisions["markov"] if d.forecast is not None]
    contexts = sorted(fits[last.name].model.counts[cfg.order].items(), key=lambda kv: -int(kv[1].sum()))
    chi = chi_square_report(fits[last.name].model)
    chi["fold"] = last.name
    for row in chi["contexts"]:
        row["context"] = context_name(row["context"], cfg)
    result = {
        "config_hash": cfg.config_hash(),
        "config": cfg.model_dump(mode="json"),
        "data": {"first_session": iso(panel, 0), "last_session": iso(panel, panel.T - 1), "sessions": panel.T,
                 "excluded_sessions": len(panel.report.excluded_sessions), "quality": panel.report.to_dict()},
        "folds": [f.describe(panel, periods) for f in folds],
        "support": {f.name: support_report(fits[f.name].model,
                                           [d.forecast for d in decisions["markov"]
                                            if d.forecast is not None and fold_of[d.q] == f.name])
                    for f in folds},
        "support_all_test_decisions": support_report(fits[last.name].model, markov_forecasts),
        "last_fold_chain": {
            "fold": last.name,
            "pi": {state_label(j, cfg.m, cfg.categories): float(p) for j, p in enumerate(fits[last.name].model.pi)},
            "contexts": [{"context": context_name(c, cfg), "n_c": int(a.sum()),
                          "p": {state_label(j, cfg.m, cfg.categories): float(x / a.sum()) for j, x in enumerate(a)}}
                         for c, a in contexts],
            "representative_returns": {state_label(j, cfg.m, cfg.categories): [float(x) for x in row]
                                       for j, row in enumerate(fits[last.name].R)},
            "boundaries": {sym: [float(x) for x in fits[last.name].bounds[a]] for a, sym in enumerate(cfg.symbols)},
        },
        "chi_square": chi,
        "strategies": res_strat,
        "forecast_quality": forecast,
        "diagnostics": diag,
        "series": {s: {"dates": sims[s].fill_dates, "equity": [float(x) for x in sims[s].equity[:-1]]}
                   for s in strategies},
        "decisions": [{"decision": iso(panel, panel_decision(d.q, cfg)),
                       "context": context_name(d.context, cfg),
                       "support": d.forecast.support if d.forecast else None,
                       "order_used": d.forecast.order_used if d.forecast else None,
                       "n_c": d.forecast.n_c if d.forecast else None,
                       "weights": None if d.allocation is None else [float(x) for x in d.allocation.weights],
                       "cash": None if d.allocation is None else float(d.allocation.cash),
                       "flag": d.flag}
                      for d in decisions["markov"]],
        "holdout": {"evaluated": include_holdout, "reserved_years_evaluated": reserved, "record": holdout_record,
                    "configurations_evaluated": holdout_record["configurations_evaluated"] if holdout_record else None,
                    "not_at_end": cfg.holdout_end_year < int(iso(panel, panel.T - 1)[:4])},
        "runtime_seconds": None,
    }
    if ledger is not None and not include_holdout:
        ledger.record_training(cfg)
    result["runtime_seconds"] = time.perf_counter() - t0
    return _json_safe(result)


def panel_decision(q: int, cfg: ExperimentConfig) -> int:
    return q * cfg.period - 1




def decision_table(panel: Panel, cfg: ExperimentConfig, strategy: str = "markov") -> dict[str, list[float] | None]:
    """Target weights of every test decision, keyed by decision date (used by leakage tests)."""
    periods = make_periods(panel, cfg.period)
    folds = make_folds(panel, periods, cfg)
    cache: dict = {}
    out = {}
    for f in folds:
        fit = fit_fold(periods, f, cfg, placebo_seed=cfg.seed + f.year if strategy == "B5" else None)
        for q in f.test:
            d = decide(fit, strategy, int(q), cfg, cache)
            out[iso(panel, periods.decision_session(int(q)))] = \
                None if d.allocation is None else [round(float(x), 12) for x in d.allocation.weights]
    return out
