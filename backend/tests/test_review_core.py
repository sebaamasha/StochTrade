"""Regression tests of the independent review, research core. Each failed before its fix (synthetic prices only)."""

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from stochtrade.backtest import Decision, decide, fit_fold, make_folds, simulate
from stochtrade.config import ExperimentConfig
from stochtrade.data import Panel, SyntheticProvider, build_panel
from stochtrade.holdout import HoldoutLedger, HoldoutLockedError
from stochtrade.markov import ChainModel
from stochtrade.metrics import bootstrap_ci, sharpe
from stochtrade.pipeline import decision_table, run_experiment
from stochtrade.states import make_periods

END = dt.date(2025, 12, 31)
FAST = ("markov", "B1")
SHORT = dict(end=dt.date(2011, 12, 31), first_test_year=2008, bootstrap_resamples=500)


@pytest.fixture(scope="module")
def short_prices():
    return SyntheticProvider(seed=21).fetch(["SPY", "TLT"], dt.date(2005, 1, 3), SHORT["end"])


@pytest.fixture(scope="module")
def short_panel(short_prices):
    return build_panel(short_prices, ("SPY", "TLT"))


def index_of(panel: Panel, date: str) -> int:
    return int(np.where(panel.dates == np.datetime64(date))[0][0])


# ------------------------------------------------------------------ C1: holdout metrics on the holdout only
def test_c1_holdout_run_reports_the_holdout_years_only(panel_2005_2025, tmp_path):
    cfg = ExperimentConfig(end=END, bootstrap_resamples=500)
    ledger = HoldoutLedger(tmp_path / "ledger.json")
    ledger.finalize(cfg)
    res = run_experiment(panel_2005_2025, cfg, include_holdout=True, ledger=ledger, strategies=FAST)
    assert [f["year"] for f in res["folds"]] == list(range(2020, 2026))
    dates = res["series"]["markov"]["dates"]
    assert dates[0] == "2020-01-03"                           # fill of the first holdout decision (2020-01-02)
    n = sum(f["test_decisions"] for f in res["folds"])
    assert res["strategies"]["markov"]["periods"] == res["strategies"]["B1"]["periods"] == n == len(dates)
    assert res["forecast_quality"]["decisions_scored"] == n
    assert res["series"]["B1"]["equity"][0] == cfg.budget     # the simulation starts in the holdout
    assert "training folds" not in res["diagnostics"]["label"]


# ------------------------------------------------------------------ C2: ledger, hash, counted configurations
def test_c2_config_hash_ignores_the_name():
    assert ExperimentConfig(name="a").config_hash() == ExperimentConfig(name="b").config_hash()
    assert ExperimentConfig(name="a").config_hash() != ExperimentConfig(name="a", seed=1).config_hash()


def test_c2_every_evaluation_is_recorded_and_configurations_are_counted(short_panel, tmp_path):
    ledger = HoldoutLedger(tmp_path / "ledger.json")
    base = dict(SHORT, holdout_start_year=2010, holdout_end_year=2011)
    cfg, other = ExperimentConfig(**base), ExperimentConfig(**base, categories=2)
    for c in (cfg, other, ExperimentConfig(**base, name="renamed copy of the first")):
        run_experiment(short_panel, c, ledger=ledger, strategies=FAST)
    with pytest.raises(HoldoutLockedError):
        run_experiment(short_panel, cfg, include_holdout=True, ledger=ledger, strategies=FAST)
    assert ledger.evaluations() == []                                   # a refused attempt is not an evaluation

    assert ledger.finalize(cfg)["configurations_evaluated"] == 2        # distinct configurations, not runs or names
    first, again = (run_experiment(short_panel, cfg, include_holdout=True, ledger=ledger, strategies=FAST)["holdout"]
                    for _ in range(2))
    assert first["configurations_evaluated"] == again["configurations_evaluated"] == 2
    assert not first["record"]["repeated_exposure"] and first["record"]["exposure_number"] == 1
    assert again["record"]["repeated_exposure"] and again["record"]["exposure_number"] == 2
    assert len(ledger.evaluations()) == 2

    ledger.finalize(other)                                              # the same years seen by another configuration
    third = run_experiment(short_panel, other, include_holdout=True, ledger=ledger, strategies=FAST)["holdout"]
    assert third["record"]["repeated_exposure"] and third["record"]["exposure_number"] == 3
    assert HoldoutLedger(ledger.path).evaluations() == ledger.evaluations()    # persisted


def test_c2_configuration_count_cannot_be_typed(short_panel, tmp_path):
    ledger = HoldoutLedger(tmp_path / "ledger.json")
    with pytest.raises(TypeError):
        ledger.finalize(ExperimentConfig(), configurations_evaluated=1)
    with pytest.raises(TypeError):
        run_experiment(short_panel, ExperimentConfig(**SHORT), configurations_evaluated=1)


def test_c2_concurrent_ledger_writes_are_not_lost(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    ledger = HoldoutLedger(tmp_path / "ledger.json")
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda i: ledger.record_training(ExperimentConfig(seed=i)), range(40)))
    assert ledger.configurations_evaluated() == 40


# ------------------------------------------------------------------ M3: holdout in the middle of the history
MIDDLE = dict(SHORT, holdout_start_year=2009, holdout_end_year=2009)


def scaled(panel: Panel, factor: np.ndarray) -> Panel:
    """The same panel with every price of session i multiplied by factor[i]."""
    f = factor[:, None]
    return Panel(panel.dates, panel.symbols, panel.open * f, panel.close * f, panel.adj_close * f,
                 panel.adj_open * f, panel.valid, panel.report)


def test_m3_periods_on_both_sides_of_the_holdout_are_not_joined(short_panel):
    cfg = ExperimentConfig(**MIDDLE)
    jump = np.ones(short_panel.T)
    jump[index_of(short_panel, "2009-07-01"):] = 3.0            # prices triple inside the holdout
    a = run_experiment(short_panel, cfg, strategies=("markov", "B1", "B2"))
    b = run_experiment(scaled(short_panel, jump), cfg, strategies=("markov", "B1", "B2"))
    assert [f["year"] for f in a["folds"]] == [2008, 2010, 2011]
    for s in a["strategies"]:
        np.testing.assert_allclose(a["series"][s]["equity"], b["series"][s]["equity"], rtol=1e-6)
    spy, dates = short_panel.adj_open[:, 0], a["series"]["B1"]["dates"]
    eq = a["series"]["B1"]["equity"]
    i = next(i for i, d in enumerate(dates) if d >= "2010")     # first fill after the holdout
    last = index_of(short_panel, dates[i - 1])                  # the last period before it ends one session later
    assert eq[i] / eq[i - 1] == pytest.approx(spy[last + 1] / spy[last], rel=1e-6)   # up to a cent of cash


def test_m3_placebo_does_not_train_on_holdout_prices(short_panel):
    cfg = ExperimentConfig(**MIDDLE)
    noise = np.ones(short_panel.T)
    i, j = index_of(short_panel, "2009-02-02"), index_of(short_panel, "2009-11-30")
    noise[i:j] = np.random.default_rng(0).uniform(0.5, 1.5, j - i)
    assert decision_table(scaled(short_panel, noise), cfg, "B5") == decision_table(short_panel, cfg, "B5")


# ------------------------------------------------------------------ M1: a missing session
def without(prices, *days):
    return prices[~((prices["symbol"] == "TLT") & prices["date"].isin([np.datetime64(d) for d in days]))]


def buy_and_hold(panel: Panel, cfg: ExperimentConfig):
    periods = make_periods(panel, cfg.period)
    fold = make_folds(panel, periods, cfg)[0]
    fit = fit_fold(periods, fold, cfg)
    return simulate(panel, periods, [decide(fit, "B1", int(q), cfg, {}) for q in fold.test], cfg, buy_and_hold=True)


@pytest.mark.parametrize("period", [1, 5])
def test_m1_missing_session_keeps_the_return_around_it(short_prices, short_panel, period):
    cfg = ExperimentConfig(**SHORT, period=period, fee_bps=0, slippage_bps=0)
    full = buy_and_hold(short_panel, cfg)
    day = full.fill_dates[len(full.fill_dates) // 2]            # a session on which the portfolio is marked
    gap = buy_and_hold(build_panel(without(short_prices, day), ("SPY", "TLT")), cfg)
    assert gap.fill_dates == full.fill_dates and np.isfinite(gap.equity).all()
    assert gap.equity[-1] == pytest.approx(full.equity[-1], rel=1e-9)
    i = full.fill_dates.index(day)
    np.testing.assert_allclose(np.delete(gap.equity, i), np.delete(full.equity, i), rtol=1e-9)


def test_m1_cash_interest_is_earned_over_a_missing_session(short_prices, short_panel):
    cfg = ExperimentConfig(**SHORT, risk_free=0.0001, gross=0.5)
    def cash_only(panel):
        periods = make_periods(panel, 1)
        fold = make_folds(panel, periods, cfg)[0]
        keep = [Decision(int(q), None, None, None, None, -1) for q in fold.test]
        return simulate(panel, periods, keep, cfg)
    full, gap = cash_only(short_panel), cash_only(build_panel(without(short_prices, "2008-06-02"), ("SPY", "TLT")))
    np.testing.assert_allclose(gap.equity, full.equity, rtol=1e-12)


def test_m1_first_fill_and_last_end_missing(short_prices, short_panel):
    cfg = ExperimentConfig(**SHORT, fee_bps=0, slippage_bps=0)
    full = buy_and_hold(short_panel, cfg)
    first, end = full.fill_dates[0], "2009-01-05"               # 2009-01-05 settles the last decision of 2008
    late = buy_and_hold(build_panel(without(short_prices, first), ("SPY", "TLT")), cfg)
    assert late.trades == 1 and late.equity[-1] / late.equity[1] == pytest.approx(full.equity[-1] / full.equity[1], rel=1e-6)
    open_end = buy_and_hold(build_panel(without(short_prices, end), ("SPY", "TLT")), cfg)
    assert open_end.equity[-1] == pytest.approx(full.equity[-2], rel=1e-9)     # the last valid price, never a later one


# ------------------------------------------------------------------ M5: a huge Markov order
def finishes(code: str, seconds: int = 60) -> str:
    """Run code in another process, so that a computation that freezes fails the test instead of blocking it."""
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=seconds)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_m5_preview_of_a_huge_order_is_immediate():
    finishes("""
import json
from stochtrade.config import ExperimentConfig, feasibility
for k in (40, 1000, 10**9, 10**300, 10**4000):
    f = feasibility(ExperimentConfig(order=k), 5290)
    assert f["contexts"] is None and f["warning"] and f["expected_per_context"] == 0
    assert f["contexts_formula"] == f"3^(2 x {k})"
    json.dumps(f, allow_nan=False)
f = feasibility(ExperimentConfig(order=2), 5290)
assert f["contexts"] == 81 and f["contexts_formula"] == "3^(2 x 2)"
""")


def test_m5_run_with_a_huge_order_ends_with_a_readable_reason():
    finishes("""
import datetime as dt
from stochtrade.config import ExperimentConfig
from stochtrade.data import SyntheticProvider, build_panel
from stochtrade.pipeline import run_experiment
panel = build_panel(SyntheticProvider().fetch(["SPY", "TLT"], dt.date(2005, 1, 3), dt.date(2009, 12, 31)), ("SPY", "TLT"))
for k in (5000, 10**9, 10**300):
    try:
        run_experiment(panel, ExperimentConfig(end=dt.date(2009, 12, 31), first_test_year=2009, order=k))
    except ValueError as e:
        assert "order" in str(e), e
    else:
        raise AssertionError("expected no test folds")
""")


def test_m5_large_feasible_order_completes_and_can_be_stored():
    # order 400 on five years: the possible contexts (9^400) cannot be enumerated, the observed ones can
    finishes("""
import datetime as dt, json
from stochtrade.config import ExperimentConfig
from stochtrade.data import SyntheticProvider, build_panel
from stochtrade.pipeline import run_experiment
panel = build_panel(SyntheticProvider().fetch(["SPY", "TLT"], dt.date(2005, 1, 3), dt.date(2009, 12, 31)), ("SPY", "TLT"))
cfg = ExperimentConfig(end=dt.date(2009, 12, 31), first_test_year=2009, order=400, bootstrap_resamples=500)
r = run_experiment(panel, cfg, strategies=("markov", "B1", "B4", "B5"))
assert r["support_all_test_decisions"]["possible_contexts"] is None
assert max(d["order_used"] for d in r["decisions"]) < 5
json.dumps(r["support_all_test_decisions"])
""")


def test_m5_fit_does_not_depend_on_the_order_being_small():
    finishes("""
import numpy as np
from stochtrade.markov import ChainModel
k = n = 600                                        # small on purpose: the old fit stored n x k contexts of up to k states
seq = tuple(int(x) for x in np.random.default_rng(0).integers(0, 9, k + n))
pairs = [(seq[i:i + k], seq[i + k]) for i in range(n)]
model = ChainModel.fit(pairs, 9, k)
assert sum(len(v) for v in model.counts.values()) <= n
assert model.predict(pairs[-1][0]).order_used == 1 and model.N == n
""", seconds=30)


@pytest.mark.parametrize("n_states,k", [(2, 6), (3, 3), (9, 2), (4, 1)])
def test_m5_backoff_equals_direct_counting(n_states, k):
    """The faster back-off gives exactly the counts of the definition, for every order."""
    rng = np.random.default_rng(k)
    seq = rng.integers(0, n_states, 1500).tolist()
    pairs = [(tuple(seq[i:i + k]), seq[i + k]) for i in range(len(seq) - k)]
    model = ChainModel.fit(pairs, n_states, k, n_min=100, n_floor=30)
    for ctx in {p[0] for p in pairs[:300]} | {tuple(rng.integers(0, n_states, k).tolist()) for _ in range(50)}:
        f = model.predict(ctx)
        order, n, p = 0, len(pairs), np.bincount([j for _, j in pairs], minlength=n_states) / len(pairs)
        for q in range(k, 0, -1):
            nxt = [j for c, j in pairs if c[k - q:] == ctx[k - q:]]
            assert model.n_c(ctx[k - q:]) == len(nxt)
            if len(nxt) >= 30:
                order, n, p = q, len(nxt), np.bincount(nxt, minlength=n_states) / len(nxt)
                break
        assert (f.order_used, f.n_used) == (order, n)
        np.testing.assert_array_equal(f.p, p)


# ------------------------------------------------------------------ M9: a strategy that stays in cash
def falling(panel: Panel) -> Panel:
    """Every asset loses about 1% a session, so no expected excess return is ever positive."""
    return scaled(panel, 0.99 ** np.arange(panel.T))


@pytest.mark.parametrize("risk_free", [0.0, 0.0001])
def test_m9_all_cash_strategy_completes(short_panel, risk_free):
    cfg = ExperimentConfig(**SHORT, risk_free=risk_free)
    res = run_experiment(falling(short_panel), cfg, strategies=("markov", "B1", "B3"))
    assert all(d["cash"] == 1.0 for d in res["decisions"])
    m, dg = res["strategies"]["markov"], res["diagnostics"]
    assert m["sharpe"] is None and m["turnover_total"] == 0       # no variance: the Sharpe ratio is not defined
    assert m["total_return"] == pytest.approx((1 + risk_free) ** m["periods"] - 1, rel=1e-6)
    assert list(dg["sharpe_markov_ci"]) == [None, None]
    assert dg["sharpe_difference_vs_B1"]["estimate"] is None and res["strategies"]["B1"]["sharpe"] < 0
    assert dg["bss_markov"]["ci95"][0] is not None                 # the forecast is still scored
    json.dumps(res, allow_nan=False)                              # NaN is not JSON: the API could not return it


def test_m9_bootstrap_without_a_defined_value():
    flat = np.zeros(50)
    assert np.isnan(bootstrap_ci(lambda r: sharpe(r, 252), [flat], 5, 500, seed=1)).all()
    assert np.isnan(sharpe(np.full(300, 0.0001) + 1e-16 * np.arange(300), 252, 0.0001))    # rounding is not risk


# ------------------------------------------------------------------ minor findings
@pytest.mark.parametrize("field,allowed,refused", [
    ("band_points", (0, 10), (-0.1, 10.01)),
    ("bootstrap_resamples", (500, 2000), (0, 499)),
    ("bootstrap_block", (1, 300), (0,)),
    ("cap", (0.01, 1.0, None), (0.0099, 1.01)),
    ("risk_free", (0, 0.02), (-0.001,)),
    ("shrinkage_tau", (None, 0, 50), (-1,)),
    ("start", ("2005-01-03",), ("2005-01-02", "1999-01-01")),
    ("period", (1, 63), (0, 64)), ("categories", (2, 5), (1, 6)), ("gross", (1.0,), (1.01,)),
    ("fee_bps", (0, 100), (-1, 101)), ("slippage_bps", (0, 100), (-1, 101)),
])
def test_table_19_limits(field, allowed, refused):
    for v in allowed:
        ExperimentConfig(**{field: v})
    for v in refused:
        with pytest.raises(ValidationError):
            ExperimentConfig(**{field: v})


def test_table_19_floor_is_strictly_below_minimum_support():
    ExperimentConfig(n_min=31, n_floor=30)
    with pytest.raises(ValidationError, match="n_floor"):
        ExperimentConfig(n_min=30, n_floor=30)


def test_shrinkage_zero_means_off():
    assert ExperimentConfig(shrinkage_tau=0) == ExperimentConfig()


def test_b4_uses_the_chosen_estimator(short_panel):
    periods = make_periods(short_panel, 1)
    for name, estimate in (("mean", np.mean), ("median", np.median)):
        cfg = ExperimentConfig(**SHORT, estimator=name)
        fold = make_folds(short_panel, periods, cfg)[0]
        fit = fit_fold(periods, fold, cfg)
        for a in range(2):
            r, c = periods.returns[fold.train, a], fit.categories[fold.train, a]
            np.testing.assert_allclose(fit.asset_models[a][1], [estimate(r[c == i]) for i in range(3)], rtol=1e-12)


def test_b1_is_named_after_the_asset_it_holds(short_prices, short_panel):
    prices = short_prices.replace({"symbol": {"SPY": "QQQ"}})
    res = run_experiment(build_panel(prices, ("QQQ", "TLT")), ExperimentConfig(**SHORT, symbols=("QQQ", "TLT")), strategies=FAST)
    assert res["strategies"]["B1"]["name"] == "B1 buy-and-hold QQQ"
    res = run_experiment(short_panel, ExperimentConfig(**SHORT), strategies=FAST)
    assert res["strategies"]["B1"]["name"] == "B1 buy-and-hold SPY"
