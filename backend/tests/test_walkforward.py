"""FR-11 (walk-forward, purging, holdout lock), FR-05-B / FR-06-F / FR-11-C (no look-ahead), FR-12 baselines."""

import numpy as np
import pytest

from stochtrade.backtest import fit_fold, make_folds, simulate, decide
from stochtrade.config import ExperimentConfig
from stochtrade.data import Panel
from stochtrade.holdout import HoldoutLedger, HoldoutLockedError
from stochtrade.pipeline import decision_table, run_experiment
from stochtrade.states import CONTEXT_GAP, make_periods


def perturbed(panel: Panel, after_index: int, seed: int = 0) -> Panel:
    """Replace every price after a session with random values (keeps the panel valid)."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in ("open", "close", "adj_close", "adj_open"):
        arr = getattr(panel, name).copy()
        n = arr[after_index + 1:].shape
        arr[after_index + 1:] = rng.uniform(50, 150, n)
        out[name] = arr
    return Panel(panel.dates, panel.symbols, out["open"], out["close"], out["adj_close"], out["adj_open"],
                 panel.valid, panel.report)


def index_of(panel: Panel, date: str) -> int:
    return int(np.where(panel.dates == np.datetime64(date))[0][0])


def test_fr11a_table_25_reproduced(panel_2005_2025):
    cfg = ExperimentConfig(end=panel_2005_2025.dates[-1].astype(object))
    periods = make_periods(panel_2005_2025, 1)
    folds = {f.name: f.describe(panel_2005_2025, periods) for f in make_folds(panel_2005_2025, periods, cfg, include_holdout=True)}
    expected = {
        "fold 1": ("2005-01-04", "2012-12-27", ["2012-12-28", "2012-12-31"], "2013-01-02", "2013-12-31"),
        "fold 2": ("2005-01-04", "2013-12-27", ["2013-12-30", "2013-12-31"], "2014-01-02", "2014-12-31"),
        "fold 7": ("2005-01-04", "2018-12-27", ["2018-12-28", "2018-12-31"], "2019-01-02", "2019-12-31"),
        "holdout 2020": ("2005-01-04", "2019-12-27", ["2019-12-30", "2019-12-31"], "2020-01-02", "2020-12-31"),
    }
    for name, (tr0, tr1, purged, te0, te1) in expected.items():
        f = folds[name]
        assert (f["train_first"], f["train_last"], f["purged"], f["test_first"], f["test_last"]) == (tr0, tr1, purged, te0, te1)
        assert f["use"] == ("final evaluation" if name.startswith("holdout") else "model selection")
    for y in range(2015, 2019):                                       # folds 3-6: last two sessions purged
        f = next(v for v in folds.values() if v["year"] == y)
        assert len(f["purged"]) == 2
    # POC finding: with history ending 2025-12-31 (SRS Table 9), the decisions of 30 and 31 December 2025
    # are held into January 2026 and cannot be settled; they are reported, never evaluated with invented prices.
    assert folds["holdout 2025"]["test_last"] == "2025-12-29"
    assert folds["holdout 2025"]["unsettled_decisions"] == ["2025-12-30", "2025-12-31"]


def test_fr11b_fold1_contains_no_decision_of_28_or_31_december(panel2):
    cfg = ExperimentConfig()
    periods = make_periods(panel2, 1)
    f1 = make_folds(panel2, periods, cfg)[0]
    train_dates = {str(panel2.dates[periods.decision_session(int(q))]) for q in f1.train}
    assert "2012-12-28" not in train_dates and "2012-12-31" not in train_dates
    assert str(panel2.dates[periods.decision_session(int(f1.test[0]))]) == "2013-01-02"
    # the whole holding interval of every training decision ends before the first test session
    first_test = index_of(panel2, "2013-01-02")
    assert all(periods.end_session(int(q)) < first_test for q in f1.train)


@pytest.mark.parametrize("cut", ["2014-06-16", "2017-03-01"])
def test_fr11c_prices_after_a_decision_do_not_change_it(panel2, cut):
    cfg = ExperimentConfig(bootstrap_resamples=500)
    base = decision_table(panel2, cfg)
    i = index_of(panel2, cut)
    changed = decision_table(perturbed(panel2, i), cfg)
    for date, w in base.items():
        if date <= cut:
            assert changed[date] == w, date
    assert any(changed[d] != w for d, w in base.items() if d > cut)   # the perturbation did change later decisions


def test_prefix_invariance_truncated_history(panel3):
    cfg = ExperimentConfig(symbols=("SPY", "TLT", "GLD"))
    base = decision_table(panel3, cfg)
    i = index_of(panel3, "2016-09-30")
    short = decision_table(panel3.truncated(i), cfg)
    assert short and all(base[d] == w for d, w in short.items())


def test_fr05b_fr06f_training_estimates_ignore_later_prices(panel2):
    cfg = ExperimentConfig()
    periods = make_periods(panel2, 1)
    fold = make_folds(panel2, periods, cfg)[0]
    first_test = index_of(panel2, "2013-01-02")
    p2 = perturbed(panel2, first_test - 1)
    periods2 = make_periods(p2, 1)
    fold2 = make_folds(p2, periods2, cfg)[0]
    a, b = fit_fold(periods, fold, cfg), fit_fold(periods2, fold2, cfg)
    np.testing.assert_array_equal(a.bounds, b.bounds)
    assert a.model.counts[1].keys() == b.model.counts[1].keys()
    for ctx in a.model.counts[1]:
        np.testing.assert_array_equal(a.model.counts[1][ctx], b.model.counts[1][ctx])
    np.testing.assert_array_equal(a.R, b.R)


def test_fr11d_holdout_lock_and_repeated_exposure(panel_2005_2025, tmp_path):
    cfg = ExperimentConfig(end=panel_2005_2025.dates[-1].astype(object), bootstrap_resamples=500)
    ledger = HoldoutLedger(tmp_path / "ledger.json")
    with pytest.raises(HoldoutLockedError):
        run_experiment(panel_2005_2025, cfg, include_holdout=True, ledger=ledger)
    for s in (2, 3, 4, 5):                                # four configurations evaluated on the training folds
        ledger.record_training(cfg.model_copy(update={"categories": s}))
    first, second = ledger.finalize(cfg), ledger.finalize(cfg)
    assert not first["repeated_exposure"] and second["repeated_exposure"] and second["exposure_number"] == 2
    res = run_experiment(panel_2005_2025, cfg, include_holdout=True, ledger=ledger,
                         strategies=("markov", "B1", "B3"))
    assert res["holdout"]["evaluated"] and res["holdout"]["record"]["repeated_exposure"]
    assert res["holdout"]["configurations_evaluated"] == 4
    assert any(f["use"] == "final evaluation" for f in res["folds"])


def test_development_run_never_touches_the_holdout(panel_2005_2025):
    cfg = ExperimentConfig(end=panel_2005_2025.dates[-1].astype(object), bootstrap_resamples=500)
    periods = make_periods(panel_2005_2025, 1)
    folds = make_folds(panel_2005_2025, periods, cfg)
    assert [f.year for f in folds] == list(range(2013, 2020))
    first_holdout = index_of(panel_2005_2025, "2020-01-02")
    for f in folds:
        assert all(periods.end_session(int(q)) < first_holdout for q in f.train)


def test_fr11e_holdout_not_at_the_end(panel_2005_2025):
    cfg = ExperimentConfig(end=panel_2005_2025.dates[-1].astype(object), holdout_start_year=2015,
                           holdout_end_year=2016, bootstrap_resamples=500)
    periods = make_periods(panel_2005_2025, 1)
    folds = make_folds(panel_2005_2025, periods, cfg)
    assert 2015 not in [f.year for f in folds] and 2016 not in [f.year for f in folds]
    hs, he = index_of(panel_2005_2025, "2015-01-02"), index_of(panel_2005_2025, "2016-12-30")
    for f in folds:
        for q in f.train:
            ctx_first = periods.start[int(q) - cfg.order - CONTEXT_GAP]
            assert periods.end_session(int(q)) < hs or ctx_first > he        # no overlap at either boundary
    # the reserved years 2020-2025 stay locked, so the run itself uses the history up to 2019
    until_2019 = panel_2005_2025.truncated(index_of(panel_2005_2025, "2019-12-31"))
    res = run_experiment(until_2019, cfg, strategies=("markov", "B1"))
    assert res["holdout"]["not_at_end"] is True and res["holdout"]["reserved_years_evaluated"] == []


def test_fr12a_equal_weight_rebalanced_to_half_and_half(panel2):
    cfg = ExperimentConfig()
    periods = make_periods(panel2, 1)
    fold = make_folds(panel2, periods, cfg)[0]
    fit = fit_fold(periods, fold, cfg)
    decisions = [decide(fit, "B2", int(q), cfg, {}) for q in fold.test]
    sim = simulate(panel2, periods, decisions, cfg)
    for w in sim.weights:
        assert abs(w[0] - 0.5) < 0.02 + 1e-9         # never drifts beyond the band of 2 points
    assert any(abs(w[0] - 0.5) < 1e-6 for w in sim.weights[1:])   # rebalanced back to 50/50


def test_fr12b_b3_equals_markov_with_infinite_shrinkage(panel2):
    # tau = infinity is the limit lambda_c = 0; pydantic refuses non-finite input, so use a huge tau
    cfg = ExperimentConfig(shrinkage_tau=1e300)
    a, b = decision_table(panel2, cfg), decision_table(panel2, cfg, strategy="B3")
    for d in a:
        np.testing.assert_allclose(a[d], b[d], atol=1e-9)


def test_fr12c_placebo_is_reproducible_and_seed_dependent(panel2):
    cfg = ExperimentConfig()
    assert decision_table(panel2, cfg, "B5") == decision_table(panel2, cfg, "B5")
    other = decision_table(panel2, ExperimentConfig(seed=1), "B5")
    assert other != decision_table(panel2, cfg, "B5")


def test_fr12d_and_no_skill_sanity_on_random_data(panel2):
    res = run_experiment(panel2, ExperimentConfig(bootstrap_resamples=500))
    dates = {s: tuple(v["dates"]) for s, v in res["series"].items()}
    assert len(set(dates.values())) == 1                          # same decision dates for every strategy
    assert set(res["strategies"]) == {"markov", "B1", "B2", "B3", "B4", "B5"}
    # synthetic returns are independent over time, so no forecast may show skill: a leak would
    lo, hi = res["diagnostics"]["bss_markov"]["ci95"]
    assert lo < 0 < hi or abs(res["diagnostics"]["bss_markov"]["estimate"]) < 0.005
    lo5, hi5 = res["diagnostics"]["bss_B5"]["ci95"]
    assert lo5 < 0.005


@pytest.mark.parametrize("setting", [
    dict(holdout_start_year=2026, holdout_end_year=2030),        # moved past the data
    dict(holdout_start_year=2023),                               # shortened from the front
    dict(holdout_end_year=2022),                                 # shortened from the back
    dict(holdout_start_year=2015, holdout_end_year=2016),        # another segment
])
def test_moving_the_holdout_does_not_unlock_the_reserved_years(panel_2005_2025, tmp_path, setting):
    cfg = ExperimentConfig(end=panel_2005_2025.dates[-1].astype(object), bootstrap_resamples=500, **setting)
    ledger = HoldoutLedger(tmp_path / "ledger.json")
    with pytest.raises(HoldoutLockedError):
        run_experiment(panel_2005_2025, cfg, strategies=("markov", "B1"))
    with pytest.raises(HoldoutLockedError):
        run_experiment(panel_2005_2025, cfg, ledger=ledger, strategies=("markov", "B1"))
    assert ledger.evaluations() == []                            # nothing was evaluated


def test_reserved_years_are_recorded_after_a_finalize(panel_2005_2025, tmp_path):
    cfg = ExperimentConfig(end=panel_2005_2025.dates[-1].astype(object), bootstrap_resamples=500,
                           holdout_start_year=2024)
    ledger = HoldoutLedger(tmp_path / "ledger.json")
    for n in (100, 120):                                          # two configurations tried on the training folds
        ledger.record_training(ExperimentConfig(n_min=n))
    ledger.finalize(cfg)
    res = run_experiment(panel_2005_2025, cfg, ledger=ledger, strategies=("markov", "B1"))
    assert res["holdout"]["reserved_years_evaluated"] == [2020, 2021, 2022, 2023]
    assert res["holdout"]["record"]["configurations_evaluated"] == 2
    ev, = ledger.evaluations()
    assert ev["evaluated_years"] == [2020, 2023] and ev["repeated_exposure"] is False


def test_return_before_costs(panel2):
    paid = run_experiment(panel2, ExperimentConfig(), strategies=("markov", "B1"))
    free = run_experiment(panel2, ExperimentConfig(fee_bps=0, slippage_bps=0), strategies=("markov", "B1"))
    for s in ("markov", "B1"):
        assert paid["strategies"][s]["before_costs"]["annual_return"] == free["strategies"][s]["annual_return"]
        assert paid["strategies"][s]["before_costs"]["annual_return"] > paid["strategies"][s]["annual_return"]


def test_weekly_decisions_purging_and_no_look_ahead(panel2):
    cfg = ExperimentConfig(period=5, categories=2)
    periods = make_periods(panel2, 5)
    for f in make_folds(panel2, periods, cfg):
        first_test = int(np.where(panel2.dates.astype("datetime64[Y]") == np.datetime64(str(f.year)))[0][0])
        assert all(periods.end_session(int(q)) < first_test for q in f.train)
        assert 45 <= len(f.test) <= 52
    base = decision_table(panel2, cfg)
    cut = "2016-06-30"
    changed = decision_table(perturbed(panel2, index_of(panel2, cut)), cfg)
    assert all(changed[d] == w for d, w in base.items() if d <= cut)
    assert any(changed[d] != w for d, w in base.items() if d > cut)
