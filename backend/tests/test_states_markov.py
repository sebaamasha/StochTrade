"""FR-05 (states), FR-06 (transition model) and FR-07 (support and back-off)."""

import numpy as np
import pytest

from stochtrade.config import ExperimentConfig, state_label
from stochtrade.data import Panel, QualityReport
from stochtrade.markov import (LOW_SUPPORT, SUPPORTED, UNSUPPORTED, ChainModel, support_class, support_report,
                               wilson_interval)
from stochtrade.pipeline import decision_table
from stochtrade.states import (assign_categories, context_at, joint_codes, make_periods, open_to_close_returns,
                               simple_from_log, transitions_from_sequence)

L, M, H = 0, 1, 2


def code(a, b, s=3):
    return a * s + b


def test_fr05a_quantile_categories():
    cats = assign_categories(np.array([-0.0032, -0.0031, 0.0041, 0.0042]), np.array([-0.0031, 0.0042]))
    assert cats.tolist() == [L, M, M, H]


def test_fr05f_fixed_thresholds():
    assert assign_categories(np.array([-0.0060, 0.0, 0.0050]), np.array([-0.005, 0.005])).tolist() == [L, M, H]


def test_fr05e_state_and_holding_returns():
    # sessions t, t+1, t+2: open 100.00 and close 101.00 at t+1, open 100.50 at t+2 (adjusted = unadjusted)
    o = np.array([[99.0], [100.00], [100.50]])
    c = np.array([[99.5], [101.00], [100.80]])
    panel = Panel(np.array(["2020-01-02", "2020-01-03", "2020-01-06"], dtype="datetime64[D]"), ("SPY",),
                  o, c, c, o, np.ones(3, bool), QualityReport())
    periods = make_periods(panel, 1)
    q = 1                                               # held period of the decision at the close of t
    assert periods.decision_session(q) == 0 and periods.fill_session(q) == 1
    assert periods.returns[q, 0] == pytest.approx(0.005)                     # state = holding (open-to-open)
    assert open_to_close_returns(panel, periods)[q] == pytest.approx(0.01)   # open-to-close


def test_fr05c_joint_state_and_context():
    hl, mh = code(H, L), code(M, H)
    assert state_label(hl, 2, 3) == "HL"
    assert joint_codes(np.array([[H, L]]), 3).tolist() == [hl]
    seq = np.array([hl, mh, code(L, L)])
    assert context_at(seq, 2, k=2, gap=0) == (hl, mh)
    broken = np.array([hl, -1, mh, code(L, L)])            # an excluded period between the two states
    assert context_at(broken, 3, k=2, gap=0) is None
    assert all((hl, mh) != ctx for ctx, _ in transitions_from_sequence(broken.tolist(), 2))


def test_fr05d_log_returns_converted_per_observation():
    simple = simple_from_log(np.log([1.10, 0.90]))
    assert simple.mean() == pytest.approx(0.0, abs=1e-12)


def test_fr06a_counts_and_frequencies():
    pairs = [((code(H, L),), code(H, M))] * 3 + [((code(H, L),), code(L, H))]
    model = ChainModel.fit(pairs, 9, 1)
    counts = model.counts[1][(code(H, L),)]
    assert counts[code(H, M)] == 3 and counts[code(L, H)] == 1 and counts.sum() == 4
    p = model.empirical((code(H, L),))
    assert p[code(H, M)] == 0.75 and p[code(L, H)] == 0.25 and np.count_nonzero(p) == 2


def test_fr06b_sequence_counts_and_order0():
    MM, LH, HL = code(M, M), code(L, H), code(H, L)
    seq = [MM, LH, HL, LH, MM, LH, HL, MM]
    model = ChainModel.fit(transitions_from_sequence(seq, 1), 9, 1)
    assert model.N == 7
    assert round(model.pi[LH], 5) == 0.42857 and round(model.pi[HL], 5) == round(model.pi[MM], 5) == 0.28571
    assert np.count_nonzero(model.pi) == 3
    p = model.empirical((LH,))
    assert round(p[HL], 5) == 0.66667 and round(p[MM], 5) == 0.33333 and np.count_nonzero(p) == 2


def test_fr06c_distributions_sum_to_one(panel3):
    cfg = ExperimentConfig(symbols=("SPY", "TLT", "GLD"))
    from stochtrade.backtest import fit_fold, make_folds
    periods = make_periods(panel3, 1)
    fit = fit_fold(periods, make_folds(panel3, periods, cfg)[0], cfg)
    for ctx in fit.model.counts[1]:
        assert abs(fit.model.empirical(ctx).sum() - 1) < 1e-12
    assert abs(fit.model.pi.sum() - 1) < 1e-12


def test_fr06d_unseen_context_backs_off():
    model = ChainModel.fit([((0,), 1)] * 50, 9, 1)
    assert model.empirical((5,)) is None
    f = model.predict((5,))
    assert f.n_c == 0 and f.order_used == 0 and f.support == UNSUPPORTED
    np.testing.assert_array_equal(f.p, model.pi)


def test_fr07a_support_classes():
    assert [support_class(n, 100, 30) for n in (29, 30, 99, 100)] == [UNSUPPORTED, LOW_SUPPORT, LOW_SUPPORT, SUPPORTED]


def test_fr07b_unsupported_context_uses_order0_and_is_flagged(panel2):
    strict = ExperimentConfig(n_min=100_000, n_floor=100_000)
    from stochtrade.backtest import decide, fit_fold, make_folds
    periods = make_periods(panel2, 1)
    fold = make_folds(panel2, periods, strict)[0]
    fit = fit_fold(periods, fold, strict)
    d = decide(fit, "markov", int(fold.test[5]), strict, {})
    assert d.forecast.order_used == 0 and d.flag == "back-off to order 0"
    np.testing.assert_array_equal(d.forecast.p, fit.model.pi)
    # with every context unsupported the strategy equals the optimizer without states (B3)
    assert decision_table(panel2, strict) == decision_table(panel2, strict, strategy="B3")


def test_backoff_to_lower_order_before_order0():
    pairs = [((1, 0), 3)] * 40 + [((2, 0), 4)] * 10                 # order-1 context (0,) has 50 transitions
    model = ChainModel.fit(pairs, 9, 2, n_min=100, n_floor=30)
    f = model.predict((2, 0))                                         # full context: 10 -> unsupported
    assert f.support == UNSUPPORTED and f.order_used == 1 and f.n_used == 50


def test_fr07c_support_report_hand_calculation():
    pairs = [((0,), 1)] * 120 + [((1,), 2)] * 60 + [((2,), 0)] * 10
    model = ChainModel.fit(pairs, 3, 1, n_min=100, n_floor=30)
    forecasts = [model.predict((0,))] * 6 + [model.predict((1,))] * 3 + [model.predict((2,))]
    rep = support_report(model, forecasts)
    assert rep["observed_contexts"] == 3 and rep["support_min"] == 10 and rep["support_median"] == 60
    assert rep["share_contexts_below_n_min"] == pytest.approx(2 / 3)
    assert rep["share_decisions_low_support"] == pytest.approx(0.3)
    assert rep["share_decisions_unsupported"] == pytest.approx(0.1)
    assert rep["backoff_events"] == 1


def test_wilson_interval_known_value():
    lo, hi = wilson_interval(5, 10)
    assert round(lo, 4) == 0.2366 and round(hi, 4) == 0.7634


def test_chi_square_report_separates_dependent_from_independent_states():
    from scipy import stats

    from stochtrade.markov import chi_square_report

    table = np.array([[60, 40], [30, 70]])
    pairs = [((c,), j) for c in range(2) for j in range(2) for _ in range(table[c, j])]
    rep = chi_square_report(ChainModel.fit(pairs, 2, 1))
    ref = stats.chi2_contingency(table, correction=False)
    assert rep["overall"]["statistic"] == pytest.approx(ref.statistic) and rep["overall"]["df"] == ref.dof
    assert rep["overall"]["p_value"] == pytest.approx(ref.pvalue) and rep["overall"]["p_value"] < 0.001
    assert all(r["p_value"] <= r["p_value_holm"] <= 1 for r in rep["contexts"])
    same = [((c,), j) for c in range(2) for j in range(2) for _ in range(50)]
    assert chi_square_report(ChainModel.fit(same, 2, 1))["overall"]["p_value"] == pytest.approx(1.0)
