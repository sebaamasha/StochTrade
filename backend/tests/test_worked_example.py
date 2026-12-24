"""SRS Section 3.5 end-to-end worked example: shared fixture for FR-06 to FR-10 (NFR-03)."""

from decimal import Decimal

import numpy as np
import pytest

from conftest import WE_CASH_COUNTS, WE_COUNTS, WE_PI, WE_R
from stochtrade.estimates import moments, regularise
from stochtrade.markov import chi_square_vs_order0
from stochtrade.optimize import allocate, max_sharpe_reference, tangency_closed_form
from stochtrade.rebalance import CostModel, rebalance

TABLE_21 = [0.0810, 0.0952, 0.1476, 0.1048, 0.1190, 0.1143, 0.1476, 0.1095, 0.0810]


@pytest.fixture(scope="module")
def main_case():
    p = WE_COUNTS / WE_COUNTS.sum()
    mu, S = moments(p, WE_R)
    S_reg, clipped = regularise(S)
    return p, mu, S, S_reg, clipped


def test_fr06e_probabilities_table_21(main_case):
    p = main_case[0]
    assert WE_COUNTS.sum() == 420
    np.testing.assert_allclose(np.round(p, 4), TABLE_21, atol=0)
    assert abs(p.sum() - 1) < 1e-12


def test_fr08c_moments_table_22(main_case):
    _, mu, S, S_reg, clipped = main_case
    np.testing.assert_allclose(np.round(mu * 100, 5), [0.04062, 0.01257])
    np.testing.assert_allclose(np.round(S * 1e4, 5), [[0.61614, -0.08031], [-0.08031, 0.26409]])
    mu0, S0 = moments(WE_PI, WE_R)
    np.testing.assert_allclose(np.round(mu0 * 100, 5), [0.02690, 0.00040])
    np.testing.assert_allclose(np.round(S0 * 1e4, 5), [[0.61488, -0.06622], [-0.06622, 0.26171]])
    # the ridge term does not change the printed values
    np.testing.assert_allclose(np.round(S_reg * 1e4, 5), np.round(S * 1e4, 5))
    assert not clipped


def test_fr09a_weights_equal_closed_form_tangency(main_case):
    _, mu, _, S_reg, _ = main_case
    a = allocate(mu, S_reg)
    np.testing.assert_allclose(a.weights, [0.5160, 0.4840], atol=1e-4)
    np.testing.assert_allclose(a.weights, tangency_closed_form(mu, S_reg), rtol=1e-9)   # NFR-03
    np.testing.assert_allclose(a.weights, max_sharpe_reference(mu, S_reg), atol=1e-6)   # independent solver
    assert a.binding == "gross" and a.scale == 1.0 and abs(a.cash) < 1e-12


def test_step4_expected_return_volatility_sharpe(main_case):
    _, mu, _, S_reg, _ = main_case
    a = allocate(mu, S_reg)
    assert round(a.expected_return * 100, 4) == 0.0270
    assert round(a.volatility * 100, 4) == 0.4311
    assert round(a.sharpe, 4) == 0.0627
    assert round(a.sharpe * np.sqrt(252), 3) == 0.996


def test_step5_amounts(main_case):
    _, mu, _, S_reg, _ = main_case
    w = allocate(mu, S_reg).weights
    assert [round(100_000 * x, 2) for x in w] == [51_601.81, 48_398.19]


def test_fr09b_cap_reduces_invested_share(main_case):
    _, mu, _, S_reg, _ = main_case
    a = allocate(mu, S_reg, cap=0.50)
    assert round(a.scale, 4) == 0.9690 and a.binding == "cap"
    assert [round(x * 100, 2) for x in a.weights] == [50.00, 46.90]
    assert round(a.cash * 100, 2) == 3.10
    assert [round(100_000 * x, 2) for x in a.weights] == [50_000.00, 46_895.82]
    assert round(100_000 * a.cash, 2) == 3_104.18
    np.testing.assert_allclose(a.direction, allocate(mu, S_reg).direction, rtol=1e-12)  # mix unchanged


def test_fr09c_cash_case_table_23():
    mu, S = moments(WE_CASH_COUNTS / 420, WE_R)
    np.testing.assert_allclose(np.round(mu * 100, 5), [-0.01929, -0.11976])
    a = allocate(mu, regularise(S)[0])
    assert a.cash == 1.0 and not a.weights.any()


def test_fr10a_rebalancing_table_24(main_case):
    _, mu, _, S_reg, _ = main_case
    w = allocate(mu, S_reg).weights
    assert [round(x * 101_000, 2) for x in w] == [52_117.83, 48_882.17]          # preliminary targets
    r = rebalance([58_000, 41_000], 2_000, w, CostModel(fee_bps=5, slippage_bps=5), band_points=2)
    assert r.traded == [True, True]
    assert r.reserve == Decimal("13.76")
    assert r.net_equity == Decimal("100986.24")
    assert r.values == [Decimal("52110.73"), Decimal("48875.50")]
    assert r.trades == [Decimal("-5889.27"), Decimal("7875.50")]
    assert r.cost == Decimal("13.77")
    assert r.cash == Decimal("0.00")
    assert r.equity_after == Decimal("100986.23") == Decimal("101000.00") - r.cost
    assert round(r.turnover * 100, 2) == 13.63
    assert [round(x * 100, 2) for x in r.weights_after()] == [51.60, 48.40]


def test_example_shows_computation_not_strength():
    stat, df, p = chi_square_vs_order0(WE_COUNTS, WE_PI)
    assert df == 8 and round(stat, 2) == 1.01 and p > 0.99
