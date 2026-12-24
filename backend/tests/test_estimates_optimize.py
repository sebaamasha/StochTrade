"""FR-08 (estimates) and FR-09 (optimization)."""

import numpy as np
import pytest
from pydantic import ValidationError

from stochtrade.config import ExperimentConfig
from stochtrade.estimates import moments, pseudo_mode, regularise, representative_returns, shrink
from stochtrade.optimize import allocate, max_sharpe_reference, tangency_closed_form


def test_fr08a_representative_return_mean():
    states = np.array([4] * 5)
    H = np.array([[0.01, 0.0], [0.02, 0.001], [0.03, -0.001], [0.02, 0.0], [0.02, 0.0]])
    R = representative_returns(states, H, s=3)
    np.testing.assert_allclose(R[4], [0.02, 0.0], atol=1e-15)


def test_fr08a_three_observation_example_uses_category_fallback_rule():
    # the SRS example has three periods; with fewer than 5 occurrences the category estimate is used,
    # and here every period of each asset's category is one of the three, so the result is the same
    states = np.array([4, 4, 4])
    H = np.array([[0.01, 0.0], [0.02, 0.001], [0.03, -0.001]])
    np.testing.assert_allclose(representative_returns(states, H, s=3)[4], [0.02, 0.0], atol=1e-15)


def test_fr08b_conditional_mean():
    mu, _ = moments(np.array([0.75, 0.25]), np.array([[0.02, 0.0], [-0.02, 0.04]]))
    np.testing.assert_allclose(mu, [0.01, 0.01], atol=1e-15)


def test_fr08d_singular_covariance_becomes_positive_definite():
    R = np.array([[0.01, 0.02, -0.01], [-0.01, 0.0, 0.02]])   # m = 3, two observed next states
    _, S = moments(np.array([0.5, 0.5]), R)
    assert np.linalg.eigvalsh(S).min() < 1e-15
    S_reg, _ = regularise(S)
    assert np.linalg.eigvalsh(S_reg).min() > 0


def test_regularise_clips_negative_eigenvalues():
    S = np.array([[1.0, 2.0], [2.0, 1.0]])                    # eigenvalues 3 and -1
    S_reg, clipped = regularise(S)
    assert clipped and np.linalg.eigvalsh(S_reg).min() > 0


def test_fr08f_mean_versus_median():
    states = np.zeros(5, int)
    H = np.array([[-0.01], [0.0], [0.005], [0.01], [0.10]])
    assert representative_returns(states, H, s=2, estimator="mean")[0, 0] == pytest.approx(0.021)
    assert representative_returns(states, H, s=2, estimator="median")[0, 0] == pytest.approx(0.005)


def test_pseudo_mode_finds_the_densest_region():
    x = np.concatenate([np.full(50, 0.01), np.linspace(-0.05, 0.05, 20)])
    assert abs(pseudo_mode(x) - 0.01) < 0.01


def test_shrinkage_off_by_default_and_full_at_infinite_tau():
    mu, S, mu0, S0 = np.array([1.0]), np.eye(1), np.array([0.0]), 2 * np.eye(1)
    assert shrink(mu, S, mu0, S0, 100, None)[2] == 1.0
    m2, S2, lam = shrink(mu, S, mu0, S0, 100, float("inf"))
    assert lam == 0.0 and m2[0] == 0.0 and S2[0, 0] == 2.0
    assert shrink(mu, S, mu0, S0, 100, 100.0)[2] == 0.5


def test_fr09d_four_equally_likely_states():
    R = np.array([[0.01, 0.0], [0.01, 0.04], [0.03, 0.0], [0.03, 0.04]])
    mu, S = moments(np.full(4, 0.25), R)
    np.testing.assert_allclose(mu, [0.02, 0.02], atol=1e-15)
    np.testing.assert_allclose(np.sqrt(np.diag(S)), [0.01, 0.02], atol=1e-15)
    assert abs(S[0, 1]) < 1e-18
    a = allocate(mu, regularise(S)[0], cap=0.80)
    np.testing.assert_allclose(a.weights, [0.80, 0.20], atol=1e-9)
    assert [round(10_000 * w, 2) for w in a.weights] == [8_000.00, 2_000.00]


def test_fr09e_cap_leaves_cash():
    a = allocate(np.array([0.01, 0.01]), np.eye(2) * 1e-4, gross=1.0, cap=0.40)
    np.testing.assert_allclose(a.weights, [0.40, 0.40], atol=1e-9)
    assert a.cash == pytest.approx(0.20)


def test_fr09f_random_fixtures_match_grid_search():
    rng = np.random.default_rng(1)
    grid = np.linspace(0, 1, 100_001)
    for _ in range(60):
        e = rng.normal(0.0005, 0.001, 2)
        A = rng.normal(0, 0.01, (2, 2))
        S = A @ A.T + np.eye(2) * 1e-5
        a = allocate(e, S)
        if not np.any(e > 0):
            assert a.cash == 1.0
            continue
        W = np.column_stack([grid, 1 - grid])
        sharpe = (W @ e) / np.sqrt(np.einsum("ij,jk,ik->i", W, S, W))
        best = W[np.argmax(sharpe)]
        np.testing.assert_allclose(a.weights, best, atol=1e-4)
        np.testing.assert_allclose(a.weights, max_sharpe_reference(e, S), atol=1e-4)


def test_interior_solution_equals_tangency_to_relative_1e9():
    e = np.array([0.0004, 0.0002, 0.0003])
    S = np.array([[4e-5, 1e-5, 0], [1e-5, 2e-5, 0], [0, 0, 3e-5]])
    np.testing.assert_allclose(allocate(e, S).weights, tangency_closed_form(e, S), rtol=1e-9)


def test_fr09g_gross_above_100_percent_rejected():
    with pytest.raises(ValidationError):
        ExperimentConfig(gross=1.5)
