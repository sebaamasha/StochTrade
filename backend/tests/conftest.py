"""Shared fixtures. Synthetic prices are deterministic and clearly not market data."""

import datetime as dt

import numpy as np
import pytest

from stochtrade.data import SyntheticProvider, build_panel

# SRS Section 3.5, Tables 20 and 23 (returns in decimals: -0.95% -> -0.0095)
WE_COUNTS = np.array([34, 40, 62, 44, 50, 48, 62, 46, 34], dtype=float)
WE_CASH_COUNTS = np.array([70, 50, 30, 60, 50, 30, 50, 45, 35], dtype=float)
WE_PI = np.array([0.09, 0.10, 0.14, 0.11, 0.12, 0.11, 0.14, 0.11, 0.08])
_SPY = {"L": -0.95, "M": 0.05, "H": 0.98}
_TLT = {"L": -0.62, "M": 0.01, "H": 0.63}
WE_STATES = [a + b for a in "LMH" for b in "LMH"]
WE_R = np.array([[_SPY[j[0]], _TLT[j[1]]] for j in WE_STATES]) / 100


@pytest.fixture(scope="session")
def prices_2005_2019():
    return SyntheticProvider(seed=3).fetch(["SPY", "TLT", "GLD"], dt.date(2005, 1, 3), dt.date(2019, 12, 31))


@pytest.fixture(scope="session")
def panel2(prices_2005_2019):
    return build_panel(prices_2005_2019, ("SPY", "TLT"))


@pytest.fixture(scope="session")
def panel3(prices_2005_2019):
    return build_panel(prices_2005_2019, ("SPY", "TLT", "GLD"))


@pytest.fixture(scope="session")
def panel_2005_2025():
    prices = SyntheticProvider(seed=11).fetch(["SPY", "TLT"], dt.date(2005, 1, 3), dt.date(2025, 12, 31))
    return build_panel(prices, ("SPY", "TLT"))
