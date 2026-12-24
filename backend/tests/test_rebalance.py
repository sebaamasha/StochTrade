"""FR-10: rebalancing, costs and cash accounting."""

from decimal import Decimal

import numpy as np

from stochtrade.rebalance import CostModel, rebalance

TEN_BPS = CostModel(fee_bps=5, slippage_bps=5)


def test_fr10b_band_blocks_small_changes():
    # SPY at 50%, target 51.5%: a 1.5-point change with b = 2 points is not traded
    r = rebalance([50_000, 50_000], 0, [0.515, 0.485], TEN_BPS, band_points=2)
    assert r.traded == [False, False]
    assert r.trades == [Decimal("0"), Decimal("0")] and r.cost == Decimal("0.00")


def test_band_trades_only_assets_beyond_it():
    r = rebalance([50_000, 50_000], 0, [0.47, 0.515], TEN_BPS, band_points=2)
    assert r.traded == [True, False]


def test_fr10c_cash_never_negative_and_costs_exact():
    rng = np.random.default_rng(2026)
    for _ in range(1000):
        m = int(rng.integers(2, 5))
        values = [Decimal(str(round(float(v), 2))) for v in rng.uniform(0, 50_000, m)]
        cash = Decimal(str(round(float(rng.uniform(0, 20_000)), 2)))
        w = rng.dirichlet(np.ones(m)) * rng.uniform(0.3, 1.0)
        costs = CostModel(fee_bps=float(rng.uniform(0, 20)), slippage_bps=float(rng.uniform(0, 20)))
        r = rebalance(values, cash, w, costs, band_points=float(rng.choice([0, 2])))
        assert r.cash >= 0
        assert r.equity_after == r.equity_before - r.cost


def test_fr10d_per_share_fee_with_minimum_and_zero_commission():
    per_share = CostModel(fee_bps=0, slippage_bps=0, fee_per_share=0.005, min_fee_per_order=1.00)
    assert per_share.cost([Decimal("10000")], prices=[100.0]) == Decimal("1.00")     # 100 shares
    assert per_share.cost([Decimal("100000")], prices=[100.0]) == Decimal("5.000")   # 1,000 shares
    zero_commission = CostModel(fee_bps=0, slippage_bps=5)
    assert zero_commission.cost([Decimal("10000")]) == Decimal("5")                   # slippage only


def test_purchases_reduced_when_cash_would_go_negative():
    big = CostModel(fee_bps=100, slippage_bps=100)
    r = rebalance([0, 0], 1_000, [0.5, 0.5], big, band_points=0)
    assert r.cash >= 0 and r.equity_after == r.equity_before - r.cost
