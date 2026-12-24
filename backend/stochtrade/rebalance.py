"""Rebalancing, transaction costs and cash accounting with exact cents (FR-10).

Money is handled with Decimal. A cost reserve (the cost of trading to preliminary targets w·E,
rounded to the cent) is set aside first; final targets are w times the equity net of the reserve,
rounded down to the cent; the charged cost is computed on the actual trades and rounded up to the
cent. Cash therefore never becomes negative and equity after trading equals equity before minus
the charged cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")
ZERO = Decimal("0")


def D(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(repr(float(x)))


def floor_cent(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_FLOOR)


def ceil_cent(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_CEILING)


@dataclass(frozen=True)
class CostModel:
    """Fees as a percentage (default), per share with a minimum per order, or zero; slippage always a percentage."""

    fee_bps: float = 5.0
    slippage_bps: float = 5.0
    fee_per_share: float | None = None
    min_fee_per_order: float = 0.0

    def cost(self, trades: list[Decimal], prices: list[float] | None = None) -> Decimal:
        traded = sum((abs(t) for t in trades), ZERO)
        total = traded * D(self.slippage_bps) / Decimal(10_000)
        if self.fee_per_share is not None:
            if prices is None:
                raise ValueError("per-share fees need execution prices")
            for t, price in zip(trades, prices):
                if t != 0:
                    shares = abs(t) / D(price)
                    total += max(D(self.min_fee_per_order), shares * D(self.fee_per_share))
        else:
            total += traded * D(self.fee_bps) / Decimal(10_000)
        return total


@dataclass(frozen=True)
class RebalanceResult:
    values: list[Decimal]
    cash: Decimal
    trades: list[Decimal]
    cost: Decimal
    reserve: Decimal
    net_equity: Decimal
    equity_before: Decimal
    turnover: float
    traded: list[bool]

    @property
    def equity_after(self) -> Decimal:
        return sum(self.values, ZERO) + self.cash

    def weights_after(self) -> list[float]:
        e = self.equity_after
        return [float(v / e) if e else 0.0 for v in self.values]


def rebalance(values, cash, target_weights, costs: CostModel, band_points: float = 0.0,
              prices: list[float] | None = None) -> RebalanceResult:
    values = [D(v) for v in values]
    cash = D(cash)
    w = [D(x) for x in target_weights]
    equity = sum(values, ZERO) + cash
    if equity <= 0:
        raise ValueError("equity must be positive")
    band = D(band_points) / Decimal(100)
    current = [v / equity for v in values]
    traded = [abs(w[i] - current[i]) >= band for i in range(len(values))]
    prelim_trades = [(w[i] * equity - values[i]) if traded[i] else ZERO for i in range(len(values))]
    reserve = costs.cost(prelim_trades, prices).quantize(CENT, rounding=ROUND_HALF_UP)
    net = equity - reserve
    targets = [floor_cent(w[i] * net) if traded[i] else values[i] for i in range(len(values))]
    trades = [targets[i] - values[i] for i in range(len(values))]
    cost = ceil_cent(costs.cost(trades, prices))
    new_cash = cash - sum(trades, ZERO) - cost
    # Cash never becomes negative: reduce purchases in proportion (FR-10).
    for _ in range(50):
        if new_cash >= 0:
            break
        buys = sum((t for t in trades if t > 0), ZERO)
        if buys <= 0:
            break
        shrink_by = min(buys, -new_cash + CENT)
        factor = (buys - shrink_by) / buys
        trades = [floor_cent(t * factor) if t > 0 else t for t in trades]
        targets = [values[i] + trades[i] for i in range(len(values))]
        cost = ceil_cent(costs.cost(trades, prices))
        new_cash = cash - sum(trades, ZERO) - cost
    turnover = float(sum((abs(t) for t in trades), ZERO) / equity)
    return RebalanceResult(targets, new_cash, trades, cost, reserve, net, equity, turnover, traded)
