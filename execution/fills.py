from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FillResult:
    filled: float
    price_delta_bps: float
    fee_bps: float
    slippage_bps: float
    funding_bps: float
    latency_bps: float

    @property
    def net_cost_bps(self) -> float:
        return self.fee_bps + self.slippage_bps + self.funding_bps + self.latency_bps


def simulate_fill(
    size: float,
    depth: float,
    spread_bps: float,
    hours_held: float = 0.0,
    latency_bars: int = 0,
    volatility: float = 0.0,
    taker: bool = True,
) -> FillResult:
    from .fees import fee_bps, funding_cost_bps
    from .slippage import slippage_bps

    slip = slippage_bps(size, depth, spread_bps, latency_bars=latency_bars, volatility=volatility)
    fee = fee_bps(side=1, taker=taker)
    funding = funding_cost_bps(hours_held=hours_held)
    latency_cost = max(0.0, float(latency_bars)) * max(0.0, float(volatility)) * 10_000.0 * 0.05
    return FillResult(
        filled=size,
        price_delta_bps=slip,
        fee_bps=fee,
        slippage_bps=slip,
        funding_bps=funding,
        latency_bps=latency_cost,
    )
