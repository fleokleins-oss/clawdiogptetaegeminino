from __future__ import annotations

from dataclasses import dataclass

from .fills import simulate_fill


@dataclass
class ExecutionSimulator:
    taker: bool = True

    def execute(
        self,
        side: int,
        size: float,
        depth: float,
        spread_bps: float,
        hours_held: float = 0.0,
        latency_bars: int = 0,
        volatility: float = 0.0,
    ) -> dict:
        fill = simulate_fill(
            size=size,
            depth=depth,
            spread_bps=spread_bps,
            hours_held=hours_held,
            latency_bars=latency_bars,
            volatility=volatility,
            taker=self.taker,
        )
        return {
            "side": side,
            "size": size,
            "fill": fill.filled,
            "fee_bps": fill.fee_bps,
            "slippage_bps": fill.slippage_bps,
            "funding_bps": fill.funding_bps,
            "latency_bps": fill.latency_bps,
            "net_cost_bps": fill.net_cost_bps,
        }
