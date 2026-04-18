from __future__ import annotations

import math


def slippage_bps(size: float, depth: float, spread_bps: float, latency_bars: int = 0, volatility: float = 0.0) -> float:
    size = max(0.0, float(size))
    depth = max(0.0, float(depth))
    spread_bps = max(0.0, float(spread_bps))
    volatility = max(0.0, float(volatility))
    latency_bars = max(0, int(latency_bars))

    if depth <= 0:
        impact = spread_bps * 2.0 + size * 50.0
    else:
        impact = spread_bps * (0.5 + math.sqrt(size / max(depth, 1e-9)) * 2.0)

    latency_cost = latency_bars * volatility * 10_000.0 * 0.25
    return float(impact + latency_cost)
