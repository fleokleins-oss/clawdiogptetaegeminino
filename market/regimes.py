from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Regime = Literal["trend_up", "trend_down", "range_tight", "range_wide", "vol_spike", "liquidity_void"]


@dataclass
class RegimeState:
    regime: Regime
    confidence: float


def classify_regime(
    price_window: np.ndarray,
    spread_bps: float = 0.0,
    depth: float = 0.0,
    volatility: float | None = None,
    imbalance: float = 0.0,
) -> RegimeState:
    if len(price_window) < 5:
        return RegimeState("range_tight", 0.2)

    prices = np.clip(np.asarray(price_window, dtype=float), 1e-12, None)
    rets = np.diff(np.log(prices))
    vol = float(np.std(rets)) if volatility is None else float(volatility)
    drift = float(np.log(prices[-1] / prices[0]))
    persistence = float(np.mean(np.sign(rets[-5:])) if len(rets) >= 5 else 0.0)
    extreme = float(max(abs(rets.max()), abs(rets.min()))) if len(rets) else 0.0

    if depth > 0 and depth < 500.0 and spread_bps > 8.0:
        return RegimeState("liquidity_void", 0.9)
    if vol > 0.01 and spread_bps > 6.0:
        return RegimeState("vol_spike", 0.95)
    if drift > max(0.002, vol * 2.0) and persistence > 0:
        conf = min(1.0, 0.5 + abs(drift) * 20.0 + abs(imbalance) * 0.2)
        return RegimeState("trend_up", conf)
    if drift < -max(0.002, vol * 2.0) and persistence < 0:
        conf = min(1.0, 0.5 + abs(drift) * 20.0 + abs(imbalance) * 0.2)
        return RegimeState("trend_down", conf)
    if vol < 0.002:
        return RegimeState("range_tight", 0.8)
    if extreme > 4.0 * max(vol, 1e-12):
        return RegimeState("vol_spike", 0.9)
    return RegimeState("range_wide", 0.6)
