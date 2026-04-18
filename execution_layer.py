"""Execution layer: slippage, latency, partial fills, and fee accounting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np


@dataclass
class FillResult:
    entry_price: float
    exit_price: float
    fill_quality: float
    slippage_bps: float
    fees_bps: float
    latency_ticks: int
    pnl_bps: float


def estimate_liquidity_pressure(features: Dict[str, float]) -> float:
    spread = float(features.get("spread_bps", 2.0))
    imbalance = abs(float(features.get("imbalance", 0.0)))
    vol = float(features.get("volatility", 0.0))
    return float(min(1.0, 0.1 * spread + 1.5 * imbalance + 50.0 * vol))


def sample_latency_ticks(
    features: Dict[str, float],
    base_latency: int = 1,
    max_latency: int = 5,
    rng: np.random.Generator | None = None,
) -> int:
    rng = rng or np.random.default_rng()
    pressure = estimate_liquidity_pressure(features)
    jitter = int(rng.integers(0, max(1, max_latency - base_latency + 1)))
    latency = base_latency + int(round(pressure * 2.0)) + jitter
    return int(max(base_latency, min(max_latency, latency)))


def estimate_slippage_bps(
    size_fraction: float,
    features: Dict[str, float],
    adverse_move_bps: float = 0.0,
) -> float:
    spread = float(features.get("spread_bps", 2.0))
    vol = float(features.get("volatility", 0.0))
    liquidity = max(1e-9, float(features.get("liquidity", 1.0)))
    impact = 100.0 * size_fraction / np.sqrt(liquidity)
    micro = 25.0 * vol * 10000.0
    return float(max(0.0, 0.5 * spread + 0.5 * micro + impact + abs(adverse_move_bps)))


def apply_execution(
    prices: Sequence[float],
    idx: int,
    side: int,
    size_fraction: float,
    entry_horizon: int,
    exit_horizon: int,
    features: Dict[str, float],
    fee_bps_roundtrip: float = 20.0,
    rng: np.random.Generator | None = None,
) -> FillResult:
    """
    Executes with:
    - latency
    - slippage
    - partial-fills proxy
    - roundtrip fee
    """
    rng = rng or np.random.default_rng()
    p = np.asarray(prices, dtype=float)
    p = np.clip(p, 1e-12, None)
    if idx >= len(p) - 2:
        return FillResult(float(p[-1]), float(p[-1]), 0.0, 0.0, fee_bps_roundtrip, 0, -fee_bps_roundtrip)

    latency = sample_latency_ticks(features, rng=rng)
    entry_idx = min(len(p) - 1, idx + latency + max(0, entry_horizon))
    exit_idx = min(len(p) - 1, entry_idx + max(1, exit_horizon))

    entry_mid = float(p[entry_idx])
    exit_mid = float(p[exit_idx])

    adverse = float(np.sign(exit_mid - entry_mid) * -1.0 * 2.0)
    slippage_bps = estimate_slippage_bps(size_fraction, features, adverse_move_bps=adverse)

    fill_quality = float(max(0.0, 1.0 - slippage_bps / 100.0))
    side_sign = 1.0 if side > 0 else -1.0

    entry_fill = entry_mid * (1.0 + side_sign * slippage_bps / 10000.0)
    exit_fill = exit_mid * (1.0 - side_sign * slippage_bps / 10000.0)

    gross_pnl = side_sign * (exit_fill - entry_fill) / max(entry_fill, 1e-12)
    pnl_bps = gross_pnl * 10000.0 - fee_bps_roundtrip

    return FillResult(
        entry_price=float(entry_fill),
        exit_price=float(exit_fill),
        fill_quality=fill_quality,
        slippage_bps=float(slippage_bps),
        fees_bps=float(fee_bps_roundtrip),
        latency_ticks=int(latency),
        pnl_bps=float(pnl_bps),
    )
