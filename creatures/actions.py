from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Action:
    side: int
    size: float
    hold_bars: int
    latency_bars: int
    confidence: float
    reason: str = "hold"


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _sign(v: float) -> int:
    if v > 0:
        return 1
    if v < 0:
        return -1
    return 0


def decide_action(state: dict, genes: dict) -> Action:
    confidence = float(state.get("confidence", 0.0))
    regime = state.get("regime", "unknown")
    regime_confidence = float(state.get("regime_confidence", confidence))
    momentum_z = float(state.get("momentum_z", 0.0))
    microprice_gap = float(state.get("microprice_gap", 0.0))
    ofi = float(state.get("order_flow_imbalance", 0.0))
    spread_bps = float(state.get("spread_bps", 0.0))
    depth = float(state.get("depth", 0.0))
    volatility = float(state.get("volatility", 0.0))
    signal_corr_penalty = float(state.get("signal_corr_penalty", 0.0))
    liquidity_pressure = float(state.get("liquidity_pressure", 0.0))
    capital = float(state.get("capital", 100.0))

    threshold = float(genes.get("confidence_min", 60)) / 100.0
    pref = genes.get("regime_pref", "any")
    spread_cap = float(genes.get("spread_cap_bps", 8.0))
    size_min = float(genes.get("size_min", 0.05))
    size_max = float(genes.get("size_max", 0.5))
    hold_bars = int(genes.get("hold_bars", 12))
    latency_max = int(genes.get("latency_max_bars", 2))
    cooldown_bars = int(genes.get("cooldown_bars", 3))

    if spread_bps > spread_cap:
        return Action(side=0, size=0.0, hold_bars=0, latency_bars=0, confidence=confidence, reason="spread_too_wide")
    if depth <= 0:
        return Action(side=0, size=0.0, hold_bars=0, latency_bars=0, confidence=confidence, reason="no_depth")
    if pref != "any" and pref != regime:
        return Action(side=0, size=0.0, hold_bars=0, latency_bars=0, confidence=confidence, reason="regime_mismatch")

    votes = []
    if abs(momentum_z) > 1.3:
        votes.append(_sign(momentum_z))
    if abs(microprice_gap) > 0.00015:
        votes.append(_sign(microprice_gap))
    if abs(ofi) > 0.05:
        votes.append(_sign(ofi))

    if not votes:
        return Action(side=0, size=0.0, hold_bars=0, latency_bars=0, confidence=confidence, reason="no_signal")

    agree = abs(sum(votes))
    if agree < 2:
        return Action(side=0, size=0.0, hold_bars=0, latency_bars=0, confidence=confidence, reason="signal_correlation_trap")

    side = 1 if sum(votes) >= 0 else -1

    raw_signal_strength = (
        min(1.0, abs(momentum_z) / 3.0) * 0.45
        + min(1.0, abs(microprice_gap) * 1500.0) * 0.25
        + min(1.0, abs(ofi)) * 0.20
        + min(1.0, max(0.0, 1.0 - liquidity_pressure)) * 0.10
    )
    effective_confidence = regime_confidence * raw_signal_strength * max(0.2, 1.0 - signal_corr_penalty)

    if effective_confidence < threshold:
        return Action(side=0, size=0.0, hold_bars=0, latency_bars=0, confidence=effective_confidence, reason="below_confidence")

    liquidity_factor = _clamp(depth / (depth + 1000.0), 0.05, 1.0)
    risk_budget = _clamp(capital / 100.0, 0.2, 2.0)
    size = size_min + (size_max - size_min) * effective_confidence * liquidity_factor * risk_budget
    size = _clamp(size, size_min, size_max)

    latency_bias = spread_bps / max(spread_cap, 1e-9) + volatility * 100.0
    latency_bars = int(_clamp(round(latency_bias), 0, latency_max))
    hold_bars = int(max(1, hold_bars - cooldown_bars // 2))

    return Action(
        side=side,
        size=float(size),
        hold_bars=hold_bars,
        latency_bars=latency_bars,
        confidence=float(_clamp(effective_confidence, 0.0, 1.0)),
        reason="orthogonal_signal",
    )
