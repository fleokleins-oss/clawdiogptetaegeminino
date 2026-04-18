"""Tick-by-tick causal simulator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .decision_layer import decide_action
from .execution_layer import apply_execution


@dataclass
class CreatureState:
    genome_id: str
    genes: Dict[str, Any]
    initial_capital: float = 100.0
    capital: float = 100.0
    position: int = 0
    alive: bool = True
    ticks_alive: int = 0
    peak_capital: float = 100.0
    max_drawdown_bps: float = 0.0
    n_trades: int = 0
    recent_trades: list = field(default_factory=list)
    trajectory: list = field(default_factory=list)
    death_reason: str = ""


def _feature_snapshot(prices: np.ndarray, idx: int, window: int = 20) -> Dict[str, float]:
    p = np.asarray(prices, dtype=float)
    p = np.clip(p, 1e-12, None)
    lb = min(window, idx + 1)
    w = p[max(0, idx - lb + 1): idx + 1]
    if len(w) < 2:
        return {
            "volatility": 0.0,
            "drift": 0.0,
            "imbalance": 0.0,
            "spread_bps": 2.0,
            "liquidity": 1.0,
            "vol_floor": 0.001,
            "veto": False,
        }

    rets = np.diff(np.log(w))
    vol = float(np.std(rets))
    drift = float((w[-1] - w[0]) / w[0])
    spread = float(2.0 + 1000.0 * vol)
    imbalance = float(np.tanh(np.sum(rets[-5:]) * 10.0)) if len(rets) else 0.0
    liquidity = float(max(0.1, 1.0 / (1.0 + 50.0 * vol)))
    return {
        "volatility": vol,
        "drift": drift,
        "imbalance": imbalance,
        "spread_bps": spread,
        "liquidity": liquidity,
        "vol_floor": 0.001,
        "veto": False,
    }


def _microstructure_veto(features: Dict[str, float]) -> bool:
    if float(features.get("spread_bps", 0.0)) > 8.0:
        return True
    if float(features.get("volatility", 0.0)) > 0.0045:
        return True
    if abs(float(features.get("imbalance", 0.0))) > 0.85:
        return True
    return False


def simulate_tick_by_tick(
    genome: Dict[str, Any],
    prices: Sequence[float],
    tail_bank_events: Sequence[Dict[str, Any]] = (),
    gene_bounds: Optional[Dict[str, Any]] = None,
    seed: int = 7,
    fee_bps_roundtrip: float = 20.0,
) -> Dict[str, Any]:
    """
    Causal simulation:
    - decision at each tick
    - execution imperfection via latency/slippage
    - trade count is emergent, not backtest replay
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(prices, dtype=float)
    p = np.clip(p, 1e-12, None)
    gene_bounds = gene_bounds or {}

    genome_id = str(genome.get("genome_id", "genome"))
    st = CreatureState(genome_id=genome_id, genes=dict(genome))

    equity = [st.capital]
    regime_counts: Dict[str, int] = {}
    last_exit_idx = -1

    metabolic_bps_per_1000_ticks = float(genome.get("metabolic_bps_per_1000_ticks", 1.0))
    min_trade_cooldown = int(genome.get("cooldown_samples", 20))

    for t in range(50, len(p) - 2):
        if not st.alive:
            break

        st.ticks_alive += 1
        features = _feature_snapshot(p, t, window=min(40, t))
        if _microstructure_veto(features):
            features["veto"] = True

        decision = decide_action(
            genome=genome,
            prices=p,
            idx=t,
            features=features,
            tail_bank_events=tail_bank_events,
            gene_bounds=gene_bounds,
            current_position=st.position,
        )

        regime_counts[decision.regime] = regime_counts.get(decision.regime, 0) + 1
        st.trajectory.append({
            "t": t,
            "capital": float(st.capital),
            "position": int(st.position),
            "action": decision.action,
            "confidence": float(decision.confidence),
            "size_fraction": float(decision.size_fraction),
            "regime": decision.regime,
        })

        metabolic_cost = (metabolic_bps_per_1000_ticks / 10000.0) * (1.0 / 1000.0)
        st.capital *= max(0.0, 1.0 - metabolic_cost)

        tail_alarm = bool(features["veto"]) or float(features["spread_bps"]) > 10.0

        if decision.action == "exit":
            st.position = 0
            last_exit_idx = t
            continue

        if decision.action in ("buy", "sell") and st.position == 0:
            if last_exit_idx >= 0 and (t - last_exit_idx) < min_trade_cooldown:
                continue

            side = 1 if decision.action == "buy" else -1
            fill = apply_execution(
                prices=p,
                idx=t,
                side=side,
                size_fraction=decision.size_fraction,
                entry_horizon=0,
                exit_horizon=max(3, int(genome.get("time_stop_samples", 50) / 5)),
                features=features,
                fee_bps_roundtrip=fee_bps_roundtrip,
                rng=rng,
            )

            trade_pnl_pct = (fill.pnl_bps / 10000.0) * max(0.01, min(0.25, decision.size_fraction))
            st.capital *= max(0.0, 1.0 + trade_pnl_pct)

            st.n_trades += 1
            st.recent_trades.append({"pnl_bps": fill.pnl_bps})
            if len(st.recent_trades) > 100:
                st.recent_trades = st.recent_trades[-100:]

            st.position = side
            st.position = 0
            last_exit_idx = t

            st.peak_capital = max(st.peak_capital, st.capital)
            dd = (st.peak_capital - st.capital) / max(st.peak_capital, 1e-12)
            st.max_drawdown_bps = max(st.max_drawdown_bps, dd * 10000.0)

        if st.capital < 10.0:
            st.alive = False
            st.death_reason = "beached"
            break
        if st.max_drawdown_bps >= 5000.0:
            st.alive = False
            st.death_reason = "catastrophic_drawdown"
            break
        if tail_alarm and st.capital < 25.0:
            st.alive = False
            st.death_reason = "tail_event"
            break

        equity.append(float(st.capital))

    eq = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(eq)
    drawdown = peak - eq
    max_dd = float(drawdown.max()) if len(drawdown) else 0.0
    final_capital = float(eq[-1]) if len(eq) else float(st.capital)
    survival_hours = st.ticks_alive / 60.0

    return {
        "genome_id": st.genome_id,
        "capital_initial": float(st.initial_capital),
        "capital_final": final_capital,
        "return_pct": ((final_capital / st.initial_capital) - 1.0) * 100.0,
        "alive": bool(st.alive),
        "death_reason": st.death_reason,
        "ticks_alive": int(st.ticks_alive),
        "survival_hours": float(survival_hours),
        "n_trades": int(st.n_trades),
        "max_drawdown_bps": float(max_dd),
        "equity_curve": equity,
        "trajectory": st.trajectory,
        "regime_counts": regime_counts,
        "recent_trades": st.recent_trades,
    }
