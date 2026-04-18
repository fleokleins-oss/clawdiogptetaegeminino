"""Decision layer: causal, tick-by-tick, with Kelly sizing and orthogonal confluence."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Literal

import numpy as np

Action = Literal["buy", "sell", "hold", "exit"]


@dataclass
class Decision:
    action: Action
    confidence: float
    size_fraction: float
    reason: str
    regime: str


def _safe_clip(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def log_return_series(prices: Sequence[float]) -> np.ndarray:
    p = np.asarray(prices, dtype=float)
    p = np.clip(p, 1e-12, None)
    if len(p) < 2:
        return np.array([], dtype=float)
    return np.diff(np.log(p))


def mean_abs_volatility(prices: Sequence[float], window: int = 20) -> float:
    p = np.asarray(prices, dtype=float)
    p = np.clip(p, 1e-12, None)
    if len(p) < window + 1:
        return 0.0
    rets = np.abs(np.diff(np.log(p[-(window + 1):])))
    return float(rets.mean())


def classify_regime(features: Dict[str, float]) -> str:
    vol = float(features.get("volatility", 0.0))
    drift = float(features.get("drift", 0.0))
    imbalance = float(features.get("imbalance", 0.0))
    spread = float(features.get("spread_bps", 0.0))

    if vol > 0.004 and spread > 8:
        return "vol_spike"
    if abs(drift) > 0.0025 and abs(imbalance) > 0.2:
        return "trend"
    if vol < 0.0012 and spread < 3:
        return "range_tight"
    return "range_wide"


def confluence_score(
    prices: Sequence[float],
    idx: int,
    features: Dict[str, float],
    lookback: int = 50,
) -> float:
    """
    4 partially-orthogonal components:
    - momentum magnitude
    - volatility regime
    - persistence
    - range expansion
    """
    p = np.asarray(prices, dtype=float)
    p = np.clip(p, 1e-12, None)

    if idx < 10:
        return 0.0

    lb = min(lookback, idx)
    w = p[idx - lb:idx]
    if len(w) < 10:
        return 0.0

    past_return = float((p[idx] - w[0]) / w[0])
    past_std = float(np.std(np.diff(np.log(np.clip(w, 1e-12, None)))) + 1e-12)
    z_momentum = abs(past_return) / past_std

    score = 0.0
    score += 25.0 if z_momentum > 2.0 else 0.0

    local_vol = float(features.get("volatility", mean_abs_volatility(w, window=min(20, len(w)-1))))
    vol_floor = float(features.get("vol_floor", 0.001))
    score += 25.0 if local_vol > vol_floor * 2.0 else 0.0

    recent = p[max(0, idx - 20):idx]
    if len(recent) >= 6:
        rets = np.diff(np.log(np.clip(recent, 1e-12, None)))
        same_sign_frac = float(np.mean(np.sign(rets) == np.sign(past_return))) if len(rets) else 0.0
        score += 25.0 if same_sign_frac > 0.65 else 0.0

    recent_range = float(np.ptp(p[max(0, idx - 10):idx + 1]))
    ref_range = float(np.ptp(w))
    denom = max(ref_range / max(len(w), 1) * 10.0, 1e-12)
    score += 25.0 if (recent_range / denom) > 1.5 else 0.0

    return score


def kelly_fraction(trades: Sequence[Dict[str, float]], min_losses: int = 5, cap: float = 0.25) -> float:
    """
    Kelly as sizing policy, not a binary accept/reject gate.
    Returns 0 when the sample is too small or loss profile is insufficient.
    """
    rets = np.array([float(t["pnl_bps"]) / 10000.0 for t in trades], dtype=float)
    if len(rets) < 10:
        return 0.0

    wins = rets[rets > 0]
    losses = np.abs(rets[rets < 0])

    if len(wins) == 0 or len(losses) < min_losses:
        return 0.0

    p_win = len(wins) / len(rets)
    avg_win = float(wins.mean())
    avg_loss = float(losses.mean())
    if avg_win <= 1e-12:
        return 0.0

    raw_k = (p_win * avg_win - (1.0 - p_win) * avg_loss) / avg_win
    return _safe_clip(raw_k, 0.0, cap)


def tail_proximity_penalty(
    genes: Dict[str, Any],
    tail_bank_events: Sequence[Dict[str, Any]],
    gene_bounds: Dict[str, Any],
    radius: float = 0.15,
) -> float:
    """
    Local tail penalty:
    only genotypes close to lethal historical events are penalized.
    """
    if len(tail_bank_events) < 10:
        return 0.0

    def dist(a: Dict[str, Any], b: Dict[str, Any]) -> float:
        keys = [k for k in gene_bounds.keys() if k in a and k in b]
        if not keys:
            return 1.0
        dsum = 0.0
        cnt = 0
        for k in keys:
            bound = gene_bounds[k]
            av, bv = a[k], b[k]
            if isinstance(bound, list):
                dsum += 0.0 if av == bv else 1.0
            else:
                lo, hi = bound
                span = max(1e-12, float(hi - lo))
                dsum += abs(float(av) - float(bv)) / span
            cnt += 1
        return float(min(1.0, dsum / max(cnt, 1)))

    penalty = 0.0
    for ev in tail_bank_events:
        ev_genes = ev.get("genes")
        if not ev_genes:
            continue
        d = dist(genes, ev_genes)
        if d < radius:
            severity = float(ev.get("drawdown_bps", 0.0)) / 10000.0
            penalty += severity * (1.0 - d / radius)
    return float(penalty)


def decide_action(
    genome: Dict[str, Any],
    prices: Sequence[float],
    idx: int,
    features: Dict[str, float],
    tail_bank_events: Sequence[Dict[str, Any]] = (),
    gene_bounds: Optional[Dict[str, Any]] = None,
    current_position: int = 0,
) -> Decision:
    """
    Returns a Decision object.
    """
    gene_bounds = gene_bounds or {}

    regime_pref = str(genome.get("regime_preference", "any"))
    min_conf = float(genome.get("min_confidence_to_act", 60))
    lookback = int(genome.get("trend_lookback", 50))

    regime = classify_regime(features)
    cscore = confluence_score(prices, idx, features, lookback=lookback)

    if bool(features.get("veto", False)):
        return Decision("hold", 0.0, 0.0, "microstructure_veto", regime)

    if cscore < min_conf:
        return Decision("hold", cscore / 100.0, 0.0, "confluence_below_threshold", regime)

    if regime_pref != "any":
        if regime_pref == "trending" and regime not in ("trend", "vol_spike"):
            return Decision("hold", cscore / 100.0, 0.0, "regime_mismatch", regime)
        if regime_pref == "mean_reverting" and regime not in ("range_tight", "range_wide"):
            return Decision("hold", cscore / 100.0, 0.0, "regime_mismatch", regime)
        if regime_pref == "breakout" and regime != "vol_spike":
            return Decision("hold", cscore / 100.0, 0.0, "regime_mismatch", regime)

    p = np.asarray(prices, dtype=float)
    p = np.clip(p, 1e-12, None)
    if idx < 5:
        return Decision("hold", cscore / 100.0, 0.0, "insufficient_history", regime)

    lb = min(lookback, idx)
    w = p[idx - lb:idx]
    drift = float((w[-1] - w[0]) / w[0])

    side = 1 if drift > 0 else -1
    if regime_pref == "mean_reverting":
        side *= -1

    tail_pen = tail_proximity_penalty(genome, tail_bank_events, gene_bounds)
    recent = genome.get("recent_trades", [])
    size = kelly_fraction(recent, min_losses=5, cap=0.25) if isinstance(recent, list) else 0.05
    size = float(max(0.01, min(0.25, size - tail_pen)))

    if current_position == 0:
        return Decision("buy" if side > 0 else "sell", cscore / 100.0, size, f"entry_{regime}", regime)

    if regime == "vol_spike" and regime_pref != "breakout":
        return Decision("exit", cscore / 100.0, 0.0, "risk_off_regime", regime)

    return Decision("hold", cscore / 100.0, size, "maintain_position", regime)
