from __future__ import annotations

from dataclasses import dataclass
import math
from itertools import combinations

import numpy as np
import polars as pl


@dataclass
class MarketFeatures:
    ts: int
    price: float
    returns: float
    momentum_z: float
    volatility: float
    spread_bps: float
    imbalance: float
    depth: float
    microprice: float
    microprice_gap: float
    turnover: float
    order_flow_imbalance: float
    liquidity_pressure: float
    range_expansion: float
    signal_corr_penalty: float
    regime_hint: str = "unknown"


def _safe_std(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    v = float(np.std(values))
    return v if math.isfinite(v) else 0.0


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or len(b) < 3:
        return 0.0
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    if not math.isfinite(c):
        return 0.0
    return float(c)


def _pairwise_signal_correlation(series: dict[str, np.ndarray]) -> float:
    keys = list(series.keys())
    corrs = []
    for a, b in combinations(keys, 2):
        ca = series[a]
        cb = series[b]
        corr = abs(_safe_corr(ca, cb))
        if corr > 0:
            corrs.append(corr)
    return float(min(1.0, max(corrs) if corrs else 0.0))


def build_features(frame: pl.DataFrame) -> MarketFeatures:
    if len(frame) == 0:
        raise ValueError("empty market frame")

    tail = frame.tail(50)
    row = tail.tail(1).to_dicts()[0]

    price_series = tail["price"].cast(pl.Float64).to_numpy()
    price_series = np.clip(price_series, 1e-12, None)
    rets = np.diff(np.log(price_series)) if len(price_series) > 1 else np.array([0.0], dtype=float)

    bid_depth = float(row.get("bid_depth", 0.0) or 0.0)
    ask_depth = float(row.get("ask_depth", 0.0) or 0.0)
    total_depth = max(bid_depth + ask_depth, 1e-9)
    imbalance = (bid_depth - ask_depth) / total_depth

    spread = float(row.get("spread_bps", 0.0) or 0.0)
    turnover = float(row.get("volume", 0.0) or 0.0)
    price = float(row["price"])

    microprice = price * (1.0 + 0.25 * imbalance)
    microprice_gap = (microprice - price) / max(price, 1e-12)
    volatility = _safe_std(rets)
    latest_ret = float(rets[-1]) if len(rets) else 0.0
    momentum_z = latest_ret / max(volatility, 1e-12)

    ofi = float(row.get("order_flow_imbalance", imbalance) or imbalance)
    liquidity_pressure = spread / max(total_depth, 1e-9)

    if len(price_series) >= 5:
        recent_range = float(np.ptp(price_series[-10:])) if len(price_series) >= 10 else float(np.ptp(price_series))
        ref_range = float(np.ptp(price_series))
        range_expansion = recent_range / max(ref_range, 1e-12)
    else:
        range_expansion = 0.0

    return_series = rets[-20:] if len(rets) >= 20 else rets
    ofi_series = tail.get_column("order_flow_imbalance").cast(pl.Float64).to_numpy() if "order_flow_imbalance" in tail.columns else np.array([ofi])
    spread_series = tail.get_column("spread_bps").cast(pl.Float64).to_numpy() if "spread_bps" in tail.columns else np.array([spread])
    if {"bid_depth", "ask_depth"}.issubset(set(tail.columns)):
        imbalance_series = np.array(
            [
                (
                    float(r.get("bid_depth", 0.0) or 0.0) - float(r.get("ask_depth", 0.0) or 0.0)
                )
                / max(float(r.get("bid_depth", 0.0) or 0.0) + float(r.get("ask_depth", 0.0) or 0.0), 1e-9)
                for r in tail.select(["bid_depth", "ask_depth"]).to_dicts()
            ],
            dtype=float,
        )
    else:
        imbalance_series = np.array([imbalance])

    signal_corr_penalty = _pairwise_signal_correlation(
        {
            "returns": return_series,
            "ofi": ofi_series,
            "spread": spread_series,
            "imbalance": imbalance_series,
        }
    )

    if spread > 8.0 and total_depth < 500.0:
        regime_hint = "liquidity_void"
    elif volatility > 0.01 and spread > 6.0:
        regime_hint = "vol_spike"
    elif abs(latest_ret) > max(0.002, 2.0 * volatility):
        regime_hint = "trend"
    elif volatility < 0.002:
        regime_hint = "range_tight"
    else:
        regime_hint = "range_wide"

    return MarketFeatures(
        ts=int(row["ts"]),
        price=price,
        returns=latest_ret,
        momentum_z=momentum_z,
        volatility=volatility,
        spread_bps=spread,
        imbalance=imbalance,
        depth=total_depth,
        microprice=microprice,
        microprice_gap=microprice_gap,
        turnover=turnover,
        order_flow_imbalance=ofi,
        liquidity_pressure=liquidity_pressure,
        range_expansion=range_expansion,
        signal_corr_penalty=signal_corr_penalty,
        regime_hint=regime_hint,
    )
