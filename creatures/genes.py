from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass
class GeneSpace:
    confidence_min: tuple[int, int] = (30, 95)
    size_min: tuple[float, float] = (0.01, 0.8)
    size_max: tuple[float, float] = (0.2, 3.5)
    hold_bars: tuple[int, int] = (3, 120)
    latency_max_bars: tuple[int, int] = (0, 4)
    cooldown_bars: tuple[int, int] = (1, 30)
    stop_bps: tuple[float, float] = (5.0, 150.0)
    take_bps: tuple[float, float] = (10.0, 400.0)
    spread_cap_bps: tuple[float, float] = (3.0, 20.0)
    regime_pref: tuple[str, ...] = (
        "trend_up",
        "trend_down",
        "range_tight",
        "range_wide",
        "vol_spike",
        "liquidity_void",
        "any",
    )


DEFAULT_GENE_SPACE = GeneSpace()


def random_genes(space: GeneSpace = DEFAULT_GENE_SPACE) -> dict:
    return {
        "confidence_min": random.randint(*space.confidence_min),
        "size_min": round(random.uniform(*space.size_min), 4),
        "size_max": round(random.uniform(*space.size_max), 4),
        "hold_bars": random.randint(*space.hold_bars),
        "latency_max_bars": random.randint(*space.latency_max_bars),
        "cooldown_bars": random.randint(*space.cooldown_bars),
        "stop_bps": round(random.uniform(*space.stop_bps), 2),
        "take_bps": round(random.uniform(*space.take_bps), 2),
        "spread_cap_bps": round(random.uniform(*space.spread_cap_bps), 2),
        "regime_pref": random.choice(space.regime_pref),
    }


def mutate_genes(genes: dict, rate: float = 0.2, space: GeneSpace = DEFAULT_GENE_SPACE) -> dict:
    out = dict(genes)
    for k in list(out.keys()):
        if random.random() > rate:
            continue
        if k == "confidence_min":
            out[k] = max(0, min(100, int(out[k]) + random.randint(-10, 10)))
        elif k == "hold_bars":
            lo, hi = space.hold_bars
            out[k] = max(lo, min(hi, int(out[k]) + random.randint(-8, 8)))
        elif k == "latency_max_bars":
            lo, hi = space.latency_max_bars
            out[k] = max(lo, min(hi, int(out[k]) + random.randint(-1, 1)))
        elif k == "cooldown_bars":
            lo, hi = space.cooldown_bars
            out[k] = max(lo, min(hi, int(out[k]) + random.randint(-3, 3)))
        elif k == "size_min":
            lo, hi = space.size_min
            out[k] = max(lo, min(hi, float(out[k]) * random.uniform(0.8, 1.2)))
        elif k == "size_max":
            lo, hi = space.size_max
            out[k] = max(lo, min(hi, float(out[k]) * random.uniform(0.8, 1.25)))
        elif k in {"stop_bps", "take_bps", "spread_cap_bps"}:
            out[k] = max(1.0, float(out[k]) * random.uniform(0.8, 1.25))
        elif k == "regime_pref":
            out[k] = random.choice(space.regime_pref)
    if out["size_max"] < out["size_min"]:
        out["size_max"] = out["size_min"] * 1.5
    return out


def crossover_genes(a: dict, b: dict) -> dict:
    out = {}
    for k in set(a) | set(b):
        out[k] = a[k] if random.random() < 0.5 else b[k]
    return out
