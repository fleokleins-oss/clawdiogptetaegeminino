from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import polars as pl


def _normalize_columns(frame: pl.DataFrame) -> pl.DataFrame:
    renames = {}
    aliases = {
        "ts": ["ts", "timestamp", "time", "ts_ms"],
        "price": ["price", "trade_price", "last_price", "close"],
        "volume": ["volume", "qty", "size"],
        "spread_bps": ["spread_bps", "spread", "bid_ask_spread_bps"],
        "bid_depth": ["bid_depth", "bids_depth", "best_bid_depth"],
        "ask_depth": ["ask_depth", "asks_depth", "best_ask_depth"],
        "order_flow_imbalance": ["order_flow_imbalance", "ofi", "flow_imbalance"],
    }
    for canonical, options in aliases.items():
        if canonical in frame.columns:
            continue
        for opt in options:
            if opt in frame.columns:
                renames[opt] = canonical
                break
    if renames:
        frame = frame.rename(renames)
    if "ts" not in frame.columns:
        frame = frame.with_row_index("ts")
    return frame


@dataclass
class MarketBook:
    symbol: str
    frame: pl.DataFrame

    @classmethod
    def from_parquet_dir(cls, symbol: str, directory: str | Path) -> "MarketBook":
        directory = Path(directory)
        frames: list[pl.DataFrame] = []
        for p in sorted(directory.glob("*.parquet")):
            try:
                frames.append(pl.read_parquet(p))
            except Exception:
                continue
        if not frames:
            raise FileNotFoundError(f"no parquet files found for {symbol} in {directory}")
        frame = pl.concat(frames, how="diagonal_relaxed")
        frame = _normalize_columns(frame)
        if "ts" in frame.columns:
            frame = frame.sort("ts")
        if "price" not in frame.columns:
            raise ValueError("market frame requires a price column")
        return cls(symbol=symbol, frame=frame)

    @classmethod
    def from_prices(cls, symbol: str, prices: Iterable[float], start_ts: int = 0, step_ms: int = 60_000) -> "MarketBook":
        prices = list(prices)
        n = len(prices)
        frame = pl.DataFrame(
            {
                "ts": [start_ts + i * step_ms for i in range(n)],
                "price": prices,
                "volume": np.linspace(1.0, 2.0, n) if n else [],
                "spread_bps": np.full(n, 2.0) if n else [],
                "bid_depth": np.full(n, 1000.0) if n else [],
                "ask_depth": np.full(n, 1000.0) if n else [],
                "order_flow_imbalance": np.zeros(n) if n else [],
            }
        )
        return cls(symbol=symbol, frame=frame)

    @classmethod
    def synthetic_walk(cls, symbol: str, n: int = 2000, seed: int = 7) -> "MarketBook":
        rng = np.random.default_rng(seed)
        drift = rng.normal(0.00001, 0.0004, size=n)
        shocks = rng.standard_t(df=3, size=n) * 0.0008
        rets = drift + shocks
        price = 100.0 * np.exp(np.cumsum(rets))
        volume = np.maximum(1.0, 10.0 + rng.normal(0, 2.0, size=n))
        spread = np.clip(rng.normal(2.0, 0.8, size=n), 0.2, 25.0)
        bid_depth = np.clip(1000 + rng.normal(0, 120, size=n), 50, None)
        ask_depth = np.clip(1000 + rng.normal(0, 120, size=n), 50, None)
        ofi = np.tanh((bid_depth - ask_depth) / np.maximum(bid_depth + ask_depth, 1e-9))
        frame = pl.DataFrame(
            {
                "ts": np.arange(n) * 60_000,
                "price": price,
                "volume": volume,
                "spread_bps": spread,
                "bid_depth": bid_depth,
                "ask_depth": ask_depth,
                "order_flow_imbalance": ofi,
            }
        )
        return cls(symbol=symbol, frame=frame)

    def window(self, start_ts: int, end_ts: int) -> pl.DataFrame:
        return self.frame.filter((pl.col("ts") >= start_ts) & (pl.col("ts") <= end_ts))

    def latest(self) -> dict[str, Any]:
        if len(self.frame) == 0:
            return {}
        return self.frame.tail(1).to_dicts()[0]
