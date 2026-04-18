from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class BookSurface:
    times: np.ndarray
    price_levels: np.ndarray
    z_grid: np.ndarray

    @classmethod
    def from_snapshots(cls, times: Iterable[float], price_levels: Iterable[float], z_grid: np.ndarray) -> "BookSurface":
        return cls(
            np.asarray(list(times), dtype=float),
            np.asarray(list(price_levels), dtype=float),
            np.asarray(z_grid, dtype=float),
        )

    def z_at(self, t_idx: int, p_idx: int) -> float:
        return float(self.z_grid[t_idx, p_idx])

    def slice_time(self, t_idx: int) -> np.ndarray:
        return self.z_grid[t_idx, :]

    def gradient_time(self) -> np.ndarray:
        return np.gradient(self.z_grid, axis=0)

    def gradient_price(self) -> np.ndarray:
        return np.gradient(self.z_grid, axis=1)

    def curvature(self) -> np.ndarray:
        gx = np.gradient(self.z_grid, axis=0)
        gy = np.gradient(self.z_grid, axis=1)
        return np.sqrt(gx * gx + gy * gy)
