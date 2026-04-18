from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SelectionEngine:
    survivor_fraction: float = 0.25

    def _score(self, creature) -> float:
        drawdown = float(creature.drawdown()) if hasattr(creature, "drawdown") else 0.0
        capital = float(getattr(creature, "capital", 0.0))
        z_pressure = float(getattr(creature, "z_pressure", 0.0))
        confidence = float(getattr(creature, "confidence", 0.0))
        last_fitness = float(getattr(creature, "last_fitness", capital))
        alive_bonus = 1.0 if getattr(creature, "alive", True) else -1.0
        return (
            1.00 * last_fitness
            + 0.01 * capital
            + 0.05 * confidence
            - 0.02 * drawdown
            - 0.05 * z_pressure
            + alive_bonus
        )

    def rank(self, creatures):
        return sorted(creatures, key=self._score, reverse=True)

    def survivors(self, creatures):
        ranked = self.rank(creatures)
        n = max(2, int(round(len(ranked) * self.survivor_fraction)))
        return ranked[:n]
