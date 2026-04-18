from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4


@dataclass
class CreatureState:
    ts: int
    capital: float
    position: float
    z_pressure: float
    regime: str
    confidence: float
    alive: bool = True
    death_reason: str = ""


@dataclass
class Creature:
    genes: dict
    capital: float = 100.0
    id: str = field(default_factory=lambda: uuid4().hex[:12])
    position: float = 0.0
    z_pressure: float = 0.0
    confidence: float = 0.0
    alive: bool = True
    last_fitness: float = 0.0
    fitness_trace: dict = field(default_factory=dict)
    history: list[CreatureState] = field(default_factory=list)

    def snapshot(self, ts: int, regime: str) -> CreatureState:
        return CreatureState(
            ts=ts,
            capital=self.capital,
            position=self.position,
            z_pressure=self.z_pressure,
            regime=regime,
            confidence=self.confidence,
            alive=self.alive,
        )

    def log(self, state: CreatureState) -> None:
        self.history.append(state)

    def equity(self) -> float:
        return self.capital

    def drawdown(self) -> float:
        if not self.history:
            return 0.0
        peak = self.history[0].capital
        dd = 0.0
        for h in self.history:
            peak = max(peak, h.capital)
            dd = max(dd, peak - h.capital)
        return dd

    def survival_ticks(self) -> int:
        return len(self.history)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "genes": self.genes,
            "capital": self.capital,
            "position": self.position,
            "z_pressure": self.z_pressure,
            "confidence": self.confidence,
            "alive": self.alive,
            "last_fitness": self.last_fitness,
            "drawdown": self.drawdown(),
            "history_len": len(self.history),
        }
