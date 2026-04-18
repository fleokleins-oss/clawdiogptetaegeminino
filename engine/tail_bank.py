from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json


@dataclass
class TailEvent:
    ts: int
    symbol: str
    regime: str
    type: str
    drawdown_bps: float
    features: dict
    genome_id: str | None = None
    genes: dict | None = None


class TailBank:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def append(self, event: TailEvent) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(event), default=str) + "\n")

    def load(self, limit: int | None = None) -> list[dict]:
        events = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    events.append(json.loads(line))
                except Exception:
                    continue
        return events[-limit:] if limit is not None else events

    @staticmethod
    def normalized_distance(a: dict, b: dict, bounds: dict) -> float:
        keys = set(a.keys()) & set(b.keys()) & set(bounds.keys())
        if not keys:
            return 1.0
        dist = 0.0
        count = 0
        for k in keys:
            v1, v2 = a[k], b[k]
            low, high = bounds[k]
            if isinstance(low, str) or isinstance(high, str):
                dist += 0.0 if v1 == v2 else 1.0
            else:
                span = float(high - low) if float(high - low) != 0 else 1.0
                dist += ((float(v1) - float(v2)) / span) ** 2
            count += 1
        return float(min(1.0, (dist / max(count, 1)) ** 0.5))

    def local_penalty(self, genome_genes: dict, gene_bounds: dict, radius: float = 0.15, limit: int = 200) -> float:
        events = self.load(limit=limit)
        if len(events) < 10:
            return 0.0
        penalty = 0.0
        for ev in events:
            ev_genes = ev.get("genes")
            if not ev_genes:
                continue
            d = self.normalized_distance(genome_genes, ev_genes, gene_bounds)
            if d < radius:
                severity = float(ev.get("drawdown_bps", 0.0)) / 10_000.0
                penalty += severity * (1.0 - d / radius)
        return float(penalty)

    def replay_score(self, genome_genes: dict, gene_bounds: dict, limit: int = 50) -> tuple[int, int, float]:
        events = self.load(limit=limit)
        if not events:
            return 0, 0, 1.0
        survived = 0
        died = 0
        for ev in events:
            ev_genes = ev.get("genes")
            if not ev_genes:
                continue
            d = self.normalized_distance(genome_genes, ev_genes, gene_bounds)
            if d < 0.12:
                died += 1
            else:
                survived += 1
        total = max(1, survived + died)
        return survived, died, survived / total
