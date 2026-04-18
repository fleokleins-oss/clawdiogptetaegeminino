from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from encruzilhada3d.creatures.creature import Creature
from encruzilhada3d.creatures.genes import crossover_genes, mutate_genes


@dataclass
class ReproductionEngine:
    mutation_rate: float = 0.2

    def breed(self, parents: list[Creature], target_n: int) -> list[Creature]:
        children: list[Creature] = []
        if len(parents) < 2 or target_n <= 0:
            return children

        i = 0
        while len(children) < target_n:
            a = parents[i % len(parents)]
            b = parents[(i + 1) % len(parents)]
            genes = crossover_genes(a.genes, b.genes)
            genes = mutate_genes(genes, rate=self.mutation_rate)
            child = Creature(id=uuid4().hex[:12], genes=genes, capital=100.0)
            children.append(child)
            i += 1
        return children
