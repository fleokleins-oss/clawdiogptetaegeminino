from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json

import numpy as np
import polars as pl

from encruzilhada3d.creatures.actions import decide_action
from encruzilhada3d.creatures.creature import Creature
from encruzilhada3d.creatures.fitness import fitness_score
from encruzilhada3d.creatures.genes import DEFAULT_GENE_SPACE
from encruzilhada3d.execution.simulator import ExecutionSimulator
from encruzilhada3d.market.book import MarketBook
from encruzilhada3d.market.features import build_features
from encruzilhada3d.market.regimes import classify_regime
from encruzilhada3d.engine.selection import SelectionEngine
from encruzilhada3d.engine.reproduction import ReproductionEngine
from encruzilhada3d.engine.tail_bank import TailBank, TailEvent


@dataclass
class SurvivalWorld3D:
    market: MarketBook
    creatures: list[Creature]
    selector: SelectionEngine = field(default_factory=SelectionEngine)
    breeder: ReproductionEngine = field(default_factory=ReproductionEngine)
    executor: ExecutionSimulator = field(default_factory=ExecutionSimulator)
    tail_bank: TailBank | None = None
    state_dir: Path = Path("state")
    step_index: int = 0
    champion: Creature | None = None
    breed_every: int = 25

    def __post_init__(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def _market_slice(self, i: int, lookback: int = 60):
        start = max(0, i - lookback)
        return self.market.frame.slice(start, min(lookback, len(self.market.frame) - start))

    def _tail_penalty(self, creature: Creature) -> float:
        if not self.tail_bank:
            return 0.0
        return self.tail_bank.local_penalty(creature.genes, {
            "confidence_min": DEFAULT_GENE_SPACE.confidence_min,
            "size_min": DEFAULT_GENE_SPACE.size_min,
            "size_max": DEFAULT_GENE_SPACE.size_max,
            "hold_bars": DEFAULT_GENE_SPACE.hold_bars,
            "latency_max_bars": DEFAULT_GENE_SPACE.latency_max_bars,
            "cooldown_bars": DEFAULT_GENE_SPACE.cooldown_bars,
            "stop_bps": DEFAULT_GENE_SPACE.stop_bps,
            "take_bps": DEFAULT_GENE_SPACE.take_bps,
            "spread_cap_bps": DEFAULT_GENE_SPACE.spread_cap_bps,
            "regime_pref": DEFAULT_GENE_SPACE.regime_pref,
        })

    def step(self) -> None:
        if len(self.market.frame) < 2:
            return

        i = min(self.step_index, len(self.market.frame) - 1)
        window = self._market_slice(i)
        features = build_features(window)
        price_window = window["price"].cast(float).to_numpy()
        regime_state = classify_regime(
            price_window,
            spread_bps=features.spread_bps,
            depth=features.depth,
            volatility=features.volatility,
            imbalance=features.imbalance,
        )

        prices = self.market.frame["price"].cast(float).to_numpy()

        for creature in self.creatures:
            if not creature.alive:
                continue

            state = {
                "capital": creature.capital,
                "confidence": creature.confidence or regime_state.confidence,
                "regime": regime_state.regime,
                "regime_confidence": regime_state.confidence,
                "momentum_z": features.momentum_z,
                "price": features.price,
                "microprice_gap": features.microprice_gap,
                "spread_bps": features.spread_bps,
                "depth": features.depth,
                "volatility": features.volatility,
                "order_flow_imbalance": features.order_flow_imbalance,
                "liquidity_pressure": features.liquidity_pressure,
                "signal_corr_penalty": features.signal_corr_penalty,
            }

            action = decide_action(state, creature.genes)
            creature.z_pressure = abs(action.size) + 0.25 * features.spread_bps + 0.10 * (1.0 / max(features.depth, 1e-9)) + 0.5 * action.latency_bars

            if action.side == 0 or action.size <= 0:
                creature.confidence = state["confidence"]
                creature.log(creature.snapshot(features.ts, regime_state.regime))
                creature.last_fitness = fitness_score(
                    capital_final=creature.capital,
                    drawdown=creature.drawdown(),
                    fees=0.0,
                    tail_risk=self._tail_penalty(creature),
                    z_pressure=creature.z_pressure,
                    latency_penalty=0.0,
                    signal_corr_penalty=features.signal_corr_penalty,
                    survival_hours=creature.survival_ticks() / 60.0,
                )
                continue

            entry_idx = min(i + action.latency_bars, len(prices) - 1)
            exit_idx = min(entry_idx + max(1, action.hold_bars), len(prices) - 1)
            entry_price = float(prices[entry_idx])
            exit_price = float(prices[exit_idx])
            hours_held = max(0.0, action.hold_bars / 60.0)

            fill = self.executor.execute(
                side=action.side,
                size=action.size,
                depth=features.depth,
                spread_bps=features.spread_bps,
                hours_held=hours_held,
                latency_bars=action.latency_bars,
                volatility=features.volatility,
            )

            gross_move_bps = float(np.log(max(exit_price, 1e-12) / max(entry_price, 1e-12)) * action.side * 10_000.0)
            net_move_bps = gross_move_bps - fill["net_cost_bps"]
            pnl = creature.capital * (net_move_bps / 10_000.0) * action.size
            creature.capital = max(0.0, creature.capital + pnl)
            creature.position = action.side * action.size
            creature.confidence = action.confidence
            creature.log(creature.snapshot(features.ts, regime_state.regime))

            if creature.capital <= 0.0:
                creature.alive = False
            elif creature.drawdown() > 35.0:
                creature.alive = False

            if self.tail_bank and creature.drawdown() > 5.0:
                self.tail_bank.append(
                    TailEvent(
                        ts=features.ts,
                        symbol=self.market.symbol,
                        regime=regime_state.regime,
                        type="drawdown",
                        drawdown_bps=creature.drawdown() * 100.0,
                        features={
                            "spread_bps": features.spread_bps,
                            "depth": features.depth,
                            "volatility": features.volatility,
                            "imbalance": features.imbalance,
                            "momentum_z": features.momentum_z,
                            "signal_corr_penalty": features.signal_corr_penalty,
                        },
                        genome_id=creature.id,
                        genes=creature.genes,
                    )
                )

            tail_pen = self._tail_penalty(creature)
            drift_penalty = max(0.0, 1.0 - regime_state.confidence)
            creature.last_fitness = fitness_score(
                capital_final=creature.capital,
                drawdown=creature.drawdown(),
                fees=fill["net_cost_bps"],
                tail_risk=tail_pen,
                z_pressure=creature.z_pressure,
                latency_penalty=fill["latency_bps"],
                signal_corr_penalty=features.signal_corr_penalty,
                survival_hours=creature.survival_ticks() / 60.0,
                drift_penalty=drift_penalty,
            )
            creature.fitness_trace = {
                "fitness_version": 2,
                "gross_move_bps": gross_move_bps,
                "net_cost_bps": fill["net_cost_bps"],
                "tail_penalty": tail_pen,
                "signal_corr_penalty": features.signal_corr_penalty,
                "regime": regime_state.regime,
                "confidence": action.confidence,
                "latency_bars": action.latency_bars,
            }

        ranked = self.selector.rank(self.creatures)
        self.champion = ranked[0] if ranked else None

        if self.step_index > 0 and self.step_index % self.breed_every == 0:
            survivors = self.selector.survivors(self.creatures)
            children = self.breeder.breed(survivors, target_n=max(0, len(self.creatures) - len(survivors)))
            self.creatures = survivors + children

        self.step_index += 1

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self.step()

    def fitness_report(self) -> list[dict]:
        out = []
        for c in self.creatures:
            out.append({
                "id": c.id,
                "capital": c.capital,
                "alive": c.alive,
                "fitness": c.last_fitness,
                "drawdown": c.drawdown(),
                "z_pressure": c.z_pressure,
            })
        return out

    def save_state(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        creatures_path = self.state_dir / "creatures.jsonl"
        with creatures_path.open("w", encoding="utf-8") as f:
            for c in self.creatures:
                f.write(json.dumps(c.to_dict(), default=str) + "\n")

        if self.tail_bank:
            tb_path = self.state_dir / "tail_bank.jsonl"
            with tb_path.open("w", encoding="utf-8") as f:
                for ev in self.tail_bank.load():
                    f.write(json.dumps(ev, default=str) + "\n")

        if self.champion:
            champ_path = self.state_dir / "champion.json"
            champ_path.write_text(json.dumps(self.champion.to_dict() | {"fitness_trace": self.champion.fitness_trace}, indent=2, default=str))

    def top_creatures(self, n: int = 5) -> list[Creature]:
        return self.selector.rank(self.creatures)[:n]
