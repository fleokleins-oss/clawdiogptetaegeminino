from __future__ import annotations

import os
from pathlib import Path

from encruzilhada3d.creatures.creature import Creature
from encruzilhada3d.creatures.genes import random_genes
from encruzilhada3d.engine.tail_bank import TailBank
from encruzilhada3d.engine.world3d import SurvivalWorld3D
from encruzilhada3d.market.book import MarketBook


def _load_market(symbol: str) -> MarketBook:
    data_root = Path(os.getenv("APEX_DATA_ROOT", "/home/encanis/apex_data"))
    symbol_dir = data_root / symbol
    if symbol_dir.exists():
        try:
            return MarketBook.from_parquet_dir(symbol, symbol_dir)
        except Exception:
            pass
    return MarketBook.synthetic_walk(symbol=symbol, n=int(os.getenv("ENCRUZILHADA_SYNTH_N", "2000")))


def main() -> None:
    symbol = os.getenv("ENCRUZILHADA_SYMBOL", "BTCUSDT")
    pop_size = int(os.getenv("ENCRUZILHADA_POP", "12"))
    steps = int(os.getenv("ENCRUZILHADA_STEPS", "100"))
    state_dir = Path(os.getenv("APEX_STATE_ROOT", "/home/encanis/motor_feynman_v3/state/encruzilhada"))

    market = _load_market(symbol)
    creatures = [Creature(genes=random_genes()) for _ in range(pop_size)]
    tail_bank = TailBank(state_dir / "tail_bank.jsonl")

    world = SurvivalWorld3D(
        market=market,
        creatures=creatures,
        tail_bank=tail_bank,
        state_dir=state_dir,
    )
    world.run(steps)
    world.save_state()

    top = world.top_creatures(5)
    print(f"market={symbol} steps={steps} creatures={len(world.creatures)} champion={world.champion.id if world.champion else 'none'}")
    for c in top:
        print(c.to_dict())


if __name__ == "__main__":
    main()
