from __future__ import annotations


def fee_bps(side: int, taker: bool = True) -> float:
    # side é mantido por compatibilidade, mas a fee por perna é a mesma.
    return 10.0 if taker else 2.0


def roundtrip_fee_bps(taker: bool = True) -> float:
    return 2.0 * fee_bps(side=1, taker=taker)


def funding_cost_bps(hours_held: float, leverage: float = 1.0) -> float:
    hours_held = max(0.0, float(hours_held))
    leverage = max(1.0, float(leverage))
    return hours_held * 0.01 * leverage
