from __future__ import annotations

import math


FITNESS_VERSION = 2


def fitness_score(
    capital_final: float,
    capital_initial: float = 100.0,
    drawdown: float = 0.0,
    fees: float = 0.0,
    tail_risk: float = 0.0,
    z_pressure: float = 0.0,
    latency_penalty: float = 0.0,
    signal_corr_penalty: float = 0.0,
    survival_hours: float = 0.0,
    drift_penalty: float = 0.0,
) -> float:
    """
    Fitness: crescimento logarítmico + sobrevivência, menos custos e redundâncias.
    Tudo em escala unificada e sem Sharpe puro.
    """
    capital_final = max(float(capital_final), 1e-9)
    capital_initial = max(float(capital_initial), 1e-9)
    growth = math.log1p(max(capital_final / capital_initial - 1.0, -0.999999))
    survival_bonus = 0.10 * math.log1p(max(survival_hours, 0.0))
    penalty = (
        0.01 * max(drawdown, 0.0)
        + 0.001 * max(fees, 0.0)
        + 0.05 * max(tail_risk, 0.0)
        + 0.001 * max(z_pressure, 0.0)
        + 0.01 * max(latency_penalty, 0.0)
        + 0.50 * max(signal_corr_penalty, 0.0)
        + 0.05 * max(drift_penalty, 0.0)
    )
    return float(growth + survival_bonus - penalty)
