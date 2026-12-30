"""Cálculo del impacto cuantitativo de bajas y rotaciones (δ_XI).

Según docs/IDEA_PROYECTO.md (Sección 4):
    δ_XI = -sum(p_i * (v_i - v_reemplazo(i)))
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AusenciaXI:
    """Jugador titular habitual con probabilidad de ausencia y métricas por 90 min."""

    jugador: str
    p_ausencia: float
    valor_titular_of: float
    valor_reemplazo_of: float
    valor_titular_def: float
    valor_reemplazo_def: float


def calcular_delta_xi(ausencias: Sequence[AusenciaXI]) -> tuple[float, float]:
    """Retorna `(delta_xi_of, delta_xi_def)` a partir de las bajas/dudas del XI habitual."""
    raise NotImplementedError("Pendiente de implementación en Vía C (integración de jugadores).")
