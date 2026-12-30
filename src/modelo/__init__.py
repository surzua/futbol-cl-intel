"""Modelos probabilísticos: baseline Dixon-Coles y ajuste log-lineal acotado."""

from modelo.ajuste import (
    PESOS_CATEGORIA_DEFAULT,
    ResultadoPoisson,
    TasasAjustadas,
    ajustar_snapshot,
    ajustar_tasas,
    calcular_matriz_poisson,
    calcular_score_noticias,
)

__all__ = [
    "PESOS_CATEGORIA_DEFAULT",
    "ResultadoPoisson",
    "TasasAjustadas",
    "ajustar_snapshot",
    "ajustar_tasas",
    "calcular_matriz_poisson",
    "calcular_score_noticias",
]
