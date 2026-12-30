"""Deduplicación semántica y fusión de fuentes independientes de noticias.

Pendiente de implementación en la fase de radar de noticias (Vía B).
"""

from collections.abc import Sequence

from noticias.schemas import NewsEvent


def deduplicar_eventos(eventos: Sequence[NewsEvent]) -> list[NewsEvent]:
    """Agrupa reportes redundantes del mismo evento acumulando sus fuentes independientes."""
    raise NotImplementedError("Pendiente de implementación en Vía B (radar de noticias).")
