"""Interfaces para conectores de estadísticas históricas y de jugadores.

Nota: No implementa llamadas reales a APIs externas en esta etapa.
"""

from typing import Any, Protocol


class StatsConnector(Protocol):
    """Contrato base para conectores de datos estructurados (API-Football, FBref, etc.)."""

    def fetch_matches(self, season: int) -> list[dict[str, Any]]:
        """Retorna partidos y métricas por equipo de una temporada."""
        ...

    def fetch_player_stats(self, season: int) -> list[dict[str, Any]]:
        """Retorna métricas por 90 minutos de jugadores de una temporada."""
        ...
