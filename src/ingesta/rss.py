"""Interfaces para conectores de feeds RSS de medios deportivos chilenos.

Nota: No implementa scraping ni llamadas HTTP externas en esta etapa.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True, slots=True)
class RawNewsItem:
    """Artículo crudo capturado desde un feed RSS con timestamp de publicación UTC."""

    source: str
    url: str
    title: str
    summary: str
    published_at_utc: datetime


class RSSConnector(Protocol):
    """Contrato base para ingesta de feeds RSS."""

    def fetch_latest(self) -> list[RawNewsItem]:
        """Obtiene los artículos recientes del feed."""
        ...
