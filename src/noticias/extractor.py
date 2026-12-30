"""Extractor LLM con salida estructurada a esquemas Pydantic (`NewsEvent`).

Pendiente de implementación en la fase de radar de noticias (Vía B).
"""

from ingesta.rss import RawNewsItem
from noticias.schemas import NewsEvent


def extraer_eventos(articulo: RawNewsItem) -> list[NewsEvent]:
    """Extrae eventos discretos validados contra `NewsEvent` desde un artículo crudo."""
    raise NotImplementedError("Pendiente de implementación en Vía B (extractor LLM).")
