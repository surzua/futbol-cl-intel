"""Contratos de datos Pydantic para eventos estructurados de noticias."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator


class CategoriaEvento(StrEnum):
    """Taxonomía cerrada de eventos deportivos/institucionales permitidos."""

    BAJA_FISICA = "baja_fisica"
    DUDA_FISICA = "duda_fisica"
    SUSPENSION = "suspension"
    ROTACION_COPA = "rotacion_copa"
    CAMBIO_DT = "cambio_dt"
    CONFLICTO_INSTITUCIONAL = "conflicto_institucional"


class NewsEvent(BaseModel):
    """Evento estructurado extraído de noticias deportivas bajo contrato estricto.

    Permite registrar eventos con una sola fuente (para trazabilidad y fusión
    posterior en deduplicación) y expone `c_e` / `es_confirmado` para aplicar el
    filtro anti-humo (>= 2 fuentes independientes o fuente oficial).
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    categoria: CategoriaEvento
    equipo: str = Field(min_length=1, description="Nombre normalizado del club.")
    jugador: str | None = Field(
        default=None,
        description="Nombre del jugador involucrado (opcional para eventos de club/DT).",
    )
    p_ausencia: float = Field(
        ge=0.0,
        le=1.0,
        description="Probabilidad estimada de ausencia en [0, 1].",
    )
    fuentes: list[str] = Field(
        min_length=1,
        description="Fuentes independientes que reportan el evento.",
    )
    fuente_oficial: bool = Field(
        default=False,
        description="True si proviene de comunicado o conferencia oficial del club/ANFP.",
    )
    timestamp_utc: AwareDatetime = Field(
        description="Timestamp estricto con zona horaria (normalizado a UTC).",
    )
    resumen: str = Field(
        min_length=1,
        max_length=500,
        description="Resumen factual breve del evento.",
    )

    @field_validator("jugador", mode="before")
    @classmethod
    def _normalizar_jugador_vacio(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("fuentes")
    @classmethod
    def _normalizar_y_deduplicar_fuentes(cls, value: list[str]) -> list[str]:
        fuentes_unicas: list[str] = []
        vistas: set[str] = set()
        for raw in value:
            limpia = raw.strip()
            if not limpia:
                continue
            clave = limpia.casefold()
            if clave not in vistas:
                vistas.add(clave)
                fuentes_unicas.append(limpia)
        if not fuentes_unicas:
            raise ValueError("Debe incluirse al menos una fuente no vacía.")
        return fuentes_unicas

    @field_validator("timestamp_utc")
    @classmethod
    def _convertir_a_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @property
    def num_fuentes_independientes(self) -> int:
        """Cantidad de fuentes independientes únicas que respaldan el evento."""
        return len(self.fuentes)

    @property
    def es_confirmado(self) -> bool:
        """True si cumple el filtro anti-humo (>= 2 fuentes o fuente oficial)."""
        return self.fuente_oficial or len(self.fuentes) >= 2

    @property
    def c_e(self) -> Literal[0, 1]:
        """Indicador binario del filtro anti-humo c_e en {0, 1}."""
        return 1 if self.es_confirmado else 0
