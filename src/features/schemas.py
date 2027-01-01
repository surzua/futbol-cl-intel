"""Contratos de datos Pydantic para snapshots temporales del feature store."""

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator


class HorizonteSnapshot(StrEnum):
    """Horizontes discretos de congelación de features pre-partido."""

    T_24H = "T-24h"
    T_45M = "T-45m"


class MatchSnapshot(BaseModel):
    """Snapshot inmutable de estado pre-partido con corte temporal estricto.

    Separa explícitamente los componentes ofensivos y defensivos de δ_XI
    y los scores de noticias de local y visita según docs/IDEA_PROYECTO.md (Sección 4).
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    match_id: str = Field(min_length=1, description="Identificador único del partido.")
    horizonte: HorizonteSnapshot = Field(description="Corte temporal del snapshot (T-24h o T-45m).")
    cutoff_ts: AwareDatetime = Field(
        description="Timestamp UTC de corte estricto; ningún dato posterior puede entrar.",
    )
    kickoff_ts: AwareDatetime | None = Field(
        default=None,
        description="Timestamp UTC del pitazo inicial (opcional, valida cutoff_ts < kickoff_ts).",
    )
    lambda_h_base: float = Field(gt=0.0, description="Tasa base de goles esperados del local.")
    lambda_a_base: float = Field(gt=0.0, description="Tasa base de goles esperados de la visita.")
    rho: float = Field(
        default=0.0,
        ge=-0.99,
        le=0.99,
        description="Parámetro de correlación Dixon-Coles congelado con el snapshot.",
    )
    delta_xi_h_of: float = Field(
        default=0.0,
        description="Impacto ofensivo de ausencias/rotaciones en el XI local (δ_XI,H^of).",
    )
    delta_xi_h_def: float = Field(
        default=0.0,
        description="Impacto defensivo de ausencias/rotaciones en el XI local (δ_XI,H^def).",
    )
    delta_xi_a_of: float = Field(
        default=0.0,
        description="Impacto ofensivo de ausencias/rotaciones en el XI visitante (δ_XI,A^of).",
    )
    delta_xi_a_def: float = Field(
        default=0.0,
        description="Impacto defensivo de ausencias/rotaciones en el XI visitante (δ_XI,A^def).",
    )
    s_news_h: float = Field(
        default=0.0,
        description="Score agregado de señales blandas de noticias para el equipo local.",
    )
    s_news_a: float = Field(
        default=0.0,
        description="Score agregado de señales blandas de noticias para el equipo visitante.",
    )

    @field_validator("cutoff_ts", "kickoff_ts")
    @classmethod
    def _convertir_a_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _validar_cutoff_previo_a_kickoff(self) -> "MatchSnapshot":
        if self.kickoff_ts is not None and self.cutoff_ts >= self.kickoff_ts:
            raise ValueError("cutoff_ts debe ser estrictamente anterior a kickoff_ts.")
        return self
