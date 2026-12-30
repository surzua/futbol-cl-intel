"""Modelo baseline Dixon-Coles con decaimiento temporal y factores locales chilenos.

Pendiente de implementación en Vía A (modelo base histórico).
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DixonColesPrediction:
    """Tasas base de goles esperados y parámetro de correlación de empates."""

    lambda_h_base: float
    lambda_a_base: float
    rho: float = 0.0


class DixonColesModel:
    """Esqueleto del estimador Dixon-Coles para Primera División de Chile."""

    def fit(self, matches: object) -> "DixonColesModel":
        raise NotImplementedError("Pendiente de implementación en Vía A.")

    def predict_rates(self, home_team: str, away_team: str) -> DixonColesPrediction:
        raise NotImplementedError("Pendiente de implementación en Vía A.")
