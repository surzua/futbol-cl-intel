"""Métricas propias de probabilidad (Log-Loss y Brier Score multiclase 1X2).

Pendiente de implementación en Vía A/C.
"""

from collections.abc import Sequence


def log_loss_1x2(
    probs: Sequence[tuple[float, float, float]],
    outcomes: Sequence[int],
) -> float:
    """Calcula el Log-Loss multiclase sobre probabilidades 1X2."""
    raise NotImplementedError("Pendiente de implementación en Vía A/C.")


def brier_score_1x2(
    probs: Sequence[tuple[float, float, float]],
    outcomes: Sequence[int],
) -> float:
    """Calcula el Brier Score multiclase sobre probabilidades 1X2."""
    raise NotImplementedError("Pendiente de implementación en Vía A/C.")
