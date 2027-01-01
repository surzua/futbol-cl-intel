"""Métricas propias de probabilidad 1X2 y remoción de margen (*devig*) de cuotas.

Convención de índices 1X2 en todo el repositorio (consistente con `ResultadoPoisson.probs_1x2`):
    - `0` (`Resultado1X2.LOCAL`): victoria del equipo local (1)
    - `1` (`Resultado1X2.EMPATE`): empate (X)
    - `2` (`Resultado1X2.VISITA`): victoria del equipo visitante (2)
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum

import numpy as np
from scipy.optimize import brentq

EPS_LOG_LOSS_DEFAULT: float = 1e-15
_TOL_SUMA_PROBS: float = 1e-5


class Resultado1X2(IntEnum):
    """Codificación entera del resultado final 1X2."""

    LOCAL = 0
    EMPATE = 1
    VISITA = 2


class MetodoDevig(StrEnum):
    """Métodos soportados para remover el margen (*vig*) de cuotas decimales 1X2."""

    PROPORCIONAL = "proporcional"
    POTENCIA = "potencia"


@dataclass(frozen=True, slots=True)
class ResumenMetricas1X2:
    """Resumen estándar de evaluación probabilística para un conjunto de partidos."""

    n_partidos: int
    log_loss: float
    brier_score: float
    rps: float
    accuracy: float
    ece: float = 0.0


def resultado_desde_goles(home_goals: int, away_goals: int) -> Resultado1X2:
    """Convierte un marcador `(home_goals, away_goals)` al código `Resultado1X2`."""
    if home_goals < 0 or away_goals < 0:
        raise ValueError(f"Los goles deben ser >= 0; recibido ({home_goals}, {away_goals}).")
    if home_goals > away_goals:
        return Resultado1X2.LOCAL
    if home_goals == away_goals:
        return Resultado1X2.EMPATE
    return Resultado1X2.VISITA


def _validar_entrada_1x2(
    probs: Sequence[Sequence[float]],
    outcomes: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    if len(probs) == 0:
        raise ValueError("Se requiere al menos un partido para calcular métricas.")
    if len(probs) != len(outcomes):
        raise ValueError(
            f"Longitudes incompatibles: len(probs)={len(probs)} != len(outcomes)={len(outcomes)}."
        )

    filas: list[tuple[float, float, float]] = []
    for idx, fila in enumerate(probs):
        if len(fila) != 3:
            raise ValueError(
                f"Cada vector de probabilidades debe tener 3 elementos (Local, Empate, Visita); "
                f"fila {idx} tiene {len(fila)}."
            )
        p0, p1, p2 = float(fila[0]), float(fila[1]), float(fila[2])
        if not (math.isfinite(p0) and math.isfinite(p1) and math.isfinite(p2)):
            raise ValueError(f"Probabilidades no finitas en índice {idx}: {fila}.")
        if p0 < 0.0 or p1 < 0.0 or p2 < 0.0 or p0 > 1.0 or p1 > 1.0 or p2 > 1.0:
            raise ValueError(f"Probabilidades fuera de [0, 1] en índice {idx}: {fila}.")
        suma = p0 + p1 + p2
        if abs(suma - 1.0) > _TOL_SUMA_PROBS:
            raise ValueError(
                f"Las probabilidades 1X2 en índice {idx} deben sumar 1.0 (suma={suma:.6f})."
            )
        filas.append((p0, p1, p2))

    ys: list[int] = []
    for idx, y in enumerate(outcomes):
        if isinstance(y, bool) or not isinstance(y, int) or y not in (0, 1, 2):
            raise ValueError(
                f"Outcome inválido en índice {idx}: {y!r}. "
                "Debe ser 0 (Local), 1 (Empate) o 2 (Visita)."
            )
        ys.append(int(y))

    return np.asarray(filas, dtype=np.float64), np.asarray(ys, dtype=np.int64)


def log_loss_1x2(
    probs: Sequence[tuple[float, float, float]],
    outcomes: Sequence[int],
    *,
    eps: float = EPS_LOG_LOSS_DEFAULT,
) -> float:
    """Calcula el Log-Loss multiclase sobre probabilidades 1X2.

    Aplica *clipping* simétrico en `[eps, 1 - eps]` seguido de renormalización
    por fila para garantizar estabilidad numérica sin alterar probabilidades interiores.
    """
    if not math.isfinite(eps) or not (0.0 < eps < 0.5):
        raise ValueError(f"eps debe estar en (0, 0.5); recibido {eps}.")

    p_arr, y_arr = _validar_entrada_1x2(probs, outcomes)
    p_clip = np.clip(p_arr, eps, 1.0 - eps)
    p_clip = p_clip / p_clip.sum(axis=1, keepdims=True)
    p_observadas = p_clip[np.arange(len(y_arr)), y_arr]
    return float(-np.mean(np.log(p_observadas)))


def brier_score_1x2(
    probs: Sequence[tuple[float, float, float]],
    outcomes: Sequence[int],
) -> float:
    """Calcula el Brier Score multiclase sobre probabilidades 1X2 en `[0, 2]`.

    Definición estándar de Brier (1950):
        BS = (1 / N) * sum_i sum_{k=0}^2 (p_{i,k} - 1{y_i = k})^2
    """
    p_arr, y_arr = _validar_entrada_1x2(probs, outcomes)
    one_hot = np.zeros_like(p_arr)
    one_hot[np.arange(len(y_arr)), y_arr] = 1.0
    return float(np.mean(np.sum((p_arr - one_hot) ** 2, axis=1)))


def rps_1x2(
    probs: Sequence[tuple[float, float, float]],
    outcomes: Sequence[int],
) -> float:
    """Calcula el Ranked Probability Score (RPS) ordenado Local < Empate < Visita en `[0, 1]`.

    Penaliza más equivocar el ganador (Local vs. Visita) que fallar hacia Empate.
    """
    p_arr, y_arr = _validar_entrada_1x2(probs, outcomes)
    one_hot = np.zeros_like(p_arr)
    one_hot[np.arange(len(y_arr)), y_arr] = 1.0

    cdf_p = np.cumsum(p_arr, axis=1)[:, :2]
    cdf_y = np.cumsum(one_hot, axis=1)[:, :2]
    return float(np.mean(0.5 * np.sum((cdf_p - cdf_y) ** 2, axis=1)))


def ece_1x2(
    probs: Sequence[tuple[float, float, float]],
    outcomes: Sequence[int],
    *,
    n_bins: int = 10,
) -> float:
    """Calcula el Expected Calibration Error (ECE) multiclase promediado en las 3 clases 1X2.

    Mide la brecha absoluta ponderada entre probabilidad predicha y frecuencia empírica
    observada por clase (Local, Empate, Visita), útil para detectar sub/sobre-confianza
    o sesgos en probabilidad de empates.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins debe ser >= 1; recibido {n_bins}.")

    p_arr, y_arr = _validar_entrada_1x2(probs, outcomes)
    n_total = len(y_arr)
    bordes = np.linspace(0.0, 1.0, n_bins + 1)

    ece_por_clase: list[float] = []
    for clase in range(3):
        p_c = p_arr[:, clase]
        y_c = (y_arr == clase).astype(np.float64)
        ece_c = 0.0
        for b in range(n_bins):
            lo, hi = bordes[b], bordes[b + 1]
            mask = (p_c >= lo) & (p_c <= hi if b == n_bins - 1 else p_c < hi)
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            conf_media = float(np.mean(p_c[mask]))
            freq_real = float(np.mean(y_c[mask]))
            ece_c += (cnt / n_total) * abs(conf_media - freq_real)
        ece_por_clase.append(ece_c)

    return float(np.mean(ece_por_clase))


def resumen_evaluacion_1x2(
    probs: Sequence[tuple[float, float, float]],
    outcomes: Sequence[int],
) -> ResumenMetricas1X2:
    """Calcula Log-Loss, Brier Score, RPS, accuracy y ECE sobre predicciones 1X2."""
    p_arr, y_arr = _validar_entrada_1x2(probs, outcomes)
    pred_clases = np.argmax(p_arr, axis=1)
    accuracy = float(np.mean(pred_clases == y_arr))
    return ResumenMetricas1X2(
        n_partidos=len(y_arr),
        log_loss=log_loss_1x2(probs, outcomes),
        brier_score=brier_score_1x2(probs, outcomes),
        rps=rps_1x2(probs, outcomes),
        accuracy=accuracy,
        ece=ece_1x2(probs, outcomes),
    )


def _validar_cuotas_1x2(cuotas: Sequence[float]) -> tuple[float, float, float]:
    if len(cuotas) != 3:
        raise ValueError(
            f"Se esperan exactamente 3 cuotas decimales (Local, Empate, Visita); "
            f"recibido {len(cuotas)}."
        )
    o0, o1, o2 = float(cuotas[0]), float(cuotas[1]), float(cuotas[2])
    for nombre, valor in (("local", o0), ("empate", o1), ("visita", o2)):
        if not math.isfinite(valor) or valor <= 1.0:
            raise ValueError(
                f"La cuota decimal '{nombre}' debe ser finita y estrictamente > 1.0; "
                f"recibido {valor}."
            )
    return (o0, o1, o2)


def calcular_margen_cuotas(cuotas: tuple[float, float, float]) -> float:
    """Calcula el margen implícito (*overround* / *vig*) de cuotas decimales 1X2.

    Ejemplo: cuotas `(2.0, 3.4, 4.0)` implican `1/2.0 + 1/3.4 + 1/4.0 - 1 ≈ 0.0441` (4.41%).
    """
    o0, o1, o2 = _validar_cuotas_1x2(cuotas)
    return (1.0 / o0) + (1.0 / o1) + (1.0 / o2) - 1.0


def remover_vig_1x2(
    cuotas: tuple[float, float, float],
    *,
    metodo: MetodoDevig | str = MetodoDevig.POTENCIA,
) -> tuple[float, float, float]:
    """Convierte cuotas decimales 1X2 a probabilidades justas sin margen (*vig removed*).

    Métodos:
        - `MetodoDevig.PROPORCIONAL`: normalización multiplicativa clásica `q_i / sum(q)`.
        - `MetodoDevig.POTENCIA`: método de potencia (Clarke et al., 2017), encuentra el
          exponente `k > 0` tal que `sum((1 / o_i)^k) = 1`, corrigiendo el sesgo
          *favorite-longshot* presente en mercados de fútbol.
    """
    o0, o1, o2 = _validar_cuotas_1x2(cuotas)
    metodo_enum = MetodoDevig(metodo)
    q = np.array([1.0 / o0, 1.0 / o1, 1.0 / o2], dtype=np.float64)
    suma_q = float(q.sum())

    if metodo_enum == MetodoDevig.PROPORCIONAL or abs(suma_q - 1.0) <= 1e-12:
        probs = q / suma_q
        return (float(probs[0]), float(probs[1]), float(probs[2]))

    def objetivo(k: float) -> float:
        return float(np.sum(q**k) - 1.0)

    if suma_q > 1.0:
        lo = 1.0
        hi = 2.0
        while objetivo(hi) > 0.0:
            hi *= 2.0
    else:
        lo = 1e-9
        hi = 1.0

    k_opt = float(brentq(objetivo, lo, hi, xtol=1e-12, rtol=1e-12))
    probs = q**k_opt
    probs = probs / probs.sum()
    return (float(probs[0]), float(probs[1]), float(probs[2]))
