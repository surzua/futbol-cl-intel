"""Ajuste log-lineal acotado con tanh y cálculo de matriz de probabilidades de Poisson.

Implementa la formulación matemática de docs/IDEA_PROYECTO.md (Sección 4):

    ln(λ_H^adj) = ln(λ_H^base) + α_XI * (δ_XI,H^of - δ_XI,A^def) + τ * tanh(S_news,H / κ)
    ln(λ_A^adj) = ln(λ_A^base) + α_XI * (δ_XI,A^of - δ_XI,H^def) + τ * tanh(S_news,A / κ)
"""

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from numpy.typing import NDArray

from features.schemas import MatchSnapshot
from noticias.schemas import CategoriaEvento, NewsEvent

TAU_DEFAULT: float = 0.12
KAPPA_DEFAULT: float = 1.0
GAMMA_DEFAULT: float = 0.02

# Priors conservadores iniciales por categoría para señales blandas S_news.
PESOS_CATEGORIA_DEFAULT: dict[CategoriaEvento, float] = {
    CategoriaEvento.BAJA_FISICA: -0.25,
    CategoriaEvento.DUDA_FISICA: -0.10,
    CategoriaEvento.SUSPENSION: -0.25,
    CategoriaEvento.ROTACION_COPA: -0.35,
    CategoriaEvento.CAMBIO_DT: -0.40,
    CategoriaEvento.CONFLICTO_INSTITUCIONAL: -0.50,
}

_CAMBIO_DT_PRETEMPORADA_RE = re.compile(
    r"\b("
    r"pretemporada|proxima campana|proxima temporada|"
    r"temporada 20\d{2}|para 20\d{2}|campana 20\d{2}"
    r")\b",
    re.IGNORECASE,
)
_CAMBIO_DT_CRISIS_RE = re.compile(
    r"\b(despid\w*|cesad[oa]s?|renunci\w*|interin[oa]s?|desvincul\w*|sale del banco)\b",
    re.IGNORECASE,
)


def _es_cambio_dt_planificado_pretemporada(evento: NewsEvent) -> bool:
    """True si un `cambio_dt` corresponde a un nombramiento normal de pretemporada sin crisis."""
    if evento.categoria != CategoriaEvento.CAMBIO_DT:
        return False
    norm = "".join(
        ch for ch in unicodedata.normalize("NFKD", evento.resumen) if not unicodedata.combining(ch)
    )
    return bool(_CAMBIO_DT_PRETEMPORADA_RE.search(norm) and not _CAMBIO_DT_CRISIS_RE.search(norm))


@dataclass(frozen=True, slots=True)
class TasasAjustadas:
    """Resultado del ajuste log-lineal sobre las tasas esperadas de goles."""

    lambda_h_adj: float
    lambda_a_adj: float
    ajuste_xi_h: float
    ajuste_xi_a: float
    ajuste_news_h: float
    ajuste_news_a: float


@dataclass(frozen=True, slots=True)
class ResultadoPoisson:
    """Distribución conjunta de marcadores y probabilidades 1X2 derivadas."""

    matriz: NDArray[np.float64]
    prob_local: float
    prob_empate: float
    prob_visita: float
    marcador_mas_probable: tuple[int, int]
    prob_marcador_mas_probable: float

    @property
    def probs_1x2(self) -> tuple[float, float, float]:
        """Tupla `(P(Local), P(Empate), P(Visita))`."""
        return (self.prob_local, self.prob_empate, self.prob_visita)


def _validar_finito_positivo(valor: float, nombre: str) -> None:
    if not math.isfinite(valor) or valor <= 0.0:
        raise ValueError(f"{nombre} debe ser finito y estrictamente mayor que 0; recibido {valor}.")


def _validar_finito_no_negativo(valor: float, nombre: str) -> None:
    if not math.isfinite(valor) or valor < 0.0:
        raise ValueError(f"{nombre} debe ser finito y mayor o igual a 0; recibido {valor}.")


def _validar_finito(valor: float, nombre: str) -> None:
    if not math.isfinite(valor):
        raise ValueError(f"{nombre} debe ser un número finito; recibido {valor}.")


def calcular_score_noticias(
    eventos: Sequence[NewsEvent],
    cutoff_ts: datetime,
    *,
    gamma: float = GAMMA_DEFAULT,
    pesos: Mapping[CategoriaEvento, float] | None = None,
    strict_cutoff: bool = True,
) -> float:
    """Calcula S_news = sum(w_cat(e) * c_e * exp(-gamma * delta_t_e)).

    Args:
        eventos: Secuencia de eventos estructurados `NewsEvent` para un equipo.
        cutoff_ts: Timestamp con zona horaria del corte temporal.
        gamma: Tasa de decaimiento exponencial por hora (>= 0).
        pesos: Mapa opcional de pesos por `CategoriaEvento`.
        strict_cutoff: Si es True, lanza `ValueError` si hay eventos posteriores a `cutoff_ts`
            para evitar data leakage silencioso. Si es False, los ignora.

    Returns:
        Score escalar agregado `S_news`.
    """
    if cutoff_ts.tzinfo is None or cutoff_ts.utcoffset() is None:
        raise ValueError("cutoff_ts debe incluir zona horaria (UTC estricto).")
    _validar_finito_no_negativo(gamma, "gamma")

    cutoff_utc = cutoff_ts.astimezone(UTC)
    mapa_pesos = PESOS_CATEGORIA_DEFAULT if pesos is None else pesos

    score = 0.0
    for evento in eventos:
        delta_horas = (cutoff_utc - evento.timestamp_utc).total_seconds() / 3600.0
        if delta_horas < 0.0:
            if strict_cutoff:
                raise ValueError(
                    "Evento posterior al cutoff_ts detectado (riesgo de data leakage): "
                    f"{evento.timestamp_utc.isoformat()} > {cutoff_utc.isoformat()}."
                )
            continue

        if evento.c_e == 0:
            continue
        if _es_cambio_dt_planificado_pretemporada(evento):
            continue

        peso = mapa_pesos.get(evento.categoria, 0.0)
        score += peso * evento.c_e * math.exp(-gamma * delta_horas)

    return score


def ajustar_tasas(
    lambda_h_base: float,
    lambda_a_base: float,
    *,
    delta_xi_h_of: float = 0.0,
    delta_xi_h_def: float = 0.0,
    delta_xi_a_of: float = 0.0,
    delta_xi_a_def: float = 0.0,
    s_news_h: float = 0.0,
    s_news_a: float = 0.0,
    tau: float = TAU_DEFAULT,
    kappa: float = KAPPA_DEFAULT,
    alpha_xi: float = 1.0,
) -> TasasAjustadas:
    """Aplica el ajuste log-lineal acotado con tanh sobre las tasas base (λ_H, λ_A).

    La contribución de noticias queda estrictamente acotada al intervalo [-τ, +τ]
    en escala logarítmica independientemente de cuántos eventos se acumulen.
    """
    _validar_finito_positivo(lambda_h_base, "lambda_h_base")
    _validar_finito_positivo(lambda_a_base, "lambda_a_base")
    _validar_finito_no_negativo(tau, "tau")
    _validar_finito_positivo(kappa, "kappa")
    _validar_finito_no_negativo(alpha_xi, "alpha_xi")

    for valor, nombre in (
        (delta_xi_h_of, "delta_xi_h_of"),
        (delta_xi_h_def, "delta_xi_h_def"),
        (delta_xi_a_of, "delta_xi_a_of"),
        (delta_xi_a_def, "delta_xi_a_def"),
        (s_news_h, "s_news_h"),
        (s_news_a, "s_news_a"),
    ):
        _validar_finito(valor, nombre)

    ajuste_xi_h = alpha_xi * (delta_xi_h_of - delta_xi_a_def)
    ajuste_xi_a = alpha_xi * (delta_xi_a_of - delta_xi_h_def)

    ajuste_news_h = tau * math.tanh(s_news_h / kappa)
    ajuste_news_a = tau * math.tanh(s_news_a / kappa)

    lambda_h_adj = math.exp(math.log(lambda_h_base) + ajuste_xi_h + ajuste_news_h)
    lambda_a_adj = math.exp(math.log(lambda_a_base) + ajuste_xi_a + ajuste_news_a)

    return TasasAjustadas(
        lambda_h_adj=lambda_h_adj,
        lambda_a_adj=lambda_a_adj,
        ajuste_xi_h=ajuste_xi_h,
        ajuste_xi_a=ajuste_xi_a,
        ajuste_news_h=ajuste_news_h,
        ajuste_news_a=ajuste_news_a,
    )


def ajustar_snapshot(
    snapshot: MatchSnapshot,
    *,
    tau: float = TAU_DEFAULT,
    kappa: float = KAPPA_DEFAULT,
    alpha_xi: float = 1.0,
) -> TasasAjustadas:
    """Atajo conveniente para calcular tasas ajustadas directamente desde un `MatchSnapshot`."""
    return ajustar_tasas(
        lambda_h_base=snapshot.lambda_h_base,
        lambda_a_base=snapshot.lambda_a_base,
        delta_xi_h_of=snapshot.delta_xi_h_of,
        delta_xi_h_def=snapshot.delta_xi_h_def,
        delta_xi_a_of=snapshot.delta_xi_a_of,
        delta_xi_a_def=snapshot.delta_xi_a_def,
        s_news_h=snapshot.s_news_h,
        s_news_a=snapshot.s_news_a,
        tau=tau,
        kappa=kappa,
        alpha_xi=alpha_xi,
    )


def acotar_rho_factible(lambda_h: float, lambda_a: float, rho: float) -> float:
    """Acota `rho` al intervalo factible de Dixon-Coles para `(lambda_h, lambda_a)`.

    Garantiza que los 4 factores de corrección (0-0, 1-0, 0-1, 1-1) sean
    estrictamente positivos incluso tras ajustes multimodales extremos.
    """
    _validar_finito_positivo(lambda_h, "lambda_h")
    _validar_finito_positivo(lambda_a, "lambda_a")
    _validar_finito(rho, "rho")
    if rho == 0.0:
        return 0.0

    margen = 1e-6
    rho_min = max(-1.0 / lambda_h, -1.0 / lambda_a) + margen
    rho_max = min(1.0 / (lambda_h * lambda_a), 1.0) - margen
    if rho_min >= rho_max:
        return 0.0
    return min(max(rho, rho_min), rho_max)


def _poisson_pmf_vector(lam: float, max_goals: int) -> NDArray[np.float64]:
    """Calcula P(X = k) para k = 0..max_goals en escala logarítmica para estabilidad numérica."""
    ks = np.arange(max_goals + 1, dtype=np.float64)
    log_fact = np.array([math.lgamma(k + 1) for k in range(max_goals + 1)], dtype=np.float64)
    log_pmf = ks * math.log(lam) - lam - log_fact
    return np.exp(log_pmf)


def calcular_matriz_poisson(
    lambda_h: float,
    lambda_a: float,
    *,
    max_goals: int = 10,
    rho: float = 0.0,
) -> ResultadoPoisson:
    """Calcula la matriz de probabilidades de marcadores, 1X2 y marcador más probable.

    Args:
        lambda_h: Tasa esperada de goles del equipo local (> 0).
        lambda_a: Tasa esperada de goles del equipo visitante (> 0).
        max_goals: Goles máximos considerados por equipo (matriz `(max_goals+1, max_goals+1)`).
        rho: Parámetro opcional de corrección Dixon-Coles para marcadores bajos
            (0-0, 1-0, 0-1, 1-1). Por defecto `0.0` (Poisson independiente puro).

    Returns:
        `ResultadoPoisson` con la matriz normalizada, probabilidades 1X2 que suman 1.0
        y el marcador `(goles_local, goles_visita)` más probable.
    """
    _validar_finito_positivo(lambda_h, "lambda_h")
    _validar_finito_positivo(lambda_a, "lambda_a")
    _validar_finito(rho, "rho")
    if max_goals < 1:
        raise ValueError(f"max_goals debe ser >= 1; recibido {max_goals}.")

    pmf_h = _poisson_pmf_vector(lambda_h, max_goals)
    pmf_a = _poisson_pmf_vector(lambda_a, max_goals)
    matriz = np.outer(pmf_h, pmf_a)

    if rho != 0.0:
        factores_dc = {
            (0, 0): 1.0 - lambda_h * lambda_a * rho,
            (0, 1): 1.0 + lambda_h * rho,
            (1, 0): 1.0 + lambda_a * rho,
            (1, 1): 1.0 - rho,
        }
        for (i, j), factor in factores_dc.items():
            if factor < 0.0:
                raise ValueError(
                    f"Parámetro rho={rho} produce factor Dixon-Coles negativo ({factor}) "
                    f"en marcador ({i}, {j}) para lambda_h={lambda_h}, lambda_a={lambda_a}."
                )
            matriz[i, j] *= factor

    total = float(matriz.sum())
    if total <= 0.0:
        raise ValueError("La suma de probabilidades de la matriz resultó no positiva.")
    matriz = matriz / total

    # Fila i = goles local, Columna j = goles visita:
    # Local gana si i > j (triángulo inferior estricto)
    # Empate si i == j (diagonal principal)
    # Visita gana si i < j (triángulo superior estricto)
    prob_local = float(np.tril(matriz, k=-1).sum())
    prob_empate = float(np.trace(matriz))
    prob_visita = float(np.triu(matriz, k=1).sum())

    idx_max = np.unravel_index(int(np.argmax(matriz)), matriz.shape)
    marcador_mas_probable = (int(idx_max[0]), int(idx_max[1]))
    prob_marcador = float(matriz[marcador_mas_probable])

    return ResultadoPoisson(
        matriz=matriz,
        prob_local=prob_local,
        prob_empate=prob_empate,
        prob_visita=prob_visita,
        marcador_mas_probable=marcador_mas_probable,
        prob_marcador_mas_probable=prob_marcador,
    )
