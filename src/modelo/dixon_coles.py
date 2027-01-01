"""Modelo baseline Dixon-Coles con decaimiento temporal y factores locales chilenos.

Implementa la estimación por máxima verosimilitud (MLE) de Dixon & Coles (1997)
con parametrización centrada en cero para los ratings de ataque y defensa:

    ln(λ_H) = μ_0 + γ + α_H - β_A + θ_alt * 1{altitud_alta} + θ_sint * 1{sintetico}
    ln(λ_A) = μ_0 + α_A - β_H

donde:
    - `sum(α_t) = 0` (`α_t > 0` indica ataque sobre el promedio de la liga),
    - `sum(β_t) = 0` (`β_t > 0` indica defensa sobre el promedio; recibe menos goles),
    - `γ` es la ventaja de localía base,
    - `ρ` corrige la dependencia en marcadores bajos (0-0, 1-0, 0-1, 1-1),
    - los pesos temporales son `w_m = exp(-xi * delta_dias_m)` respecto a `fecha_referencia`,
    - y una regularización L2 suave (`l2_reg`) estabiliza muestras pequeñas (~240 partidos/año).
"""

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from ingesta.catalogo import buscar_equipo, es_estadio_alternativo, obtener_factores_partido
from modelo.ajuste import ResultadoPoisson, acotar_rho_factible, calcular_matriz_poisson

XI_DEFAULT: float = 0.003  # Vida media aproximada de ~231 días (alta rotación anual en Chile)
XI_XG_DEFAULT: float = 0.0025  # Decaimiento óptimo calibrado para régimen xG-blended
L2_REG_DEFAULT: float = 8.0  # Regularización L2 calibrada para goles puros 2022–2026
L2_REG_XG_DEFAULT: float = 2.5  # Regularización L2 calibrada para régimen xG-blended
L2_REG_LOCALES_DEFAULT: float = 8.0  # Regularización L2 conservadora para factores de contexto
PRIOR_ASCENDIDO_DEFAULT: float = -0.15  # Prior log-rate para equipos recién ascendidos
PRIOR_GRANDE_DEFAULT: float = 0.18  # Prior estructural para los 3 clubes grandes (presupuesto)
L2_ADAPTATIVO_ESCALA_DEFAULT: float = 3.0  # Contracción adicional con pocos partidos efectivos
L2_ADAPTATIVO_REF_PESO_DEFAULT: float = 8.0  # Masa efectiva de transición del L2 adaptativo
DESCUENTO_INTER_TEMPORADA_DEFAULT: float = 0.75  # Descuento multiplicativo por salto de año
PESO_XG_PROD_DEFAULT: float = 0.75  # Peso óptimo de xG proxy en walk-forward 2022–2026
DIAS_CONGESTION_DEFAULT: float = 4.5  # Umbral de descanso corto (partido entre semana / copas)
MIN_PARTIDOS_INCENTIVOS_CIERRE: int = 26  # Últimas 4 fechas del torneo de 30 jornadas
RHO_BOUNDS_DEFAULT: tuple[float, float] = (-0.35, 0.35)
_TAU_MIN_ESTABLE: float = 1e-9


@dataclass(frozen=True, slots=True)
class PartidoHistorico:
    """Registro mínimo de un partido disputado para ajustar el modelo Dixon-Coles."""

    fecha: date | datetime
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    home_xg: float | None = None
    away_xg: float | None = None
    altitud_alta: bool | None = None
    superficie_sintetica: bool | None = None
    estadio: str | None = None
    season: int | None = None
    estadio_alternativo: bool | None = None
    congestion_h: float = 0.0
    congestion_a: float = 0.0
    diferencial_incentivos: float = 0.0

    def __post_init__(self) -> None:
        if not self.home_team.strip() or not self.away_team.strip():
            raise ValueError("home_team y away_team deben ser cadenas no vacías.")
        if self.home_team == self.away_team:
            raise ValueError(f"Un equipo no puede jugar contra sí mismo: {self.home_team!r}.")
        if self.home_goals < 0 or self.away_goals < 0:
            raise ValueError(
                f"Los goles deben ser >= 0; recibido ({self.home_goals}, {self.away_goals})."
            )
        for nombre, xg in (("home_xg", self.home_xg), ("away_xg", self.away_xg)):
            if xg is not None and (not math.isfinite(xg) or xg < 0.0):
                raise ValueError(f"{nombre} debe ser finito y >= 0; recibido {xg}.")
        for nombre, val in (
            ("congestion_h", self.congestion_h),
            ("congestion_a", self.congestion_a),
            ("diferencial_incentivos", self.diferencial_incentivos),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{nombre} debe ser finito; recibido {val}.")


@dataclass(frozen=True, slots=True)
class DixonColesPrediction:
    """Tasas base de goles esperados y parámetro de correlación de empates."""

    lambda_h_base: float
    lambda_a_base: float
    rho: float = 0.0


@dataclass(frozen=True, slots=True)
class RatingEquipo:
    """Rating estimado de un equipo en escala logarítmica centrado en cero."""

    equipo: str
    ataque: float
    defensa: float

    @property
    def fuerza_neta(self) -> float:
        """Suma `ataque + defensa` como indicador resumen de calidad relativa."""
        return self.ataque + self.defensa


@dataclass(frozen=True, slots=True)
class ContextoPartidoCausal:
    """Covariables causales calculadas estrictamente con información previa al partido."""

    congestion_h: float = 0.0
    congestion_a: float = 0.0
    diferencial_incentivos: float = 0.0


def _normalizar_fecha_utc(valor: date | datetime) -> datetime:
    if isinstance(valor, datetime):
        return valor.astimezone(UTC) if valor.tzinfo is not None else valor.replace(tzinfo=UTC)
    return datetime(valor.year, valor.month, valor.day, tzinfo=UTC)


def _a_timestamp_dias(valor: date | datetime) -> float:
    """Convierte `date` o `datetime` a días desde la época Unix en UTC."""
    return _normalizar_fecha_utc(valor).timestamp() / 86400.0


def _incentivo_equipo_tabla(
    equipo: str,
    *,
    puntos_tabla: dict[str, int],
    partidos_jugados: dict[str, int],
    total_fechas: int = 30,
) -> float:
    """Evalúa el nivel de motivación competitiva en la recta final del campeonato.

    Retorna:
        - `-1.0`: matemáticamente descendido (ni ganando todo alcanza el puesto 14°).
        - `+1.0`: peleando el título o la permanencia directa.
        - `+0.5`: peleando cupos a Libertadores (3°) o Sudamericana (7°).
        - `0.0`: mitad de tabla sin riesgo de descenso ni alcance a copas.
    """
    if len(puntos_tabla) < 15:
        return 0.0
    ranking = sorted(puntos_tabla.items(), key=lambda kv: (-kv[1], kv[0]))
    pts_1 = ranking[0][1]
    pts_3 = ranking[2][1]
    pts_7 = ranking[6][1]
    pts_14 = ranking[13][1]
    pts_15 = ranking[14][1]

    gp = partidos_jugados.get(equipo, 0)
    rem_pts = max(0, (total_fechas - gp) * 3)
    pts = puntos_tabla.get(equipo, 0)

    if pts + rem_pts < pts_14:
        return -1.0
    pelea_titulo = (pts + rem_pts >= pts_1) and (pts_1 - pts <= rem_pts)
    pelea_descenso = (pts - pts_15 <= rem_pts) and (pts + rem_pts >= pts_14)
    if pelea_titulo or pelea_descenso:
        return 1.0
    pelea_copa = abs(pts - pts_7) <= rem_pts or abs(pts - pts_3) <= rem_pts
    if pelea_copa:
        return 0.5
    return 0.0


def calcular_contexto_partido_causal(
    partidos_previos: Sequence[PartidoHistorico],
    *,
    home_team: str,
    away_team: str,
    fecha_partido: date | datetime,
    season: int | None = None,
    partidos_copas: Sequence[tuple[datetime, str]] = (),
    dias_congestion: float = DIAS_CONGESTION_DEFAULT,
    min_partidos_cierre: int = MIN_PARTIDOS_INCENTIVOS_CIERRE,
) -> ContextoPartidoCausal:
    """Calcula congestión de calendario e incentivos de tabla usando solo partidos previos.

    Anti-*leakage*: ignora cualquier partido con fecha >= fecha calendario del partido
    objetivo (o timestamp >= `fecha_partido` si incluye hora).
    """
    ref_utc = _normalizar_fecha_utc(fecha_partido)
    temp_obj = int(season) if season is not None else ref_utc.year

    ultimo_h: datetime | None = None
    ultimo_a: datetime | None = None
    puntos_temp: dict[str, int] = defaultdict(int)
    jugados_temp: dict[str, int] = defaultdict(int)

    for p in partidos_previos:
        dt_p = _normalizar_fecha_utc(p.fecha)
        if dt_p >= ref_utc:
            continue
        if (p.home_team == home_team or p.away_team == home_team) and (
            ultimo_h is None or dt_p > ultimo_h
        ):
            ultimo_h = dt_p
        if (p.home_team == away_team or p.away_team == away_team) and (
            ultimo_a is None or dt_p > ultimo_a
        ):
            ultimo_a = dt_p

        temp_p = int(p.season) if p.season is not None else dt_p.year
        if temp_p == temp_obj:
            jugados_temp[p.home_team] += 1
            jugados_temp[p.away_team] += 1
            if p.home_goals > p.away_goals:
                puntos_temp[p.home_team] += 3
            elif p.home_goals == p.away_goals:
                puntos_temp[p.home_team] += 1
                puntos_temp[p.away_team] += 1
            else:
                puntos_temp[p.away_team] += 3

    for dt_copa, eq_copa in partidos_copas:
        dt_c = _normalizar_fecha_utc(dt_copa)
        if dt_c >= ref_utc:
            continue
        if eq_copa == home_team and (ultimo_h is None or dt_c > ultimo_h):
            ultimo_h = dt_c
        if eq_copa == away_team and (ultimo_a is None or dt_c > ultimo_a):
            ultimo_a = dt_c

    cong_h = (
        1.0
        if (
            ultimo_h is not None
            and (ref_utc - ultimo_h).total_seconds() / 86400.0 <= dias_congestion
        )
        else 0.0
    )
    cong_a = (
        1.0
        if (
            ultimo_a is not None
            and (ref_utc - ultimo_a).total_seconds() / 86400.0 <= dias_congestion
        )
        else 0.0
    )

    dif_inc = 0.0
    if (
        jugados_temp.get(home_team, 0) >= min_partidos_cierre
        and jugados_temp.get(away_team, 0) >= min_partidos_cierre
    ):
        dif_inc = _incentivo_equipo_tabla(
            home_team,
            puntos_tabla=puntos_temp,
            partidos_jugados=jugados_temp,
        ) - _incentivo_equipo_tabla(
            away_team,
            puntos_tabla=puntos_temp,
            partidos_jugados=jugados_temp,
        )

    return ContextoPartidoCausal(
        congestion_h=cong_h,
        congestion_a=cong_a,
        diferencial_incentivos=dif_inc,
    )


def enriquecer_partidos_con_contexto_causal(
    partidos: Sequence[PartidoHistorico],
    *,
    partidos_copas: Sequence[tuple[datetime, str]] = (),
    dias_congestion: float = DIAS_CONGESTION_DEFAULT,
    min_partidos_cierre: int = MIN_PARTIDOS_INCENTIVOS_CIERRE,
) -> list[PartidoHistorico]:
    """Agrega `congestion_h`, `congestion_a` y `diferencial_incentivos` de forma causal por día."""
    if not partidos:
        return []

    indexados = list(enumerate(partidos))
    por_dia: dict[date, list[tuple[int, PartidoHistorico]]] = defaultdict(list)
    for idx, p in indexados:
        por_dia[_normalizar_fecha_utc(p.fecha).date()].append((idx, p))

    copas_ordenadas = sorted(
        ((_normalizar_fecha_utc(dt), eq) for dt, eq in partidos_copas),
        key=lambda x: x[0],
    )
    ptr_copa = 0

    ultimo_partido: dict[str, datetime] = {}
    puntos_por_temp: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    jugados_por_temp: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    salida: list[PartidoHistorico | None] = [None] * len(partidos)

    for dia in sorted(por_dia.keys()):
        corte_dia = datetime(dia.year, dia.month, dia.day, tzinfo=UTC)
        while ptr_copa < len(copas_ordenadas) and copas_ordenadas[ptr_copa][0] < corte_dia:
            dt_c, eq_c = copas_ordenadas[ptr_copa]
            if eq_c not in ultimo_partido or dt_c > ultimo_partido[eq_c]:
                ultimo_partido[eq_c] = dt_c
            ptr_copa += 1

        lote = por_dia[dia]
        # 1. Calcular contexto de todo el día antes de actualizar tabla/fechas (anti-leakage)
        for orig_idx, p in lote:
            dt_p = _normalizar_fecha_utc(p.fecha)
            temp_p = int(p.season) if p.season is not None else dt_p.year
            uh = ultimo_partido.get(p.home_team)
            ua = ultimo_partido.get(p.away_team)
            cong_h = (
                1.0
                if (uh is not None and (dt_p - uh).total_seconds() / 86400.0 <= dias_congestion)
                else 0.0
            )
            cong_a = (
                1.0
                if (ua is not None and (dt_p - ua).total_seconds() / 86400.0 <= dias_congestion)
                else 0.0
            )

            pts_t = puntos_por_temp[temp_p]
            gp_t = jugados_por_temp[temp_p]
            dif_inc = 0.0
            if (
                gp_t.get(p.home_team, 0) >= min_partidos_cierre
                and gp_t.get(p.away_team, 0) >= min_partidos_cierre
            ):
                dif_inc = _incentivo_equipo_tabla(
                    p.home_team,
                    puntos_tabla=pts_t,
                    partidos_jugados=gp_t,
                ) - _incentivo_equipo_tabla(
                    p.away_team,
                    puntos_tabla=pts_t,
                    partidos_jugados=gp_t,
                )

            salida[orig_idx] = replace(
                p,
                congestion_h=cong_h,
                congestion_a=cong_a,
                diferencial_incentivos=dif_inc,
            )

        # 2. Actualizar estado solo después de procesar todos los partidos del día
        for _, p in lote:
            dt_p = _normalizar_fecha_utc(p.fecha)
            temp_p = int(p.season) if p.season is not None else dt_p.year
            if p.home_team not in ultimo_partido or dt_p > ultimo_partido[p.home_team]:
                ultimo_partido[p.home_team] = dt_p
            if p.away_team not in ultimo_partido or dt_p > ultimo_partido[p.away_team]:
                ultimo_partido[p.away_team] = dt_p
            jugados_por_temp[temp_p][p.home_team] += 1
            jugados_por_temp[temp_p][p.away_team] += 1
            if p.home_goals > p.away_goals:
                puntos_por_temp[temp_p][p.home_team] += 3
            elif p.home_goals == p.away_goals:
                puntos_por_temp[temp_p][p.home_team] += 1
                puntos_por_temp[temp_p][p.away_team] += 1
            else:
                puntos_por_temp[temp_p][p.away_team] += 3

    return [p for p in salida if p is not None]


_acotar_rho_factible = acotar_rho_factible


def _resolver_factores_partido(partido: PartidoHistorico) -> tuple[bool, bool]:
    """Obtiene `(altitud_alta, superficie_sintetica)` usando estadio real o catálogo del club."""
    alt = partido.altitud_alta
    sint = partido.superficie_sintetica
    if alt is None or sint is None:
        factores = obtener_factores_partido(
            partido.home_team,
            estadio=partido.estadio,
            fecha=partido.fecha,
        )
        if factores is not None:
            if alt is None:
                alt = factores.es_altura
            if sint is None:
                sint = factores.es_sintetico
    return (bool(alt) if alt is not None else False, bool(sint) if sint is not None else False)


def _resolver_es_altura_visita(away_team: str) -> bool:
    club = buscar_equipo(away_team)
    return bool(club.es_altura) if club is not None else False


def _resolver_estadio_alternativo(
    home_team: str,
    estadio: str | None,
    override: bool | None = None,
) -> bool:
    if override is not None:
        return bool(override)
    return es_estadio_alternativo(home_team, estadio)


class DixonColesModel:
    """Estimador Dixon-Coles con decaimiento temporal y factores estructurales opcionales."""

    def __init__(
        self,
        *,
        xi: float = XI_DEFAULT,
        l2_reg: float = L2_REG_DEFAULT,
        l2_reg_locales: float | None = None,
        usar_factores_locales: bool = False,
        usar_altitud_bilateral: bool = False,
        usar_estadio_alternativo: bool = False,
        usar_descanso: bool = False,
        usar_incentivos_cierre: bool = False,
        peso_xg: float = 0.0,
        prior_ascendido: float = 0.0,
        prior_grande: float = 0.0,
        l2_adaptativo: bool = False,
        descuento_inter_temporada: float = 1.0,
        rho_bounds: tuple[float, float] = RHO_BOUNDS_DEFAULT,
    ) -> None:
        if not math.isfinite(xi) or xi < 0.0:
            raise ValueError(f"xi debe ser finito y >= 0; recibido {xi}.")
        if not math.isfinite(l2_reg) or l2_reg < 0.0:
            raise ValueError(f"l2_reg debe ser finito y >= 0; recibido {l2_reg}.")
        if l2_reg_locales is not None and (
            not math.isfinite(l2_reg_locales) or l2_reg_locales < 0.0
        ):
            raise ValueError(f"l2_reg_locales debe ser finito y >= 0; recibido {l2_reg_locales}.")
        if not math.isfinite(peso_xg) or not (0.0 <= peso_xg <= 1.0):
            raise ValueError(f"peso_xg debe ser finito y estar en [0, 1]; recibido {peso_xg}.")
        if not math.isfinite(prior_ascendido) or not (-2.0 <= prior_ascendido <= 2.0):
            raise ValueError(
                f"prior_ascendido debe ser finito y estar en [-2, 2]; recibido {prior_ascendido}."
            )
        if not math.isfinite(prior_grande) or not (-2.0 <= prior_grande <= 2.0):
            raise ValueError(
                f"prior_grande debe ser finito y estar en [-2, 2]; recibido {prior_grande}."
            )
        if not math.isfinite(descuento_inter_temporada) or not (
            0.0 < descuento_inter_temporada <= 1.0
        ):
            raise ValueError(
                "descuento_inter_temporada debe ser finito y estar en (0, 1]; "
                f"recibido {descuento_inter_temporada}."
            )
        if len(rho_bounds) != 2 or rho_bounds[0] >= rho_bounds[1]:
            raise ValueError(f"rho_bounds inválido: {rho_bounds}.")

        self.xi = float(xi)
        self.l2_reg = float(l2_reg)
        self.l2_reg_locales = float(l2_reg if l2_reg_locales is None else l2_reg_locales)
        self.usar_factores_locales = bool(usar_factores_locales)
        self.usar_altitud_bilateral = bool(usar_altitud_bilateral)
        self.usar_estadio_alternativo = bool(usar_estadio_alternativo)
        self.usar_descanso = bool(usar_descanso)
        self.usar_incentivos_cierre = bool(usar_incentivos_cierre)
        self.peso_xg = float(peso_xg)
        self.prior_ascendido = float(prior_ascendido)
        self.prior_grande = float(prior_grande)
        self.l2_adaptativo = bool(l2_adaptativo)
        self.descuento_inter_temporada = float(descuento_inter_temporada)
        self.rho_bounds = (float(rho_bounds[0]), float(rho_bounds[1]))

        self._fitted: bool = False
        self._equipos: tuple[str, ...] = ()
        self._idx_equipo: dict[str, int] = {}
        self.mu_0: float = 0.0
        self.home_adv: float = 0.0
        self.rho: float = 0.0
        self.theta_altitud: float = 0.0
        self.theta_sintetico: float = 0.0
        self.coeficientes_contexto: dict[str, float] = {}
        self.ataque: dict[str, float] = {}
        self.defensa: dict[str, float] = {}
        self.n_partidos_entrenamiento: int = 0
        self.n_partidos_con_xg: int = 0
        self.log_verosimilitud_: float = float("nan")
        self.converged_: bool = False

    def _nombres_covariables(self) -> tuple[str, ...]:
        nombres: list[str] = []
        if self.usar_factores_locales:
            if self.usar_altitud_bilateral:
                nombres.extend(
                    ("alt_choque_u", "alt_choque_v", "alt_bajada_u", "alt_bajada_v", "sintetico")
                )
            else:
                nombres.extend(("altitud", "sintetico"))
        if self.usar_estadio_alternativo:
            nombres.append("estadio_alternativo")
        if self.usar_descanso:
            nombres.append("descanso_congestion")
        if self.usar_incentivos_cierre:
            nombres.append("incentivos_cierre")
        return tuple(nombres)

    def _fila_covariables(
        self,
        *,
        alt_h: bool,
        alt_a_club: bool,
        sint_h: bool,
        est_alt: bool,
        congestion_h: float,
        congestion_a: float,
        diferencial_incentivos: float,
    ) -> tuple[list[float], list[float]]:
        xu: list[float] = []
        xv: list[float] = []
        if self.usar_factores_locales:
            if self.usar_altitud_bilateral:
                choque = 1.0 if (alt_h and not alt_a_club) else 0.0
                bajada = 1.0 if (alt_a_club and not alt_h) else 0.0
                xu.extend([choque, 0.0, bajada, 0.0, 1.0 if sint_h else 0.0])
                xv.extend([0.0, -choque, 0.0, -bajada, 0.0])
            else:
                xu.extend([1.0 if alt_h else 0.0, 1.0 if sint_h else 0.0])
                xv.extend([0.0, 0.0])
        if self.usar_estadio_alternativo:
            xu.append(1.0 if est_alt else 0.0)
            xv.append(0.0)
        if self.usar_descanso:
            xu.append(-float(congestion_h))
            xv.append(-float(congestion_a))
        if self.usar_incentivos_cierre:
            xu.append(0.5 * float(diferencial_incentivos))
            xv.append(-0.5 * float(diferencial_incentivos))
        return xu, xv

    def _verificar_ajustado(self) -> None:
        if not self._fitted:
            raise RuntimeError("El modelo DixonColesModel aún no ha sido ajustado con `.fit()`.")

    def _desempaquetar_parametros(
        self,
        params: NDArray[np.float64],
        n_equipos: int,
    ) -> tuple[
        float,
        float,
        float,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        n_libre = n_equipos - 1
        n_cov = len(self._nombres_covariables())
        mu_0 = float(params[0])
        gamma = float(params[1])
        rho = float(params[2])
        offset = 3 + n_cov
        thetas = params[3:offset]

        alpha_libre = params[offset : offset + n_libre]
        beta_libre = params[offset + n_libre : offset + 2 * n_libre]

        alpha = np.empty(n_equipos, dtype=np.float64)
        alpha[:-1] = alpha_libre
        alpha[-1] = -float(np.sum(alpha_libre))

        beta = np.empty(n_equipos, dtype=np.float64)
        beta[:-1] = beta_libre
        beta[-1] = -float(np.sum(beta_libre))

        return mu_0, gamma, rho, thetas, alpha, beta

    def _objetivo_y_gradiente(
        self,
        params: NDArray[np.float64],
        *,
        n_equipos: int,
        h_idx: NDArray[np.int64],
        a_idx: NDArray[np.int64],
        x_goals: NDArray[np.float64] | NDArray[np.int64],
        y_goals: NDArray[np.float64] | NDArray[np.int64],
        weights: NDArray[np.float64],
        m_00: NDArray[np.bool_],
        m_10: NDArray[np.bool_],
        m_01: NDArray[np.bool_],
        m_11: NDArray[np.bool_],
        alt_mask: NDArray[np.float64] | None = None,
        sint_mask: NDArray[np.float64] | None = None,
        cov_u: NDArray[np.float64] | None = None,
        cov_v: NDArray[np.float64] | None = None,
        att_prior: NDArray[np.float64] | None = None,
        def_prior: NDArray[np.float64] | None = None,
        l2_vec: NDArray[np.float64] | None = None,
    ) -> tuple[float, NDArray[np.float64]]:
        mu_0, gamma, rho, thetas, alpha, beta = self._desempaquetar_parametros(params, n_equipos)
        n_cov = len(thetas)

        if cov_u is None or cov_v is None:
            if n_cov == 2 and alt_mask is not None and sint_mask is not None:
                cov_u = np.column_stack((alt_mask, sint_mask))
                cov_v = np.zeros_like(cov_u)
            else:
                cov_u = np.zeros((len(h_idx), n_cov), dtype=np.float64)
                cov_v = np.zeros((len(h_idx), n_cov), dtype=np.float64)

        u = mu_0 + gamma + alpha[h_idx] - beta[a_idx]
        v = mu_0 + alpha[a_idx] - beta[h_idx]
        if n_cov > 0:
            u = u + cov_u @ thetas
            v = v + cov_v @ thetas

        # Evitar overflow numérico durante pasos de prueba de L-BFGS-B
        if np.any(u > 10.0) or np.any(v > 10.0) or np.any(u < -10.0) or np.any(v < -10.0):
            return 1e12, np.zeros_like(params)

        lam = np.exp(u)
        mu = np.exp(v)

        tau = np.ones_like(lam)
        dlogtau_du = np.zeros_like(lam)
        dlogtau_dv = np.zeros_like(lam)
        dlogtau_drho = np.zeros_like(lam)

        if np.any(m_00):
            lm = lam[m_00] * mu[m_00]
            t00 = 1.0 - lm * rho
            if np.any(t00 <= _TAU_MIN_ESTABLE):
                return 1e12, np.zeros_like(params)
            tau[m_00] = t00
            dlogtau_du[m_00] = (-lm * rho) / t00
            dlogtau_dv[m_00] = (-lm * rho) / t00
            dlogtau_drho[m_00] = -lm / t00

        if np.any(m_10):
            t10 = 1.0 + mu[m_10] * rho
            if np.any(t10 <= _TAU_MIN_ESTABLE):
                return 1e12, np.zeros_like(params)
            tau[m_10] = t10
            dlogtau_dv[m_10] = (mu[m_10] * rho) / t10
            dlogtau_drho[m_10] = mu[m_10] / t10

        if np.any(m_01):
            t01 = 1.0 + lam[m_01] * rho
            if np.any(t01 <= _TAU_MIN_ESTABLE):
                return 1e12, np.zeros_like(params)
            tau[m_01] = t01
            dlogtau_du[m_01] = (lam[m_01] * rho) / t01
            dlogtau_drho[m_01] = lam[m_01] / t01

        if np.any(m_11):
            t11 = 1.0 - rho
            if t11 <= _TAU_MIN_ESTABLE:
                return 1e12, np.zeros_like(params)
            tau[m_11] = t11
            dlogtau_drho[m_11] = -1.0 / t11

        log_lik_partidos = np.log(tau) + x_goals * u - lam + y_goals * v - mu
        nll = -float(np.sum(weights * log_lik_partidos))

        delta_alpha = alpha if att_prior is None else (alpha - att_prior)
        delta_beta = beta if def_prior is None else (beta - def_prior)
        l2_eff = np.full(n_equipos, self.l2_reg, dtype=np.float64) if l2_vec is None else l2_vec

        penalizacion = 0.5 * float(
            np.sum(l2_eff * (delta_alpha * delta_alpha + delta_beta * delta_beta))
        )
        if n_cov > 0:
            penalizacion += 0.5 * self.l2_reg_locales * float(np.dot(thetas, thetas))

        loss = nll + penalizacion

        # Gradiente analítico exacto
        g_u = -weights * (x_goals - lam + dlogtau_du)
        g_v = -weights * (y_goals - mu + dlogtau_dv)

        grad = np.zeros_like(params)
        grad[0] = float(np.sum(g_u + g_v))  # dL/d(mu_0)
        grad[1] = float(np.sum(g_u))  # dL/d(gamma)
        grad[2] = -float(np.sum(weights * dlogtau_drho))  # dL/d(rho)

        offset = 3 + n_cov
        if n_cov > 0:
            grad[3:offset] = cov_u.T @ g_u + cov_v.T @ g_v + self.l2_reg_locales * thetas

        g_alpha_full = (
            np.bincount(h_idx, weights=g_u, minlength=n_equipos)
            + np.bincount(a_idx, weights=g_v, minlength=n_equipos)
            + l2_eff * delta_alpha
        )
        g_beta_full = (
            -np.bincount(a_idx, weights=g_u, minlength=n_equipos)
            - np.bincount(h_idx, weights=g_v, minlength=n_equipos)
            + l2_eff * delta_beta
        )

        n_libre = n_equipos - 1
        grad[offset : offset + n_libre] = g_alpha_full[:-1] - g_alpha_full[-1]
        grad[offset + n_libre : offset + 2 * n_libre] = g_beta_full[:-1] - g_beta_full[-1]

        return loss, grad

    def fit(
        self,
        matches: Sequence[PartidoHistorico],
        *,
        fecha_referencia: date | datetime | None = None,
        temporada_referencia: int | None = None,
    ) -> "DixonColesModel":
        """Ajusta el modelo Dixon-Coles por MLE con decaimiento temporal exponencial.

        Args:
            matches: Secuencia de `PartidoHistorico` disputados.
            fecha_referencia: Fecha/timestamp de corte temporal para calcular `delta_dias`.
                Si es `None`, usa la fecha máxima de `matches`. Si algún partido tiene
                fecha posterior a `fecha_referencia`, lanza `ValueError` (anti-leakage).
            temporada_referencia: Año/temporada de corte para aplicar `descuento_inter_temporada`
                y detectar equipos recién ascendidos respecto a `temporada_referencia - 1`.
        """
        if len(matches) < 2:
            raise ValueError("Se requieren al menos 2 partidos históricos para ajustar el modelo.")

        equipos_ordenados = sorted({p.home_team for p in matches} | {p.away_team for p in matches})
        n_equipos = len(equipos_ordenados)
        if n_equipos < 2:
            raise ValueError("Se requieren al menos 2 equipos distintos para ajustar el modelo.")
        idx_equipo = {eq: i for i, eq in enumerate(equipos_ordenados)}

        dias_partidos = np.array([_a_timestamp_dias(p.fecha) for p in matches], dtype=np.float64)
        ref_dias = (
            float(np.max(dias_partidos))
            if fecha_referencia is None
            else _a_timestamp_dias(fecha_referencia)
        )
        delta_dias = ref_dias - dias_partidos
        if np.any(delta_dias < -1e-9):
            raise ValueError(
                "Se detectaron partidos posteriores a `fecha_referencia` (riesgo de data leakage)."
            )
        delta_dias = np.maximum(delta_dias, 0.0)

        temporadas_partidos = np.array(
            [int(p.season) if p.season is not None else p.fecha.year for p in matches],
            dtype=np.int64,
        )
        if temporada_referencia is not None:
            temp_ref = int(temporada_referencia)
        elif fecha_referencia is not None:
            temp_ref = fecha_referencia.year
        else:
            temp_ref = int(np.max(temporadas_partidos))

        weights = np.exp(-self.xi * delta_dias)
        if self.descuento_inter_temporada < 1.0:
            salto_temporadas = np.maximum(0, temp_ref - temporadas_partidos)
            weights = weights * (self.descuento_inter_temporada**salto_temporadas)

        # Priors estructurales jerárquicos: recién ascendidos (<0) y clubes grandes (>0)
        att_prior = np.zeros(n_equipos, dtype=np.float64)
        def_prior = np.zeros(n_equipos, dtype=np.float64)
        equipos_temp_previa: set[str] = set()
        if self.prior_ascendido != 0.0:
            for p, temp_p in zip(matches, temporadas_partidos, strict=True):
                if int(temp_p) == temp_ref - 1:
                    equipos_temp_previa.add(p.home_team)
                    equipos_temp_previa.add(p.away_team)
        for i, eq in enumerate(equipos_ordenados):
            club_info = buscar_equipo(eq)
            if (
                self.prior_ascendido != 0.0
                and equipos_temp_previa
                and eq not in equipos_temp_previa
            ):
                att_prior[i] = self.prior_ascendido
                def_prior[i] = self.prior_ascendido
            elif self.prior_grande != 0.0 and club_info is not None and club_info.es_grande:
                att_prior[i] = self.prior_grande
                def_prior[i] = self.prior_grande

        h_idx = np.array([idx_equipo[p.home_team] for p in matches], dtype=np.int64)
        a_idx = np.array([idx_equipo[p.away_team] for p in matches], dtype=np.int64)
        if self.l2_adaptativo:
            peso_eq = np.bincount(h_idx, weights=weights, minlength=n_equipos) + np.bincount(
                a_idx, weights=weights, minlength=n_equipos
            )
            l2_vec = self.l2_reg * (
                1.0
                + L2_ADAPTATIVO_ESCALA_DEFAULT * np.exp(-peso_eq / L2_ADAPTATIVO_REF_PESO_DEFAULT)
            )
        else:
            l2_vec = np.full(n_equipos, self.l2_reg, dtype=np.float64)

        x_int = np.array([p.home_goals for p in matches], dtype=np.int64)
        y_int = np.array([p.away_goals for p in matches], dtype=np.int64)

        w_xg = self.peso_xg
        n_con_xg = 0
        x_eff_list: list[float] = []
        y_eff_list: list[float] = []
        for p in matches:
            tiene_xg = p.home_xg is not None and p.away_xg is not None
            if tiene_xg:
                n_con_xg += 1
            if w_xg > 0.0 and tiene_xg:
                assert p.home_xg is not None and p.away_xg is not None
                x_eff_list.append((1.0 - w_xg) * p.home_goals + w_xg * p.home_xg)
                y_eff_list.append((1.0 - w_xg) * p.away_goals + w_xg * p.away_xg)
            else:
                x_eff_list.append(float(p.home_goals))
                y_eff_list.append(float(p.away_goals))
        x_goals = np.array(x_eff_list, dtype=np.float64)
        y_goals = np.array(y_eff_list, dtype=np.float64)

        nombres_cov = self._nombres_covariables()
        n_extra = len(nombres_cov)
        if n_extra > 0:
            filas_u: list[list[float]] = []
            filas_v: list[list[float]] = []
            for p in matches:
                alt_h, sint_h = _resolver_factores_partido(p)
                alt_a_club = _resolver_es_altura_visita(p.away_team)
                est_alt = _resolver_estadio_alternativo(
                    p.home_team,
                    p.estadio,
                    override=p.estadio_alternativo,
                )
                xu, xv = self._fila_covariables(
                    alt_h=alt_h,
                    alt_a_club=alt_a_club,
                    sint_h=sint_h,
                    est_alt=est_alt,
                    congestion_h=p.congestion_h,
                    congestion_a=p.congestion_a,
                    diferencial_incentivos=p.diferencial_incentivos,
                )
                filas_u.append(xu)
                filas_v.append(xv)
            cov_u = np.asarray(filas_u, dtype=np.float64)
            cov_v = np.asarray(filas_v, dtype=np.float64)
        else:
            cov_u = np.zeros((len(matches), 0), dtype=np.float64)
            cov_v = np.zeros((len(matches), 0), dtype=np.float64)

        # La corrección de correlación de empates/marcadores bajos actúa sobre goles reales
        m_00 = (x_int == 0) & (y_int == 0)
        m_10 = (x_int == 1) & (y_int == 0)
        m_01 = (x_int == 0) & (y_int == 1)
        m_11 = (x_int == 1) & (y_int == 1)

        n_libre = n_equipos - 1
        n_params = 3 + n_extra + 2 * n_libre

        # Inicialización informada desde medias empíricas ponderadas
        w_sum = float(np.sum(weights))
        mean_home = max(float(np.sum(weights * x_goals)) / w_sum, 0.1)
        mean_away = max(float(np.sum(weights * y_goals)) / w_sum, 0.1)

        x0 = np.zeros(n_params, dtype=np.float64)
        x0[0] = math.log(mean_away)
        x0[1] = math.log(mean_home) - math.log(mean_away)
        x0[2] = 0.0

        bounds: list[tuple[float | None, float | None]] = [
            (-5.0, 5.0),
            (-3.0, 3.0),
            self.rho_bounds,
        ]
        if n_extra > 0:
            bounds.extend([(-2.0, 2.0)] * n_extra)
        bounds.extend([(-4.0, 4.0)] * (2 * n_libre))

        res = minimize(
            lambda p: self._objetivo_y_gradiente(
                p,
                n_equipos=n_equipos,
                h_idx=h_idx,
                a_idx=a_idx,
                x_goals=x_goals,
                y_goals=y_goals,
                weights=weights,
                m_00=m_00,
                m_10=m_10,
                m_01=m_01,
                m_11=m_11,
                cov_u=cov_u,
                cov_v=cov_v,
                att_prior=att_prior,
                def_prior=def_prior,
                l2_vec=l2_vec,
            ),
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-10},
        )

        mu_0, gamma, rho, thetas, alpha, beta = self._desempaquetar_parametros(res.x, n_equipos)
        coef_map = {nombre: float(thetas[i]) for i, nombre in enumerate(nombres_cov)}

        self._equipos = tuple(equipos_ordenados)
        self._idx_equipo = idx_equipo
        self.mu_0 = mu_0
        self.home_adv = gamma
        self.rho = rho
        self.coeficientes_contexto = coef_map
        self.theta_altitud = coef_map.get("altitud", coef_map.get("alt_choque_u", 0.0))
        self.theta_sintetico = coef_map.get("sintetico", 0.0)
        self.ataque = {eq: float(alpha[i]) for i, eq in enumerate(equipos_ordenados)}
        self.defensa = {eq: float(beta[i]) for i, eq in enumerate(equipos_ordenados)}
        self.n_partidos_entrenamiento = len(matches)
        self.n_partidos_con_xg = n_con_xg
        self.converged_ = bool(res.success)

        # Log-verosimilitud exacta (incluyendo -lgamma(x+1) - lgamma(y+1)) sin penalización
        const_fact = np.array(
            [
                math.lgamma(float(x) + 1.0) + math.lgamma(float(y) + 1.0)
                for x, y in zip(x_goals, y_goals, strict=True)
            ],
            dtype=np.float64,
        )
        delta_alpha = alpha - att_prior
        delta_beta = beta - def_prior
        penalizacion_final = 0.5 * float(
            np.sum(l2_vec * (delta_alpha * delta_alpha + delta_beta * delta_beta))
        ) + (0.5 * self.l2_reg_locales * float(np.dot(thetas, thetas)) if n_extra > 0 else 0.0)
        self.log_verosimilitud_ = -(float(res.fun) - penalizacion_final) - float(
            np.sum(weights * const_fact)
        )
        self._fitted = True
        return self

    def _obtener_ratings(
        self,
        equipo: str,
        *,
        fallback_promedio: bool,
    ) -> tuple[float, float]:
        if equipo in self.ataque:
            return self.ataque[equipo], self.defensa[equipo]
        if fallback_promedio:
            club = buscar_equipo(equipo)
            if self.prior_grande != 0.0 and club is not None and club.es_grande:
                return self.prior_grande, self.prior_grande
            return self.prior_ascendido, self.prior_ascendido
        raise KeyError(
            f"Equipo {equipo!r} no visto durante el entrenamiento. "
            "Usa `fallback_promedio=True` para recién ascendidos."
        )

    def predict_rates(
        self,
        home_team: str,
        away_team: str,
        *,
        altitud_alta: bool | None = None,
        superficie_sintetica: bool | None = None,
        estadio: str | None = None,
        estadio_alternativo: bool | None = None,
        fecha: date | datetime | None = None,
        congestion_h: float = 0.0,
        congestion_a: float = 0.0,
        diferencial_incentivos: float = 0.0,
        fallback_promedio: bool = False,
    ) -> DixonColesPrediction:
        """Predice tasas base `(lambda_h_base, lambda_a_base, rho)` para un enfrentamiento."""
        self._verificar_ajustado()
        if home_team == away_team:
            raise ValueError(f"home_team y away_team no pueden ser iguales: {home_team!r}.")

        att_h, def_h = self._obtener_ratings(home_team, fallback_promedio=fallback_promedio)
        att_a, def_a = self._obtener_ratings(away_team, fallback_promedio=fallback_promedio)

        log_lam_h = self.mu_0 + self.home_adv + att_h - def_a
        log_lam_a = self.mu_0 + att_a - def_h

        nombres_cov = self._nombres_covariables()
        if nombres_cov:
            alt = altitud_alta
            sint = superficie_sintetica
            if alt is None or sint is None:
                factores = obtener_factores_partido(
                    home_team,
                    estadio=estadio,
                    fecha=fecha,
                )
                if factores is not None:
                    if alt is None:
                        alt = factores.es_altura
                    if sint is None:
                        sint = factores.es_sintetico
            alt_h = bool(alt) if alt is not None else False
            sint_h = bool(sint) if sint is not None else False
            alt_a_club = _resolver_es_altura_visita(away_team)
            est_alt = _resolver_estadio_alternativo(
                home_team,
                estadio,
                override=estadio_alternativo,
            )
            xu, xv = self._fila_covariables(
                alt_h=alt_h,
                alt_a_club=alt_a_club,
                sint_h=sint_h,
                est_alt=est_alt,
                congestion_h=congestion_h,
                congestion_a=congestion_a,
                diferencial_incentivos=diferencial_incentivos,
            )
            for nombre, val_u, val_v in zip(nombres_cov, xu, xv, strict=True):
                theta = self.coeficientes_contexto.get(nombre, 0.0)
                log_lam_h += theta * val_u
                log_lam_a += theta * val_v

        lambda_h = math.exp(log_lam_h)
        lambda_a = math.exp(log_lam_a)
        rho_factible = _acotar_rho_factible(lambda_h, lambda_a, self.rho)

        return DixonColesPrediction(
            lambda_h_base=lambda_h,
            lambda_a_base=lambda_a,
            rho=rho_factible,
        )

    def predict_poisson(
        self,
        home_team: str,
        away_team: str,
        *,
        max_goals: int = 10,
        altitud_alta: bool | None = None,
        superficie_sintetica: bool | None = None,
        estadio: str | None = None,
        estadio_alternativo: bool | None = None,
        fecha: date | datetime | None = None,
        congestion_h: float = 0.0,
        congestion_a: float = 0.0,
        diferencial_incentivos: float = 0.0,
        fallback_promedio: bool = False,
    ) -> ResultadoPoisson:
        """Predice la matriz de marcadores y probabilidades 1X2 aplicando la corrección `rho`."""
        pred = self.predict_rates(
            home_team,
            away_team,
            altitud_alta=altitud_alta,
            superficie_sintetica=superficie_sintetica,
            estadio=estadio,
            estadio_alternativo=estadio_alternativo,
            fecha=fecha,
            congestion_h=congestion_h,
            congestion_a=congestion_a,
            diferencial_incentivos=diferencial_incentivos,
            fallback_promedio=fallback_promedio,
        )
        return calcular_matriz_poisson(
            pred.lambda_h_base,
            pred.lambda_a_base,
            max_goals=max_goals,
            rho=pred.rho,
        )

    def ranking_equipos(self) -> list[RatingEquipo]:
        """Retorna los equipos ordenados descendentemente por fuerza neta (`ataque + defensa`)."""
        self._verificar_ajustado()
        ratings = [
            RatingEquipo(equipo=eq, ataque=self.ataque[eq], defensa=self.defensa[eq])
            for eq in self._equipos
        ]
        return sorted(ratings, key=lambda r: r.fuerza_neta, reverse=True)
