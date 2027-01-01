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
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from ingesta.catalogo import obtener_factores_partido
from modelo.ajuste import ResultadoPoisson, acotar_rho_factible, calcular_matriz_poisson

XI_DEFAULT: float = 0.003  # Vida media aproximada de ~231 días (alta rotación anual en Chile)
XI_XG_DEFAULT: float = 0.0025  # Decaimiento óptimo calibrado para régimen xG-blended
L2_REG_DEFAULT: float = 8.0  # Regularización L2 calibrada para goles puros 2022–2026
L2_REG_XG_DEFAULT: float = 2.5  # Regularización L2 calibrada para régimen xG-blended
L2_REG_LOCALES_DEFAULT: float = 8.0  # Regularización L2 conservadora para factores de estadio
PRIOR_ASCENDIDO_DEFAULT: float = -0.15  # Prior log-rate para equipos recién ascendidos
DESCUENTO_INTER_TEMPORADA_DEFAULT: float = 0.75  # Descuento multiplicativo por salto de año
PESO_XG_PROD_DEFAULT: float = 0.75  # Peso óptimo de xG proxy en walk-forward 2022–2026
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


def _a_timestamp_dias(valor: date | datetime) -> float:
    """Convierte `date` o `datetime` a días desde la época Unix en UTC."""
    if isinstance(valor, datetime):
        dt = valor.astimezone(UTC) if valor.tzinfo is not None else valor.replace(tzinfo=UTC)
    else:
        dt = datetime(valor.year, valor.month, valor.day, tzinfo=UTC)
    return dt.timestamp() / 86400.0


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


class DixonColesModel:
    """Estimador Dixon-Coles con decaimiento temporal y factores estructurales opcionales."""

    def __init__(
        self,
        *,
        xi: float = XI_DEFAULT,
        l2_reg: float = L2_REG_DEFAULT,
        l2_reg_locales: float | None = None,
        usar_factores_locales: bool = False,
        peso_xg: float = 0.0,
        prior_ascendido: float = 0.0,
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
        self.peso_xg = float(peso_xg)
        self.prior_ascendido = float(prior_ascendido)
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
        self.ataque: dict[str, float] = {}
        self.defensa: dict[str, float] = {}
        self.n_partidos_entrenamiento: int = 0
        self.n_partidos_con_xg: int = 0
        self.log_verosimilitud_: float = float("nan")
        self.converged_: bool = False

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
        float,
        float,
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        n_libre = n_equipos - 1
        mu_0 = float(params[0])
        gamma = float(params[1])
        rho = float(params[2])
        offset = 3
        if self.usar_factores_locales:
            theta_alt = float(params[3])
            theta_sint = float(params[4])
            offset = 5
        else:
            theta_alt = 0.0
            theta_sint = 0.0

        alpha_libre = params[offset : offset + n_libre]
        beta_libre = params[offset + n_libre : offset + 2 * n_libre]

        alpha = np.empty(n_equipos, dtype=np.float64)
        alpha[:-1] = alpha_libre
        alpha[-1] = -float(np.sum(alpha_libre))

        beta = np.empty(n_equipos, dtype=np.float64)
        beta[:-1] = beta_libre
        beta[-1] = -float(np.sum(beta_libre))

        return mu_0, gamma, rho, theta_alt, theta_sint, alpha, beta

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
        alt_mask: NDArray[np.float64],
        sint_mask: NDArray[np.float64],
        m_00: NDArray[np.bool_],
        m_10: NDArray[np.bool_],
        m_01: NDArray[np.bool_],
        m_11: NDArray[np.bool_],
        att_prior: NDArray[np.float64] | None = None,
        def_prior: NDArray[np.float64] | None = None,
    ) -> tuple[float, NDArray[np.float64]]:
        mu_0, gamma, rho, theta_alt, theta_sint, alpha, beta = self._desempaquetar_parametros(
            params, n_equipos
        )

        u = mu_0 + gamma + alpha[h_idx] - beta[a_idx]
        if self.usar_factores_locales:
            u = u + theta_alt * alt_mask + theta_sint * sint_mask
        v = mu_0 + alpha[a_idx] - beta[h_idx]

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

        penalizacion = (
            0.5
            * self.l2_reg
            * (float(np.dot(delta_alpha, delta_alpha)) + float(np.dot(delta_beta, delta_beta)))
        )
        if self.usar_factores_locales:
            penalizacion += (
                0.5 * self.l2_reg_locales * (theta_alt * theta_alt + theta_sint * theta_sint)
            )

        loss = nll + penalizacion

        # Gradiente analítico exacto
        g_u = -weights * (x_goals - lam + dlogtau_du)
        g_v = -weights * (y_goals - mu + dlogtau_dv)

        grad = np.zeros_like(params)
        grad[0] = float(np.sum(g_u + g_v))  # dL/d(mu_0)
        grad[1] = float(np.sum(g_u))  # dL/d(gamma)
        grad[2] = -float(np.sum(weights * dlogtau_drho))  # dL/d(rho)

        offset = 3
        if self.usar_factores_locales:
            grad[3] = float(np.sum(g_u * alt_mask)) + self.l2_reg_locales * theta_alt
            grad[4] = float(np.sum(g_u * sint_mask)) + self.l2_reg_locales * theta_sint
            offset = 5

        g_alpha_full = (
            np.bincount(h_idx, weights=g_u, minlength=n_equipos)
            + np.bincount(a_idx, weights=g_v, minlength=n_equipos)
            + self.l2_reg * delta_alpha
        )
        g_beta_full = (
            -np.bincount(a_idx, weights=g_u, minlength=n_equipos)
            - np.bincount(h_idx, weights=g_v, minlength=n_equipos)
            + self.l2_reg * delta_beta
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

        # Prior estructural para equipos recién ascendidos (sin participación en temporada previa)
        att_prior = np.zeros(n_equipos, dtype=np.float64)
        def_prior = np.zeros(n_equipos, dtype=np.float64)
        if self.prior_ascendido != 0.0:
            equipos_temp_previa: set[str] = set()
            for p, temp_p in zip(matches, temporadas_partidos, strict=True):
                if int(temp_p) == temp_ref - 1:
                    equipos_temp_previa.add(p.home_team)
                    equipos_temp_previa.add(p.away_team)
            if equipos_temp_previa:
                for i, eq in enumerate(equipos_ordenados):
                    if eq not in equipos_temp_previa:
                        att_prior[i] = self.prior_ascendido
                        def_prior[i] = self.prior_ascendido

        h_idx = np.array([idx_equipo[p.home_team] for p in matches], dtype=np.int64)
        a_idx = np.array([idx_equipo[p.away_team] for p in matches], dtype=np.int64)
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

        factores = [_resolver_factores_partido(p) for p in matches]
        alt_mask = np.array([1.0 if f[0] else 0.0 for f in factores], dtype=np.float64)
        sint_mask = np.array([1.0 if f[1] else 0.0 for f in factores], dtype=np.float64)

        # La corrección de correlación de empates/marcadores bajos actúa sobre goles reales
        m_00 = (x_int == 0) & (y_int == 0)
        m_10 = (x_int == 1) & (y_int == 0)
        m_01 = (x_int == 0) & (y_int == 1)
        m_11 = (x_int == 1) & (y_int == 1)

        n_libre = n_equipos - 1
        n_extra = 2 if self.usar_factores_locales else 0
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
        if self.usar_factores_locales:
            bounds.extend([(-2.0, 2.0), (-2.0, 2.0)])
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
                alt_mask=alt_mask,
                sint_mask=sint_mask,
                m_00=m_00,
                m_10=m_10,
                m_01=m_01,
                m_11=m_11,
                att_prior=att_prior,
                def_prior=def_prior,
            ),
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-10},
        )

        mu_0, gamma, rho, theta_alt, theta_sint, alpha, beta = self._desempaquetar_parametros(
            res.x, n_equipos
        )

        self._equipos = tuple(equipos_ordenados)
        self._idx_equipo = idx_equipo
        self.mu_0 = mu_0
        self.home_adv = gamma
        self.rho = rho
        self.theta_altitud = theta_alt
        self.theta_sintetico = theta_sint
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
        penalizacion_final = 0.5 * self.l2_reg * (
            float(np.dot(delta_alpha, delta_alpha)) + float(np.dot(delta_beta, delta_beta))
        ) + (
            0.5 * self.l2_reg_locales * (theta_alt * theta_alt + theta_sint * theta_sint)
            if self.usar_factores_locales
            else 0.0
        )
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
        fecha: date | datetime | None = None,
        fallback_promedio: bool = False,
    ) -> DixonColesPrediction:
        """Predice tasas base `(lambda_h_base, lambda_a_base, rho)` para un enfrentamiento."""
        self._verificar_ajustado()
        if home_team == away_team:
            raise ValueError(f"home_team y away_team no pueden ser iguales: {home_team!r}.")

        att_h, def_h = self._obtener_ratings(home_team, fallback_promedio=fallback_promedio)
        att_a, def_a = self._obtener_ratings(away_team, fallback_promedio=fallback_promedio)

        log_lam_h = self.mu_0 + self.home_adv + att_h - def_a
        if self.usar_factores_locales:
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
            if alt:
                log_lam_h += self.theta_altitud
            if sint:
                log_lam_h += self.theta_sintetico

        log_lam_a = self.mu_0 + att_a - def_h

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
        fecha: date | datetime | None = None,
        fallback_promedio: bool = False,
    ) -> ResultadoPoisson:
        """Predice la matriz de marcadores y probabilidades 1X2 aplicando la corrección `rho`."""
        pred = self.predict_rates(
            home_team,
            away_team,
            altitud_alta=altitud_alta,
            superficie_sintetica=superficie_sintetica,
            estadio=estadio,
            fecha=fecha,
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
