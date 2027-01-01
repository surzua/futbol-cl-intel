"""Pruebas unitarias para el modelo baseline Dixon-Coles con decaimiento temporal."""

import math
from datetime import date, timedelta

import numpy as np
import pytest

from evaluacion.metricas import log_loss_1x2, resultado_desde_goles
from modelo.ajuste import ajustar_tasas, calcular_matriz_poisson
from modelo.dixon_coles import (
    DixonColesModel,
    PartidoHistorico,
    calcular_contexto_partido_causal,
    enriquecer_partidos_con_contexto_causal,
)


def _generar_liga_sintetica(
    *,
    seed: int = 42,
    n_vueltas: int = 8,
    home_adv: float = 0.30,
    rho: float = -0.10,
    theta_altitud: float = 0.0,
) -> list[PartidoHistorico]:
    """Genera partidos sintéticos desde un modelo Dixon-Coles conocido."""
    rng = np.random.default_rng(seed)
    equipos = [
        "Colo-Colo",
        "Universidad de Chile",
        "Cobresal",
        "Audax Italiano",
        "Everton",
        "Huachipato",
    ]
    ataques = {
        "Colo-Colo": 0.45,
        "Universidad de Chile": 0.25,
        "Cobresal": 0.05,
        "Audax Italiano": -0.05,
        "Everton": -0.25,
        "Huachipato": -0.45,
    }
    defensas = {
        "Colo-Colo": 0.35,
        "Universidad de Chile": 0.20,
        "Cobresal": 0.05,
        "Audax Italiano": -0.10,
        "Everton": -0.20,
        "Huachipato": -0.30,
    }
    mu_0 = 0.15

    partidos: list[PartidoHistorico] = []
    fecha_actual = date(2024, 2, 1)
    for _ in range(n_vueltas):
        for local in equipos:
            for visita in equipos:
                if local == visita:
                    continue
                es_altura = local == "Cobresal"
                log_lh = mu_0 + home_adv + ataques[local] - defensas[visita]
                if es_altura:
                    log_lh += theta_altitud
                log_la = mu_0 + ataques[visita] - defensas[local]

                dist = calcular_matriz_poisson(
                    math.exp(log_lh),
                    math.exp(log_la),
                    max_goals=9,
                    rho=rho,
                )
                flat_probs = dist.matriz.ravel()
                idx = int(rng.choice(len(flat_probs), p=flat_probs))
                g_h, g_a = divmod(idx, dist.matriz.shape[1])

                partidos.append(
                    PartidoHistorico(
                        fecha=fecha_actual,
                        home_team=local,
                        away_team=visita,
                        home_goals=g_h,
                        away_goals=g_a,
                    )
                )
                fecha_actual += timedelta(days=1)
    return partidos


class TestGradienteAnaliticoDixonColes:
    """Verifica que el gradiente analítico coincida con diferencias finitas."""

    @pytest.mark.parametrize("usar_factores_locales", [False, True])
    def test_gradiente_coincide_con_diferencias_finitas(
        self,
        usar_factores_locales: bool,
    ) -> None:
        partidos = _generar_liga_sintetica(seed=7, n_vueltas=2)
        modelo = DixonColesModel(
            xi=0.002,
            l2_reg=0.01,
            usar_factores_locales=usar_factores_locales,
        )

        equipos = sorted({p.home_team for p in partidos} | {p.away_team for p in partidos})
        idx = {e: i for i, e in enumerate(equipos)}
        n_eq = len(equipos)
        h_idx = np.array([idx[p.home_team] for p in partidos], dtype=np.int64)
        a_idx = np.array([idx[p.away_team] for p in partidos], dtype=np.int64)
        x_g = np.array([p.home_goals for p in partidos], dtype=np.int64)
        y_g = np.array([p.away_goals for p in partidos], dtype=np.int64)
        weights = np.linspace(0.5, 1.0, len(partidos), dtype=np.float64)
        alt_mask = np.array([1.0 if p.home_team == "Cobresal" else 0.0 for p in partidos])
        sint_mask = np.array([1.0 if p.home_team == "Audax Italiano" else 0.0 for p in partidos])

        m_00 = (x_g == 0) & (y_g == 0)
        m_10 = (x_g == 1) & (y_g == 0)
        m_01 = (x_g == 0) & (y_g == 1)
        m_11 = (x_g == 1) & (y_g == 1)

        rng = np.random.default_rng(123)
        n_extra = 2 if usar_factores_locales else 0
        params = rng.normal(0.0, 0.15, size=3 + n_extra + 2 * (n_eq - 1))
        params[2] = -0.05  # rho factible

        kwargs = {
            "n_equipos": n_eq,
            "h_idx": h_idx,
            "a_idx": a_idx,
            "x_goals": x_g,
            "y_goals": y_g,
            "weights": weights,
            "alt_mask": alt_mask,
            "sint_mask": sint_mask,
            "m_00": m_00,
            "m_10": m_10,
            "m_01": m_01,
            "m_11": m_11,
        }

        _, grad_analitico = modelo._objetivo_y_gradiente(params, **kwargs)
        eps = 1e-6
        grad_numerico = np.zeros_like(params)
        for i in range(len(params)):
            p_plus = params.copy()
            p_minus = params.copy()
            p_plus[i] += eps
            p_minus[i] -= eps
            f_plus, _ = modelo._objetivo_y_gradiente(p_plus, **kwargs)
            f_minus, _ = modelo._objetivo_y_gradiente(p_minus, **kwargs)
            grad_numerico[i] = (f_plus - f_minus) / (2.0 * eps)

        assert np.allclose(grad_analitico, grad_numerico, rtol=1e-5, atol=1e-6)


class TestAjusteYPrediccionDixonColes:
    """Verifica ajuste MLE, decaimiento temporal, factores locales y anti-leakage."""

    def test_recupera_jerarquia_localia_y_supera_uniforme_en_log_loss(self) -> None:
        partidos = _generar_liga_sintetica(seed=42, n_vueltas=10, home_adv=0.35, rho=-0.10)
        modelo = DixonColesModel(xi=0.0, l2_reg=1e-3).fit(partidos)

        assert modelo.converged_ is True
        assert modelo.home_adv > 0.15
        # Restricción suma cero en ataque y defensa
        assert math.isclose(sum(modelo.ataque.values()), 0.0, abs_tol=1e-10)
        assert math.isclose(sum(modelo.defensa.values()), 0.0, abs_tol=1e-10)

        # Colo-Colo debe quedar claramente arriba de Huachipato
        assert modelo.ataque["Colo-Colo"] > modelo.ataque["Huachipato"]
        assert modelo.defensa["Colo-Colo"] > modelo.defensa["Huachipato"]
        ranking = modelo.ranking_equipos()
        assert ranking[0].equipo == "Colo-Colo"
        assert ranking[-1].equipo == "Huachipato"

        # Probabilidades 1X2 bien formadas y mejor Log-Loss que baseline uniforme
        probs = [modelo.predict_poisson(p.home_team, p.away_team).probs_1x2 for p in partidos]
        outcomes = [resultado_desde_goles(p.home_goals, p.away_goals) for p in partidos]
        assert log_loss_1x2(probs, outcomes) < math.log(3.0)

        # Integración directa con ajustar_tasas (modelo/ajuste.py)
        pred = modelo.predict_rates("Colo-Colo", "Huachipato")
        tasas = ajustar_tasas(pred.lambda_h_base, pred.lambda_a_base, s_news_h=-0.5)
        dist = calcular_matriz_poisson(tasas.lambda_h_adj, tasas.lambda_a_adj, rho=pred.rho)
        assert math.isclose(sum(dist.probs_1x2), 1.0, abs_tol=1e-12)

    def test_decaimiento_temporal_prioriza_forma_reciente(self) -> None:
        # Dos períodos claros: hace 2 años A goleaba a B; en los últimos 30 días B golea a A.
        partidos: list[PartidoHistorico] = []
        base_antigua = date(2023, 1, 1)
        base_reciente = date(2025, 1, 1)

        for i in range(15):
            partidos.append(
                PartidoHistorico(base_antigua + timedelta(days=i * 3), "Equipo A", "Equipo B", 3, 0)
            )
            partidos.append(
                PartidoHistorico(
                    base_antigua + timedelta(days=i * 3 + 1), "Equipo B", "Equipo A", 0, 3
                )
            )
        for i in range(10):
            partidos.append(
                PartidoHistorico(
                    base_reciente + timedelta(days=i * 3), "Equipo A", "Equipo B", 0, 3
                )
            )
            partidos.append(
                PartidoHistorico(
                    base_reciente + timedelta(days=i * 3 + 1), "Equipo B", "Equipo A", 3, 0
                )
            )

        sin_decay = DixonColesModel(xi=0.0, l2_reg=1e-2).fit(partidos)
        con_decay = DixonColesModel(xi=0.005, l2_reg=1e-2).fit(partidos)

        # Sin decaimiento domina el historial (A > B); con decaimiento domina lo reciente (B > A)
        assert sin_decay.ataque["Equipo A"] > sin_decay.ataque["Equipo B"]
        assert con_decay.ataque["Equipo B"] > con_decay.ataque["Equipo A"]

    def test_factores_locales_chilenos_detectan_efecto_altura(self) -> None:
        partidos = _generar_liga_sintetica(
            seed=99,
            n_vueltas=12,
            home_adv=0.25,
            rho=-0.05,
            theta_altitud=0.55,
        )
        modelo = DixonColesModel(xi=0.0, l2_reg=1e-3, usar_factores_locales=True).fit(partidos)
        assert modelo.theta_altitud > 0.25

        pred_altura = modelo.predict_rates("Cobresal", "Everton")
        pred_sin_altura = modelo.predict_rates("Cobresal", "Everton", altitud_alta=False)
        assert pred_altura.lambda_h_base > pred_sin_altura.lambda_h_base

        # Estadio alternativo en altura cambia la tasa incluso para un local de costa
        pred_everton_sausalito = modelo.predict_rates(
            "Everton",
            "Huachipato",
            estadio="Estadio Sausalito",
        )
        pred_everton_el_cobre = modelo.predict_rates(
            "Everton",
            "Huachipato",
            estadio="Estadio El Cobre",
        )
        assert pred_everton_el_cobre.lambda_h_base > pred_everton_sausalito.lambda_h_base

    def test_anti_leakage_y_fallback_recien_ascendido(self) -> None:
        partidos = _generar_liga_sintetica(seed=11, n_vueltas=2)
        fecha_corte_pasada = date(2024, 2, 10)

        with pytest.raises(ValueError, match="data leakage"):
            DixonColesModel().fit(partidos, fecha_referencia=fecha_corte_pasada)

        modelo = DixonColesModel().fit(partidos)
        with pytest.raises(KeyError, match="no visto"):
            modelo.predict_rates("Deportes Limache", "Colo-Colo")

        pred_fallback = modelo.predict_rates(
            "Deportes Limache",
            "Colo-Colo",
            fallback_promedio=True,
        )
        assert pred_fallback.lambda_h_base > 0.0
        assert pred_fallback.lambda_a_base > 0.0

    def test_rho_se_acota_automaticamente_en_cruces_muy_desbalanceados(self) -> None:
        partidos = _generar_liga_sintetica(seed=11, n_vueltas=2)
        modelo = DixonColesModel().fit(partidos)
        # Forzar escenario extremo donde 1 + lambda_h * rho < 0 si no se acota rho
        modelo.rho = -0.35
        modelo.ataque["Colo-Colo"] = 1.4
        modelo.defensa["Huachipato"] = -1.0

        dist = modelo.predict_poisson("Colo-Colo", "Huachipato")
        assert math.isclose(sum(dist.probs_1x2), 1.0, abs_tol=1e-12)

    def test_mezcla_xg_en_dixon_coles_gradiente_y_ajuste(self) -> None:
        base = _generar_liga_sintetica(seed=42, n_vueltas=6, home_adv=0.30, rho=-0.08)
        con_xg = [
            PartidoHistorico(
                fecha=p.fecha,
                home_team=p.home_team,
                away_team=p.away_team,
                home_goals=p.home_goals,
                away_goals=p.away_goals,
                home_xg=max(0.1, 0.7 * p.home_goals + 0.35),
                away_xg=max(0.1, 0.7 * p.away_goals + 0.25),
            )
            for p in base
        ]

        modelo_xg = DixonColesModel(xi=0.002, l2_reg=2.0, peso_xg=0.75).fit(con_xg)
        assert modelo_xg.converged_ is True
        assert modelo_xg.n_partidos_con_xg == len(con_xg)
        assert modelo_xg.ataque["Colo-Colo"] > modelo_xg.ataque["Huachipato"]
        assert math.isfinite(modelo_xg.log_verosimilitud_)

        with pytest.raises(ValueError, match="peso_xg"):
            DixonColesModel(peso_xg=1.5)
        with pytest.raises(ValueError, match="home_xg"):
            PartidoHistorico(
                fecha=date(2025, 3, 1),
                home_team="Colo-Colo",
                away_team="Cobresal",
                home_goals=1,
                away_goals=0,
                home_xg=-0.2,
            )

    def test_gradiente_con_prior_ascendido_y_l2_locales_separado(self) -> None:
        partidos = _generar_liga_sintetica(seed=13, n_vueltas=2)
        modelo = DixonColesModel(
            xi=0.002,
            l2_reg=2.5,
            l2_reg_locales=8.0,
            usar_factores_locales=True,
            prior_ascendido=-0.15,
        )

        equipos = sorted({p.home_team for p in partidos} | {p.away_team for p in partidos})
        idx = {e: i for i, e in enumerate(equipos)}
        n_eq = len(equipos)
        h_idx = np.array([idx[p.home_team] for p in partidos], dtype=np.int64)
        a_idx = np.array([idx[p.away_team] for p in partidos], dtype=np.int64)
        x_g = np.array([p.home_goals for p in partidos], dtype=np.int64)
        y_g = np.array([p.away_goals for p in partidos], dtype=np.int64)
        weights = np.linspace(0.4, 1.0, len(partidos), dtype=np.float64)
        alt_mask = np.array([1.0 if p.home_team == "Cobresal" else 0.0 for p in partidos])
        sint_mask = np.array([1.0 if p.home_team == "Audax Italiano" else 0.0 for p in partidos])
        att_prior = np.array([-0.15 if i == 0 else 0.0 for i in range(n_eq)], dtype=np.float64)
        def_prior = np.array([-0.15 if i == 0 else 0.0 for i in range(n_eq)], dtype=np.float64)

        rng = np.random.default_rng(77)
        params = rng.normal(0.0, 0.12, size=5 + 2 * (n_eq - 1))
        params[2] = -0.04

        kwargs = {
            "n_equipos": n_eq,
            "h_idx": h_idx,
            "a_idx": a_idx,
            "x_goals": x_g,
            "y_goals": y_g,
            "weights": weights,
            "alt_mask": alt_mask,
            "sint_mask": sint_mask,
            "m_00": (x_g == 0) & (y_g == 0),
            "m_10": (x_g == 1) & (y_g == 0),
            "m_01": (x_g == 0) & (y_g == 1),
            "m_11": (x_g == 1) & (y_g == 1),
            "att_prior": att_prior,
            "def_prior": def_prior,
        }
        _, grad_analitico = modelo._objetivo_y_gradiente(params, **kwargs)
        eps = 1e-6
        grad_num = np.zeros_like(params)
        for i in range(len(params)):
            p_p = params.copy()
            p_m = params.copy()
            p_p[i] += eps
            p_m[i] -= eps
            grad_num[i] = (
                modelo._objetivo_y_gradiente(p_p, **kwargs)[0]
                - modelo._objetivo_y_gradiente(p_m, **kwargs)[0]
            ) / (2.0 * eps)

        assert np.allclose(grad_analitico, grad_num, rtol=1e-5, atol=1e-6)

    def test_prior_ascendido_y_descuento_inter_temporada(self) -> None:
        # Temporada 2025: 4 clubes establecidos; 2026: entra club recién ascendido (2 empates 1-1)
        partidos = _generar_liga_sintetica(seed=21, n_vueltas=3)
        temp_2025 = [
            PartidoHistorico(
                fecha=date(2025, 3, 1) + timedelta(days=i),
                home_team=p.home_team,
                away_team=p.away_team,
                home_goals=p.home_goals,
                away_goals=p.away_goals,
                season=2025,
            )
            for i, p in enumerate(partidos)
        ]
        temp_2026 = [
            PartidoHistorico(
                fecha=date(2026, 2, 1),
                home_team="Deportes Limache",
                away_team="Everton",
                home_goals=1,
                away_goals=1,
                season=2026,
            ),
            PartidoHistorico(
                fecha=date(2026, 2, 8),
                home_team="Huachipato",
                away_team="Deportes Limache",
                home_goals=1,
                away_goals=1,
                season=2026,
            ),
        ]
        todos = temp_2025 + temp_2026

        m_sin_prior = DixonColesModel(
            xi=0.0,
            l2_reg=4.0,
            prior_ascendido=0.0,
            descuento_inter_temporada=1.0,
        ).fit(todos, temporada_referencia=2026)
        m_con_prior = DixonColesModel(
            xi=0.0,
            l2_reg=4.0,
            prior_ascendido=-0.20,
            descuento_inter_temporada=0.70,
        ).fit(todos, temporada_referencia=2026)

        assert m_con_prior.ataque["Deportes Limache"] < m_sin_prior.ataque["Deportes Limache"]
        assert m_con_prior.defensa["Deportes Limache"] < m_sin_prior.defensa["Deportes Limache"]

        # Un ascendido aún sin partidos en 2026 usa el prior negativo en fallback
        pred_no_visto = m_con_prior.predict_rates(
            "San Luis de Quillota",
            "Colo-Colo",
            fallback_promedio=True,
        )
        pred_sin_prior = m_sin_prior.predict_rates(
            "San Luis de Quillota",
            "Colo-Colo",
            fallback_promedio=True,
        )
        assert pred_no_visto.lambda_h_base < pred_sin_prior.lambda_h_base
        assert pred_no_visto.lambda_a_base > pred_sin_prior.lambda_a_base

        with pytest.raises(ValueError, match="descuento_inter_temporada"):
            DixonColesModel(descuento_inter_temporada=0.0)
        with pytest.raises(ValueError, match="prior_ascendido"):
            DixonColesModel(prior_ascendido=-3.0)
        with pytest.raises(ValueError, match="prior_grande"):
            DixonColesModel(prior_grande=3.0)

    def test_gradiente_y_ajuste_altitud_bilateral_prior_grande_l2_adaptativo_y_contexto(
        self,
    ) -> None:
        base = _generar_liga_sintetica(seed=33, n_vueltas=3)
        partidos = enriquecer_partidos_con_contexto_causal(base)
        modelo = DixonColesModel(
            xi=0.002,
            l2_reg=2.5,
            l2_reg_locales=8.0,
            usar_factores_locales=True,
            usar_altitud_bilateral=True,
            usar_estadio_alternativo=True,
            usar_descanso=True,
            usar_incentivos_cierre=True,
            prior_ascendido=-0.15,
            prior_grande=0.18,
            l2_adaptativo=True,
        )

        # Verificar gradiente analítico exacto con todas las covariables + L2 adaptativo
        equipos = sorted({p.home_team for p in partidos} | {p.away_team for p in partidos})
        idx = {e: i for i, e in enumerate(equipos)}
        n_eq = len(equipos)
        h_idx = np.array([idx[p.home_team] for p in partidos], dtype=np.int64)
        a_idx = np.array([idx[p.away_team] for p in partidos], dtype=np.int64)
        x_g = np.array([p.home_goals for p in partidos], dtype=np.int64)
        y_g = np.array([p.away_goals for p in partidos], dtype=np.int64)
        weights = np.linspace(0.5, 1.0, len(partidos), dtype=np.float64)
        n_cov = len(modelo._nombres_covariables())
        assert n_cov == 8

        rng = np.random.default_rng(101)
        cov_u = rng.normal(0.0, 0.5, size=(len(partidos), n_cov))
        cov_v = rng.normal(0.0, 0.5, size=(len(partidos), n_cov))
        att_prior = rng.normal(0.0, 0.1, size=n_eq)
        def_prior = rng.normal(0.0, 0.1, size=n_eq)
        l2_vec = np.linspace(2.5, 7.0, n_eq)

        params = rng.normal(0.0, 0.1, size=3 + n_cov + 2 * (n_eq - 1))
        params[2] = -0.04

        kwargs = {
            "n_equipos": n_eq,
            "h_idx": h_idx,
            "a_idx": a_idx,
            "x_goals": x_g,
            "y_goals": y_g,
            "weights": weights,
            "m_00": (x_g == 0) & (y_g == 0),
            "m_10": (x_g == 1) & (y_g == 0),
            "m_01": (x_g == 0) & (y_g == 1),
            "m_11": (x_g == 1) & (y_g == 1),
            "cov_u": cov_u,
            "cov_v": cov_v,
            "att_prior": att_prior,
            "def_prior": def_prior,
            "l2_vec": l2_vec,
        }
        _, grad_analitico = modelo._objetivo_y_gradiente(params, **kwargs)
        eps = 1e-6
        grad_num = np.zeros_like(params)
        for i in range(len(params)):
            p_p = params.copy()
            p_m = params.copy()
            p_p[i] += eps
            p_m[i] -= eps
            grad_num[i] = (
                modelo._objetivo_y_gradiente(p_p, **kwargs)[0]
                - modelo._objetivo_y_gradiente(p_m, **kwargs)[0]
            ) / (2.0 * eps)
        assert np.allclose(grad_analitico, grad_num, rtol=1e-5, atol=1e-6)

        # Ajuste completo y predicción con contexto causal
        modelo.fit(partidos)
        assert modelo.converged_ is True
        assert set(modelo.coeficientes_contexto.keys()) == set(modelo._nombres_covariables())
        ctx = calcular_contexto_partido_causal(
            partidos,
            home_team="Colo-Colo",
            away_team="Cobresal",
            fecha_partido=date(2025, 1, 1),
            season=2024,
        )
        pred = modelo.predict_rates(
            "Colo-Colo",
            "Cobresal",
            congestion_h=ctx.congestion_h,
            congestion_a=ctx.congestion_a,
            diferencial_incentivos=ctx.diferencial_incentivos,
        )
        assert pred.lambda_h_base > 0.0 and pred.lambda_a_base > 0.0
