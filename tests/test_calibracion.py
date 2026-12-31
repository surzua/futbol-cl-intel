"""Pruebas unitarias para calibración regularizada L2 y ablación multimodal (Vía C)."""

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from evaluacion.calibracion import (
    RegistroEvaluacionMultimodal,
    calibrar_hiperparametros_ajuste,
    calibrar_walk_forward_ajuste,
    ejecutar_ablacion_multimodal,
    formatear_reporte_ablacion_multimodal,
)
from features.schemas import HorizonteSnapshot, MatchSnapshot
from modelo.ajuste import ajustar_tasas, calcular_matriz_poisson


def _generar_registros_multimodales(
    *,
    n_partidos: int = 160,
    seed: int = 2026,
    alpha_verdadero: float = 1.0,
    tau_verdadero: float = 0.14,
) -> list[RegistroEvaluacionMultimodal]:
    """Genera partidos sintéticos donde T-45m > T-24h > Baseline en señal real."""
    rng = np.random.default_rng(seed)
    registros: list[RegistroEvaluacionMultimodal] = []
    kickoff = datetime(2026, 2, 1, 20, 0, tzinfo=UTC)

    for i in range(n_partidos):
        lh_base = float(rng.uniform(1.0, 1.9))
        la_base = float(rng.uniform(0.8, 1.6))

        # Señal real observada en T-45m (bajas confirmadas + noticias blandas)
        d_h_of_45 = float(rng.choice([0.0, -0.35, -0.20]))
        d_a_def_45 = float(rng.choice([0.0, -0.30, -0.15]))
        d_a_of_45 = float(rng.choice([0.0, -0.35, -0.20]))
        d_h_def_45 = float(rng.choice([0.0, -0.30, -0.15]))
        s_h_45 = float(rng.choice([0.0, -1.2, -0.6]))
        s_a_45 = float(rng.choice([0.0, -1.2, -0.6]))

        # T-24h observa una versión parcial/ruidosa de las ausencias (incertidumbre previa)
        d_h_of_24 = 0.5 * d_h_of_45
        d_a_def_24 = 0.5 * d_a_def_45
        d_a_of_24 = 0.5 * d_a_of_45
        d_h_def_24 = 0.5 * d_h_def_45
        s_h_24 = 0.7 * s_h_45
        s_a_24 = 0.7 * s_a_45

        tasas_reales = ajustar_tasas(
            lh_base,
            la_base,
            delta_xi_h_of=d_h_of_45,
            delta_xi_h_def=d_h_def_45,
            delta_xi_a_of=d_a_of_45,
            delta_xi_a_def=d_a_def_45,
            s_news_h=s_h_45,
            s_news_a=s_a_45,
            tau=tau_verdadero,
            alpha_xi=alpha_verdadero,
        )
        dist_real = calcular_matriz_poisson(
            tasas_reales.lambda_h_adj,
            tasas_reales.lambda_a_adj,
            max_goals=9,
            rho=-0.06,
        )
        flat = dist_real.matriz.ravel()
        elegido = int(rng.choice(len(flat), p=flat))
        g_h, g_a = divmod(elegido, dist_real.matriz.shape[1])

        snap_24 = MatchSnapshot(
            match_id=f"CL-2026-M{i:03d}",
            horizonte=HorizonteSnapshot.T_24H,
            cutoff_ts=kickoff - timedelta(hours=24),
            kickoff_ts=kickoff,
            lambda_h_base=lh_base,
            lambda_a_base=la_base,
            delta_xi_h_of=d_h_of_24,
            delta_xi_h_def=d_h_def_24,
            delta_xi_a_of=d_a_of_24,
            delta_xi_a_def=d_a_def_24,
            s_news_h=s_h_24,
            s_news_a=s_a_24,
        )
        snap_45 = MatchSnapshot(
            match_id=f"CL-2026-M{i:03d}",
            horizonte=HorizonteSnapshot.T_45M,
            cutoff_ts=kickoff - timedelta(minutes=45),
            kickoff_ts=kickoff,
            lambda_h_base=lh_base,
            lambda_a_base=la_base,
            delta_xi_h_of=d_h_of_45,
            delta_xi_h_def=d_h_def_45,
            delta_xi_a_of=d_a_of_45,
            delta_xi_a_def=d_a_def_45,
            s_news_h=s_h_45,
            s_news_a=s_a_45,
        )
        cuotas = (
            max(1.03, 1.0 / (dist_real.prob_local * 1.05)),
            max(1.03, 1.0 / (dist_real.prob_empate * 1.05)),
            max(1.03, 1.0 / (dist_real.prob_visita * 1.05)),
        )

        registros.append(
            RegistroEvaluacionMultimodal(
                match_id=f"CL-2026-M{i:03d}",
                kickoff_ts=kickoff,
                home_goals=g_h,
                away_goals=g_a,
                rho=-0.06,
                snapshot_t24h=snap_24,
                snapshot_t45m=snap_45,
                cuotas_1x2=cuotas,
            )
        )
        kickoff += timedelta(days=2)

    return registros


class TestCalibracionYRegularizacionL2:
    """Valida calibración de (α_XI, τ), contracción L2 en ruido puro y walk-forward."""

    def test_recupera_senal_multimodal_y_mejora_log_loss(self) -> None:
        registros = _generar_registros_multimodales(
            n_partidos=220,
            seed=42,
            alpha_verdadero=1.0,
            tau_verdadero=0.14,
        )
        cal = calibrar_hiperparametros_ajuste(
            registros,
            horizonte=HorizonteSnapshot.T_45M,
            l2_alpha=0.01,
            l2_tau=0.05,
        )
        assert cal.converged is True
        assert cal.muestra_suficiente is True
        assert cal.alpha_xi > 0.3
        assert cal.tau > 0.02
        assert cal.log_loss_calibrado < cal.log_loss_base

    def test_ruido_puro_se_contrae_hacia_cero_con_penalizacion_l2(self) -> None:
        # Cuando los resultados provienen solo del baseline (alpha=0, tau=0),
        # L2 hacia cero evita sobreajuste en la capa multimodal.
        registros = _generar_registros_multimodales(
            n_partidos=90,
            seed=7,
            alpha_verdadero=0.0,
            tau_verdadero=0.0,
        )
        cal = calibrar_hiperparametros_ajuste(
            registros,
            l2_alpha=0.5,
            l2_tau=2.0,
            min_muestras_recomendadas=100,
        )
        assert cal.muestra_suficiente is False
        assert cal.alpha_xi < 0.25
        assert cal.tau < 0.05

    def test_calibracion_walk_forward_mejora_fuera_de_muestra(self) -> None:
        registros = _generar_registros_multimodales(
            n_partidos=180,
            seed=99,
            alpha_verdadero=1.1,
            tau_verdadero=0.15,
        )
        met_base, met_cal, historial = calibrar_walk_forward_ajuste(
            registros,
            min_entrenamiento=100,
            paso_recalibracion=20,
            l2_alpha=0.01,
            l2_tau=0.05,
        )
        assert len(historial) == 4
        assert met_base.n_partidos == 80
        assert met_cal.n_partidos == 80
        assert met_cal.log_loss < met_base.log_loss


class TestAblacionMultimodal:
    """Verifica ablación Baseline vs T-24h vs T-45m vs mercado devig."""

    def test_ablacion_ordena_baseline_t24h_t45m_y_genera_reporte(self) -> None:
        registros = _generar_registros_multimodales(
            n_partidos=240,
            seed=123,
            alpha_verdadero=1.0,
            tau_verdadero=0.14,
        )
        ablacion = ejecutar_ablacion_multimodal(registros, alpha_xi=1.0, tau=0.14)

        assert ablacion.metricas_t24h is not None
        assert ablacion.metricas_t45m is not None
        assert ablacion.metricas_mercado_potencia is not None
        assert ablacion.delta_ll_t24h_vs_base is not None and ablacion.delta_ll_t24h_vs_base < 0.0
        assert ablacion.delta_ll_t45m_vs_base is not None and ablacion.delta_ll_t45m_vs_base < 0.0
        assert ablacion.delta_ll_t45m_vs_t24h is not None and ablacion.delta_ll_t45m_vs_t24h < 0.0
        assert ablacion.delta_ll_t45m_vs_mercado is not None
        assert math.isfinite(ablacion.delta_ll_t45m_vs_mercado)

        tabla = formatear_reporte_ablacion_multimodal(ablacion)
        for etiqueta in ("baseline", "T-24h", "T-45m", "mercado_devig_potencia", "uniforme_1x2"):
            assert etiqueta in tabla

    def test_rechaza_registro_con_horizonte_inconsistente(self) -> None:
        kickoff = datetime(2026, 4, 10, 20, 0, tzinfo=UTC)
        snap_45 = MatchSnapshot(
            match_id="M1",
            horizonte=HorizonteSnapshot.T_45M,
            cutoff_ts=kickoff - timedelta(minutes=45),
            kickoff_ts=kickoff,
            lambda_h_base=1.5,
            lambda_a_base=1.1,
        )
        with pytest.raises(ValueError, match="horizonte T-24h"):
            RegistroEvaluacionMultimodal(
                match_id="M1",
                kickoff_ts=kickoff,
                home_goals=1,
                away_goals=0,
                snapshot_t24h=snap_45,
            )
