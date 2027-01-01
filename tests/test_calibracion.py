"""Pruebas unitarias para calibración regularizada L2 y ablación multimodal (Vía C)."""

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from evaluacion.calibracion import (
    RegistroEvaluacionMultimodal,
    aplicar_temperatura_1x2,
    calibrar_hiperparametros_ajuste,
    calibrar_temperatura_1x2,
    calibrar_temperatura_walk_forward,
    calibrar_walk_forward_ajuste,
    construir_registros_evaluacion_multimodal,
    ejecutar_ablacion_multimodal,
    formatear_reporte_ablacion_multimodal,
)
from features.schemas import HorizonteSnapshot, MatchSnapshot
from features.store import TemporalFeatureStore
from ingesta.odds import CuotaPartido1X2
from ingesta.stats import RegistroPartido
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

    def test_calibracion_temperatura_corrige_subdispersion_fuera_de_muestra(self) -> None:
        rng = np.random.default_rng(2027)
        probs_reales = []
        probs_subconf = []
        outcomes = []
        for _ in range(300):
            # Probabilidades reales nítidas suavizadas artificialmente (T=1.5)
            raw = rng.dirichlet([0.6, 0.5, 0.6])
            p_real = (float(raw[0]), float(raw[1]), float(raw[2]))
            y = int(rng.choice(3, p=raw))
            probs_reales.append(p_real)
            probs_subconf.append(aplicar_temperatura_1x2(p_real, 1.5))
            outcomes.append(y)

        cal = calibrar_temperatura_1x2(probs_subconf, outcomes, l2_reg=0.01)
        assert cal.converged is True
        assert cal.temperatura < 0.85
        assert cal.log_loss_despues < cal.log_loss_antes

        met_antes, met_desp, temps = calibrar_temperatura_walk_forward(
            probs_subconf,
            outcomes,
            min_entrenamiento=120,
            paso_recalibracion=60,
            l2_reg=0.01,
        )
        assert len(temps) == 3
        assert all(t < 0.90 for t in temps)
        assert met_desp.log_loss < met_antes.log_loss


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
        for etiqueta in (
            "baseline",
            "T-24h",
            "T-45m",
            "solo_delta_xi",
            "solo_s_news",
            "mercado_devig_potencia",
            "mercado_devig_proporcional",
            "uniforme_1x2",
            "ΔLL (T-45m vs Mercado devig potencia)",
        ):
            assert etiqueta in tabla
        assert ablacion.metricas_solo_delta_xi is not None
        assert ablacion.metricas_solo_s_news is not None
        assert ablacion.delta_ll_solo_delta_xi_vs_base is not None
        assert ablacion.delta_ll_solo_s_news_vs_base is not None

    def test_construir_registros_empareja_snapshots_y_cuota_de_cierre_t45m(
        self,
        tmp_path: Path,
    ) -> None:
        kickoff = datetime(2026, 9, 20, 20, 0, tzinfo=UTC)
        store = TemporalFeatureStore(tmp_path / "snapshots")
        snap_24 = MatchSnapshot(
            match_id="ESPN-CHI1-2026-8801",
            horizonte=HorizonteSnapshot.T_24H,
            cutoff_ts=kickoff - timedelta(hours=22),
            kickoff_ts=kickoff,
            lambda_h_base=1.55,
            lambda_a_base=1.10,
            s_news_h=-0.30,
        )
        snap_45 = MatchSnapshot(
            match_id="ESPN-CHI1-2026-8801",
            horizonte=HorizonteSnapshot.T_45M,
            cutoff_ts=kickoff - timedelta(minutes=45),
            kickoff_ts=kickoff,
            lambda_h_base=1.55,
            lambda_a_base=1.10,
            s_news_h=-0.45,
        )
        store.save_snapshot(snap_24)
        store.save_snapshot(snap_45)

        partido = RegistroPartido(
            match_id="ESPN-CHI1-2026-8801",
            season=2026,
            fecha_utc=kickoff,
            home_team="Colo-Colo",
            away_team="Cobresal",
            home_goals=2,
            away_goals=1,
            cuotas_1x2=(1.90, 3.40, 4.00),
        )
        cuotas_shadow = [
            CuotaPartido1X2(
                match_id=partido.match_id,
                event_id="8801",
                home_team=partido.home_team,
                away_team=partido.away_team,
                kickoff_ts=kickoff,
                captured_at_utc=kickoff - timedelta(hours=22),
                horizonte=HorizonteSnapshot.T_24H,
                fuente="the_odds_api",
                cuotas_consenso_1x2=(1.85, 3.50, 4.30),
                n_bookmakers=5,
            ),
            CuotaPartido1X2(
                match_id=partido.match_id,
                event_id="8801",
                home_team=partido.home_team,
                away_team=partido.away_team,
                kickoff_ts=kickoff,
                captured_at_utc=kickoff - timedelta(minutes=45),
                horizonte=HorizonteSnapshot.T_45M,
                fuente="the_odds_api",
                cuotas_consenso_1x2=(1.78, 3.60, 4.60),
                n_bookmakers=6,
            ),
        ]

        registros = construir_registros_evaluacion_multimodal(
            [partido],
            store,
            cuotas_shadow=cuotas_shadow,
        )
        assert len(registros) == 1
        reg = registros[0]
        assert reg.snapshot_t24h is not None
        assert reg.snapshot_t45m is not None
        assert reg.cuotas_1x2 == (1.78, 3.6, 4.6)

        ablacion = ejecutar_ablacion_multimodal(registros)
        assert ablacion.metricas_mercado_potencia is not None
        assert ablacion.metricas_mercado_proporcional is not None
        assert ablacion.delta_ll_t45m_vs_mercado is not None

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

    def test_calibracion_y_ablacion_resisten_rho_extremo_y_subconjunto_parcial_cuotas(self) -> None:
        kickoff = datetime(2026, 7, 1, 20, 0, tzinfo=UTC)
        # Partido 1: con cuotas y rho positivo cercano al borde cuando alpha_xi crece
        snap_1 = MatchSnapshot(
            match_id="M-CUOTA",
            horizonte=HorizonteSnapshot.T_45M,
            cutoff_ts=kickoff - timedelta(minutes=45),
            kickoff_ts=kickoff,
            lambda_h_base=2.2,
            lambda_a_base=1.5,
            delta_xi_a_def=-0.45,
            s_news_h=0.8,
        )
        # Partido 2: SIN cuotas y con error muy grande en baseline para separar subconjuntos
        snap_2 = MatchSnapshot(
            match_id="M-SIN-CUOTA",
            horizonte=HorizonteSnapshot.T_45M,
            cutoff_ts=kickoff + timedelta(days=1) - timedelta(minutes=45),
            kickoff_ts=kickoff + timedelta(days=1),
            lambda_h_base=3.0,
            lambda_a_base=0.3,
        )
        reg_1 = RegistroEvaluacionMultimodal(
            match_id="M-CUOTA",
            kickoff_ts=kickoff,
            home_goals=2,
            away_goals=1,
            rho=0.28,
            snapshot_t45m=snap_1,
            cuotas_1x2=(1.70, 3.80, 4.80),
        )
        reg_2 = RegistroEvaluacionMultimodal(
            match_id="M-SIN-CUOTA",
            kickoff_ts=kickoff + timedelta(days=1),
            home_goals=0,
            away_goals=2,
            rho=0.0,
            snapshot_t45m=snap_2,
            cuotas_1x2=None,
        )

        # La calibración no debe fallar incluso si L-BFGS-B explora alpha_xi alto con rho=0.28
        cal = calibrar_hiperparametros_ajuste([reg_1, reg_2])
        assert math.isfinite(cal.log_loss_calibrado)

        # En ablación, delta_ll_mercado_potencia_vs_base debe medirse SOLO sobre reg_1
        abl = ejecutar_ablacion_multimodal([reg_1, reg_2])
        abl_solo_cuotas = ejecutar_ablacion_multimodal([reg_1])
        assert abl.metricas_mercado_potencia is not None
        assert abl.delta_ll_mercado_potencia_vs_base is not None
        assert abl_solo_cuotas.delta_ll_mercado_potencia_vs_base is not None
        assert math.isclose(
            abl.delta_ll_mercado_potencia_vs_base,
            abl_solo_cuotas.delta_ll_mercado_potencia_vs_base,
            abs_tol=1e-12,
        )
        # No debe coincidir con (ll_mkt - ll_base_total) porque reg_2 distorsiona baseline total
        assert not math.isclose(
            abl.delta_ll_mercado_potencia_vs_base,
            abl.metricas_mercado_potencia.log_loss - abl.metricas_baseline.log_loss,
            abs_tol=1e-3,
        )
        tabla = formatear_reporte_ablacion_multimodal(abl)
        assert f"{abl.delta_ll_mercado_potencia_vs_base:+.4f}" in tabla

    def test_construir_registros_filtra_reprogramados_y_hereda_rho_del_snapshot(
        self,
        tmp_path: Path,
    ) -> None:
        kickoff_original = datetime(2026, 8, 1, 20, 0, tzinfo=UTC)
        kickoff_reprogramado = kickoff_original + timedelta(days=10)
        store = TemporalFeatureStore(tmp_path / "snapshots")

        # Snapshot T-24h quedó congelado para la fecha suspendida (10 días antes -> desfasado)
        store.save_snapshot(
            MatchSnapshot(
                match_id="ESPN-CHI1-2026-9901",
                horizonte=HorizonteSnapshot.T_24H,
                cutoff_ts=kickoff_original - timedelta(hours=20),
                kickoff_ts=kickoff_original,
                lambda_h_base=1.5,
                lambda_a_base=1.1,
                rho=0.07,
            )
        )
        # Snapshot T-45m sí corresponde a la fecha reprogramada real y trae rho autocontenido
        store.save_snapshot(
            MatchSnapshot(
                match_id="ESPN-CHI1-2026-9901",
                horizonte=HorizonteSnapshot.T_45M,
                cutoff_ts=kickoff_reprogramado - timedelta(minutes=45),
                kickoff_ts=kickoff_reprogramado,
                lambda_h_base=1.5,
                lambda_a_base=1.1,
                rho=0.09,
            )
        )
        partido = RegistroPartido(
            match_id="ESPN-CHI1-2026-9901",
            season=2026,
            fecha_utc=kickoff_reprogramado,
            home_team="Colo-Colo",
            away_team="Cobresal",
            home_goals=2,
            away_goals=0,
        )

        registros = construir_registros_evaluacion_multimodal([partido], store)
        assert len(registros) == 1
        assert registros[0].snapshot_t24h is None
        assert registros[0].snapshot_t45m is not None
        assert math.isclose(registros[0].rho, 0.09, abs_tol=1e-12)
