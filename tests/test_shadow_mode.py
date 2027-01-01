"""Prueba de integración end-to-end de shadow mode conectando Vía A + Vía B + Vía C."""

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from evaluacion.calibracion import RegistroEvaluacionMultimodal, ejecutar_ablacion_multimodal
from features.delta_xi import PerfilJugadorXI
from features.schemas import HorizonteSnapshot
from features.shadow_mode import generar_y_congelar_snapshot
from features.store import SnapshotYaExisteError, TemporalFeatureStore
from modelo.dixon_coles import DixonColesModel, PartidoHistorico
from noticias.deduplicador import deduplicar_eventos
from noticias.schemas import CategoriaEvento, NewsEvent


def _modelo_dixon_coles_entrenado() -> DixonColesModel:
    partidos: list[PartidoHistorico] = []
    equipos = ["Colo-Colo", "Universidad de Chile", "Cobresal", "Audax Italiano"]
    f = date(2026, 1, 10)
    for ciclo in range(4):
        for local in equipos:
            for visita in equipos:
                if local == visita:
                    continue
                gh = 2 if local == "Colo-Colo" else 1
                ga = 0 if visita == "Audax Italiano" and ciclo % 2 == 0 else 1
                partidos.append(PartidoHistorico(f, local, visita, gh, ga))
                f += timedelta(days=1)
    return DixonColesModel(xi=0.001, l2_reg=0.1).fit(partidos)


class TestOrquestadorShadowModeEndToEnd:
    """Valida flujo completo T-24h -> T-45m con deduplicación, δ_XI, store inmutable y ablación."""

    def test_flujo_completo_t24h_y_t45m_sin_doble_conteo_ni_leakage(
        self,
        tmp_path: Path,
    ) -> None:
        modelo = _modelo_dixon_coles_entrenado()
        store = TemporalFeatureStore(tmp_path / "snapshots")
        kickoff = datetime(2026, 5, 10, 20, 0, tzinfo=UTC)
        cutoff_24h = kickoff - timedelta(hours=24)
        cutoff_45m = kickoff - timedelta(minutes=45)

        plantel_cc = [
            PerfilJugadorXI(
                jugador="Arturo Vidal",
                equipo="Colo-Colo",
                valor_of=0.35,
                valor_def=0.20,
                reemplazo_valor_of=0.15,
                reemplazo_valor_def=0.15,
            ),
            PerfilJugadorXI(
                jugador="Javier Correa",
                equipo="Colo-Colo",
                valor_of=0.45,
                valor_def=0.05,
                reemplazo_valor_of=0.20,
                reemplazo_valor_def=0.05,
            ),
        ]

        # Reportes brutos de dos fuentes independientes -> se fusionan en c_e = 1
        eventos_brutos = [
            NewsEvent(
                categoria=CategoriaEvento.DUDA_FISICA,
                equipo="Colo Colo",
                jugador="Vidal",
                p_ausencia=0.5,
                fuentes=["AlAireLibre"],
                timestamp_utc=cutoff_24h - timedelta(hours=6),
                resumen="Arturo Vidal con molestia muscular en evaluación.",
            ),
            NewsEvent(
                categoria=CategoriaEvento.DUDA_FISICA,
                equipo="Colo-Colo",
                jugador="Arturo Vidal",
                p_ausencia=0.5,
                fuentes=["Emol Deportes"],
                timestamp_utc=cutoff_24h - timedelta(hours=2),
                resumen="Vidal continúa en duda para el superclásico.",
            ),
            NewsEvent(
                categoria=CategoriaEvento.CONFLICTO_INSTITUCIONAL,
                equipo="Universidad de Chile",
                jugador=None,
                p_ausencia=0.0,
                fuentes=["RedGol", "La Tercera El Deportivo"],
                timestamp_utc=cutoff_24h - timedelta(hours=4),
                resumen="Conflicto interno en la dirigencia azul previo al partido.",
            ),
        ]
        eventos_dedup = deduplicar_eventos(eventos_brutos)

        # 1. Corte T-24h: Vidal entra como ausencia probabilística (p=0.5) en δ_XI
        # y NO se doble-cuenta en s_news_h (que queda en 0.0), mientras conflicto va a s_news_a.
        res_24h = generar_y_congelar_snapshot(
            match_id="CL-2026-F10-CC-UCH",
            home_team="Colo-Colo",
            away_team="La U",
            horizonte=HorizonteSnapshot.T_24H,
            cutoff_ts=cutoff_24h,
            kickoff_ts=kickoff,
            modelo_base=modelo,
            eventos=eventos_dedup,
            plantel_h=plantel_cc,
            store=store,
        )
        assert res_24h.ruta_snapshot is not None and res_24h.ruta_snapshot.is_file()
        assert res_24h.snapshot.delta_xi_h_of < 0.0
        assert res_24h.snapshot.s_news_h == 0.0  # Sin doble conteo del evento de Vidal
        assert res_24h.snapshot.s_news_a < 0.0  # Conflicto institucional azul sí entra en S_news
        assert math.isclose(sum(res_24h.prediccion_ajustada.probs_1x2), 1.0, abs_tol=1e-12)

        # Congelar de nuevo el mismo T-24h debe fallar por inmutabilidad
        with pytest.raises(SnapshotYaExisteError):
            generar_y_congelar_snapshot(
                match_id="CL-2026-F10-CC-UCH",
                home_team="Colo-Colo",
                away_team="La U",
                horizonte=HorizonteSnapshot.T_24H,
                cutoff_ts=cutoff_24h,
                kickoff_ts=kickoff,
                modelo_base=modelo,
                eventos=eventos_dedup,
                plantel_h=plantel_cc,
                store=store,
            )

        # 2. Corte T-45m: sale planilla oficial sin Vidal ni Correa -> p_ausencia = 1.0 para ambos
        res_45m = generar_y_congelar_snapshot(
            match_id="CL-2026-F10-CC-UCH",
            home_team="Colo-Colo",
            away_team="Universidad de Chile",
            horizonte=HorizonteSnapshot.T_45M,
            cutoff_ts=cutoff_45m,
            kickoff_ts=kickoff,
            modelo_base=modelo,
            eventos=eventos_dedup,
            plantel_h=plantel_cc,
            planilla_confirmada_h=["Brayan Cortés", "Esteban Pavez"],
            store=store,
        )
        assert len(res_45m.ausencias_h) == 2
        assert res_45m.snapshot.delta_xi_h_of < res_24h.snapshot.delta_xi_h_of
        assert res_45m.tasas_ajustadas.lambda_h_adj < res_24h.tasas_ajustadas.lambda_h_adj

        # 3. Evaluación en ablación multimodal desde los snapshots cargados del store
        reg = RegistroEvaluacionMultimodal(
            match_id="CL-2026-F10-CC-UCH",
            kickoff_ts=kickoff,
            home_goals=1,
            away_goals=1,
            rho=res_45m.rho,
            snapshot_t24h=store.load_snapshot("CL-2026-F10-CC-UCH", HorizonteSnapshot.T_24H),
            snapshot_t45m=store.load_snapshot("CL-2026-F10-CC-UCH", HorizonteSnapshot.T_45M),
            cuotas_1x2=(2.10, 3.30, 3.60),
        )
        abl = ejecutar_ablacion_multimodal([reg])
        assert abl.n_partidos == 1
        assert abl.metricas_t24h is not None
        assert abl.metricas_t45m is not None
        assert abl.metricas_mercado_potencia is not None

    def test_reacota_rho_si_ajuste_multimodal_incrementa_lambdas(self) -> None:
        modelo = _modelo_dixon_coles_entrenado()
        # Forzar tasas base altas + rho positivo al borde de factibilidad
        modelo.mu_0 = 0.6
        modelo.home_adv = 0.25
        modelo.rho = 0.30

        kickoff = datetime(2026, 6, 1, 20, 0, tzinfo=UTC)
        cutoff = kickoff - timedelta(minutes=45)
        # Baja defensiva fuerte del visitante eleva lambda_h_adj por encima del límite original
        plantel_visita = [
            PerfilJugadorXI(
                jugador="Defensa Estrella",
                equipo="Audax Italiano",
                valor_of=0.05,
                valor_def=0.90,
                reemplazo_valor_of=0.05,
                reemplazo_valor_def=0.10,
            )
        ]

        res = generar_y_congelar_snapshot(
            match_id="CL-2026-RHO-EXTREMO",
            home_team="Colo-Colo",
            away_team="Audax Italiano",
            horizonte=HorizonteSnapshot.T_45M,
            cutoff_ts=cutoff,
            kickoff_ts=kickoff,
            modelo_base=modelo,
            plantel_a=plantel_visita,
            planilla_confirmada_a=["Otro Jugador"],
            alpha_xi=1.5,
        )
        assert res.tasas_ajustadas.lambda_h_adj > res.snapshot.lambda_h_base
        assert math.isclose(sum(res.prediccion_ajustada.probs_1x2), 1.0, abs_tol=1e-12)
