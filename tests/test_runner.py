"""Pruebas de integración para el runner de *shadow mode* (`features.runner`)."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from features.delta_xi import PerfilJugadorXI
from features.runner import (
    EstadoAccionSnapshot,
    VentanasShadow,
    cargar_predicciones_shadow,
    ejecutar_ciclo_shadow,
    formatear_reporte_runner,
)
from features.schemas import HorizonteSnapshot
from features.store import TemporalFeatureStore
from ingesta.odds import CuotaPartido1X2, cargar_cuotas_jsonl
from ingesta.stats import AlineacionPartido, PartidoProgramado, RegistroPartido
from noticias.schemas import CategoriaEvento, NewsEvent


def _partidos_historicos_sinteticos(base_utc: datetime) -> list[RegistroPartido]:
    equipos = ["Colo-Colo", "Universidad de Chile", "Cobresal", "Audax Italiano"]
    registros: list[RegistroPartido] = []
    idx = 0
    for ciclo in range(4):
        for local in equipos:
            for visita in equipos:
                if local == visita:
                    continue
                idx += 1
                fecha = base_utc - timedelta(days=120 - idx * 2)
                gh = 2 if local == "Colo-Colo" else 1
                ga = 0 if visita == "Audax Italiano" and ciclo % 2 == 0 else 1
                registros.append(
                    RegistroPartido(
                        match_id=f"ESPN-CHI1-2026-H{idx:03d}",
                        season=2026,
                        fecha_utc=fecha,
                        home_team=local,
                        away_team=visita,
                        home_goals=gh,
                        away_goals=ga,
                    )
                )
    return registros


def _alineacion_confirmada(
    event_id: str,
    home_team: str,
    away_team: str,
    *,
    incluir_vidal: bool = False,
) -> AlineacionPartido:
    titulares_h = [
        "Brayan Cortés",
        "Alan Saldivia",
        "Maximiliano Falcón",
        "Erick Wiemberg",
        "Óscar Opazo",
        "Esteban Pavez",
        "Vicente Pizarro",
        "Leonardo Gil",
        "Carlos Palacios",
        "Javier Correa",
        "Arturo Vidal" if incluir_vidal else "Lucas Cepeda",
    ]
    titulares_a = [f"Titular Visita {i}" for i in range(1, 12)]
    return AlineacionPartido(
        event_id=event_id,
        home_team=home_team,
        away_team=away_team,
        titulares_home=tuple(titulares_h),
        titulares_away=tuple(titulares_a),
        formacion_home="4-3-3",
        formacion_away="4-4-2",
    )


class FakeShadowConnector:
    """Conector determinista en memoria para probar el runner sin llamadas HTTP."""

    def __init__(
        self,
        *,
        historico: Sequence[RegistroPartido],
        fixtures: Sequence[PartidoProgramado],
        alineaciones: dict[str, AlineacionPartido] | None = None,
        fallar_lineup: bool = False,
    ) -> None:
        self.historico = list(historico)
        self.fixtures = list(fixtures)
        self.alineaciones = dict(alineaciones or {})
        self.fallar_lineup = fallar_lineup
        self.llamadas_historico = 0
        self.llamadas_lineup: list[str] = []

    def fetch_multi_season_records(
        self,
        seasons: Sequence[int],
        *,
        usar_cache: bool = True,
        solo_finalizados: bool = True,
    ) -> list[RegistroPartido]:
        self.llamadas_historico += 1
        permitidas = set(seasons)
        return [r for r in self.historico if r.season in permitidas]

    def fetch_upcoming_fixtures(
        self,
        *,
        seasons: Sequence[int] | None = None,
        usar_cache: bool = False,
        ahora_utc: datetime | None = None,
        solo_futuros: bool = True,
    ) -> list[PartidoProgramado]:
        ref = (ahora_utc or datetime.now(UTC)).astimezone(UTC)
        res = [fx for fx in self.fixtures if not solo_futuros or fx.kickoff_ts > ref]
        res.sort(key=lambda f: (f.kickoff_ts, f.match_id))
        return res

    def fetch_lineup(self, event_id: str, *, usar_cache: bool = False) -> AlineacionPartido:
        self.llamadas_lineup.append(event_id)
        if self.fallar_lineup:
            raise OSError("Timeout simulado en ESPN summary")
        return self.alineaciones.get(event_id, AlineacionPartido(event_id=event_id))


class TestVentanasShadow:
    """Valida reglas de selección temporal para cortes `T-24h` y `T-45m`."""

    def test_clasificacion_ventanas_y_fronteras(self) -> None:
        ventanas = VentanasShadow(
            t24h_min_horas=12.0,
            t24h_max_horas=26.0,
            t45m_min_minutos=15.0,
            t45m_max_minutos=75.0,
            esperar_planilla_hasta_min=35.0,
        )
        kickoff = datetime(2026, 5, 10, 20, 0, tzinfo=UTC)

        # Fuera de ventana (>26h)
        assert ventanas.horizonte_activo(kickoff, kickoff - timedelta(hours=30)) is None
        # Dentro de T-24h
        assert (
            ventanas.horizonte_activo(kickoff, kickoff - timedelta(hours=24))
            == HorizonteSnapshot.T_24H
        )
        assert (
            ventanas.horizonte_activo(kickoff, kickoff - timedelta(hours=12))
            == HorizonteSnapshot.T_24H
        )
        # Zona muerta entre T-24h y T-45m
        assert ventanas.horizonte_activo(kickoff, kickoff - timedelta(hours=4)) is None
        # Dentro de T-45m
        assert (
            ventanas.horizonte_activo(kickoff, kickoff - timedelta(minutes=60))
            == HorizonteSnapshot.T_45M
        )
        assert (
            ventanas.horizonte_activo(kickoff, kickoff - timedelta(minutes=15))
            == HorizonteSnapshot.T_45M
        )
        # Muy encima (<15m) o después del kickoff -> nunca congelar
        assert ventanas.horizonte_activo(kickoff, kickoff - timedelta(minutes=5)) is None
        assert ventanas.horizonte_activo(kickoff, kickoff) is None
        assert ventanas.horizonte_activo(kickoff, kickoff + timedelta(minutes=10)) is None

    def test_rechaza_ventanas_superpuestas_o_invalidas(self) -> None:
        with pytest.raises(ValueError, match="superponerse"):
            VentanasShadow(t24h_min_horas=1.0, t24h_max_horas=24.0, t45m_max_minutos=90.0)
        with pytest.raises(ValueError, match="esperar_planilla_hasta_min"):
            VentanasShadow(t45m_max_minutos=60.0, esperar_planilla_hasta_min=80.0)


class TestRunnerShadowModeIntegracion:
    """Valida ventanas, idempotencia, planillas T-45m, anti-leakage y dry-run."""

    def test_seleccion_ventanas_idempotencia_y_anti_leakage(self, tmp_path: Path) -> None:
        ahora = datetime(2026, 5, 10, 19, 15, tzinfo=UTC)
        historico = _partidos_historicos_sinteticos(ahora)
        # Agregar un partido futuro "filtrado por error" en el histórico para verificar anti-leakage
        historico.append(
            RegistroPartido(
                match_id="ESPN-CHI1-2026-FUTURO",
                season=2026,
                fecha_utc=ahora + timedelta(hours=1),
                home_team="Colo-Colo",
                away_team="Cobresal",
                home_goals=5,
                away_goals=0,
            )
        )

        fx_fuera = PartidoProgramado(
            match_id="ESPN-CHI1-2026-2001",
            event_id="2001",
            season=2026,
            kickoff_ts=ahora + timedelta(hours=40),
            home_team="Cobresal",
            away_team="Audax Italiano",
        )
        fx_t24h = PartidoProgramado(
            match_id="ESPN-CHI1-2026-2002",
            event_id="2002",
            season=2026,
            kickoff_ts=ahora + timedelta(hours=20),
            home_team="Colo-Colo",
            away_team="Universidad de Chile",
            cuotas_1x2=(2.05, 3.30, 3.70),
        )
        fx_t45m = PartidoProgramado(
            match_id="ESPN-CHI1-2026-2003",
            event_id="2003",
            season=2026,
            kickoff_ts=ahora + timedelta(minutes=45),
            home_team="Colo-Colo",
            away_team="Cobresal",
        )
        fx_ya_iniciado = PartidoProgramado(
            match_id="ESPN-CHI1-2026-2004",
            event_id="2004",
            season=2026,
            kickoff_ts=ahora - timedelta(minutes=5),
            home_team="Audax Italiano",
            away_team="Universidad de Chile",
        )

        alineacion_2003 = _alineacion_confirmada(
            "2003",
            "Colo-Colo",
            "Cobresal",
            incluir_vidal=False,
        )
        connector = FakeShadowConnector(
            historico=historico,
            fixtures=[fx_fuera, fx_t24h, fx_t45m, fx_ya_iniciado],
            alineaciones={"2003": alineacion_2003},
        )

        events_path = tmp_path / "eventos_deduplicados.jsonl"
        evento_valido = NewsEvent(
            categoria=CategoriaEvento.CONFLICTO_INSTITUCIONAL,
            equipo="Universidad de Chile",
            jugador=None,
            p_ausencia=0.0,
            fuentes=["RedGol", "Emol Deportes"],
            timestamp_utc=ahora - timedelta(hours=3),
            resumen="Conflicto interno confirmado en la dirigencia azul.",
        )
        evento_futuro_leak = NewsEvent(
            categoria=CategoriaEvento.CONFLICTO_INSTITUCIONAL,
            equipo="Colo-Colo",
            jugador=None,
            p_ausencia=0.0,
            fuentes=["RedGol", "La Tercera El Deportivo"],
            timestamp_utc=ahora + timedelta(minutes=10),
            resumen="Noticia posterior al cutoff que jamás debe entrar.",
        )
        events_path.write_text(
            evento_valido.model_dump_json() + "\n" + evento_futuro_leak.model_dump_json() + "\n",
            encoding="utf-8",
        )

        store = TemporalFeatureStore(tmp_path / "snapshots")
        preds_path = tmp_path / "predicciones_shadow.jsonl"
        planteles = {
            "Colo-Colo": [
                PerfilJugadorXI(
                    jugador="Arturo Vidal",
                    equipo="Colo-Colo",
                    valor_of=0.35,
                    valor_def=0.20,
                    reemplazo_valor_of=0.15,
                    reemplazo_valor_def=0.15,
                )
            ]
        }

        # Primera corrida: congela exactamente 2 snapshots (T-24h y T-45m)
        rep1 = ejecutar_ciclo_shadow(
            connector=connector,
            store=store,
            ahora_utc=ahora,
            events_path=events_path,
            predictions_path=preds_path,
            temporadas_entrenamiento=[2026],
            planteles_por_equipo=planteles,
        )
        assert rep1.n_fixtures_programados == 3  # excluye el ya iniciado
        assert rep1.n_en_ventana == 2
        assert rep1.congelados == 2
        assert rep1.omitidos_existentes == 0
        assert rep1.errores == 0
        assert rep1.modelo_entrenado is True
        # El partido futuro en histórico fue filtrado (48 en lugar de 49)
        assert rep1.n_partidos_entrenamiento == 48
        # El evento posterior al cutoff fue filtrado (1 en lugar de 2)
        assert rep1.n_eventos_cargados == 1

        # Verificar snapshots en disco y contenido
        snap_24h = store.load_snapshot("ESPN-CHI1-2026-2002", HorizonteSnapshot.T_24H)
        assert snap_24h.s_news_a < 0.0  # Conflicto en la U entró
        assert snap_24h.s_news_h == 0.0  # Evento futuro de Colo-Colo NO entró (anti-leakage)

        snap_45m = store.load_snapshot("ESPN-CHI1-2026-2003", HorizonteSnapshot.T_45M)
        assert snap_45m.delta_xi_h_of < 0.0  # Vidal ausente en planilla confirmada

        # Verificar predicciones append-only
        preds = cargar_predicciones_shadow(preds_path)
        assert len(preds) == 2
        por_id = {p.match_id: p for p in preds}
        assert por_id["ESPN-CHI1-2026-2002"].cuotas_1x2 == (2.05, 3.30, 3.70)
        assert por_id["ESPN-CHI1-2026-2003"].planilla_home_confirmada is True
        assert por_id["ESPN-CHI1-2026-2003"].planilla_home is not None
        assert len(por_id["ESPN-CHI1-2026-2003"].planilla_home) == 11

        bytes_24h_antes = store.snapshot_path(
            "ESPN-CHI1-2026-2002", HorizonteSnapshot.T_24H
        ).read_bytes()
        llamadas_hist_antes = connector.llamadas_historico

        # Segunda corrida idéntica: estrictamente idempotente (0 escritos, 0 reentrenamiento)
        rep2 = ejecutar_ciclo_shadow(
            connector=connector,
            store=store,
            ahora_utc=ahora,
            events_path=events_path,
            predictions_path=preds_path,
            temporadas_entrenamiento=[2026],
            planteles_por_equipo=planteles,
        )
        assert rep2.congelados == 0
        assert rep2.omitidos_existentes == 2
        assert rep2.modelo_entrenado is False
        assert connector.llamadas_historico == llamadas_hist_antes
        assert (
            store.snapshot_path("ESPN-CHI1-2026-2002", HorizonteSnapshot.T_24H).read_bytes()
            == bytes_24h_antes
        )
        assert len(cargar_predicciones_shadow(preds_path)) == 2

        texto = formatear_reporte_runner(rep1)
        assert "ESPN-CHI1-2026-2002" in texto
        assert "planilla=confirmada" in texto

    def test_t45m_difiere_sin_planilla_y_congela_al_llegar_o_vencer_umbral(
        self,
        tmp_path: Path,
    ) -> None:
        kickoff = datetime(2026, 5, 10, 20, 0, tzinfo=UTC)
        historico = _partidos_historicos_sinteticos(kickoff - timedelta(hours=2))
        fx = PartidoProgramado(
            match_id="ESPN-CHI1-2026-3001",
            event_id="3001",
            season=2026,
            kickoff_ts=kickoff,
            home_team="Colo-Colo",
            away_team="Cobresal",
        )
        connector = FakeShadowConnector(historico=historico, fixtures=[fx], alineaciones={})
        store = TemporalFeatureStore(tmp_path / "snapshots")
        preds_path = tmp_path / "predicciones_shadow.jsonl"

        # 1. A T-60m sin planilla (> umbral 35m): difiere sin congelar ni entrenar
        rep_60m = ejecutar_ciclo_shadow(
            connector=connector,
            store=store,
            ahora_utc=kickoff - timedelta(minutes=60),
            predictions_path=preds_path,
            temporadas_entrenamiento=[2026],
        )
        assert rep_60m.diferidos_planilla == 1
        assert rep_60m.congelados == 0
        assert rep_60m.modelo_entrenado is False
        assert not store.exists(fx.match_id, HorizonteSnapshot.T_45M)

        # 2. A T-25m sin planilla (<= umbral 35m): congela igual para no perder el partido
        rep_25m = ejecutar_ciclo_shadow(
            connector=connector,
            store=store,
            ahora_utc=kickoff - timedelta(minutes=25),
            predictions_path=preds_path,
            temporadas_entrenamiento=[2026],
        )
        assert rep_25m.congelados == 1
        assert store.exists(fx.match_id, HorizonteSnapshot.T_45M)
        preds = cargar_predicciones_shadow(preds_path)
        assert len(preds) == 1
        assert preds[0].planilla_home_confirmada is False
        assert preds[0].planilla_home is None

    def test_dry_run_y_error_transitorio_de_planilla(self, tmp_path: Path) -> None:
        kickoff = datetime(2026, 5, 10, 20, 0, tzinfo=UTC)
        historico = _partidos_historicos_sinteticos(kickoff - timedelta(hours=2))
        fx = PartidoProgramado(
            match_id="ESPN-CHI1-2026-4001",
            event_id="4001",
            season=2026,
            kickoff_ts=kickoff,
            home_team="Colo-Colo",
            away_team="Cobresal",
        )
        connector = FakeShadowConnector(
            historico=historico,
            fixtures=[fx],
            fallar_lineup=True,
        )
        store = TemporalFeatureStore(tmp_path / "snapshots")
        preds_path = tmp_path / "predicciones_shadow.jsonl"

        rep = ejecutar_ciclo_shadow(
            connector=connector,
            store=store,
            ahora_utc=kickoff - timedelta(minutes=25),
            predictions_path=preds_path,
            temporadas_entrenamiento=[2026],
            dry_run=True,
        )
        assert rep.simulados_dry_run == 1
        assert rep.congelados == 0
        assert rep.errores == 0
        assert rep.resultados[0].estado == EstadoAccionSnapshot.DRY_RUN
        assert not store.exists(fx.match_id, HorizonteSnapshot.T_45M)
        assert not preds_path.exists()

    def test_congela_cuotas_1x2_en_t24h_y_t45m_sin_bloquear_por_error(
        self,
        tmp_path: Path,
    ) -> None:
        kickoff = datetime(2026, 5, 10, 20, 0, tzinfo=UTC)
        historico = _partidos_historicos_sinteticos(kickoff - timedelta(days=2))
        fx = PartidoProgramado(
            match_id="ESPN-CHI1-2026-5501",
            event_id="5501",
            season=2026,
            kickoff_ts=kickoff,
            home_team="Colo-Colo",
            away_team="Universidad de Chile",
        )
        connector = FakeShadowConnector(
            historico=historico,
            fixtures=[fx],
            alineaciones={"5501": _alineacion_confirmada("5501", fx.home_team, fx.away_team)},
        )

        class _FakeOddsConnector:
            def __init__(self, cuotas: tuple[float, float, float]) -> None:
                self.cuotas = cuotas
                self.llamadas = 0

            def fetch_odds_for_fixtures(
                self,
                fixtures: Sequence[PartidoProgramado],
                *,
                ahora_utc: datetime | None = None,
            ) -> dict[str, CuotaPartido1X2]:
                self.llamadas += 1
                ref = (ahora_utc or datetime.now(UTC)).astimezone(UTC)
                return {
                    f.match_id: CuotaPartido1X2(
                        match_id=f.match_id,
                        event_id=f.event_id,
                        home_team=f.home_team,
                        away_team=f.away_team,
                        kickoff_ts=f.kickoff_ts,
                        captured_at_utc=ref,
                        fuente="the_odds_api",
                        cuotas_consenso_1x2=self.cuotas,
                        n_bookmakers=4,
                    )
                    for f in fixtures
                }

        store = TemporalFeatureStore(tmp_path / "snapshots")
        preds_path = tmp_path / "predicciones_shadow.jsonl"
        odds_path = tmp_path / "cuotas_shadow.jsonl"

        odds_24 = _FakeOddsConnector((2.05, 3.30, 3.70))
        rep_24 = ejecutar_ciclo_shadow(
            connector=connector,
            store=store,
            ahora_utc=kickoff - timedelta(hours=20),
            predictions_path=preds_path,
            odds_connector=odds_24,
            odds_path=odds_path,
            temporadas_entrenamiento=[2026],
        )
        assert rep_24.congelados == 1
        assert rep_24.cuotas_capturadas == 1
        assert odds_24.llamadas == 1

        # Re-ejecutar en misma ventana no vuelve a llamar al conector de cuotas (cuota cuidada)
        rep_24_dup = ejecutar_ciclo_shadow(
            connector=connector,
            store=store,
            ahora_utc=kickoff - timedelta(hours=19),
            predictions_path=preds_path,
            odds_connector=odds_24,
            odds_path=odds_path,
            temporadas_entrenamiento=[2026],
        )
        assert rep_24_dup.omitidos_existentes == 1
        assert odds_24.llamadas == 1

        # T-45m congela cuotas de cierre actualizadas
        odds_45 = _FakeOddsConnector((1.95, 3.40, 3.95))
        rep_45 = ejecutar_ciclo_shadow(
            connector=connector,
            store=store,
            ahora_utc=kickoff - timedelta(minutes=45),
            predictions_path=preds_path,
            odds_connector=odds_45,
            odds_path=odds_path,
            temporadas_entrenamiento=[2026],
        )
        assert rep_45.congelados == 1
        assert rep_45.cuotas_capturadas == 1

        cuotas_guardadas = cargar_cuotas_jsonl(odds_path)
        assert len(cuotas_guardadas) == 2
        assert cuotas_guardadas[0].horizonte == HorizonteSnapshot.T_24H
        assert cuotas_guardadas[0].cuotas_consenso_1x2 == (2.05, 3.3, 3.7)
        assert cuotas_guardadas[1].horizonte == HorizonteSnapshot.T_45M
        assert cuotas_guardadas[1].cuotas_consenso_1x2 == (1.95, 3.4, 3.95)

        preds = cargar_predicciones_shadow(preds_path)
        assert preds[1].cuotas_1x2 == (1.95, 3.4, 3.95)
        assert preds[1].fuente_cuotas == "the_odds_api"
        assert preds[1].n_bookmakers_cuotas == 4
        assert "Cuotas 1X2 capturadas    : 1" in formatear_reporte_runner(rep_45)

    def test_temperatura_y_cache_copas_separa_pasadas_y_actual(self, tmp_path: Path) -> None:
        kickoff = datetime(2026, 5, 10, 20, 0, tzinfo=UTC)
        historico = _partidos_historicos_sinteticos(kickoff - timedelta(days=2))
        fx = PartidoProgramado(
            match_id="ESPN-CHI1-2026-6601",
            event_id="6601",
            season=2026,
            kickoff_ts=kickoff,
            home_team="Colo-Colo",
            away_team="Cobresal",
        )

        class _ConnectorConCopas(FakeShadowConnector):
            def __init__(self) -> None:
                super().__init__(historico=historico, fixtures=[fx])
                self.llamadas_copas: list[tuple[tuple[int, ...], bool]] = []

            def fetch_cup_match_dates(
                self,
                seasons: Sequence[int],
                *,
                usar_cache: bool = True,
            ) -> list[tuple[datetime, str]]:
                self.llamadas_copas.append((tuple(seasons), usar_cache))
                return [(kickoff - timedelta(days=3), "Colo-Colo")]

        conn = _ConnectorConCopas()
        store = TemporalFeatureStore(tmp_path / "snapshots")
        preds_path = tmp_path / "preds.jsonl"

        rep = ejecutar_ciclo_shadow(
            connector=conn,
            store=store,
            ahora_utc=kickoff - timedelta(hours=20),
            predictions_path=preds_path,
            temporadas_entrenamiento=[2025, 2026],
            incluir_copas_descanso=True,
            temperatura=0.90,
            usar_cache_pasadas=True,
            usar_cache_actual=False,
        )
        assert rep.congelados == 1
        # Temporada pasada (2025) usa caché=True; temporada en curso (2026) refresca caché=False
        assert conn.llamadas_copas == [((2025,), True), ((2026,), False)]
        preds = cargar_predicciones_shadow(preds_path)
        assert len(preds) == 1
        assert preds[0].temperatura_calibracion == 0.90
        # Con T < 1.0 la probabilidad máxima aumenta respecto a probs_base_1x2 (sin eventos)
        assert max(preds[0].probs_adj_1x2) > max(preds[0].probs_base_1x2)
