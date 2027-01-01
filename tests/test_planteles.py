"""Pruebas unitarias e integración para generación de `PerfilJugadorXI` y cableado `δ_XI`."""

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

from features.planteles import (
    ConfigPlantelesXI,
    aplicar_alineaciones_recientes,
    archivo_planteles_vigente,
    cargar_planteles_xi_json,
    construir_perfiles_planteles,
    formatear_resumen_planteles,
    guardar_planteles_xi_json,
    seleccionar_xi_habitual_club,
)
from features.runner import (
    EstadoAccionSnapshot,
    VentanasShadow,
    ejecutar_ciclo_shadow,
)
from features.schemas import HorizonteSnapshot
from features.shadow_mode import generar_y_congelar_snapshot
from features.store import TemporalFeatureStore
from ingesta.jugadores import (
    EstadisticaJugador,
    PosicionJugador,
    consolidar_planteles_temporada,
)
from ingesta.stats import AlineacionPartido, JugadorAlineacion, PartidoProgramado, RegistroPartido
from modelo.dixon_coles import DixonColesModel
from noticias.schemas import CategoriaEvento, NewsEvent


def _plantel_sintetico_club(
    equipo: str,
    *,
    prefijo: str,
    goles_estrella: float = 16.0,
) -> list[EstadisticaJugador]:
    """Genera un plantel completo de 16 jugadores (11 titulares + 5 suplentes)."""
    jugadores: list[EstadisticaJugador] = [
        # 2 arqueros (1 titular, 1 suplente)
        EstadisticaJugador(
            athlete_id=f"{prefijo}-G1",
            nombre=f"{prefijo} Arquero Titular",
            equipo=equipo,
            season=2026,
            posicion=PosicionJugador.ARQUERO,
            apariciones=28,
            titularidades=28,
            minutos=2520.0,
            atajadas=95.0,
            goles_recibidos=22.0,
            vallas_invictas=13.0,
            enriquecido_core=True,
        ),
        EstadisticaJugador(
            athlete_id=f"{prefijo}-G2",
            nombre=f"{prefijo} Arquero Suplente",
            equipo=equipo,
            season=2026,
            posicion=PosicionJugador.ARQUERO,
            apariciones=4,
            titularidades=4,
            minutos=360.0,
            atajadas=8.0,
            goles_recibidos=7.0,
            vallas_invictas=0.0,
            enriquecido_core=True,
        ),
    ]
    # 5 defensas (4 titulares + 1 suplente)
    for i in range(1, 6):
        es_tit = i <= 4
        jugadores.append(
            EstadisticaJugador(
                athlete_id=f"{prefijo}-D{i}",
                nombre=f"{prefijo} Defensa {i}",
                equipo=equipo,
                season=2026,
                posicion=PosicionJugador.DEFENSA,
                apariciones=26 if es_tit else 7,
                titularidades=25 if es_tit else 4,
                minutos=2200.0 if es_tit else 400.0,
                goles=2.0 if es_tit else 0.0,
                entradas_efectivas=48.0 if es_tit else 5.0,
                intercepciones=44.0 if es_tit else 4.0,
                despejes=90.0 if es_tit else 8.0,
                tiros_bloqueados=22.0 if es_tit else 2.0,
                recuperaciones=130.0 if es_tit else 15.0,
                goles_recibidos=20.0 if es_tit else 8.0,
                enriquecido_core=True,
            )
        )
    # 5 mediocampistas (3 titulares + 2 suplentes)
    for i in range(1, 6):
        es_tit = i <= 3
        jugadores.append(
            EstadisticaJugador(
                athlete_id=f"{prefijo}-M{i}",
                nombre=f"{prefijo} Volante {i}",
                equipo=equipo,
                season=2026,
                posicion=PosicionJugador.MEDIOCAMPO,
                apariciones=27 if es_tit else 9,
                titularidades=24 if es_tit else 3,
                minutos=2100.0 if es_tit else 360.0,
                goles=5.0 if es_tit else 0.0,
                asistencias=7.0 if es_tit else 1.0,
                tiros=35.0 if es_tit else 5.0,
                tiros_al_arco=15.0 if es_tit else 1.0,
                pases_clave=38.0 if es_tit else 3.0,
                entradas_efectivas=40.0 if es_tit else 4.0,
                intercepciones=30.0 if es_tit else 3.0,
                recuperaciones=150.0 if es_tit else 18.0,
                enriquecido_core=True,
            )
        )
    # 4 delanteros (3 titulares + 1 suplente)
    for i in range(1, 5):
        es_tit = i <= 3
        es_estrella = i == 1
        jugadores.append(
            EstadisticaJugador(
                athlete_id=f"{prefijo}-F{i}",
                nombre=f"{prefijo} Estrella Gol" if es_estrella else f"{prefijo} Delantero {i}",
                equipo=equipo,
                season=2026,
                posicion=PosicionJugador.DELANTERO,
                apariciones=28 if es_tit else 10,
                titularidades=26 if es_tit else 2,
                minutos=2300.0 if es_tit else 320.0,
                goles=goles_estrella if es_estrella else (7.0 if es_tit else 0.0),
                asistencias=6.0 if es_estrella else (3.0 if es_tit else 0.0),
                tiros=82.0 if es_estrella else (35.0 if es_tit else 6.0),
                tiros_al_arco=42.0 if es_estrella else (15.0 if es_tit else 1.0),
                pases_clave=30.0 if es_estrella else (12.0 if es_tit else 2.0),
                grandes_ocasiones_creadas=8.0 if es_estrella else (2.0 if es_tit else 0.0),
                enriquecido_core=True,
            )
        )
    return jugadores


def _historico_sintetico_partidos() -> list[RegistroPartido]:
    equipos = ["Colo-Colo", "Universidad de Chile", "Cobresal", "Palestino"]
    partidos: list[RegistroPartido] = []
    fecha = datetime(2025, 3, 1, 20, 0, tzinfo=UTC)
    idx = 0
    for _ in range(4):
        for h in equipos:
            for a in equipos:
                if h == a:
                    continue
                idx += 1
                partidos.append(
                    RegistroPartido(
                        match_id=f"H-{idx:03d}",
                        season=2025,
                        fecha_utc=fecha,
                        home_team=h,
                        away_team=a,
                        home_goals=2 if h == "Colo-Colo" else 1,
                        away_goals=1 if a == "Universidad de Chile" else 0,
                    )
                )
                fecha += timedelta(days=2)
    return partidos


class _FakeShadowConnector:
    def __init__(
        self,
        historico: list[RegistroPartido],
        fixtures: list[PartidoProgramado],
        alineaciones: dict[str, AlineacionPartido],
    ) -> None:
        self._historico = historico
        self._fixtures = fixtures
        self._alineaciones = alineaciones

    def fetch_multi_season_records(
        self,
        seasons: list[int] | tuple[int, ...],
        *,
        usar_cache: bool = True,
        solo_finalizados: bool = True,
    ) -> list[RegistroPartido]:
        return list(self._historico)

    def fetch_upcoming_fixtures(
        self,
        *,
        seasons: list[int] | tuple[int, ...] | None = None,
        usar_cache: bool = False,
        ahora_utc: datetime | None = None,
        solo_futuros: bool = True,
    ) -> list[PartidoProgramado]:
        return list(self._fixtures)

    def fetch_lineup(self, event_id: str, *, usar_cache: bool = False) -> AlineacionPartido:
        return self._alineaciones[event_id]


class TestPipelinePlantelesXI:
    """Valida identificación del XI habitual, contracción Bayesiana, reemplazos y JSON."""

    def test_selecciona_xi_estructurado_y_calcula_impacto_realista(self, tmp_path: Path) -> None:
        jugadores = (
            _plantel_sintetico_club("Colo-Colo", prefijo="CC", goles_estrella=18.0)
            + _plantel_sintetico_club("Universidad de Chile", prefijo="UCH", goles_estrella=12.0)
            + [
                # Recién ascendido sin minutos en Primera División
                EstadisticaJugador(
                    athlete_id="SL-1",
                    nombre="Debutante Canario",
                    equipo="San Luis de Quillota",
                    season=2027,
                    posicion=PosicionJugador.DELANTERO,
                    minutos=0.0,
                )
            ]
        )

        xi_cc = seleccionar_xi_habitual_club([j for j in jugadores if j.equipo == "Colo-Colo"])
        assert len(xi_cc) == 11
        posiciones_xi = [j.posicion for j in xi_cc]
        assert posiciones_xi.count(PosicionJugador.ARQUERO) == 1
        assert posiciones_xi.count(PosicionJugador.DEFENSA) >= 3
        assert posiciones_xi.count(PosicionJugador.MEDIOCAMPO) >= 2
        assert posiciones_xi.count(PosicionJugador.DELANTERO) >= 1

        cfg = ConfigPlantelesXI()
        planteles = construir_perfiles_planteles(jugadores, config=cfg)
        assert set(planteles.keys()) == {
            "Colo-Colo",
            "Universidad de Chile",
            "San Luis de Quillota",
        }

        perfiles_cc = planteles["Colo-Colo"]
        titulares_cc = [p for p in perfiles_cc if p.es_titular_habitual]
        assert len(titulares_cc) == 11

        estrella = next(p for p in titulares_cc if p.athlete_id == "CC-F1")
        assert estrella.impacto_baja_of > 0.03
        assert cfg.delta_min <= estrella.impacto_baja_of <= cfg.delta_max

        arquero = next(p for p in titulares_cc if p.athlete_id == "CC-G1")
        assert arquero.impacto_baja_def > 0.0

        # Club ascendido sin minutos no inventa titulares artificiales
        assert all(not p.es_titular_habitual for p in planteles["San Luis de Quillota"])

        # Persistencia JSON ida y vuelta + tabla resumen
        ruta_json = guardar_planteles_xi_json(
            planteles,
            tmp_path / "planteles_xi.json",
            metadata={"season": 2027},
        )
        cargados = cargar_planteles_xi_json(ruta_json)
        assert cargados.keys() == planteles.keys()
        estrella_recargada = next(p for p in cargados["Colo-Colo"] if p.athlete_id == "CC-F1")
        assert math.isclose(estrella_recargada.valor_of, estrella.valor_of, abs_tol=1e-4)
        assert math.isclose(
            estrella_recargada.reemplazo_valor_of,
            estrella.reemplazo_valor_of,
            abs_tol=1e-4,
        )

        resumen = formatear_resumen_planteles(cargados)
        assert "Colo-Colo" in resumen
        assert "CC Estrella Gol" in resumen

        # Vigencia del archivo JSON (para evitar refrescos redundantes en CI)
        assert archivo_planteles_vigente(ruta_json, max_age_hours=24.0) is True
        assert (
            archivo_planteles_vigente(
                ruta_json,
                max_age_hours=24.0,
                ahora_utc=datetime.now(UTC) + timedelta(hours=30),
            )
            is False
        )

    def test_retorno_prestamo_no_desplaza_titular_y_piso_delta_cero(self) -> None:
        # Titular real en Colo-Colo 2026 (1800 min) vs juvenil que jugó 2400 min a préstamo
        previos = [
            EstadisticaJugador(
                athlete_id="TIT-1",
                nombre="Fernando de Paul",
                equipo="Colo-Colo",
                season=2026,
                posicion=PosicionJugador.ARQUERO,
                apariciones=20,
                titularidades=20,
                minutos=1800.0,
                atajadas=60.0,
                goles_recibidos=18.0,
                enriquecido_core=True,
            ),
            EstadisticaJugador(
                athlete_id="LOAN-1",
                nombre="Arquero Prestamo",
                equipo="Deportes La Serena",
                season=2026,
                posicion=PosicionJugador.ARQUERO,
                apariciones=28,
                titularidades=28,
                minutos=2520.0,
                atajadas=40.0,
                goles_recibidos=45.0,
                enriquecido_core=True,
            ),
        ]
        actuales = [
            EstadisticaJugador(
                athlete_id="TIT-1",
                nombre="Fernando de Paul",
                equipo="Colo-Colo",
                season=2027,
                posicion=PosicionJugador.ARQUERO,
                minutos=0.0,
            ),
            EstadisticaJugador(
                athlete_id="LOAN-1",
                nombre="Arquero Prestamo",
                equipo="Colo-Colo",
                season=2027,
                posicion=PosicionJugador.ARQUERO,
                minutos=0.0,
            ),
        ]
        consolidados = consolidar_planteles_temporada(actuales, previos=previos)
        xi = seleccionar_xi_habitual_club(consolidados)
        arqueros_xi = [j for j in xi if j.posicion == PosicionJugador.ARQUERO]
        assert len(arqueros_xi) == 1
        assert arqueros_xi[0].athlete_id == "TIT-1"

        # Ningún perfil construido puede tener impacto de baja negativo (DELTA_JUGADOR_MIN = 0.0)
        planteles = construir_perfiles_planteles(consolidados)
        for perfil in planteles["Colo-Colo"]:
            assert perfil.impacto_baja_of >= 0.0
            assert perfil.impacto_baja_def >= 0.0

    def test_alineaciones_recientes_corrigen_posicion_y_priorizan_xi_vigente(self) -> None:
        jugadores = [
            EstadisticaJugador(
                athlete_id="RB-1",
                nombre="Fabián Hormazábal",
                equipo="Universidad de Chile",
                season=2026,
                posicion=PosicionJugador.DELANTERO,  # Etiqueta errónea en roster ESPN
                apariciones=25,
                titularidades=25,
                minutos=2200.0,
            ),
            EstadisticaJugador(
                athlete_id="GK-OLD",
                nombre="Arquero Anterior",
                equipo="Universidad de Chile",
                season=2026,
                posicion=PosicionJugador.ARQUERO,
                apariciones=15,
                titularidades=15,
                minutos=1350.0,
            ),
            EstadisticaJugador(
                athlete_id="GK-NEW",
                nombre="Arquero Vigente",
                equipo="Universidad de Chile",
                season=2026,
                posicion=PosicionJugador.ARQUERO,
                apariciones=10,
                titularidades=10,
                minutos=900.0,
            ),
        ]
        al = AlineacionPartido(
            event_id="EV-99",
            home_team="Universidad de Chile",
            away_team="Colo-Colo",
            titulares_home=("Fabián Hormazábal", "Arquero Vigente"),
            jugadores_home=(
                JugadorAlineacion(
                    nombre="Fabián Hormazábal",
                    athlete_id="RB-1",
                    posicion="RB",
                    titular=True,
                ),
                JugadorAlineacion(
                    nombre="Arquero Vigente",
                    athlete_id="GK-NEW",
                    posicion="G",
                    titular=True,
                ),
            ),
        )
        enriquecidos = aplicar_alineaciones_recientes(jugadores, [al])
        por_id = {j.athlete_id: j for j in enriquecidos}
        assert por_id["RB-1"].posicion == PosicionJugador.DEFENSA
        assert (por_id["GK-NEW"].peso_titularidad_reciente or 0.0) > 0.0
        xi = seleccionar_xi_habitual_club(enriquecidos)
        arqueros = [j for j in xi if j.posicion == PosicionJugador.ARQUERO]
        assert [a.athlete_id for a in arqueros] == ["GK-NEW"]

    def test_ascendido_activa_xi_tras_primera_fecha_con_minutos_parciales(self) -> None:
        # Tras Fecha 1, un titular reemplazado a los 65 min tiene <90 min pero 1 titularidad
        jugadores = [
            EstadisticaJugador(
                athlete_id="ASC-1",
                nombre="Titular Ascendido",
                equipo="Cobreloa",
                season=2027,
                posicion=PosicionJugador.MEDIOCAMPO,
                apariciones=1,
                titularidades=1,
                minutos=65.0,
            ),
            EstadisticaJugador(
                athlete_id="ASC-0",
                nombre="Sin Debut",
                equipo="Cobreloa",
                season=2027,
                posicion=PosicionJugador.MEDIOCAMPO,
                apariciones=0,
                titularidades=0,
                minutos=0.0,
            ),
        ]
        xi = seleccionar_xi_habitual_club(jugadores)
        assert [j.athlete_id for j in xi] == ["ASC-1"]


class TestIntegracionDeltaXIEnShadowYRunner:
    """Valida activación real de δ_XI en T-24h, T-45m (con IDs) y `features.runner`."""

    def test_t24h_y_t45m_producen_delta_xi_no_nulo_y_auditable(self, tmp_path: Path) -> None:
        jugadores = _plantel_sintetico_club("Colo-Colo", prefijo="CC") + _plantel_sintetico_club(
            "Universidad de Chile", prefijo="UCH"
        )
        planteles = construir_perfiles_planteles(jugadores)
        ruta_squads = guardar_planteles_xi_json(planteles, tmp_path / "planteles_xi.json")

        historico = _historico_sintetico_partidos()
        modelo = DixonColesModel(xi=0.0, l2_reg=1.0).fit(
            [p.a_partido_historico() for p in historico]
        )

        kickoff = datetime(2026, 6, 10, 21, 0, tzinfo=UTC)
        cutoff_24h = kickoff - timedelta(hours=20)
        cutoff_45m = kickoff - timedelta(minutes=45)

        ev_baja = NewsEvent(
            categoria=CategoriaEvento.BAJA_FISICA,
            equipo="Colo-Colo",
            jugador="CC Estrella Gol",
            p_ausencia=0.8,
            fuentes=["AlAireLibre", "Emol Deportes"],
            timestamp_utc=cutoff_24h - timedelta(hours=2),
            resumen="Baja confirmada del goleador titular.",
        )

        # 1. T-24h fraccionario en generar_y_congelar_snapshot
        res_24h = generar_y_congelar_snapshot(
            match_id="CL-2026-01",
            home_team="Colo-Colo",
            away_team="Universidad de Chile",
            horizonte=HorizonteSnapshot.T_24H,
            cutoff_ts=cutoff_24h,
            kickoff_ts=kickoff,
            modelo_base=modelo,
            eventos=[ev_baja],
            plantel_h=planteles["Colo-Colo"],
            plantel_a=planteles["Universidad de Chile"],
        )
        assert res_24h.snapshot.delta_xi_h_of < 0.0
        assert res_24h.tasas_ajustadas.lambda_h_adj < res_24h.snapshot.lambda_h_base
        # Evita doble conteo: evento absorbido en δ_XI no vuelve a contarse en S_news
        assert res_24h.snapshot.s_news_h == 0.0

        # 2. T-45m vía features.runner cargando planteles_xi.json + cruce exacto por athlete_id
        # En la planilla confirmada de Colo-Colo juegan 10 titulares (sin CC-F1) + 1 suplente
        titulares_cc = [p for p in planteles["Colo-Colo"] if p.es_titular_habitual]
        titulares_uch = [p for p in planteles["Universidad de Chile"] if p.es_titular_habitual]

        # Aunque el nombre en ESPN cambie ("Alias i"), el athlete_id cruza de forma exacta
        jug_home = [
            JugadorAlineacion(nombre=f"Alias {i}", athlete_id=p.athlete_id, titular=True)
            for i, p in enumerate(titulares_cc)
            if p.athlete_id != "CC-F1"
        ] + [JugadorAlineacion(nombre="CC Delantero 4", athlete_id="CC-F4", titular=True)]
        jug_away = [
            JugadorAlineacion(nombre=p.jugador, athlete_id=p.athlete_id, titular=True)
            for p in titulares_uch
        ]
        alineacion = AlineacionPartido(
            event_id="EV-501",
            home_team="Colo-Colo",
            away_team="Universidad de Chile",
            titulares_home=tuple(j.nombre for j in jug_home),
            titulares_away=tuple(j.nombre for j in jug_away),
            jugadores_home=tuple(jug_home),
            jugadores_away=tuple(jug_away),
        )
        fixture = PartidoProgramado(
            match_id="ESPN-CHI1-2026-EV-501",
            event_id="EV-501",
            season=2026,
            kickoff_ts=kickoff,
            home_team="Colo-Colo",
            away_team="Universidad de Chile",
        )
        connector = _FakeShadowConnector(historico, [fixture], {"EV-501": alineacion})
        store = TemporalFeatureStore(tmp_path / "snapshots")

        reporte = ejecutar_ciclo_shadow(
            connector=connector,
            store=store,
            ahora_utc=cutoff_45m,
            eventos=[ev_baja],
            squads_path=ruta_squads,
            predictions_path=tmp_path / "predicciones.jsonl",
            ventanas=VentanasShadow(),
            min_partidos_entrenamiento=10,
        )
        assert reporte.n_clubes_plantel_xi == 2
        assert reporte.congelados == 1
        item = reporte.resultados[0]
        assert item.estado == EstadoAccionSnapshot.CONGELADO
        assert item.prediccion is not None
        # Solo CC-F1 faltó y fue reemplazado en planilla por el suplente CC-F4
        estrella_cc = next(p for p in titulares_cc if p.athlete_id == "CC-F1")
        suplente_f4 = next(p for p in planteles["Colo-Colo"] if p.athlete_id == "CC-F4")
        assert math.isclose(
            item.prediccion.delta_xi_h_of,
            -(estrella_cc.valor_of - suplente_f4.valor_of),
            abs_tol=1e-4,
        )
        assert item.prediccion.delta_xi_a_of == 0.0
        assert item.prediccion.delta_xi_a_def == 0.0
