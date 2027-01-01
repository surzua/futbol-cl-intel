"""Pruebas unitarias para ingesta de estadísticas individuales (`ingesta.jugadores`)."""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from ingesta.jugadores import (
    ESPNPlayerStatsConnector,
    EstadisticaJugador,
    PosicionJugador,
    cargar_estadisticas_jugadores_csv,
    cargar_estadisticas_jugadores_jsonl,
    consolidar_planteles_temporada,
    enriquecer_estadistica_con_core,
    guardar_estadisticas_jugadores_jsonl,
    normalizar_nombre_jugador,
    normalizar_posicion,
    parsear_roster_espn_jugadores,
)
from ingesta.stats import ESPNChileConnector
from noticias.deduplicador import jugadores_coinciden


def _payload_roster_espn() -> dict[str, Any]:
    return {
        "team": {"id": "2688", "displayName": "Colo Colo"},
        "athletes": [
            {
                "id": "101",
                "fullName": "Brayan Cortés",
                "jersey": "1",
                "position": {"abbreviation": "G"},
                "statistics": {
                    "splits": {
                        "categories": [
                            {
                                "name": "general",
                                "stats": [
                                    {"name": "appearances", "value": 24.0},
                                    {"name": "subIns", "value": 0.0},
                                ],
                            },
                            {
                                "name": "goalKeeping",
                                "stats": [
                                    {"name": "saves", "value": 72.0},
                                    {"name": "goalsConceded", "value": 20.0},
                                ],
                            },
                        ]
                    }
                },
            },
            {
                "id": "202",
                "fullName": "Javier Correa",
                "jersey": "9",
                "position": {"abbreviation": "F"},
                "statistics": {
                    "splits": {
                        "categories": [
                            {
                                "name": "general",
                                "stats": [
                                    {"name": "appearances", "value": 22.0},
                                    {"name": "subIns", "value": 2.0},
                                    {"name": "yellowCards", "value": 4.0},
                                ],
                            },
                            {
                                "name": "offensive",
                                "stats": [
                                    {"name": "totalGoals", "value": 14.0},
                                    {"name": "goalAssists", "value": 4.0},
                                    {"name": "totalShots", "value": 68.0},
                                    {"name": "shotsOnTarget", "value": 31.0},
                                ],
                            },
                        ]
                    }
                },
            },
            {
                "id": "303",
                "fullName": "Juvenil Sin Minutos",
                "jersey": "35",
                "position": {"displayName": "Midfielder"},
                "statistics": {},
            },
        ],
    }


def _payload_core_correa() -> dict[str, Any]:
    return {
        "splits": {
            "categories": [
                {
                    "name": "general",
                    "stats": [
                        {"name": "appearances", "value": 22.0},
                        {"name": "starts", "value": 20.0},
                        {"name": "subIns", "value": 2.0},
                        {"name": "minutes", "value": 1800.0},
                    ],
                },
                {
                    "name": "offensive",
                    "stats": [
                        {"name": "totalGoals", "value": 14.0},
                        {"name": "goalAssists", "value": 4.0},
                        {"name": "totalShots", "value": 68.0},
                        {"name": "shotsOnTarget", "value": 31.0},
                        {"name": "shotAssists", "value": 26.0},
                        {"name": "bigChanceCreated", "value": 7.0},
                    ],
                },
                {
                    "name": "defensive",
                    "stats": [
                        {"name": "effectiveTackles", "value": 12.0},
                        {"name": "interceptions", "value": 8.0},
                        {"name": "effectiveClearance", "value": 6.0},
                        {"name": "blockedShots", "value": 4.0},
                        {"name": "recoveries", "value": 45.0},
                    ],
                },
            ]
        }
    }


class TestNormalizacionNombresYPosiciones:
    """Valida normalización robusta de nombres de jugadores y posiciones."""

    def test_normalizacion_y_matching_nombres_compuestos_chilenos(self) -> None:
        assert normalizar_nombre_jugador("Arturo Erasmo Vidal Pardo") == "arturo erasmo vidal pardo"
        assert normalizar_nombre_jugador("Charles Aránguiz") == "charles aranguiz"

        assert jugadores_coinciden("Arturo Erasmo Vidal Pardo", "Arturo Vidal") is True
        assert jugadores_coinciden("A. Vidal", "Arturo Erasmo Vidal Pardo") is True
        assert jugadores_coinciden("Fernando de Paul", "F. de Paul") is True
        assert jugadores_coinciden("Carlos Alonso Palacios Núñez", "Carlos Palacios") is True
        # Evitar falsos positivos entre mismo primer nombre y distinto apellido
        assert jugadores_coinciden("Arturo Vidal", "Arturo Sanhueza") is False
        assert jugadores_coinciden("Lucas Assadi", "Lucas Cepeda") is False

    def test_normalizar_posicion(self) -> None:
        assert normalizar_posicion("GK") == PosicionJugador.ARQUERO
        assert normalizar_posicion("Arquero") == PosicionJugador.ARQUERO
        assert normalizar_posicion("CB") == PosicionJugador.DEFENSA
        assert normalizar_posicion("CD-L") == PosicionJugador.DEFENSA
        assert normalizar_posicion("CD-R") == PosicionJugador.DEFENSA
        assert normalizar_posicion("SW") == PosicionJugador.DEFENSA
        assert normalizar_posicion("Midfielder") == PosicionJugador.MEDIOCAMPO
        assert normalizar_posicion("AM-L") == PosicionJugador.MEDIOCAMPO
        assert normalizar_posicion("DM") == PosicionJugador.MEDIOCAMPO
        assert normalizar_posicion("ST") == PosicionJugador.DELANTERO
        assert normalizar_posicion("CF-L") == PosicionJugador.DELANTERO
        assert normalizar_posicion("RF") == PosicionJugador.DELANTERO
        assert normalizar_posicion(None) == PosicionJugador.MEDIOCAMPO


class TestParseoYEnriquecimientoESPN:
    """Valida parseo de roster ESPN, enriquecimiento Core y persistencia JSONL/CSV."""

    def test_parsea_roster_y_enriquece_con_core(self) -> None:
        jugadores = parsear_roster_espn_jugadores(
            _payload_roster_espn(),
            season=2026,
            estricto_catalogo=True,
        )
        assert len(jugadores) == 3
        por_id = {j.athlete_id: j for j in jugadores}

        cortes = por_id["101"]
        assert cortes.equipo == "Colo-Colo"
        assert cortes.posicion == PosicionJugador.ARQUERO
        assert cortes.titularidades == 24
        assert cortes.minutos_estimados is True
        assert math.isclose(cortes.minutos, 24 * 80.0, abs_tol=1e-6)

        correa = por_id["202"]
        assert correa.goles == 14.0
        assert correa.tiros_al_arco == 31.0

        correa_core = enriquecer_estadistica_con_core(correa, _payload_core_correa())
        assert correa_core.enriquecido_core is True
        assert correa_core.minutos_estimados is False
        assert correa_core.minutos == 1800.0
        assert correa_core.pases_clave == 26.0
        assert math.isclose(correa_core.goles_por_90, 0.70, abs_tol=1e-6)
        assert math.isclose(correa_core.asistencias_por_90, 0.20, abs_tol=1e-6)
        dic = correa_core.a_dict_por_90()
        assert dic["goles_por_90"] == 0.7

    def test_consolidacion_traspasos_pretemporada_y_ascendidos(self) -> None:
        previos_2026 = [
            EstadisticaJugador(
                athlete_id="500",
                nombre="Lucas Cepeda",
                equipo="Colo-Colo",
                season=2026,
                posicion=PosicionJugador.DELANTERO,
                apariciones=28,
                titularidades=25,
                minutos=2200.0,
                goles=11.0,
                asistencias=6.0,
            ),
            EstadisticaJugador(
                athlete_id="600",
                nombre="Refuerzo Traspasado",
                equipo="Audax Italiano",
                season=2026,
                posicion=PosicionJugador.MEDIOCAMPO,
                apariciones=25,
                titularidades=22,
                minutos=1900.0,
                goles=5.0,
                asistencias=7.0,
            ),
        ]
        # Temporada 2027 pretemporada: 0 minutos aún; Refuerzo fichó por Cobreloa (ascendido)
        actuales_2027 = [
            EstadisticaJugador(
                athlete_id="500",
                nombre="Lucas Cepeda",
                equipo="Colo-Colo",
                season=2027,
                posicion=PosicionJugador.DELANTERO,
                minutos=0.0,
            ),
            EstadisticaJugador(
                athlete_id="600",
                nombre="Refuerzo Traspasado",
                equipo="Cobreloa",
                season=2027,
                posicion=PosicionJugador.MEDIOCAMPO,
                minutos=0.0,
            ),
            EstadisticaJugador(
                athlete_id="700",
                nombre="Canterano Primera B",
                equipo="Cobreloa",
                season=2027,
                posicion=PosicionJugador.DEFENSA,
                minutos=0.0,
            ),
        ]

        consolidados = consolidar_planteles_temporada(
            actuales_2027,
            previos=previos_2026,
            peso_temporada_previa=0.50,
            minutos_transicion=900.0,
        )
        por_id = {j.athlete_id: j for j in consolidados}

        # En pretemporada (0 min), hereda 50% de minutos y producción manteniendo tasas por 90
        assert por_id["500"].equipo == "Colo-Colo"
        assert math.isclose(por_id["500"].minutos, 1100.0, abs_tol=1e-6)
        assert math.isclose(por_id["500"].goles_por_90, 11.0 * 90.0 / 2200.0, abs_tol=1e-6)

        # Traspaso a recién ascendido conserva club nuevo (Cobreloa) + historial 2026 vía athlete_id
        assert por_id["600"].equipo == "Cobreloa"
        assert math.isclose(por_id["600"].minutos, 950.0, abs_tol=1e-6)

        # Jugador sin historial en Primera queda en 0 min (recibirá prior posicional en XI)
        assert por_id["700"].equipo == "Cobreloa"
        assert por_id["700"].minutos == 0.0

        # Al superar minutos_transicion (900 min) en temporada actual, el prior decae a 0
        en_curso = [
            actuales_2027[0].model_copy(update={"minutos": 1000.0, "goles": 8.0, "apariciones": 12})
        ]
        sin_prior = consolidar_planteles_temporada(
            en_curso,
            previos=previos_2026,
            peso_temporada_previa=0.50,
            minutos_transicion=900.0,
        )
        assert sin_prior[0].minutos == 1000.0
        assert sin_prior[0].goles == 8.0

    def test_connector_cache_y_espn_chile_fetch_player_stats(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        llamadas: list[str] = []

        def _fake_descargar(self: ESPNPlayerStatsConnector, url: str) -> dict[str, Any]:
            llamadas.append(url)
            if "/seasons/2026/teams" in url:
                return {"items": [{"$ref": "https://sports.core.api.espn.com/.../teams/2688"}]}
            if "/teams/2688/roster" in url:
                return _payload_roster_espn()
            if "/athletes/202/statistics/0" in url:
                return _payload_core_correa()
            raise RuntimeError("No stats")

        monkeypatch.setattr(ESPNPlayerStatsConnector, "_descargar_json", _fake_descargar)

        conector = ESPNChileConnector(cache_dir=tmp_path, estricto_catalogo=True)
        stats_dicts = conector.fetch_player_stats(2026, usar_cache=True, enriquecer_core=True)
        assert len(stats_dicts) == 3
        correa = next(d for d in stats_dicts if d["athlete_id"] == "202")
        assert correa["enriquecido_core"] is True
        assert correa["minutos"] == 1800.0
        assert correa["goles_por_90"] == 0.7

        # Segunda llamada lee desde caché sin realizar nuevas descargas HTTP
        n_llamadas_inicial = len(llamadas)
        stats_cached = conector.fetch_player_stats(2026, usar_cache=True, enriquecer_core=True)
        assert len(stats_cached) == 3
        assert len(llamadas) == n_llamadas_inicial

        # Validar persistencia JSONL y CSV
        registros = conector.fetch_season_player_stats(2026, usar_cache=True)
        ruta_jsonl = guardar_estadisticas_jugadores_jsonl(registros, tmp_path / "jugadores.jsonl")
        recargados = cargar_estadisticas_jugadores_jsonl(ruta_jsonl)
        assert recargados == registros

        ruta_csv = tmp_path / "jugadores.csv"
        ruta_csv.write_text(
            "athlete_id,nombre,equipo,season,posicion,minutos,goles,asistencias\n"
            "999,Esteban Pavez,Colo Colo,2026,M,1800,2,4\n",
            encoding="utf-8",
        )
        desde_csv = cargar_estadisticas_jugadores_csv(ruta_csv)
        assert len(desde_csv) == 1
        assert desde_csv[0].equipo == "Colo-Colo"
        assert desde_csv[0].posicion == PosicionJugador.MEDIOCAMPO
        primera_linea = ruta_jsonl.read_text(encoding="utf-8").splitlines()[0]
        assert json.loads(primera_linea)["equipo"] == "Colo-Colo"
