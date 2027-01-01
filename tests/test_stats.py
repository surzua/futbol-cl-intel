"""Pruebas unitarias para `ingesta.stats` (parser ESPN, caché local y persistencia CSV)."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from ingesta.stats import (
    ESPNChileConnector,
    RegistroPartido,
    cargar_partidos_csv,
    guardar_partidos_csv,
    parsear_alineacion_espn,
    parsear_eventos_espn,
    parsear_fixtures_espn,
)


def _payload_espn_ejemplo() -> dict[str, Any]:
    return {
        "events": [
            {
                "id": "1001",
                "date": "2025-02-15T21:00Z",
                "season": {"year": 2025},
                "competitions": [
                    {
                        "status": {"type": {"name": "STATUS_FULL_TIME"}},
                        "venue": {"fullName": "Estadio Monumental"},
                        "competitors": [
                            {
                                "homeAway": "home",
                                "team": {"displayName": "Colo Colo"},
                                "score": "2",
                            },
                            {
                                "homeAway": "away",
                                "team": {"displayName": "Universidad de Chile"},
                                "score": "1",
                            },
                        ],
                        "odds": [
                            {
                                "homeTeamOdds": {"moneyLine": -125},
                                "drawOdds": {"moneyLine": 250},
                                "awayTeamOdds": {"moneyLine": 300},
                            }
                        ],
                    }
                ],
            },
            {
                "id": "1002",
                "date": "2025-02-16T18:00Z",
                "season": {"year": 2025},
                "competitions": [
                    {
                        "status": {"type": {"name": "STATUS_SCHEDULED"}},
                        "competitors": [
                            {
                                "homeAway": "home",
                                "team": {"displayName": "Cobresal"},
                                "score": "0",
                            },
                            {
                                "homeAway": "away",
                                "team": {"displayName": "Everton CD"},
                                "score": "0",
                            },
                        ],
                    }
                ],
            },
            {
                "id": "1003",
                "date": "2024-11-10T20:00Z",
                "season": {"year": 2024},
                "competitions": [
                    {
                        "status": {"type": {"name": "STATUS_FULL_TIME"}},
                        "competitors": [
                            {
                                "homeAway": "home",
                                "team": {"displayName": "Unión Wanderers"},
                                "score": "1",
                            },
                            {
                                "homeAway": "away",
                                "team": {"displayName": "La Serena"},
                                "score": "1",
                            },
                        ],
                    }
                ],
            },
        ]
    }


class TestParserESPN:
    """Valida parseo, filtrado por estado/temporada, normalización de clubes y cuotas."""

    def test_parsea_finalizados_normaliza_clubes_y_convierte_odds(self) -> None:
        registros = parsear_eventos_espn(_payload_espn_ejemplo(), estricto_catalogo=True)
        assert len(registros) == 2

        # Orden cronológico estricto: 2024 antes que 2025
        r0, r1 = registros[0], registros[1]
        assert r0.season == 2024
        assert r0.home_team == "Santiago Wanderers"
        assert r0.away_team == "Deportes La Serena"
        assert r0.cuotas_1x2 is None

        assert r1.season == 2025
        assert r1.home_team == "Colo-Colo"
        assert r1.away_team == "Universidad de Chile"
        assert (r1.home_goals, r1.away_goals) == (2, 1)
        assert r1.estadio == "Estadio Monumental"
        assert r1.cuotas_1x2 is not None
        assert pytest.approx(r1.cuotas_1x2, rel=1e-6) == (1.8, 3.5, 4.0)

    def test_filtro_por_temporada_y_cache_local(self, tmp_path: Path) -> None:
        import json

        cache_file = tmp_path / "espn_chi1_2025.json"
        cache_file.write_text(json.dumps(_payload_espn_ejemplo()), encoding="utf-8")

        conector = ESPNChileConnector(cache_dir=tmp_path, estricto_catalogo=True)
        solo_2025 = conector.fetch_season_records(2025, usar_cache=True)
        assert len(solo_2025) == 1
        assert solo_2025[0].match_id == "ESPN-CHI1-2025-1001"

        dicts = conector.fetch_matches(2025)
        assert len(dicts) == 1
        assert dicts[0]["home_team"] == "Colo-Colo"


class TestPersistenciaCSV:
    """Valida ida y vuelta en CSV con xG y cuotas opcionales."""

    def test_guardar_y_cargar_csv_conserva_campos(self, tmp_path: Path) -> None:
        partidos = [
            RegistroPartido(
                match_id="CL-2025-01",
                season=2025,
                fecha_utc=datetime(2025, 3, 1, 21, 0, tzinfo=UTC),
                home_team="Colo-Colo",
                away_team="Cobresal",
                home_goals=2,
                away_goals=0,
                home_xg=1.92,
                away_xg=0.61,
                cuotas_1x2=(1.65, 3.70, 5.40),
                estadio="Estadio Monumental",
            ),
            RegistroPartido(
                match_id="CL-2025-02",
                season=2025,
                fecha_utc=datetime(2025, 3, 2, 19, 0, tzinfo=UTC),
                home_team="Universidad Católica",
                away_team="Audax Italiano",
                home_goals=1,
                away_goals=1,
            ),
        ]

        ruta = guardar_partidos_csv(partidos, tmp_path / "partidos.csv")
        cargados = cargar_partidos_csv(ruta, estricto_catalogo=True)

        assert len(cargados) == 2
        assert cargados[0] == partidos[0]
        assert cargados[1] == partidos[1]

        # Conversión limpia a PartidoHistorico
        ph = cargados[0].a_partido_historico()
        assert ph.home_team == "Colo-Colo"
        assert ph.home_xg == 1.92


def _payload_summary_espn(*, incluir_titulares: bool = True) -> dict[str, Any]:
    def _armar_roster(prefijo: str) -> list[dict[str, Any]]:
        if not incluir_titulares:
            return []
        titulares = [
            {
                "starter": True,
                "jersey": str(i),
                "position": {"abbreviation": "GK" if i == 1 else "MF"},
                "athlete": {"id": f"{prefijo}-{i}", "displayName": f"{prefijo} Titular {i}"},
            }
            for i in range(1, 12)
        ]
        suplentes = [
            {
                "starter": False,
                "jersey": str(11 + i),
                "position": {"abbreviation": "FW"},
                "athlete": {"id": f"{prefijo}-S{i}", "displayName": f"{prefijo} Suplente {i}"},
            }
            for i in range(1, 8)
        ]
        return titulares + suplentes

    return {
        "rosters": [
            {
                "homeAway": "home",
                "formation": "4-3-3",
                "team": {"displayName": "Colo Colo"},
                "roster": _armar_roster("CC"),
            },
            {
                "homeAway": "away",
                "formation": "4-4-2",
                "team": {"displayName": "La U"},
                "roster": _armar_roster("UCH"),
            },
        ]
    }


class TestParserFixturesYLineupsESPN:
    """Valida parseo de próximos fixtures programados y alineaciones ESPN `summary`."""

    def test_parsea_fixtures_programados_y_excluye_finalizados_y_pospuestos(self) -> None:
        payload = _payload_espn_ejemplo()
        payload["events"].append(
            {
                "id": "1004",
                "date": "2025-02-17T22:00Z",
                "season": {"year": 2025},
                "competitions": [
                    {
                        "status": {"type": {"name": "STATUS_POSTPONED", "state": "pre"}},
                        "competitors": [
                            {"homeAway": "home", "team": {"displayName": "Palestino"}},
                            {"homeAway": "away", "team": {"displayName": "Audax Italiano"}},
                        ],
                    }
                ],
            }
        )

        fixtures = parsear_fixtures_espn(payload, estricto_catalogo=True)
        assert len(fixtures) == 1
        fx = fixtures[0]
        assert fx.match_id == "ESPN-CHI1-2025-1002"
        assert fx.event_id == "1002"
        assert fx.home_team == "Cobresal"
        assert fx.away_team == "Everton"
        assert fx.kickoff_ts == datetime(2025, 2, 16, 18, 0, tzinfo=UTC)

        con_pospuestos = parsear_fixtures_espn(
            payload,
            incluir_pospuestos=True,
            estricto_catalogo=True,
        )
        assert len(con_pospuestos) == 2

    def test_parsea_alineacion_confirmada_y_no_publicada(self) -> None:
        confirmada = parsear_alineacion_espn(
            _payload_summary_espn(incluir_titulares=True),
            event_id="9999",
            estricto_catalogo=True,
        )
        assert confirmada.event_id == "9999"
        assert confirmada.home_team == "Colo-Colo"
        assert confirmada.away_team == "Universidad de Chile"
        assert confirmada.formacion_home == "4-3-3"
        assert confirmada.formacion_away == "4-4-2"
        assert confirmada.confirmada is True
        assert len(confirmada.titulares_home) == 11
        assert len(confirmada.suplentes_home) == 7
        assert len(confirmada.jugadores_home) == 18
        assert len(confirmada.ids_titulares_home) == 11
        assert confirmada.jugadores_home[0].athlete_id == "CC-1"
        assert confirmada.jugadores_home[0].posicion == "GK"
        assert confirmada.jugadores_home[0].dorsal == "1"
        assert confirmada.jugadores_home[0].titular is True
        assert confirmada.planilla_home_o_none == confirmada.titulares_home
        assert confirmada.planilla_away_o_none == confirmada.titulares_away

        vacia = parsear_alineacion_espn(
            _payload_summary_espn(incluir_titulares=False),
            event_id="9999",
            estricto_catalogo=True,
        )
        assert vacia.confirmada is False
        assert vacia.home_confirmada is False
        assert vacia.planilla_home_o_none is None
        assert vacia.planilla_away_o_none is None

    def test_connector_fetch_upcoming_y_lineup_desde_cache(self, tmp_path: Path) -> None:
        import json

        (tmp_path / "espn_chi1_2025.json").write_text(
            json.dumps(_payload_espn_ejemplo()),
            encoding="utf-8",
        )
        (tmp_path / "espn_chi1_summary_1002.json").write_text(
            json.dumps(_payload_summary_espn(incluir_titulares=True)),
            encoding="utf-8",
        )

        conector = ESPNChileConnector(cache_dir=tmp_path, estricto_catalogo=True)
        futuros = conector.fetch_upcoming_fixtures(
            seasons=[2025],
            usar_cache=True,
            ahora_utc=datetime(2025, 2, 16, 12, 0, tzinfo=UTC),
        )
        assert len(futuros) == 1
        assert futuros[0].match_id == "ESPN-CHI1-2025-1002"

        # Si el corte es posterior al kickoff, solo_futuros=True lo excluye
        pasados = conector.fetch_upcoming_fixtures(
            seasons=[2025],
            usar_cache=True,
            ahora_utc=datetime(2025, 2, 16, 18, 5, tzinfo=UTC),
        )
        assert pasados == []

        alineacion = conector.fetch_lineup("1002", usar_cache=True)
        assert alineacion.confirmada is True
        assert alineacion.home_team == "Colo-Colo"

    def test_refrescar_cache_incompleto_reemplaza_payload_con_partidos_pendientes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import json

        # Caché incompleto (tiene un partido STATUS_SCHEDULED)
        cache_file = tmp_path / "espn_chi1_2025.json"
        cache_file.write_text(json.dumps(_payload_espn_ejemplo()), encoding="utf-8")

        payload_completo = {
            "events": [
                {
                    "id": "1001",
                    "date": "2025-02-15T21:00Z",
                    "season": {"year": 2025},
                    "competitions": [
                        {
                            "status": {"type": {"name": "STATUS_FULL_TIME", "completed": True}},
                            "competitors": [
                                {
                                    "homeAway": "home",
                                    "team": {"displayName": "Colo Colo"},
                                    "score": "2",
                                },
                                {
                                    "homeAway": "away",
                                    "team": {"displayName": "Universidad de Chile"},
                                    "score": "1",
                                },
                            ],
                        }
                    ],
                },
                {
                    "id": "1002",
                    "date": "2025-02-16T18:00Z",
                    "season": {"year": 2025},
                    "competitions": [
                        {
                            "status": {"type": {"name": "STATUS_FULL_TIME", "completed": True}},
                            "competitors": [
                                {
                                    "homeAway": "home",
                                    "team": {"displayName": "Cobresal"},
                                    "score": "3",
                                },
                                {
                                    "homeAway": "away",
                                    "team": {"displayName": "Everton CD"},
                                    "score": "0",
                                },
                            ],
                        }
                    ],
                },
            ]
        }

        llamadas = 0

        def _fake_descargar(self: ESPNChileConnector, url: str) -> dict[str, Any]:
            nonlocal llamadas
            llamadas += 1
            return payload_completo

        monkeypatch.setattr(ESPNChileConnector, "_descargar_json", _fake_descargar)

        conector = ESPNChileConnector(
            cache_dir=tmp_path,
            estricto_catalogo=True,
            refrescar_cache_incompleto=True,
        )
        # Primera lectura detecta partido pendiente en caché y refresca
        regs1 = conector.fetch_season_records(2025, usar_cache=True)
        assert llamadas == 1
        assert len(regs1) == 2

        # Segunda lectura ya encuentra todos finalizados y reutiliza caché (0 descargas)
        regs2 = conector.fetch_season_records(2025, usar_cache=True)
        assert llamadas == 1
        assert len(regs2) == 2
