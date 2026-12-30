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
    parsear_eventos_espn,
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
