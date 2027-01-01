"""Pruebas unitarias e integración para conectores y persistencia de cuotas 1X2 (`ingesta.odds`)."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from evaluacion.metricas import MetodoDevig
from features.schemas import HorizonteSnapshot
from ingesta.odds import (
    CuotaBookmaker1X2,
    CuotaPartido1X2,
    ESPNOddsConnector,
    EstrategiaConsenso,
    FallbackOddsConnector,
    TheOddsAPIConnector,
    agregar_cuotas_consenso,
    american_a_decimal,
    anexar_cuota_jsonl,
    backfill_cuotas_espn,
    cargar_cuotas_jsonl,
    deduplicar_bookmakers_por_familia,
    emparejar_cuotas_con_fixtures,
    enriquecer_partidos_con_cuotas,
    extraer_event_id_desde_match_id,
    familia_bookmaker,
    parsear_cuotas_espn,
    parsear_eventos_the_odds_api,
    seleccionar_cuota_cierre,
)
from ingesta.stats import PartidoProgramado, RegistroPartido


class TestConversionYConsenso:
    """Valida conversión de cuotas americanas, consenso y contratos Pydantic."""

    def test_american_a_decimal_cubre_positivos_negativos_y_even(self) -> None:
        assert american_a_decimal("+150") == pytest.approx(2.5)
        assert american_a_decimal(-200) == pytest.approx(1.5)
        assert american_a_decimal("EVEN") == pytest.approx(2.0)
        assert american_a_decimal(100) == pytest.approx(2.0)

        with pytest.raises(ValueError, match="Moneyline americano inválido"):
            american_a_decimal(0)

    def test_agregar_cuotas_consenso_mediana_y_pinnacle(self) -> None:
        bms = [
            CuotaBookmaker1X2(
                bookmaker_key="bet365",
                bookmaker_name="Bet365",
                odds_h=1.90,
                odds_d=3.40,
                odds_a=4.20,
            ),
            CuotaBookmaker1X2(
                bookmaker_key="pinnacle",
                bookmaker_name="Pinnacle",
                odds_h=1.98,
                odds_d=3.55,
                odds_a=4.10,
            ),
            CuotaBookmaker1X2(
                bookmaker_key="unibet",
                bookmaker_name="Unibet",
                odds_h=1.92,
                odds_d=3.35,
                odds_a=4.00,
            ),
        ]
        assert agregar_cuotas_consenso(bms, estrategia=EstrategiaConsenso.MEDIANA) == (
            1.92,
            3.4,
            4.1,
        )
        assert agregar_cuotas_consenso(bms, estrategia=EstrategiaConsenso.PINNACLE_O_MEDIANA) == (
            1.98,
            3.55,
            4.1,
        )
        assert agregar_cuotas_consenso(bms, estrategia=EstrategiaConsenso.MENOR_VIG) == (
            1.98,
            3.55,
            4.1,
        )

    def test_deduplicacion_familias_evita_triple_voto_de_clones_estatales(self) -> None:
        assert familia_bookmaker("caesars_sportsbook_nj") == "caesars"
        assert familia_bookmaker("caesars_sportsbook_colorado") == "caesars"
        assert familia_bookmaker("draftkings_old") == "draftkings"
        assert familia_bookmaker("draftkings") == "draftkings"

        clones = [
            CuotaBookmaker1X2(
                bookmaker_key="caesars_sportsbook_nj",
                bookmaker_name="Caesars Sportsbook (NJ)",
                odds_h=1.75,
                odds_d=3.10,
                odds_a=4.00,
            ),
            CuotaBookmaker1X2(
                bookmaker_key="caesars_sportsbook_colorado",
                bookmaker_name="Caesars Sportsbook (Colorado)",
                odds_h=1.75,
                odds_d=3.10,
                odds_a=4.00,
            ),
            CuotaBookmaker1X2(
                bookmaker_key="caesars_sportsbook_tennessee",
                bookmaker_name="Caesars Sportsbook (Tennessee)",
                odds_h=1.75,
                odds_d=3.10,
                odds_a=4.00,
            ),
            CuotaBookmaker1X2(
                bookmaker_key="bet365",
                bookmaker_name="Bet365",
                odds_h=2.05,
                odds_d=3.40,
                odds_a=3.80,
            ),
            CuotaBookmaker1X2(
                bookmaker_key="unibet",
                bookmaker_name="Unibet",
                odds_h=2.05,
                odds_d=3.40,
                odds_a=3.80,
            ),
        ]
        dedup = deduplicar_bookmakers_por_familia(clones)
        assert len(dedup) == 3
        # Sin triple voto de Caesars, la mediana queda en Bet365/Unibet (2.05), no 1.75
        consenso = agregar_cuotas_consenso(clones, estrategia=EstrategiaConsenso.MEDIANA)
        assert consenso == (2.05, 3.4, 3.8)


class TestParseoProveedores:
    """Valida el parseo limpio de ESPN (Core / Summary) y The Odds API."""

    def test_parsear_cuotas_espn_filtra_live_odds_y_prefiere_cierre(self) -> None:
        kickoff = datetime(2026, 5, 10, 20, 0, tzinfo=UTC)
        captured = kickoff - timedelta(minutes=45)
        payload = {
            "items": [
                {
                    "provider": {"name": "DraftKings"},
                    "moneyline": {
                        "home": {"close": {"odds": "-200"}, "open": {"odds": "-250"}},
                        "draw": {"close": {"odds": "+300"}, "open": {"odds": "+350"}},
                        "away": {"close": {"odds": "+500"}, "open": {"odds": "+600"}},
                    },
                    "homeTeamOdds": {"moneyLine": -200},
                    "drawOdds": {"moneyLine": 300},
                    "awayTeamOdds": {"moneyLine": 500},
                },
                {
                    "provider": {"name": "ESPN BET - Live Odds"},
                    "homeTeamOdds": {"moneyLine": -900},
                    "drawOdds": {"moneyLine": 800},
                    "awayTeamOdds": {"moneyLine": 1500},
                },
                {
                    "provider": {"name": "Bet365"},
                    "homeTeamOdds": {"moneyLine": -180},
                    "drawOdds": {"moneyLine": 310},
                    "awayTeamOdds": {"moneyLine": 480},
                },
                {
                    # Registro incompleto (Bet 365 sin moneyLine) debe ignorarse
                    "provider": {"name": "Bet 365"},
                    "homeTeamOdds": {},
                    "drawOdds": {"value": 1.083},
                    "awayTeamOdds": {},
                },
            ]
        }

        cuota = parsear_cuotas_espn(
            payload,
            match_id="ESPN-CHI1-2026-401850409",
            event_id="401850409",
            home_team="Colo Colo",
            away_team="U. Catolica",
            kickoff_ts=kickoff,
            captured_at_utc=captured,
            horizonte=HorizonteSnapshot.T_45M,
        )
        assert cuota is not None
        assert cuota.home_team == "Colo-Colo"
        assert cuota.away_team == "Universidad Católica"
        assert cuota.n_bookmakers == 2
        assert {bm.bookmaker_name for bm in cuota.bookmakers} == {"DraftKings", "Bet365"}
        assert cuota.es_pre_partido is True
        assert 0.0 < cuota.margen_vig < 0.15
        p_pow = cuota.probs_devig(MetodoDevig.POTENCIA)
        assert sum(p_pow) == pytest.approx(1.0)
        assert p_pow[0] > p_pow[1] > p_pow[2]

    def test_parsear_the_odds_api_y_emparejar_fixtures(self) -> None:
        kickoff = datetime(2026, 6, 14, 21, 30, tzinfo=UTC)
        captured = kickoff - timedelta(hours=20)
        payload = [
            {
                "id": "odds-api-evt-1",
                "sport_key": "soccer_chile_campeonato",
                "commence_time": "2026-06-14T21:30:00Z",
                "home_team": "Union Espanola",
                "away_team": "U. de Chile",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "title": "Pinnacle",
                        "last_update": "2026-06-14T01:20:00Z",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Union Espanola", "price": 3.25},
                                    {"name": "Draw", "price": 3.40},
                                    {"name": "U. de Chile", "price": 2.25},
                                ],
                            }
                        ],
                    },
                    {
                        "key": "betfair",
                        "title": "Betfair",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Unión Española", "price": 3.10},
                                    {"name": "Draw", "price": 3.30},
                                    {"name": "Universidad de Chile", "price": 2.20},
                                ],
                            }
                        ],
                    },
                ],
            }
        ]

        cuotas = parsear_eventos_the_odds_api(
            payload,
            captured_at_utc=captured,
            estrategia=EstrategiaConsenso.PINNACLE_O_MEDIANA,
        )
        assert len(cuotas) == 1
        assert cuotas[0].home_team == "Unión Española"
        assert cuotas[0].away_team == "Universidad de Chile"
        assert cuotas[0].cuotas_consenso_1x2 == (3.25, 3.4, 2.25)
        assert cuotas[0].n_bookmakers == 2

        fx = PartidoProgramado(
            match_id="ESPN-CHI1-2026-9901",
            event_id="9901",
            season=2026,
            kickoff_ts=kickoff + timedelta(minutes=30),
            home_team="Unión Española",
            away_team="Universidad de Chile",
        )
        emparejadas = emparejar_cuotas_con_fixtures(cuotas, [fx])
        assert fx.match_id in emparejadas
        assert emparejadas[fx.match_id].match_id == fx.match_id
        assert emparejadas[fx.match_id].event_id == "9901"


class TestFallbackPersistenciaYEnriquecimiento:
    """Valida fallback de conectores, anti-leakage en cuota de cierre y backfill incremental."""

    def test_fallback_odds_connector_degrada_ante_error_del_primario(self) -> None:
        kickoff = datetime(2026, 7, 5, 19, 0, tzinfo=UTC)
        fx = PartidoProgramado(
            match_id="ESPN-CHI1-2026-5001",
            event_id="5001",
            season=2026,
            kickoff_ts=kickoff,
            home_team="Colo-Colo",
            away_team="Cobresal",
        )

        class _ConectorRoto:
            def fetch_odds_for_fixtures(
                self,
                fixtures: Sequence[PartidoProgramado],
                *,
                ahora_utc: datetime | None = None,
            ) -> dict[str, CuotaPartido1X2]:
                raise RuntimeError("HTTP 429 Too Many Requests")

        class _ConectorRespaldo:
            def fetch_odds_for_fixtures(
                self,
                fixtures: Sequence[PartidoProgramado],
                *,
                ahora_utc: datetime | None = None,
            ) -> dict[str, CuotaPartido1X2]:
                ref = (ahora_utc or datetime.now(UTC)).astimezone(UTC)
                return {
                    f.match_id: CuotaPartido1X2(
                        match_id=f.match_id,
                        event_id=f.event_id,
                        home_team=f.home_team,
                        away_team=f.away_team,
                        kickoff_ts=f.kickoff_ts,
                        captured_at_utc=ref,
                        fuente="espn_core",
                        cuotas_consenso_1x2=(1.85, 3.50, 4.40),
                        n_bookmakers=2,
                    )
                    for f in fixtures
                }

        fallback = FallbackOddsConnector([_ConectorRoto(), _ConectorRespaldo()])
        res = fallback.fetch_odds_for_fixtures([fx], ahora_utc=kickoff - timedelta(hours=1))
        assert fx.match_id in res
        assert res[fx.match_id].fuente == "espn_core"
        assert res[fx.match_id].cuotas_consenso_1x2 == (1.85, 3.5, 4.4)

    def test_seleccionar_cuota_cierre_prioriza_t45m_y_bloquea_post_kickoff(
        self,
        tmp_path: Path,
    ) -> None:
        kickoff = datetime(2026, 8, 2, 20, 0, tzinfo=UTC)
        c_24h = CuotaPartido1X2(
            match_id="ESPN-CHI1-2026-7001",
            event_id="7001",
            home_team="Colo-Colo",
            away_team="Palestino",
            kickoff_ts=kickoff,
            captured_at_utc=kickoff - timedelta(hours=20),
            horizonte=HorizonteSnapshot.T_24H,
            fuente="the_odds_api",
            cuotas_consenso_1x2=(1.75, 3.60, 4.80),
            n_bookmakers=5,
        )
        c_45m = CuotaPartido1X2(
            match_id="ESPN-CHI1-2026-7001",
            event_id="7001",
            home_team="Colo-Colo",
            away_team="Palestino",
            kickoff_ts=kickoff,
            captured_at_utc=kickoff - timedelta(minutes=40),
            horizonte=HorizonteSnapshot.T_45M,
            fuente="the_odds_api",
            cuotas_consenso_1x2=(1.68, 3.70, 5.20),
            n_bookmakers=6,
        )
        c_post = CuotaPartido1X2(
            match_id="ESPN-CHI1-2026-7001",
            event_id="7001",
            home_team="Colo-Colo",
            away_team="Palestino",
            kickoff_ts=kickoff,
            captured_at_utc=kickoff + timedelta(minutes=10),
            horizonte=HorizonteSnapshot.T_45M,
            fuente="the_odds_api",
            cuotas_consenso_1x2=(1.20, 6.00, 14.0),
            n_bookmakers=6,
        )

        ruta = tmp_path / "cuotas_shadow.jsonl"
        for c in (c_24h, c_post, c_45m):
            anexar_cuota_jsonl(ruta, c)
        cargadas = cargar_cuotas_jsonl(ruta)
        assert len(cargadas) == 3

        cierre = seleccionar_cuota_cierre(cargadas, strict_pre_kickoff=True)
        assert cierre["ESPN-CHI1-2026-7001"].cuotas_consenso_1x2 == (1.68, 3.7, 5.2)
        assert cierre["ESPN-CHI1-2026-7001"].horizonte == HorizonteSnapshot.T_45M

        partido = RegistroPartido(
            match_id="ESPN-CHI1-2026-7001",
            season=2026,
            fecha_utc=kickoff,
            home_team="Colo-Colo",
            away_team="Palestino",
            home_goals=2,
            away_goals=1,
        )
        enriquecidos = enriquecer_partidos_con_cuotas([partido], cargadas)
        assert enriquecidos[0].cuotas_1x2 == (1.68, 3.7, 5.2)

    def test_backfill_cuotas_espn_es_incremental(self, tmp_path: Path) -> None:
        kickoff = datetime(2025, 3, 15, 20, 0, tzinfo=UTC)
        partidos = [
            RegistroPartido(
                match_id="ESPN-CHI1-2025-731064",
                season=2025,
                fecha_utc=kickoff,
                home_team="Colo-Colo",
                away_team="Cobresal",
                home_goals=2,
                away_goals=0,
            ),
            RegistroPartido(
                match_id="ESPN-CHI1-2025-731065",
                season=2025,
                fecha_utc=kickoff + timedelta(days=1),
                home_team="Universidad de Chile",
                away_team="Everton",
                home_goals=1,
                away_goals=1,
            ),
        ]

        class _FakeESPN(ESPNOddsConnector):
            def __init__(self) -> None:
                super().__init__()
                self.consultados: list[str] = []

            def _descargar_core_odds(self, event_id: str) -> dict[str, Any]:
                self.consultados.append(event_id)
                if event_id == "731064":
                    return {
                        "items": [
                            {
                                "provider": {"name": "ESPN BET"},
                                "homeTeamOdds": {"moneyLine": -150},
                                "drawOdds": {"moneyLine": 270},
                                "awayTeamOdds": {"moneyLine": 410},
                            }
                        ]
                    }
                return {"items": []}

        fake = _FakeESPN()
        out = tmp_path / "espn_odds.jsonl"
        res1 = backfill_cuotas_espn(partidos, output_path=out, connector=fake, max_workers=2)
        assert res1.consultados == 2
        assert res1.nuevos_guardados == 1
        assert res1.sin_cuotas == 1
        assert res1.errores == 0

        # Segunda corrida: omite el match_id ya persistido
        fake.consultados.clear()
        res2 = backfill_cuotas_espn(partidos, output_path=out, connector=fake, max_workers=2)
        assert res2.ya_existentes == 1
        assert res2.consultados == 1
        assert fake.consultados == ["731065"]

    def test_extraer_event_id_y_validacion_the_odds_api_key(self) -> None:
        assert extraer_event_id_desde_match_id("ESPN-CHI1-2026-401850409") == "401850409"
        assert extraer_event_id_desde_match_id("SIM-0001") is None
        with pytest.raises(ValueError, match="api_key"):
            TheOddsAPIConnector(api_key="   ")
