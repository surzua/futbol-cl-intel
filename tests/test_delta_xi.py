"""Pruebas unitarias para cálculo de `δ_XI` y mapeo de noticias/planilla oficial."""

import math
from datetime import UTC, datetime, timedelta

import pytest

from features.delta_xi import (
    AusenciaXI,
    PerfilJugadorXI,
    SuspensionDeterminista,
    calcular_delta_xi,
    calcular_suspensiones_deterministas,
    construir_ausencias_desde_eventos,
)
from ingesta.stats import EventoDisciplinario, RegistroPartido, parsear_eventos_espn
from noticias.schemas import CategoriaEvento, NewsEvent


def _plantel_colo_colo() -> list[PerfilJugadorXI]:
    return [
        PerfilJugadorXI(
            jugador="Arturo Vidal",
            equipo="Colo-Colo",
            valor_of=0.32,
            valor_def=0.22,
            reemplazo_valor_of=0.14,
            reemplazo_valor_def=0.16,
        ),
        PerfilJugadorXI(
            jugador="Maximiliano Falcón",
            equipo="Colo-Colo",
            valor_of=0.05,
            valor_def=0.35,
            reemplazo_valor_of=0.04,
            reemplazo_valor_def=0.15,
        ),
        PerfilJugadorXI(
            jugador="Javier Correa",
            equipo="Colo-Colo",
            valor_of=0.45,
            valor_def=0.05,
            reemplazo_valor_of=0.25,
            reemplazo_valor_def=0.05,
        ),
    ]


class TestCalcularDeltaXI:
    """Valida la fórmula exacta δ_XI = -sum(p_i * (v_i - v_reemplazo))."""

    def test_formula_y_signos_ofensivo_defensivo(self) -> None:
        ausencias = [
            AusenciaXI(
                jugador="Delantero Estrella",
                p_ausencia=1.0,
                valor_titular_of=0.50,
                valor_reemplazo_of=0.20,
                valor_titular_def=0.05,
                valor_reemplazo_def=0.05,
            ),
            AusenciaXI(
                jugador="Central Titular",
                p_ausencia=0.5,
                valor_titular_of=0.06,
                valor_reemplazo_of=0.04,
                valor_titular_def=0.40,
                valor_reemplazo_def=0.20,
            ),
        ]

        delta_of, delta_def = calcular_delta_xi(ausencias)
        # -1.0 * (0.50 - 0.20) - 0.5 * (0.06 - 0.04) = -0.31
        assert math.isclose(delta_of, -0.31, abs_tol=1e-12)
        # -1.0 * 0.0 - 0.5 * (0.40 - 0.20) = -0.10
        assert math.isclose(delta_def, -0.10, abs_tol=1e-12)

    def test_sin_ausencias_retorna_cero_y_valida_rangos(self) -> None:
        assert calcular_delta_xi([]) == (0.0, 0.0)
        with pytest.raises(ValueError, match="p_ausencia"):
            AusenciaXI("Jugador", 1.5, 0.3, 0.1, 0.2, 0.1)


class TestConstruirAusenciasDesdeEventosYPlanilla:
    """Valida modo T-24h (probabilístico), modo T-45m (colapso binario) y anti-leakage."""

    def test_modo_t24h_usa_probabilidad_mas_reciente_y_filtra_rumores(self) -> None:
        cutoff = datetime(2026, 4, 10, 20, 0, tzinfo=UTC)
        plantel = _plantel_colo_colo()

        # Dos reportes sobre Vidal: primero duda (0.5), luego baja confirmada (1.0)
        ev_duda = NewsEvent(
            categoria=CategoriaEvento.DUDA_FISICA,
            equipo="Colo Colo",
            jugador="Vidal",
            p_ausencia=0.5,
            fuentes=["AlAireLibre", "Emol Deportes"],
            timestamp_utc=cutoff - timedelta(hours=12),
            resumen="Molestia física en duda.",
        )
        ev_baja = NewsEvent(
            categoria=CategoriaEvento.BAJA_FISICA,
            equipo="Colo-Colo",
            jugador="Arturo Vidal",
            p_ausencia=0.9,
            fuentes=["AlAireLibre", "En Cancha"],
            timestamp_utc=cutoff - timedelta(hours=2),
            resumen="Prácticamente descartado por desgarro.",
        )
        # Rumor no confirmado sobre Correa (c_e = 0) debe ignorarse
        ev_rumor = NewsEvent(
            categoria=CategoriaEvento.DUDA_FISICA,
            equipo="Colo-Colo",
            jugador="Javier Correa",
            p_ausencia=0.6,
            fuentes=["RedGol"],
            timestamp_utc=cutoff - timedelta(hours=1),
            resumen="Rumor de una sola fuente.",
        )

        ausencias, cubiertos = construir_ausencias_desde_eventos(
            equipo="Colo-Colo",
            plantel=plantel,
            eventos=[ev_duda, ev_baja, ev_rumor],
            cutoff_ts=cutoff,
        )

        assert len(ausencias) == 1
        assert ausencias[0].jugador == "Arturo Vidal"
        assert math.isclose(ausencias[0].p_ausencia, 0.9, abs_tol=1e-12)
        assert len(cubiertos) == 2

    def test_modo_t45m_planilla_oficial_colapsa_incertidumbre_a_cero_o_uno(self) -> None:
        cutoff = datetime(2026, 4, 11, 19, 15, tzinfo=UTC)
        plantel = _plantel_colo_colo()

        # En la planilla confirmada juega Vidal y Correa, pero NO juega Falcón
        planilla = ["A. Vidal", "Javier Correa", "Brayan Cortés"]
        ev_previo_vidal = NewsEvent(
            categoria=CategoriaEvento.DUDA_FISICA,
            equipo="Colo-Colo",
            jugador="Arturo Vidal",
            p_ausencia=0.5,
            fuentes=["AlAireLibre", "Emol Deportes"],
            timestamp_utc=cutoff - timedelta(hours=20),
            resumen="Era duda pero finalmente entra en la planilla oficial.",
        )

        ausencias, cubiertos = construir_ausencias_desde_eventos(
            equipo="Colo-Colo",
            plantel=plantel,
            eventos=[ev_previo_vidal],
            cutoff_ts=cutoff,
            planilla_confirmada=planilla,
        )

        # Solo Falcón ausente con p_ausencia = 1.0 exacto; Vidal recuperado sale de ausencias
        assert len(ausencias) == 1
        assert ausencias[0].jugador == "Maximiliano Falcón"
        assert ausencias[0].p_ausencia == 1.0
        # El evento previo de Vidal queda marcado como cubierto para no doble-contarse en S_news
        assert cubiertos == [ev_previo_vidal]

    def test_rechaza_evento_posterior_a_cutoff_ts(self) -> None:
        cutoff = datetime(2026, 4, 10, 20, 0, tzinfo=UTC)
        ev_futuro = NewsEvent(
            categoria=CategoriaEvento.SUSPENSION,
            equipo="Colo-Colo",
            jugador="Arturo Vidal",
            p_ausencia=1.0,
            fuentes=["ANFP"],
            fuente_oficial=True,
            timestamp_utc=cutoff + timedelta(minutes=5),
            resumen="Evento futuro.",
        )
        with pytest.raises(ValueError, match="data leakage"):
            construir_ausencias_desde_eventos(
                equipo="Colo-Colo",
                plantel=_plantel_colo_colo(),
                eventos=[ev_futuro],
                cutoff_ts=cutoff,
                strict_cutoff=True,
            )

    def test_modo_t45m_cruza_por_athlete_id_antes_que_nombre(self) -> None:
        cutoff = datetime(2026, 4, 11, 19, 15, tzinfo=UTC)
        plantel = [
            PerfilJugadorXI(
                jugador="Arturo Erasmo Vidal Pardo",
                equipo="Colo-Colo",
                valor_of=0.14,
                valor_def=0.12,
                reemplazo_valor_of=0.06,
                reemplazo_valor_def=0.07,
                athlete_id="44556",
            ),
            PerfilJugadorXI(
                jugador="Javier Correa",
                equipo="Colo-Colo",
                valor_of=0.20,
                valor_def=0.04,
                reemplazo_valor_of=0.10,
                reemplazo_valor_def=0.04,
                athlete_id="77889",
            ),
        ]
        # El nombre en planilla no coincide textualmente, pero el athlete_id sí confirma a Vidal
        ausencias, _ = construir_ausencias_desde_eventos(
            equipo="Colo-Colo",
            plantel=plantel,
            cutoff_ts=cutoff,
            planilla_confirmada=["King Arturo"],
            planilla_confirmada_ids=["44556"],
        )
        assert len(ausencias) == 1
        assert ausencias[0].jugador == "Javier Correa"
        assert ausencias[0].p_ausencia == 1.0

    def test_t24h_expira_eventos_antiguos_evitando_bajas_perpetuas(self) -> None:
        cutoff = datetime(2026, 5, 10, 20, 0, tzinfo=UTC)
        plantel = _plantel_colo_colo()

        # Suspensión de hace 15 días (> 7 días) y baja física de hace 20 días (> 10 días) -> expiran
        ev_susp_vieja = NewsEvent(
            categoria=CategoriaEvento.SUSPENSION,
            equipo="Colo-Colo",
            jugador="Arturo Vidal",
            p_ausencia=1.0,
            fuentes=["ANFP"],
            fuente_oficial=True,
            timestamp_utc=cutoff - timedelta(days=15),
            resumen="Suspensión antigua ya cumplida.",
        )
        ev_baja_vieja = NewsEvent(
            categoria=CategoriaEvento.BAJA_FISICA,
            equipo="Colo-Colo",
            jugador="Maximiliano Falcón",
            p_ausencia=1.0,
            fuentes=["AlAireLibre", "Emol Deportes"],
            timestamp_utc=cutoff - timedelta(days=20),
            resumen="Lesión antigua ya recuperada.",
        )
        # Duda física reciente (2 días < 5 días) -> vigente
        ev_duda_reciente = NewsEvent(
            categoria=CategoriaEvento.DUDA_FISICA,
            equipo="Colo-Colo",
            jugador="Javier Correa",
            p_ausencia=0.5,
            fuentes=["AlAireLibre", "En Cancha"],
            timestamp_utc=cutoff - timedelta(days=2),
            resumen="Molestia reciente antes de la fecha.",
        )

        ausencias, cubiertos = construir_ausencias_desde_eventos(
            equipo="Colo-Colo",
            plantel=plantel,
            eventos=[ev_susp_vieja, ev_baja_vieja, ev_duda_reciente],
            cutoff_ts=cutoff,
        )
        assert [a.jugador for a in ausencias] == ["Javier Correa"]
        assert cubiertos == [ev_duda_reciente]

    def test_t45m_usa_reemplazo_real_de_planilla_confirmada(self) -> None:
        cutoff = datetime(2026, 4, 11, 19, 15, tzinfo=UTC)
        titular = PerfilJugadorXI(
            jugador="Javier Correa",
            equipo="Colo-Colo",
            valor_of=0.22,
            valor_def=0.04,
            reemplazo_valor_of=0.10,
            reemplazo_valor_def=0.04,
            es_titular_habitual=True,
            athlete_id="F1",
            posicion="F",
        )
        suplente_fuerte = PerfilJugadorXI(
            jugador="Salomón Rodríguez",
            equipo="Colo-Colo",
            valor_of=0.18,
            valor_def=0.04,
            reemplazo_valor_of=0.10,
            reemplazo_valor_def=0.04,
            es_titular_habitual=False,
            athlete_id="F2",
            posicion="F",
        )
        suplente_juvenil = PerfilJugadorXI(
            jugador="Juvenil Delantero",
            equipo="Colo-Colo",
            valor_of=0.06,
            valor_def=0.03,
            reemplazo_valor_of=0.10,
            reemplazo_valor_def=0.04,
            es_titular_habitual=False,
            athlete_id="F3",
            posicion="F",
        )
        plantel = [titular, suplente_fuerte, suplente_juvenil]

        aus_fuerte, _ = construir_ausencias_desde_eventos(
            equipo="Colo-Colo",
            plantel=plantel,
            cutoff_ts=cutoff,
            planilla_confirmada=["Salomón Rodríguez"],
            planilla_confirmada_ids=["F2"],
        )
        aus_juvenil, _ = construir_ausencias_desde_eventos(
            equipo="Colo-Colo",
            plantel=plantel,
            cutoff_ts=cutoff,
            planilla_confirmada=["Juvenil Delantero"],
            planilla_confirmada_ids=["F3"],
        )

        d_fuerte, _ = calcular_delta_xi(aus_fuerte)
        d_juvenil, _ = calcular_delta_xi(aus_juvenil)
        assert math.isclose(d_fuerte, -(0.22 - 0.18), abs_tol=1e-12)
        assert math.isclose(d_juvenil, -(0.22 - 0.06), abs_tol=1e-12)
        assert d_juvenil < d_fuerte


class TestMotorDeterministaSuspensiones:
    """Valida extracción de tarjetas ESPN y deducción automática de suspensiones T-24h."""

    def test_parsea_tarjetas_espn_y_deduce_roja_y_quinta_amarilla(self) -> None:
        payload_espn = {
            "events": [
                {
                    "id": "9001",
                    "date": "2026-05-01T21:00:00Z",
                    "season": {"year": 2026},
                    "competitions": [
                        {
                            "status": {"type": {"name": "STATUS_FULL_TIME"}},
                            "competitors": [
                                {
                                    "homeAway": "home",
                                    "score": "1",
                                    "team": {"id": "10", "displayName": "Cobresal"},
                                },
                                {
                                    "homeAway": "away",
                                    "score": "0",
                                    "team": {"id": "20", "displayName": "Palestino"},
                                },
                            ],
                            "details": [
                                {
                                    "redCard": True,
                                    "yellowCard": False,
                                    "clock": {"value": 3600.0},
                                    "team": {"id": "10"},
                                    "athletesInvolved": [{"id": "A1", "fullName": "José Tiznado"}],
                                },
                                {
                                    "redCard": False,
                                    "yellowCard": True,
                                    "clock": {"value": 1800.0},
                                    "team": {"id": "10"},
                                    "athletesInvolved": [
                                        {"id": "A2", "fullName": "Christian Moreno"}
                                    ],
                                },
                            ],
                        }
                    ],
                }
            ]
        }
        partidos_parseados = parsear_eventos_espn(payload_espn)
        assert len(partidos_parseados) == 1
        assert len(partidos_parseados[0].eventos_disciplinarios) == 2

        # Agregar 4 partidos previos donde Christian Moreno (A2) ya acumuló 4 amarillas
        previos = [
            RegistroPartido(
                match_id=f"PREV-{i}",
                season=2026,
                fecha_utc=datetime(2026, 4, i, 20, 0, tzinfo=UTC),
                home_team="Cobresal",
                away_team="Audax Italiano",
                home_goals=1,
                away_goals=1,
                eventos_disciplinarios=(
                    EventoDisciplinario(
                        equipo="Cobresal",
                        jugador="Christian Moreno",
                        athlete_id="A2",
                        es_amarilla=True,
                        minuto=30,
                    ),
                ),
            )
            for i in range(1, 5)
        ]

        cutoff = datetime(2026, 5, 7, 18, 0, tzinfo=UTC)
        suspensiones = calcular_suspensiones_deterministas(
            previos + partidos_parseados,
            equipo="Cobresal",
            season=2026,
            cutoff_ts=cutoff,
        )
        por_id = {s.athlete_id: s for s in suspensiones}
        assert set(por_id.keys()) == {"A1", "A2"}
        assert por_id["A1"].motivo == "tarjeta_roja_fecha_previa"
        assert por_id["A2"].motivo == "acumulacion_5_amarillas"

        # En T-24h sin ninguna noticia RSS, δ_XI refleja p_ausencia=1.0 vía athlete_id
        plantel = [
            PerfilJugadorXI(
                jugador="J. Tiznado",
                equipo="Cobresal",
                valor_of=0.04,
                valor_def=0.22,
                reemplazo_valor_of=0.03,
                reemplazo_valor_def=0.14,
                athlete_id="A1",
            ),
            PerfilJugadorXI(
                jugador="C. Moreno",
                equipo="Cobresal",
                valor_of=0.05,
                valor_def=0.20,
                reemplazo_valor_of=0.04,
                reemplazo_valor_def=0.15,
                athlete_id="A2",
            ),
        ]
        ausencias, cubiertos = construir_ausencias_desde_eventos(
            equipo="Cobresal",
            plantel=plantel,
            eventos=(),
            suspensiones_deterministas=suspensiones,
            cutoff_ts=cutoff,
        )
        assert len(ausencias) == 2
        assert all(a.p_ausencia == 1.0 for a in ausencias)
        assert cubiertos == []

        # Rechaza suspensiones con fecha posterior a cutoff_ts (anti-leakage)
        susp_futura = SuspensionDeterminista(
            equipo="Cobresal",
            jugador="José Tiznado",
            athlete_id="A1",
            motivo="tarjeta_roja_fecha_previa",
            fecha_partido_utc=cutoff + timedelta(hours=1),
        )
        with pytest.raises(ValueError, match="data leakage"):
            construir_ausencias_desde_eventos(
                equipo="Cobresal",
                plantel=plantel,
                suspensiones_deterministas=[susp_futura],
                cutoff_ts=cutoff,
                strict_cutoff=True,
            )
