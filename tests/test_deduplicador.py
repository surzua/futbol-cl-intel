"""Pruebas unitarias para deduplicación de noticias y fusión de fuentes independientes."""

from datetime import UTC, datetime, timedelta

import pytest

from noticias.deduplicador import (
    deduplicar_eventos,
    jugadores_coinciden,
    similitud_resumen,
)
from noticias.schemas import CategoriaEvento, NewsEvent


def _evento(
    *,
    categoria: CategoriaEvento,
    equipo: str,
    jugador: str | None,
    p_ausencia: float,
    fuente: str,
    ts: datetime,
    resumen: str,
    fuente_oficial: bool = False,
) -> NewsEvent:
    return NewsEvent(
        categoria=categoria,
        equipo=equipo,
        jugador=jugador,
        p_ausencia=p_ausencia,
        fuentes=[fuente],
        fuente_oficial=fuente_oficial,
        timestamp_utc=ts,
        resumen=resumen,
    )


class TestMatchingJugadoresYResumen:
    """Valida reglas de coincidencia de nombres de jugadores y similitud de textos."""

    def test_jugadores_coinciden_en_variantes_de_prensa(self) -> None:
        assert jugadores_coinciden("Arturo Vidal", "Vidal") is True
        assert jugadores_coinciden("A. Vidal", "Arturo Vidal") is True
        assert jugadores_coinciden("Maximiliano Falcón", "Maximiliano Falcon") is True
        assert jugadores_coinciden("Arturo Vidal", "Carlos Palacios") is False
        assert jugadores_coinciden("Arturo Vidal", None) is False
        assert jugadores_coinciden(None, None) is True

    def test_similitud_resumen_distingue_mismo_hecho_de_hecho_distinto(self) -> None:
        s_mismo = similitud_resumen(
            "Plantel acusa sueldos impagos y evalúa paro de entrenamientos",
            "Jugadores denuncian atraso de sueldos impagos y posible paro",
        )
        s_distinto = similitud_resumen(
            "Plantel acusa sueldos impagos y evalúa paro",
            "Estadio municipal cierra galería norte por mantención de luminarias",
        )
        assert s_mismo > s_distinto


class TestDeduplicacionYFusionFuentes:
    """Verifica activación de c_e=1, ventana temporal, anti-leakage y no falsos positivos."""

    def test_fusiona_dos_fuentes_independientes_activa_confirmacion_y_usa_max_timestamp(
        self,
    ) -> None:
        t1 = datetime(2026, 4, 10, 10, 0, tzinfo=UTC)
        t2 = datetime(2026, 4, 10, 15, 0, tzinfo=UTC)

        ev1 = _evento(
            categoria=CategoriaEvento.DUDA_FISICA,
            equipo="Colo Colo",
            jugador="Vidal",
            p_ausencia=0.5,
            fuente="AlAireLibre",
            ts=t1,
            resumen="Arturo Vidal termina práctica con molestia muscular y queda en duda.",
        )
        ev2 = _evento(
            categoria=CategoriaEvento.BAJA_FISICA,
            equipo="Colo-Colo",
            jugador="Arturo Vidal",
            p_ausencia=1.0,
            fuente="Emol Deportes",
            ts=t2,
            resumen="Se confirma desgarro y Arturo Vidal queda descartado para el clásico.",
        )

        # Antes de deduplicar, cada reporte individual es rumor (c_e == 0)
        assert ev1.c_e == 0
        assert ev2.c_e == 0

        resultado = deduplicar_eventos([ev2, ev1], ventana_horas=48.0)
        assert len(resultado) == 1
        fusionado = resultado[0]

        assert fusionado.equipo == "Colo-Colo"
        assert fusionado.jugador == "Arturo Vidal"
        assert fusionado.categoria == CategoriaEvento.BAJA_FISICA
        assert fusionado.p_ausencia == 1.0
        assert fusionado.num_fuentes_independientes == 2
        assert fusionado.es_confirmado is True
        assert fusionado.c_e == 1
        # Anti-leakage: el timestamp es el instante real de confirmación (t2, no t1)
        assert fusionado.timestamp_utc == t2

    def test_no_fusiona_jugadores_distintos_ni_eventos_fuera_de_ventana(self) -> None:
        t0 = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)

        baja_a = _evento(
            categoria=CategoriaEvento.BAJA_FISICA,
            equipo="Universidad de Chile",
            jugador="Lucas Assadi",
            p_ausencia=1.0,
            fuente="RedGol",
            ts=t0,
            resumen="Lesión muscular descartado.",
        )
        baja_b = _evento(
            categoria=CategoriaEvento.BAJA_FISICA,
            equipo="Universidad de Chile",
            jugador="Leandro Fernández",
            p_ausencia=1.0,
            fuente="En Cancha",
            ts=t0 + timedelta(hours=2),
            resumen="Lesión muscular descartado.",
        )
        baja_a_lejana = _evento(
            categoria=CategoriaEvento.BAJA_FISICA,
            equipo="Universidad de Chile",
            jugador="Lucas Assadi",
            p_ausencia=1.0,
            fuente="Emol Deportes",
            ts=t0 + timedelta(hours=120),
            resumen="Nueva lesión muscular en otra fecha.",
        )

        resultado = deduplicar_eventos([baja_a, baja_b, baja_a_lejana], ventana_horas=72.0)
        assert len(resultado) == 3
        assert all(ev.c_e == 0 for ev in resultado)

    def test_fusiona_eventos_de_club_cambio_dt_y_conflicto(self) -> None:
        t0 = datetime(2026, 5, 2, 16, 0, tzinfo=UTC)
        dt_1 = _evento(
            categoria=CategoriaEvento.CAMBIO_DT,
            equipo="UC",
            jugador=None,
            p_ausencia=0.0,
            fuente="La Tercera El Deportivo",
            ts=t0,
            resumen="Universidad Católica desvincula a su entrenador tras mala racha.",
        )
        dt_2 = _evento(
            categoria=CategoriaEvento.CAMBIO_DT,
            equipo="Universidad Católica",
            jugador=None,
            p_ausencia=0.0,
            fuente="AlAireLibre",
            ts=t0 + timedelta(hours=1),
            resumen="Asume técnico interino en la banca cruzada para la próxima fecha.",
        )
        conf_1 = _evento(
            categoria=CategoriaEvento.CONFLICTO_INSTITUCIONAL,
            equipo="Cobreloa",
            jugador=None,
            p_ausencia=0.0,
            fuente="RedGol",
            ts=t0,
            resumen="Plantel denuncia sueldos impagos y amenaza con paro antes del partido.",
        )
        conf_2 = _evento(
            categoria=CategoriaEvento.CONFLICTO_INSTITUCIONAL,
            equipo="Cobreloa",
            jugador=None,
            p_ausencia=0.0,
            fuente="Emol Deportes",
            ts=t0 + timedelta(hours=3),
            resumen="Jugadores acusan atraso de sueldos impagos y evalúan paro de actividades.",
        )

        resultado = deduplicar_eventos([dt_1, dt_2, conf_1, conf_2])
        assert len(resultado) == 2
        assert all(ev.c_e == 1 for ev in resultado)
        assert {ev.equipo for ev in resultado} == {"Universidad Católica", "Cobreloa"}

    def test_validacion_parametros_invalidos(self) -> None:
        with pytest.raises(ValueError, match="ventana_horas"):
            deduplicar_eventos([], ventana_horas=-1.0)
        with pytest.raises(ValueError, match="umbral_similitud"):
            deduplicar_eventos([], umbral_similitud=1.5)
