"""Pruebas unitarias para `TemporalFeatureStore` y `construir_snapshot`."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from features.schemas import HorizonteSnapshot, MatchSnapshot
from features.store import (
    SnapshotNoEncontradoError,
    SnapshotYaExisteError,
    TemporalFeatureStore,
    construir_snapshot,
)
from noticias.schemas import CategoriaEvento, NewsEvent


def _snapshot_ejemplo(
    *,
    match_id: str = "CL-2026-F08-CC-UCH",
    horizonte: HorizonteSnapshot = HorizonteSnapshot.T_24H,
    horas_antes: float = 24.0,
) -> MatchSnapshot:
    kickoff = datetime(2026, 4, 10, 21, 0, tzinfo=UTC)
    return MatchSnapshot(
        match_id=match_id,
        horizonte=horizonte,
        cutoff_ts=kickoff - timedelta(hours=horas_antes),
        kickoff_ts=kickoff,
        lambda_h_base=1.55,
        lambda_a_base=1.15,
        s_news_h=-0.35,
        s_news_a=0.0,
    )


class TestTemporalFeatureStore:
    """Verifica persistencia inmutable, rechazo de sobrescritura y listado filtrado."""

    def test_guardar_cargar_y_bloquear_sobrescritura(self, tmp_path: Path) -> None:
        store = TemporalFeatureStore(tmp_path / "snapshots")
        snap_24h = _snapshot_ejemplo(horizonte=HorizonteSnapshot.T_24H, horas_antes=24.0)
        snap_45m = _snapshot_ejemplo(horizonte=HorizonteSnapshot.T_45M, horas_antes=0.75)

        assert store.exists(snap_24h.match_id, HorizonteSnapshot.T_24H) is False

        ruta_24h = store.save_snapshot(snap_24h)
        ruta_45m = store.save_snapshot(snap_45m)
        assert ruta_24h.is_file()
        assert ruta_45m.is_file()
        assert store.exists(snap_24h.match_id, HorizonteSnapshot.T_24H) is True

        cargado = store.load_snapshot(snap_24h.match_id, HorizonteSnapshot.T_24H)
        assert cargado == snap_24h

        # Inmutabilidad estricta: intentar guardar de nuevo el mismo (match_id, horizonte) falla
        with pytest.raises(SnapshotYaExisteError):
            store.save_snapshot(snap_24h)

    def test_listado_filtrado_y_errores_de_seguridad(self, tmp_path: Path) -> None:
        store = TemporalFeatureStore(tmp_path / "snapshots")
        s1 = _snapshot_ejemplo(
            match_id="CL-2026-F08-CC-UCH",
            horizonte=HorizonteSnapshot.T_24H,
            horas_antes=24.0,
        )
        s2 = _snapshot_ejemplo(
            match_id="CL-2026-F08-CC-UCH",
            horizonte=HorizonteSnapshot.T_45M,
            horas_antes=0.75,
        )
        s3 = _snapshot_ejemplo(
            match_id="CL-2026-F08-UC-COB",
            horizonte=HorizonteSnapshot.T_24H,
            horas_antes=20.0,
        )
        for snap in (s2, s3, s1):
            store.save_snapshot(snap)

        solo_t24 = store.load_all(horizonte=HorizonteSnapshot.T_24H)
        assert [s.match_id for s in solo_t24] == [
            "CL-2026-F08-CC-UCH",
            "CL-2026-F08-UC-COB",
        ]

        todos = store.load_all()
        assert len(todos) == 3
        assert [s.cutoff_ts for s in todos] == sorted(s.cutoff_ts for s in todos)

        with pytest.raises(SnapshotNoEncontradoError):
            store.load_snapshot("CL-INEXISTENTE", HorizonteSnapshot.T_45M)

        # Bloquear path traversal en match_id
        with pytest.raises(ValueError, match="match_id inválido"):
            store.snapshot_path("../escape", HorizonteSnapshot.T_24H)


class TestConstruirSnapshot:
    """Valida el ensamblado de snapshots con filtro anti-humo y anti-leakage."""

    def test_construye_snapshot_con_noticias_confirmadas_y_rechaza_leakage(self) -> None:
        kickoff = datetime(2026, 4, 10, 21, 0, tzinfo=UTC)
        cutoff = kickoff - timedelta(hours=24)

        evento_confirmado = NewsEvent(
            categoria=CategoriaEvento.BAJA_FISICA,
            equipo="Colo-Colo",
            jugador="Delantero Titular",
            p_ausencia=1.0,
            fuentes=["AlAireLibre", "Emol Deportes"],
            timestamp_utc=cutoff - timedelta(hours=3),
            resumen="Descartado por desgarro confirmado en dos medios.",
        )
        rumor_una_fuente = NewsEvent(
            categoria=CategoriaEvento.CONFLICTO_INSTITUCIONAL,
            equipo="Universidad de Chile",
            p_ausencia=0.0,
            fuentes=["RedGol"],
            timestamp_utc=cutoff - timedelta(hours=1),
            resumen="Rumor de una sola fuente debe ser filtrado (c_e=0).",
        )

        snap = construir_snapshot(
            match_id="CL-2026-F08-CC-UCH",
            horizonte=HorizonteSnapshot.T_24H,
            cutoff_ts=cutoff,
            kickoff_ts=kickoff,
            lambda_h_base=1.50,
            lambda_a_base=1.10,
            rho=0.08,
            eventos_h=[evento_confirmado],
            eventos_a=[rumor_una_fuente],
        )

        assert snap.s_news_h < 0.0
        assert snap.s_news_a == 0.0
        assert snap.rho == 0.08

        # Evento posterior al cutoff dispara error de data leakage
        evento_futuro = NewsEvent(
            categoria=CategoriaEvento.SUSPENSION,
            equipo="Colo-Colo",
            p_ausencia=1.0,
            fuentes=["ANFP"],
            fuente_oficial=True,
            timestamp_utc=cutoff + timedelta(minutes=1),
            resumen="Noticia posterior al corte.",
        )
        with pytest.raises(ValueError, match="data leakage"):
            construir_snapshot(
                match_id="CL-2026-F08-CC-UCH",
                horizonte=HorizonteSnapshot.T_24H,
                cutoff_ts=cutoff,
                kickoff_ts=kickoff,
                lambda_h_base=1.50,
                lambda_a_base=1.10,
                eventos_h=[evento_futuro],
            )
