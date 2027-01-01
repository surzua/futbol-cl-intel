"""Feature store temporal con persistencia de snapshots inmutables (`T-24h` y `T-45m`).

Garantiza trazabilidad y prevención de *data leakage* en *shadow mode*:
    - Cada `(match_id, horizonte)` se congela una única vez en disco como JSON validado
      por Pydantic (`MatchSnapshot`).
    - Cualquier intento de sobrescribir un snapshot ya congelado falla explícitamente
      con `SnapshotYaExisteError` mediante creación atómica (`O_CREAT | O_EXCL`).
    - `construir_snapshot` ensambla `s_news_h` y `s_news_a` con `strict_cutoff=True`,
      rechazando cualquier `NewsEvent` posterior a `cutoff_ts`.
"""

import os
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

from features.schemas import HorizonteSnapshot, MatchSnapshot
from modelo.ajuste import GAMMA_DEFAULT, calcular_score_noticias
from noticias.schemas import CategoriaEvento, NewsEvent

_PATRON_ID_SEGURO = re.compile(r"^[A-Za-z0-9._-]+$")


class SnapshotYaExisteError(FileExistsError):
    """Error lanzado al intentar sobrescribir un snapshot inmutable ya congelado."""


class SnapshotNoEncontradoError(FileNotFoundError):
    """Error lanzado cuando no existe el snapshot solicitado en el feature store."""


def _validar_match_id_seguro(match_id: str) -> str:
    limpio = match_id.strip()
    if not limpio or not _PATRON_ID_SEGURO.match(limpio) or limpio in {".", ".."}:
        raise ValueError(
            f"match_id inválido para persistencia segura en disco: {match_id!r}. "
            "Usa solo letras, dígitos, '.', '_' o '-'."
        )
    return limpio


def construir_snapshot(
    *,
    match_id: str,
    horizonte: HorizonteSnapshot,
    cutoff_ts: datetime,
    lambda_h_base: float,
    lambda_a_base: float,
    rho: float = 0.0,
    kickoff_ts: datetime | None = None,
    eventos_h: Sequence[NewsEvent] = (),
    eventos_a: Sequence[NewsEvent] = (),
    delta_xi_h_of: float = 0.0,
    delta_xi_h_def: float = 0.0,
    delta_xi_a_of: float = 0.0,
    delta_xi_a_def: float = 0.0,
    gamma: float = GAMMA_DEFAULT,
    pesos: Mapping[CategoriaEvento, float] | None = None,
) -> MatchSnapshot:
    """Construye un `MatchSnapshot` congelado aplicando corte temporal estricto a las noticias."""
    s_news_h = (
        calcular_score_noticias(
            eventos_h,
            cutoff_ts=cutoff_ts,
            gamma=gamma,
            pesos=pesos,
            strict_cutoff=True,
        )
        if eventos_h
        else 0.0
    )
    s_news_a = (
        calcular_score_noticias(
            eventos_a,
            cutoff_ts=cutoff_ts,
            gamma=gamma,
            pesos=pesos,
            strict_cutoff=True,
        )
        if eventos_a
        else 0.0
    )
    return MatchSnapshot(
        match_id=match_id,
        horizonte=horizonte,
        cutoff_ts=cutoff_ts,
        kickoff_ts=kickoff_ts,
        lambda_h_base=lambda_h_base,
        lambda_a_base=lambda_a_base,
        rho=rho,
        delta_xi_h_of=delta_xi_h_of,
        delta_xi_h_def=delta_xi_h_def,
        delta_xi_a_of=delta_xi_a_of,
        delta_xi_a_def=delta_xi_a_def,
        s_news_h=s_news_h,
        s_news_a=s_news_a,
    )


class TemporalFeatureStore:
    """Almacén de snapshots pre-partido con inmutabilidad y garantía anti-leakage."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)

    def snapshot_path(self, match_id: str, horizonte: HorizonteSnapshot) -> Path:
        """Retorna la ruta determinista `<base_dir>/<match_id>/<horizonte>.json`."""
        safe_id = _validar_match_id_seguro(match_id)
        return self.base_dir / safe_id / f"{horizonte.value}.json"

    def exists(self, match_id: str, horizonte: HorizonteSnapshot) -> bool:
        """Retorna `True` si el snapshot `(match_id, horizonte)` ya fue congelado."""
        return self.snapshot_path(match_id, horizonte).is_file()

    def save_snapshot(self, snapshot: MatchSnapshot) -> Path:
        """Persiste un snapshot inmutable; rechaza sobrescritura si ya existe."""
        destino = self.snapshot_path(snapshot.match_id, snapshot.horizonte)
        destino.parent.mkdir(parents=True, exist_ok=True)
        contenido = (snapshot.model_dump_json(indent=2) + "\n").encode("utf-8")

        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        try:
            fd = os.open(destino, flags, 0o644)
        except FileExistsError as exc:
            raise SnapshotYaExisteError(
                f"El snapshot inmutable para ({snapshot.match_id!r}, {snapshot.horizonte.value!r}) "
                f"ya existe en {destino} y no puede sobrescribirse."
            ) from exc

        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(contenido)
        except Exception:
            destino.unlink(missing_ok=True)
            raise

        return destino

    def load_snapshot(self, match_id: str, horizonte: HorizonteSnapshot) -> MatchSnapshot:
        """Carga y valida un snapshot previamente congelado."""
        ruta = self.snapshot_path(match_id, horizonte)
        if not ruta.is_file():
            raise SnapshotNoEncontradoError(
                f"No existe snapshot para ({match_id!r}, {horizonte.value!r}) en {ruta}."
            )
        return MatchSnapshot.model_validate_json(ruta.read_text(encoding="utf-8"))

    def list_snapshots(
        self,
        *,
        match_id: str | None = None,
        horizonte: HorizonteSnapshot | None = None,
    ) -> list[Path]:
        """Lista las rutas de snapshots congelados ordenadas deterministamente."""
        if not self.base_dir.exists():
            return []

        if match_id is not None:
            safe_id = _validar_match_id_seguro(match_id)
            if horizonte is not None:
                ruta = self.snapshot_path(safe_id, horizonte)
                return [ruta] if ruta.is_file() else []
            carpeta = self.base_dir / safe_id
            if not carpeta.is_dir():
                return []
            return sorted(p for p in carpeta.glob("*.json") if p.is_file())

        patron = f"*/{horizonte.value}.json" if horizonte is not None else "*/*.json"
        return sorted(p for p in self.base_dir.glob(patron) if p.is_file())

    def load_all(
        self,
        *,
        match_id: str | None = None,
        horizonte: HorizonteSnapshot | None = None,
    ) -> list[MatchSnapshot]:
        """Carga todos los snapshots filtrados ordenados cronológicamente por `cutoff_ts`."""
        snapshots = [
            MatchSnapshot.model_validate_json(ruta.read_text(encoding="utf-8"))
            for ruta in self.list_snapshots(match_id=match_id, horizonte=horizonte)
        ]
        snapshots.sort(key=lambda s: (s.cutoff_ts, s.match_id, s.horizonte.value))
        return snapshots
