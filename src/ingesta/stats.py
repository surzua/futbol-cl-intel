"""Conectores y persistencia de estadísticas históricas para la Primera División de Chile.

Implementa:
    - `RegistroPartido`: contrato canónico de partido histórico (con goles, xG opcional
      y cuotas decimales 1X2 opcionales para benchmark sin margen).
    - `ESPNChileConnector`: descarga temporadas completas de Primera División de Chile
      desde la API pública de ESPN (`soccer/chi.1`) sin clave de API, con caché local
      en `data/raw/` y normalización automática contra `ingesta.catalogo`.
    - Utilidades CSV (`guardar_partidos_csv` / `cargar_partidos_csv`) para ingesta
      reproducible o enriquecimiento externo con cuotas y xG.
"""

import csv
import gzip
import json
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from ingesta.catalogo import buscar_equipo, normalizar_nombre_equipo
from modelo.dixon_coles import PartidoHistorico

ESPN_CHI1_SCOREBOARD_URL: str = (
    "https://site.api.espn.com/apis/site/v2/sports/soccer/chi.1/scoreboard"
)
_USER_AGENT: str = "futbol-cl-intel/0.1 (+https://github.com/surzua/futbol-cl-intel)"
_ESTADOS_FINALIZADOS: frozenset[str] = frozenset(
    {"STATUS_FULL_TIME", "STATUS_FINAL", "STATUS_FINAL_AET", "STATUS_FINAL_PEN"}
)
_CSV_COLUMNS: tuple[str, ...] = (
    "match_id",
    "season",
    "fecha_utc",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "home_xg",
    "away_xg",
    "odds_h",
    "odds_d",
    "odds_a",
    "estadio",
)


class StatsConnector(Protocol):
    """Contrato base para conectores de datos estructurados (ESPN, API-Football, FBref, etc.)."""

    def fetch_matches(self, season: int) -> list[dict[str, Any]]:
        """Retorna partidos y métricas por equipo de una temporada."""
        ...

    def fetch_player_stats(self, season: int) -> list[dict[str, Any]]:
        """Retorna métricas por 90 minutos de jugadores de una temporada."""
        ...


@dataclass(frozen=True, slots=True)
class RegistroPartido:
    """Partido histórico normalizado listo para modelado y validación walk-forward."""

    match_id: str
    season: int
    fecha_utc: datetime
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    home_xg: float | None = None
    away_xg: float | None = None
    cuotas_1x2: tuple[float, float, float] | None = None
    estadio: str | None = None

    def __post_init__(self) -> None:
        if self.fecha_utc.tzinfo is None or self.fecha_utc.utcoffset() is None:
            raise ValueError("fecha_utc debe incluir zona horaria (UTC estricto).")
        if self.home_goals < 0 or self.away_goals < 0:
            raise ValueError(
                f"Los goles deben ser >= 0; recibido ({self.home_goals}, {self.away_goals})."
            )
        if self.home_team == self.away_team:
            raise ValueError(f"Un equipo no puede jugar contra sí mismo: {self.home_team!r}.")

    def a_partido_historico(self) -> PartidoHistorico:
        """Convierte el registro al contrato ligero esperado por `DixonColesModel`."""
        return PartidoHistorico(
            fecha=self.fecha_utc,
            home_team=self.home_team,
            away_team=self.away_team,
            home_goals=self.home_goals,
            away_goals=self.away_goals,
            home_xg=self.home_xg,
            away_xg=self.away_xg,
        )

    def a_dict(self) -> dict[str, Any]:
        """Serializa el registro a un diccionario plano compatible con JSON/CSV."""
        o_h, o_d, o_a = self.cuotas_1x2 if self.cuotas_1x2 is not None else (None, None, None)
        return {
            "match_id": self.match_id,
            "season": self.season,
            "fecha_utc": self.fecha_utc.astimezone(UTC).isoformat(),
            "home_team": self.home_team,
            "away_team": self.away_team,
            "home_goals": self.home_goals,
            "away_goals": self.away_goals,
            "home_xg": self.home_xg,
            "away_xg": self.away_xg,
            "odds_h": o_h,
            "odds_d": o_d,
            "odds_a": o_a,
            "estadio": self.estadio,
        }


def _parsear_fecha_espn(raw_date: str) -> datetime:
    normalizada = raw_date.strip()
    if normalizada.endswith("Z"):
        normalizada = normalizada[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalizada)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _normalizar_nombre_seguro(nombre: str, *, estricto: bool) -> str:
    if estricto:
        return normalizar_nombre_equipo(nombre)
    club = buscar_equipo(nombre)
    return club.nombre_oficial if club is not None else nombre.strip()


def _extraer_cuotas_espn(comp: Mapping[str, Any]) -> tuple[float, float, float] | None:
    """Extrae cuotas decimales 1X2 desde el bloque `odds` de ESPN si está presente."""
    odds_list = comp.get("odds")
    if not isinstance(odds_list, list):
        return None

    for item in odds_list:
        if not isinstance(item, Mapping):
            continue
        home_ml = item.get("homeTeamOdds", {}).get("moneyLine")
        away_ml = item.get("awayTeamOdds", {}).get("moneyLine")
        draw_ml = item.get("drawOdds", {}).get("moneyLine")
        if home_ml is None or away_ml is None or draw_ml is None:
            continue
        try:
            cuotas = tuple(_american_a_decimal(float(ml)) for ml in (home_ml, draw_ml, away_ml))
        except ValueError:
            continue
        if all(c > 1.0 for c in cuotas):
            return (cuotas[0], cuotas[1], cuotas[2])
    return None


def _american_a_decimal(moneyline: float) -> float:
    if moneyline == 0.0:
        raise ValueError("Moneyline no puede ser 0.")
    if moneyline > 0.0:
        return 1.0 + moneyline / 100.0
    return 1.0 + 100.0 / abs(moneyline)


def parsear_eventos_espn(
    payload: Mapping[str, Any],
    *,
    season_filtro: int | None = None,
    solo_finalizados: bool = True,
    normalizar_equipos: bool = True,
    estricto_catalogo: bool = False,
) -> list[RegistroPartido]:
    """Parsea el JSON del scoreboard de ESPN (`soccer/chi.1`) a `list[RegistroPartido]`."""
    eventos = payload.get("events", [])
    if not isinstance(eventos, list):
        return []

    registros: list[RegistroPartido] = []
    vistos: set[str] = set()

    for ev in eventos:
        if not isinstance(ev, Mapping):
            continue
        competitions = ev.get("competitions") or []
        if not competitions:
            continue
        comp = competitions[0]

        estado = str(comp.get("status", {}).get("type", {}).get("name", ""))
        if solo_finalizados and estado not in _ESTADOS_FINALIZADOS:
            continue

        fecha_utc = _parsear_fecha_espn(str(ev["date"]))
        season = int(ev.get("season", {}).get("year", fecha_utc.year))
        if season_filtro is not None and season != season_filtro:
            continue

        competitors = comp.get("competitors") or []
        home_data = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_data = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if home_data is None or away_data is None:
            continue

        raw_hg = home_data.get("score")
        raw_ag = away_data.get("score")
        if (
            raw_hg is None
            or raw_ag is None
            or str(raw_hg).strip() == ""
            or str(raw_ag).strip() == ""
        ):
            continue

        home_raw = str(home_data["team"]["displayName"])
        away_raw = str(away_data["team"]["displayName"])
        if normalizar_equipos:
            home_team = _normalizar_nombre_seguro(home_raw, estricto=estricto_catalogo)
            away_team = _normalizar_nombre_seguro(away_raw, estricto=estricto_catalogo)
        else:
            home_team = home_raw.strip()
            away_team = away_raw.strip()

        ev_id = str(ev["id"])
        match_id = f"ESPN-CHI1-{season}-{ev_id}"
        if match_id in vistos:
            continue
        vistos.add(match_id)

        venue_name = comp.get("venue", {}).get("fullName")
        registros.append(
            RegistroPartido(
                match_id=match_id,
                season=season,
                fecha_utc=fecha_utc,
                home_team=home_team,
                away_team=away_team,
                home_goals=int(raw_hg),
                away_goals=int(raw_ag),
                cuotas_1x2=_extraer_cuotas_espn(comp),
                estadio=str(venue_name).strip() if venue_name else None,
            )
        )

    registros.sort(key=lambda r: (r.fecha_utc, r.match_id))
    return registros


class ESPNChileConnector:
    """Conector gratuito a ESPN (`soccer/chi.1`) para resultados históricos de Primera División."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        timeout_seconds: float = 20.0,
        estricto_catalogo: bool = False,
    ) -> None:
        self.cache_dir = cache_dir
        self.timeout_seconds = float(timeout_seconds)
        self.estricto_catalogo = bool(estricto_catalogo)

    def _ruta_cache(self, year: int) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"espn_chi1_{year}.json"

    def _descargar_payload_anio(self, year: int, *, usar_cache: bool = True) -> dict[str, Any]:
        ruta = self._ruta_cache(year)
        if usar_cache and ruta is not None and ruta.exists():
            return json.loads(ruta.read_text(encoding="utf-8"))

        url = f"{ESPN_CHI1_SCOREBOARD_URL}?dates={year}&limit=500"
        req = urllib.request.Request(
            url,
            headers={
                "Accept-Encoding": "gzip",
                "Accept": "application/json",
                "User-Agent": _USER_AGENT,
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
        payload: dict[str, Any] = json.loads(raw.decode("utf-8"))

        if ruta is not None:
            ruta.parent.mkdir(parents=True, exist_ok=True)
            ruta.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return payload

    def fetch_season_records(
        self,
        season: int,
        *,
        usar_cache: bool = True,
        solo_finalizados: bool = True,
    ) -> list[RegistroPartido]:
        """Obtiene los `RegistroPartido` normalizados de una temporada completa."""
        # La temporada 2020 terminó en febrero de 2021 por pandemia.
        anios_consulta = (season, season + 1) if season == 2020 else (season,)
        acumulados: dict[str, RegistroPartido] = {}
        for anio in anios_consulta:
            payload = self._descargar_payload_anio(anio, usar_cache=usar_cache)
            for reg in parsear_eventos_espn(
                payload,
                season_filtro=season,
                solo_finalizados=solo_finalizados,
                normalizar_equipos=True,
                estricto_catalogo=self.estricto_catalogo,
            ):
                acumulados[reg.match_id] = reg
        return sorted(acumulados.values(), key=lambda r: (r.fecha_utc, r.match_id))

    def fetch_multi_season_records(
        self,
        seasons: Sequence[int],
        *,
        usar_cache: bool = True,
        solo_finalizados: bool = True,
    ) -> list[RegistroPartido]:
        """Descarga, unifica y ordena cronológicamente múltiples temporadas."""
        acumulados: dict[str, RegistroPartido] = {}
        for season in seasons:
            for reg in self.fetch_season_records(
                season,
                usar_cache=usar_cache,
                solo_finalizados=solo_finalizados,
            ):
                acumulados[reg.match_id] = reg
        return sorted(acumulados.values(), key=lambda r: (r.fecha_utc, r.match_id))

    def fetch_matches(self, season: int) -> list[dict[str, Any]]:
        """Implementación del contrato `StatsConnector.fetch_matches`."""
        return [r.a_dict() for r in self.fetch_season_records(season)]

    def fetch_player_stats(self, season: int) -> list[dict[str, Any]]:
        """ESPN scoreboard no expone métricas agregadas por 90 min de jugadores."""
        raise NotImplementedError(
            "ESPNChileConnector solo provee resultados de partidos; "
            "las métricas por 90 min de jugadores corresponden a Vía C (FBref/API-Football)."
        )


def _float_opcional(valor: str | None) -> float | None:
    if valor is None or not valor.strip():
        return None
    return float(valor)


def guardar_partidos_csv(partidos: Sequence[RegistroPartido], path: Path) -> Path:
    """Persiste una colección de `RegistroPartido` en CSV UTF-8 reproducible."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        for partido in partidos:
            fila = partido.a_dict()
            writer.writerow({k: "" if fila[k] is None else fila[k] for k in _CSV_COLUMNS})
    return path


def cargar_partidos_csv(
    path: Path,
    *,
    normalizar_equipos: bool = True,
    estricto_catalogo: bool = False,
) -> list[RegistroPartido]:
    """Carga registros de partidos desde CSV (con cuotas y xG opcionales)."""
    registros: list[RegistroPartido] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for fila in reader:
            fecha_utc = _parsear_fecha_espn(fila["fecha_utc"])
            home_raw = fila["home_team"]
            away_raw = fila["away_team"]
            home_team = (
                _normalizar_nombre_seguro(home_raw, estricto=estricto_catalogo)
                if normalizar_equipos
                else home_raw.strip()
            )
            away_team = (
                _normalizar_nombre_seguro(away_raw, estricto=estricto_catalogo)
                if normalizar_equipos
                else away_raw.strip()
            )

            o_h = _float_opcional(fila.get("odds_h"))
            o_d = _float_opcional(fila.get("odds_d"))
            o_a = _float_opcional(fila.get("odds_a"))
            cuotas = (
                (o_h, o_d, o_a)
                if (o_h is not None and o_d is not None and o_a is not None)
                else None
            )

            estadio_raw = (fila.get("estadio") or "").strip()
            registros.append(
                RegistroPartido(
                    match_id=fila["match_id"].strip(),
                    season=int(fila["season"]),
                    fecha_utc=fecha_utc,
                    home_team=home_team,
                    away_team=away_team,
                    home_goals=int(fila["home_goals"]),
                    away_goals=int(fila["away_goals"]),
                    home_xg=_float_opcional(fila.get("home_xg")),
                    away_xg=_float_opcional(fila.get("away_xg")),
                    cuotas_1x2=cuotas,
                    estadio=estadio_raw or None,
                )
            )
    registros.sort(key=lambda r: (r.fecha_utc, r.match_id))
    return registros
