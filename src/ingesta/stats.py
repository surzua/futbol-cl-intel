"""Conectores y persistencia de estadísticas históricas, fixtures y alineaciones (Chile).

Implementa:
    - `RegistroPartido`: contrato canónico de partido histórico (con goles, xG opcional
      y cuotas decimales 1X2 opcionales para benchmark sin margen).
    - `PartidoProgramado`: fixture futuro/programado con `kickoff_ts` UTC y clubes
      normalizados contra `ingesta.catalogo`.
    - `AlineacionPartido`: planilla titular y suplentes extraída desde ESPN `summary`.
    - `ESPNChileConnector`: descarga temporadas completas, próximos fixtures y
      alineaciones de Primera División de Chile desde la API pública de ESPN
      (`soccer/chi.1`) sin clave de API, con caché local en `data/raw/`.
    - Utilidades CSV (`guardar_partidos_csv` / `cargar_partidos_csv`) para ingesta
      reproducible o enriquecimiento externo con cuotas y xG.
"""

import csv
import gzip
import json
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.optimize import nnls

from ingesta.catalogo import buscar_equipo, normalizar_nombre_equipo
from ingesta.jugadores import ESPNPlayerStatsConnector, EstadisticaJugador
from modelo.dixon_coles import PartidoHistorico

ESPN_CHI1_SCOREBOARD_URL: str = (
    "https://site.api.espn.com/apis/site/v2/sports/soccer/chi.1/scoreboard"
)
ESPN_CHI1_SUMMARY_URL: str = "https://site.api.espn.com/apis/site/v2/sports/soccer/chi.1/summary"
ESPN_COPAS_LEAGUES: tuple[str, ...] = (
    "conmebol.libertadores",
    "conmebol.sudamericana",
    "chi.cup",
)
_ESPN_LEAGUE_SCOREBOARD_TEMPLATE: str = (
    "https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/scoreboard"
)
_USER_AGENT: str = "futbol-cl-intel/0.1 (+https://github.com/surzua/futbol-cl-intel)"
_ESTADOS_FINALIZADOS: frozenset[str] = frozenset(
    {"STATUS_FULL_TIME", "STATUS_FINAL", "STATUS_FINAL_AET", "STATUS_FINAL_PEN"}
)
_ESTADOS_PROGRAMADOS: frozenset[str] = frozenset({"STATUS_SCHEDULED"})
_ESTADOS_NO_DISPUTADOS: frozenset[str] = frozenset(
    {"STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_CANCELLED", "STATUS_ABANDONED"}
)
MIN_TITULARES_PLANILLA_CONFIRMADA: int = 11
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
    "home_shots",
    "away_shots",
    "home_shots_on_target",
    "away_shots_on_target",
    "odds_h",
    "odds_d",
    "odds_a",
    "estadio",
)


class StatsConnector(Protocol):
    """Contrato base para conectores de datos estructurados (ESPN, API-Football, FBref, etc.)."""

    def fetch_cup_match_dates(
        self,
        seasons: Sequence[int],
        *,
        leagues: Sequence[str] = ESPN_COPAS_LEAGUES,
        usar_cache: bool = True,
    ) -> list[tuple[datetime, str]]:
        """Retorna `(fecha_utc, equipo_canonico)` de partidos de copas disputados por clubes CL.

        Consulta de forma tolerante a fallos las copas internacionales y Copa Chile en ESPN
        (`conmebol.libertadores`, `conmebol.sudamericana`, `chi.cup`) con caché local por año
        para enriquecer la variable de congestión/descanso sin fallar si una copa no está
        disponible.
        """
        eventos_clubes: list[tuple[datetime, str]] = []
        vistos: set[tuple[str, str]] = set()

        for league in leagues:
            slug = league.replace(".", "_")
            for season in sorted({int(s) for s in seasons}):
                ruta = (
                    self.cache_dir / f"espn_{slug}_{season}.json"
                    if self.cache_dir is not None
                    else None
                )
                payload: dict[str, Any] | None = None
                if usar_cache and ruta is not None and ruta.exists():
                    try:
                        payload = json.loads(ruta.read_text(encoding="utf-8"))
                    except Exception:
                        payload = None
                if payload is None:
                    url = (
                        f"{_ESPN_LEAGUE_SCOREBOARD_TEMPLATE.format(league=league)}"
                        f"?dates={season}&limit=500"
                    )
                    try:
                        payload = self._descargar_json(url)
                        if ruta is not None:
                            ruta.parent.mkdir(parents=True, exist_ok=True)
                            ruta.write_text(
                                json.dumps(payload, ensure_ascii=False),
                                encoding="utf-8",
                            )
                    except Exception:
                        continue

                for ev in payload.get("events") or []:
                    if not isinstance(ev, Mapping):
                        continue
                    comps = ev.get("competitions") or []
                    if not comps:
                        continue
                    comp = comps[0]
                    estado = str(comp.get("status", {}).get("type", {}).get("name", ""))
                    if estado not in _ESTADOS_FINALIZADOS:
                        continue
                    raw_date = ev.get("date")
                    if not raw_date:
                        continue
                    try:
                        dt = _parsear_fecha_espn(str(raw_date))
                    except ValueError:
                        continue
                    ev_id = str(ev.get("id", ""))
                    for c in comp.get("competitors") or []:
                        raw_team = str(c.get("team", {}).get("displayName", "")).strip()
                        club = buscar_equipo(raw_team)
                        if club is None:
                            continue
                        clave = (f"{league}:{ev_id}", club.nombre_oficial)
                        if clave in vistos:
                            continue
                        vistos.add(clave)
                        eventos_clubes.append((dt, club.nombre_oficial))

        eventos_clubes.sort(key=lambda item: (item[0], item[1]))
        return eventos_clubes

    def fetch_matches(self, season: int) -> list[dict[str, Any]]:
        """Retorna partidos y métricas por equipo de una temporada."""
        ...

    def fetch_player_stats(self, season: int) -> list[dict[str, Any]]:
        """Retorna métricas por 90 minutos de jugadores de una temporada."""
        ...


class ShadowDataConnector(Protocol):
    """Contrato de ingesta para el runner de *shadow mode* (histórico, fixtures y planillas)."""

    def fetch_multi_season_records(
        self,
        seasons: Sequence[int],
        *,
        usar_cache: bool = True,
        solo_finalizados: bool = True,
    ) -> list["RegistroPartido"]:
        """Retorna registros históricos normalizados para múltiples temporadas."""
        ...

    def fetch_upcoming_fixtures(
        self,
        *,
        seasons: Sequence[int] | None = None,
        usar_cache: bool = False,
        ahora_utc: datetime | None = None,
        solo_futuros: bool = True,
    ) -> list["PartidoProgramado"]:
        """Retorna partidos programados con `kickoff_ts` en UTC."""
        ...

    def fetch_lineup(self, event_id: str, *, usar_cache: bool = False) -> "AlineacionPartido":
        """Retorna la alineación oficial (si ya está publicada) para un `event_id`."""
        ...


@dataclass(frozen=True, slots=True)
class PartidoProgramado:
    """Fixture programado de Primera División normalizado para el orquestador *shadow mode*."""

    match_id: str
    event_id: str
    season: int
    kickoff_ts: datetime
    home_team: str
    away_team: str
    estado: str = "STATUS_SCHEDULED"
    estadio: str | None = None
    cuotas_1x2: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if not self.match_id.strip():
            raise ValueError("match_id debe ser una cadena no vacía.")
        if not self.event_id.strip():
            raise ValueError("event_id debe ser una cadena no vacía.")
        if self.kickoff_ts.tzinfo is None or self.kickoff_ts.utcoffset() is None:
            raise ValueError("kickoff_ts debe incluir zona horaria (UTC estricto).")
        object.__setattr__(self, "kickoff_ts", self.kickoff_ts.astimezone(UTC))
        if self.home_team == self.away_team:
            raise ValueError(f"Un equipo no puede jugar contra sí mismo: {self.home_team!r}.")

    def a_dict(self) -> dict[str, Any]:
        """Serializa el fixture programado a un diccionario compatible con JSON."""
        o_h, o_d, o_a = self.cuotas_1x2 if self.cuotas_1x2 is not None else (None, None, None)
        return {
            "match_id": self.match_id,
            "event_id": self.event_id,
            "season": self.season,
            "kickoff_ts": self.kickoff_ts.astimezone(UTC).isoformat(),
            "home_team": self.home_team,
            "away_team": self.away_team,
            "estado": self.estado,
            "estadio": self.estadio,
            "odds_h": o_h,
            "odds_d": o_d,
            "odds_a": o_a,
        }


@dataclass(frozen=True, slots=True)
class JugadorAlineacion:
    """Jugador estructurado extraído desde ESPN `summary` (listo para cruce en Fase 5)."""

    nombre: str
    athlete_id: str | None = None
    posicion: str | None = None
    dorsal: str | None = None
    titular: bool = True

    def a_dict(self) -> dict[str, Any]:
        """Serializa el jugador a un diccionario compatible con JSON."""
        return {
            "athlete_id": self.athlete_id,
            "nombre": self.nombre,
            "posicion": self.posicion,
            "dorsal": self.dorsal,
            "titular": self.titular,
        }


@dataclass(frozen=True, slots=True)
class AlineacionPartido:
    """Planilla titular y banca extraída desde ESPN `summary` para un partido."""

    event_id: str
    home_team: str | None = None
    away_team: str | None = None
    titulares_home: tuple[str, ...] = ()
    titulares_away: tuple[str, ...] = ()
    suplentes_home: tuple[str, ...] = ()
    suplentes_away: tuple[str, ...] = ()
    formacion_home: str | None = None
    formacion_away: str | None = None
    jugadores_home: tuple[JugadorAlineacion, ...] = ()
    jugadores_away: tuple[JugadorAlineacion, ...] = ()

    @property
    def home_confirmada(self) -> bool:
        """True si la planilla titular local tiene al menos 11 futbolistas."""
        return len(self.titulares_home) >= MIN_TITULARES_PLANILLA_CONFIRMADA

    @property
    def away_confirmada(self) -> bool:
        """True si la planilla titular visitante tiene al menos 11 futbolistas."""
        return len(self.titulares_away) >= MIN_TITULARES_PLANILLA_CONFIRMADA

    @property
    def confirmada(self) -> bool:
        """True si ambos equipos tienen XI titular completo confirmado."""
        return self.home_confirmada and self.away_confirmada

    @property
    def planilla_home_o_none(self) -> tuple[str, ...] | None:
        """Retorna el XI local si está confirmado; `None` en caso contrario."""
        return self.titulares_home if self.home_confirmada else None

    @property
    def planilla_away_o_none(self) -> tuple[str, ...] | None:
        """Retorna el XI visitante si está confirmado; `None` en caso contrario."""
        return self.titulares_away if self.away_confirmada else None

    @property
    def ids_titulares_home(self) -> tuple[str, ...]:
        """IDs de ESPN de los titulares locales (vacío si la fuente no los incluyó)."""
        return tuple(
            j.athlete_id for j in self.jugadores_home if j.titular and j.athlete_id is not None
        )

    @property
    def ids_titulares_away(self) -> tuple[str, ...]:
        """IDs de ESPN de los titulares visitantes (vacío si la fuente no los incluyó)."""
        return tuple(
            j.athlete_id for j in self.jugadores_away if j.titular and j.athlete_id is not None
        )

    def a_dict(self) -> dict[str, Any]:
        """Serializa la alineación a un diccionario plano compatible con JSON."""
        return {
            "event_id": self.event_id,
            "home_team": self.home_team,
            "away_team": self.away_team,
            "confirmada": self.confirmada,
            "home_confirmada": self.home_confirmada,
            "away_confirmada": self.away_confirmada,
            "formacion_home": self.formacion_home,
            "formacion_away": self.formacion_away,
            "titulares_home": list(self.titulares_home),
            "titulares_away": list(self.titulares_away),
            "suplentes_home": list(self.suplentes_home),
            "suplentes_away": list(self.suplentes_away),
            "jugadores_home": [j.a_dict() for j in self.jugadores_home],
            "jugadores_away": [j.a_dict() for j in self.jugadores_away],
        }


@dataclass(frozen=True, slots=True)
class EventoDisciplinario:
    """Tarjeta amarilla o roja extraída de `competitions[0].details` de ESPN."""

    equipo: str
    jugador: str
    athlete_id: str | None = None
    es_roja: bool = False
    es_amarilla: bool = False
    minuto: int | None = None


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
    home_shots: int | None = None
    away_shots: int | None = None
    home_shots_on_target: int | None = None
    away_shots_on_target: int | None = None
    cuotas_1x2: tuple[float, float, float] | None = None
    estadio: str | None = None
    eventos_disciplinarios: tuple[EventoDisciplinario, ...] = ()

    def __post_init__(self) -> None:
        if self.fecha_utc.tzinfo is None or self.fecha_utc.utcoffset() is None:
            raise ValueError("fecha_utc debe incluir zona horaria (UTC estricto).")
        if self.home_goals < 0 or self.away_goals < 0:
            raise ValueError(
                f"Los goles deben ser >= 0; recibido ({self.home_goals}, {self.away_goals})."
            )
        if self.home_team == self.away_team:
            raise ValueError(f"Un equipo no puede jugar contra sí mismo: {self.home_team!r}.")

    def a_partido_historico(
        self,
        *,
        home_xg_override: float | None = None,
        away_xg_override: float | None = None,
    ) -> PartidoHistorico:
        """Convierte el registro al contrato ligero esperado por `DixonColesModel`."""
        return PartidoHistorico(
            fecha=self.fecha_utc,
            home_team=self.home_team,
            away_team=self.away_team,
            home_goals=self.home_goals,
            away_goals=self.away_goals,
            home_xg=self.home_xg if home_xg_override is None else home_xg_override,
            away_xg=self.away_xg if away_xg_override is None else away_xg_override,
            estadio=self.estadio,
            season=self.season,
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
            "home_shots": self.home_shots,
            "away_shots": self.away_shots,
            "home_shots_on_target": self.home_shots_on_target,
            "away_shots_on_target": self.away_shots_on_target,
            "odds_h": o_h,
            "odds_d": o_d,
            "odds_a": o_a,
            "estadio": self.estadio,
        }


@dataclass(frozen=True, slots=True)
class EstimadorXGPorTiros:
    """Proxy no negativo de xG calibrado estrictamente en muestra desde tiros ESPN.

    Estima `xG_shots = w_sot * shots_on_target + w_off * max(total_shots - shots_on_target, 0)`
    mediante mínimos cuadrados no negativos (`nnls`) y recalibra la escala para preservar
    exactamente la media de goles del conjunto de entrenamiento (cero deriva de escala).
    """

    peso_al_arco: float = 0.28
    peso_fuera_arco: float = 0.03
    n_observaciones: int = 0

    @classmethod
    def fit(cls, partidos: Sequence[RegistroPartido]) -> "EstimadorXGPorTiros":
        """Ajusta `(peso_al_arco, peso_fuera_arco)` exclusivamente sobre `partidos` pasados."""
        filas_x: list[tuple[float, float]] = []
        objetivos: list[float] = []
        for p in partidos:
            for shots, sot, goals in (
                (p.home_shots, p.home_shots_on_target, p.home_goals),
                (p.away_shots, p.away_shots_on_target, p.away_goals),
            ):
                if shots is None or sot is None or shots < 0 or sot < 0:
                    continue
                off = max(shots - sot, 0)
                filas_x.append((float(sot), float(off)))
                objetivos.append(float(goals))

        if len(filas_x) < 20:
            return cls(n_observaciones=len(filas_x))

        matriz_x = np.asarray(filas_x, dtype=np.float64)
        vec_y = np.asarray(objetivos, dtype=np.float64)
        coef, _ = nnls(matriz_x, vec_y)
        pred_sum = float(np.sum(matriz_x @ coef))
        y_sum = float(np.sum(vec_y))
        if pred_sum > 1e-9 and y_sum > 0.0:
            coef = coef * (y_sum / pred_sum)
        return cls(
            peso_al_arco=float(coef[0]),
            peso_fuera_arco=float(coef[1]),
            n_observaciones=len(filas_x),
        )

    def estimar_equipo(self, shots: int | None, shots_on_target: int | None) -> float | None:
        """Retorna el proxy de xG para un equipo en un partido o `None` si faltan tiros."""
        if shots is None or shots_on_target is None or shots < 0 or shots_on_target < 0:
            return None
        off = max(shots - shots_on_target, 0)
        return max(0.0, self.peso_al_arco * shots_on_target + self.peso_fuera_arco * off)

    def a_partido_historico(self, partido: RegistroPartido) -> PartidoHistorico:
        """Convierte `RegistroPartido` a `PartidoHistorico` preservando xG real si ya existe."""
        if partido.home_xg is not None and partido.away_xg is not None:
            return partido.a_partido_historico()
        h_xg = self.estimar_equipo(partido.home_shots, partido.home_shots_on_target)
        a_xg = self.estimar_equipo(partido.away_shots, partido.away_shots_on_target)
        if h_xg is None or a_xg is None:
            return partido.a_partido_historico()
        return partido.a_partido_historico(home_xg_override=h_xg, away_xg_override=a_xg)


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


def _extraer_tiros_espn(competitor: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """Extrae `(totalShots, shotsOnTarget)` desde el bloque `statistics` de un competidor ESPN."""
    stats = competitor.get("statistics")
    if not isinstance(stats, list):
        return None, None
    total_shots: int | None = None
    shots_on_target: int | None = None
    for item in stats:
        if not isinstance(item, Mapping):
            continue
        nombre = item.get("name")
        raw_val = item.get("displayValue")
        if raw_val is None or not str(raw_val).strip():
            continue
        if nombre == "totalShots":
            try:
                total_shots = max(0, int(round(float(raw_val))))
            except ValueError:
                continue
        elif nombre == "shotsOnTarget":
            try:
                shots_on_target = max(0, int(round(float(raw_val))))
            except ValueError:
                continue
    return total_shots, shots_on_target


def _extraer_eventos_disciplinarios_espn(
    comp: Mapping[str, Any],
    *,
    home_team_id: str,
    away_team_id: str,
    home_team: str,
    away_team: str,
) -> tuple[EventoDisciplinario, ...]:
    """Extrae tarjetas rojas y amarillas con `athlete_id` desde `comp['details']`."""
    details = comp.get("details")
    if not isinstance(details, list):
        return ()

    eventos: list[EventoDisciplinario] = []
    for det in details:
        if not isinstance(det, Mapping):
            continue
        es_roja = bool(det.get("redCard"))
        es_amarilla = bool(det.get("yellowCard"))
        if not es_roja and not es_amarilla:
            continue

        team_obj = det.get("team")
        tid = str(team_obj.get("id", "")).strip() if isinstance(team_obj, Mapping) else ""
        if tid == home_team_id:
            equipo = home_team
        elif tid == away_team_id:
            equipo = away_team
        else:
            continue

        athletes = det.get("athletesInvolved")
        if not isinstance(athletes, list) or not athletes:
            continue
        ath = athletes[0]
        if not isinstance(ath, Mapping):
            continue

        nombre = ""
        for campo in ("fullName", "displayName", "shortName"):
            val = ath.get(campo)
            if isinstance(val, str) and val.strip():
                nombre = val.strip()
                break
        if not nombre:
            continue

        raw_aid = ath.get("id")
        aid = str(raw_aid).strip() if raw_aid is not None and str(raw_aid).strip() else None

        minuto: int | None = None
        clock = det.get("clock")
        if isinstance(clock, Mapping) and clock.get("value") is not None:
            try:
                minuto = max(0, int(round(float(clock["value"]) / 60.0)))
            except (TypeError, ValueError):
                minuto = None

        eventos.append(
            EventoDisciplinario(
                equipo=equipo,
                jugador=nombre,
                athlete_id=aid,
                es_roja=es_roja,
                es_amarilla=es_amarilla,
                minuto=minuto,
            )
        )
    return tuple(eventos)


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
        h_shots, h_sot = _extraer_tiros_espn(home_data)
        a_shots, a_sot = _extraer_tiros_espn(away_data)
        home_tid = str(home_data.get("team", {}).get("id", "")).strip()
        away_tid = str(away_data.get("team", {}).get("id", "")).strip()
        ev_disc = _extraer_eventos_disciplinarios_espn(
            comp,
            home_team_id=home_tid,
            away_team_id=away_tid,
            home_team=home_team,
            away_team=away_team,
        )
        registros.append(
            RegistroPartido(
                match_id=match_id,
                season=season,
                fecha_utc=fecha_utc,
                home_team=home_team,
                away_team=away_team,
                home_goals=int(raw_hg),
                away_goals=int(raw_ag),
                home_shots=h_shots,
                away_shots=a_shots,
                home_shots_on_target=h_sot,
                away_shots_on_target=a_sot,
                cuotas_1x2=_extraer_cuotas_espn(comp),
                estadio=str(venue_name).strip() if venue_name else None,
                eventos_disciplinarios=ev_disc,
            )
        )

    registros.sort(key=lambda r: (r.fecha_utc, r.match_id))
    return registros


def parsear_fixtures_espn(
    payload: Mapping[str, Any],
    *,
    season_filtro: int | None = None,
    solo_programados: bool = True,
    incluir_pospuestos: bool = False,
    normalizar_equipos: bool = True,
    estricto_catalogo: bool = False,
) -> list[PartidoProgramado]:
    """Parsea el JSON del scoreboard de ESPN (`soccer/chi.1`) a `list[PartidoProgramado]`.

    A diferencia de `parsear_eventos_espn`, no exige marcador y selecciona partidos
    programados (`STATUS_SCHEDULED` / estado `pre`) para alimentar el orquestador
    de snapshots `T-24h` y `T-45m`.
    """
    eventos = payload.get("events", [])
    if not isinstance(eventos, list):
        return []

    fixtures: list[PartidoProgramado] = []
    vistos: set[str] = set()

    for ev in eventos:
        if not isinstance(ev, Mapping):
            continue
        competitions = ev.get("competitions") or []
        if not competitions:
            continue
        comp = competitions[0]

        status_type = comp.get("status", {}).get("type", {})
        estado = str(status_type.get("name", "")).strip()
        state = str(status_type.get("state", "")).strip().lower()
        completed = bool(status_type.get("completed", False))

        if completed or estado in _ESTADOS_FINALIZADOS:
            continue
        if not incluir_pospuestos and estado in _ESTADOS_NO_DISPUTADOS:
            continue
        if solo_programados and estado not in _ESTADOS_PROGRAMADOS and state != "pre":
            continue

        raw_date = ev.get("date")
        if not raw_date:
            continue
        kickoff_ts = _parsear_fecha_espn(str(raw_date))
        season = int(ev.get("season", {}).get("year", kickoff_ts.year))
        if season_filtro is not None and season != season_filtro:
            continue

        competitors = comp.get("competitors") or []
        home_data = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_data = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if home_data is None or away_data is None:
            continue

        home_raw = str(home_data.get("team", {}).get("displayName", "")).strip()
        away_raw = str(away_data.get("team", {}).get("displayName", "")).strip()
        if not home_raw or not away_raw:
            continue

        if normalizar_equipos:
            home_team = _normalizar_nombre_seguro(home_raw, estricto=estricto_catalogo)
            away_team = _normalizar_nombre_seguro(away_raw, estricto=estricto_catalogo)
        else:
            home_team = home_raw
            away_team = away_raw

        ev_id = str(ev["id"]).strip()
        match_id = f"ESPN-CHI1-{season}-{ev_id}"
        if match_id in vistos:
            continue
        vistos.add(match_id)

        venue_name = comp.get("venue", {}).get("fullName")
        fixtures.append(
            PartidoProgramado(
                match_id=match_id,
                event_id=ev_id,
                season=season,
                kickoff_ts=kickoff_ts,
                home_team=home_team,
                away_team=away_team,
                estado=estado or "STATUS_SCHEDULED",
                estadio=str(venue_name).strip() if venue_name else None,
                cuotas_1x2=_extraer_cuotas_espn(comp),
            )
        )

    fixtures.sort(key=lambda f: (f.kickoff_ts, f.match_id))
    return fixtures


def _extraer_jugador_espn(entry: Mapping[str, Any]) -> JugadorAlineacion | None:
    athlete = entry.get("athlete")
    if not isinstance(athlete, Mapping):
        return None
    nombre: str | None = None
    for campo in ("displayName", "fullName", "shortName"):
        valor = athlete.get(campo)
        if isinstance(valor, str) and valor.strip():
            nombre = valor.strip()
            break
    if not nombre:
        return None

    raw_id = athlete.get("id")
    athlete_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else None

    posicion: str | None = None
    for pos_obj in (entry.get("position"), athlete.get("position")):
        if isinstance(pos_obj, Mapping):
            for campo_pos in ("abbreviation", "displayName", "name"):
                val_pos = pos_obj.get(campo_pos)
                if isinstance(val_pos, str) and val_pos.strip():
                    posicion = val_pos.strip()
                    break
        elif isinstance(pos_obj, str) and pos_obj.strip():
            posicion = pos_obj.strip()
        if posicion:
            break

    raw_dorsal = entry.get("jersey") if entry.get("jersey") is not None else athlete.get("jersey")
    dorsal = str(raw_dorsal).strip() if raw_dorsal is not None and str(raw_dorsal).strip() else None

    return JugadorAlineacion(
        nombre=nombre,
        athlete_id=athlete_id,
        posicion=posicion,
        dorsal=dorsal,
        titular=bool(entry.get("starter")),
    )


def parsear_alineacion_espn(
    payload: Mapping[str, Any],
    *,
    event_id: str,
    normalizar_equipos: bool = True,
    estricto_catalogo: bool = False,
) -> AlineacionPartido:
    """Extrae planillas titulares y suplentes desde el JSON `summary` de ESPN `soccer/chi.1`."""
    rosters = payload.get("rosters")
    if not isinstance(rosters, list):
        return AlineacionPartido(event_id=str(event_id).strip())

    home_team: str | None = None
    away_team: str | None = None
    titulares_home: list[str] = []
    titulares_away: list[str] = []
    suplentes_home: list[str] = []
    suplentes_away: list[str] = []
    jugadores_home: list[JugadorAlineacion] = []
    jugadores_away: list[JugadorAlineacion] = []
    formacion_home: str | None = None
    formacion_away: str | None = None

    for bloque in rosters:
        if not isinstance(bloque, Mapping):
            continue
        lado = str(bloque.get("homeAway", "")).strip().lower()
        if lado not in {"home", "away"}:
            continue

        raw_team = str(bloque.get("team", {}).get("displayName", "")).strip()
        nombre_team: str | None = None
        if raw_team:
            nombre_team = (
                _normalizar_nombre_seguro(raw_team, estricto=estricto_catalogo)
                if normalizar_equipos
                else raw_team
            )

        raw_form = bloque.get("formation")
        formacion = (
            str(raw_form).strip() if isinstance(raw_form, str) and raw_form.strip() else None
        )

        titulares: list[str] = []
        suplentes: list[str] = []
        jugadores: list[JugadorAlineacion] = []
        vistos: set[str] = set()
        for entry in bloque.get("roster") or []:
            if not isinstance(entry, Mapping):
                continue
            jugador = _extraer_jugador_espn(entry)
            if jugador is None:
                continue
            clave_dedup = (
                f"id:{jugador.athlete_id}" if jugador.athlete_id else f"n:{jugador.nombre}"
            )
            if clave_dedup in vistos:
                continue
            vistos.add(clave_dedup)
            jugadores.append(jugador)
            if jugador.titular:
                titulares.append(jugador.nombre)
            else:
                suplentes.append(jugador.nombre)

        if lado == "home":
            home_team = nombre_team
            formacion_home = formacion
            titulares_home = titulares
            suplentes_home = suplentes
            jugadores_home = jugadores
        else:
            away_team = nombre_team
            formacion_away = formacion
            titulares_away = titulares
            suplentes_away = suplentes
            jugadores_away = jugadores

    return AlineacionPartido(
        event_id=str(event_id).strip(),
        home_team=home_team,
        away_team=away_team,
        titulares_home=tuple(titulares_home),
        titulares_away=tuple(titulares_away),
        suplentes_home=tuple(suplentes_home),
        suplentes_away=tuple(suplentes_away),
        formacion_home=formacion_home,
        formacion_away=formacion_away,
        jugadores_home=tuple(jugadores_home),
        jugadores_away=tuple(jugadores_away),
    )


def _payload_tiene_partidos_pendientes(payload: Mapping[str, Any]) -> bool:
    """True si el payload ESPN está vacío o aún contiene partidos no finalizados."""
    eventos = payload.get("events")
    if not isinstance(eventos, list) or not eventos:
        return True
    for ev in eventos:
        if not isinstance(ev, Mapping):
            continue
        competitions = ev.get("competitions") or []
        if not competitions:
            continue
        status_type = competitions[0].get("status", {}).get("type", {})
        estado = str(status_type.get("name", "")).strip()
        state = str(status_type.get("state", "")).strip().lower()
        completed = bool(status_type.get("completed", False))
        if not completed and (estado in _ESTADOS_PROGRAMADOS or state in {"pre", "in"}):
            return True
    return False


class ESPNChileConnector:
    """Conector gratuito a ESPN (`soccer/chi.1`) para resultados, fixtures y alineaciones."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        timeout_seconds: float = 20.0,
        estricto_catalogo: bool = False,
        refrescar_cache_incompleto: bool = False,
    ) -> None:
        self.cache_dir = cache_dir
        self.timeout_seconds = float(timeout_seconds)
        self.estricto_catalogo = bool(estricto_catalogo)
        self.refrescar_cache_incompleto = bool(refrescar_cache_incompleto)

    def _ruta_cache(self, year: int) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"espn_chi1_{year}.json"

    def _ruta_cache_summary(self, event_id: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"espn_chi1_summary_{event_id.strip()}.json"

    def _descargar_json(self, url: str) -> dict[str, Any]:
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
        return payload

    def _descargar_payload_anio(self, year: int, *, usar_cache: bool = True) -> dict[str, Any]:
        ruta = self._ruta_cache(year)
        if usar_cache and ruta is not None and ruta.exists():
            cached: dict[str, Any] = json.loads(ruta.read_text(encoding="utf-8"))
            if not self.refrescar_cache_incompleto or not _payload_tiene_partidos_pendientes(
                cached
            ):
                return cached

        url = f"{ESPN_CHI1_SCOREBOARD_URL}?dates={year}&limit=500"
        payload = self._descargar_json(url)

        if ruta is not None:
            ruta.parent.mkdir(parents=True, exist_ok=True)
            ruta.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return payload

    def _descargar_payload_summary(
        self,
        event_id: str,
        *,
        usar_cache: bool = False,
    ) -> dict[str, Any]:
        limpio = event_id.strip()
        if not limpio:
            raise ValueError("event_id debe ser una cadena no vacía.")
        ruta = self._ruta_cache_summary(limpio)
        if usar_cache and ruta is not None and ruta.exists():
            return json.loads(ruta.read_text(encoding="utf-8"))

        query = urllib.parse.urlencode({"event": limpio})
        url = f"{ESPN_CHI1_SUMMARY_URL}?{query}"
        payload = self._descargar_json(url)

        if ruta is not None:
            ruta.parent.mkdir(parents=True, exist_ok=True)
            ruta.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return payload

    def fetch_upcoming_fixtures(
        self,
        *,
        seasons: Sequence[int] | None = None,
        usar_cache: bool = False,
        ahora_utc: datetime | None = None,
        solo_futuros: bool = True,
        incluir_pospuestos: bool = False,
    ) -> list[PartidoProgramado]:
        """Obtiene próximos partidos programados de Primera División de Chile.

        Si `seasons` es `None`, consulta la temporada actual (y la siguiente si estamos
        en diciembre) junto al scoreboard activo de ESPN para no perder partidos en
        transiciones de año calendario.
        """
        ref_utc = (ahora_utc or datetime.now(UTC)).astimezone(UTC)
        anios: list[int]
        if seasons is not None:
            anios = sorted({int(s) for s in seasons})
        else:
            anios = [ref_utc.year]
            if ref_utc.month == 12:
                anios.append(ref_utc.year + 1)

        acumulados: dict[str, PartidoProgramado] = {}
        for anio in anios:
            payload = self._descargar_payload_anio(anio, usar_cache=usar_cache)
            for fx in parsear_fixtures_espn(
                payload,
                season_filtro=None,
                solo_programados=True,
                incluir_pospuestos=incluir_pospuestos,
                normalizar_equipos=True,
                estricto_catalogo=self.estricto_catalogo,
            ):
                if solo_futuros and fx.kickoff_ts <= ref_utc:
                    continue
                acumulados[fx.match_id] = fx

        # Cuando no se fuerza caché ni temporadas específicas, consultar también el scoreboard
        # por defecto (captura fechas inmediatas incluso antes de indexar el parámetro `dates`).
        if seasons is None and not usar_cache:
            payload_activo = self._descargar_json(ESPN_CHI1_SCOREBOARD_URL)
            for fx in parsear_fixtures_espn(
                payload_activo,
                season_filtro=None,
                solo_programados=True,
                incluir_pospuestos=incluir_pospuestos,
                normalizar_equipos=True,
                estricto_catalogo=self.estricto_catalogo,
            ):
                if solo_futuros and fx.kickoff_ts <= ref_utc:
                    continue
                acumulados[fx.match_id] = fx

        return sorted(acumulados.values(), key=lambda f: (f.kickoff_ts, f.match_id))

    def fetch_lineup(self, event_id: str, *, usar_cache: bool = False) -> AlineacionPartido:
        """Consulta el endpoint `summary` de ESPN `chi.1` y extrae las alineaciones."""
        payload = self._descargar_payload_summary(event_id, usar_cache=usar_cache)
        return parsear_alineacion_espn(
            payload,
            event_id=event_id,
            normalizar_equipos=True,
            estricto_catalogo=self.estricto_catalogo,
        )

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

    def fetch_cup_match_dates(
        self,
        seasons: Sequence[int],
        *,
        leagues: Sequence[str] = ESPN_COPAS_LEAGUES,
        usar_cache: bool = True,
    ) -> list[tuple[datetime, str]]:
        """Retorna `(fecha_utc, equipo_canonico)` de partidos de copas disputados por clubes CL.

        Consulta de forma tolerante a fallos las copas internacionales y Copa Chile en ESPN
        (`conmebol.libertadores`, `conmebol.sudamericana`, `chi.cup`) con caché local por año
        para enriquecer la variable de congestión/descanso sin fallar si una copa no está
        disponible.
        """
        eventos_clubes: list[tuple[datetime, str]] = []
        vistos: set[tuple[str, str]] = set()

        for league in leagues:
            slug = league.replace(".", "_")
            for season in sorted({int(s) for s in seasons}):
                ruta = (
                    self.cache_dir / f"espn_{slug}_{season}.json"
                    if self.cache_dir is not None
                    else None
                )
                payload: dict[str, Any] | None = None
                if usar_cache and ruta is not None and ruta.exists():
                    try:
                        payload = json.loads(ruta.read_text(encoding="utf-8"))
                    except Exception:
                        payload = None
                if payload is None:
                    url = (
                        f"{_ESPN_LEAGUE_SCOREBOARD_TEMPLATE.format(league=league)}"
                        f"?dates={season}&limit=500"
                    )
                    try:
                        payload = self._descargar_json(url)
                        if ruta is not None:
                            ruta.parent.mkdir(parents=True, exist_ok=True)
                            ruta.write_text(
                                json.dumps(payload, ensure_ascii=False),
                                encoding="utf-8",
                            )
                    except Exception:
                        continue

                for ev in payload.get("events") or []:
                    if not isinstance(ev, Mapping):
                        continue
                    comps = ev.get("competitions") or []
                    if not comps:
                        continue
                    comp = comps[0]
                    estado = str(comp.get("status", {}).get("type", {}).get("name", ""))
                    if estado not in _ESTADOS_FINALIZADOS:
                        continue
                    raw_date = ev.get("date")
                    if not raw_date:
                        continue
                    try:
                        dt = _parsear_fecha_espn(str(raw_date))
                    except ValueError:
                        continue
                    ev_id = str(ev.get("id", ""))
                    for c in comp.get("competitors") or []:
                        raw_team = str(c.get("team", {}).get("displayName", "")).strip()
                        club = buscar_equipo(raw_team)
                        if club is None:
                            continue
                        clave = (f"{league}:{ev_id}", club.nombre_oficial)
                        if clave in vistos:
                            continue
                        vistos.add(clave)
                        eventos_clubes.append((dt, club.nombre_oficial))

        eventos_clubes.sort(key=lambda item: (item[0], item[1]))
        return eventos_clubes

    def fetch_matches(self, season: int) -> list[dict[str, Any]]:
        """Implementación del contrato `StatsConnector.fetch_matches`."""
        return [r.a_dict() for r in self.fetch_season_records(season)]

    def fetch_season_player_stats(
        self,
        season: int,
        *,
        usar_cache: bool = True,
        enriquecer_core: bool = True,
    ) -> list[EstadisticaJugador]:
        """Obtiene estadísticas individuales normalizadas (`EstadisticaJugador`) vía ESPN."""
        player_connector = ESPNPlayerStatsConnector(
            cache_dir=self.cache_dir,
            timeout_seconds=self.timeout_seconds,
            estricto_catalogo=self.estricto_catalogo,
            enriquecer_core=enriquecer_core,
        )
        return player_connector.fetch_season_player_stats(
            season,
            usar_cache=usar_cache,
            enriquecer_core=enriquecer_core,
        )

    def fetch_player_stats(
        self,
        season: int,
        *,
        usar_cache: bool = True,
        enriquecer_core: bool = True,
    ) -> list[dict[str, Any]]:
        """Implementación del contrato `StatsConnector.fetch_player_stats(season)`."""
        registros = self.fetch_season_player_stats(
            season,
            usar_cache=usar_cache,
            enriquecer_core=enriquecer_core,
        )
        return [r.a_dict_por_90() for r in registros]


def _float_opcional(valor: str | None) -> float | None:
    if valor is None or not valor.strip():
        return None
    return float(valor)


def _int_opcional(valor: str | None) -> int | None:
    if valor is None or not valor.strip():
        return None
    return int(round(float(valor)))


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
                    home_shots=_int_opcional(fila.get("home_shots")),
                    away_shots=_int_opcional(fila.get("away_shots")),
                    home_shots_on_target=_int_opcional(fila.get("home_shots_on_target")),
                    away_shots_on_target=_int_opcional(fila.get("away_shots_on_target")),
                    cuotas_1x2=cuotas,
                    estadio=estadio_raw or None,
                )
            )
    registros.sort(key=lambda r: (r.fecha_utc, r.match_id))
    return registros
