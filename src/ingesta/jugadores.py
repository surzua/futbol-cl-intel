"""Ingesta, normalización y consolidación de estadísticas individuales por jugador (Vía C).

Implementa la capa de datos individuales para alimentar `δ_XI` en Primera División de Chile:
    - `EstadisticaJugador`: contrato validado (Pydantic) con métricas absolutas y tasas
      por 90 minutos, `athlete_id` estable de ESPN, posición normalizada y trazabilidad.
    - `ESPNPlayerStatsConnector`: descarga planteles y estadísticas de temporada desde la
      API pública de ESPN (`soccer/chi.1`) sin clave de API, enriqueciendo jugadores activos
      con minutos exactos y métricas defensivas/creativas desde ESPN Core, con caché local.
    - `consolidar_planteles_temporada`: maneja traspasos dentro de la liga, arranque de
      temporada (pretemporada / primeras fechas) y clubes recién ascendidos combinando la
      plantilla vigente (`season`) con el historial de la temporada anterior (`season - 1`).
    - Utilidades JSONL/CSV para carga reproducible o aportes externos (FBref / API-Football).
"""

import csv
import gzip
import json
import logging
import re
import unicodedata
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ingesta.catalogo import buscar_equipo, normalizar_nombre_equipo
from noticias.deduplicador import jugadores_coinciden

logger = logging.getLogger(__name__)

ESPN_CHI1_TEAMS_URL: str = "https://site.api.espn.com/apis/site/v2/sports/soccer/chi.1/teams"
ESPN_CHI1_TEAM_ROSTER_URL: str = (
    "https://site.api.espn.com/apis/site/v2/sports/soccer/chi.1/teams/{team_id}/roster"
)
ESPN_CHI1_CORE_SEASON_TEAMS_URL: str = (
    "https://sports.core.api.espn.com/v2/sports/soccer/leagues/chi.1/seasons/{season}/teams"
    "?limit=50"
)
ESPN_CHI1_CORE_ATHLETE_STATS_URL: str = (
    "https://sports.core.api.espn.com/v2/sports/soccer/leagues/chi.1/seasons/{season}"
    "/types/1/athletes/{athlete_id}/statistics/0"
)
_USER_AGENT: str = "futbol-cl-intel/0.1 (+https://github.com/surzua/futbol-cl-intel)"

MINUTOS_ESTIMADOS_TITULAR: float = 80.0
MINUTOS_ESTIMADOS_SUPLENTE: float = 22.0
PESO_TEMPORADA_PREVIA_DEFAULT: float = 0.55
MINUTOS_TRANSICION_TEMPORADA_DEFAULT: float = 900.0


class PosicionJugador(StrEnum):
    """Posición macro normalizada para cálculo de reemplazos por puesto en `δ_XI`."""

    ARQUERO = "G"
    DEFENSA = "D"
    MEDIOCAMPO = "M"
    DELANTERO = "F"


_MAPA_POSICIONES: dict[str, PosicionJugador] = {
    "g": PosicionJugador.ARQUERO,
    "gk": PosicionJugador.ARQUERO,
    "goalkeeper": PosicionJugador.ARQUERO,
    "arquero": PosicionJugador.ARQUERO,
    "portero": PosicionJugador.ARQUERO,
    "d": PosicionJugador.DEFENSA,
    "df": PosicionJugador.DEFENSA,
    "def": PosicionJugador.DEFENSA,
    "defender": PosicionJugador.DEFENSA,
    "defensa": PosicionJugador.DEFENSA,
    "cb": PosicionJugador.DEFENSA,
    "lcb": PosicionJugador.DEFENSA,
    "rcb": PosicionJugador.DEFENSA,
    "cd": PosicionJugador.DEFENSA,
    "cd l": PosicionJugador.DEFENSA,
    "cd r": PosicionJugador.DEFENSA,
    "sw": PosicionJugador.DEFENSA,
    "lb": PosicionJugador.DEFENSA,
    "rb": PosicionJugador.DEFENSA,
    "lwb": PosicionJugador.DEFENSA,
    "rwb": PosicionJugador.DEFENSA,
    "m": PosicionJugador.MEDIOCAMPO,
    "mf": PosicionJugador.MEDIOCAMPO,
    "mid": PosicionJugador.MEDIOCAMPO,
    "midfielder": PosicionJugador.MEDIOCAMPO,
    "mediocampista": PosicionJugador.MEDIOCAMPO,
    "volante": PosicionJugador.MEDIOCAMPO,
    "cm": PosicionJugador.MEDIOCAMPO,
    "cm l": PosicionJugador.MEDIOCAMPO,
    "cm r": PosicionJugador.MEDIOCAMPO,
    "cdm": PosicionJugador.MEDIOCAMPO,
    "dm": PosicionJugador.MEDIOCAMPO,
    "dm l": PosicionJugador.MEDIOCAMPO,
    "dm r": PosicionJugador.MEDIOCAMPO,
    "cam": PosicionJugador.MEDIOCAMPO,
    "am": PosicionJugador.MEDIOCAMPO,
    "am l": PosicionJugador.MEDIOCAMPO,
    "am r": PosicionJugador.MEDIOCAMPO,
    "lm": PosicionJugador.MEDIOCAMPO,
    "rm": PosicionJugador.MEDIOCAMPO,
    "f": PosicionJugador.DELANTERO,
    "fw": PosicionJugador.DELANTERO,
    "fwd": PosicionJugador.DELANTERO,
    "forward": PosicionJugador.DELANTERO,
    "attacker": PosicionJugador.DELANTERO,
    "delantero": PosicionJugador.DELANTERO,
    "st": PosicionJugador.DELANTERO,
    "cf": PosicionJugador.DELANTERO,
    "cf l": PosicionJugador.DELANTERO,
    "cf r": PosicionJugador.DELANTERO,
    "lcf": PosicionJugador.DELANTERO,
    "rcf": PosicionJugador.DELANTERO,
    "lf": PosicionJugador.DELANTERO,
    "rf": PosicionJugador.DELANTERO,
    "lw": PosicionJugador.DELANTERO,
    "rw": PosicionJugador.DELANTERO,
}


def normalizar_nombre_jugador(nombre: str) -> str:
    """Normaliza un nombre de futbolista a clave ASCII sin tildes ni puntuación."""
    descompuesto = unicodedata.normalize("NFKD", nombre)
    sin_acentos = "".join(ch for ch in descompuesto if not unicodedata.combining(ch))
    limpio = re.sub(r"[^a-zA-Z0-9]+", " ", sin_acentos)
    return " ".join(limpio.casefold().split())


def normalizar_posicion(raw: str | PosicionJugador | None) -> PosicionJugador:
    """Normaliza una etiqueta de posición de ESPN/FBref/prensa a `PosicionJugador`."""
    if isinstance(raw, PosicionJugador):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return PosicionJugador.MEDIOCAMPO
    clave = normalizar_nombre_jugador(raw)
    if clave in _MAPA_POSICIONES:
        return _MAPA_POSICIONES[clave]
    if "goal" in clave or "arquer" in clave or "porter" in clave:
        return PosicionJugador.ARQUERO
    if "defen" in clave or "back" in clave:
        return PosicionJugador.DEFENSA
    if "forw" in clave or "strik" in clave or "wing" in clave or "delant" in clave:
        return PosicionJugador.DELANTERO
    return PosicionJugador.MEDIOCAMPO


def _canonicalizar_equipo_seguro(nombre: str, *, estricto: bool = False) -> str:
    if estricto:
        return normalizar_nombre_equipo(nombre)
    club = buscar_equipo(nombre)
    return club.nombre_oficial if club is not None else nombre.strip()


def _por_90(valor: float, minutos: float) -> float:
    if minutos <= 0.0:
        return 0.0
    return valor * 90.0 / minutos


class EstadisticaJugador(BaseModel):
    """Estadísticas acumuladas y por 90 minutos de un futbolista en una temporada."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    athlete_id: str | None = None
    nombre: str = Field(min_length=1)
    nombre_normalizado: str = ""
    equipo: str = Field(min_length=1)
    season: int = Field(ge=2000, le=2100)
    posicion: PosicionJugador = PosicionJugador.MEDIOCAMPO
    dorsal: str | None = None
    apariciones: int = Field(default=0, ge=0)
    titularidades: int = Field(default=0, ge=0)
    ingresos_suplente: int = Field(default=0, ge=0)
    minutos: float = Field(default=0.0, ge=0.0)
    goles: float = Field(default=0.0, ge=0.0)
    asistencias: float = Field(default=0.0, ge=0.0)
    tiros: float = Field(default=0.0, ge=0.0)
    tiros_al_arco: float = Field(default=0.0, ge=0.0)
    pases_clave: float = Field(default=0.0, ge=0.0)
    grandes_ocasiones_creadas: float = Field(default=0.0, ge=0.0)
    entradas_efectivas: float = Field(default=0.0, ge=0.0)
    intercepciones: float = Field(default=0.0, ge=0.0)
    despejes: float = Field(default=0.0, ge=0.0)
    tiros_bloqueados: float = Field(default=0.0, ge=0.0)
    recuperaciones: float = Field(default=0.0, ge=0.0)
    atajadas: float = Field(default=0.0, ge=0.0)
    goles_recibidos: float = Field(default=0.0, ge=0.0)
    vallas_invictas: float = Field(default=0.0, ge=0.0)
    tarjetas_amarillas: int = Field(default=0, ge=0)
    tarjetas_rojas: int = Field(default=0, ge=0)
    minutos_en_club: float | None = Field(default=None, ge=0.0)
    titularidades_en_club: int | None = Field(default=None, ge=0)
    peso_titularidad_reciente: float | None = Field(default=None, ge=0.0)
    minutos_estimados: bool = False
    enriquecido_core: bool = False
    fuente: str = Field(default="espn", min_length=1)

    @model_validator(mode="after")
    def _normalizar_campos(self) -> "EstadisticaJugador":
        norm_nombre = normalizar_nombre_jugador(self.nombre)
        if not norm_nombre:
            raise ValueError(f"Nombre de jugador sin caracteres alfanuméricos: {self.nombre!r}.")
        object.__setattr__(self, "nombre_normalizado", norm_nombre)
        object.__setattr__(self, "equipo", _canonicalizar_equipo_seguro(self.equipo))
        if self.athlete_id is not None and not self.athlete_id.strip():
            object.__setattr__(self, "athlete_id", None)
        if self.dorsal is not None and not self.dorsal.strip():
            object.__setattr__(self, "dorsal", None)
        return self

    @property
    def goles_por_90(self) -> float:
        """Goles convertidos por cada 90 minutos jugados."""
        return _por_90(self.goles, self.minutos)

    @property
    def asistencias_por_90(self) -> float:
        """Asistencias de gol por cada 90 minutos jugados."""
        return _por_90(self.asistencias, self.minutos)

    @property
    def tiros_por_90(self) -> float:
        """Tiros totales por cada 90 minutos jugados."""
        return _por_90(self.tiros, self.minutos)

    @property
    def tiros_al_arco_por_90(self) -> float:
        """Tiros al arco por cada 90 minutos jugados."""
        return _por_90(self.tiros_al_arco, self.minutos)

    @property
    def pases_clave_por_90(self) -> float:
        """Pases clave (`shotAssists`) por cada 90 minutos jugados."""
        return _por_90(self.pases_clave, self.minutos)

    @property
    def acciones_defensivas_por_90(self) -> float:
        """Suma de entradas efectivas, intercepciones, despejes y bloqueos por 90 min."""
        total = (
            self.entradas_efectivas + self.intercepciones + self.despejes + self.tiros_bloqueados
        )
        return _por_90(total, self.minutos)

    @property
    def atajadas_por_90(self) -> float:
        """Atajadas por cada 90 minutos jugados (relevante para arqueros)."""
        return _por_90(self.atajadas, self.minutos)

    @property
    def goles_recibidos_por_90(self) -> float:
        """Goles recibidos en cancha por cada 90 minutos jugados."""
        return _por_90(self.goles_recibidos, self.minutos)

    def a_dict_por_90(self) -> dict[str, Any]:
        """Serializa el registro con tasas por 90 min (`StatsConnector.fetch_player_stats`)."""
        base = self.model_dump(mode="json")
        base.update(
            {
                "goles_por_90": round(self.goles_por_90, 4),
                "asistencias_por_90": round(self.asistencias_por_90, 4),
                "tiros_por_90": round(self.tiros_por_90, 4),
                "tiros_al_arco_por_90": round(self.tiros_al_arco_por_90, 4),
                "pases_clave_por_90": round(self.pases_clave_por_90, 4),
                "acciones_defensivas_por_90": round(self.acciones_defensivas_por_90, 4),
                "atajadas_por_90": round(self.atajadas_por_90, 4),
                "goles_recibidos_por_90": round(self.goles_recibidos_por_90, 4),
            }
        )
        return base


def _aplanar_stats_espn(stats_obj: Mapping[str, Any] | None) -> dict[str, float]:
    """Aplana el bloque `splits.categories[].stats[]` de ESPN a un diccionario `name -> float`."""
    if not isinstance(stats_obj, Mapping):
        return {}
    splits = stats_obj.get("splits")
    if not isinstance(splits, Mapping):
        return {}
    categories = splits.get("categories")
    if not isinstance(categories, list):
        return {}
    plano: dict[str, float] = {}
    for cat in categories:
        if not isinstance(cat, Mapping):
            continue
        for item in cat.get("stats") or []:
            if not isinstance(item, Mapping):
                continue
            nombre = item.get("name")
            val = item.get("value")
            if isinstance(nombre, str) and val is not None:
                try:
                    plano[nombre] = float(val)
                except (TypeError, ValueError):
                    continue
    return plano


def _non_neg(val: float | None) -> float:
    if val is None:
        return 0.0
    return max(0.0, float(val))


def parsear_roster_espn_jugadores(
    payload: Mapping[str, Any],
    *,
    season: int,
    equipo_fallback: str | None = None,
    estricto_catalogo: bool = False,
) -> list[EstadisticaJugador]:
    """Parsea el JSON de `/teams/{id}/roster?season={season}` de ESPN a `EstadisticaJugador`."""
    team_info = payload.get("team")
    raw_team = ""
    if isinstance(team_info, Mapping):
        raw_team = str(team_info.get("displayName") or team_info.get("name") or "").strip()
    if not raw_team and equipo_fallback:
        raw_team = equipo_fallback.strip()
    if not raw_team:
        return []

    equipo = _canonicalizar_equipo_seguro(raw_team, estricto=estricto_catalogo)
    athletes = payload.get("athletes")
    if not isinstance(athletes, list):
        return []

    registros: list[EstadisticaJugador] = []
    vistos: set[str] = set()

    for ath in athletes:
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

        raw_id = ath.get("id")
        athlete_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else None
        clave_dedup = f"id:{athlete_id}" if athlete_id else f"n:{normalizar_nombre_jugador(nombre)}"
        if clave_dedup in vistos:
            continue
        vistos.add(clave_dedup)

        pos_obj = ath.get("position")
        raw_pos = None
        if isinstance(pos_obj, Mapping):
            raw_pos = (
                pos_obj.get("abbreviation") or pos_obj.get("displayName") or pos_obj.get("name")
            )
        elif isinstance(pos_obj, str):
            raw_pos = pos_obj
        posicion = normalizar_posicion(raw_pos)

        raw_jersey = ath.get("jersey")
        dorsal = (
            str(raw_jersey).strip() if raw_jersey is not None and str(raw_jersey).strip() else None
        )

        flat = _aplanar_stats_espn(ath.get("statistics"))
        apariciones = int(round(_non_neg(flat.get("appearances"))))
        sub_ins = int(round(_non_neg(flat.get("subIns"))))
        if "starts" in flat:
            titularidades = int(round(_non_neg(flat.get("starts"))))
        else:
            titularidades = max(0, apariciones - sub_ins)

        if "minutes" in flat and flat["minutes"] > 0.0:
            minutos = _non_neg(flat.get("minutes"))
            minutos_estimados = False
        elif apariciones > 0:
            minutos = (
                titularidades * MINUTOS_ESTIMADOS_TITULAR + sub_ins * MINUTOS_ESTIMADOS_SUPLENTE
            )
            minutos_estimados = True
        else:
            minutos = 0.0
            minutos_estimados = False

        registros.append(
            EstadisticaJugador(
                athlete_id=athlete_id,
                nombre=nombre,
                equipo=equipo,
                season=int(season),
                posicion=posicion,
                dorsal=dorsal,
                apariciones=apariciones,
                titularidades=titularidades,
                ingresos_suplente=sub_ins,
                minutos=minutos,
                goles=_non_neg(flat.get("totalGoals")),
                asistencias=_non_neg(flat.get("goalAssists")),
                tiros=_non_neg(flat.get("totalShots")),
                tiros_al_arco=_non_neg(flat.get("shotsOnTarget")),
                pases_clave=_non_neg(flat.get("shotAssists")),
                grandes_ocasiones_creadas=_non_neg(flat.get("bigChanceCreated")),
                entradas_efectivas=_non_neg(flat.get("effectiveTackles")),
                intercepciones=_non_neg(flat.get("interceptions")),
                despejes=_non_neg(flat.get("effectiveClearance")),
                tiros_bloqueados=_non_neg(flat.get("blockedShots")),
                recuperaciones=_non_neg(flat.get("recoveries")),
                atajadas=_non_neg(flat.get("saves")),
                goles_recibidos=_non_neg(flat.get("goalsConceded")),
                vallas_invictas=_non_neg(flat.get("cleanSheet")),
                tarjetas_amarillas=int(round(_non_neg(flat.get("yellowCards")))),
                tarjetas_rojas=int(round(_non_neg(flat.get("redCards")))),
                minutos_estimados=minutos_estimados,
                enriquecido_core=False,
                fuente="espn_roster",
            )
        )

    registros.sort(key=lambda r: (-r.minutos, -r.titularidades, r.nombre))
    return registros


def enriquecer_estadistica_con_core(
    base: EstadisticaJugador,
    core_payload: Mapping[str, Any],
) -> EstadisticaJugador:
    """Enriquece una `EstadisticaJugador` con minutos exactos y métricas de ESPN Core."""
    flat = _aplanar_stats_espn(core_payload)
    if not flat:
        return base

    apariciones = int(round(_non_neg(flat.get("appearances", float(base.apariciones)))))
    sub_ins = int(round(_non_neg(flat.get("subIns", float(base.ingresos_suplente)))))
    titularidades = int(round(_non_neg(flat.get("starts", float(max(0, apariciones - sub_ins))))))
    minutos_core = _non_neg(flat.get("minutes"))
    if minutos_core > 0.0:
        minutos = minutos_core
        minutos_estimados = False
    else:
        minutos = base.minutos
        minutos_estimados = base.minutos_estimados

    return base.model_copy(
        update={
            "apariciones": max(apariciones, base.apariciones),
            "titularidades": titularidades,
            "ingresos_suplente": sub_ins,
            "minutos": minutos,
            "goles": _non_neg(flat.get("totalGoals", base.goles)),
            "asistencias": _non_neg(flat.get("goalAssists", base.asistencias)),
            "tiros": _non_neg(flat.get("totalShots", base.tiros)),
            "tiros_al_arco": _non_neg(flat.get("shotsOnTarget", base.tiros_al_arco)),
            "pases_clave": _non_neg(flat.get("shotAssists", base.pases_clave)),
            "grandes_ocasiones_creadas": _non_neg(
                flat.get("bigChanceCreated", base.grandes_ocasiones_creadas)
            ),
            "entradas_efectivas": _non_neg(flat.get("effectiveTackles", base.entradas_efectivas)),
            "intercepciones": _non_neg(flat.get("interceptions", base.intercepciones)),
            "despejes": _non_neg(flat.get("effectiveClearance", base.despejes)),
            "tiros_bloqueados": _non_neg(flat.get("blockedShots", base.tiros_bloqueados)),
            "recuperaciones": _non_neg(flat.get("recoveries", base.recuperaciones)),
            "atajadas": _non_neg(flat.get("saves", base.atajadas)),
            "goles_recibidos": _non_neg(flat.get("goalsConceded", base.goles_recibidos)),
            "vallas_invictas": _non_neg(flat.get("cleanSheet", base.vallas_invictas)),
            "tarjetas_amarillas": int(
                round(_non_neg(flat.get("yellowCards", float(base.tarjetas_amarillas))))
            ),
            "tarjetas_rojas": int(
                round(_non_neg(flat.get("redCards", float(base.tarjetas_rojas))))
            ),
            "minutos_estimados": minutos_estimados,
            "enriquecido_core": True,
            "fuente": "espn_core",
        }
    )


def _combinar_metricas_jugador(
    actual: EstadisticaJugador,
    previo: EstadisticaJugador,
    *,
    factor_previo: float,
    mismo_club: bool = True,
) -> EstadisticaJugador:
    """Combina estadísticas actuales con las previas ponderadas por `factor_previo`.

    Si `mismo_club=False` (traspaso o retorno de préstamo desde otro club), hereda la
    producción para estimar calidad por 90 min, pero NO acredita titularidades ni minutos
    del club anterior como titularidad en el club vigente (`minutos_en_club` /
    `titularidades_en_club`).
    """
    if factor_previo <= 0.0 or previo.minutos <= 0.0:
        return actual

    base_min_club = actual.minutos if actual.minutos_en_club is None else actual.minutos_en_club
    base_tit_club = (
        actual.titularidades
        if actual.titularidades_en_club is None
        else actual.titularidades_en_club
    )
    if mismo_club:
        prev_min_club = previo.minutos if previo.minutos_en_club is None else previo.minutos_en_club
        prev_tit_club = (
            previo.titularidades
            if previo.titularidades_en_club is None
            else previo.titularidades_en_club
        )
        nuevo_min_club = base_min_club + prev_min_club * factor_previo
        nuevo_tit_club = base_tit_club + int(round(prev_tit_club * factor_previo))
    else:
        nuevo_min_club = base_min_club
        nuevo_tit_club = base_tit_club

    return actual.model_copy(
        update={
            "apariciones": actual.apariciones + int(round(previo.apariciones * factor_previo)),
            "titularidades": (
                actual.titularidades + int(round(previo.titularidades * factor_previo))
            ),
            "ingresos_suplente": actual.ingresos_suplente
            + int(round(previo.ingresos_suplente * factor_previo)),
            "minutos": actual.minutos + previo.minutos * factor_previo,
            "minutos_en_club": nuevo_min_club,
            "titularidades_en_club": nuevo_tit_club,
            "goles": actual.goles + previo.goles * factor_previo,
            "asistencias": actual.asistencias + previo.asistencias * factor_previo,
            "tiros": actual.tiros + previo.tiros * factor_previo,
            "tiros_al_arco": actual.tiros_al_arco + previo.tiros_al_arco * factor_previo,
            "pases_clave": actual.pases_clave + previo.pases_clave * factor_previo,
            "grandes_ocasiones_creadas": actual.grandes_ocasiones_creadas
            + previo.grandes_ocasiones_creadas * factor_previo,
            "entradas_efectivas": actual.entradas_efectivas
            + previo.entradas_efectivas * factor_previo,
            "intercepciones": actual.intercepciones + previo.intercepciones * factor_previo,
            "despejes": actual.despejes + previo.despejes * factor_previo,
            "tiros_bloqueados": actual.tiros_bloqueados + previo.tiros_bloqueados * factor_previo,
            "recuperaciones": actual.recuperaciones + previo.recuperaciones * factor_previo,
            "atajadas": actual.atajadas + previo.atajadas * factor_previo,
            "goles_recibidos": actual.goles_recibidos + previo.goles_recibidos * factor_previo,
            "vallas_invictas": actual.vallas_invictas + previo.vallas_invictas * factor_previo,
            "tarjetas_amarillas": actual.tarjetas_amarillas
            + int(round(previo.tarjetas_amarillas * factor_previo)),
            "tarjetas_rojas": actual.tarjetas_rojas
            + int(round(previo.tarjetas_rojas * factor_previo)),
            "minutos_estimados": actual.minutos_estimados and previo.minutos_estimados,
            "enriquecido_core": actual.enriquecido_core or previo.enriquecido_core,
            "fuente": f"{actual.fuente}+prior_{previo.season}",
        }
    )


def _fusionar_duplicados_misma_temporada(
    jugadores: Sequence[EstadisticaJugador],
) -> list[EstadisticaJugador]:
    """Resuelve traspasos intra-temporada conservando el club más reciente/activo.

    Si el mismo jugador (`athlete_id` o nombre normalizado idéntico) aparece en dos
    clubes de la misma temporada, conserva la pertenencia al último registro listado
    (club vigente) y suma su producción acumulada de la temporada para no perder tasa/90.
    """
    por_clave: dict[str, list[EstadisticaJugador]] = {}
    orden_claves: list[str] = []

    for j in jugadores:
        clave = f"id:{j.athlete_id}" if j.athlete_id else f"n:{j.nombre_normalizado}"
        if clave not in por_clave:
            por_clave[clave] = []
            orden_claves.append(clave)
        por_clave[clave].append(j)

    resultado: list[EstadisticaJugador] = []
    for clave in orden_claves:
        grupo = por_clave[clave]
        if len(grupo) == 1:
            resultado.append(grupo[0])
            continue
        # El club destino es el último listado (o el de más minutos si están en el mismo club)
        vigente = grupo[-1]
        otros = grupo[:-1]
        combinado = vigente
        for otro in otros:
            if otro.equipo == vigente.equipo:
                # Misma entrada duplicada: quedarse con la versión más rica en minutos/core
                if (otro.enriquecido_core, otro.minutos) > (
                    combinado.enriquecido_core,
                    combinado.minutos,
                ):
                    combinado = otro
            else:
                # Traspaso dentro de la misma temporada: conservar club vigente y sumar stats
                combinado = _combinar_metricas_jugador(
                    combinado,
                    otro,
                    factor_previo=1.0,
                    mismo_club=False,
                )
        resultado.append(combinado)

    return resultado


def consolidar_planteles_temporada(
    actuales: Sequence[EstadisticaJugador],
    *,
    previos: Sequence[EstadisticaJugador] = (),
    peso_temporada_previa: float = PESO_TEMPORADA_PREVIA_DEFAULT,
    minutos_transicion: float = MINUTOS_TRANSICION_TEMPORADA_DEFAULT,
) -> list[EstadisticaJugador]:
    """Consolida planteles vigentes manejando traspasos, arranque de torneo y ascensos.

    Reglas:
        - La pertenencia al club siempre viene de `actuales` (temporada vigente). Si `actuales`
          está vacío (ej. API aún sin roster del nuevo año), cae a `previos`.
        - Un jugador traspasado entre clubes de Primera División hereda su historial de
          `previos` mediante `athlete_id` (prioritario) o coincidencia inequívoca de nombre,
          incluso si fichó por un club recién ascendido.
        - El peso de la temporada previa decae linealmente desde `peso_temporada_previa`
          (cuando el jugador tiene 0 minutos en la temporada vigente) hasta `0.0` al superar
          `minutos_transicion` minutos en la temporada actual.
    """
    if not (0.0 <= peso_temporada_previa <= 1.0):
        raise ValueError(
            f"peso_temporada_previa debe estar en [0, 1]; recibido {peso_temporada_previa}."
        )
    if minutos_transicion <= 0.0:
        raise ValueError(f"minutos_transicion debe ser > 0; recibido {minutos_transicion}.")

    if not actuales:
        return _fusionar_duplicados_misma_temporada(previos)

    actuales_unicos = _fusionar_duplicados_misma_temporada(actuales)
    if not previos or peso_temporada_previa == 0.0:
        return sorted(actuales_unicos, key=lambda r: (r.equipo, -r.minutos, r.nombre))

    previos_unicos = _fusionar_duplicados_misma_temporada(previos)
    prev_por_id: dict[str, EstadisticaJugador] = {
        p.athlete_id: p for p in previos_unicos if p.athlete_id is not None
    }
    prev_por_nombre: dict[str, list[EstadisticaJugador]] = {}
    for p in previos_unicos:
        prev_por_nombre.setdefault(p.nombre_normalizado, []).append(p)

    consolidados: list[EstadisticaJugador] = []
    for jugador in actuales_unicos:
        prev_match: EstadisticaJugador | None = None
        if jugador.athlete_id is not None and jugador.athlete_id in prev_por_id:
            prev_match = prev_por_id[jugador.athlete_id]
        else:
            candidatos_exactos = prev_por_nombre.get(jugador.nombre_normalizado, [])
            if len(candidatos_exactos) == 1:
                prev_match = candidatos_exactos[0]
            elif len(candidatos_exactos) > 1:
                # Preferir mismo club o misma posición si hubo homónimos
                mismo_club = [c for c in candidatos_exactos if c.equipo == jugador.equipo]
                if len(mismo_club) == 1:
                    prev_match = mismo_club[0]
            else:
                # Fallback fuzzy solo dentro del mismo club para evitar falsos cruces entre clubes
                mismos_club_fuzzy = [
                    p
                    for p in previos_unicos
                    if p.equipo == jugador.equipo and jugadores_coinciden(p.nombre, jugador.nombre)
                ]
                if len(mismos_club_fuzzy) == 1:
                    prev_match = mismos_club_fuzzy[0]

        if prev_match is not None and prev_match.minutos > 0.0:
            decaimiento = max(0.0, 1.0 - jugador.minutos / minutos_transicion)
            factor_previo = peso_temporada_previa * decaimiento
            consolidados.append(
                _combinar_metricas_jugador(
                    jugador,
                    prev_match,
                    factor_previo=factor_previo,
                    mismo_club=(prev_match.equipo == jugador.equipo),
                )
            )
        else:
            consolidados.append(jugador)

    consolidados.sort(key=lambda r: (r.equipo, -r.minutos, r.nombre))
    return consolidados


class ESPNPlayerStatsConnector:
    """Conector gratuito a ESPN (`soccer/chi.1`) para planteles y stats por temporada."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        timeout_seconds: float = 20.0,
        estricto_catalogo: bool = False,
        enriquecer_core: bool = True,
        max_workers: int = 6,
    ) -> None:
        self.cache_dir = cache_dir
        self.timeout_seconds = float(timeout_seconds)
        self.estricto_catalogo = bool(estricto_catalogo)
        self.enriquecer_core = bool(enriquecer_core)
        self.max_workers = max(1, int(max_workers))

    def _ruta_cache_season(self, season: int) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"espn_chi1_players_{int(season)}.json"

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

    def _obtener_equipos_temporada(self, season: int) -> list[tuple[str, str]]:
        """Descubre `(team_id, display_name)` de los clubes participantes en `season`."""
        equipos: list[tuple[str, str]] = []
        vistos: set[str] = set()

        # 1. Intentar listado histórico exacto en ESPN Core para `season`
        try:
            url_core = ESPN_CHI1_CORE_SEASON_TEAMS_URL.format(season=int(season))
            core_payload = self._descargar_json(url_core)
            for item in core_payload.get("items") or []:
                ref = item.get("$ref") if isinstance(item, Mapping) else None
                if not isinstance(ref, str):
                    continue
                match = re.search(r"/teams/(\d+)", ref)
                if match:
                    tid = match.group(1)
                    if tid not in vistos:
                        vistos.add(tid)
                        equipos.append((tid, ""))
        except Exception as exc:
            logger.debug("Fallback al listado site teams para temporada %s: %s", season, exc)

        if equipos:
            return equipos

        # 2. Fallback al endpoint site `teams` (temporada actual)
        site_payload = self._descargar_json(ESPN_CHI1_TEAMS_URL)
        for sport in site_payload.get("sports") or []:
            for league in sport.get("leagues") or []:
                for entry in league.get("teams") or []:
                    team = entry.get("team") if isinstance(entry, Mapping) else None
                    if not isinstance(team, Mapping):
                        continue
                    tid = str(team.get("id") or "").strip()
                    name = str(team.get("displayName") or team.get("name") or "").strip()
                    if tid and tid not in vistos:
                        vistos.add(tid)
                        equipos.append((tid, name))
        return equipos

    def _enriquecer_con_core_paralelo(
        self,
        jugadores: Sequence[EstadisticaJugador],
        *,
        season: int,
    ) -> list[EstadisticaJugador]:
        activos = [j for j in jugadores if j.apariciones > 0 and j.athlete_id is not None]
        if not activos:
            return list(jugadores)

        def _fetch_one(aid: str) -> tuple[str, dict[str, Any] | None]:
            url = ESPN_CHI1_CORE_ATHLETE_STATS_URL.format(season=int(season), athlete_id=aid)
            try:
                return aid, self._descargar_json(url)
            except Exception as exc:
                logger.debug("Sin estadísticas Core para athlete_id=%s (%s): %s", aid, season, exc)
                return aid, None

        core_por_id: dict[str, dict[str, Any]] = {}
        ids_unicos = sorted({j.athlete_id for j in activos if j.athlete_id is not None})
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futuros = [executor.submit(_fetch_one, aid) for aid in ids_unicos]
            for fut in as_completed(futuros):
                aid, payload = fut.result()
                if payload is not None:
                    core_por_id[aid] = payload

        enriquecidos: list[EstadisticaJugador] = []
        for j in jugadores:
            if j.athlete_id is not None and j.athlete_id in core_por_id:
                enriquecidos.append(enriquecer_estadistica_con_core(j, core_por_id[j.athlete_id]))
            else:
                enriquecidos.append(j)
        return enriquecidos

    def fetch_season_player_stats(
        self,
        season: int,
        *,
        usar_cache: bool = True,
        enriquecer_core: bool | None = None,
    ) -> list[EstadisticaJugador]:
        """Descarga o carga desde caché las estadísticas de jugadores de una temporada."""
        ruta_cache = self._ruta_cache_season(season)
        if usar_cache and ruta_cache is not None and ruta_cache.is_file():
            raw_list = json.loads(ruta_cache.read_text(encoding="utf-8"))
            return [EstadisticaJugador.model_validate(item) for item in raw_list]

        equipos = self._obtener_equipos_temporada(season)
        acumulados: list[EstadisticaJugador] = []

        for tid, nombre_fallback in equipos:
            url_roster = f"{ESPN_CHI1_TEAM_ROSTER_URL.format(team_id=tid)}?season={int(season)}"
            try:
                payload = self._descargar_json(url_roster)
            except Exception as exc:
                logger.warning(
                    "No se pudo descargar roster ESPN team_id=%s season=%s: %s",
                    tid,
                    season,
                    exc,
                )
                continue
            acumulados.extend(
                parsear_roster_espn_jugadores(
                    payload,
                    season=int(season),
                    equipo_fallback=nombre_fallback or None,
                    estricto_catalogo=self.estricto_catalogo,
                )
            )

        usar_core = self.enriquecer_core if enriquecer_core is None else bool(enriquecer_core)
        if usar_core and acumulados:
            acumulados = self._enriquecer_con_core_paralelo(acumulados, season=int(season))

        acumulados = _fusionar_duplicados_misma_temporada(acumulados)
        acumulados.sort(key=lambda r: (r.equipo, -r.minutos, r.nombre))

        if ruta_cache is not None and acumulados:
            ruta_cache.parent.mkdir(parents=True, exist_ok=True)
            ruta_cache.write_text(
                json.dumps([r.model_dump(mode="json") for r in acumulados], ensure_ascii=False),
                encoding="utf-8",
            )
        return acumulados

    def fetch_player_stats(
        self,
        season: int,
        *,
        usar_cache: bool = True,
        enriquecer_core: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Implementación compatible con `StatsConnector.fetch_player_stats(season)`."""
        registros = self.fetch_season_player_stats(
            season,
            usar_cache=usar_cache,
            enriquecer_core=enriquecer_core,
        )
        return [r.a_dict_por_90() for r in registros]


def guardar_estadisticas_jugadores_jsonl(
    jugadores: Sequence[EstadisticaJugador],
    path: Path,
) -> Path:
    """Persiste una secuencia de `EstadisticaJugador` en JSONL UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for j in jugadores:
            fh.write(j.model_dump_json() + "\n")
    return path


def cargar_estadisticas_jugadores_jsonl(path: Path) -> list[EstadisticaJugador]:
    """Carga `EstadisticaJugador` desde JSONL; retorna lista vacía si el archivo no existe."""
    if not path.is_file():
        return []
    registros: list[EstadisticaJugador] = []
    with path.open("r", encoding="utf-8") as fh:
        for linea in fh:
            texto = linea.strip()
            if not texto:
                continue
            registros.append(EstadisticaJugador.model_validate_json(texto))
    return registros


def _float_csv(fila: Mapping[str, str | None], clave: str, default: float = 0.0) -> float:
    raw = fila.get(clave)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _int_csv(fila: Mapping[str, str | None], clave: str, default: int = 0) -> int:
    return int(round(_float_csv(fila, clave, float(default))))


def cargar_estadisticas_jugadores_csv(
    path: Path,
    *,
    season_default: int | None = None,
    fuente: str = "csv",
) -> list[EstadisticaJugador]:
    """Carga estadísticas individuales desde CSV externo (ej. exportación FBref/API-Football)."""
    registros: list[EstadisticaJugador] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for fila in reader:
            nombre = (fila.get("nombre") or fila.get("player") or "").strip()
            equipo = (fila.get("equipo") or fila.get("team") or "").strip()
            if not nombre or not equipo:
                continue
            season_raw = fila.get("season")
            season = int(season_raw) if season_raw and season_raw.strip() else season_default
            if season is None:
                raise ValueError(
                    "El CSV de jugadores debe incluir columna `season` o proveer `season_default`."
                )
            aid_raw = (fila.get("athlete_id") or "").strip() or None
            dorsal_raw = (fila.get("dorsal") or fila.get("jersey") or "").strip() or None
            registros.append(
                EstadisticaJugador(
                    athlete_id=aid_raw,
                    nombre=nombre,
                    equipo=equipo,
                    season=season,
                    posicion=normalizar_posicion(fila.get("posicion") or fila.get("position")),
                    dorsal=dorsal_raw,
                    apariciones=_int_csv(fila, "apariciones"),
                    titularidades=_int_csv(fila, "titularidades"),
                    ingresos_suplente=_int_csv(fila, "ingresos_suplente"),
                    minutos=_float_csv(fila, "minutos"),
                    goles=_float_csv(fila, "goles"),
                    asistencias=_float_csv(fila, "asistencias"),
                    tiros=_float_csv(fila, "tiros"),
                    tiros_al_arco=_float_csv(fila, "tiros_al_arco"),
                    pases_clave=_float_csv(fila, "pases_clave"),
                    grandes_ocasiones_creadas=_float_csv(fila, "grandes_ocasiones_creadas"),
                    entradas_efectivas=_float_csv(fila, "entradas_efectivas"),
                    intercepciones=_float_csv(fila, "intercepciones"),
                    despejes=_float_csv(fila, "despejes"),
                    tiros_bloqueados=_float_csv(fila, "tiros_bloqueados"),
                    recuperaciones=_float_csv(fila, "recuperaciones"),
                    atajadas=_float_csv(fila, "atajadas"),
                    goles_recibidos=_float_csv(fila, "goles_recibidos"),
                    vallas_invictas=_float_csv(fila, "vallas_invictas"),
                    tarjetas_amarillas=_int_csv(fila, "tarjetas_amarillas"),
                    tarjetas_rojas=_int_csv(fila, "tarjetas_rojas"),
                    fuente=fuente,
                )
            )
    return registros
