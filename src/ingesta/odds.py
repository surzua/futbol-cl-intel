"""Conectores y persistencia de cuotas 1X2 pre-partido y de cierre (Benchmark de mercado).

Implementa el soporte de cuotas decimales 1X2 para la Primera División de Chile:
    - Contratos Pydantic inmutables (`CuotaBookmaker1X2`, `CuotaPartido1X2`) con
      normalización contra `ingesta.catalogo` y timestamps UTC estrictos.
    - `TheOddsAPIConnector`: conector a The Odds API v4 (`soccer_chile_campeonato`,
      mercado `h2h`, múltiples casas EU/UK/US incluyendo Pinnacle cuando existe).
    - `ESPNOddsConnector`: conector gratuito (sin API key) al endpoint de cuotas de
      ESPN (`sports.core.api.espn.com` y `summary` de `soccer/chi.1`), útil tanto
      para captura pre-partido *shadow mode* como para enriquecimiento histórico
      2022–2026.
    - `FallbackOddsConnector`: combina fuentes en prioridad (The Odds API → ESPN) con
      degradación elegante ante errores HTTP o cuotas faltantes.
    - Persistencia *append-only* en JSONL (`anexar_cuota_jsonl`, `cargar_cuotas_jsonl`),
      selección de cuota de cierre anti-*leakage* (`seleccionar_cuota_cierre`) y
      enriquecimiento de `RegistroPartido` (`enriquecer_partidos_con_cuotas`).

Uso CLI:
    uv run python -m ingesta.odds --backfill-espn --seasons 2022 2023 2024 2025 2026
    uv run python -m ingesta.odds --fetch-upcoming
"""

import argparse
import gzip
import json
import logging
import math
import os
import statistics
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from evaluacion.metricas import MetodoDevig, calcular_margen_cuotas, remover_vig_1x2
from features.schemas import HorizonteSnapshot
from ingesta.catalogo import buscar_equipo, normalizar_clave_equipo, normalizar_nombre_equipo
from ingesta.stats import ESPNChileConnector, PartidoProgramado, RegistroPartido

logger = logging.getLogger(__name__)

THE_ODDS_API_BASE_URL: str = "https://api.the-odds-api.com/v4/sports"
THE_ODDS_API_SPORT_KEY_DEFAULT: str = "soccer_chile_campeonato"
THE_ODDS_API_REGIONS_DEFAULT: str = "eu,uk,us"
ESPN_CORE_ODDS_URL_TEMPLATE: str = (
    "https://sports.core.api.espn.com/v2/sports/soccer/leagues/chi.1/"
    "events/{event_id}/competitions/{event_id}/odds"
)
_USER_AGENT: str = "futbol-cl-intel/0.1 (+https://github.com/surzua/futbol-cl-intel)"

DEFAULT_ODDS_SHADOW_PATH = Path("data/processed/cuotas_shadow.jsonl")
DEFAULT_HISTORICAL_ODDS_PATH = Path("data/raw/odds/espn_chi1_odds.jsonl")
DEFAULT_ESPN_CACHE_DIR = Path("data/raw/espn")

MIN_OVERROUND_VALIDO: float = -0.05
MAX_OVERROUND_VALIDO: float = 0.30
TOLERANCIA_EMPAREJAMIENTO_HORAS_DEFAULT: float = 24.0
_BOOKMAKERS_SHARP: frozenset[str] = frozenset({"pinnacle", "betfair_ex_eu", "betfair_ex_uk"})
_PREFIJOS_FAMILIA_BOOKMAKER: tuple[tuple[str, str], ...] = (
    ("caesars", "caesars"),
    ("draftkings", "draftkings"),
    ("betfair", "betfair"),
    ("bet365", "bet365"),
    ("bet_365", "bet365"),
    ("espn_bet", "espn_bet"),
    ("espnbet", "espn_bet"),
    ("fanduel", "fanduel"),
    ("unibet", "unibet"),
    ("pointsbet", "pointsbet"),
    ("pinnacle", "pinnacle"),
)


class EstrategiaConsenso(StrEnum):
    """Método de agregación de cuotas decimales 1X2 entre casas de apuestas."""

    MEDIANA = "mediana"
    PINNACLE_O_MEDIANA = "pinnacle_o_mediana"
    MENOR_VIG = "menor_vig"


class OddsConnector(Protocol):
    """Contrato para conectores de cuotas pre-partido 1X2."""

    def fetch_odds_for_fixtures(
        self,
        fixtures: Sequence[PartidoProgramado],
        *,
        ahora_utc: datetime | None = None,
    ) -> dict[str, "CuotaPartido1X2"]:
        """Retorna un mapa `match_id -> CuotaPartido1X2` para los fixtures consultados."""
        ...


class CuotaBookmaker1X2(BaseModel):
    """Cotización decimal 1X2 de una casa de apuestas individual."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    bookmaker_key: str = Field(min_length=1, description="Identificador normalizado de la casa.")
    bookmaker_name: str = Field(min_length=1, description="Nombre legible de la casa de apuestas.")
    odds_h: float = Field(gt=1.0, description="Cuota decimal victoria local (1).")
    odds_d: float = Field(gt=1.0, description="Cuota decimal empate (X).")
    odds_a: float = Field(gt=1.0, description="Cuota decimal victoria visita (2).")
    updated_at_utc: AwareDatetime | None = Field(
        default=None,
        description="Última actualización reportada por la casa (UTC).",
    )

    @field_validator("updated_at_utc")
    @classmethod
    def _normalizar_utc(cls, value: datetime | None) -> datetime | None:
        return value.astimezone(UTC) if value is not None else None

    @property
    def cuotas_1x2(self) -> tuple[float, float, float]:
        """Retorna la tupla `(odds_h, odds_d, odds_a)`."""
        return (self.odds_h, self.odds_d, self.odds_a)

    @property
    def margen_vig(self) -> float:
        """Retorna el overround implícito (`sum(1 / o_i) - 1`)."""
        return calcular_margen_cuotas(self.cuotas_1x2)


class CuotaPartido1X2(BaseModel):
    """Snapshot inmutable de cuotas 1X2 normalizadas y agregadas para un partido."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    match_id: str | None = Field(
        default=None,
        description="Identificador canónico del partido (`ESPN-CHI1-...`) tras emparejamiento.",
    )
    event_id: str | None = Field(
        default=None,
        description="Identificador externo del evento (ESPN event_id o The Odds API id).",
    )
    home_team: str = Field(min_length=1, description="Nombre canónico del equipo local.")
    away_team: str = Field(min_length=1, description="Nombre canónico del equipo visitante.")
    kickoff_ts: AwareDatetime = Field(description="Timestamp UTC del pitazo inicial.")
    captured_at_utc: AwareDatetime = Field(
        description="Timestamp UTC en que se congelaron las cuotas (anti-leakage).",
    )
    horizonte: HorizonteSnapshot | None = Field(
        default=None,
        description="Horizonte shadow asociado (`T-24h` o `T-45m`), o `None` si es histórico.",
    )
    fuente: str = Field(
        min_length=1,
        description="Origen de los datos (`the_odds_api`, `espn_core`, `espn_summary`, `csv`).",
    )
    cuotas_consenso_1x2: tuple[float, float, float] = Field(
        description="Cuotas decimales 1X2 agregadas `(local, empate, visita)`.",
    )
    n_bookmakers: int = Field(ge=1, description="Cantidad de casas válidas agregadas.")
    bookmakers: tuple[CuotaBookmaker1X2, ...] = Field(
        default=(),
        description="Detalle auditable por casa de apuestas.",
    )
    es_cierre_historico: bool = Field(
        default=False,
        description="True si proviene de backfill histórico de cuotas de cierre.",
    )

    @field_validator("kickoff_ts", "captured_at_utc")
    @classmethod
    def _normalizar_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @field_validator("cuotas_consenso_1x2")
    @classmethod
    def _validar_cuotas(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        o_h, o_d, o_a = (float(value[0]), float(value[1]), float(value[2]))
        if not all(math.isfinite(c) and c > 1.0 for c in (o_h, o_d, o_a)):
            raise ValueError(f"Todas las cuotas 1X2 deben ser finitas y > 1.0; recibido {value}.")
        return (o_h, o_d, o_a)

    @model_validator(mode="after")
    def _validar_equipos_distintos(self) -> "CuotaPartido1X2":
        if self.home_team == self.away_team:
            raise ValueError(f"Un equipo no puede jugar contra sí mismo: {self.home_team!r}.")
        return self

    @property
    def es_pre_partido(self) -> bool:
        """True si la captura ocurrió estrictamente antes del pitazo inicial."""
        return self.captured_at_utc < self.kickoff_ts

    @property
    def margen_vig(self) -> float:
        """Retorna el margen implícito (*overround*) de las cuotas de consenso."""
        return calcular_margen_cuotas(self.cuotas_consenso_1x2)

    def probs_devig(
        self,
        metodo: MetodoDevig | str = MetodoDevig.POTENCIA,
    ) -> tuple[float, float, float]:
        """Convierte las cuotas de consenso a probabilidades justas sin margen."""
        return remover_vig_1x2(self.cuotas_consenso_1x2, metodo=metodo)

    def con_contexto_shadow(
        self,
        *,
        match_id: str | None = None,
        event_id: str | None = None,
        horizonte: HorizonteSnapshot | None = None,
        captured_at_utc: datetime | None = None,
    ) -> "CuotaPartido1X2":
        """Retorna una copia inmutable enriquecida con metadatos del corte *shadow mode*."""
        updates: dict[str, Any] = {}
        if match_id is not None:
            updates["match_id"] = match_id
        if event_id is not None:
            updates["event_id"] = event_id
        if horizonte is not None:
            updates["horizonte"] = horizonte
        if captured_at_utc is not None:
            updates["captured_at_utc"] = captured_at_utc.astimezone(UTC)
        return self.model_copy(update=updates)


@dataclass(frozen=True, slots=True)
class ResumenBackfillCuotas:
    """Resumen de una corrida de backfill histórico de cuotas desde ESPN."""

    total_partidos: int
    ya_existentes: int
    consultados: int
    nuevos_guardados: int
    sin_cuotas: int
    errores: int
    output_path: Path


def _cargar_dotenv_si_existe(path: Path = Path(".env")) -> None:
    """Carga variables `KEY=VALUE` desde `.env` sin sobrescribir `os.environ`."""
    if not path.is_file():
        return
    for linea in path.read_text(encoding="utf-8").splitlines():
        texto = linea.strip()
        if not texto or texto.startswith("#") or "=" not in texto:
            continue
        clave, valor = texto.split("=", 1)
        clave = clave.strip()
        valor = valor.strip().strip('"').strip("'")
        if clave and valor and clave not in os.environ:
            os.environ[clave] = valor


def _parsear_iso_utc(raw: str | None) -> datetime | None:
    if raw is None or not str(raw).strip():
        return None
    norm = str(raw).strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _normalizar_nombre_seguro(nombre: str, *, estricto: bool = False) -> str:
    if estricto:
        return normalizar_nombre_equipo(nombre)
    club = buscar_equipo(nombre)
    return club.nombre_oficial if club is not None else nombre.strip()


def _normalizar_bookmaker_key(nombre: str) -> str:
    clave = normalizar_clave_equipo(nombre).replace(" ", "_")
    return clave or "desconocido"


def american_a_decimal(valor: float | int | str) -> float:
    """Convierte cuota americana (`-205`, `+140`, `'EVEN'`) a cuota decimal (> 1.0)."""
    if isinstance(valor, str):
        texto = valor.strip().upper()
        if not texto:
            raise ValueError("Cuota americana vacía.")
        if texto in {"EVEN", "EV", "PK", "PICK"}:
            return 2.0
        ml = float(texto)
    else:
        ml = float(valor)

    if not math.isfinite(ml) or ml == 0.0:
        raise ValueError(f"Moneyline americano inválido: {valor!r}.")
    dec = 1.0 + ml / 100.0 if ml > 0.0 else 1.0 + 100.0 / abs(ml)
    if not math.isfinite(dec) or dec <= 1.0:
        raise ValueError(f"Cuota decimal resultante inválida ({dec}) para moneyline={valor!r}.")
    return dec


def _es_triplete_cuotas_valido(
    cuotas: tuple[float, float, float],
    *,
    min_overround: float = MIN_OVERROUND_VALIDO,
    max_overround: float = MAX_OVERROUND_VALIDO,
) -> bool:
    if not all(math.isfinite(c) and c > 1.0 for c in cuotas):
        return False
    vig = calcular_margen_cuotas(cuotas)
    return min_overround <= vig <= max_overround


def familia_bookmaker(bookmaker_key: str) -> str:
    """Agrupa clones regionales o legados bajo una sola familia de operador.

    Evita que múltiples estados de una misma casa (ej. `caesars_sportsbook_nj`,
    `caesars_sportsbook_colorado`, `caesars_sportsbook_tennessee`) o versiones legadas
    (`draftkings_old` + `draftkings`) reciban votos múltiples en el consenso.
    """
    clave = _normalizar_bookmaker_key(bookmaker_key)
    for prefijo, familia in _PREFIJOS_FAMILIA_BOOKMAKER:
        if clave == prefijo or clave.startswith(f"{prefijo}_"):
            return familia
    return clave


def deduplicar_bookmakers_por_familia(
    bookmakers: Sequence[CuotaBookmaker1X2],
) -> list[CuotaBookmaker1X2]:
    """Retiene un único representante por familia de operador (priorizando menor margen *vig*)."""
    mejor_por_familia: dict[str, CuotaBookmaker1X2] = {}
    orden_familias: list[str] = []
    for bm in bookmakers:
        fam = familia_bookmaker(bm.bookmaker_key)
        actual = mejor_por_familia.get(fam)
        if actual is None:
            mejor_por_familia[fam] = bm
            orden_familias.append(fam)
        else:
            # Preferir menor overround (y versión no-legada en empate)
            es_old_bm = "old" in bm.bookmaker_key
            es_old_act = "old" in actual.bookmaker_key
            if (es_old_bm, abs(bm.margen_vig)) < (es_old_act, abs(actual.margen_vig)):
                mejor_por_familia[fam] = bm
    return [mejor_por_familia[fam] for fam in orden_familias]


def agregar_cuotas_consenso(
    bookmakers: Sequence[CuotaBookmaker1X2],
    *,
    estrategia: EstrategiaConsenso | str = EstrategiaConsenso.MEDIANA,
    deduplicar_familias: bool = True,
) -> tuple[float, float, float]:
    """Agrega múltiples casas en un único triplete 1X2 robusto a outliers y clones estatales."""
    if not bookmakers:
        raise ValueError("Se requiere al menos una casa de apuestas para calcular consenso.")

    unicas = (
        deduplicar_bookmakers_por_familia(bookmakers) if deduplicar_familias else list(bookmakers)
    )
    estrategia_enum = EstrategiaConsenso(estrategia)
    if estrategia_enum == EstrategiaConsenso.PINNACLE_O_MEDIANA:
        for bm in unicas:
            if bm.bookmaker_key in _BOOKMAKERS_SHARP:
                return bm.cuotas_1x2
    elif estrategia_enum == EstrategiaConsenso.MENOR_VIG:
        mejor = min(unicas, key=lambda b: abs(b.margen_vig))
        return mejor.cuotas_1x2

    o_h = float(statistics.median(bm.odds_h for bm in unicas))
    o_d = float(statistics.median(bm.odds_d for bm in unicas))
    o_a = float(statistics.median(bm.odds_a for bm in unicas))
    return (round(o_h, 4), round(o_d, 4), round(o_a, 4))


def _extraer_triplete_item_espn(item: Mapping[str, Any]) -> tuple[float, float, float] | None:
    """Extrae `(odds_h, odds_d, odds_a)` decimales desde un bloque de proveedor ESPN."""
    # 1. Bloque `moneyline.{home,draw,away}.close.odds` (formato DraftKings/ESPN BET 2026+)
    ml_block = item.get("moneyline")
    if isinstance(ml_block, Mapping):
        raw_h = (ml_block.get("home") or {}).get("close", {}).get("odds")
        raw_d = (ml_block.get("draw") or {}).get("close", {}).get("odds")
        raw_a = (ml_block.get("away") or {}).get("close", {}).get("odds")
        if raw_h is not None and raw_d is not None and raw_a is not None:
            try:
                triplete = (
                    american_a_decimal(raw_h),
                    american_a_decimal(raw_d),
                    american_a_decimal(raw_a),
                )
            except ValueError:
                triplete = None
            if triplete is not None and _es_triplete_cuotas_valido(triplete):
                return triplete

    # 2. Campos `homeTeamOdds.moneyLine`, `drawOdds.moneyLine`, `awayTeamOdds.moneyLine`
    home_odds = item.get("homeTeamOdds")
    draw_odds = item.get("drawOdds")
    away_odds = item.get("awayTeamOdds")
    if (
        isinstance(home_odds, Mapping)
        and isinstance(draw_odds, Mapping)
        and isinstance(away_odds, Mapping)
    ):
        raw_h = home_odds.get("moneyLine")
        raw_d = draw_odds.get("moneyLine")
        raw_a = away_odds.get("moneyLine")
        if raw_h is not None and raw_d is not None and raw_a is not None:
            try:
                triplete = (
                    american_a_decimal(raw_h),
                    american_a_decimal(raw_d),
                    american_a_decimal(raw_a),
                )
            except ValueError:
                triplete = None
            if triplete is not None and _es_triplete_cuotas_valido(triplete):
                return triplete

    return None


def parsear_cuotas_espn(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    match_id: str | None,
    event_id: str | None,
    home_team: str,
    away_team: str,
    kickoff_ts: datetime,
    captured_at_utc: datetime,
    horizonte: HorizonteSnapshot | None = None,
    fuente: str = "espn_core",
    estrategia: EstrategiaConsenso | str = EstrategiaConsenso.MEDIANA,
    es_cierre_historico: bool = False,
    estricto_catalogo: bool = False,
) -> CuotaPartido1X2 | None:
    """Parsea cuotas 1X2 desde ESPN Core (`items`) o ESPN Summary (`pickcenter` / `odds`)."""
    items: list[Mapping[str, Any]] = []
    if isinstance(payload, Mapping):
        if isinstance(payload.get("items"), list):
            items.extend(it for it in payload["items"] if isinstance(it, Mapping))
        else:
            if isinstance(payload.get("pickcenter"), list):
                items.extend(it for it in payload["pickcenter"] if isinstance(it, Mapping))
            if isinstance(payload.get("odds"), list):
                items.extend(it for it in payload["odds"] if isinstance(it, Mapping))
    else:
        items.extend(it for it in payload if isinstance(it, Mapping))

    if not items:
        return None

    bookmakers_por_clave: dict[str, CuotaBookmaker1X2] = {}
    for item in items:
        prov_obj = item.get("provider")
        prov_name = (
            str(prov_obj.get("name", "")).strip()
            if isinstance(prov_obj, Mapping)
            else "ESPN Consensus"
        )
        if not prov_name:
            prov_name = "ESPN Consensus"
        # Descartar feeds etiquetados explícitamente como Live Odds para evitar sesgo in-play.
        if "live" in prov_name.casefold():
            continue

        triplete = _extraer_triplete_item_espn(item)
        if triplete is None:
            continue

        bm_key = _normalizar_bookmaker_key(prov_name)
        if bm_key in bookmakers_por_clave:
            continue
        bookmakers_por_clave[bm_key] = CuotaBookmaker1X2(
            bookmaker_key=bm_key,
            bookmaker_name=prov_name,
            odds_h=round(triplete[0], 4),
            odds_d=round(triplete[1], 4),
            odds_a=round(triplete[2], 4),
        )

    if not bookmakers_por_clave:
        return None

    lista_bm = tuple(deduplicar_bookmakers_por_familia(list(bookmakers_por_clave.values())))
    consenso = agregar_cuotas_consenso(lista_bm, estrategia=estrategia, deduplicar_familias=False)
    if not _es_triplete_cuotas_valido(consenso):
        return None

    return CuotaPartido1X2(
        match_id=match_id,
        event_id=event_id,
        home_team=_normalizar_nombre_seguro(home_team, estricto=estricto_catalogo),
        away_team=_normalizar_nombre_seguro(away_team, estricto=estricto_catalogo),
        kickoff_ts=kickoff_ts.astimezone(UTC),
        captured_at_utc=captured_at_utc.astimezone(UTC),
        horizonte=horizonte,
        fuente=fuente,
        cuotas_consenso_1x2=consenso,
        n_bookmakers=len(lista_bm),
        bookmakers=lista_bm,
        es_cierre_historico=es_cierre_historico,
    )


def _extraer_bookmaker_the_odds_api(
    bm_raw: Mapping[str, Any],
    *,
    home_raw: str,
    away_raw: str,
    home_canon: str,
    away_canon: str,
) -> CuotaBookmaker1X2 | None:
    bm_key = str(bm_raw.get("key", "")).strip()
    bm_title = str(bm_raw.get("title", "")).strip() or bm_key
    if not bm_key:
        return None

    markets = bm_raw.get("markets")
    if not isinstance(markets, list):
        return None

    h2h = next(
        (m for m in markets if isinstance(m, Mapping) and str(m.get("key", "")).lower() == "h2h"),
        None,
    )
    if h2h is None:
        return None

    outcomes = h2h.get("outcomes")
    if not isinstance(outcomes, list):
        return None

    clave_h_raw = normalizar_clave_equipo(home_raw)
    clave_a_raw = normalizar_clave_equipo(away_raw)
    clave_h_canon = normalizar_clave_equipo(home_canon)
    clave_a_canon = normalizar_clave_equipo(away_canon)

    odds_h: float | None = None
    odds_d: float | None = None
    odds_a: float | None = None

    for out in outcomes:
        if not isinstance(out, Mapping):
            continue
        nombre = str(out.get("name", "")).strip()
        precio = out.get("price")
        if not nombre or precio is None:
            continue
        try:
            precio_f = float(precio)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(precio_f) or precio_f <= 1.0:
            continue

        clave = normalizar_clave_equipo(nombre)
        if clave in {"draw", "empate", "tie", "x"}:
            odds_d = precio_f
            continue

        club_out = buscar_equipo(nombre)
        clave_club = normalizar_clave_equipo(club_out.nombre_oficial) if club_out else clave

        if clave in {clave_h_raw, clave_h_canon} or clave_club == clave_h_canon:
            odds_h = precio_f
        elif clave in {clave_a_raw, clave_a_canon} or clave_club == clave_a_canon:
            odds_a = precio_f

    if odds_h is None or odds_d is None or odds_a is None:
        return None
    if not _es_triplete_cuotas_valido((odds_h, odds_d, odds_a)):
        return None

    updated = _parsear_iso_utc(h2h.get("last_update") or bm_raw.get("last_update"))
    return CuotaBookmaker1X2(
        bookmaker_key=bm_key.casefold(),
        bookmaker_name=bm_title,
        odds_h=round(odds_h, 4),
        odds_d=round(odds_d, 4),
        odds_a=round(odds_a, 4),
        updated_at_utc=updated,
    )


def parsear_eventos_the_odds_api(
    payload: Sequence[Mapping[str, Any]],
    *,
    captured_at_utc: datetime,
    estrategia: EstrategiaConsenso | str = EstrategiaConsenso.PINNACLE_O_MEDIANA,
    estricto_catalogo: bool = False,
) -> list[CuotaPartido1X2]:
    """Parsea la respuesta JSON de `/v4/sports/{sport}/odds/` (mercado `h2h`)."""
    ref_utc = captured_at_utc.astimezone(UTC)
    resultados: list[CuotaPartido1X2] = []

    for ev in payload:
        if not isinstance(ev, Mapping):
            continue
        commence_ts = _parsear_iso_utc(ev.get("commence_time"))
        home_raw = str(ev.get("home_team", "")).strip()
        away_raw = str(ev.get("away_team", "")).strip()
        if commence_ts is None or not home_raw or not away_raw:
            continue

        home_canon = _normalizar_nombre_seguro(home_raw, estricto=estricto_catalogo)
        away_canon = _normalizar_nombre_seguro(away_raw, estricto=estricto_catalogo)
        if home_canon == away_canon:
            continue

        raw_bms = ev.get("bookmakers")
        if not isinstance(raw_bms, list):
            continue

        bookmakers: list[CuotaBookmaker1X2] = []
        vistos: set[str] = set()
        for bm_raw in raw_bms:
            if not isinstance(bm_raw, Mapping):
                continue
            bm = _extraer_bookmaker_the_odds_api(
                bm_raw,
                home_raw=home_raw,
                away_raw=away_raw,
                home_canon=home_canon,
                away_canon=away_canon,
            )
            if bm is not None and bm.bookmaker_key not in vistos:
                vistos.add(bm.bookmaker_key)
                bookmakers.append(bm)

        if not bookmakers:
            continue

        consenso = agregar_cuotas_consenso(bookmakers, estrategia=estrategia)
        if not _es_triplete_cuotas_valido(consenso):
            continue

        ev_id = str(ev.get("id", "")).strip() or None
        resultados.append(
            CuotaPartido1X2(
                match_id=None,
                event_id=ev_id,
                home_team=home_canon,
                away_team=away_canon,
                kickoff_ts=commence_ts,
                captured_at_utc=ref_utc,
                horizonte=None,
                fuente="the_odds_api",
                cuotas_consenso_1x2=consenso,
                n_bookmakers=len(bookmakers),
                bookmakers=tuple(bookmakers),
            )
        )

    resultados.sort(key=lambda c: (c.kickoff_ts, c.home_team, c.away_team))
    return resultados


def emparejar_cuotas_con_fixtures(
    cuotas: Sequence[CuotaPartido1X2],
    fixtures: Sequence[PartidoProgramado],
    *,
    tolerancia_horas: float = TOLERANCIA_EMPAREJAMIENTO_HORAS_DEFAULT,
) -> dict[str, CuotaPartido1X2]:
    """Empareja cuotas normalizadas contra `PartidoProgramado` por equipos + cercanía de kickoff."""
    if tolerancia_horas < 0.0:
        raise ValueError("tolerancia_horas debe ser >= 0.")
    tolerancia_seg = tolerancia_horas * 3600.0

    # Índice directo por match_id o event_id cuando ya vienen informados
    por_match_id = {c.match_id: c for c in cuotas if c.match_id}
    por_event_id = {c.event_id: c for c in cuotas if c.event_id}

    emparejadas: dict[str, CuotaPartido1X2] = {}
    for fx in fixtures:
        directa = por_match_id.get(fx.match_id) or por_event_id.get(fx.event_id)
        if directa is not None:
            emparejadas[fx.match_id] = directa.con_contexto_shadow(
                match_id=fx.match_id,
                event_id=fx.event_id,
            )
            continue

        mejor: CuotaPartido1X2 | None = None
        mejor_diff = float("inf")
        for cuota in cuotas:
            if cuota.home_team != fx.home_team or cuota.away_team != fx.away_team:
                continue
            diff = abs((cuota.kickoff_ts - fx.kickoff_ts).total_seconds())
            if diff <= tolerancia_seg and diff < mejor_diff:
                mejor = cuota
                mejor_diff = diff

        if mejor is not None:
            emparejadas[fx.match_id] = mejor.con_contexto_shadow(
                match_id=fx.match_id,
                event_id=fx.event_id,
            )

    return emparejadas


def _descargar_json_http(
    url: str,
    *,
    timeout_seconds: float = 20.0,
) -> tuple[Any, Mapping[str, str]]:
    req = urllib.request.Request(
        url,
        headers={
            "Accept-Encoding": "gzip",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        headers = {k.lower(): v for k, v in resp.headers.items()}
    return json.loads(raw.decode("utf-8")), headers


class TheOddsAPIConnector:
    """Conector de cuotas 1X2 pre-partido vía The Odds API v4 (`soccer_chile_campeonato`)."""

    def __init__(
        self,
        *,
        api_key: str,
        sport_key: str = THE_ODDS_API_SPORT_KEY_DEFAULT,
        regions: str = THE_ODDS_API_REGIONS_DEFAULT,
        estrategia: EstrategiaConsenso | str = EstrategiaConsenso.PINNACLE_O_MEDIANA,
        timeout_seconds: float = 20.0,
        tolerancia_horas: float = TOLERANCIA_EMPAREJAMIENTO_HORAS_DEFAULT,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key de The Odds API debe ser una cadena no vacía.")
        self.api_key = api_key.strip()
        self.sport_key = sport_key.strip()
        self.regions = regions.strip()
        self.estrategia = EstrategiaConsenso(estrategia)
        self.timeout_seconds = float(timeout_seconds)
        self.tolerancia_horas = float(tolerancia_horas)
        self.requests_remaining: int | None = None
        self.requests_used: int | None = None

    def fetch_market_odds(
        self,
        *,
        ahora_utc: datetime | None = None,
    ) -> list[CuotaPartido1X2]:
        """Descarga todas las cuotas 1X2 activas para Primera División desde The Odds API."""
        ref_utc = (ahora_utc or datetime.now(UTC)).astimezone(UTC)
        query = urllib.parse.urlencode(
            {
                "apiKey": self.api_key,
                "regions": self.regions,
                "markets": "h2h",
                "oddsFormat": "decimal",
                "dateFormat": "iso",
            }
        )
        url = f"{THE_ODDS_API_BASE_URL}/{self.sport_key}/odds/?{query}"
        payload, headers = _descargar_json_http(url, timeout_seconds=self.timeout_seconds)

        rem = headers.get("x-requests-remaining")
        used = headers.get("x-requests-used")
        if rem is not None and rem.isdigit():
            self.requests_remaining = int(rem)
        if used is not None and used.isdigit():
            self.requests_used = int(used)
        if self.requests_remaining is not None:
            logger.info(
                "The Odds API (%s): requests_used=%s, requests_remaining=%s",
                self.sport_key,
                self.requests_used,
                self.requests_remaining,
            )

        if not isinstance(payload, list):
            return []
        return parsear_eventos_the_odds_api(
            payload,
            captured_at_utc=ref_utc,
            estrategia=self.estrategia,
        )

    def fetch_odds_for_fixtures(
        self,
        fixtures: Sequence[PartidoProgramado],
        *,
        ahora_utc: datetime | None = None,
    ) -> dict[str, CuotaPartido1X2]:
        """Consulta The Odds API una sola vez por ciclo y empareja contra `fixtures`."""
        if not fixtures:
            return {}
        cuotas = self.fetch_market_odds(ahora_utc=ahora_utc)
        return emparejar_cuotas_con_fixtures(
            cuotas,
            fixtures,
            tolerancia_horas=self.tolerancia_horas,
        )


class ESPNOddsConnector:
    """Conector gratuito (sin API key) a cuotas 1X2 de ESPN Core (`soccer/chi.1`)."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 15.0,
        estrategia: EstrategiaConsenso | str = EstrategiaConsenso.MEDIANA,
    ) -> None:
        self.timeout_seconds = float(timeout_seconds)
        self.estrategia = EstrategiaConsenso(estrategia)

    def _descargar_core_odds(self, event_id: str) -> dict[str, Any]:
        limpio = event_id.strip()
        if not limpio:
            raise ValueError("event_id debe ser una cadena no vacía.")
        url = ESPN_CORE_ODDS_URL_TEMPLATE.format(event_id=urllib.parse.quote(limpio, safe=""))
        payload, _ = _descargar_json_http(url, timeout_seconds=self.timeout_seconds)
        return payload if isinstance(payload, dict) else {}

    def fetch_event_odds(
        self,
        *,
        event_id: str,
        match_id: str,
        home_team: str,
        away_team: str,
        kickoff_ts: datetime,
        captured_at_utc: datetime,
        horizonte: HorizonteSnapshot | None = None,
        es_cierre_historico: bool = False,
    ) -> CuotaPartido1X2 | None:
        """Consulta y normaliza las cuotas 1X2 de ESPN Core para un `event_id`."""
        payload = self._descargar_core_odds(event_id)
        return parsear_cuotas_espn(
            payload,
            match_id=match_id,
            event_id=event_id,
            home_team=home_team,
            away_team=away_team,
            kickoff_ts=kickoff_ts,
            captured_at_utc=captured_at_utc,
            horizonte=horizonte,
            fuente="espn_core",
            estrategia=self.estrategia,
            es_cierre_historico=es_cierre_historico,
        )

    def fetch_odds_for_fixtures(
        self,
        fixtures: Sequence[PartidoProgramado],
        *,
        ahora_utc: datetime | None = None,
    ) -> dict[str, CuotaPartido1X2]:
        """Consulta ESPN Core Odds para cada fixture programado."""
        if not fixtures:
            return {}
        ref_utc = (ahora_utc or datetime.now(UTC)).astimezone(UTC)
        resultados: dict[str, CuotaPartido1X2] = {}
        for fx in fixtures:
            try:
                cuota = self.fetch_event_odds(
                    event_id=fx.event_id,
                    match_id=fx.match_id,
                    home_team=fx.home_team,
                    away_team=fx.away_team,
                    kickoff_ts=fx.kickoff_ts,
                    captured_at_utc=ref_utc,
                )
            except Exception as exc:
                logger.warning(
                    "No se pudieron obtener cuotas ESPN para %s (event_id=%s): %s",
                    fx.match_id,
                    fx.event_id,
                    exc,
                )
                continue
            if cuota is not None:
                resultados[fx.match_id] = cuota
        return resultados


class FallbackOddsConnector:
    """Ejecuta una cadena priorizada de conectores de cuotas con degradación segura."""

    def __init__(self, conectores: Sequence[OddsConnector]) -> None:
        if not conectores:
            raise ValueError("FallbackOddsConnector requiere al menos un conector.")
        self.conectores: tuple[OddsConnector, ...] = tuple(conectores)

    def fetch_odds_for_fixtures(
        self,
        fixtures: Sequence[PartidoProgramado],
        *,
        ahora_utc: datetime | None = None,
    ) -> dict[str, CuotaPartido1X2]:
        """Consulta conectores en orden solo para fixtures aún sin cuota."""
        if not fixtures:
            return {}
        acumuladas: dict[str, CuotaPartido1X2] = {}
        faltantes = list(fixtures)

        for conector in self.conectores:
            if not faltantes:
                break
            try:
                lote = conector.fetch_odds_for_fixtures(faltantes, ahora_utc=ahora_utc)
            except Exception as exc:
                logger.warning(
                    "Conector de cuotas %s falló; continuando con fallback: %s",
                    type(conector).__name__,
                    exc,
                )
                continue
            for match_id, cuota in lote.items():
                if match_id not in acumuladas:
                    acumuladas[match_id] = cuota
            faltantes = [fx for fx in faltantes if fx.match_id not in acumuladas]

        return acumuladas


def construir_conector_cuotas_default(
    *,
    timeout_seconds: float = 15.0,
    the_odds_api_key: str | None = None,
    incluir_espn_fallback: bool = True,
) -> OddsConnector:
    """Construye el conector por defecto: The Odds API (si hay key) → ESPN Core (gratis)."""
    _cargar_dotenv_si_existe()
    api_key = (
        the_odds_api_key
        if the_odds_api_key is not None
        else os.environ.get("THE_ODDS_API_KEY", "").strip()
    )
    sport_key = (
        os.environ.get("THE_ODDS_API_SPORT_KEY", "").strip() or THE_ODDS_API_SPORT_KEY_DEFAULT
    )
    regions = os.environ.get("THE_ODDS_API_REGIONS", "").strip() or THE_ODDS_API_REGIONS_DEFAULT

    conectores: list[OddsConnector] = []
    if api_key:
        conectores.append(
            TheOddsAPIConnector(
                api_key=api_key,
                sport_key=sport_key,
                regions=regions,
                timeout_seconds=timeout_seconds,
            )
        )
    if incluir_espn_fallback or not conectores:
        conectores.append(ESPNOddsConnector(timeout_seconds=timeout_seconds))

    if len(conectores) == 1:
        return conectores[0]
    return FallbackOddsConnector(conectores)


def anexar_cuota_jsonl(path: Path, cuota: CuotaPartido1X2) -> Path:
    """Persiste una captura de cuotas en formato JSONL *append-only*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(cuota.model_dump_json() + "\n")
    return path


def cargar_cuotas_jsonl(path: Path) -> list[CuotaPartido1X2]:
    """Carga cuotas congeladas o históricas desde JSONL; retorna lista vacía si no existe."""
    if not path.is_file():
        return []
    cuotas: list[CuotaPartido1X2] = []
    with path.open("r", encoding="utf-8") as fh:
        for num_linea, linea in enumerate(fh, start=1):
            texto = linea.strip()
            if not texto:
                continue
            try:
                cuotas.append(CuotaPartido1X2.model_validate_json(texto))
            except Exception as exc:
                logger.warning("Línea %d inválida en %s omitida: %s", num_linea, path, exc)
    return cuotas


def seleccionar_cuota_cierre(
    cuotas: Sequence[CuotaPartido1X2],
    *,
    strict_pre_kickoff: bool = True,
) -> dict[str, CuotaPartido1X2]:
    """Selecciona por `match_id` la mejor cuota de cierre pre-partido (anti-*leakage*).

    Reglas de desempate por partido:
        1. Descarta capturas posteriores al kickoff si `strict_pre_kickoff=True`.
        2. Prioriza horizonte `T-45m` (cierre) sobre `T-24h` o sin horizonte.
        3. Ante igual prioridad, toma la captura más cercana al kickoff (`captured_at_utc` mayor).
    """
    prioridad_horizonte = {
        HorizonteSnapshot.T_45M: 2,
        None: 1,
        HorizonteSnapshot.T_24H: 0,
    }
    mejores: dict[str, CuotaPartido1X2] = {}
    for cuota in cuotas:
        if not cuota.match_id:
            continue
        if strict_pre_kickoff and not cuota.es_pre_partido:
            continue

        actual = mejores.get(cuota.match_id)
        if actual is None:
            mejores[cuota.match_id] = cuota
            continue

        clave_nueva = (
            prioridad_horizonte.get(cuota.horizonte, 0),
            cuota.captured_at_utc,
            cuota.n_bookmakers,
        )
        clave_actual = (
            prioridad_horizonte.get(actual.horizonte, 0),
            actual.captured_at_utc,
            actual.n_bookmakers,
        )
        if clave_nueva > clave_actual:
            mejores[cuota.match_id] = cuota

    return mejores


def enriquecer_partidos_con_cuotas(
    partidos: Sequence[RegistroPartido],
    cuotas: Mapping[str, CuotaPartido1X2] | Sequence[CuotaPartido1X2],
    *,
    sobrescribir: bool = False,
    tolerancia_horas: float = TOLERANCIA_EMPAREJAMIENTO_HORAS_DEFAULT,
    strict_pre_kickoff: bool = True,
    recalcular_consenso_familias: bool = True,
) -> list[RegistroPartido]:
    """Inyecta `cuotas_1x2` en `RegistroPartido` emparejando por `match_id` o `(equipos, fecha)`."""
    lista_cuotas: list[CuotaPartido1X2]
    if isinstance(cuotas, Mapping):
        por_match = {
            mid: c for mid, c in cuotas.items() if not strict_pre_kickoff or c.es_pre_partido
        }
        lista_cuotas = list(por_match.values())
    else:
        lista_cuotas = [c for c in cuotas if not strict_pre_kickoff or c.es_pre_partido]
        por_match = seleccionar_cuota_cierre(lista_cuotas, strict_pre_kickoff=strict_pre_kickoff)

    tolerancia_seg = tolerancia_horas * 3600.0
    enriquecidos: list[RegistroPartido] = []

    for partido in partidos:
        if partido.cuotas_1x2 is not None and not sobrescribir:
            enriquecidos.append(partido)
            continue

        cuota = por_match.get(partido.match_id)
        if cuota is None:
            mejor: CuotaPartido1X2 | None = None
            mejor_diff = float("inf")
            for cand in lista_cuotas:
                if cand.home_team != partido.home_team or cand.away_team != partido.away_team:
                    continue
                diff = abs((cand.kickoff_ts - partido.fecha_utc).total_seconds())
                if diff <= tolerancia_seg and diff < mejor_diff:
                    mejor = cand
                    mejor_diff = diff
            cuota = mejor

        if cuota is not None:
            cuotas_finales = (
                agregar_cuotas_consenso(
                    cuota.bookmakers,
                    estrategia=EstrategiaConsenso.MEDIANA,
                    deduplicar_familias=True,
                )
                if (recalcular_consenso_familias and cuota.bookmakers)
                else cuota.cuotas_consenso_1x2
            )
            enriquecidos.append(replace(partido, cuotas_1x2=cuotas_finales))
        else:
            enriquecidos.append(partido)

    return enriquecidos


def extraer_event_id_desde_match_id(match_id: str) -> str | None:
    """Extrae el `event_id` numérico de ESPN desde un `match_id` (`ESPN-CHI1-YYYY-<id>`)."""
    partes = match_id.strip().split("-")
    if len(partes) >= 4 and partes[0] == "ESPN" and partes[-1].isdigit():
        return partes[-1]
    return None


def backfill_cuotas_espn(
    partidos: Sequence[RegistroPartido],
    *,
    output_path: Path = DEFAULT_HISTORICAL_ODDS_PATH,
    connector: ESPNOddsConnector | None = None,
    max_workers: int = 8,
    timeout_seconds: float = 15.0,
) -> ResumenBackfillCuotas:
    """Descarga cuotas de cierre históricas de ESPN Core en forma incremental (reanudable)."""
    if max_workers < 1:
        raise ValueError("max_workers debe ser >= 1.")

    existentes = {c.match_id for c in cargar_cuotas_jsonl(output_path) if c.match_id}
    pendientes: list[tuple[RegistroPartido, str]] = []
    for p in partidos:
        if p.match_id in existentes:
            continue
        ev_id = extraer_event_id_desde_match_id(p.match_id)
        if ev_id is not None:
            pendientes.append((p, ev_id))

    conn = connector or ESPNOddsConnector(timeout_seconds=timeout_seconds)
    nuevos = 0
    sin_cuotas = 0
    errores = 0

    def _tarea(item: tuple[RegistroPartido, str]) -> tuple[str, CuotaPartido1X2 | None, str | None]:
        partido, ev_id = item
        try:
            cuota = conn.fetch_event_odds(
                event_id=ev_id,
                match_id=partido.match_id,
                home_team=partido.home_team,
                away_team=partido.away_team,
                kickoff_ts=partido.fecha_utc,
                captured_at_utc=partido.fecha_utc - timedelta(minutes=1),
                horizonte=None,
                es_cierre_historico=True,
            )
            return (partido.match_id, cuota, None)
        except Exception as exc:
            return (partido.match_id, None, str(exc))

    if pendientes:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with (
            ThreadPoolExecutor(max_workers=max_workers) as executor,
            output_path.open("a", encoding="utf-8") as fh,
        ):
            futuros = [executor.submit(_tarea, item) for item in pendientes]
            for fut in as_completed(futuros):
                match_id, cuota, err = fut.result()
                if err is not None:
                    errores += 1
                    logger.warning("Error descargando cuotas ESPN para %s: %s", match_id, err)
                elif cuota is None:
                    sin_cuotas += 1
                else:
                    fh.write(cuota.model_dump_json() + "\n")
                    fh.flush()
                    nuevos += 1

    return ResumenBackfillCuotas(
        total_partidos=len(partidos),
        ya_existentes=len(partidos) - len(pendientes),
        consultados=len(pendientes),
        nuevos_guardados=nuevos,
        sin_cuotas=sin_cuotas,
        errores=errores,
        output_path=output_path,
    )


def _construir_parser_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ingesta.odds",
        description="Conector de cuotas 1X2 pre-partido y backfill histórico (Chile).",
    )
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument(
        "--backfill-espn",
        action="store_true",
        help="Descarga cuotas históricas de cierre desde ESPN Core para las temporadas indicadas.",
    )
    grupo.add_argument(
        "--fetch-upcoming",
        action="store_true",
        help="Consulta cuotas 1X2 en vivo para próximos partidos programados.",
    )
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=[2022, 2023, 2024, 2025, 2026],
        help="Temporadas para `--backfill-espn` (default: 2022 2023 2024 2025 2026).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_ESPN_CACHE_DIR,
        help=f"Directorio de caché de partidos ESPN (default: {DEFAULT_ESPN_CACHE_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Archivo JSONL de salida (default según modo).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Hilos concurrentes para `--backfill-espn` (default: 8).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Timeout HTTP en segundos (default: 15).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para `python -m ingesta.odds`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _construir_parser_cli().parse_args(argv)

    if args.backfill_espn:
        out_path = args.output or DEFAULT_HISTORICAL_ODDS_PATH
        espn = ESPNChileConnector(cache_dir=args.cache_dir, timeout_seconds=args.timeout)
        partidos = espn.fetch_multi_season_records(args.seasons, usar_cache=True)
        resumen = backfill_cuotas_espn(
            partidos,
            output_path=out_path,
            max_workers=args.max_workers,
            timeout_seconds=args.timeout,
        )
        print(
            f"Backfill ESPN finalizado -> {resumen.output_path}\n"
            f"  Total partidos : {resumen.total_partidos}\n"
            f"  Ya existentes  : {resumen.ya_existentes}\n"
            f"  Consultados    : {resumen.consultados}\n"
            f"  Nuevos         : {resumen.nuevos_guardados}\n"
            f"  Sin cuotas     : {resumen.sin_cuotas}\n"
            f"  Errores        : {resumen.errores}"
        )
        return 0 if resumen.errores == 0 else 1

    espn = ESPNChileConnector(cache_dir=args.cache_dir, timeout_seconds=args.timeout)
    fixtures = espn.fetch_upcoming_fixtures(usar_cache=False)
    conector = construir_conector_cuotas_default(timeout_seconds=args.timeout)
    cuotas = conector.fetch_odds_for_fixtures(fixtures)
    out_path = args.output
    print(f"Fixtures próximos: {len(fixtures)} | Cuotas 1X2 capturadas: {len(cuotas)}")
    for fx in fixtures:
        cuota = cuotas.get(fx.match_id)
        if cuota is None:
            print(f"  - {fx.match_id} | {fx.home_team} vs {fx.away_team} | sin cuotas")
            continue
        o_h, o_d, o_a = cuota.cuotas_consenso_1x2
        p_h, p_d, p_a = cuota.probs_devig(MetodoDevig.POTENCIA)
        print(
            f"  - {fx.match_id} | {fx.home_team} vs {fx.away_team} | "
            f"cuotas=({o_h:.2f}, {o_d:.2f}, {o_a:.2f}) | "
            f"devig=({p_h:.3f}, {p_d:.3f}, {p_a:.3f}) | "
            f"vig={cuota.margen_vig * 100:.2f}% | {cuota.fuente} (n={cuota.n_bookmakers})"
        )
        if out_path is not None:
            anexar_cuota_jsonl(out_path, cuota)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
