"""Ingesta RSS de medios deportivos chilenos y archivo append-only anti-*leakage*.

Implementa el capturador silencioso de Vía B:
    - Parsea feeds RSS 2.0 y Atom de medios deportivos chilenos usando biblioteca estándar.
    - Congela cada artículo con `published_at_utc` y `fetched_at_utc` en un archivo JSONL
      *append-only* (`ArchivoNoticiasJSONL`), garantizando que una nota ya capturada antes
      de un partido nunca sea sobrescrita por ediciones post-partido.
    - Etiqueta clubes mencionados contra `ingesta.catalogo` para facilitar el filtrado
      y auditar la asimetría mediática hacia los 3 clubes grandes.
"""

import argparse
import gzip
import hashlib
import html
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ingesta.catalogo import listar_clubes, normalizar_clave_equipo

_ATOM_NS: str = "{http://www.w3.org/2005/Atom}"
_DC_DATE_TAG: str = "{http://purl.org/dc/elements/1.1/}date"
_USER_AGENT: str = (
    "Mozilla/5.0 (compatible; futbol-cl-intel/0.1; +https://github.com/surzua/futbol-cl-intel)"
)
_TAG_HTML_RE = re.compile(r"<[^>]+>")
_UTM_PREFIXES = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid")

# Publirreportajes de casas de apuestas frecuentes en feeds RSS chilenos (ej. RedGol)
_PROMO_APUESTAS_RE = re.compile(
    r"\b("
    r"codigo promocional|codigo bonus|bono de bienvenida|como apostar|"
    r"guia del operador|codigos promocionales"
    r")\b",
    re.IGNORECASE,
)

# Desambiguación entre Everton de Viña del Mar (Chile) y Everton FC (Premier League)
_EVERTON_EXTRANJERO_RE = re.compile(
    r"\b("
    r"premier league|goodison|hill dickinson|fa cup|carabao cup|merseyside|"
    r"liverpool|inglaterra|ingles|inglesa|futbol ingles|manchester|"
    r"chelsea|arsenal|tottenham|newcastle|aston villa|west ham|fulham|"
    r"brighton|brentford|crystal palace|nottingham forest|wolves|"
    r"wolverhampton|bournemouth|leicester|southampton|ipswich"
    r")\b",
    re.IGNORECASE,
)
_EVERTON_CHILE_RE = re.compile(
    r"\b("
    r"vina del mar|sausalito|ruleter\w*|oro y cielo|primera division|"
    r"campeonato nacional|liga de primera|futbol chileno|anfp|copa chile"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class FuenteRSS:
    """Configuración de un feed RSS deportivo chileno."""

    nombre: str
    url: str
    habilitada: bool = True


FUENTES_RSS_CHILE_DEFAULT: tuple[FuenteRSS, ...] = (
    FuenteRSS(
        nombre="AlAireLibre",
        url="https://www.alairelibre.cl/feed/",
    ),
    FuenteRSS(
        nombre="AS Chile Fútbol",
        url="https://feeds.as.com/mrss-s/pages/as/site/chile.as.com/section/futbol/portada/",
    ),
    FuenteRSS(
        nombre="La Tercera El Deportivo",
        url="https://www.latercera.com/arc/outboundfeeds/rss/category/el-deportivo/?outputType=xml",
    ),
    FuenteRSS(
        nombre="RedGol",
        url="https://redgol.cl/rss/feed.xml",
    ),
    FuenteRSS(
        nombre="En Cancha",
        url="https://news.google.com/rss/search?q=site:encancha.cl+futbol+chileno&hl=es-419&gl=CL&ceid=CL:es-419",
    ),
    FuenteRSS(
        nombre="Emol Deportes",
        url="https://news.google.com/rss/search?q=site:emol.com/noticias/Deportes+futbol+chileno&hl=es-419&gl=CL&ceid=CL:es-419",
    ),
)


def canonicalizar_url(url: str) -> str:
    """Normaliza una URL removiendo parámetros de tracking (`utm_*`, `fbclid`, etc.)."""
    partes = urlsplit(url.strip())
    query_limpia = [
        (k, v)
        for k, v in parse_qsl(partes.query, keep_blank_values=False)
        if not k.casefold().startswith(_UTM_PREFIXES)
    ]
    return urlunsplit(
        (
            partes.scheme.casefold(),
            partes.netloc.casefold(),
            partes.path.rstrip("/") or "/",
            urlencode(query_limpia, doseq=True),
            "",
        )
    )


def calcular_item_id(source: str, url: str, title: str) -> str:
    """Genera un identificador SHA-256 determinista para deduplicación exacta en archivo raw."""
    url_norm = canonicalizar_url(url) if url.strip() else ""
    base = url_norm if url_norm else f"{source.casefold().strip()}::{title.casefold().strip()}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True, slots=True)
class RawNewsItem:
    """Artículo crudo capturado desde un feed RSS con timestamp de publicación UTC."""

    source: str
    url: str
    title: str
    summary: str
    published_at_utc: datetime
    fetched_at_utc: datetime | None = None
    item_id: str = ""
    clubes_detectados: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.published_at_utc.tzinfo is None or self.published_at_utc.utcoffset() is None:
            raise ValueError("published_at_utc debe incluir zona horaria (UTC estricto).")
        object.__setattr__(self, "published_at_utc", self.published_at_utc.astimezone(UTC))

        if self.fetched_at_utc is not None:
            if self.fetched_at_utc.tzinfo is None or self.fetched_at_utc.utcoffset() is None:
                raise ValueError("fetched_at_utc debe incluir zona horaria (UTC estricto).")
            object.__setattr__(self, "fetched_at_utc", self.fetched_at_utc.astimezone(UTC))

        if not self.item_id:
            object.__setattr__(
                self,
                "item_id",
                calcular_item_id(self.source, self.url, self.title),
            )

    def a_dict(self) -> dict[str, Any]:
        """Serializa el artículo a diccionario JSON-compatible."""
        return {
            "item_id": self.item_id,
            "source": self.source,
            "url": self.url,
            "title": self.title,
            "summary": self.summary,
            "published_at_utc": self.published_at_utc.isoformat(),
            "fetched_at_utc": (
                self.fetched_at_utc.isoformat() if self.fetched_at_utc is not None else None
            ),
            "clubes_detectados": list(self.clubes_detectados),
        }

    @classmethod
    def desde_dict(cls, data: dict[str, Any]) -> "RawNewsItem":
        """Reconstruye un `RawNewsItem` desde un registro JSONL."""
        pub = datetime.fromisoformat(str(data["published_at_utc"]))
        raw_fetched = data.get("fetched_at_utc")
        fetched = datetime.fromisoformat(str(raw_fetched)) if raw_fetched else None
        clubes = tuple(str(c) for c in (data.get("clubes_detectados") or ()))
        return cls(
            source=str(data["source"]),
            url=str(data["url"]),
            title=str(data["title"]),
            summary=str(data.get("summary", "")),
            published_at_utc=pub,
            fetched_at_utc=fetched,
            item_id=str(data.get("item_id", "")),
            clubes_detectados=clubes,
        )


class RSSConnector(Protocol):
    """Contrato base para ingesta de feeds RSS."""

    def fetch_latest(self) -> list[RawNewsItem]:
        """Obtiene los artículos recientes del feed."""
        ...


@dataclass(frozen=True, slots=True)
class ResultadoCapturaRSS:
    """Resumen de una ejecución de captura sobre múltiples fuentes RSS."""

    items: tuple[RawNewsItem, ...]
    conteo_por_fuente: dict[str, int]
    errores_por_fuente: dict[str, str]


def _construir_patrones_clubes() -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Compila patrones de coincidencia conservadores para etiquetar menciones de clubes."""
    # Excluir abreviaturas ambiguas o genéricas en noticias generales de deportes.
    alias_excluidos = {
        "cc",
        "uch",
        "ulc",
        "cda",
        "tino",
        "azules",
        "los azules",
        "celestes",
        "mineros",
        "los mineros",
        "arabes",
        "piratas",
        "los piratas",
        "potros",
        "pumas",
        "canarios",
        "los canarios",
        "decano",
        "diablos rojos",
        "granates",
    }
    patrones: list[tuple[str, re.Pattern[str]]] = []
    for club in listar_clubes():
        terminos: list[str] = []
        for raw in (club.nombre_oficial, *club.aliases):
            clave = normalizar_clave_equipo(raw)
            if not clave or clave in alias_excluidos:
                continue
            if len(clave) < 4 and clave not in {"la u", "uc"}:
                continue
            terminos.append(re.escape(clave))
        if terminos:
            # Ordenar de más largo a más corto para evitar coincidencias parciales
            terminos_unicos = sorted(set(terminos), key=len, reverse=True)
            regex = re.compile(r"\b(?:" + "|".join(terminos_unicos) + r")\b")
            patrones.append((club.nombre_oficial, regex))
    return tuple(patrones)


_PATRONES_CLUBES = _construir_patrones_clubes()


def detectar_clubes_en_texto(texto: str) -> tuple[str, ...]:
    """Detecta clubes chilenos del catálogo mencionados explícitamente en un texto."""
    clave_texto = normalizar_clave_equipo(texto)
    if not clave_texto:
        return ()
    if _PROMO_APUESTAS_RE.search(clave_texto):
        return ()

    es_everton_extranjero = bool(
        _EVERTON_EXTRANJERO_RE.search(clave_texto) and not _EVERTON_CHILE_RE.search(clave_texto)
    )

    encontrados: list[str] = []
    for nombre_oficial, patron in _PATRONES_CLUBES:
        if patron.search(clave_texto):
            if nombre_oficial == "Everton" and es_everton_extranjero:
                continue
            encontrados.append(nombre_oficial)
    return tuple(encontrados)


def es_articulo_promo_apuestas(title: str) -> bool:
    """True si el titular corresponde a un publirreportaje de códigos o casas de apuestas."""
    clave = normalizar_clave_equipo(title)
    return bool(clave and _PROMO_APUESTAS_RE.search(clave))


def _limpiar_html(texto: str | None) -> str:
    if not texto:
        return ""
    desescapado = html.unescape(texto)
    sin_tags = _TAG_HTML_RE.sub(" ", desescapado)
    return " ".join(sin_tags.split())


def _parsear_fecha_rss(raw_ts: str | None, fallback_utc: datetime) -> datetime:
    if not raw_ts or not raw_ts.strip():
        return fallback_utc

    limpia = raw_ts.strip()
    try:
        dt = parsedate_to_datetime(limpia)
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except (TypeError, ValueError):
        pass

    try:
        iso = limpia[:-1] + "+00:00" if limpia.endswith("Z") else limpia
        dt = datetime.fromisoformat(iso)
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        return fallback_utc


def parsear_feed_xml(
    xml_data: bytes | str,
    *,
    source: str,
    fetched_at_utc: datetime | None = None,
    detectar_clubes: bool = True,
) -> list[RawNewsItem]:
    """Parsea un feed RSS 2.0 o Atom a `list[RawNewsItem]` normalizados en UTC."""
    ahora_utc = (fetched_at_utc or datetime.now(UTC)).astimezone(UTC)
    raiz = (
        ET.fromstring(xml_data)
        if isinstance(xml_data, bytes)
        else ET.fromstring(xml_data.encode("utf-8"))
    )

    nodos_rss = raiz.findall(".//item")
    es_atom = False
    if nodos_rss:
        nodos = nodos_rss
    else:
        nodos = raiz.findall(f".//{_ATOM_NS}entry")
        es_atom = True

    articulos: list[RawNewsItem] = []
    vistos: set[str] = set()

    for nodo in nodos:
        if es_atom:
            title = _limpiar_html(nodo.findtext(f"{_ATOM_NS}title"))
            summary = _limpiar_html(
                nodo.findtext(f"{_ATOM_NS}summary") or nodo.findtext(f"{_ATOM_NS}content")
            )
            link_elem = nodo.find(f"{_ATOM_NS}link")
            url = link_elem.attrib.get("href", "").strip() if link_elem is not None else ""
            raw_pub = nodo.findtext(f"{_ATOM_NS}published") or nodo.findtext(f"{_ATOM_NS}updated")
        else:
            title = _limpiar_html(nodo.findtext("title"))
            summary = _limpiar_html(nodo.findtext("description"))
            url = (nodo.findtext("link") or "").strip()
            raw_pub = nodo.findtext("pubDate") or nodo.findtext(_DC_DATE_TAG)

        if not title or not url:
            continue
        if es_articulo_promo_apuestas(title):
            continue

        pub_utc = _parsear_fecha_rss(raw_pub, fallback_utc=ahora_utc)
        clubes = detectar_clubes_en_texto(f"{title} {summary}") if detectar_clubes else ()
        item = RawNewsItem(
            source=source,
            url=url,
            title=title,
            summary=summary,
            published_at_utc=pub_utc,
            fetched_at_utc=ahora_utc,
            clubes_detectados=clubes,
        )
        if item.item_id in vistos:
            continue
        vistos.add(item.item_id)
        articulos.append(item)

    articulos.sort(key=lambda it: (it.published_at_utc, it.item_id), reverse=True)
    return articulos


class HTTPFeedConnector:
    """Conector HTTP concreto para un único feed RSS/Atom."""

    def __init__(
        self,
        fuente: FuenteRSS,
        *,
        timeout_seconds: float = 12.0,
        detectar_clubes: bool = True,
    ) -> None:
        self.fuente = fuente
        self.timeout_seconds = float(timeout_seconds)
        self.detectar_clubes = bool(detectar_clubes)

    def fetch_latest(self) -> list[RawNewsItem]:
        """Descarga y parsea los artículos recientes del feed configurado."""
        req = urllib.request.Request(
            self.fuente.url,
            headers={
                "User-Agent": _USER_AGENT,
                "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
                "Accept-Encoding": "gzip",
            },
        )
        fetched_utc = datetime.now(UTC)
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
        return parsear_feed_xml(
            raw,
            source=self.fuente.nombre,
            fetched_at_utc=fetched_utc,
            detectar_clubes=self.detectar_clubes,
        )


class MultiFeedRSSCollector:
    """Colector tolerante a fallos sobre múltiples fuentes RSS deportivas chilenas."""

    def __init__(
        self,
        fuentes: Sequence[FuenteRSS] = FUENTES_RSS_CHILE_DEFAULT,
        *,
        timeout_seconds: float = 12.0,
        detectar_clubes: bool = True,
    ) -> None:
        self.fuentes = tuple(f for f in fuentes if f.habilitada)
        self.timeout_seconds = float(timeout_seconds)
        self.detectar_clubes = bool(detectar_clubes)

    def capturar(self) -> ResultadoCapturaRSS:
        """Captura todos los feeds habilitados aislando errores por fuente."""
        todos: dict[str, RawNewsItem] = {}
        conteos: dict[str, int] = {}
        errores: dict[str, str] = {}

        for fuente in self.fuentes:
            conector = HTTPFeedConnector(
                fuente,
                timeout_seconds=self.timeout_seconds,
                detectar_clubes=self.detectar_clubes,
            )
            try:
                articulos = conector.fetch_latest()
                conteos[fuente.nombre] = len(articulos)
                for art in articulos:
                    if art.item_id not in todos:
                        todos[art.item_id] = art
            except Exception as exc:  # noqa: BLE001
                conteos[fuente.nombre] = 0
                errores[fuente.nombre] = f"{type(exc).__name__}: {exc}"

        ordenados = tuple(
            sorted(todos.values(), key=lambda it: (it.published_at_utc, it.item_id), reverse=True)
        )
        return ResultadoCapturaRSS(
            items=ordenados,
            conteo_por_fuente=conteos,
            errores_por_fuente=errores,
        )


class ArchivoNoticiasJSONL:
    """Archivo *append-only* de artículos crudos con deduplicación exacta por `item_id`.

    Nunca sobrescribe artículos ya capturados, preservando el texto y timestamp previos
    al partido para evitar *data leakage* por ediciones posteriores en portales de noticias.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _ids_existentes(self) -> set[str]:
        if not self.path.is_file():
            return set()
        ids: set[str] = set()
        with self.path.open("r", encoding="utf-8") as fh:
            for linea in fh:
                linea = linea.strip()
                if not linea:
                    continue
                registro = json.loads(linea)
                item_id = registro.get("item_id")
                if item_id:
                    ids.add(str(item_id))
        return ids

    def append_items(self, items: Sequence[RawNewsItem]) -> int:
        """Agrega al final solo los artículos no registrados previamente; retorna cantidad nueva."""
        existentes = self._ids_existentes()
        nuevos: list[RawNewsItem] = []
        for item in items:
            if item.item_id in existentes:
                continue
            existentes.add(item.item_id)
            nuevos.append(item)

        if not nuevos:
            return 0

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for item in nuevos:
                fh.write(json.dumps(item.a_dict(), ensure_ascii=False) + "\n")
        return len(nuevos)

    def cargar_items(
        self,
        *,
        hasta_utc: datetime | None = None,
        club: str | None = None,
    ) -> list[RawNewsItem]:
        """Carga artículos archivados con filtro anti-*leakage* opcional por `hasta_utc`."""
        if not self.path.is_file():
            return []

        corte_utc: datetime | None = None
        if hasta_utc is not None:
            if hasta_utc.tzinfo is None or hasta_utc.utcoffset() is None:
                raise ValueError("hasta_utc debe incluir zona horaria (UTC estricto).")
            corte_utc = hasta_utc.astimezone(UTC)

        items: list[RawNewsItem] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for linea in fh:
                linea = linea.strip()
                if not linea:
                    continue
                item = RawNewsItem.desde_dict(json.loads(linea))
                if corte_utc is not None:
                    if item.published_at_utc > corte_utc:
                        continue
                    if item.fetched_at_utc is not None and item.fetched_at_utc > corte_utc:
                        continue
                if club is not None and club not in item.clubes_detectados:
                    continue
                items.append(item)

        items.sort(key=lambda it: (it.published_at_utc, it.item_id))
        return items


@dataclass(frozen=True, slots=True)
class SaludFuenteRSS:
    """Estado acumulado de salud operativa para un feed RSS."""

    fuente: str
    fallos_consecutivos: int
    ultimo_conteo: int
    ultimo_error: str | None = None
    ultima_ejecucion_utc: str | None = None


def actualizar_salud_feeds(
    resultado: ResultadoCapturaRSS,
    *,
    state_path: Path | None = None,
    umbral_alerta: int = 3,
    ahora_utc: datetime | None = None,
) -> tuple[dict[str, SaludFuenteRSS], list[str]]:
    """Actualiza contador persistente de fallos/ceros consecutivos por fuente RSS.

    Retorna `(estado_por_fuente, alertas)` donde `alertas` lista las fuentes que
    alcanzaron o superaron `umbral_alerta` ejecuciones seguidas con error o 0 ítems.
    """
    ref_iso = (ahora_utc or datetime.now(UTC)).astimezone(UTC).isoformat()
    previo: dict[str, dict[str, Any]] = {}
    if state_path is not None and state_path.is_file():
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("fuentes"), dict):
                previo = raw["fuentes"]
        except Exception:
            previo = {}

    estado: dict[str, SaludFuenteRSS] = {}
    alertas: list[str] = []

    for fuente, cnt in resultado.conteo_por_fuente.items():
        err = resultado.errores_por_fuente.get(fuente)
        fallo_actual = err is not None or cnt == 0
        prev_fallos = int(previo.get(fuente, {}).get("fallos_consecutivos", 0))
        nuevos_fallos = prev_fallos + 1 if fallo_actual else 0
        salud = SaludFuenteRSS(
            fuente=fuente,
            fallos_consecutivos=nuevos_fallos,
            ultimo_conteo=cnt,
            ultimo_error=err,
            ultima_ejecucion_utc=ref_iso,
        )
        estado[fuente] = salud
        if nuevos_fallos >= max(1, umbral_alerta):
            motivo = err or "0 ítems devueltos"
            alertas.append(f"{fuente}: {nuevos_fallos} corridas consecutivas con falla ({motivo})")

    if state_path is not None:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at_utc": ref_iso,
            "umbral_alerta": umbral_alerta,
            "fuentes": {
                k: {
                    "fallos_consecutivos": v.fallos_consecutivos,
                    "ultimo_conteo": v.ultimo_conteo,
                    "ultimo_error": v.ultimo_error,
                    "ultima_ejecucion_utc": v.ultima_ejecucion_utc,
                }
                for k, v in sorted(estado.items())
            },
        }
        state_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return estado, alertas


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Captura feeds RSS deportivos chilenos en archivo append-only JSONL."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/rss/noticias_raw.jsonl"),
        help="Ruta del archivo JSONL append-only de artículos crudos.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=12.0,
        help="Timeout HTTP por fuente en segundos.",
    )
    parser.add_argument(
        "--health-state",
        type=Path,
        default=None,
        help="Ruta opcional JSON para rastrear fallos/ceros consecutivos por fuente RSS.",
    )
    parser.add_argument(
        "--alert-threshold",
        type=int,
        default=3,
        help="Fallos/ceros consecutivos por fuente para emitir alerta de salud (default: 3).",
    )
    args = parser.parse_args()

    colector = MultiFeedRSSCollector(timeout_seconds=args.timeout)
    resultado = colector.capturar()
    archivo = ArchivoNoticiasJSONL(args.output)
    nuevos = archivo.append_items(resultado.items)

    print(f"Artículos capturados (únicos en corrida): {len(resultado.items)}")
    print(f"Nuevos agregados a {args.output}: {nuevos}")
    print("\nPor fuente:")
    for fuente, cnt in resultado.conteo_por_fuente.items():
        err = resultado.errores_por_fuente.get(fuente)
        sufijo = f" [ERROR: {err}]" if err else ""
        print(f"  - {fuente}: {cnt}{sufijo}")

    if args.health_state is not None:
        _, alertas = actualizar_salud_feeds(
            resultado,
            state_path=args.health_state,
            umbral_alerta=args.alert_threshold,
        )
        if alertas:
            print("\n⚠️ ALERTA SALUD RSS:")
            for alerta in alertas:
                print(f"  - {alerta}")

    menciones = Counter(club for it in resultado.items for club in it.clubes_detectados)
    if menciones:
        print("\nTop menciones de clubes chilenos detectados:")
        for club, cnt in menciones.most_common(10):
            print(f"  - {club}: {cnt}")


if __name__ == "__main__":
    _cli()
