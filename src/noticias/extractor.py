"""Extractor estructurado de eventos deportivos desde noticias crudas vía LLM.

Diseñado bajo los principios de `docs/IDEA_PROYECTO.md`:
    - **Sin análisis de sentimiento genérico ni clickbait**: solo extrae eventos discretos
      validados estrictamente contra `NewsEvent` (`CategoriaEvento`).
    - **Pre-filtro determinista local (`es_articulo_relevante`)**: descarta artículos antiguos
      (`max_antiguedad_dias`), notas de apuestas/promos/femenino, notas sin clubes chilenos o
      sin señales de lesión/suspensión/rotación/DT/conflicto antes de gastar tokens de LLM.
    - **Procesamiento incremental con cursor (`ArchivoEstadoExtractor`)**: recuerda los
      `item_id` ya evaluados para no pagar dos veces por el mismo artículo, y fusiona eventos
      nuevos con `eventos_deduplicados.jsonl` para habilitar confirmación multi-fuente
      (`c_e = 1`) entre corridas sucesivas.
    - **Agnóstico de proveedor LLM**: soporta OpenAI-compatible y Gemini mediante `LLMClient`
      usando biblioteca estándar (`urllib.request`), más inyección directa de clientes para
      tests 100% deterministas y offline.
    - **Timestamps y fuentes anclados al artículo original**: el LLM nunca puede inventar
      fechas ni múltiples fuentes; la confirmación (`c_e = 1`) emerge en `deduplicador.py`.
"""

import argparse
import json
import os
import re
import unicodedata
import urllib.request
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ingesta.catalogo import buscar_equipo
from ingesta.rss import ArchivoNoticiasJSONL, RawNewsItem, detectar_clubes_en_texto
from noticias.deduplicador import VENTANA_HORAS_DEFAULT, deduplicar_eventos
from noticias.schemas import CategoriaEvento, NewsEvent

MAX_ANTIGUEDAD_DIAS_DEFAULT: float = 14.0

_BLOQUE_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

# Palabras clave de señal discreta por dominio (evita llamar al LLM en notas irrelevantes).
_KEYWORDS_SENAL_RE = re.compile(
    r"\b("
    r"lesion\w*|desgarr\w*|esguinc\w*|fractur\w*|molestia\w*|operad[oa]s?|operaron|cirugia\w*|"
    r"bajas?|descartad[oa]s?|en duda|duda fisica|parte medico|recuperad[oa]s?|alta medica|"
    r"suspendid[oa]s?|suspension\w*|expulsad[oa]s?|tarjeta roja|roja directa|"
    r"acumulacion de amarillas|quinta amarilla|tribunal de disciplina|castig\w*|"
    r"rotacion\w*|equipo alternativo|equipo mixto|suplentes|dosific\w*|guarda\w* titulares|"
    r"cuidar titulares|probable formacion|formacion titular|posible oncena|oncena titular|"
    r"lista de citados|citados para|"
    r"despid\w*|cesad[oa]s?|renunci\w*|interin[oa]s?|nuevo tecnico|nuevo dt|"
    r"cambio de dt|cuerpo tecnico|sale del banco|"
    r"desvincul\w+\s+(?:al\s+|del\s+)?(?:dt|tecnico|entrenador|cuerpo tecnico)|"
    r"sueldos impagos|atraso salarial|quiebre|camarin|conflicto|crisis institucional|"
    r"paro|huelga|sifup"
    r")\b",
    re.IGNORECASE,
)

# Patrones de ruido frecuentes en titulares (publirreportajes de apuestas, femenino, efemérides).
_RUIDO_TITULO_RE = re.compile(
    r"\b("
    r"codigo promocional|codigo bonus|bono de bienvenida|como apostar|"
    r"guia del operador|apuestas|pronosticos?|femenin[oa]|"
    r"a \d+ anos de|hace \d+ anos"
    r")\b",
    re.IGNORECASE,
)


class ConfiguracionLLMError(RuntimeError):
    """Error lanzado cuando faltan credenciales o configuración de proveedor LLM."""


class EventoExtraidoLLM(BaseModel):
    """Contrato intermedio estricto que debe emitir el modelo LLM para cada evento."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    categoria: CategoriaEvento
    equipo: str = Field(min_length=1)
    jugador: str | None = None
    p_ausencia: float = Field(ge=0.0, le=1.0)
    fuente_oficial: bool = False
    resumen: str = Field(min_length=1, max_length=500)


class RespuestaExtraccionLLM(BaseModel):
    """Contenedor raíz JSON exigido al LLM."""

    model_config = ConfigDict(extra="forbid")

    eventos: list[EventoExtraidoLLM] = Field(default_factory=list)


class LLMClient(Protocol):
    """Interfaz mínima para proveedores LLM con salida JSON estructurada."""

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        """Retorna una cadena JSON que sigue `json_schema`."""
        ...


@dataclass(slots=True)
class EstadoExtractor:
    """Cursor persistente de artículos ya evaluados por el extractor incremental."""

    processed_item_ids: set[str] = field(default_factory=set)
    updated_at_utc: datetime | None = None
    total_llm_calls: int = 0
    total_eventos_extraidos: int = 0

    def a_dict(self) -> dict[str, Any]:
        """Serializa el estado en JSON determinista (IDs ordenados para diffs limpios)."""
        return {
            "updated_at_utc": (
                self.updated_at_utc.astimezone(UTC).isoformat()
                if self.updated_at_utc is not None
                else None
            ),
            "total_processed": len(self.processed_item_ids),
            "total_llm_calls": self.total_llm_calls,
            "total_eventos_extraidos": self.total_eventos_extraidos,
            "processed_item_ids": sorted(self.processed_item_ids),
        }

    @classmethod
    def desde_dict(cls, data: dict[str, Any]) -> "EstadoExtractor":
        """Reconstruye un `EstadoExtractor` desde JSON persistido."""
        raw_ts = data.get("updated_at_utc")
        updated_at = datetime.fromisoformat(raw_ts).astimezone(UTC) if raw_ts else None
        ids = {str(item_id) for item_id in data.get("processed_item_ids", ()) if str(item_id)}
        return cls(
            processed_item_ids=ids,
            updated_at_utc=updated_at,
            total_llm_calls=int(data.get("total_llm_calls", 0)),
            total_eventos_extraidos=int(data.get("total_eventos_extraidos", 0)),
        )


class ArchivoEstadoExtractor:
    """Persistencia JSON del cursor incremental (`extractor_state.json`)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def cargar(self) -> EstadoExtractor:
        """Carga el estado persistido o retorna un estado vacío si aún no existe."""
        if not self.path.is_file():
            return EstadoExtractor()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return EstadoExtractor.desde_dict(data)

    def guardar(self, estado: EstadoExtractor) -> None:
        """Guarda el estado actualizado en disco con formato estable."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(estado.a_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


class ArchivoEventosJSONL:
    """Persistencia JSONL de eventos estructurados `NewsEvent`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def cargar(self) -> list[NewsEvent]:
        """Carga eventos existentes desde disco; retorna lista vacía si no existe el archivo."""
        if not self.path.is_file():
            return []
        eventos: list[NewsEvent] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for linea in fh:
                linea = linea.strip()
                if not linea:
                    continue
                eventos.append(NewsEvent.model_validate_json(linea))
        return eventos

    def guardar(self, eventos: Sequence[NewsEvent]) -> None:
        """Sobrescribe el archivo JSONL con la lista deduplicada y ordenada de eventos."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as fh:
            for ev in eventos:
                fh.write(ev.model_dump_json() + "\n")


@dataclass(frozen=True, slots=True)
class ResultadoExtraccionIncremental:
    """Resumen trazable de una corrida incremental del extractor LLM."""

    total_articulos_raw: int
    articulos_nuevos: int
    candidatos_nuevos: int
    descartados_prefiltro: int
    llamadas_llm: int
    eventos_extraidos_corrida: int
    eventos_totales_deduplicados: int
    eventos_confirmados: int
    pendientes_por_limite: int
    errores_por_item: dict[str, str]
    eventos: tuple[NewsEvent, ...]


def _normalizar_para_prefiltro(texto: str) -> str:
    descompuesto = unicodedata.normalize("NFKD", texto)
    return "".join(ch for ch in descompuesto if not unicodedata.combining(ch))


def _cargar_dotenv_si_existe(path: Path = Path(".env")) -> None:
    """Carga pares KEY=VALUE desde `.env` sin sobrescribir variables ya presentes."""
    if not path.is_file():
        return
    for linea in path.read_text(encoding="utf-8").splitlines():
        limpia = linea.strip()
        if not limpia or limpia.startswith("#") or "=" not in limpia:
            continue
        clave, valor = limpia.split("=", 1)
        clave = clave.strip()
        valor = valor.strip().strip('"').strip("'")
        if clave and valor and clave not in os.environ:
            os.environ[clave] = valor


def es_articulo_vigente(
    articulo: RawNewsItem,
    *,
    max_antiguedad_dias: float | None = MAX_ANTIGUEDAD_DIAS_DEFAULT,
    referencia_utc: datetime | None = None,
) -> bool:
    """Retorna True si el artículo no excede `max_antiguedad_dias` al momento de captura/corte.

    Usa `referencia_utc` si se entrega; en su defecto usa `articulo.fetched_at_utc` para
    mantener determinismo total y evitar depender del reloj del sistema en tests/replays.
    """
    if max_antiguedad_dias is None:
        return True
    if max_antiguedad_dias < 0.0:
        raise ValueError(f"max_antiguedad_dias debe ser >= 0; recibido {max_antiguedad_dias}.")

    if referencia_utc is not None:
        if referencia_utc.tzinfo is None or referencia_utc.utcoffset() is None:
            raise ValueError("referencia_utc debe incluir zona horaria (UTC estricto).")
        ref = referencia_utc.astimezone(UTC)
    else:
        ref = articulo.fetched_at_utc

    if ref is None:
        return True

    edad_dias = (ref - articulo.published_at_utc).total_seconds() / 86400.0
    return edad_dias <= max_antiguedad_dias


def es_articulo_relevante(
    articulo: RawNewsItem,
    *,
    max_antiguedad_dias: float | None = MAX_ANTIGUEDAD_DIAS_DEFAULT,
    referencia_utc: datetime | None = None,
) -> bool:
    """Pre-filtro barato: vigente, sin ruido promocional, con club chileno y señal discreta."""
    if not es_articulo_vigente(
        articulo,
        max_antiguedad_dias=max_antiguedad_dias,
        referencia_utc=referencia_utc,
    ):
        return False

    titulo_norm = _normalizar_para_prefiltro(articulo.title)
    if _RUIDO_TITULO_RE.search(titulo_norm):
        return False

    texto = f"{articulo.title} {articulo.summary}"
    clubes = articulo.clubes_detectados or detectar_clubes_en_texto(texto)
    if not clubes:
        return False
    return bool(_KEYWORDS_SENAL_RE.search(_normalizar_para_prefiltro(texto)))


def filtrar_articulos_relevantes(
    articulos: Sequence[RawNewsItem],
    *,
    max_antiguedad_dias: float | None = MAX_ANTIGUEDAD_DIAS_DEFAULT,
    referencia_utc: datetime | None = None,
) -> list[RawNewsItem]:
    """Filtra una colección de `RawNewsItem` reteniendo solo candidatos relevantes para el LLM."""
    return [
        art
        for art in articulos
        if es_articulo_relevante(
            art,
            max_antiguedad_dias=max_antiguedad_dias,
            referencia_utc=referencia_utc,
        )
    ]


def construir_prompt_extraccion(articulo: RawNewsItem) -> tuple[str, str]:
    """Construye `(system_prompt, user_prompt)` estrictos para extracción a `NewsEvent`."""
    system_prompt = (
        "Eres un analista de datos deportivos especializado en la Primera División de Chile.\n"
        "Extrae ÚNICAMENTE eventos discretos factuales que afecten el próximo partido oficial "
        "de un club de la Primera División chilena.\n"
        "Categorías permitidas (taxonomía cerrada):\n"
        "- baja_fisica: jugador descartado por lesión confirmada (p_ausencia ≈ 0.90–1.0).\n"
        "- duda_fisica: jugador con molestia física o evaluación pendiente "
        "(p_ausencia ≈ 0.35–0.65).\n"
        "- suspension: jugador suspendido por amarillas, roja o tribunal (p_ausencia = 1.0).\n"
        "- rotacion_copa: DT guarda titulares o usa equipo alternativo por copa "
        "(p_ausencia = 0.0 si es grupal).\n"
        "- cambio_dt: despido, renuncia o debut reciente de DT/interino (p_ausencia = 0.0).\n"
        "- conflicto_institucional: sueldos impagos, quiebre de camarín o paro "
        "(p_ausencia = 0.0).\n\n"
        "Reglas estrictas:\n"
        "1. IGNORA rumores de fichajes, nostalgia histórica, opinión, clickbait, selección "
        "nacional y ligas extranjeras (ej. Everton de Inglaterra).\n"
        '2. Si no hay eventos factuales relevantes, responde exactamente {"eventos": []}.\n'
        "3. `fuente_oficial` solo es true si el texto cita comunicado o conferencia oficial "
        "del club o ANFP.\n"
        "4. Responde SOLO con JSON válido conforme al esquema solicitado."
    )
    clubes_hint = ", ".join(articulo.clubes_detectados) if articulo.clubes_detectados else "ninguno"
    user_prompt = (
        f"Fuente: {articulo.source}\n"
        f"Fecha publicación UTC: {articulo.published_at_utc.isoformat()}\n"
        f"Clubes detectados (referencia): {clubes_hint}\n"
        f"Titular: {articulo.title}\n"
        f"Resumen: {articulo.summary}\n"
    )
    return system_prompt, user_prompt


def _limpiar_json_crudo(raw_text: str) -> str:
    limpio = raw_text.strip()
    match = _BLOQUE_JSON_RE.search(limpio)
    if match:
        return match.group(1).strip()
    return limpio


def parsear_respuesta_llm(
    raw_json: str,
    articulo: RawNewsItem,
    *,
    solo_clubes_catalogo: bool = True,
) -> list[NewsEvent]:
    """Valida la salida JSON del LLM y la convierte a `list[NewsEvent]` anclados al artículo."""
    json_limpio = _limpiar_json_crudo(raw_json)
    respuesta = RespuestaExtraccionLLM.model_validate_json(json_limpio)

    eventos: list[NewsEvent] = []
    for item in respuesta.eventos:
        club = buscar_equipo(item.equipo)
        if club is None:
            if solo_clubes_catalogo:
                continue
            nombre_equipo = item.equipo
        else:
            nombre_equipo = club.nombre_oficial

        eventos.append(
            NewsEvent(
                categoria=item.categoria,
                equipo=nombre_equipo,
                jugador=item.jugador,
                p_ausencia=item.p_ausencia,
                fuentes=[articulo.source],
                fuente_oficial=item.fuente_oficial,
                timestamp_utc=articulo.published_at_utc,
                resumen=item.resumen,
            )
        )
    return eventos


def adaptar_schema_gemini(json_schema: dict[str, Any]) -> dict[str, Any]:
    """Convierte un JSON Schema de Pydantic v2 al subconjunto OpenAPI aceptado por Gemini."""
    defs: dict[str, Any] = json_schema.get("$defs", {})

    def _convertir(nodo: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in nodo:
            ref_name = nodo["$ref"].rsplit("/", 1)[-1]
            return _convertir(defs[ref_name])

        if "anyOf" in nodo:
            variantes = nodo["anyOf"]
            no_nulos = [v for v in variantes if v.get("type") != "null"]
            tiene_nulo = any(v.get("type") == "null" for v in variantes)
            base = _convertir(no_nulos[0]) if no_nulos else {"type": "string"}
            if tiene_nulo:
                base["nullable"] = True
            if "description" in nodo and "description" not in base:
                base["description"] = nodo["description"]
            return base

        resultado: dict[str, Any] = {}
        for clave in ("type", "description", "enum", "minimum", "maximum"):
            if clave in nodo:
                resultado[clave] = nodo[clave]

        if nodo.get("type") == "object" or "properties" in nodo:
            resultado["type"] = "object"
            props = nodo.get("properties", {})
            resultado["properties"] = {k: _convertir(v) for k, v in props.items()}
            if "required" in nodo:
                resultado["required"] = list(nodo["required"])
        elif nodo.get("type") == "array" or "items" in nodo:
            resultado["type"] = "array"
            if "items" in nodo:
                resultado["items"] = _convertir(nodo["items"])

        return resultado

    return _convertir(json_schema)


class OpenAICompatibleClient:
    """Cliente HTTP liviano para endpoints compatibles con OpenAI Chat Completions."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = float(timeout_seconds)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "extraccion_eventos_futbol_cl",
                    "strict": False,
                    "schema": json_schema,
                },
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])


class GeminiClient:
    """Cliente HTTP liviano para Google Gemini API (`generateContent` en modo JSON)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = float(timeout_seconds)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": adaptar_schema_gemini(json_schema),
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["candidates"][0]["content"]["parts"][0]["text"])


def crear_cliente_llm_desde_env() -> LLMClient:
    """Construye un `LLMClient` desde `LLM_PROVIDER`, `LLM_API_KEY` y `LLM_MODEL`."""
    provider = os.environ.get("LLM_PROVIDER", "gemini").strip().casefold()
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()

    if not api_key:
        raise ConfiguracionLLMError(
            "Falta la variable de entorno LLM_API_KEY. "
            "Configura `.env` (ver `.env.example`) o inyecta un `LLMClient` explícito."
        )

    if provider == "gemini":
        return GeminiClient(api_key=api_key, model=model or "gemini-2.5-flash")
    if provider in {"openai", "openai_compatible"}:
        base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").strip()
        return OpenAICompatibleClient(
            api_key=api_key,
            model=model or "gpt-4o-mini",
            base_url=base_url,
        )
    raise ConfiguracionLLMError(
        f"Proveedor LLM no soportado: {provider!r}. Usa 'gemini' u 'openai'."
    )


def extraer_eventos(
    articulo: RawNewsItem,
    *,
    cliente: LLMClient | None = None,
    aplicar_prefiltro: bool = True,
    solo_clubes_catalogo: bool = True,
    max_antiguedad_dias: float | None = MAX_ANTIGUEDAD_DIAS_DEFAULT,
    referencia_utc: datetime | None = None,
) -> list[NewsEvent]:
    """Extrae eventos discretos validados contra `NewsEvent` desde un artículo crudo."""
    if aplicar_prefiltro and not es_articulo_relevante(
        articulo,
        max_antiguedad_dias=max_antiguedad_dias,
        referencia_utc=referencia_utc,
    ):
        return []

    cliente_activo = cliente if cliente is not None else crear_cliente_llm_desde_env()
    system_prompt, user_prompt = construir_prompt_extraccion(articulo)
    schema = RespuestaExtraccionLLM.model_json_schema()
    raw_json = cliente_activo.complete_json(system_prompt, user_prompt, schema)
    return parsear_respuesta_llm(
        raw_json,
        articulo,
        solo_clubes_catalogo=solo_clubes_catalogo,
    )


def extraer_y_deduplicar_lote(
    articulos: Sequence[RawNewsItem],
    *,
    cliente: LLMClient | None = None,
    aplicar_prefiltro: bool = True,
    solo_clubes_catalogo: bool = True,
    ventana_horas: float = VENTANA_HORAS_DEFAULT,
    max_antiguedad_dias: float | None = MAX_ANTIGUEDAD_DIAS_DEFAULT,
    referencia_utc: datetime | None = None,
) -> list[NewsEvent]:
    """Ejecuta extracción estructurada sobre un lote y fusiona fuentes independientes."""
    candidatos = (
        filtrar_articulos_relevantes(
            articulos,
            max_antiguedad_dias=max_antiguedad_dias,
            referencia_utc=referencia_utc,
        )
        if aplicar_prefiltro
        else list(articulos)
    )
    if not candidatos:
        return []

    cliente_activo = cliente if cliente is not None else crear_cliente_llm_desde_env()
    eventos_brutos: list[NewsEvent] = []
    for art in candidatos:
        eventos_brutos.extend(
            extraer_eventos(
                art,
                cliente=cliente_activo,
                aplicar_prefiltro=False,
                solo_clubes_catalogo=solo_clubes_catalogo,
            )
        )
    return deduplicar_eventos(eventos_brutos, ventana_horas=ventana_horas)


def ejecutar_extraccion_incremental(
    *,
    input_path: str | Path,
    output_path: str | Path,
    state_path: str | Path,
    cliente: LLMClient | None = None,
    max_antiguedad_dias: float | None = MAX_ANTIGUEDAD_DIAS_DEFAULT,
    referencia_utc: datetime | None = None,
    max_llm_calls: int | None = None,
    ventana_horas: float = VENTANA_HORAS_DEFAULT,
    solo_clubes_catalogo: bool = True,
    reset_state: bool = False,
    dry_run: bool = False,
) -> ResultadoExtraccionIncremental:
    """Procesa solo artículos no vistos, fusiona eventos recientes y persiste cursor.

    Garantías operativas:
        - Idempotencia: una segunda corrida sobre el mismo `noticias_raw.jsonl` realiza 0
          llamadas al LLM.
        - Tolerancia a fallos parciales: si un artículo falla por error transitorio de red o
          parseo, su `item_id` NO se marca como procesado para reintentar en la siguiente
          corrida, mientras el resto del lote sí se persiste.
        - Confirmación cross-run: los eventos recién extraídos se deduplican junto a los
          ya guardados en `output_path`, permitiendo alcanzar `c_e = 1` cuando una segunda
          fuente publica en una corrida posterior.
    """
    if max_llm_calls is not None and max_llm_calls < 0:
        raise ValueError(f"max_llm_calls debe ser >= 0; recibido {max_llm_calls}.")

    articulos = ArchivoNoticiasJSONL(input_path).cargar_items()
    archivo_estado = ArchivoEstadoExtractor(state_path)
    archivo_eventos = ArchivoEventosJSONL(output_path)

    estado = EstadoExtractor() if reset_state else archivo_estado.cargar()
    eventos_existentes = [] if reset_state else archivo_eventos.cargar()

    nuevos = [art for art in articulos if art.item_id not in estado.processed_item_ids]
    candidatos: list[RawNewsItem] = []
    descartados: list[RawNewsItem] = []
    for art in nuevos:
        if es_articulo_relevante(
            art,
            max_antiguedad_dias=max_antiguedad_dias,
            referencia_utc=referencia_utc,
        ):
            candidatos.append(art)
        else:
            descartados.append(art)

    if dry_run:
        confirmados_actuales = sum(1 for ev in eventos_existentes if ev.es_confirmado)
        return ResultadoExtraccionIncremental(
            total_articulos_raw=len(articulos),
            articulos_nuevos=len(nuevos),
            candidatos_nuevos=len(candidatos),
            descartados_prefiltro=len(descartados),
            llamadas_llm=0,
            eventos_extraidos_corrida=0,
            eventos_totales_deduplicados=len(eventos_existentes),
            eventos_confirmados=confirmados_actuales,
            pendientes_por_limite=0,
            errores_por_item={},
            eventos=tuple(eventos_existentes),
        )

    lote = candidatos if max_llm_calls is None else candidatos[:max_llm_calls]
    pendientes_por_limite = len(candidatos) - len(lote)

    # Validar configuración del cliente antes de mutar estado si hay candidatos a procesar.
    cliente_activo: LLMClient | None = None
    if lote:
        cliente_activo = cliente if cliente is not None else crear_cliente_llm_desde_env()

    # Marcar descartados por pre-filtro/antigüedad como evaluados.
    ids_nuevos_procesados = 0
    for art in descartados:
        estado.processed_item_ids.add(art.item_id)
        ids_nuevos_procesados += 1

    eventos_nuevos: list[NewsEvent] = []
    errores_por_item: dict[str, str] = {}
    llamadas_llm = 0

    for art in lote:
        assert cliente_activo is not None
        try:
            extraidos = extraer_eventos(
                art,
                cliente=cliente_activo,
                aplicar_prefiltro=False,
                solo_clubes_catalogo=solo_clubes_catalogo,
            )
        except ConfiguracionLLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            errores_por_item[art.item_id] = f"{type(exc).__name__}: {exc}"
            continue

        llamadas_llm += 1
        eventos_nuevos.extend(extraidos)
        estado.processed_item_ids.add(art.item_id)
        ids_nuevos_procesados += 1

    if eventos_nuevos or reset_state:
        eventos_finales = deduplicar_eventos(
            [*eventos_existentes, *eventos_nuevos],
            ventana_horas=ventana_horas,
        )
        archivo_eventos.guardar(eventos_finales)
    else:
        eventos_finales = eventos_existentes
        if not Path(output_path).is_file():
            archivo_eventos.guardar(eventos_finales)

    if ids_nuevos_procesados > 0 or reset_state or not Path(state_path).is_file():
        estado.updated_at_utc = datetime.now(UTC)
        estado.total_llm_calls += llamadas_llm
        estado.total_eventos_extraidos += len(eventos_nuevos)
        archivo_estado.guardar(estado)

    confirmados = sum(1 for ev in eventos_finales if ev.es_confirmado)
    return ResultadoExtraccionIncremental(
        total_articulos_raw=len(articulos),
        articulos_nuevos=len(nuevos),
        candidatos_nuevos=len(candidatos),
        descartados_prefiltro=len(descartados),
        llamadas_llm=llamadas_llm,
        eventos_extraidos_corrida=len(eventos_nuevos),
        eventos_totales_deduplicados=len(eventos_finales),
        eventos_confirmados=confirmados,
        pendientes_por_limite=pendientes_por_limite,
        errores_por_item=errores_por_item,
        eventos=tuple(eventos_finales),
    )


def _cli() -> None:
    _cargar_dotenv_si_existe()

    parser = argparse.ArgumentParser(
        description="Pre-filtra o extrae incrementalmente `NewsEvent` desde JSONL crudo."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/rss/noticias_raw.jsonl"),
        help="Ruta del archivo JSONL de artículos crudos capturados por RSS.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/interim/eventos_deduplicados.jsonl"),
        help="Ruta de salida JSONL para `NewsEvent` deduplicados.",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=Path("data/interim/extractor_state.json"),
        help="Ruta del cursor JSON con `processed_item_ids` ya evaluados.",
    )
    parser.add_argument(
        "--max-age-days",
        type=float,
        default=MAX_ANTIGUEDAD_DIAS_DEFAULT,
        help="Antigüedad máxima en días respecto a `fetched_at_utc` (<= 0 desactiva el filtro).",
    )
    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=None,
        help="Límite máximo de llamadas al LLM en esta corrida (opcional).",
    )
    parser.add_argument(
        "--ventana-horas",
        type=float,
        default=VENTANA_HORAS_DEFAULT,
        help="Ventana temporal en horas para deduplicación y fusión de fuentes.",
    )
    parser.add_argument(
        "--reset-state",
        action="store_true",
        help="Ignora el cursor y reprocesa todos los artículos desde cero.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evalúa artículos pendientes y pre-filtro local sin invocar LLM ni escribir archivos.",
    )
    args = parser.parse_args()

    max_age = None if args.max_age_days <= 0 else args.max_age_days

    res = ejecutar_extraccion_incremental(
        input_path=args.input,
        output_path=args.output,
        state_path=args.state,
        max_antiguedad_dias=max_age,
        max_llm_calls=args.max_llm_calls,
        ventana_horas=args.ventana_horas,
        reset_state=args.reset_state,
        dry_run=args.dry_run,
    )

    base_ahorro = res.articulos_nuevos
    ahorro = (1.0 - res.candidatos_nuevos / base_ahorro) * 100.0 if base_ahorro else 0.0
    print(f"Artículos en archivo raw: {res.total_articulos_raw}")
    print(f"Artículos nuevos (sin procesar): {res.articulos_nuevos}")
    print(
        f"Candidatos tras pre-filtro: {res.candidatos_nuevos} "
        f"(ahorro de llamadas LLM: {ahorro:.1f}%)"
    )

    if args.dry_run:
        archivo = ArchivoNoticiasJSONL(args.input)
        estado = (
            EstadoExtractor() if args.reset_state else ArchivoEstadoExtractor(args.state).cargar()
        )
        nuevos = [a for a in archivo.cargar_items() if a.item_id not in estado.processed_item_ids]
        candidatos = filtrar_articulos_relevantes(nuevos, max_antiguedad_dias=max_age)
        menciones = Counter(club for art in candidatos for club in art.clubes_detectados)
        if menciones:
            print("\nClubes en candidatos relevantes:")
            for club, cnt in menciones.most_common(10):
                print(f"  - {club}: {cnt}")
        if candidatos:
            print("\nEjemplos de titulares filtrados:")
            for art in candidatos[-10:]:
                print(f"  - [{art.source}] {art.title}")
        return

    print(f"Llamadas LLM exitosas: {res.llamadas_llm}")
    if res.pendientes_por_limite:
        print(f"Candidatos diferidos por --max-llm-calls: {res.pendientes_por_limite}")
    if res.errores_por_item:
        print(f"Errores transitorios (reintentables): {len(res.errores_por_item)}")
        for item_id, err in res.errores_por_item.items():
            print(f"  - {item_id}: {err}")
    print(f"Eventos extraídos en esta corrida: {res.eventos_extraidos_corrida}")
    print(f"Eventos deduplicados totales ({args.output}): {res.eventos_totales_deduplicados}")
    print(f"Eventos confirmados (c_e = 1): {res.eventos_confirmados}")


if __name__ == "__main__":
    _cli()
