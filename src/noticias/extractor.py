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
    - **Cadena de fallback multi-proveedor (`FallbackLLMClient`)**: soporta múltiples
      proveedores gratuitos o de bajo costo (`gemini`, `groq`, `cerebras`, `openrouter`,
      `mistral`, `github`, `openai`) usando solo biblioteca estándar (`urllib.request`),
      rotando automáticamente ante límites `429`/errores transitorios con *circuit breaker*.
    - **Timestamps y fuentes anclados al artículo original**: el LLM nunca puede inventar
      fechas ni múltiples fuentes; la confirmación (`c_e = 1`) emerge en `deduplicador.py`.
"""

import argparse
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ingesta.catalogo import buscar_equipo
from ingesta.rss import ArchivoNoticiasJSONL, RawNewsItem, detectar_clubes_en_texto
from noticias.deduplicador import VENTANA_HORAS_DEFAULT, deduplicar_eventos
from noticias.schemas import CategoriaEvento, NewsEvent

MAX_ANTIGUEDAD_DIAS_DEFAULT: float = 14.0
MAX_RESUMEN_PROMPT_CHARS: int = 1500
_USER_AGENT: str = "futbol-cl-intel/0.1 (+https://github.com/surzua/futbol-cl-intel)"


@dataclass(frozen=True, slots=True)
class ConfigProveedorLLM:
    """Metadatos de conexión por defecto para proveedores LLM (free tier y comerciales)."""

    nombre: str
    tipo: str  # "gemini" | "openai_compatible"
    env_api_key: str
    env_model: str
    modelo_default: str
    base_url: str = ""
    extra_headers: tuple[tuple[str, str], ...] = ()


PROVEEDORES_LLM_CATALOGO: dict[str, ConfigProveedorLLM] = {
    "groq": ConfigProveedorLLM(
        nombre="groq",
        tipo="openai_compatible",
        env_api_key="GROQ_API_KEY",
        env_model="GROQ_MODEL",
        modelo_default="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
    ),
    "gemini": ConfigProveedorLLM(
        nombre="gemini",
        tipo="gemini",
        env_api_key="GEMINI_API_KEY",
        env_model="GEMINI_MODEL",
        modelo_default="gemini-3.5-flash-lite",
    ),
    "openrouter": ConfigProveedorLLM(
        nombre="openrouter",
        tipo="openai_compatible",
        env_api_key="OPENROUTER_API_KEY",
        env_model="OPENROUTER_MODEL",
        modelo_default="nvidia/nemotron-3.5-super-vl:free",
        base_url="https://openrouter.ai/api/v1",
        extra_headers=(
            ("HTTP-Referer", "https://github.com/surzua/futbol-cl-intel"),
            ("X-Title", "futbol-cl-intel"),
        ),
    ),
    "nvidia": ConfigProveedorLLM(
        nombre="nvidia",
        tipo="openai_compatible",
        env_api_key="NVIDIA_API_KEY",
        env_model="NVIDIA_MODEL",
        modelo_default="thinkingmachines/inkling-2-small",
        base_url="https://integrate.api.nvidia.com/v1",
    ),
    "cerebras": ConfigProveedorLLM(
        nombre="cerebras",
        tipo="openai_compatible",
        env_api_key="CEREBRAS_API_KEY",
        env_model="CEREBRAS_MODEL",
        modelo_default="llama-3.3-70b",
        base_url="https://api.cerebras.ai/v1",
    ),
    "mistral": ConfigProveedorLLM(
        nombre="mistral",
        tipo="openai_compatible",
        env_api_key="MISTRAL_API_KEY",
        env_model="MISTRAL_MODEL",
        modelo_default="mistral-small-latest",
        base_url="https://api.mistral.ai/v1",
    ),
    "github": ConfigProveedorLLM(
        nombre="github",
        tipo="openai_compatible",
        env_api_key="GITHUB_MODELS_TOKEN",
        env_model="GITHUB_MODELS_MODEL",
        modelo_default="gpt-4o-mini",
        base_url="https://models.inference.ai.azure.com",
    ),
    "openai": ConfigProveedorLLM(
        nombre="openai",
        tipo="openai_compatible",
        env_api_key="OPENAI_API_KEY",
        env_model="OPENAI_MODEL",
        modelo_default="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
    ),
}

ORDEN_FALLBACK_DEFAULT: tuple[str, ...] = (
    "groq",
    "gemini",
    "openrouter",
    "nvidia",
    "cerebras",
    "mistral",
    "github",
    "openai",
)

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
    uso_por_proveedor: dict[str, int] = field(default_factory=dict)
    errores_por_proveedor: dict[str, int] = field(default_factory=dict)
    proveedores_deshabilitados: tuple[str, ...] = ()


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
    # Recalcular clubes desde texto si hay mención ambigua de Everton o falta etiqueta
    if not articulo.clubes_detectados or articulo.clubes_detectados == ("Everton",):
        clubes = detectar_clubes_en_texto(texto)
    else:
        clubes = articulo.clubes_detectados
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


def _recortar_resumen(texto: str, max_chars: int) -> str:
    """Recorta cuerpos extensos (ej. RSS de cuerpo completo) preservando el lead periodístico."""
    if max_chars <= 0 or len(texto) <= max_chars:
        return texto
    recorte = texto[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{recorte}..."


def construir_prompt_extraccion(
    articulo: RawNewsItem,
    *,
    max_resumen_chars: int = MAX_RESUMEN_PROMPT_CHARS,
) -> tuple[str, str]:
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
        "- cambio_dt: despido, renuncia o interinato en curso durante el torneo "
        "(ignorar contrataciones planificadas de pretemporada para la próxima campaña; "
        "p_ausencia = 0.0).\n"
        "- conflicto_institucional: sueldos impagos, quiebre de camarín o paro "
        "(p_ausencia = 0.0).\n\n"
        "Reglas estrictas:\n"
        "1. IGNORA rumores de fichajes, nostalgia histórica, opinión, clickbait, selección "
        "nacional y ligas extranjeras (ej. Everton de Inglaterra).\n"
        '2. Si no hay eventos factuales relevantes, responde exactamente {"eventos": []}.\n'
        "3. `fuente_oficial` es true si el texto cita comunicado oficial, parte médico oficial, "
        "anuncio oficial del club en sus canales/redes (ej. 'oficializó', 'informó el club'), "
        "conferencia oficial del DT o resolución oficial de la ANFP.\n"
        "4. Responde SOLO con JSON válido conforme al esquema solicitado."
    )
    clubes_hint = ", ".join(articulo.clubes_detectados) if articulo.clubes_detectados else "ninguno"
    resumen_acotado = _recortar_resumen(articulo.summary, max_resumen_chars)
    user_prompt = (
        f"Fuente: {articulo.source}\n"
        f"Fecha publicación UTC: {articulo.published_at_utc.isoformat()}\n"
        f"Clubes detectados (referencia): {clubes_hint}\n"
        f"Titular: {articulo.title}\n"
        f"Resumen: {resumen_acotado}\n"
    )
    return system_prompt, user_prompt


def _limpiar_json_crudo(raw_text: str) -> str:
    limpio = raw_text.strip()
    match = _BLOQUE_JSON_RE.search(limpio)
    if match:
        return match.group(1).strip()
    return limpio


def _timestamp_efectivo_articulo(articulo: RawNewsItem) -> datetime:
    """Retorna el instante anti-leakage en que el artículo fue efectivamente observable.

    Usa `max(published_at_utc, fetched_at_utc)` cuando `fetched_at_utc` está presente para
    impedir que artículos editados o capturados tarde se atribuyan a un instante previo.
    """
    if articulo.fetched_at_utc is not None:
        return max(articulo.published_at_utc, articulo.fetched_at_utc)
    return articulo.published_at_utc


def parsear_respuesta_llm(
    raw_json: str,
    articulo: RawNewsItem,
    *,
    solo_clubes_catalogo: bool = True,
) -> list[NewsEvent]:
    """Valida la salida JSON del LLM y la convierte a `list[NewsEvent]` anclados al artículo."""
    json_limpio = _limpiar_json_crudo(raw_json)
    respuesta = RespuestaExtraccionLLM.model_validate_json(json_limpio)
    ts_efectivo = _timestamp_efectivo_articulo(articulo)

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
                timestamp_utc=ts_efectivo,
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
    """Cliente HTTP liviano para endpoints OpenAI-compatible (Groq, Cerebras, OpenRouter, etc.)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 30.0,
        nombre: str = "openai",
        extra_headers: Sequence[tuple[str, str]] = (),
        usar_json_schema: bool = True,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.nombre = nombre
        self.extra_headers = dict(extra_headers)
        self.usar_json_schema = usar_json_schema

    def _enviar(self, payload: dict[str, Any]) -> str:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": _USER_AGENT,
            **self.extra_headers,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        if self.usar_json_schema:
            payload_schema = {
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
            try:
                return self._enviar(payload_schema)
            except urllib.error.HTTPError as exc:
                # Algunos modelos/endpoints free-tier solo soportan `json_object`, no `json_schema`.
                if exc.code != 400:
                    raise
                self.usar_json_schema = False

        esquema_compacto = json.dumps(adaptar_schema_gemini(json_schema), ensure_ascii=False)
        system_con_esquema = (
            f"{system_prompt}\n\n"
            f"Responde ÚNICAMENTE un objeto JSON válido que siga exactamente este esquema:\n"
            f"{esquema_compacto}"
        )
        payload_obj = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_con_esquema},
                {"role": "user", "content": user_prompt},
            ],
        }
        return self._enviar(payload_obj)


class GeminiClient:
    """Cliente HTTP liviano para Google Gemini API (`generateContent` en modo JSON)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 30.0,
        nombre: str = "gemini",
        thinking_budget: int | None = 0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = float(timeout_seconds)
        self.nombre = nombre
        self.thinking_budget = thinking_budget

    def _enviar(self, payload: dict[str, Any]) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
                "User-Agent": _USER_AGENT,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["candidates"][0]["content"]["parts"][0]["text"])

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        gen_config: dict[str, Any] = {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": adaptar_schema_gemini(json_schema),
        }
        if self.thinking_budget is not None:
            gen_config["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }
        try:
            return self._enviar(payload)
        except urllib.error.HTTPError as exc:
            # Si el modelo no admite `thinkingConfig`, desactivar y reintentar una vez.
            if exc.code == 400 and self.thinking_budget is not None:
                self.thinking_budget = None
                gen_config.pop("thinkingConfig", None)
                return self._enviar(payload)
            raise


def _es_error_fatal_proveedor(exc: Exception) -> bool:
    """True para errores de credenciales/autorización donde reintentar en la corrida no sirve."""
    return isinstance(exc, urllib.error.HTTPError) and exc.code in {401, 403}


class FallbackLLMClient:
    """Orquesta una cadena de proveedores LLM con rotación automática y *circuit breaker*.

    Ideal para operar sobre *free tiers* (Gemini AI Studio, Groq, Cerebras, OpenRouter,
    Mistral, GitHub Models): si el proveedor primario responde `429` (cuota/RPM), `5xx`
    o timeout, la consulta rota inmediatamente al siguiente proveedor disponible.
    """

    def __init__(
        self,
        proveedores: Sequence[tuple[str, LLMClient]],
        *,
        max_errores_consecutivos: int = 2,
    ) -> None:
        if not proveedores:
            raise ConfiguracionLLMError("FallbackLLMClient requiere al menos un proveedor.")
        if max_errores_consecutivos < 1:
            raise ValueError("max_errores_consecutivos debe ser >= 1.")

        self._proveedores: tuple[tuple[str, LLMClient], ...] = tuple(proveedores)
        self.max_errores_consecutivos = max_errores_consecutivos
        self.uso_por_proveedor: dict[str, int] = {nombre: 0 for nombre, _ in self._proveedores}
        self.errores_por_proveedor: dict[str, int] = {nombre: 0 for nombre, _ in self._proveedores}
        self._errores_consecutivos: dict[str, int] = {nombre: 0 for nombre, _ in self._proveedores}
        self._deshabilitados: set[str] = set()

    @property
    def nombres_proveedores(self) -> tuple[str, ...]:
        """Retorna los nombres de los proveedores en el orden de prioridad configurado."""
        return tuple(nombre for nombre, _ in self._proveedores)

    @property
    def proveedores_deshabilitados(self) -> frozenset[str]:
        """Retorna el conjunto de proveedores temporalmente cortados por el *circuit breaker*."""
        return frozenset(self._deshabilitados)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        errores: list[str] = []
        activos = [
            (nombre, cliente)
            for nombre, cliente in self._proveedores
            if nombre not in self._deshabilitados
        ]
        if not activos:
            raise RuntimeError(
                "Todos los proveedores LLM de la cadena de fallback quedaron deshabilitados "
                f"en esta corrida: {sorted(self._deshabilitados)}."
            )

        for nombre, cliente in activos:
            try:
                respuesta = cliente.complete_json(system_prompt, user_prompt, json_schema)
            except Exception as exc:  # noqa: BLE001
                self.errores_por_proveedor[nombre] += 1
                self._errores_consecutivos[nombre] += 1
                errores.append(f"{nombre}: {type(exc).__name__}({exc})")
                if (
                    _es_error_fatal_proveedor(exc)
                    or self._errores_consecutivos[nombre] >= self.max_errores_consecutivos
                ):
                    self._deshabilitados.add(nombre)
                continue

            self._errores_consecutivos[nombre] = 0
            self.uso_por_proveedor[nombre] += 1
            return respuesta

        raise RuntimeError("Fallaron todos los proveedores LLM en fallback: " + " | ".join(errores))


def _parsear_entrada_proveedor(entrada: str) -> tuple[str, str]:
    """Parsea `'proveedor'` o `'proveedor:modelo'` (respetando sufijos como `:free`)."""
    limpia = entrada.strip()
    if ":" in limpia:
        prov, modelo = limpia.split(":", 1)
        return prov.strip().casefold(), modelo.strip()
    return limpia.casefold(), ""


def _construir_cliente_desde_catalogo(
    nombre: str,
    *,
    api_key: str,
    model_override: str = "",
    base_url_override: str = "",
    etiqueta: str = "",
) -> tuple[str, LLMClient]:
    cfg = PROVEEDORES_LLM_CATALOGO[nombre]
    modelo = model_override or os.environ.get(cfg.env_model, "").strip() or cfg.modelo_default
    nombre_cliente = etiqueta or nombre
    if cfg.tipo == "gemini":
        return modelo, GeminiClient(api_key=api_key, model=modelo, nombre=nombre_cliente)
    base_url = base_url_override or cfg.base_url
    return modelo, OpenAICompatibleClient(
        api_key=api_key,
        model=modelo,
        base_url=base_url,
        nombre=nombre_cliente,
        extra_headers=cfg.extra_headers,
    )


def crear_cliente_llm_desde_env() -> LLMClient:
    """Construye un `LLMClient` (o `FallbackLLMClient`) a partir de variables de entorno.

    Soporta dos modos (combinables):
        1. **Cadena de fallback multi-proveedor / multi-modelo (recomendado para free tiers):**
           Define las API keys disponibles (`GROQ_API_KEY`, `GEMINI_API_KEY`,
           `OPENROUTER_API_KEY`, `NVIDIA_API_KEY`, `CEREBRAS_API_KEY`, `MISTRAL_API_KEY`,
           `GITHUB_MODELS_TOKEN`, `OPENAI_API_KEY`) y opcionalmente el orden exacto con
           sintaxis `proveedor` o `proveedor:modelo` en `LLM_PROVIDERS`, por ejemplo:
           `LLM_PROVIDERS=groq:openai/gpt-oss-120b,gemini:gemini-3.5-flash-lite,gemini:gemini-3-flash-preview`
        2. **Modo legado de proveedor único:**
           `LLM_PROVIDER` + `LLM_API_KEY` (+ opcional `LLM_MODEL`, `LLM_BASE_URL`).
    """
    raw_lista = os.environ.get("LLM_PROVIDERS", "").strip()
    entradas_solicitadas: list[tuple[str, str]]
    if raw_lista:
        entradas_solicitadas = [
            _parsear_entrada_proveedor(item) for item in raw_lista.split(",") if item.strip()
        ]
        desconocidos = [
            prov
            for prov, _ in entradas_solicitadas
            if prov not in PROVEEDORES_LLM_CATALOGO and prov != "openai_compatible"
        ]
        if desconocidos:
            soportados = ", ".join(ORDEN_FALLBACK_DEFAULT)
            raise ConfiguracionLLMError(
                f"Proveedores LLM no soportados en LLM_PROVIDERS: {desconocidos}. "
                f"Usa valores de: {soportados}."
            )
    else:
        entradas_solicitadas = [(p, "") for p in ORDEN_FALLBACK_DEFAULT]

    cadena: list[tuple[str, LLMClient]] = []
    pares_vistos: set[tuple[str, str]] = set()

    # 1) Recolectar proveedores/modelos configurados con su propia variable de API key.
    for prov, modelo_explicito in entradas_solicitadas:
        clave_canon = "openai" if prov == "openai_compatible" else prov
        cfg = PROVEEDORES_LLM_CATALOGO[clave_canon]
        api_key = os.environ.get(cfg.env_api_key, "").strip()
        if not api_key:
            continue
        base_url_override = (
            os.environ.get("LLM_BASE_URL", "").strip() if clave_canon == "openai" else ""
        )
        etiqueta = f"{clave_canon}:{modelo_explicito}" if modelo_explicito else clave_canon
        modelo_resuelto, cliente = _construir_cliente_desde_catalogo(
            clave_canon,
            api_key=api_key,
            model_override=modelo_explicito,
            base_url_override=base_url_override,
            etiqueta=etiqueta,
        )
        par = (clave_canon, modelo_resuelto)
        if par in pares_vistos:
            continue
        cadena.append((etiqueta, cliente))
        pares_vistos.add(par)

    # 2) Compatibilidad con variables genéricas LLM_PROVIDER / LLM_API_KEY / LLM_MODEL.
    legacy_key = os.environ.get("LLM_API_KEY", "").strip()
    if legacy_key:
        legacy_provider = os.environ.get("LLM_PROVIDER", "gemini").strip().casefold()
        legacy_model = os.environ.get("LLM_MODEL", "").strip()
        legacy_base_url = os.environ.get("LLM_BASE_URL", "").strip()

        if legacy_provider == "openai_compatible":
            clave_legacy = "openai"
        elif legacy_provider in PROVEEDORES_LLM_CATALOGO:
            clave_legacy = legacy_provider
        else:
            soportados = ", ".join(ORDEN_FALLBACK_DEFAULT)
            raise ConfiguracionLLMError(
                f"Proveedor LLM no soportado: {legacy_provider!r}. Usa uno de: {soportados}."
            )

        modelo_resuelto, cliente_legacy = _construir_cliente_desde_catalogo(
            clave_legacy,
            api_key=legacy_key,
            model_override=legacy_model,
            base_url_override=legacy_base_url,
        )
        par_legacy = (clave_legacy, modelo_resuelto)
        if par_legacy not in pares_vistos:
            if not raw_lista:
                cadena.insert(0, (clave_legacy, cliente_legacy))
            else:
                cadena.append((clave_legacy, cliente_legacy))
            pares_vistos.add(par_legacy)

    if not cadena:
        raise ConfiguracionLLMError(
            "Faltan credenciales LLM en el entorno (ej. GROQ_API_KEY, GEMINI_API_KEY, "
            "OPENROUTER_API_KEY, NVIDIA_API_KEY o LLM_API_KEY). "
            "Configura `.env` (ver `.env.example`) o inyecta un `LLMClient` explícito."
        )

    if len(cadena) == 1:
        return cadena[0][1]
    return FallbackLLMClient(cadena)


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
    delay_segundos: float = 0.0,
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
    if delay_segundos < 0.0:
        raise ValueError(f"delay_segundos debe ser >= 0; recibido {delay_segundos}.")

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

    for idx, art in enumerate(lote):
        assert cliente_activo is not None
        if idx > 0 and delay_segundos > 0.0:
            time.sleep(delay_segundos)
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
        if eventos_nuevos and eventos_existentes and not reset_state:
            # Deduplicar solo la ventana activa reciente (O(W^2) en vez de O(N^2) histórico)
            min_ts_nuevo = min(ev.timestamp_utc for ev in eventos_nuevos)
            limite_ventana = min_ts_nuevo - timedelta(hours=ventana_horas)
            historicos = [ev for ev in eventos_existentes if ev.timestamp_utc < limite_ventana]
            recientes = [ev for ev in eventos_existentes if ev.timestamp_utc >= limite_ventana]
            fusionados_recientes = deduplicar_eventos(
                [*recientes, *eventos_nuevos],
                ventana_horas=ventana_horas,
            )
            eventos_finales = sorted(
                [*historicos, *fusionados_recientes],
                key=lambda e: (e.timestamp_utc, e.equipo, e.categoria.value),
            )
        else:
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

    uso_por_proveedor: dict[str, int] = {}
    errores_por_proveedor: dict[str, int] = {}
    proveedores_deshabilitados: tuple[str, ...] = ()
    if isinstance(cliente_activo, FallbackLLMClient):
        uso_por_proveedor = dict(cliente_activo.uso_por_proveedor)
        errores_por_proveedor = dict(cliente_activo.errores_por_proveedor)
        proveedores_deshabilitados = tuple(sorted(cliente_activo.proveedores_deshabilitados))
    elif cliente_activo is not None and llamadas_llm > 0:
        nombre_cli = str(getattr(cliente_activo, "nombre", type(cliente_activo).__name__))
        uso_por_proveedor = {nombre_cli: llamadas_llm}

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
        uso_por_proveedor=uso_por_proveedor,
        errores_por_proveedor=errores_por_proveedor,
        proveedores_deshabilitados=proveedores_deshabilitados,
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
        "--delay-seconds",
        type=float,
        default=0.0,
        help="Pausa en segundos entre llamadas LLM (útil para respetar RPM en free tiers).",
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
        delay_segundos=args.delay_seconds,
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
    if res.uso_por_proveedor:
        detalle = ", ".join(f"{k}={v}" for k, v in res.uso_por_proveedor.items() if v > 0)
        if detalle:
            print(f"Distribución por proveedor: {detalle}")
    if res.errores_por_proveedor:
        detalle_err = ", ".join(f"{k}={v}" for k, v in res.errores_por_proveedor.items() if v > 0)
        if detalle_err:
            print(f"Errores por proveedor (fallback): {detalle_err}")
    if res.proveedores_deshabilitados:
        print(
            f"Proveedores cortados (circuit breaker): {', '.join(res.proveedores_deshabilitados)}"
        )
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
