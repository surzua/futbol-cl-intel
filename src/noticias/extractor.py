"""Extractor estructurado de eventos deportivos desde noticias crudas vía LLM.

Diseñado bajo los principios de `docs/IDEA_PROYECTO.md`:
    - **Sin análisis de sentimiento genérico ni clickbait**: solo extrae eventos discretos
      validados estrictamente contra `NewsEvent` (`CategoriaEvento`).
    - **Pre-filtro determinista local (`es_articulo_relevante`)**: descarta artículos sin
      clubes chilenos o sin señales de lesión/suspensión/rotación/DT/conflicto antes de
      gastar tokens de LLM.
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
import urllib.request
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ingesta.catalogo import buscar_equipo
from ingesta.rss import ArchivoNoticiasJSONL, RawNewsItem, detectar_clubes_en_texto
from noticias.deduplicador import deduplicar_eventos
from noticias.schemas import CategoriaEvento, NewsEvent

_BLOQUE_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

# Palabras clave de señal discreta por dominio (evita llamar al LLM en notas irrelevantes).
_KEYWORDS_SENAL_RE = re.compile(
    r"\b("
    r"lesion\w*|desgarr\w*|esguinc\w*|fractur\w*|molestia\w*|operad\w*|cirugia\w*|"
    r"baja\w*|descartad\w*|en duda|duda fisica|parte medico|recuperad\w*|alta medica|"
    r"suspendid\w*|suspension\w*|expulsad\w*|tarjeta roja|roja directa|"
    r"acumulacion de amarillas|quinta amarilla|tribunal de disciplina|castig\w*|"
    r"rotacion\w*|equipo alternativo|equipo mixto|suplentes|dosific\w*|guarda titulares|"
    r"libertadores|sudamericana|formacion|oncena|citados|nomina|"
    r"despid\w*|desvincul\w*|cesad\w*|renunci\w*|interin\w*|nuevo tecnico|nuevo dt|"
    r"cambio de dt|cuerpo tecnico|sale del banco|"
    r"sueldos impagos|atraso salarial|quiebre|camarin|conflicto|crisis institucional|"
    r"paro|huelga|sifup"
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


def _normalizar_para_prefiltro(texto: str) -> str:
    import unicodedata

    descompuesto = unicodedata.normalize("NFKD", texto)
    return "".join(ch for ch in descompuesto if not unicodedata.combining(ch))


def es_articulo_relevante(articulo: RawNewsItem) -> bool:
    """Pre-filtro barato: True solo si menciona un club chileno y una señal de la taxonomía."""
    texto = f"{articulo.title} {articulo.summary}"
    clubes = articulo.clubes_detectados or detectar_clubes_en_texto(texto)
    if not clubes:
        return False
    return bool(_KEYWORDS_SENAL_RE.search(_normalizar_para_prefiltro(texto)))


def filtrar_articulos_relevantes(articulos: Sequence[RawNewsItem]) -> list[RawNewsItem]:
    """Filtra una colección de `RawNewsItem` reteniendo solo candidatos relevantes para el LLM."""
    return [art for art in articulos if es_articulo_relevante(art)]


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
                "responseSchema": json_schema,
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
) -> list[NewsEvent]:
    """Extrae eventos discretos validados contra `NewsEvent` desde un artículo crudo."""
    if aplicar_prefiltro and not es_articulo_relevante(articulo):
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
    ventana_horas: float = 72.0,
) -> list[NewsEvent]:
    """Ejecuta extracción estructurada sobre un lote y fusiona fuentes independientes."""
    candidatos = filtrar_articulos_relevantes(articulos) if aplicar_prefiltro else list(articulos)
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


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-filtra o extrae eventos estructurados `NewsEvent` desde JSONL crudo."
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
        "--dry-run",
        action="store_true",
        help="Solo ejecuta el pre-filtro local sin invocar ningún proveedor LLM.",
    )
    args = parser.parse_args()

    archivo = ArchivoNoticiasJSONL(args.input)
    articulos = archivo.cargar_items()
    candidatos = filtrar_articulos_relevantes(articulos)

    ahorro = (1.0 - len(candidatos) / len(articulos)) * 100.0 if articulos else 0.0
    print(f"Artículos en archivo: {len(articulos)}")
    print(f"Candidatos tras pre-filtro: {len(candidatos)} (ahorro de llamadas LLM: {ahorro:.1f}%)")

    if args.dry_run:
        menciones = Counter(club for art in candidatos for club in art.clubes_detectados)
        if menciones:
            print("\nClubes en candidatos relevantes:")
            for club, cnt in menciones.most_common(10):
                print(f"  - {club}: {cnt}")
        if candidatos:
            print("\nEjemplos de titulares filtrados:")
            for art in candidatos[-5:]:
                print(f"  - [{art.source}] {art.title}")
        return

    eventos = extraer_y_deduplicar_lote(candidatos, aplicar_prefiltro=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for ev in eventos:
            fh.write(ev.model_dump_json() + "\n")

    confirmados = sum(1 for ev in eventos if ev.es_confirmado)
    print(f"Eventos deduplicados guardados en {args.output}: {len(eventos)}")
    print(f"Eventos confirmados (c_e = 1): {confirmados}")


if __name__ == "__main__":
    _cli()
