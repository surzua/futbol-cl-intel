"""Pruebas unitarias para el extractor estructurado LLM, pre-filtro y cursor incremental."""

import io
import json
import urllib.error
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from ingesta.rss import ArchivoNoticiasJSONL, RawNewsItem
from noticias.extractor import (
    ArchivoEstadoExtractor,
    ArchivoEventosJSONL,
    ConfiguracionLLMError,
    FallbackLLMClient,
    GeminiClient,
    OpenAICompatibleClient,
    RespuestaExtraccionLLM,
    adaptar_schema_gemini,
    construir_prompt_extraccion,
    crear_cliente_llm_desde_env,
    ejecutar_extraccion_incremental,
    es_articulo_relevante,
    es_articulo_vigente,
    extraer_eventos,
    extraer_y_deduplicar_lote,
    parsear_respuesta_llm,
)
from noticias.schemas import CategoriaEvento


class _FakeLLMClient:
    """Cliente LLM determinista en memoria para pruebas offline."""

    def __init__(self, respuestas: list[str | Exception]) -> None:
        self._respuestas = list(respuestas)
        self.llamadas: int = 0
        self.ultimo_schema: dict[str, Any] | None = None

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        assert system_prompt
        assert user_prompt
        self.llamadas += 1
        self.ultimo_schema = json_schema
        siguiente = self._respuestas.pop(0)
        if isinstance(siguiente, Exception):
            raise siguiente
        return siguiente


def _articulo(
    *,
    source: str,
    title: str,
    summary: str,
    ts: datetime | None = None,
    fetched_ts: datetime | None = None,
    clubes: tuple[str, ...] = (),
) -> RawNewsItem:
    return RawNewsItem(
        source=source,
        url=f"https://ejemplo.cl/{source.lower().replace(' ', '-')}/{abs(hash(title))}",
        title=title,
        summary=summary,
        published_at_utc=ts or datetime(2026, 4, 10, 14, 0, tzinfo=UTC),
        fetched_at_utc=fetched_ts,
        clubes_detectados=clubes,
    )


class TestPrefiltroRelevancia:
    """Verifica ahorro de llamadas LLM descartando notas antiguas, promos o fuera de taxonomía."""

    def test_filtra_notas_relevantes_vs_irrelevantes(self) -> None:
        relevante = _articulo(
            source="AlAireLibre",
            title="Colo-Colo sufre desgarro de titular y queda descartado ante Cobresal",
            summary="El cuerpo médico confirmó la baja física para el fin de semana.",
            clubes=("Colo-Colo", "Cobresal"),
        )
        fichaje_irrelevante = _articulo(
            source="RedGol",
            title="Colo-Colo celebra aniversario con camiseta retro edición limitada",
            summary="Los hinchas agotaron la nueva indumentaria del club.",
            clubes=("Colo-Colo",),
        )
        sin_club_cl = _articulo(
            source="AS Chile Fútbol",
            title="Real Madrid sufre lesión de su delantero en Champions League",
            summary="Descartado por desgarro muscular en España.",
            clubes=(),
        )

        assert es_articulo_relevante(relevante) is True
        assert es_articulo_relevante(fichaje_irrelevante) is False
        assert es_articulo_relevante(sin_club_cl) is False

    def test_filtra_antiguedad_promos_apuestas_femenino_y_mercado_copa(self) -> None:
        ahora = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
        antiguo = _articulo(
            source="Emol Deportes",
            title="Clásico entre la U y la UC fue suspendido por incidentes",
            summary="Partido suspendido hace más de un año.",
            ts=datetime(2025, 1, 10, 12, 0, tzinfo=UTC),
            fetched_ts=ahora,
            clubes=("Universidad de Chile", "Universidad Católica"),
        )
        promo_apuestas = _articulo(
            source="RedGol",
            title="Código promocional Betano REDVIP en 2026 para Colo Colo",
            summary="Guía del operador con análisis de lesiones y bajas para apostar.",
            ts=ahora - timedelta(hours=2),
            fetched_ts=ahora,
            clubes=("Colo-Colo",),
        )
        femenino = _articulo(
            source="RedGol",
            title="Colo Colo Femenino confirma lesión de su delantera antes de la fecha",
            summary="Descartada por esguince en el torneo femenino.",
            ts=ahora - timedelta(hours=2),
            fetched_ts=ahora,
            clubes=("Colo-Colo",),
        )
        mercado_libertadores = _articulo(
            source="RedGol",
            title="Everton ficha goleador pensando en Copa Libertadores 2027",
            summary="El club busca bajar el promedio de edad para la Libertadores.",
            ts=ahora - timedelta(hours=2),
            fetched_ts=ahora,
            clubes=("Everton",),
        )
        rotacion_real = _articulo(
            source="AlAireLibre",
            title="Colo-Colo prepara rotación y equipo alternativo pensando en Libertadores",
            summary="El técnico dosificará titulares este fin de semana.",
            ts=ahora - timedelta(hours=2),
            fetched_ts=ahora,
            clubes=("Colo-Colo",),
        )

        assert es_articulo_vigente(antiguo, max_antiguedad_dias=14.0) is False
        assert es_articulo_vigente(antiguo, max_antiguedad_dias=None) is True
        assert es_articulo_relevante(antiguo) is False
        assert es_articulo_relevante(promo_apuestas) is False
        assert es_articulo_relevante(femenino) is False
        assert es_articulo_relevante(mercado_libertadores) is False
        assert es_articulo_relevante(rotacion_real) is True


class TestExtraccionEstructuradaYAnclaje:
    """Valida parseo estricto, normalización de club, descarte extranjero y flujo end-to-end."""

    def test_adaptar_schema_gemini_elimina_defs_ref_anyof_y_additional_properties(self) -> None:
        raw_schema = RespuestaExtraccionLLM.model_json_schema()
        gemini_schema = adaptar_schema_gemini(raw_schema)
        serializado = json.dumps(gemini_schema)

        assert "$defs" not in serializado
        assert "$ref" not in serializado
        assert "anyOf" not in serializado
        assert "additionalProperties" not in serializado

        item_props = gemini_schema["properties"]["eventos"]["items"]["properties"]
        assert item_props["jugador"]["type"] == "string"
        assert item_props["jugador"]["nullable"] is True
        assert "baja_fisica" in item_props["categoria"]["enum"]

    def test_parsea_json_con_fences_normaliza_club_y_descarta_extranjeros(self) -> None:
        art = _articulo(
            source="Emol Deportes",
            title="La U pierde a volante por suspensión y Everton de Inglaterra cae en FA Cup",
            summary="Tribunal de Disciplina confirmó sanción por acumulación de amarillas.",
            clubes=("Universidad de Chile",),
        )
        raw_llm = """```json
        {
          "eventos": [
            {
              "categoria": "suspension",
              "equipo": "La U",
              "jugador": "Marcelo Díaz",
              "p_ausencia": 1.0,
              "fuente_oficial": true,
              "resumen": "Suspendido una fecha por quinta amarilla según Tribunal de Disciplina."
            },
            {
              "categoria": "baja_fisica",
              "equipo": "Arsenal FC",
              "jugador": "Bukayo Saka",
              "p_ausencia": 1.0,
              "fuente_oficial": false,
              "resumen": "Equipo extranjero debe descartarse cuando solo_clubes_catalogo=True."
            }
          ]
        }
        ```"""

        eventos = parsear_respuesta_llm(raw_llm, art, solo_clubes_catalogo=True)
        assert len(eventos) == 1
        ev = eventos[0]
        assert ev.equipo == "Universidad de Chile"
        assert ev.categoria == CategoriaEvento.SUSPENSION
        assert ev.fuentes == ["Emol Deportes"]
        assert ev.fuente_oficial is True
        assert ev.c_e == 1
        assert ev.timestamp_utc == art.published_at_utc

    def test_timestamp_efectivo_usa_fetched_si_es_posterior_a_published(self) -> None:
        t_pub = datetime(2026, 4, 10, 14, 0, tzinfo=UTC)
        t_fetch = datetime(2026, 4, 10, 16, 30, tzinfo=UTC)
        art = _articulo(
            source="Emol Deportes",
            title="Cobresal confirma lesión de su goleador",
            summary="Descartado para el duelo de mañana.",
            ts=t_pub,
            fetched_ts=t_fetch,
            clubes=("Cobresal",),
        )
        raw_llm = json.dumps(
            {
                "eventos": [
                    {
                        "categoria": "baja_fisica",
                        "equipo": "Cobresal",
                        "jugador": "Diego Coelho",
                        "p_ausencia": 1.0,
                        "fuente_oficial": False,
                        "resumen": "Lesión confirmada.",
                    }
                ]
            }
        )
        eventos = parsear_respuesta_llm(raw_llm, art)
        assert len(eventos) == 1
        assert eventos[0].timestamp_utc == t_fetch

    def test_extraer_y_deduplicar_lote_no_llama_llm_en_irrelevantes_y_confirma_c_e(self) -> None:
        t1 = datetime(2026, 4, 10, 12, 0, tzinfo=UTC)
        t2 = datetime(2026, 4, 10, 16, 0, tzinfo=UTC)

        art_1 = _articulo(
            source="AlAireLibre",
            title="Cobresal tiene en duda a su arquero por molestia física",
            summary="Evaluarán su evolución antes de jugar en El Salvador.",
            ts=t1,
            clubes=("Cobresal",),
        )
        art_ruido = _articulo(
            source="RedGol",
            title="Tabla histórica de goleadores del fútbol sudamericano",
            summary="Repaso estadístico sin impacto en la fecha.",
            ts=t1,
            clubes=(),
        )
        art_2 = _articulo(
            source="En Cancha",
            title="Cobresal confirma desgarro de su arquero y queda descartado",
            summary="El portero titular es baja física confirmada para el domingo.",
            ts=t2,
            clubes=("Cobresal",),
        )

        fake = _FakeLLMClient(
            [
                json.dumps(
                    {
                        "eventos": [
                            {
                                "categoria": "duda_fisica",
                                "equipo": "Cobresal",
                                "jugador": "Leandro Requena",
                                "p_ausencia": 0.5,
                                "fuente_oficial": False,
                                "resumen": "Arquero con molestia física en evaluación.",
                            }
                        ]
                    }
                ),
                json.dumps(
                    {
                        "eventos": [
                            {
                                "categoria": "baja_fisica",
                                "equipo": "Cobresal",
                                "jugador": "Requena",
                                "p_ausencia": 1.0,
                                "fuente_oficial": False,
                                "resumen": "Desgarro confirmado, arquero descartado.",
                            }
                        ]
                    }
                ),
            ]
        )

        eventos = extraer_y_deduplicar_lote([art_1, art_ruido, art_2], cliente=fake)

        assert fake.llamadas == 2
        assert fake.ultimo_schema is not None
        assert "eventos" in fake.ultimo_schema.get("properties", {})

        assert len(eventos) == 1
        ev = eventos[0]
        assert ev.equipo == "Cobresal"
        assert ev.jugador == "Leandro Requena"
        assert ev.categoria == CategoriaEvento.BAJA_FISICA
        assert ev.c_e == 1
        assert ev.num_fuentes_independientes == 2
        assert ev.timestamp_utc == t2

    def test_prompt_y_error_sin_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in (
            "LLM_API_KEY",
            "LLM_PROVIDERS",
            "GEMINI_API_KEY",
            "GROQ_API_KEY",
            "NVIDIA_API_KEY",
            "CEREBRAS_API_KEY",
            "OPENROUTER_API_KEY",
            "MISTRAL_API_KEY",
            "GITHUB_MODELS_TOKEN",
            "OPENAI_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)

        with pytest.raises(ConfiguracionLLMError, match="LLM_API_KEY"):
            crear_cliente_llm_desde_env()

        art = _articulo(
            source="RedGol",
            title="Audax Italiano prepara rotación por Copa Sudamericana",
            summary="El DT guardará titulares este fin de semana. " + ("detalle " * 400),
            ts=datetime(2026, 4, 10, 12, 0, tzinfo=UTC) + timedelta(hours=1),
            clubes=("Audax Italiano",),
        )
        sys_p, usr_p = construir_prompt_extraccion(art, max_resumen_chars=300)
        assert "rotacion_copa" in sys_p
        assert "Audax Italiano" in usr_p
        assert len(usr_p) < 600
        assert usr_p.rstrip().endswith("...")

        with pytest.raises(ConfiguracionLLMError):
            extraer_eventos(art, aplicar_prefiltro=False)


class TestExtraccionIncremental:
    """Valida cursor persistente, idempotencia, fusión cross-run y reintentos ante fallos."""

    def test_idempotencia_y_confirmacion_cross_run(self, tmp_path: Path) -> None:
        raw_path = tmp_path / "noticias_raw.jsonl"
        out_path = tmp_path / "eventos_deduplicados.jsonl"
        state_path = tmp_path / "extractor_state.json"

        t1 = datetime(2026, 12, 30, 10, 0, tzinfo=UTC)
        t2 = datetime(2026, 12, 30, 14, 0, tzinfo=UTC)

        art_1 = _articulo(
            source="AlAireLibre",
            title="Sifup denuncia a Colo-Colo por grave incumplimiento laboral",
            summary="Conflicto institucional por vacaciones impagas.",
            ts=t1,
            fetched_ts=t1 + timedelta(minutes=15),
            clubes=("Colo-Colo",),
        )
        art_ruido = _articulo(
            source="RedGol",
            title="Código promocional Betsson para el fútbol chileno",
            summary="Operadores y apuestas deportivas.",
            ts=t1,
            fetched_ts=t1 + timedelta(minutes=15),
            clubes=("Colo-Colo",),
        )

        archivo_raw = ArchivoNoticiasJSONL(raw_path)
        archivo_raw.append_items([art_1, art_ruido])

        # Dry-run no llama al LLM ni crea archivos de estado/salida
        res_dry = ejecutar_extraccion_incremental(
            input_path=raw_path,
            output_path=out_path,
            state_path=state_path,
            dry_run=True,
        )
        assert res_dry.articulos_nuevos == 2
        assert res_dry.candidatos_nuevos == 1
        assert res_dry.llamadas_llm == 0
        assert not out_path.exists()
        assert not state_path.exists()

        # Corrida 1: extrae evento de 1 fuente (c_e = 0) y marca ambos artículos procesados
        fake_1 = _FakeLLMClient(
            [
                json.dumps(
                    {
                        "eventos": [
                            {
                                "categoria": "conflicto_institucional",
                                "equipo": "Colo-Colo",
                                "jugador": None,
                                "p_ausencia": 0.0,
                                "fuente_oficial": False,
                                "resumen": "Sifup denuncia a Colo-Colo por incumplimiento laboral.",
                            }
                        ]
                    }
                )
            ]
        )
        res_1 = ejecutar_extraccion_incremental(
            input_path=raw_path,
            output_path=out_path,
            state_path=state_path,
            cliente=fake_1,
        )
        assert fake_1.llamadas == 1
        assert res_1.llamadas_llm == 1
        assert res_1.eventos_totales_deduplicados == 1
        assert res_1.eventos_confirmados == 0

        # Corrida 2 sin artículos nuevos: 0 llamadas al LLM
        fake_2 = _FakeLLMClient([])
        res_2 = ejecutar_extraccion_incremental(
            input_path=raw_path,
            output_path=out_path,
            state_path=state_path,
            cliente=fake_2,
        )
        assert fake_2.llamadas == 0
        assert res_2.articulos_nuevos == 0
        assert res_2.llamadas_llm == 0
        assert res_2.eventos_totales_deduplicados == 1

        # Corrida 3 con segunda fuente independiente -> se fusiona y alcanza c_e = 1
        art_2 = _articulo(
            source="La Tercera El Deportivo",
            title="Sifup arremete contra Colo-Colo tras grave incumplimiento laboral",
            summary="Denuncia formal del sindicato contra el club albo.",
            ts=t2,
            fetched_ts=t2 + timedelta(minutes=10),
            clubes=("Colo-Colo",),
        )
        archivo_raw.append_items([art_2])

        fake_3 = _FakeLLMClient(
            [
                json.dumps(
                    {
                        "eventos": [
                            {
                                "categoria": "conflicto_institucional",
                                "equipo": "Colo Colo",
                                "jugador": None,
                                "p_ausencia": 0.0,
                                "fuente_oficial": False,
                                "resumen": (
                                    "Denuncia del Sifup contra Colo-Colo "
                                    "por incumplimiento laboral."
                                ),
                            }
                        ]
                    }
                )
            ]
        )
        res_3 = ejecutar_extraccion_incremental(
            input_path=raw_path,
            output_path=out_path,
            state_path=state_path,
            cliente=fake_3,
        )
        assert fake_3.llamadas == 1
        assert res_3.articulos_nuevos == 1
        assert res_3.eventos_totales_deduplicados == 1
        assert res_3.eventos_confirmados == 1

        eventos_disco = ArchivoEventosJSONL(out_path).cargar()
        assert len(eventos_disco) == 1
        assert eventos_disco[0].c_e == 1
        assert eventos_disco[0].num_fuentes_independientes == 2
        # Anti-leakage: timestamp efectivo usa max(published_at_utc, fetched_at_utc)
        assert eventos_disco[0].timestamp_utc == t2 + timedelta(minutes=10)

        estado = ArchivoEstadoExtractor(state_path).cargar()
        assert estado.processed_item_ids == {art_1.item_id, art_ruido.item_id, art_2.item_id}
        assert estado.total_llm_calls == 2

    def test_error_transitorio_no_marca_procesado_y_respeta_max_llm_calls(
        self,
        tmp_path: Path,
    ) -> None:
        raw_path = tmp_path / "noticias_raw.jsonl"
        out_path = tmp_path / "eventos_deduplicados.jsonl"
        state_path = tmp_path / "extractor_state.json"

        t0 = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
        a1 = _articulo(
            source="AlAireLibre",
            title="Everton sufre desgarro de volante titular",
            summary="Descartado por lesión muscular.",
            ts=t0,
            fetched_ts=t0 + timedelta(minutes=5),
            clubes=("Everton",),
        )
        a2 = _articulo(
            source="En Cancha",
            title="Palestino confirma suspensión de su lateral por roja directa",
            summary="Tribunal de Disciplina aplicó una fecha.",
            ts=t0 + timedelta(minutes=1),
            fetched_ts=t0 + timedelta(minutes=5),
            clubes=("Palestino",),
        )
        a3 = _articulo(
            source="RedGol",
            title="La Serena presenta a su nuevo DT para la temporada",
            summary="Confirmado el nuevo técnico tras cambio de cuerpo técnico.",
            ts=t0 + timedelta(minutes=2),
            fetched_ts=t0 + timedelta(minutes=5),
            clubes=("Deportes La Serena",),
        )
        ArchivoNoticiasJSONL(raw_path).append_items([a1, a2, a3])

        # max_llm_calls=2: a1 falla transitoriamente, a2 triunfa, a3 queda diferido
        fake_1 = _FakeLLMClient(
            [
                TimeoutError("HTTP 429 rate limit"),
                json.dumps(
                    {
                        "eventos": [
                            {
                                "categoria": "suspension",
                                "equipo": "Palestino",
                                "jugador": "Dilan Zúñiga",
                                "p_ausencia": 1.0,
                                "fuente_oficial": True,
                                "resumen": "Suspendido una fecha por tarjeta roja directa.",
                            }
                        ]
                    }
                ),
            ]
        )
        res_1 = ejecutar_extraccion_incremental(
            input_path=raw_path,
            output_path=out_path,
            state_path=state_path,
            cliente=fake_1,
            max_llm_calls=2,
        )
        assert res_1.llamadas_llm == 1
        assert res_1.pendientes_por_limite == 1
        assert a1.item_id in res_1.errores_por_item
        estado_1 = ArchivoEstadoExtractor(state_path).cargar()
        assert a2.item_id in estado_1.processed_item_ids
        assert a1.item_id not in estado_1.processed_item_ids
        assert a3.item_id not in estado_1.processed_item_ids

        # Siguiente corrida procesa exactamente los 2 pendientes (a1 reintentado + a3)
        fake_2 = _FakeLLMClient(
            [
                json.dumps({"eventos": []}),
                json.dumps(
                    {
                        "eventos": [
                            {
                                "categoria": "cambio_dt",
                                "equipo": "Deportes La Serena",
                                "jugador": None,
                                "p_ausencia": 0.0,
                                "fuente_oficial": False,
                                "resumen": "Nuevo DT presentado en Deportes La Serena.",
                            }
                        ]
                    }
                ),
            ]
        )
        res_2 = ejecutar_extraccion_incremental(
            input_path=raw_path,
            output_path=out_path,
            state_path=state_path,
            cliente=fake_2,
        )
        assert res_2.articulos_nuevos == 2
        assert res_2.llamadas_llm == 2
        assert res_2.eventos_totales_deduplicados == 2
        assert res_2.errores_por_item == {}


class TestCadenaFallbackLLM:
    """Valida cadena multi-proveedor, circuit breaker, degradación json_object y env config."""

    def test_rotacion_fallback_y_circuit_breaker(self) -> None:
        http_429 = urllib.error.HTTPError(
            url="https://api.ejemplo/v1",
            code=429,
            msg="Too Many Requests",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"{}"),
        )
        http_401 = urllib.error.HTTPError(
            url="https://api.ejemplo/v1",
            code=401,
            msg="Unauthorized",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"{}"),
        )
        primario = _FakeLLMClient([http_429, http_429])
        secundario_invalido = _FakeLLMClient([http_401])
        terciario = _FakeLLMClient(
            [
                '{"eventos": []}',
                '{"eventos": []}',
                '{"eventos": []}',
            ]
        )

        fallback = FallbackLLMClient(
            [
                ("gemini", primario),
                ("groq", secundario_invalido),
                ("openrouter", terciario),
            ],
            max_errores_consecutivos=2,
        )

        schema = RespuestaExtraccionLLM.model_json_schema()
        # Llamada 1: gemini da 429 (1er fallo), groq da 401 (deshabilitado inmediato), openrouter OK
        assert fallback.complete_json("sys", "usr", schema) == '{"eventos": []}'
        assert "groq" in fallback.proveedores_deshabilitados
        assert "gemini" not in fallback.proveedores_deshabilitados

        # Llamada 2: gemini da 429 por 2ª vez consecutiva -> se deshabilita, openrouter OK
        assert fallback.complete_json("sys", "usr", schema) == '{"eventos": []}'
        assert "gemini" in fallback.proveedores_deshabilitados

        # Llamada 3: va directo a openrouter sin volver a llamar a gemini ni groq
        assert fallback.complete_json("sys", "usr", schema) == '{"eventos": []}'
        assert primario.llamadas == 2
        assert secundario_invalido.llamadas == 1
        assert terciario.llamadas == 3
        assert fallback.uso_por_proveedor == {"gemini": 0, "groq": 0, "openrouter": 3}

    def test_crear_cliente_desde_env_autodetecta_cadena_y_respeta_orden(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for var in (
            "LLM_API_KEY",
            "LLM_PROVIDER",
            "LLM_PROVIDERS",
            "GEMINI_API_KEY",
            "GROQ_API_KEY",
            "NVIDIA_API_KEY",
            "CEREBRAS_API_KEY",
            "OPENROUTER_API_KEY",
            "MISTRAL_API_KEY",
            "GITHUB_MODELS_TOKEN",
            "OPENAI_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)

        monkeypatch.setenv("GEMINI_API_KEY", "key-gemini")
        monkeypatch.setenv("GROQ_API_KEY", "key-groq")
        monkeypatch.setenv("OPENROUTER_API_KEY", "key-or")
        monkeypatch.setenv("NVIDIA_API_KEY", "key-nv")

        cliente = crear_cliente_llm_desde_env()
        assert isinstance(cliente, FallbackLLMClient)
        assert cliente.nombres_proveedores == ("groq", "gemini", "openrouter", "nvidia")

        # Respetar orden explícito y sintaxis proveedor:modelo (incluyendo :free)
        monkeypatch.setenv(
            "LLM_PROVIDERS",
            "groq:openai/gpt-oss-120b,gemini:gemini-3.5-flash-lite,"
            "gemini:gemini-3-flash-preview,openrouter:nvidia/nemotron-3.5-super-vl:free,"
            "nvidia:thinkingmachines/inkling-2-small",
        )
        cliente_orden = crear_cliente_llm_desde_env()
        assert isinstance(cliente_orden, FallbackLLMClient)
        assert cliente_orden.nombres_proveedores == (
            "groq:openai/gpt-oss-120b",
            "gemini:gemini-3.5-flash-lite",
            "gemini:gemini-3-flash-preview",
            "openrouter:nvidia/nemotron-3.5-super-vl:free",
            "nvidia:thinkingmachines/inkling-2-small",
        )

        # Proveedor único retorna cliente directo sin envoltorio
        monkeypatch.delenv("GROQ_API_KEY")
        monkeypatch.delenv("OPENROUTER_API_KEY")
        monkeypatch.delenv("NVIDIA_API_KEY")
        monkeypatch.delenv("LLM_PROVIDERS")
        cliente_unico = crear_cliente_llm_desde_env()
        assert isinstance(cliente_unico, GeminiClient)

    def test_openai_compatible_degrada_a_json_object_en_http_400(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cliente = OpenAICompatibleClient(
            api_key="test-key",
            model="llama-3.3-70b-versatile",
            base_url="https://api.groq.com/openai/v1",
            nombre="groq",
        )
        payloads_enviados: list[dict[str, Any]] = []

        def _fake_enviar(payload: dict[str, Any]) -> str:
            payloads_enviados.append(payload)
            if len(payloads_enviados) == 1:
                raise urllib.error.HTTPError(
                    url="https://api.groq.com/openai/v1/chat/completions",
                    code=400,
                    msg="Bad Request",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error": "json_schema unsupported"}'),
                )
            return '{"eventos": []}'

        monkeypatch.setattr(cliente, "_enviar", _fake_enviar)
        schema = RespuestaExtraccionLLM.model_json_schema()

        resp = cliente.complete_json("sys", "usr", schema)
        assert resp == '{"eventos": []}'
        assert len(payloads_enviados) == 2
        assert payloads_enviados[0]["response_format"]["type"] == "json_schema"
        assert payloads_enviados[1]["response_format"] == {"type": "json_object"}
        assert cliente.usar_json_schema is False
