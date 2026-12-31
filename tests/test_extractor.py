"""Pruebas unitarias para el extractor estructurado LLM y su pre-filtro determinista."""

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from ingesta.rss import RawNewsItem
from noticias.extractor import (
    ConfiguracionLLMError,
    construir_prompt_extraccion,
    crear_cliente_llm_desde_env,
    es_articulo_relevante,
    extraer_eventos,
    extraer_y_deduplicar_lote,
    parsear_respuesta_llm,
)
from noticias.schemas import CategoriaEvento


class _FakeLLMClient:
    """Cliente LLM determinista en memoria para pruebas offline."""

    def __init__(self, respuestas: list[str]) -> None:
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
        return self._respuestas.pop(0)


def _articulo(
    *,
    source: str,
    title: str,
    summary: str,
    ts: datetime | None = None,
    clubes: tuple[str, ...] = (),
) -> RawNewsItem:
    return RawNewsItem(
        source=source,
        url=f"https://ejemplo.cl/{source.lower().replace(' ', '-')}/{abs(hash(title))}",
        title=title,
        summary=summary,
        published_at_utc=ts or datetime(2026, 4, 10, 14, 0, tzinfo=UTC),
        clubes_detectados=clubes,
    )


class TestPrefiltroRelevancia:
    """Verifica ahorro de llamadas LLM descartando notas fuera de taxonomía o sin clubes CL."""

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


class TestExtraccionEstructuradaYAnclaje:
    """Valida parseo estricto, normalización de club, descarte extranjero y flujo end-to-end."""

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

        # Solo 2 llamadas al LLM (art_ruido filtrado antes de invocar al cliente)
        assert fake.llamadas == 2
        assert fake.ultimo_schema is not None
        assert "eventos" in fake.ultimo_schema.get("properties", {})

        # Los 2 reportes de fuentes distintas se fusionan en 1 evento confirmado (c_e == 1)
        assert len(eventos) == 1
        ev = eventos[0]
        assert ev.equipo == "Cobresal"
        assert ev.jugador == "Leandro Requena"
        assert ev.categoria == CategoriaEvento.BAJA_FISICA
        assert ev.c_e == 1
        assert ev.num_fuentes_independientes == 2
        assert ev.timestamp_utc == t2

    def test_prompt_y_error_sin_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        with pytest.raises(ConfiguracionLLMError, match="LLM_API_KEY"):
            crear_cliente_llm_desde_env()

        art = _articulo(
            source="RedGol",
            title="Audax Italiano prepara rotación por Copa Sudamericana",
            summary="El DT guardará titulares este fin de semana.",
            ts=datetime(2026, 4, 10, 12, 0, tzinfo=UTC) + timedelta(hours=1),
            clubes=("Audax Italiano",),
        )
        sys_p, usr_p = construir_prompt_extraccion(art)
        assert "rotacion_copa" in sys_p
        assert "Audax Italiano" in usr_p

        # Sin prefiltro y sin API key debe lanzar ConfiguracionLLMError
        with pytest.raises(ConfiguracionLLMError):
            extraer_eventos(art, aplicar_prefiltro=False)
