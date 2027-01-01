"""Pruebas unitarias para el capturador RSS, detector de clubes y archivo JSONL append-only."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ingesta.rss import (
    ArchivoNoticiasJSONL,
    RawNewsItem,
    ResultadoCapturaRSS,
    actualizar_salud_feeds,
    calcular_item_id,
    canonicalizar_url,
    detectar_clubes_en_texto,
    parsear_feed_xml,
)

_RSS_EJEMPLO = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Deportes Chile</title>
    <item>
      <title>Colo-Colo sufre baja sensible antes de visitar a Cobresal</title>
      <link>https://ejemplo.cl/noticias/baja-colo-colo?utm_source=rss&amp;utm_medium=feed</link>
      <description>
        &lt;p&gt;El &lt;b&gt;Cacique&lt;/b&gt; descarta titular en El Salvador.&lt;/p&gt;
      </description>
      <pubDate>Thu, 10 Apr 2026 14:30:00 -0400</pubDate>
    </item>
    <item>
      <title>Colo-Colo sufre baja sensible antes de visitar a Cobresal</title>
      <link>https://ejemplo.cl/noticias/baja-colo-colo?utm_source=twitter</link>
      <description>Misma URL sin UTM debe deduplicarse.</description>
      <pubDate>Thu, 10 Apr 2026 15:00:00 -0400</pubDate>
    </item>
    <item>
      <title>La U prepara cambios para enfrentar a la UC en el clasico</title>
      <link>https://ejemplo.cl/noticias/clasico-universitario</link>
      <description>Universidad de Chile recupera a su volante.</description>
      <pubDate>Thu, 10 Apr 2026 16:00:00 +0000</pubDate>
    </item>
  </channel>
</rss>
"""

_ATOM_EJEMPLO = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Feed Atom Chile</title>
  <entry>
    <title>O'Higgins confirma oncena ante Union La Calera</title>
    <link href="https://atom.cl/ohiggins-calera" />
    <summary>Duelo clave en Rancagua.</summary>
    <published>2026-04-11T12:00:00Z</published>
  </entry>
</feed>
"""


class TestParserRSSYAtom:
    """Valida parseo RSS 2.0 / Atom, limpieza HTML, normalización UTC y deduplicación URL."""

    def test_parsea_rss_normaliza_utc_limpia_html_y_deduplica_utm(self) -> None:
        fetched = datetime(2026, 4, 10, 19, 0, tzinfo=UTC)
        items = parsear_feed_xml(_RSS_EJEMPLO, source="AlAireLibre", fetched_at_utc=fetched)

        # El segundo item tiene la misma URL canónica (solo cambia utm_*)
        assert len(items) == 2

        # Orden descendente por published_at_utc (14:30 -04:00 = 18:30 UTC > 16:00 UTC)
        primero, segundo = items[0], items[1]
        assert primero.published_at_utc == datetime(2026, 4, 10, 18, 30, tzinfo=UTC)
        assert primero.fetched_at_utc == fetched
        assert "<p>" not in primero.summary
        assert "<b>" not in primero.summary
        assert "Cacique" in primero.summary
        assert set(primero.clubes_detectados) == {"Colo-Colo", "Cobresal"}

        assert set(segundo.clubes_detectados) == {
            "Universidad de Chile",
            "Universidad Católica",
        }

    def test_parsea_atom_correctamente(self) -> None:
        items = parsear_feed_xml(_ATOM_EJEMPLO, source="AtomCL")
        assert len(items) == 1
        assert items[0].url == "https://atom.cl/ohiggins-calera"
        assert items[0].published_at_utc == datetime(2026, 4, 11, 12, 0, tzinfo=UTC)
        assert set(items[0].clubes_detectados) == {"O'Higgins", "Unión La Calera"}

    def test_canonicalizacion_url_y_detector_clubes(self) -> None:
        u1 = canonicalizar_url("https://RedGol.cl/nota/123/?utm_source=x&id=7")
        u2 = canonicalizar_url("https://redgol.cl/nota/123?id=7&fbclid=abc")
        assert u1 == u2
        assert calcular_item_id("RedGol", u1, "A") == calcular_item_id("RedGol", u2, "B")

        assert "Ñublense" in detectar_clubes_en_texto("Nublense sorprende en Chillan")
        assert detectar_clubes_en_texto("Resumen de tenis ATP y NBA") == ()

    def test_desambigua_everton_inglaterra_y_descarta_promos_apuestas(self) -> None:
        assert detectar_clubes_en_texto("Everton cae ante Liverpool en Premier League") == ()
        assert detectar_clubes_en_texto(
            "Everton de Viña del Mar recibe a Colo-Colo en Sausalito"
        ) == (
            "Colo-Colo",
            "Everton",
        )
        assert (
            detectar_clubes_en_texto("Código promocional Betano REDVIP válido en Chile con Everton")
            == ()
        )

        rss_con_promo = b"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel><title>Feed</title>
          <item>
            <title>C\xc3\xb3digo promocional Tonybet REDVIP v\xc3\xa1lido en 2027</title>
            <link>https://ejemplo.cl/promo-tonybet</link>
            <description>Bono de bienvenida para apostar en Everton.</description>
            <pubDate>Thu, 10 Apr 2026 14:30:00 +0000</pubDate>
          </item>
          <item>
            <title>Cobresal suma una baja sensible antes del domingo</title>
            <link>https://ejemplo.cl/cobresal-baja</link>
            <description>El cuadro minero pierde a su delantero.</description>
            <pubDate>Thu, 10 Apr 2026 15:00:00 +0000</pubDate>
          </item>
        </channel></rss>"""
        items = parsear_feed_xml(rss_con_promo, source="RedGol")
        assert len(items) == 1
        assert items[0].url == "https://ejemplo.cl/cobresal-baja"

    def test_salud_feeds_alerta_tras_fallos_consecutivos_y_se_resetea(
        self,
        tmp_path: Path,
    ) -> None:
        health_path = tmp_path / "feed_health.json"
        res_fallo = ResultadoCapturaRSS(
            items=(),
            conteo_por_fuente={"RedGol": 10, "AlAireLibre": 0},
            errores_por_fuente={"AlAireLibre": "TimeoutError: timed out"},
        )
        _, alertas1 = actualizar_salud_feeds(res_fallo, state_path=health_path, umbral_alerta=2)
        assert alertas1 == []
        estado2, alertas2 = actualizar_salud_feeds(
            res_fallo, state_path=health_path, umbral_alerta=2
        )
        assert len(alertas2) == 1
        assert "AlAireLibre" in alertas2[0]
        assert estado2["AlAireLibre"].fallos_consecutivos == 2

        # Recuperación resetea el contador de fallos consecutivos
        res_ok = ResultadoCapturaRSS(
            items=(),
            conteo_por_fuente={"RedGol": 10, "AlAireLibre": 8},
            errores_por_fuente={},
        )
        estado3, alertas3 = actualizar_salud_feeds(res_ok, state_path=health_path, umbral_alerta=2)
        assert alertas3 == []
        assert estado3["AlAireLibre"].fallos_consecutivos == 0


class TestArchivoNoticiasJSONL:
    """Valida persistencia append-only, no sobrescritura y filtro anti-leakage por corte UTC."""

    def test_append_only_no_sobrescribe_ni_duplica(self, tmp_path: Path) -> None:
        ruta = tmp_path / "rss" / "noticias_raw.jsonl"
        archivo = ArchivoNoticiasJSONL(ruta)

        t0 = datetime(2026, 4, 10, 12, 0, tzinfo=UTC)
        original = RawNewsItem(
            source="RedGol",
            url="https://redgol.cl/nota-1",
            title="Titular pre-partido original",
            summary="Texto previo al partido.",
            published_at_utc=t0,
            fetched_at_utc=t0 + timedelta(minutes=5),
            clubes_detectados=("Colo-Colo",),
        )
        assert archivo.append_items([original]) == 1

        # Simular edición post-partido en la misma URL: NO debe sobrescribir ni agregarse
        editado_post = RawNewsItem(
            source="RedGol",
            url="https://redgol.cl/nota-1?utm_source=update",
            title="Titular EDITADO post-partido con resultado 3-0",
            summary="Crónica post-partido (leakage).",
            published_at_utc=t0,
            fetched_at_utc=t0 + timedelta(hours=6),
            clubes_detectados=("Colo-Colo",),
        )
        assert archivo.append_items([editado_post]) == 0

        cargados = archivo.cargar_items()
        assert len(cargados) == 1
        assert cargados[0].title == "Titular pre-partido original"

    def test_cargar_items_respeta_corte_anti_leakage_en_published_y_fetched(
        self,
        tmp_path: Path,
    ) -> None:
        archivo = ArchivoNoticiasJSONL(tmp_path / "raw.jsonl")
        cutoff = datetime(2026, 4, 10, 17, 15, tzinfo=UTC)

        valido = RawNewsItem(
            source="En Cancha",
            url="https://encancha.cl/1",
            title="Confirmada baja en Audax Italiano",
            summary="Pre-partido válido.",
            published_at_utc=cutoff - timedelta(hours=2),
            fetched_at_utc=cutoff - timedelta(hours=1),
            clubes_detectados=("Audax Italiano",),
        )
        publicado_despues = RawNewsItem(
            source="En Cancha",
            url="https://encancha.cl/2",
            title="Nota posterior al corte",
            summary="Fuera de ventana.",
            published_at_utc=cutoff + timedelta(minutes=10),
            fetched_at_utc=cutoff + timedelta(minutes=15),
            clubes_detectados=("Audax Italiano",),
        )
        capturado_despues = RawNewsItem(
            source="En Cancha",
            url="https://encancha.cl/3",
            title="Nota publicada antes pero capturada después del corte",
            summary="Riesgo de edición post-corte.",
            published_at_utc=cutoff - timedelta(hours=1),
            fetched_at_utc=cutoff + timedelta(minutes=30),
            clubes_detectados=("Audax Italiano",),
        )

        assert archivo.append_items([valido, publicado_despues, capturado_despues]) == 3

        filtrados = archivo.cargar_items(hasta_utc=cutoff, club="Audax Italiano")
        assert [it.url for it in filtrados] == ["https://encancha.cl/1"]

        with pytest.raises(ValueError, match="zona horaria"):
            archivo.cargar_items(hasta_utc=datetime(2026, 4, 10, 17, 15))
