"""Pruebas unitarias para el catálogo canónico de clubes chilenos y factores locales."""

import pytest

from ingesta.catalogo import (
    CATALOGO_CLUBES,
    CATALOGO_ESTADIOS,
    UMBRAL_ALTITUD_ALTA_M,
    EquipoNoEncontradoError,
    SuperficieEstadio,
    buscar_equipo,
    buscar_estadio,
    listar_clubes,
    normalizar_clave_equipo,
    normalizar_nombre_equipo,
    obtener_factores_locales,
    obtener_factores_partido,
    resolver_equipo,
)


class TestResolucionEquipos:
    """Verifica resolución de alias mediáticos, tildes, puntuación y apodos."""

    @pytest.mark.parametrize(
        ("entrada", "team_id_esperado", "nombre_esperado"),
        [
            ("Colo-Colo", "colo_colo", "Colo-Colo"),
            ("colo colo", "colo_colo", "Colo-Colo"),
            ("El Cacique", "colo_colo", "Colo-Colo"),
            ("Universidad de Chile", "u_de_chile", "Universidad de Chile"),
            ("La U", "u_de_chile", "Universidad de Chile"),
            ("U. de Chile", "u_de_chile", "Universidad de Chile"),
            ("Universidad Católica", "u_catolica", "Universidad Católica"),
            ("U. Catolica", "u_catolica", "Universidad Católica"),
            ("UC", "u_catolica", "Universidad Católica"),
            ("O'Higgins", "ohiggins", "O'Higgins"),
            ("O’Higgins", "ohiggins", "O'Higgins"),
            ("OHiggins", "ohiggins", "O'Higgins"),
            ("O Higgins", "ohiggins", "O'Higgins"),
            ("Ñublense", "nublense", "Ñublense"),
            ("nublense", "nublense", "Ñublense"),
            ("U. La Calera", "u_la_calera", "Unión La Calera"),
            ("Union Espanola", "u_espanola", "Unión Española"),
            ("Cobresal", "cobresal", "Cobresal"),
            ("Cobreloa", "cobreloa", "Cobreloa"),
        ],
    )
    def test_resuelve_alias_y_normalizacion(
        self,
        entrada: str,
        team_id_esperado: str,
        nombre_esperado: str,
    ) -> None:
        club = resolver_equipo(entrada)
        assert club.team_id == team_id_esperado
        assert club.nombre_oficial == nombre_esperado
        assert normalizar_nombre_equipo(entrada) == nombre_esperado

    def test_equipo_desconocido_lanza_error_y_buscar_retorna_none(self) -> None:
        assert buscar_equipo("Real Madrid") is None
        assert buscar_equipo("   ") is None
        with pytest.raises(EquipoNoEncontradoError):
            resolver_equipo("Equipo Inexistente FC")

    def test_normalizar_clave_remueve_tildes_y_signos(self) -> None:
        assert normalizar_clave_equipo("  Unión  Española! ") == "union espanola"
        assert normalizar_clave_equipo("O'Higgins") == "ohiggins"


class TestFactoresEstructuralesChile:
    """Verifica metadatos estructurales de altitud, superficie sintética y clubes grandes."""

    def test_altitud_en_el_salvador_y_calama(self) -> None:
        cobresal = obtener_factores_locales("Cobresal")
        cobreloa = obtener_factores_locales("Cobreloa")
        colo_colo = obtener_factores_locales("Colo-Colo")

        assert cobresal.es_altura is True
        assert cobresal.altitud_m >= UMBRAL_ALTITUD_ALTA_M
        assert cobreloa.es_altura is True
        assert cobreloa.altitud_m >= UMBRAL_ALTITUD_ALTA_M
        assert colo_colo.es_altura is False

    def test_superficie_sintetica(self) -> None:
        calera = obtener_factores_locales("La Calera")
        audax = obtener_factores_locales("Audax Italiano")
        copiapo = obtener_factores_locales("Copiapó")
        u_chile = obtener_factores_locales("La U")

        assert calera.es_sintetico is True
        assert audax.es_sintetico is True
        assert copiapo.es_sintetico is True
        assert u_chile.es_sintetico is False
        assert resolver_equipo("La Calera").superficie == SuperficieEstadio.SINTETICA

    def test_tres_clubes_grandes_y_consistencia_catalogo(self) -> None:
        clubes = listar_clubes()
        assert len(clubes) == len(CATALOGO_CLUBES)
        grandes = {c.team_id for c in clubes if c.es_grande}
        assert grandes == {"colo_colo", "u_de_chile", "u_catolica"}

    def test_resolucion_por_estadio_real_y_transicion_claro_arena(self) -> None:
        from datetime import date

        assert len(CATALOGO_ESTADIOS) >= 25
        # Alias ESPN del estadio sintético de La Calera
        est_calera = buscar_estadio("Estadio Municipal Nicolás Chahuán")
        assert est_calera is not None
        assert est_calera.es_sintetico_en() is True

        # Everton (pasto natural habitual) jugando de local en La Calera (sintético)
        fac_everton_calera = obtener_factores_partido(
            "Everton",
            estadio="Estadio Municipal Nicolás Chahuán",
        )
        assert fac_everton_calera is not None
        assert fac_everton_calera.es_sintetico is True
        assert fac_everton_calera.es_altura is False

        # Limache (sintético habitual) jugando en Valparaíso (pasto natural)
        fac_limache_valpo = obtener_factores_partido(
            "Deportes Limache",
            estadio="Estadio Elías Figueroa Brander",
        )
        assert fac_limache_valpo is not None
        assert fac_limache_valpo.es_sintetico is False

        # Claro Arena / San Carlos de Apoquindo: natural hasta 2022, sintético desde agosto 2025
        fac_uc_2022 = obtener_factores_partido(
            "Universidad Católica",
            estadio="Claro Arena",
            fecha=date(2022, 5, 1),
        )
        fac_uc_2026 = obtener_factores_partido(
            "Universidad Católica",
            estadio="Estadio San Carlos de Apoquindo",
            fecha=date(2026, 3, 15),
        )
        assert fac_uc_2022 is not None and fac_uc_2022.es_sintetico is False
        assert fac_uc_2026 is not None and fac_uc_2026.es_sintetico is True
        assert obtener_factores_locales("Universidad Católica").es_sintetico is True
