"""Catálogo canónico de clubes y estadios de la Primera División de Chile.

Resuelve dos problemas clave del dominio documentados en `docs/IDEA_PROYECTO.md`:
1. *Entity resolution*: normaliza alias mediáticos y de distintas APIs hacia un
   `team_id` único (evitando errores de cruce entre RSS, FBref, API-Football, etc.).
2. Factores estructurales locales: altitud (El Salvador, Calama) y superficie
   sintética (La Calera, La Florida, Copiapó, etc.), además de la marca de clubes
   grandes (`es_grande`) para auditar sesgo de cobertura mediática.
"""

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

UMBRAL_ALTITUD_ALTA_M: int = 2000
_FECHA_SINTETICO_CLARO_ARENA = date(2025, 8, 1)


class SuperficieEstadio(StrEnum):
    """Tipo de superficie habitual de la localía principal del club."""

    NATURAL = "natural"
    SINTETICA = "sintetica"
    HIBRIDA = "hibrida"


class EquipoNoEncontradoError(KeyError):
    """Error lanzado cuando un nombre o alias de club no existe en el catálogo."""


@dataclass(frozen=True, slots=True)
class ClubInfo:
    """Metadatos canónicos y estructurales de un club chileno."""

    team_id: str
    nombre_oficial: str
    estadio: str
    ciudad: str
    altitud_m: int
    superficie: SuperficieEstadio
    es_grande: bool = False
    aliases: tuple[str, ...] = ()

    @property
    def es_altura(self) -> bool:
        """True si la localía supera el umbral estructural de altitud (>= 2000 m)."""
        return self.altitud_m >= UMBRAL_ALTITUD_ALTA_M

    @property
    def es_sintetico(self) -> bool:
        """True si la localía habitual utiliza césped sintético."""
        return self.superficie == SuperficieEstadio.SINTETICA


@dataclass(frozen=True, slots=True)
class EstadioInfo:
    """Metadatos estructurales de un estadio chileno (altitud y superficie)."""

    stadium_id: str
    nombre_oficial: str
    ciudad: str
    altitud_m: int
    superficie: SuperficieEstadio
    aliases: tuple[str, ...] = ()
    sintetico_desde: date | None = None

    @property
    def es_altura(self) -> bool:
        """True si el recinto supera el umbral estructural de altitud (>= 2000 m)."""
        return self.altitud_m >= UMBRAL_ALTITUD_ALTA_M

    def es_sintetico_en(self, fecha: date | datetime | None = None) -> bool:
        """True si el estadio contaba con césped sintético en la fecha dada."""
        if self.sintetico_desde is not None and fecha is not None:
            fecha_dia = fecha.date() if isinstance(fecha, datetime) else fecha
            return fecha_dia >= self.sintetico_desde
        return self.superficie == SuperficieEstadio.SINTETICA


@dataclass(frozen=True, slots=True)
class FactoresLocales:
    """Factores estructurales asociados a la localía o recinto de un partido en Chile."""

    team_id: str
    altitud_m: int
    es_altura: bool
    es_sintetico: bool
    estadio: str | None = None


_CLUBES_BASE: tuple[ClubInfo, ...] = (
    ClubInfo(
        team_id="colo_colo",
        nombre_oficial="Colo-Colo",
        estadio="Estadio Monumental David Arellano",
        ciudad="Santiago",
        altitud_m=580,
        superficie=SuperficieEstadio.NATURAL,
        es_grande=True,
        aliases=(
            "Colo-Colo",
            "Colo Colo",
            "CSD Colo-Colo",
            "Cacique",
            "El Cacique",
            "Albos",
            "Los Albos",
            "CC",
        ),
    ),
    ClubInfo(
        team_id="u_de_chile",
        nombre_oficial="Universidad de Chile",
        estadio="Estadio Nacional Julio Martínez Prádanos",
        ciudad="Santiago",
        altitud_m=570,
        superficie=SuperficieEstadio.NATURAL,
        es_grande=True,
        aliases=(
            "Universidad de Chile",
            "U. de Chile",
            "U de Chile",
            "Univ. de Chile",
            "Univ de Chile",
            "La U",
            "Azules",
            "Los Azules",
            "Romántico Viajero",
            "UCH",
        ),
    ),
    ClubInfo(
        team_id="u_catolica",
        nombre_oficial="Universidad Católica",
        estadio="Claro Arena",
        ciudad="Santiago",
        altitud_m=920,
        superficie=SuperficieEstadio.SINTETICA,
        es_grande=True,
        aliases=(
            "Universidad Católica",
            "Universidad Catolica",
            "CD Universidad Católica",
            "U. Católica",
            "U. Catolica",
            "U Catolica",
            "Univ. Católica",
            "Univ. Catolica",
            "UC",
            "Cruzados",
            "Los Cruzados",
        ),
    ),
    ClubInfo(
        team_id="cobresal",
        nombre_oficial="Cobresal",
        estadio="Estadio El Cobre",
        ciudad="El Salvador",
        altitud_m=2300,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Cobresal", "CD Cobresal", "Mineros", "Los Mineros"),
    ),
    ClubInfo(
        team_id="cobreloa",
        nombre_oficial="Cobreloa",
        estadio="Estadio Zorros del Desierto",
        ciudad="Calama",
        altitud_m=2260,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Cobreloa", "CD Cobreloa", "Zorros del Desierto", "Loínos", "Loinos"),
    ),
    ClubInfo(
        team_id="palestino",
        nombre_oficial="Palestino",
        estadio="Estadio Municipal de La Cisterna",
        ciudad="Santiago",
        altitud_m=580,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Palestino", "CD Palestino", "Árabes", "Arabes", "Baisanos", "Tino"),
    ),
    ClubInfo(
        team_id="u_espanola",
        nombre_oficial="Unión Española",
        estadio="Estadio Santa Laura",
        ciudad="Santiago",
        altitud_m=560,
        superficie=SuperficieEstadio.NATURAL,
        aliases=(
            "Unión Española",
            "Union Espanola",
            "U. Española",
            "U. Espanola",
            "Hispanos",
            "Los Hispanos",
        ),
    ),
    ClubInfo(
        team_id="audax_italiano",
        nombre_oficial="Audax Italiano",
        estadio="Estadio Bicentenario de La Florida",
        ciudad="Santiago",
        altitud_m=630,
        superficie=SuperficieEstadio.SINTETICA,
        aliases=("Audax Italiano", "Audax", "Itálicos", "Italicos", "Tanos"),
    ),
    ClubInfo(
        team_id="u_la_calera",
        nombre_oficial="Unión La Calera",
        estadio="Estadio Municipal Nicolás Chahuán Nazar",
        ciudad="La Calera",
        altitud_m=185,
        superficie=SuperficieEstadio.SINTETICA,
        aliases=(
            "Unión La Calera",
            "Union La Calera",
            "U. La Calera",
            "La Calera",
            "Cementeros",
            "ULC",
        ),
    ),
    ClubInfo(
        team_id="everton",
        nombre_oficial="Everton",
        estadio="Estadio Sausalito",
        ciudad="Viña del Mar",
        altitud_m=45,
        superficie=SuperficieEstadio.NATURAL,
        aliases=(
            "Everton",
            "Everton de Viña del Mar",
            "Everton Vina del Mar",
            "Everton CD",
            "Ruleteros",
            "Oro y Cielo",
        ),
    ),
    ClubInfo(
        team_id="coquimbo_unido",
        nombre_oficial="Coquimbo Unido",
        estadio="Estadio Francisco Sánchez Rumoroso",
        ciudad="Coquimbo",
        altitud_m=30,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Coquimbo Unido", "Coquimbo", "Piratas", "Los Piratas", "Aurinegros"),
    ),
    ClubInfo(
        team_id="huachipato",
        nombre_oficial="Huachipato",
        estadio="Estadio Huachipato-CAP Acero",
        ciudad="Talcahuano",
        altitud_m=15,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Huachipato", "CD Huachipato", "Acereros", "Los Acereros"),
    ),
    ClubInfo(
        team_id="nublense",
        nombre_oficial="Ñublense",
        estadio="Estadio Municipal Nelson Oyarzún Arenas",
        ciudad="Chillán",
        altitud_m=125,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Ñublense", "Nublense", "CD Ñublense", "Diablos Rojos"),
    ),
    ClubInfo(
        team_id="ohiggins",
        nombre_oficial="O'Higgins",
        estadio="Estadio El Teniente",
        ciudad="Rancagua",
        altitud_m=500,
        superficie=SuperficieEstadio.NATURAL,
        aliases=(
            "O'Higgins",
            "OHiggins",
            "O Higgins",
            "CD O'Higgins",
            "O'Higgins FC",
            "Celestes",
            "Capo de Provincia",
        ),
    ),
    ClubInfo(
        team_id="deportes_iquique",
        nombre_oficial="Deportes Iquique",
        estadio="Estadio Tierra de Campeones",
        ciudad="Iquique",
        altitud_m=15,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Deportes Iquique", "Iquique", "D. Iquique", "Dragones Celestes"),
    ),
    ClubInfo(
        team_id="deportes_copiapo",
        nombre_oficial="Deportes Copiapó",
        estadio="Estadio Luis Valenzuela Hermosilla",
        ciudad="Copiapó",
        altitud_m=390,
        superficie=SuperficieEstadio.SINTETICA,
        aliases=(
            "Deportes Copiapó",
            "Deportes Copiapo",
            "Copiapó",
            "Copiapo",
            "D. Copiapó",
            "León de Atacama",
        ),
    ),
    ClubInfo(
        team_id="deportes_la_serena",
        nombre_oficial="Deportes La Serena",
        estadio="Estadio La Portada",
        ciudad="La Serena",
        altitud_m=30,
        superficie=SuperficieEstadio.NATURAL,
        aliases=(
            "Deportes La Serena",
            "La Serena",
            "D. La Serena",
            "Papayeros",
            "Granates",
        ),
    ),
    ClubInfo(
        team_id="deportes_limache",
        nombre_oficial="Deportes Limache",
        estadio="Estadio Municipal Lucio Fariña Fernández",
        ciudad="Quillota",
        altitud_m=130,
        superficie=SuperficieEstadio.SINTETICA,
        aliases=("Deportes Limache", "Limache", "D. Limache", "Tomateros"),
    ),
    ClubInfo(
        team_id="curico_unido",
        nombre_oficial="Curicó Unido",
        estadio="Estadio La Granja",
        ciudad="Curicó",
        altitud_m=210,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Curicó Unido", "Curico Unido", "Curicó", "Curico", "Torteros"),
    ),
    ClubInfo(
        team_id="magallanes",
        nombre_oficial="Magallanes",
        estadio="Estadio Municipal Luis Navarro Avilés",
        ciudad="San Bernardo",
        altitud_m=570,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Magallanes", "Deportes Magallanes", "Manojito de Claveles", "Carabeleros"),
    ),
    ClubInfo(
        team_id="deportes_antofagasta",
        nombre_oficial="Deportes Antofagasta",
        estadio="Estadio Regional Calvo y Bascuñán",
        ciudad="Antofagasta",
        altitud_m=40,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Deportes Antofagasta", "Antofagasta", "D. Antofagasta", "Pumas", "CDA"),
    ),
    ClubInfo(
        team_id="santiago_wanderers",
        nombre_oficial="Santiago Wanderers",
        estadio="Estadio Elías Figueroa Brander",
        ciudad="Valparaíso",
        altitud_m=60,
        superficie=SuperficieEstadio.NATURAL,
        aliases=(
            "Santiago Wanderers",
            "S. Wanderers",
            "Unión Wanderers",
            "Union Wanderers",
            "Wanderers",
            "Caturros",
            "Decano",
        ),
    ),
    ClubInfo(
        team_id="u_de_concepcion",
        nombre_oficial="Universidad de Concepción",
        estadio="Estadio Ester Roa Rebolledo",
        ciudad="Concepción",
        altitud_m=15,
        superficie=SuperficieEstadio.NATURAL,
        aliases=(
            "Universidad de Concepción",
            "Universidad de Concepcion",
            "U. de Concepción",
            "U. de Concepcion",
            "Campanil",
        ),
    ),
    ClubInfo(
        team_id="deportes_concepcion",
        nombre_oficial="Deportes Concepción",
        estadio="Estadio Ester Roa Rebolledo",
        ciudad="Concepción",
        altitud_m=15,
        superficie=SuperficieEstadio.NATURAL,
        aliases=(
            "Deportes Concepción",
            "Deportes Concepcion",
            "D. Concepción",
            "León de Collao",
        ),
    ),
    ClubInfo(
        team_id="deportes_melipilla",
        nombre_oficial="Deportes Melipilla",
        estadio="Estadio Municipal Roberto Bravo Santibáñez",
        ciudad="Melipilla",
        altitud_m=170,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Deportes Melipilla", "Melipilla", "Potros"),
    ),
    ClubInfo(
        team_id="san_luis",
        nombre_oficial="San Luis de Quillota",
        estadio="Estadio Municipal Lucio Fariña Fernández",
        ciudad="Quillota",
        altitud_m=130,
        superficie=SuperficieEstadio.SINTETICA,
        aliases=("San Luis de Quillota", "San Luis", "Canarios", "Los Canarios"),
    ),
)


_ESTADIOS_BASE: tuple[EstadioInfo, ...] = (
    EstadioInfo(
        stadium_id="monumental",
        nombre_oficial="Estadio Monumental David Arellano",
        ciudad="Santiago",
        altitud_m=580,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Estadio Monumental", "Monumental David Arellano"),
    ),
    EstadioInfo(
        stadium_id="nacional",
        nombre_oficial="Estadio Nacional Julio Martínez Prádanos",
        ciudad="Santiago",
        altitud_m=570,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Estadio Nacional", "Nacional Julio Martínez Prádanos"),
    ),
    EstadioInfo(
        stadium_id="claro_arena",
        nombre_oficial="Claro Arena",
        ciudad="Santiago",
        altitud_m=920,
        superficie=SuperficieEstadio.SINTETICA,
        aliases=(
            "Estadio Claro Arena",
            "Estadio San Carlos de Apoquindo",
            "San Carlos de Apoquindo",
        ),
        sintetico_desde=_FECHA_SINTETICO_CLARO_ARENA,
    ),
    EstadioInfo(
        stadium_id="el_cobre",
        nombre_oficial="Estadio El Cobre",
        ciudad="El Salvador",
        altitud_m=2300,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("El Cobre", "Estadio El Cobre de El Salvador"),
    ),
    EstadioInfo(
        stadium_id="zorros_del_desierto",
        nombre_oficial="Estadio Zorros del Desierto",
        ciudad="Calama",
        altitud_m=2260,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Zorros del Desierto", "Estadio Municipal Zorros del Desierto"),
    ),
    EstadioInfo(
        stadium_id="la_cisterna",
        nombre_oficial="Estadio Municipal de La Cisterna",
        ciudad="Santiago",
        altitud_m=580,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Municipal de La Cisterna", "La Cisterna"),
    ),
    EstadioInfo(
        stadium_id="santa_laura",
        nombre_oficial="Estadio Santa Laura",
        ciudad="Santiago",
        altitud_m=560,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Estadio Santa Laura-Universidad SEK", "Santa Laura"),
    ),
    EstadioInfo(
        stadium_id="la_florida",
        nombre_oficial="Estadio Bicentenario de La Florida",
        ciudad="Santiago",
        altitud_m=630,
        superficie=SuperficieEstadio.SINTETICA,
        aliases=(
            "Estadio Municipal de La Florida",
            "Bicentenario de La Florida",
            "Estadio Bicentenario Municipal de La Florida",
        ),
    ),
    EstadioInfo(
        stadium_id="nicolas_chahuan",
        nombre_oficial="Estadio Municipal Nicolás Chahuán Nazar",
        ciudad="La Calera",
        altitud_m=185,
        superficie=SuperficieEstadio.SINTETICA,
        aliases=(
            "Estadio Municipal Nicolás Chahuán",
            "Nicolás Chahuán Nazar",
            "Nicolás Chahuán",
        ),
    ),
    EstadioInfo(
        stadium_id="sausalito",
        nombre_oficial="Estadio Sausalito",
        ciudad="Viña del Mar",
        altitud_m=45,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Sausalito",),
    ),
    EstadioInfo(
        stadium_id="francisco_sanchez_rumoroso",
        nombre_oficial="Estadio Francisco Sánchez Rumoroso",
        ciudad="Coquimbo",
        altitud_m=30,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Francisco Sánchez Rumoroso", "Estadio Municipal Francisco Sánchez Rumoroso"),
    ),
    EstadioInfo(
        stadium_id="huachipato_cap",
        nombre_oficial="Estadio Huachipato-CAP Acero",
        ciudad="Talcahuano",
        altitud_m=15,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Estadio CAP", "CAP Acero", "Estadio CAP-Acero"),
    ),
    EstadioInfo(
        stadium_id="nelson_oyarzun",
        nombre_oficial="Estadio Municipal Nelson Oyarzún Arenas",
        ciudad="Chillán",
        altitud_m=125,
        superficie=SuperficieEstadio.NATURAL,
        aliases=(
            "Estadio Municipal Oyarzún Arenas",
            "Nelson Oyarzún Arenas",
            "Estadio Bicentenario Municipal Nelson Oyarzún",
        ),
    ),
    EstadioInfo(
        stadium_id="el_teniente",
        nombre_oficial="Estadio El Teniente",
        ciudad="Rancagua",
        altitud_m=500,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("El Teniente", "Estadio El Teniente de Rancagua"),
    ),
    EstadioInfo(
        stadium_id="tierra_de_campeones",
        nombre_oficial="Estadio Tierra de Campeones",
        ciudad="Iquique",
        altitud_m=15,
        superficie=SuperficieEstadio.NATURAL,
        aliases=(
            "Estadio Tierra de Campeones Ramón Estay Saavedra",
            "Estadio Tierra de Campeones (old)",
            "Tierra de Campeones",
        ),
    ),
    EstadioInfo(
        stadium_id="luis_valenzuela_hermosilla",
        nombre_oficial="Estadio Luis Valenzuela Hermosilla",
        ciudad="Copiapó",
        altitud_m=390,
        superficie=SuperficieEstadio.SINTETICA,
        aliases=("Luis Valenzuela Hermosilla",),
    ),
    EstadioInfo(
        stadium_id="la_portada",
        nombre_oficial="Estadio La Portada",
        ciudad="La Serena",
        altitud_m=30,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("La Portada", "Estadio La Portada de La Serena"),
    ),
    EstadioInfo(
        stadium_id="lucio_farina",
        nombre_oficial="Estadio Municipal Lucio Fariña Fernández",
        ciudad="Quillota",
        altitud_m=130,
        superficie=SuperficieEstadio.SINTETICA,
        aliases=("Estadio Lucio Fariña Fernández", "Lucio Fariña Fernández", "Lucio Fariña"),
    ),
    EstadioInfo(
        stadium_id="la_granja",
        nombre_oficial="Estadio La Granja",
        ciudad="Curicó",
        altitud_m=210,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("La Granja", "Estadio Bicentenario La Granja"),
    ),
    EstadioInfo(
        stadium_id="luis_navarro_aviles",
        nombre_oficial="Estadio Municipal Luis Navarro Avilés",
        ciudad="San Bernardo",
        altitud_m=570,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Luis Navarro Avilés",),
    ),
    EstadioInfo(
        stadium_id="calvo_y_bascunan",
        nombre_oficial="Estadio Regional Calvo y Bascuñán",
        ciudad="Antofagasta",
        altitud_m=40,
        superficie=SuperficieEstadio.NATURAL,
        aliases=(
            "Estadio Bicentenario Calvo y Bascuñán",
            "Calvo y Bascuñán",
        ),
    ),
    EstadioInfo(
        stadium_id="elias_figueroa",
        nombre_oficial="Estadio Elías Figueroa Brander",
        ciudad="Valparaíso",
        altitud_m=60,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Elías Figueroa Brander", "Estadio Playa Ancha"),
    ),
    EstadioInfo(
        stadium_id="ester_roa",
        nombre_oficial="Estadio Ester Roa Rebolledo",
        ciudad="Concepción",
        altitud_m=15,
        superficie=SuperficieEstadio.NATURAL,
        aliases=(
            "Estadio Municipal Alcaldesa Ester Roa Rebolledo",
            "Ester Roa Rebolledo",
        ),
    ),
    EstadioInfo(
        stadium_id="roberto_bravo",
        nombre_oficial="Estadio Municipal Roberto Bravo Santibáñez",
        ciudad="Melipilla",
        altitud_m=170,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Roberto Bravo Santibáñez",),
    ),
    EstadioInfo(
        stadium_id="jorge_silva_valenzuela",
        nombre_oficial="Estadio Municipal Jorge Silva Valenzuela",
        ciudad="San Fernando",
        altitud_m=340,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Jorge Silva Valenzuela",),
    ),
    EstadioInfo(
        stadium_id="la_pintana",
        nombre_oficial="Estadio Municipal de La Pintana",
        ciudad="Santiago",
        altitud_m=620,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Municipal de La Pintana",),
    ),
    EstadioInfo(
        stadium_id="fiscal_talca",
        nombre_oficial="Estadio Fiscal de Talca",
        ciudad="Talca",
        altitud_m=105,
        superficie=SuperficieEstadio.NATURAL,
        aliases=("Estadio Fiscal", "Estadio Bicentenario Fiscal de Talca"),
    ),
)


def normalizar_clave_equipo(nombre: str) -> str:
    """Normaliza un nombre de equipo a una clave ASCII en minúsculas sin acentos ni puntuación."""
    sin_apostrofes = re.sub(r"['’`]", "", nombre)
    descompuesto = unicodedata.normalize("NFKD", sin_apostrofes)
    sin_acentos = "".join(ch for ch in descompuesto if not unicodedata.combining(ch))
    solo_alfanum = re.sub(r"[^a-zA-Z0-9]+", " ", sin_acentos)
    return " ".join(solo_alfanum.casefold().split())


def _construir_indices(
    clubes: tuple[ClubInfo, ...],
) -> tuple[dict[str, ClubInfo], dict[str, ClubInfo]]:
    por_id: dict[str, ClubInfo] = {}
    por_alias: dict[str, ClubInfo] = {}

    for club in clubes:
        if club.team_id in por_id:
            raise ValueError(f"team_id duplicado en el catálogo: {club.team_id!r}")
        por_id[club.team_id] = club

        claves = (club.team_id, club.nombre_oficial, *club.aliases)
        for raw in claves:
            clave = normalizar_clave_equipo(raw)
            if not clave:
                continue
            existente = por_alias.get(clave)
            if existente is not None and existente.team_id != club.team_id:
                raise ValueError(
                    f"Colisión de alias {raw!r} (clave={clave!r}) entre "
                    f"{existente.team_id!r} y {club.team_id!r}."
                )
            por_alias[clave] = club

    return por_id, por_alias


def _construir_indices_estadios(
    estadios: tuple[EstadioInfo, ...],
) -> tuple[dict[str, EstadioInfo], dict[str, EstadioInfo]]:
    por_id: dict[str, EstadioInfo] = {}
    por_alias: dict[str, EstadioInfo] = {}

    for est in estadios:
        if est.stadium_id in por_id:
            raise ValueError(f"stadium_id duplicado en el catálogo: {est.stadium_id!r}")
        por_id[est.stadium_id] = est

        for raw in (est.stadium_id, est.nombre_oficial, *est.aliases):
            clave = normalizar_clave_equipo(raw)
            if not clave:
                continue
            existente = por_alias.get(clave)
            if existente is not None and existente.stadium_id != est.stadium_id:
                raise ValueError(
                    f"Colisión de alias de estadio {raw!r} (clave={clave!r}) entre "
                    f"{existente.stadium_id!r} y {est.stadium_id!r}."
                )
            por_alias[clave] = est

    return por_id, por_alias


CATALOGO_CLUBES, _INDICE_ALIAS = _construir_indices(_CLUBES_BASE)
CATALOGO_ESTADIOS, _INDICE_ESTADIOS = _construir_indices_estadios(_ESTADIOS_BASE)


def buscar_estadio(nombre: str | None) -> EstadioInfo | None:
    """Busca un estadio chileno por `stadium_id`, nombre oficial o alias ESPN/prensa."""
    if not isinstance(nombre, str):
        return None
    clave = normalizar_clave_equipo(nombre)
    if not clave:
        return None
    return _INDICE_ESTADIOS.get(clave)


def buscar_equipo(nombre: str) -> ClubInfo | None:
    """Busca un club por `team_id`, nombre oficial o alias; retorna `None` si no existe."""
    if not isinstance(nombre, str):
        return None
    clave = normalizar_clave_equipo(nombre)
    if not clave:
        return None
    return _INDICE_ALIAS.get(clave)


def resolver_equipo(nombre: str) -> ClubInfo:
    """Resuelve un nombre o alias al `ClubInfo` canónico o lanza `EquipoNoEncontradoError`."""
    club = buscar_equipo(nombre)
    if club is None:
        raise EquipoNoEncontradoError(f"Equipo no encontrado en el catálogo chileno: {nombre!r}.")
    return club


def normalizar_nombre_equipo(nombre: str) -> str:
    """Retorna el `nombre_oficial` canónico de un club chileno."""
    return resolver_equipo(nombre).nombre_oficial


def obtener_factores_locales(home_team: str) -> FactoresLocales:
    """Retorna los factores estructurales (altitud y pasto sintético) de la localía del club."""
    club = resolver_equipo(home_team)
    return FactoresLocales(
        team_id=club.team_id,
        altitud_m=club.altitud_m,
        es_altura=club.es_altura,
        es_sintetico=club.es_sintetico,
        estadio=club.estadio,
    )


def obtener_factores_partido(
    home_team: str,
    *,
    estadio: str | None = None,
    fecha: date | datetime | None = None,
) -> FactoresLocales | None:
    """Resuelve altitud y superficie usando el estadio real del partido si está registrado.

    Si `estadio` es `None` o no existe en `CATALOGO_ESTADIOS`, cae al estadio habitual
    del club local (`buscar_equipo(home_team)`). Considera transiciones históricas de
    superficie (ej. Claro Arena / San Carlos de Apoquindo desde agosto de 2025).
    """
    club = buscar_equipo(home_team)
    est_info = buscar_estadio(estadio) if estadio else None
    if est_info is None and club is not None:
        est_info = buscar_estadio(club.estadio)

    if est_info is not None:
        return FactoresLocales(
            team_id=club.team_id if club is not None else est_info.stadium_id,
            altitud_m=est_info.altitud_m,
            es_altura=est_info.es_altura,
            es_sintetico=est_info.es_sintetico_en(fecha),
            estadio=est_info.nombre_oficial,
        )

    if club is not None:
        return FactoresLocales(
            team_id=club.team_id,
            altitud_m=club.altitud_m,
            es_altura=club.es_altura,
            es_sintetico=club.es_sintetico,
            estadio=club.estadio,
        )
    return None


def es_estadio_alternativo(home_team: str, estadio: str | None) -> bool:
    """True si el partido se juega en un recinto mapeado distinto al habitual del local."""
    if not estadio:
        return False
    club = buscar_equipo(home_team)
    if club is None:
        return False
    est_partido = buscar_estadio(estadio)
    est_club = buscar_estadio(club.estadio)
    if est_partido is None or est_club is None:
        return False
    return est_partido.stadium_id != est_club.stadium_id


def listar_clubes() -> tuple[ClubInfo, ...]:
    """Retorna todos los clubes registrados en el catálogo."""
    return _CLUBES_BASE
