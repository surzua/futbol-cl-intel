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
from enum import StrEnum

UMBRAL_ALTITUD_ALTA_M: int = 2000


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
class FactoresLocales:
    """Factores estructurales asociados a la localía de un partido en Chile."""

    team_id: str
    altitud_m: int
    es_altura: bool
    es_sintetico: bool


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
        superficie=SuperficieEstadio.NATURAL,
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


CATALOGO_CLUBES, _INDICE_ALIAS = _construir_indices(_CLUBES_BASE)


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
    )


def listar_clubes() -> tuple[ClubInfo, ...]:
    """Retorna todos los clubes registrados en el catálogo."""
    return _CLUBES_BASE
