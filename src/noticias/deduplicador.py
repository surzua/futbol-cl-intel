"""Deduplicación semántica y fusión de fuentes independientes de noticias.

Agrupa reportes redundantes de un mismo hecho deportivo/institucional dentro de una
ventana temporal configurable para activar el filtro anti-humo (`c_e = 1` cuando
>= 2 fuentes independientes o una fuente oficial respaldan el mismo evento).

Garantía anti-*leakage*:
    Al fusionar un grupo de reportes, el `timestamp_utc` resultante es el **máximo**
    (más reciente) del grupo, reflejando el instante real en que el evento alcanzó su
    nivel de confirmación y evitando atribuir retroactivamente `c_e = 1` a un instante
    previo en que solo existía un rumor de una sola fuente.
"""

import re
import unicodedata
from collections.abc import Callable, Sequence

from ingesta.catalogo import buscar_equipo
from noticias.schemas import CategoriaEvento, NewsEvent

VENTANA_HORAS_DEFAULT: float = 72.0
UMBRAL_SIMILITUD_DEFAULT: float = 0.22

_CATEGORIAS_FISICAS: frozenset[CategoriaEvento] = frozenset(
    {CategoriaEvento.BAJA_FISICA, CategoriaEvento.DUDA_FISICA}
)
_STOPWORDS_ES: frozenset[str] = frozenset(
    {
        "de",
        "del",
        "la",
        "las",
        "el",
        "los",
        "en",
        "por",
        "para",
        "con",
        "sin",
        "una",
        "uno",
        "unos",
        "unas",
        "que",
        "se",
        "su",
        "sus",
        "al",
        "ante",
        "tras",
        "sobre",
        "entre",
        "fue",
        "ser",
        "esta",
        "este",
        "pero",
        "mas",
        "como",
        "club",
        "equipo",
        "jugador",
        "partido",
        "fecha",
    }
)


def _normalizar_texto(texto: str) -> str:
    descompuesto = unicodedata.normalize("NFKD", texto)
    sin_acentos = "".join(ch for ch in descompuesto if not unicodedata.combining(ch))
    limpio = re.sub(r"[^a-zA-Z0-9]+", " ", sin_acentos)
    return " ".join(limpio.casefold().split())


def _canonicalizar_equipo(equipo: str) -> str:
    club = buscar_equipo(equipo)
    return club.nombre_oficial if club is not None else equipo.strip()


def _tokens_significativos(texto: str) -> set[str]:
    norm = _normalizar_texto(texto)
    return {tok for tok in norm.split() if len(tok) >= 3 and tok not in _STOPWORDS_ES}


def _trigramas_caracteres(texto: str) -> set[str]:
    norm = _normalizar_texto(texto)
    if len(norm) < 3:
        return {norm} if norm else set()
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def similitud_resumen(texto_a: str, texto_b: str) -> float:
    """Similitud híbrida Jaccard sobre tokens significativos y trigramas de caracteres."""
    tok_a = _tokens_significativos(texto_a)
    tok_b = _tokens_significativos(texto_b)
    jacc_tok = len(tok_a & tok_b) / len(tok_a | tok_b) if (tok_a and tok_b) else 0.0

    tri_a = _trigramas_caracteres(texto_a)
    tri_b = _trigramas_caracteres(texto_b)
    jacc_tri = len(tri_a & tri_b) / len(tri_a | tri_b) if (tri_a and tri_b) else 0.0

    return 0.55 * jacc_tok + 0.45 * jacc_tri


def jugadores_coinciden(jugador_a: str | None, jugador_b: str | None) -> bool:
    """Determina si dos nombres de jugador se refieren al mismo futbolista.

    Soporta variantes habituales de prensa chilena: nombre completo vs. apellido solo
    (`"Arturo Vidal"` vs `"Vidal"`), inicial + apellido (`"A. Vidal"` vs `"Arturo Vidal"`)
    y diferencias de tildes o puntuación.
    """
    if jugador_a is None or jugador_b is None:
        return jugador_a is None and jugador_b is None

    norm_a = _normalizar_texto(jugador_a)
    norm_b = _normalizar_texto(jugador_b)
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True

    toks_a = norm_a.split()
    toks_b = norm_b.split()

    # Subconjunto directo de tokens (ej. "Vidal" dentro de "Arturo Vidal")
    set_a = {t for t in toks_a if len(t) >= 3}
    set_b = {t for t in toks_b if len(t) >= 3}
    if set_a and set_b:
        if len(set_a) == 1 and set_a.issubset(set_b):
            # Exigir coincidencia con el apellido (no primer token si hay >=2 tokens distintos)
            tok_unico = next(iter(set_a))
            return tok_unico in toks_b[1:] or len(toks_b) == 1
        if len(set_b) == 1 and set_b.issubset(set_a):
            tok_unico = next(iter(set_b))
            return tok_unico in toks_a[1:] or len(toks_a) == 1

    # Inicial + apellido o nombre + primer apellido dentro de nombre compuesto
    # (ej. "A. Vidal" vs "Arturo Vidal", "Arturo Vidal" vs "Arturo Erasmo Vidal Pardo",
    # "Fernando de Paul" vs "F. de Paul")
    if len(toks_a) >= 2 and len(toks_b) >= 2:
        ini_a, ini_b = toks_a[0], toks_b[0]
        primer_nombre_coincide = ini_a == ini_b or (
            ini_a[0] == ini_b[0] and (len(ini_a) == 1 or len(ini_b) == 1)
        )
        if primer_nombre_coincide:
            if toks_a[-1] == toks_b[-1]:
                return True
            # Apellido principal del nombre más corto contenido en los apellidos del más largo
            resto_a = [t for t in toks_a[1:] if len(t) >= 3]
            resto_b = [t for t in toks_b[1:] if len(t) >= 3]
            if resto_a and resto_b:
                if len(resto_a) <= len(resto_b) and all(t in resto_b for t in resto_a):
                    return True
                if len(resto_b) < len(resto_a) and all(t in resto_a for t in resto_b):
                    return True

    return False


def _categorias_compatibles(
    cat_a: CategoriaEvento,
    cat_b: CategoriaEvento,
    *,
    fusionar_fisicas: bool,
) -> bool:
    if cat_a == cat_b:
        return True
    return fusionar_fisicas and (cat_a in _CATEGORIAS_FISICAS and cat_b in _CATEGORIAS_FISICAS)


def _son_mismo_evento(
    ev_a: NewsEvent,
    ev_b: NewsEvent,
    *,
    ventana_horas: float,
    umbral_similitud: float,
    fusionar_fisicas: bool,
    fn_similitud: Callable[[str, str], float],
) -> bool:
    if _canonicalizar_equipo(ev_a.equipo) != _canonicalizar_equipo(ev_b.equipo):
        return False

    if not _categorias_compatibles(
        ev_a.categoria,
        ev_b.categoria,
        fusionar_fisicas=fusionar_fisicas,
    ):
        return False

    delta_horas = abs((ev_a.timestamp_utc - ev_b.timestamp_utc).total_seconds()) / 3600.0
    if delta_horas > ventana_horas:
        return False

    # Eventos asociados a un jugador específico
    if ev_a.jugador is not None or ev_b.jugador is not None:
        return jugadores_coinciden(ev_a.jugador, ev_b.jugador)

    # Eventos a nivel de club (jugador is None)
    if ev_a.categoria == CategoriaEvento.CAMBIO_DT:
        return True

    return fn_similitud(ev_a.resumen, ev_b.resumen) >= umbral_similitud


def _fusionar_grupo(grupo: Sequence[NewsEvent]) -> NewsEvent:
    ordenados = sorted(grupo, key=lambda e: e.timestamp_utc)
    mas_reciente = ordenados[-1]

    equipo = _canonicalizar_equipo(mas_reciente.equipo)

    # Elegir nombre de jugador más completo del grupo
    jugadores = [e.jugador for e in ordenados if e.jugador is not None]
    jugador = max(jugadores, key=len) if jugadores else None

    # Acumular fuentes únicas preservando orden de aparición
    fuentes: list[str] = []
    for ev in ordenados:
        fuentes.extend(ev.fuentes)
    fuente_oficial = any(ev.fuente_oficial for ev in ordenados)

    # Preferir el reporte oficial más reciente si existe; si no, el reporte más reciente
    oficiales = [e for e in ordenados if e.fuente_oficial]
    referencia = oficiales[-1] if oficiales else mas_reciente

    # Si se fusionaron baja_fisica y duda_fisica, prevalece el estado de la referencia
    # o baja_fisica si el reporte más reciente confirmó descarte (p_ausencia >= 0.85)
    categoria = referencia.categoria
    if any(e.categoria == CategoriaEvento.BAJA_FISICA for e in ordenados) and (
        referencia.p_ausencia >= 0.85
    ):
        categoria = CategoriaEvento.BAJA_FISICA

    # Timestamp máximo del grupo: instante real en que se alcanzó la confirmación acumulada
    timestamp_confirmacion = mas_reciente.timestamp_utc

    return NewsEvent(
        categoria=categoria,
        equipo=equipo,
        jugador=jugador,
        p_ausencia=referencia.p_ausencia,
        fuentes=fuentes,
        fuente_oficial=fuente_oficial,
        timestamp_utc=timestamp_confirmacion,
        resumen=referencia.resumen,
    )


def deduplicar_eventos(
    eventos: Sequence[NewsEvent],
    *,
    ventana_horas: float = VENTANA_HORAS_DEFAULT,
    umbral_similitud: float = UMBRAL_SIMILITUD_DEFAULT,
    fusionar_fisicas: bool = True,
    fn_similitud: Callable[[str, str], float] = similitud_resumen,
) -> list[NewsEvent]:
    """Agrupa reportes redundantes del mismo evento acumulando sus fuentes independientes.

    Args:
        eventos: Secuencia de `NewsEvent` extraídos de una o más fuentes.
        ventana_horas: Máxima separación temporal (en horas) para fusionar dos reportes.
        umbral_similitud: Umbral mínimo de similitud léxica/semántica `[0, 1]` para
            fusionar eventos de club (`jugador=None`, excepto `cambio_dt`).
        fusionar_fisicas: Si es `True`, agrupa `duda_fisica` y `baja_fisica` del mismo
            jugador dentro de la ventana temporal.
        fn_similitud: Función de similitud opcional (permite inyectar embeddings luego).

    Returns:
        Lista de `NewsEvent` deduplicados y ordenados cronológicamente por `timestamp_utc`.
    """
    if ventana_horas < 0.0:
        raise ValueError(f"ventana_horas debe ser >= 0; recibido {ventana_horas}.")
    if not (0.0 <= umbral_similitud <= 1.0):
        raise ValueError(f"umbral_similitud debe estar en [0, 1]; recibido {umbral_similitud}.")
    if not eventos:
        return []

    ordenados = sorted(eventos, key=lambda e: e.timestamp_utc)
    grupos: list[list[NewsEvent]] = []

    for evento in ordenados:
        grupo_destino: list[NewsEvent] | None = None
        for grupo in grupos:
            # Comparar contra el último evento del grupo (y cualquier miembro del grupo)
            if any(
                _son_mismo_evento(
                    miembro,
                    evento,
                    ventana_horas=ventana_horas,
                    umbral_similitud=umbral_similitud,
                    fusionar_fisicas=fusionar_fisicas,
                    fn_similitud=fn_similitud,
                )
                for miembro in grupo
            ):
                grupo_destino = grupo
                break

        if grupo_destino is None:
            grupos.append([evento])
        else:
            grupo_destino.append(evento)

    fusionados = [_fusionar_grupo(g) for g in grupos]
    fusionados.sort(key=lambda e: (e.timestamp_utc, e.equipo, e.categoria.value))
    return fusionados
