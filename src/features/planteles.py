"""Generación de perfiles `PerfilJugadorXI` por club para activar `δ_XI` en producción.

Transforma estadísticas individuales consolidadas (`EstadisticaJugador`) en perfiles
regularizados por 90 minutos listos para `features.delta_xi` y `features.shadow_mode`:

    1. Calcula índices brutos por 90 minutos de contribución ofensiva y defensiva
       sensibles a la posición (`G`, `D`, `M`, `F`).
    2. Estima baselines de reemplazo por posición en toda la liga y aplica contracción
       empírica Bayesiana (`m_0` minutos) para evitar ruido por muestras pequeñas y dar
       fallback conservador a clubes recién ascendidos o debutantes.
    3. Escala los valores a unidades log-lineales de tasa de goles (`ln(λ)`), acotando el
       diferencial individual `v_titular - v_reemplazo` a rangos futbolísticamente realistas.
    4. Identifica el XI habitual de cada club por minutos/titularidades móviles respetando
       estructura posicional mínima (`1 G`, `>=3 D`, `>=2 M`, `>=1 F`) y estima el perfil
       del reemplazo esperado a partir de los suplentes del mismo puesto.

Uso CLI:
    uv run python -m features.planteles --season 2027 --prior-season 2026
    uv run python -m features.planteles --season 2026 --no-prior --stdout
"""

import argparse
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from features.delta_xi import PerfilJugadorXI
from ingesta.catalogo import buscar_equipo
from ingesta.jugadores import (
    ESPNPlayerStatsConnector,
    EstadisticaJugador,
    PosicionJugador,
    cargar_estadisticas_jugadores_csv,
    cargar_estadisticas_jugadores_jsonl,
    consolidar_planteles_temporada,
    normalizar_posicion,
)
from ingesta.stats import AlineacionPartido, ESPNChileConnector
from noticias.deduplicador import jugadores_coinciden

logger = logging.getLogger(__name__)

DEFAULT_SQUADS_PATH = Path("data/processed/planteles_xi.json")
DEFAULT_CACHE_DIR = Path("data/raw/espn")

# Hiperparámetros conservadores de regularización y escala en ln(λ)
MINUTOS_PRIOR_SHRINKAGE_DEFAULT: float = 600.0
MINUTOS_PRIOR_REEMPLAZO_DEFAULT: float = 300.0
MIN_MINUTOS_TITULAR_DEFAULT: float = 90.0
MIN_MINUTOS_MUESTRA_PRIOR: float = 180.0

ESCALA_OF_LOG_LAMBDA: float = 0.22
ESCALA_DEF_LOG_LAMBDA: float = 0.50  # Calibrado para igualar dispersión de Δdef con Δof
DELTA_JUGADOR_MIN: float = 0.0  # Una baja involuntaria de titular nunca bonifica λ
DELTA_JUGADOR_MAX: float = 0.18
MIN_MINUTOS_TITULAR_FALLBACK: float = 45.0
ULTIMOS_PARTIDOS_LINEUP_DEFAULT: int = 6
DECAIMIENTO_LINEUP_PARTIDO: float = 0.82

# Baselines de respaldo por posición en escala bruta por 90 min (si la muestra de liga es pequeña)
_PRIOR_BRUTO_DEFAULT: dict[PosicionJugador, tuple[float, float]] = {
    PosicionJugador.ARQUERO: (0.01, 0.30),
    PosicionJugador.DEFENSA: (0.08, 0.32),
    PosicionJugador.MEDIOCAMPO: (0.20, 0.22),
    PosicionJugador.DELANTERO: (0.38, 0.08),
}

_PESO_DEF_POSICION: dict[PosicionJugador, float] = {
    PosicionJugador.ARQUERO: 1.00,
    PosicionJugador.DEFENSA: 1.00,
    PosicionJugador.MEDIOCAMPO: 0.65,
    PosicionJugador.DELANTERO: 0.20,
}

# Cuotas mínimas y máximas realistas para conformar el XI habitual de 11 jugadores
_CUOTAS_MINIMAS_XI: tuple[tuple[PosicionJugador, int], ...] = (
    (PosicionJugador.ARQUERO, 1),
    (PosicionJugador.DEFENSA, 3),
    (PosicionJugador.MEDIOCAMPO, 3),
    (PosicionJugador.DELANTERO, 2),
)

_CUOTAS_MAXIMAS_XI: dict[PosicionJugador, int] = {
    PosicionJugador.ARQUERO: 1,
    PosicionJugador.DEFENSA: 5,
    PosicionJugador.MEDIOCAMPO: 5,
    PosicionJugador.DELANTERO: 4,
}


@dataclass(frozen=True, slots=True)
class ConfigPlantelesXI:
    """Configuración del estimador regularizado de perfiles `PerfilJugadorXI`."""

    minutos_prior_shrinkage: float = MINUTOS_PRIOR_SHRINKAGE_DEFAULT
    minutos_prior_reemplazo: float = MINUTOS_PRIOR_REEMPLAZO_DEFAULT
    min_minutos_titular: float = MIN_MINUTOS_TITULAR_DEFAULT
    escala_of: float = ESCALA_OF_LOG_LAMBDA
    escala_def: float = ESCALA_DEF_LOG_LAMBDA
    delta_min: float = DELTA_JUGADOR_MIN
    delta_max: float = DELTA_JUGADOR_MAX
    tamano_xi: int = 11
    n_suplentes_reemplazo: int = 2

    def __post_init__(self) -> None:
        if self.minutos_prior_shrinkage <= 0.0:
            raise ValueError("minutos_prior_shrinkage debe ser > 0.")
        if self.minutos_prior_reemplazo <= 0.0:
            raise ValueError("minutos_prior_reemplazo debe ser > 0.")
        if self.min_minutos_titular < 0.0:
            raise ValueError("min_minutos_titular debe ser >= 0.")
        if self.escala_of <= 0.0 or self.escala_def <= 0.0:
            raise ValueError("escala_of y escala_def deben ser > 0.")
        if self.delta_min >= self.delta_max:
            raise ValueError("delta_min debe ser menor que delta_max.")
        if self.tamano_xi < 1:
            raise ValueError("tamano_xi debe ser >= 1.")


def calcular_indices_brutos_por_90(jugador: EstadisticaJugador) -> tuple[float, float]:
    """Calcula `(indice_of_90, indice_def_90)` bruto por 90 minutos según posición."""
    if jugador.minutos <= 0.0:
        return (0.0, 0.0)

    tiros_fuera_90 = max(0.0, jugador.tiros_por_90 - jugador.tiros_al_arco_por_90)
    grandes_oc_90 = jugador.grandes_ocasiones_creadas * 90.0 / jugador.minutos
    raw_of = (
        0.70 * jugador.goles_por_90
        + 0.50 * jugador.asistencias_por_90
        + 0.12 * jugador.tiros_al_arco_por_90
        + 0.03 * tiros_fuera_90
        + 0.08 * jugador.pases_clave_por_90
        + 0.18 * grandes_oc_90
    )

    rojas_90 = jugador.tarjetas_rojas * 90.0 / jugador.minutos
    if jugador.posicion == PosicionJugador.ARQUERO:
        vallas_90 = jugador.vallas_invictas * 90.0 / jugador.minutos
        raw_def = (
            0.075 * jugador.atajadas_por_90
            + 0.14 * max(0.0, 1.45 - jugador.goles_recibidos_por_90)
            + 0.25 * vallas_90
            - 0.15 * rojas_90
        )
    else:
        peso_pos = _PESO_DEF_POSICION[jugador.posicion]
        tiene_def_granular = jugador.enriquecido_core or (
            jugador.entradas_efectivas
            + jugador.intercepciones
            + jugador.despejes
            + jugador.tiros_bloqueados
            + jugador.recuperaciones
            > 0.0
        )
        if tiene_def_granular:
            ent_90 = jugador.entradas_efectivas * 90.0 / jugador.minutos
            int_90 = jugador.intercepciones * 90.0 / jugador.minutos
            desp_90 = jugador.despejes * 90.0 / jugador.minutos
            bloq_90 = jugador.tiros_bloqueados * 90.0 / jugador.minutos
            rec_90 = jugador.recuperaciones * 90.0 / jugador.minutos
            base_def = (
                0.08 * ent_90
                + 0.09 * int_90
                + 0.04 * desp_90
                + 0.08 * bloq_90
                + 0.025 * rec_90
                + 0.06 * max(0.0, 1.50 - jugador.goles_recibidos_por_90)
            )
        else:
            # Fallback cuando solo existen estadísticas base del endpoint roster
            base_def = 0.22 + 0.18 * max(0.0, 1.60 - jugador.goles_recibidos_por_90)

        raw_def = base_def * peso_pos - 0.18 * rojas_90

    return (max(0.0, raw_of), max(0.0, raw_def))


def calcular_priors_posicionales(
    jugadores: Sequence[EstadisticaJugador],
    *,
    percentil_reemplazo: float = 35.0,
) -> dict[PosicionJugador, tuple[float, float]]:
    """Estima el nivel base de reemplazo por posición `(prior_of, prior_def)` en toda la liga."""
    muestras_of: dict[PosicionJugador, list[float]] = defaultdict(list)
    muestras_def: dict[PosicionJugador, list[float]] = defaultdict(list)

    for j in jugadores:
        if j.minutos < MIN_MINUTOS_MUESTRA_PRIOR:
            continue
        r_of, r_def = calcular_indices_brutos_por_90(j)
        muestras_of[j.posicion].append(r_of)
        muestras_def[j.posicion].append(r_def)

    priors: dict[PosicionJugador, tuple[float, float]] = {}
    for pos in PosicionJugador:
        vals_of = muestras_of.get(pos, [])
        vals_def = muestras_def.get(pos, [])
        def_of, def_def = _PRIOR_BRUTO_DEFAULT[pos]
        if len(vals_of) >= 5:
            p_of = float(np.percentile(vals_of, percentil_reemplazo))
            p_def = float(np.percentile(vals_def, percentil_reemplazo))
            priors[pos] = (max(0.0, p_of), max(0.0, p_def))
        else:
            priors[pos] = (def_of, def_def)
    return priors


def _canonicalizar_equipo_seguro(nombre: str) -> str:
    club = buscar_equipo(nombre)
    return club.nombre_oficial if club is not None else nombre.strip()


def aplicar_alineaciones_recientes(
    jugadores: Sequence[EstadisticaJugador],
    alineaciones: Sequence[AlineacionPartido],
    *,
    decaimiento_partido: float = DECAIMIENTO_LINEUP_PARTIDO,
) -> list[EstadisticaJugador]:
    """Enriquece `peso_titularidad_reciente` y posición real desde planillas `summary`.

    Las alineaciones deben venir ordenadas cronológicamente (la más antigua primero,
    la más reciente al final). Permite identificar el XI titular vigente de cada club
    sin contaminación por retornos de préstamo ni errores del endpoint `roster`, y
    corrige posiciones estáticas mal etiquetadas (p. ej. laterales listados como `F`).
    """
    if not jugadores or not alineaciones:
        return list(jugadores)

    # Agrupar listas de titulares por club preservando orden cronológico
    partidos_por_club: dict[
        str, list[tuple[tuple[str, ...], tuple[str, ...], dict[str, PosicionJugador]]]
    ] = defaultdict(list)
    for al in alineaciones:
        for equipo_raw, jug_lista in (
            (al.home_team, al.jugadores_home),
            (al.away_team, al.jugadores_away),
        ):
            if not equipo_raw:
                continue
            titulares = [j for j in jug_lista if j.titular]
            if not titulares:
                continue
            eq = _canonicalizar_equipo_seguro(equipo_raw)
            ids = tuple(j.athlete_id for j in titulares if j.athlete_id)
            nombres = tuple(j.nombre for j in titulares)
            pos_mapa: dict[str, PosicionJugador] = {}
            for j in titulares:
                if j.posicion and j.posicion.strip().upper() not in {"SUB", "BENCH"}:
                    pos_norm = normalizar_posicion(j.posicion)
                    if j.athlete_id:
                        pos_mapa[f"id:{j.athlete_id}"] = pos_norm
                    pos_mapa[f"n:{j.nombre}"] = pos_norm
            partidos_por_club[eq].append((ids, nombres, pos_mapa))

    if not partidos_por_club:
        return list(jugadores)

    actualizados: list[EstadisticaJugador] = []
    for jugador in jugadores:
        eq = _canonicalizar_equipo_seguro(jugador.equipo)
        historial_club = partidos_por_club.get(eq)
        if not historial_club:
            actualizados.append(jugador)
            continue

        peso_total = 0.0
        pos_conteo: Counter[PosicionJugador] = Counter()
        n_partidos = len(historial_club)
        for idx, (ids_partido, nombres_partido, pos_mapa) in enumerate(historial_club):
            antiguedad = (n_partidos - 1) - idx
            coincide_id = jugador.athlete_id is not None and jugador.athlete_id in ids_partido
            nombre_match: str | None = None
            if not coincide_id:
                for n_xi in nombres_partido:
                    if jugadores_coinciden(jugador.nombre, n_xi):
                        nombre_match = n_xi
                        break
            if coincide_id or nombre_match is not None:
                peso_total += decaimiento_partido**antiguedad
                if coincide_id and jugador.athlete_id and f"id:{jugador.athlete_id}" in pos_mapa:
                    pos_conteo[pos_mapa[f"id:{jugador.athlete_id}"]] += 1
                elif nombre_match is not None and f"n:{nombre_match}" in pos_mapa:
                    pos_conteo[pos_mapa[f"n:{nombre_match}"]] += 1

        updates: dict[str, Any] = {"peso_titularidad_reciente": round(peso_total, 4)}
        if pos_conteo:
            updates["posicion"] = pos_conteo.most_common(1)[0][0]
        actualizados.append(jugador.model_copy(update=updates))

    return actualizados


def _score_actividad_xi(j: EstadisticaJugador) -> tuple[float, float, int, float, str]:
    """Clave de ordenamiento para elegir titulares habituales del club.

    Prioridad:
        1. `peso_titularidad_reciente` (planillas confirmadas recientes del propio club).
        2. `minutos_en_club` + `45 * titularidades_en_club` (evita desplazamientos por
           retornos de préstamo con muchos minutos en otro club).
        3. `minutos` + `45 * titularidades` (respaldo para refuerzos en clubes nuevos).
    """
    peso_rec = j.peso_titularidad_reciente if j.peso_titularidad_reciente is not None else 0.0
    min_club = j.minutos if j.minutos_en_club is None else j.minutos_en_club
    tit_club = j.titularidades if j.titularidades_en_club is None else j.titularidades_en_club
    score_club = min_club + 45.0 * tit_club
    score_total = j.minutos + 45.0 * j.titularidades
    return (peso_rec, score_club, tit_club, score_total, j.nombre)


def _valor_regularizado_log_lambda(
    jugador: EstadisticaJugador,
    priors: Mapping[PosicionJugador, tuple[float, float]],
    config: ConfigPlantelesXI,
) -> tuple[float, float]:
    """Aplica contracción empírica Bayesiana hacia el prior posicional y escala a `ln(λ)`."""
    prior_of, prior_def = priors[jugador.posicion]
    raw_of, raw_def = calcular_indices_brutos_por_90(jugador)
    m = jugador.minutos
    m0 = config.minutos_prior_shrinkage

    reg_of = (m * raw_of + m0 * prior_of) / (m + m0)
    reg_def = (m * raw_def + m0 * prior_def) / (m + m0)
    return (reg_of * config.escala_of, reg_def * config.escala_def)


def _clave_jugador(j: EstadisticaJugador) -> str:
    return f"id:{j.athlete_id}" if j.athlete_id else f"n:{j.nombre_normalizado}:{j.equipo}"


def seleccionar_xi_habitual_club(
    plantel_club: Sequence[EstadisticaJugador],
    *,
    config: ConfigPlantelesXI | None = None,
) -> list[EstadisticaJugador]:
    """Identifica el XI habitual del club equilibrando planillas recientes, minutos y puestos."""
    cfg = config or ConfigPlantelesXI()
    elegibles = [
        j
        for j in plantel_club
        if j.minutos >= cfg.min_minutos_titular
        or (j.peso_titularidad_reciente is not None and j.peso_titularidad_reciente > 0.0)
    ]
    # Fallback para clubes recién ascendidos tras Fecha 1 (titulares reemplazados con 45–89 min)
    if len(elegibles) < cfg.tamano_xi:
        claves_ya = {_clave_jugador(j) for j in elegibles}
        adicionales = [
            j
            for j in plantel_club
            if _clave_jugador(j) not in claves_ya
            and (j.titularidades >= 1 or j.minutos >= MIN_MINUTOS_TITULAR_FALLBACK)
        ]
        elegibles.extend(adicionales)

    if not elegibles:
        return []

    elegibles_ordenados = sorted(elegibles, key=_score_actividad_xi, reverse=True)
    elegidos: list[EstadisticaJugador] = []
    claves_elegidas: set[str] = set()
    conteo_pos: dict[PosicionJugador, int] = defaultdict(int)

    # 1. Cubrir cuotas mínimas posicionales (1 G, 3 D, 3 M, 2 F)
    for pos, cuota in _CUOTAS_MINIMAS_XI:
        candidatos_pos = [j for j in elegibles_ordenados if j.posicion == pos]
        for j in candidatos_pos[:cuota]:
            clave = _clave_jugador(j)
            if clave not in claves_elegidas and len(elegidos) < cfg.tamano_xi:
                elegidos.append(j)
                claves_elegidas.add(clave)
                conteo_pos[j.posicion] += 1

    # 2. Completar hasta `tamano_xi` respetando máximos posicionales (sin 6 defensas ni 2 arqueros)
    for j in elegibles_ordenados:
        if len(elegidos) >= cfg.tamano_xi:
            break
        clave = _clave_jugador(j)
        if clave in claves_elegidas:
            continue
        if conteo_pos[j.posicion] >= _CUOTAS_MAXIMAS_XI[j.posicion]:
            continue
        elegidos.append(j)
        claves_elegidas.add(clave)
        conteo_pos[j.posicion] += 1

    # 3. Fallback solo si el plantel no alcanzó `tamano_xi` por escasez en otros puestos (no 2 GKs)
    for j in elegibles_ordenados:
        if len(elegidos) >= cfg.tamano_xi:
            break
        clave = _clave_jugador(j)
        if clave in claves_elegidas or j.posicion == PosicionJugador.ARQUERO:
            continue
        elegidos.append(j)
        claves_elegidas.add(clave)
        conteo_pos[j.posicion] += 1

    elegidos.sort(key=_score_actividad_xi, reverse=True)
    return elegidos


def _acotar_reemplazo(
    valor_titular: float,
    valor_reemplazo: float,
    *,
    delta_min: float,
    delta_max: float,
) -> float:
    """Garantiza que `valor_titular - valor_reemplazo` permanezca en `[delta_min, delta_max]`."""
    delta = valor_titular - valor_reemplazo
    delta_acotado = min(max(delta, delta_min), delta_max)
    return max(0.0, valor_titular - delta_acotado)


def construir_perfiles_planteles(
    jugadores: Sequence[EstadisticaJugador],
    *,
    config: ConfigPlantelesXI | None = None,
) -> dict[str, tuple[PerfilJugadorXI, ...]]:
    """Genera el diccionario `equipo -> tuple[PerfilJugadorXI, ...]` para toda la liga."""
    cfg = config or ConfigPlantelesXI()
    if not jugadores:
        return {}

    priors = calcular_priors_posicionales(jugadores)
    valores_por_clave: dict[str, tuple[float, float]] = {
        _clave_jugador(j): _valor_regularizado_log_lambda(j, priors, cfg) for j in jugadores
    }

    por_equipo: dict[str, list[EstadisticaJugador]] = defaultdict(list)
    for j in jugadores:
        por_equipo[j.equipo].append(j)

    planteles_xi: dict[str, tuple[PerfilJugadorXI, ...]] = {}
    for equipo, lista_club in sorted(por_equipo.items()):
        xi_habitual = seleccionar_xi_habitual_club(lista_club, config=cfg)
        claves_xi = {_clave_jugador(j) for j in xi_habitual}

        suplentes_por_pos: dict[PosicionJugador, list[EstadisticaJugador]] = defaultdict(list)
        for j in sorted(lista_club, key=_score_actividad_xi, reverse=True):
            if _clave_jugador(j) not in claves_xi:
                suplentes_por_pos[j.posicion].append(j)

        # Perfil esperado de reemplazo por posición dentro del club (contraído al baseline de liga)
        reemplazo_por_pos: dict[PosicionJugador, tuple[float, float]] = {}
        for pos in PosicionJugador:
            p_of_raw, p_def_raw = priors[pos]
            base_of = p_of_raw * cfg.escala_of
            base_def = p_def_raw * cfg.escala_def

            backups = [b for b in suplentes_por_pos.get(pos, []) if b.minutos > 0.0][
                : cfg.n_suplentes_reemplazo
            ]

            if not backups:
                reemplazo_por_pos[pos] = (base_of, base_def)
            else:
                peso_prior = cfg.minutos_prior_reemplazo
                num_of = peso_prior * base_of
                num_def = peso_prior * base_def
                den = peso_prior
                for b in backups:
                    b_of, b_def = valores_por_clave[_clave_jugador(b)]
                    num_of += b.minutos * b_of
                    num_def += b.minutos * b_def
                    den += b.minutos
                reemplazo_por_pos[pos] = (num_of / den, num_def / den)

        perfiles_club: list[PerfilJugadorXI] = []
        for j in sorted(lista_club, key=_score_actividad_xi, reverse=True):
            clave = _clave_jugador(j)
            es_titular = clave in claves_xi
            val_of, val_def = valores_por_clave[clave]
            rep_of_raw, rep_def_raw = reemplazo_por_pos[j.posicion]
            rep_of = _acotar_reemplazo(
                val_of,
                rep_of_raw,
                delta_min=cfg.delta_min,
                delta_max=cfg.delta_max,
            )
            rep_def = _acotar_reemplazo(
                val_def,
                rep_def_raw,
                delta_min=cfg.delta_min,
                delta_max=cfg.delta_max,
            )
            perfiles_club.append(
                PerfilJugadorXI(
                    jugador=j.nombre,
                    equipo=equipo,
                    valor_of=val_of,
                    valor_def=val_def,
                    reemplazo_valor_of=rep_of,
                    reemplazo_valor_def=rep_def,
                    es_titular_habitual=es_titular,
                    athlete_id=j.athlete_id,
                    posicion=j.posicion.value,
                    minutos_efectivos=j.minutos,
                    titularidades=j.titularidades,
                )
            )

        planteles_xi[equipo] = tuple(perfiles_club)

    return planteles_xi


def guardar_planteles_xi_json(
    planteles: Mapping[str, Sequence[PerfilJugadorXI]],
    path: Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Persiste los perfiles `PerfilJugadorXI` por club en formato JSON auditable."""
    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "metadata": dict(metadata or {}),
        "equipos": {
            equipo: [p.a_dict() for p in perfiles] for equipo, perfiles in sorted(planteles.items())
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def archivo_planteles_vigente(
    path: Path,
    *,
    max_age_hours: float,
    ahora_utc: datetime | None = None,
) -> bool:
    """Retorna True si `planteles_xi.json` existe y fue generado hace menos de `max_age_hours`."""
    if max_age_hours <= 0.0 or not path.is_file():
        return False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        ts_raw = raw.get("generated_at_utc") if isinstance(raw, Mapping) else None
        if not isinstance(ts_raw, str) or not ts_raw.strip():
            return False
        generado = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
        if generado.tzinfo is None:
            generado = generado.replace(tzinfo=UTC)
        ref = (ahora_utc or datetime.now(UTC)).astimezone(UTC)
        edad_horas = (ref - generado.astimezone(UTC)).total_seconds() / 3600.0
        return 0.0 <= edad_horas < max_age_hours
    except Exception:
        return False


def cargar_planteles_xi_json(path: Path) -> dict[str, tuple[PerfilJugadorXI, ...]]:
    """Carga `planteles_xi.json`; retorna diccionario vacío si el archivo no existe."""
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    equipos_raw = raw.get("equipos") if isinstance(raw, Mapping) else None
    if not isinstance(equipos_raw, Mapping):
        return {}

    resultado: dict[str, tuple[PerfilJugadorXI, ...]] = {}
    for equipo, lista in equipos_raw.items():
        if not isinstance(lista, list):
            continue
        resultado[str(equipo)] = tuple(
            PerfilJugadorXI.desde_dict(item) for item in lista if isinstance(item, dict)
        )
    return resultado


def _obtener_alineaciones_recientes_espn(
    *,
    season: int,
    prior_season: int | None,
    cache_dir: Path | None,
    timeout_seconds: float,
    usar_cache_actual: bool = False,
    usar_cache_previa: bool = True,
    ultimos_partidos_por_club: int = ULTIMOS_PARTIDOS_LINEUP_DEFAULT,
    max_workers: int = 6,
) -> list[AlineacionPartido]:
    """Descarga (con caché) las alineaciones `summary` de los últimos partidos por club."""
    if ultimos_partidos_por_club <= 0:
        return []

    stats_conn = ESPNChileConnector(
        cache_dir=cache_dir,
        timeout_seconds=timeout_seconds,
        refrescar_cache_incompleto=not usar_cache_actual,
    )
    consultas: list[tuple[int, bool]] = []
    if prior_season is not None and prior_season != season:
        consultas.append((prior_season, usar_cache_previa))
    consultas.append((season, usar_cache_actual))

    partidos_todos = []
    for temp, usar_cache_temp in consultas:
        try:
            partidos_todos.extend(
                stats_conn.fetch_season_records(
                    temp,
                    usar_cache=usar_cache_temp,
                    solo_finalizados=True,
                )
            )
        except Exception as exc:
            logger.debug("No se pudieron cargar partidos ESPN %s para lineups: %s", temp, exc)

    if not partidos_todos:
        return []

    partidos_todos.sort(key=lambda r: (r.fecha_utc, r.match_id))
    # Seleccionar los últimos `ultimos_partidos_por_club` partidos de cada club
    eventos_por_club: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
    for reg in partidos_todos:
        ev_id = reg.match_id.rsplit("-", 1)[-1]
        eventos_por_club[reg.home_team].append((reg.fecha_utc, ev_id))
        eventos_por_club[reg.away_team].append((reg.fecha_utc, ev_id))

    ids_con_fecha: dict[str, datetime] = {}
    for lista in eventos_por_club.values():
        for dt, ev_id in lista[-ultimos_partidos_por_club:]:
            ids_con_fecha[ev_id] = dt

    if not ids_con_fecha:
        return []

    def _fetch_one(ev_id: str) -> tuple[str, AlineacionPartido | None]:
        try:
            return ev_id, stats_conn.fetch_lineup(ev_id, usar_cache=True)
        except Exception as exc:
            logger.debug("Sin lineup summary para event_id=%s: %s", ev_id, exc)
            return ev_id, None

    resultados: list[tuple[datetime, str, AlineacionPartido]] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        futuros = [executor.submit(_fetch_one, ev_id) for ev_id in ids_con_fecha]
        for fut in as_completed(futuros):
            ev_id, al = fut.result()
            if al is not None and (al.home_confirmada or al.away_confirmada):
                resultados.append((ids_con_fecha[ev_id], ev_id, al))

    resultados.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in resultados]


def construir_planteles_desde_espn(
    *,
    season: int,
    prior_season: int | None = None,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    usar_cache_actual: bool = False,
    usar_cache_previa: bool = True,
    enriquecer_core: bool = True,
    ultimos_partidos_lineup: int = ULTIMOS_PARTIDOS_LINEUP_DEFAULT,
    timeout_seconds: float = 20.0,
    config: ConfigPlantelesXI | None = None,
) -> tuple[dict[str, tuple[PerfilJugadorXI, ...]], dict[str, Any]]:
    """Descarga planteles ESPN (vigente + previa + lineups recientes) y arma `PerfilJugadorXI`."""
    player_conn = ESPNPlayerStatsConnector(
        cache_dir=cache_dir,
        timeout_seconds=timeout_seconds,
        enriquecer_core=enriquecer_core,
    )
    actuales = player_conn.fetch_season_player_stats(
        season,
        usar_cache=usar_cache_actual,
        enriquecer_core=enriquecer_core,
    )
    previos: list[EstadisticaJugador] = []
    if prior_season is not None:
        previos = player_conn.fetch_season_player_stats(
            prior_season,
            usar_cache=usar_cache_previa,
            enriquecer_core=enriquecer_core,
        )

    consolidados = consolidar_planteles_temporada(actuales, previos=previos)
    alineaciones_recientes = _obtener_alineaciones_recientes_espn(
        season=season,
        prior_season=prior_season,
        cache_dir=cache_dir,
        timeout_seconds=timeout_seconds,
        usar_cache_actual=usar_cache_actual,
        usar_cache_previa=usar_cache_previa,
        ultimos_partidos_por_club=ultimos_partidos_lineup,
    )
    if alineaciones_recientes:
        consolidados = aplicar_alineaciones_recientes(consolidados, alineaciones_recientes)

    planteles = construir_perfiles_planteles(consolidados, config=config)
    metadata = {
        "season": int(season),
        "prior_season": int(prior_season) if prior_season is not None else None,
        "n_equipos": len(planteles),
        "n_jugadores_total": sum(len(v) for v in planteles.values()),
        "n_titulares_habituales": sum(
            sum(1 for p in v if p.es_titular_habitual) for v in planteles.values()
        ),
        "n_lineups_recientes": len(alineaciones_recientes),
        "enriquecido_core": bool(enriquecer_core),
        "fuente": "espn_chi1",
    }
    return planteles, metadata


def formatear_resumen_planteles(planteles: Mapping[str, Sequence[PerfilJugadorXI]]) -> str:
    """Genera una tabla legible de auditoría de XI habituales e impacto `Δv` por club."""
    lineas = [
        "| Club | Plantel | XI | Top Ofensivo (Δof) | Top Defensivo (Δdef) |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for equipo, perfiles in sorted(planteles.items()):
        titulares = [p for p in perfiles if p.es_titular_habitual]
        if titulares:
            top_of = max(titulares, key=lambda p: p.impacto_baja_of)
            top_def = max(titulares, key=lambda p: p.impacto_baja_def)
            txt_of = f"{top_of.jugador} ({top_of.impacto_baja_of:+.3f})"
            txt_def = f"{top_def.jugador} ({top_def.impacto_baja_def:+.3f})"
        else:
            txt_of = "Sin muestra Primera"
            txt_def = "Sin muestra Primera"
        lineas.append(f"| {equipo} | {len(perfiles)} | {len(titulares)} | {txt_of} | {txt_def} |")
    return "\n".join(lineas)


def _construir_parser_cli() -> argparse.ArgumentParser:
    anio_actual = datetime.now(UTC).year
    parser = argparse.ArgumentParser(
        prog="python -m features.planteles",
        description="Construye perfiles PerfilJugadorXI por club para alimentar δ_XI.",
    )
    parser.add_argument(
        "--season",
        type=int,
        default=anio_actual,
        help=f"Temporada vigente de rosters (default: {anio_actual}).",
    )
    parser.add_argument(
        "--prior-season",
        type=int,
        default=None,
        help="Temporada previa de respaldo/traspasos (default: season - 1).",
    )
    parser.add_argument(
        "--no-prior",
        action="store_true",
        help="Omite la temporada previa (usa únicamente estadísticas de `--season`).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Archivo CSV local de jugadores (omite consulta HTTP a ESPN).",
    )
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=None,
        help="Archivo JSONL local de `EstadisticaJugador` (omite consulta HTTP a ESPN).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SQUADS_PATH,
        help=f"Ruta de salida para planteles_xi.json (default: {DEFAULT_SQUADS_PATH}).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Directorio de caché local ESPN (default: {DEFAULT_CACHE_DIR}).",
    )
    parser.add_argument(
        "--no-core",
        action="store_true",
        help="Omite enriquecimiento por jugador en ESPN Core (más rápido, usa solo roster).",
    )
    parser.add_argument(
        "--use-current-cache",
        action="store_true",
        help="Permite reutilizar caché local para la temporada vigente (`--season`).",
    )
    parser.add_argument(
        "--max-age-hours",
        type=float,
        default=0.0,
        help=(
            "Si `--output` ya existe y fue generado hace menos de N horas, omite el refresco "
            "(default: 0 = refrescar siempre)."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Timeout HTTP en segundos para consultas ESPN (default: 20).",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Imprime tabla resumen de auditoría por club en consola.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para `python -m features.planteles`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _construir_parser_cli().parse_args(argv)

    if (
        args.input_csv is None
        and args.input_jsonl is None
        and args.max_age_hours > 0.0
        and archivo_planteles_vigente(args.output, max_age_hours=args.max_age_hours)
    ):
        planteles = cargar_planteles_xi_json(args.output)
        n_equipos = len(planteles)
        n_tit = sum(sum(1 for p in v if p.es_titular_habitual) for v in planteles.values())
        print(
            f"Planteles XI vigentes en {args.output} (< {args.max_age_hours:.1f}h; "
            f"{n_equipos} clubes, {n_tit} titulares XI). Refresco omitido."
        )
        if args.stdout:
            print()
            print(formatear_resumen_planteles(planteles))
        return 0

    if args.input_csv is not None:
        jugadores = cargar_estadisticas_jugadores_csv(args.input_csv, season_default=args.season)
        planteles = construir_perfiles_planteles(jugadores)
        metadata = {"season": args.season, "fuente": str(args.input_csv)}
    elif args.input_jsonl is not None:
        jugadores = cargar_estadisticas_jugadores_jsonl(args.input_jsonl)
        planteles = construir_perfiles_planteles(jugadores)
        metadata = {"season": args.season, "fuente": str(args.input_jsonl)}
    else:
        prior = None if args.no_prior else (args.prior_season or (args.season - 1))
        planteles, metadata = construir_planteles_desde_espn(
            season=args.season,
            prior_season=prior,
            cache_dir=args.cache_dir,
            usar_cache_actual=args.use_current_cache,
            usar_cache_previa=True,
            enriquecer_core=not args.no_core,
            timeout_seconds=args.timeout,
        )

    guardar_planteles_xi_json(planteles, args.output, metadata=metadata)
    n_equipos = len(planteles)
    n_tit = sum(sum(1 for p in v if p.es_titular_habitual) for v in planteles.values())
    print(f"Planteles XI guardados en {args.output} ({n_equipos} clubes, {n_tit} titulares XI).")
    if args.stdout:
        print()
        print(formatear_resumen_planteles(planteles))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
