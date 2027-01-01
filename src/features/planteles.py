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
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from features.delta_xi import PerfilJugadorXI
from ingesta.jugadores import (
    ESPNPlayerStatsConnector,
    EstadisticaJugador,
    PosicionJugador,
    cargar_estadisticas_jugadores_csv,
    cargar_estadisticas_jugadores_jsonl,
    consolidar_planteles_temporada,
)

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
DELTA_JUGADOR_MIN: float = -0.08
DELTA_JUGADOR_MAX: float = 0.18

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


def _score_actividad_xi(j: EstadisticaJugador) -> tuple[float, int, float, str]:
    """Clave de ordenamiento para elegir titulares habituales por minutos y titularidades."""
    score = j.minutos + 45.0 * j.titularidades
    return (score, j.titularidades, j.minutos, j.nombre)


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
    """Identifica el XI habitual del club equilibrando minutos/titularidades y puestos."""
    cfg = config or ConfigPlantelesXI()
    elegibles = [j for j in plantel_club if j.minutos >= cfg.min_minutos_titular]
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


def construir_planteles_desde_espn(
    *,
    season: int,
    prior_season: int | None = None,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    usar_cache_actual: bool = False,
    usar_cache_previa: bool = True,
    enriquecer_core: bool = True,
    timeout_seconds: float = 20.0,
    config: ConfigPlantelesXI | None = None,
) -> tuple[dict[str, tuple[PerfilJugadorXI, ...]], dict[str, Any]]:
    """Descarga planteles ESPN (vigente + previa opcional) y construye `PerfilJugadorXI`."""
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
    planteles = construir_perfiles_planteles(consolidados, config=config)
    metadata = {
        "season": int(season),
        "prior_season": int(prior_season) if prior_season is not None else None,
        "n_equipos": len(planteles),
        "n_jugadores_total": sum(len(v) for v in planteles.values()),
        "n_titulares_habituales": sum(
            sum(1 for p in v if p.es_titular_habitual) for v in planteles.values()
        ),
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
