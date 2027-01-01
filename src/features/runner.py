"""Runner CLI de *shadow mode* para congelar snapshots inmutables `T-24h` y `T-45m`.

Orquesta automáticamente un ciclo completo sin *data leakage*:
    1. Consulta los próximos fixtures programados de Primera División (`ESPNChileConnector`).
    2. Detecta qué partidos están dentro de la ventana `T-24h` (12h–26h antes del kickoff)
       o `T-45m` (15m–75m antes del kickoff) y aún no tienen snapshot congelado.
    3. En `T-45m`, consulta la planilla oficial desde ESPN `summary` y, si aún falta
       suficiente tiempo antes del pitazo (`esperar_planilla_hasta_min`), difiere el
       congelamiento para capturar el XI confirmado en el siguiente ciclo.
    4. Si hay snapshots pendientes por congelar, actualiza los resultados finalizados
       de la temporada en curso (`fecha_utc < ahora_utc`) y reentrena `DixonColesModel`.
    5. Carga los eventos deduplicados (`NewsEvent`, con `timestamp_utc <= ahora_utc`),
       congela el `MatchSnapshot` inmutable en `TemporalFeatureStore` y registra la
       predicción congelada de forma *append-only* en `predicciones_shadow.jsonl`.

Uso:
    uv run python -m features.runner
    uv run python -m features.runner --dry-run
    uv run python -m features.runner --now 2026-05-09T20:00:00Z --dry-run
"""

import argparse
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from features.delta_xi import (
    PerfilJugadorXI,
    SuspensionDeterminista,
    calcular_suspensiones_deterministas,
)
from features.planteles import DEFAULT_SQUADS_PATH, cargar_planteles_xi_json
from features.schemas import HorizonteSnapshot
from features.shadow_mode import ResultadoShadowSnapshot, generar_y_congelar_snapshot
from features.store import SnapshotYaExisteError, TemporalFeatureStore
from ingesta.odds import (
    DEFAULT_ODDS_SHADOW_PATH,
    CuotaPartido1X2,
    OddsConnector,
    anexar_cuota_jsonl,
    construir_conector_cuotas_default,
)
from ingesta.stats import (
    AlineacionPartido,
    ESPNChileConnector,
    EstimadorXGPorTiros,
    PartidoProgramado,
    RegistroPartido,
    ShadowDataConnector,
)
from modelo.ajuste import GAMMA_DEFAULT, KAPPA_DEFAULT, TAU_DEFAULT
from modelo.dixon_coles import (
    DESCUENTO_INTER_TEMPORADA_DEFAULT,
    L2_REG_LOCALES_DEFAULT,
    L2_REG_XG_DEFAULT,
    PESO_XG_PROD_DEFAULT,
    PRIOR_ASCENDIDO_DEFAULT,
    PRIOR_GRANDE_DEFAULT,
    XI_XG_DEFAULT,
    DixonColesModel,
    PartidoHistorico,
    calcular_contexto_partido_causal,
    enriquecer_partidos_con_contexto_causal,
)
from noticias.schemas import NewsEvent

logger = logging.getLogger(__name__)

T24H_MIN_HORAS_DEFAULT: float = 12.0
T24H_MAX_HORAS_DEFAULT: float = 26.0
T45M_MIN_MINUTOS_DEFAULT: float = 15.0
T45M_MAX_MINUTOS_DEFAULT: float = 75.0
ESPERAR_PLANILLA_HASTA_MIN_DEFAULT: float = 35.0
N_TEMPORADAS_TRAIN_DEFAULT: int = 4
MIN_PARTIDOS_ENTRENAMIENTO_DEFAULT: int = 30

DEFAULT_SNAPSHOTS_DIR = Path("data/processed/snapshots")
DEFAULT_PREDICTIONS_PATH = Path("data/processed/predicciones_shadow.jsonl")
DEFAULT_EVENTS_PATH = Path("data/interim/eventos_deduplicados.jsonl")
DEFAULT_CACHE_DIR = Path("data/raw/espn")


class EstadoAccionSnapshot(StrEnum):
    """Resultado de evaluación del runner para un partido en ventana activa."""

    CONGELADO = "congelado"
    DRY_RUN = "dry_run"
    OMITIDO_EXISTENTE = "omitido_existente"
    DIFERIDO_ESPERANDO_PLANILLA = "diferido_esperando_planilla"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class VentanasShadow:
    """Rangos temporales previos al `kickoff_ts` para disparar cortes `T-24h` y `T-45m`."""

    t24h_min_horas: float = T24H_MIN_HORAS_DEFAULT
    t24h_max_horas: float = T24H_MAX_HORAS_DEFAULT
    t45m_min_minutos: float = T45M_MIN_MINUTOS_DEFAULT
    t45m_max_minutos: float = T45M_MAX_MINUTOS_DEFAULT
    esperar_planilla_hasta_min: float = ESPERAR_PLANILLA_HASTA_MIN_DEFAULT

    def __post_init__(self) -> None:
        for nombre, valor in (
            ("t24h_min_horas", self.t24h_min_horas),
            ("t24h_max_horas", self.t24h_max_horas),
            ("t45m_min_minutos", self.t45m_min_minutos),
            ("t45m_max_minutos", self.t45m_max_minutos),
            ("esperar_planilla_hasta_min", self.esperar_planilla_hasta_min),
        ):
            if not math.isfinite(valor):
                raise ValueError(f"{nombre} debe ser finito; recibido {valor}.")

        if not (0.0 < self.t24h_min_horas < self.t24h_max_horas):
            raise ValueError(
                "La ventana T-24h debe cumplir 0 < t24h_min_horas < t24h_max_horas; "
                f"recibido [{self.t24h_min_horas}, {self.t24h_max_horas}]."
            )
        if not (0.0 < self.t45m_min_minutos < self.t45m_max_minutos):
            raise ValueError(
                "La ventana T-45m debe cumplir 0 < t45m_min_minutos < t45m_max_minutos; "
                f"recibido [{self.t45m_min_minutos}, {self.t45m_max_minutos}]."
            )
        if self.t45m_max_minutos / 60.0 >= self.t24h_min_horas:
            raise ValueError(
                "Las ventanas T-45m y T-24h no pueden superponerse "
                f"(t45m_max={self.t45m_max_minutos}m >= t24h_min={self.t24h_min_horas}h)."
            )
        if not (0.0 <= self.esperar_planilla_hasta_min <= self.t45m_max_minutos):
            raise ValueError(
                "esperar_planilla_hasta_min debe estar en [0, t45m_max_minutos]; "
                f"recibido {self.esperar_planilla_hasta_min}."
            )

    def horizonte_activo(
        self,
        kickoff_ts: datetime,
        ahora_utc: datetime,
    ) -> HorizonteSnapshot | None:
        """Retorna el `HorizonteSnapshot` activo para `(kickoff_ts, ahora_utc)` o `None`."""
        if kickoff_ts.tzinfo is None or kickoff_ts.utcoffset() is None:
            raise ValueError("kickoff_ts debe incluir zona horaria (UTC estricto).")
        if ahora_utc.tzinfo is None or ahora_utc.utcoffset() is None:
            raise ValueError("ahora_utc debe incluir zona horaria (UTC estricto).")

        delta_seg = (kickoff_ts.astimezone(UTC) - ahora_utc.astimezone(UTC)).total_seconds()
        if delta_seg <= 0.0:
            return None

        delta_min = delta_seg / 60.0
        if self.t45m_min_minutos <= delta_min <= self.t45m_max_minutos:
            return HorizonteSnapshot.T_45M

        delta_horas = delta_seg / 3600.0
        if self.t24h_min_horas <= delta_horas <= self.t24h_max_horas:
            return HorizonteSnapshot.T_24H

        return None


class RegistroPrediccionShadow(BaseModel):
    """Registro inmutable de predicción congelada en *shadow mode* (JSONL append-only)."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    match_id: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    season: int
    home_team: str = Field(min_length=1)
    away_team: str = Field(min_length=1)
    estadio: str | None = None
    horizonte: HorizonteSnapshot
    cutoff_ts: AwareDatetime
    kickoff_ts: AwareDatetime
    lambda_h_base: float = Field(gt=0.0)
    lambda_a_base: float = Field(gt=0.0)
    rho: float
    lambda_h_adj: float = Field(gt=0.0)
    lambda_a_adj: float = Field(gt=0.0)
    probs_base_1x2: tuple[float, float, float]
    probs_adj_1x2: tuple[float, float, float]
    marcador_probable_base: tuple[int, int]
    marcador_probable_adj: tuple[int, int]
    delta_xi_h_of: float = 0.0
    delta_xi_h_def: float = 0.0
    delta_xi_a_of: float = 0.0
    delta_xi_a_def: float = 0.0
    s_news_h: float = 0.0
    s_news_a: float = 0.0
    n_eventos_h: int = 0
    n_eventos_a: int = 0
    n_eventos_confirmados_h: int = 0
    n_eventos_confirmados_a: int = 0
    planilla_home_confirmada: bool = False
    planilla_away_confirmada: bool = False
    planilla_home: list[str] | None = None
    planilla_away: list[str] | None = None
    planilla_home_ids: list[str] | None = None
    planilla_away_ids: list[str] | None = None
    suspensiones_home: list[str] = Field(default_factory=list)
    suspensiones_away: list[str] = Field(default_factory=list)
    temperatura_calibracion: float = Field(default=1.0, gt=0.0)
    cuotas_1x2: tuple[float, float, float] | None = None
    fuente_cuotas: str | None = None
    n_bookmakers_cuotas: int = 0
    cuotas_captured_at_utc: AwareDatetime | None = None
    n_partidos_entrenamiento: int = 0
    snapshot_relpath: str | None = None

    @field_validator("cutoff_ts", "kickoff_ts", "cuotas_captured_at_utc")
    @classmethod
    def _normalizar_utc(cls, value: datetime | None) -> datetime | None:
        return value.astimezone(UTC) if value is not None else None


@dataclass(frozen=True, slots=True)
class ResultadoFixtureRunner:
    """Detalle del procesamiento de un fixture dentro de una ventana activa."""

    fixture: PartidoProgramado
    horizonte: HorizonteSnapshot
    estado: EstadoAccionSnapshot
    detalle: str = ""
    resultado_shadow: ResultadoShadowSnapshot | None = None
    prediccion: RegistroPrediccionShadow | None = None
    alineacion: AlineacionPartido | None = None
    cuota: CuotaPartido1X2 | None = None


@dataclass(frozen=True, slots=True)
class ReporteShadowRunner:
    """Resumen consolidado de una ejecución del runner de *shadow mode*."""

    ahora_utc: datetime
    temporadas_entrenamiento: tuple[int, ...]
    n_partidos_entrenamiento: int
    n_eventos_cargados: int
    n_fixtures_programados: int
    n_en_ventana: int
    modelo_entrenado: bool
    dry_run: bool
    n_clubes_plantel_xi: int = 0
    resultados: tuple[ResultadoFixtureRunner, ...] = ()
    proximo_fixture: PartidoProgramado | None = None

    @property
    def congelados(self) -> int:
        """Cantidad de snapshots recién congelados y persistidos."""
        return sum(1 for r in self.resultados if r.estado == EstadoAccionSnapshot.CONGELADO)

    @property
    def simulados_dry_run(self) -> int:
        """Cantidad de snapshots que se congelarían (modo `--dry-run`)."""
        return sum(1 for r in self.resultados if r.estado == EstadoAccionSnapshot.DRY_RUN)

    @property
    def omitidos_existentes(self) -> int:
        """Cantidad de snapshots omitidos por idempotencia (ya congelados previamente)."""
        return sum(1 for r in self.resultados if r.estado == EstadoAccionSnapshot.OMITIDO_EXISTENTE)

    @property
    def diferidos_planilla(self) -> int:
        """Cantidad de cortes `T-45m` diferidos esperando planilla oficial."""
        return sum(
            1
            for r in self.resultados
            if r.estado == EstadoAccionSnapshot.DIFERIDO_ESPERANDO_PLANILLA
        )

    @property
    def errores(self) -> int:
        """Cantidad de fixtures con error durante el congelamiento."""
        return sum(1 for r in self.resultados if r.estado == EstadoAccionSnapshot.ERROR)

    @property
    def cuotas_capturadas(self) -> int:
        """Cantidad de snapshots congelados/simulados que incluyen cuotas 1X2."""
        return sum(
            1
            for r in self.resultados
            if r.estado in {EstadoAccionSnapshot.CONGELADO, EstadoAccionSnapshot.DRY_RUN}
            and r.cuota is not None
        )


def cargar_eventos_jsonl(path: Path) -> list[NewsEvent]:
    """Carga eventos deduplicados `NewsEvent` desde JSONL; retorna lista vacía si no existe."""
    if not path.is_file():
        return []
    eventos: list[NewsEvent] = []
    with path.open("r", encoding="utf-8") as fh:
        for num_linea, linea in enumerate(fh, start=1):
            texto = linea.strip()
            if not texto:
                continue
            try:
                eventos.append(NewsEvent.model_validate_json(texto))
            except Exception as exc:
                logger.warning("Línea %d inválida en %s omitida: %s", num_linea, path, exc)
    return eventos


def anexar_prediccion_shadow(path: Path, registro: RegistroPrediccionShadow) -> Path:
    """Agrega una predicción congelada al archivo JSONL *append-only*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(registro.model_dump_json() + "\n")
    return path


def cargar_predicciones_shadow(path: Path) -> list[RegistroPrediccionShadow]:
    """Carga predicciones congeladas desde `predicciones_shadow.jsonl`."""
    if not path.is_file():
        return []
    registros: list[RegistroPrediccionShadow] = []
    with path.open("r", encoding="utf-8") as fh:
        for linea in fh:
            texto = linea.strip()
            if not texto:
                continue
            registros.append(RegistroPrediccionShadow.model_validate_json(texto))
    return registros


def temporadas_default_para_fecha(
    ahora_utc: datetime,
    *,
    n_temporadas: int = N_TEMPORADAS_TRAIN_DEFAULT,
) -> tuple[int, ...]:
    """Retorna la ventana móvil de temporadas históricas hasta el año de `ahora_utc`."""
    if n_temporadas < 1:
        raise ValueError(f"n_temporadas debe ser >= 1; recibido {n_temporadas}.")
    anio_actual = ahora_utc.astimezone(UTC).year
    return tuple(range(anio_actual - n_temporadas + 1, anio_actual + 1))


def obtener_historico_entrenamiento(
    connector: ShadowDataConnector,
    *,
    temporadas: Sequence[int],
    ahora_utc: datetime,
    usar_cache_pasadas: bool = True,
    usar_cache_actual: bool = False,
) -> list[RegistroPartido]:
    """Descarga y unifica partidos finalizados con corte anti-*leakage* (`fecha_utc < ahora_utc`).

    Usa caché local solo para temporadas pasadas ya cerradas (`season < ahora_utc.year`)
    y refresca en vivo la temporada en curso para incorporar los últimos resultados.
    """
    ref_utc = ahora_utc.astimezone(UTC)
    pasadas = sorted({int(s) for s in temporadas if int(s) < ref_utc.year})
    actuales = sorted({int(s) for s in temporadas if int(s) >= ref_utc.year})

    acumulados: dict[str, RegistroPartido] = {}
    if pasadas:
        for reg in connector.fetch_multi_season_records(
            pasadas,
            usar_cache=usar_cache_pasadas,
            solo_finalizados=True,
        ):
            if reg.fecha_utc < ref_utc:
                acumulados[reg.match_id] = reg

    if actuales:
        for reg in connector.fetch_multi_season_records(
            actuales,
            usar_cache=usar_cache_actual,
            solo_finalizados=True,
        ):
            if reg.fecha_utc < ref_utc:
                acumulados[reg.match_id] = reg

    return sorted(acumulados.values(), key=lambda r: (r.fecha_utc, r.match_id))


def _formatear_suspension_det(susp: SuspensionDeterminista) -> str:
    motivo = susp.motivo.replace("_", " ")
    return f"{susp.jugador} ({motivo})"


def _aplicar_temperatura_probs(
    probs: tuple[float, float, float],
    temperatura: float,
) -> tuple[float, float, float]:
    if abs(temperatura - 1.0) <= 1e-12:
        return probs
    eps = 1e-12
    logs = [math.log(max(min(p, 1.0), eps)) / temperatura for p in probs]
    m = max(logs)
    exps = [math.exp(v - m) for v in logs]
    s = sum(exps)
    return (exps[0] / s, exps[1] / s, exps[2] / s)


def _construir_registro_prediccion(
    *,
    fixture: PartidoProgramado,
    resultado: ResultadoShadowSnapshot,
    alineacion: AlineacionPartido | None,
    cuota: CuotaPartido1X2 | None,
    suspensiones_h: Sequence[SuspensionDeterminista] = (),
    suspensiones_a: Sequence[SuspensionDeterminista] = (),
    temperatura: float = 1.0,
    n_partidos_entrenamiento: int,
    snapshots_dir: Path,
) -> RegistroPrediccionShadow:
    snap = resultado.snapshot
    relpath: str | None = None
    if resultado.ruta_snapshot is not None:
        try:
            relpath = str(resultado.ruta_snapshot.relative_to(snapshots_dir))
        except ValueError:
            relpath = str(resultado.ruta_snapshot)

    ev_h = resultado.eventos_blandos_h
    ev_a = resultado.eventos_blandos_a
    plan_h = list(alineacion.titulares_home) if alineacion and alineacion.home_confirmada else None
    plan_a = list(alineacion.titulares_away) if alineacion and alineacion.away_confirmada else None
    plan_h_ids = (
        list(alineacion.ids_titulares_home)
        if alineacion and alineacion.home_confirmada and alineacion.ids_titulares_home
        else None
    )
    plan_a_ids = (
        list(alineacion.ids_titulares_away)
        if alineacion and alineacion.away_confirmada and alineacion.ids_titulares_away
        else None
    )
    cuotas_1x2 = cuota.cuotas_consenso_1x2 if cuota is not None else fixture.cuotas_1x2

    return RegistroPrediccionShadow(
        match_id=fixture.match_id,
        event_id=fixture.event_id,
        season=fixture.season,
        home_team=fixture.home_team,
        away_team=fixture.away_team,
        estadio=fixture.estadio,
        horizonte=snap.horizonte,
        cutoff_ts=snap.cutoff_ts,
        kickoff_ts=fixture.kickoff_ts,
        lambda_h_base=snap.lambda_h_base,
        lambda_a_base=snap.lambda_a_base,
        rho=resultado.rho,
        lambda_h_adj=resultado.tasas_ajustadas.lambda_h_adj,
        lambda_a_adj=resultado.tasas_ajustadas.lambda_a_adj,
        probs_base_1x2=resultado.prediccion_base.probs_1x2,
        probs_adj_1x2=_aplicar_temperatura_probs(
            resultado.prediccion_ajustada.probs_1x2,
            temperatura,
        ),
        marcador_probable_base=resultado.prediccion_base.marcador_mas_probable,
        marcador_probable_adj=resultado.prediccion_ajustada.marcador_mas_probable,
        delta_xi_h_of=snap.delta_xi_h_of,
        delta_xi_h_def=snap.delta_xi_h_def,
        delta_xi_a_of=snap.delta_xi_a_of,
        delta_xi_a_def=snap.delta_xi_a_def,
        s_news_h=snap.s_news_h,
        s_news_a=snap.s_news_a,
        n_eventos_h=len(ev_h),
        n_eventos_a=len(ev_a),
        n_eventos_confirmados_h=sum(1 for e in ev_h if e.es_confirmado),
        n_eventos_confirmados_a=sum(1 for e in ev_a if e.es_confirmado),
        planilla_home_confirmada=bool(alineacion and alineacion.home_confirmada),
        planilla_away_confirmada=bool(alineacion and alineacion.away_confirmada),
        planilla_home=plan_h,
        planilla_away=plan_a,
        planilla_home_ids=plan_h_ids,
        planilla_away_ids=plan_a_ids,
        suspensiones_home=[_formatear_suspension_det(s) for s in suspensiones_h],
        suspensiones_away=[_formatear_suspension_det(s) for s in suspensiones_a],
        temperatura_calibracion=temperatura,
        cuotas_1x2=cuotas_1x2,
        fuente_cuotas=cuota.fuente if cuota is not None else None,
        n_bookmakers_cuotas=cuota.n_bookmakers if cuota is not None else 0,
        cuotas_captured_at_utc=cuota.captured_at_utc if cuota is not None else None,
        n_partidos_entrenamiento=n_partidos_entrenamiento,
        snapshot_relpath=relpath,
    )


def ejecutar_ciclo_shadow(
    *,
    connector: ShadowDataConnector,
    store: TemporalFeatureStore,
    ahora_utc: datetime | None = None,
    events_path: Path | None = None,
    eventos: Sequence[NewsEvent] | None = None,
    predictions_path: Path | None = None,
    odds_connector: OddsConnector | None = None,
    odds_path: Path | None = None,
    temporadas_entrenamiento: Sequence[int] | None = None,
    temporadas_fixtures: Sequence[int] | None = None,
    ventanas: VentanasShadow | None = None,
    planteles_por_equipo: Mapping[str, Sequence[PerfilJugadorXI]] | None = None,
    squads_path: Path | None = None,
    xi: float = XI_XG_DEFAULT,
    l2_reg: float = L2_REG_XG_DEFAULT,
    l2_reg_locales: float | None = L2_REG_LOCALES_DEFAULT,
    usar_factores_locales: bool = True,
    usar_altitud_bilateral: bool = True,
    usar_estadio_alternativo: bool = True,
    usar_descanso: bool = True,
    usar_incentivos_cierre: bool = True,
    peso_xg: float = PESO_XG_PROD_DEFAULT,
    usar_xg_proxy_tiros: bool = True,
    prior_ascendido: float = PRIOR_ASCENDIDO_DEFAULT,
    prior_grande: float = PRIOR_GRANDE_DEFAULT,
    l2_adaptativo: bool = True,
    descuento_inter_temporada: float = DESCUENTO_INTER_TEMPORADA_DEFAULT,
    incluir_copas_descanso: bool = False,
    alpha_xi: float = 1.0,
    tau: float = TAU_DEFAULT,
    kappa: float = KAPPA_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
    temperatura: float = 1.0,
    min_partidos_entrenamiento: int = MIN_PARTIDOS_ENTRENAMIENTO_DEFAULT,
    usar_cache_pasadas: bool = True,
    usar_cache_actual: bool = False,
    usar_cache_fixtures: bool = False,
    entrenar_siempre: bool = False,
    dry_run: bool = False,
) -> ReporteShadowRunner:
    """Ejecuta un ciclo idempotente del orquestador *shadow mode* (`T-24h` / `T-45m`)."""
    if not math.isfinite(temperatura) or temperatura <= 0.0:
        raise ValueError(f"temperatura debe ser finita y > 0; recibido {temperatura}.")
    ref_utc = (ahora_utc or datetime.now(UTC)).astimezone(UTC)
    ventanas_eff = ventanas or VentanasShadow()
    temps_train = (
        tuple(sorted({int(s) for s in temporadas_entrenamiento}))
        if temporadas_entrenamiento is not None
        else temporadas_default_para_fecha(ref_utc)
    )

    fixtures = connector.fetch_upcoming_fixtures(
        seasons=temporadas_fixtures,
        usar_cache=usar_cache_fixtures,
        ahora_utc=ref_utc,
        solo_futuros=True,
    )
    proximo = fixtures[0] if fixtures else None

    candidatos: list[tuple[PartidoProgramado, HorizonteSnapshot]] = []
    for fx in fixtures:
        horizonte = ventanas_eff.horizonte_activo(fx.kickoff_ts, ref_utc)
        if horizonte is not None:
            candidatos.append((fx, horizonte))

    resultados: list[ResultadoFixtureRunner] = []
    pendientes: list[tuple[PartidoProgramado, HorizonteSnapshot, AlineacionPartido | None]] = []

    for fx, horizonte in candidatos:
        if store.exists(fx.match_id, horizonte):
            resultados.append(
                ResultadoFixtureRunner(
                    fixture=fx,
                    horizonte=horizonte,
                    estado=EstadoAccionSnapshot.OMITIDO_EXISTENTE,
                    detalle="Snapshot inmutable ya congelado previamente.",
                )
            )
            continue

        alineacion: AlineacionPartido | None = None
        if horizonte == HorizonteSnapshot.T_45M:
            try:
                alineacion = connector.fetch_lineup(fx.event_id, usar_cache=False)
            except Exception as exc:
                logger.warning(
                    "No se pudo consultar alineación ESPN para %s (event_id=%s): %s",
                    fx.match_id,
                    fx.event_id,
                    exc,
                )
                alineacion = None

            minutos_restantes = (fx.kickoff_ts - ref_utc).total_seconds() / 60.0
            planilla_lista = alineacion is not None and alineacion.confirmada
            if not planilla_lista and minutos_restantes > ventanas_eff.esperar_planilla_hasta_min:
                resultados.append(
                    ResultadoFixtureRunner(
                        fixture=fx,
                        horizonte=horizonte,
                        estado=EstadoAccionSnapshot.DIFERIDO_ESPERANDO_PLANILLA,
                        detalle=(
                            f"Planilla oficial aún no publicada ({minutos_restantes:.0f} min para "
                            f"kickoff > umbral {ventanas_eff.esperar_planilla_hasta_min:.0f}m)."
                        ),
                        alineacion=alineacion,
                    )
                )
                continue

        pendientes.append((fx, horizonte, alineacion))

    eventos_totales: list[NewsEvent] = (
        list(eventos)
        if eventos is not None
        else (cargar_eventos_jsonl(events_path) if events_path is not None else [])
    )
    # Corte estricto anti-leakage: nunca exponer eventos posteriores a ref_utc
    eventos_validos = [ev for ev in eventos_totales if ev.timestamp_utc <= ref_utc]

    modelo_entrenado = False
    modelo: DixonColesModel | None = None
    historico: list[RegistroPartido] = []
    train_matches_base: list[PartidoHistorico] = []
    partidos_copas: list[tuple[datetime, str]] = []
    n_partidos_train = 0

    if pendientes or entrenar_siempre:
        historico = obtener_historico_entrenamiento(
            connector,
            temporadas=temps_train,
            ahora_utc=ref_utc,
            usar_cache_pasadas=usar_cache_pasadas,
            usar_cache_actual=usar_cache_actual,
        )
        n_partidos_train = len(historico)
        if n_partidos_train < min_partidos_entrenamiento:
            raise ValueError(
                f"Partidos históricos insuficientes para entrenar Dixon-Coles: "
                f"{n_partidos_train} < mínimo requerido ({min_partidos_entrenamiento})."
            )
        if usar_descanso and incluir_copas_descanso:
            fetch_copas = getattr(connector, "fetch_cup_match_dates", None)
            if callable(fetch_copas):
                try:
                    pasadas_c = [s for s in temps_train if int(s) < ref_utc.year]
                    actuales_c = [s for s in temps_train if int(s) >= ref_utc.year]
                    raw_copas: list[tuple[datetime, str]] = []
                    if pasadas_c:
                        raw_copas.extend(fetch_copas(pasadas_c, usar_cache=usar_cache_pasadas))
                    if actuales_c:
                        raw_copas.extend(fetch_copas(actuales_c, usar_cache=usar_cache_actual))
                    partidos_copas = [(dt, eq) for dt, eq in raw_copas if dt < ref_utc]
                except Exception as exc:
                    logger.warning("Error consultando calendario de copas; omitiendo: %s", exc)
                    partidos_copas = []

        if usar_xg_proxy_tiros and peso_xg > 0.0:
            est_xg = EstimadorXGPorTiros.fit(historico)
            train_matches_base = [est_xg.a_partido_historico(r) for r in historico]
        else:
            train_matches_base = [r.a_partido_historico() for r in historico]

        train_matches = (
            enriquecer_partidos_con_contexto_causal(
                train_matches_base,
                partidos_copas=partidos_copas,
            )
            if (usar_descanso or usar_incentivos_cierre)
            else train_matches_base
        )
        temp_ref = fixtures[0].season if fixtures else ref_utc.year
        modelo = DixonColesModel(
            xi=xi,
            l2_reg=l2_reg,
            l2_reg_locales=l2_reg_locales,
            usar_factores_locales=usar_factores_locales,
            usar_altitud_bilateral=usar_altitud_bilateral,
            usar_estadio_alternativo=usar_estadio_alternativo,
            usar_descanso=usar_descanso,
            usar_incentivos_cierre=usar_incentivos_cierre,
            peso_xg=peso_xg,
            prior_ascendido=prior_ascendido,
            prior_grande=prior_grande,
            l2_adaptativo=l2_adaptativo,
            descuento_inter_temporada=descuento_inter_temporada,
        ).fit(
            train_matches,
            fecha_referencia=ref_utc,
            temporada_referencia=temp_ref,
        )
        modelo_entrenado = True

    if planteles_por_equipo is not None:
        planteles: Mapping[str, Sequence[PerfilJugadorXI]] = planteles_por_equipo
    elif squads_path is not None and squads_path.is_file():
        planteles = cargar_planteles_xi_json(squads_path)
    else:
        planteles = {}

    cuotas_por_match: dict[str, CuotaPartido1X2] = {}
    if pendientes and odds_connector is not None:
        try:
            cuotas_por_match = odds_connector.fetch_odds_for_fixtures(
                [fx for fx, _, _ in pendientes],
                ahora_utc=ref_utc,
            )
        except Exception as exc:
            logger.warning(
                "Error consultando cuotas 1X2 pre-partido; continuando sin cuotas: %s",
                exc,
            )
            cuotas_por_match = {}

    for fx, horizonte, alineacion in pendientes:
        assert modelo is not None
        plan_h = alineacion.planilla_home_o_none if alineacion is not None else None
        plan_a = alineacion.planilla_away_o_none if alineacion is not None else None
        plan_h_ids = (
            alineacion.ids_titulares_home
            if alineacion is not None and alineacion.home_confirmada
            else None
        )
        plan_a_ids = (
            alineacion.ids_titulares_away
            if alineacion is not None and alineacion.away_confirmada
            else None
        )
        cuota_partido: CuotaPartido1X2 | None = cuotas_por_match.get(fx.match_id)
        if cuota_partido is not None:
            cuota_partido = cuota_partido.con_contexto_shadow(
                match_id=fx.match_id,
                event_id=fx.event_id,
                horizonte=horizonte,
                captured_at_utc=ref_utc,
            )
        elif fx.cuotas_1x2 is not None:
            cuota_partido = CuotaPartido1X2(
                match_id=fx.match_id,
                event_id=fx.event_id,
                home_team=fx.home_team,
                away_team=fx.away_team,
                kickoff_ts=fx.kickoff_ts,
                captured_at_utc=ref_utc,
                horizonte=horizonte,
                fuente="espn_scoreboard",
                cuotas_consenso_1x2=fx.cuotas_1x2,
                n_bookmakers=1,
            )

        susp_h = calcular_suspensiones_deterministas(
            historico,
            equipo=fx.home_team,
            season=fx.season,
            cutoff_ts=ref_utc,
            strict_cutoff=True,
        )
        susp_a = calcular_suspensiones_deterministas(
            historico,
            equipo=fx.away_team,
            season=fx.season,
            cutoff_ts=ref_utc,
            strict_cutoff=True,
        )

        ctx_fx = (
            calcular_contexto_partido_causal(
                train_matches_base,
                home_team=fx.home_team,
                away_team=fx.away_team,
                fecha_partido=fx.kickoff_ts,
                season=fx.season,
                partidos_copas=partidos_copas,
            )
            if (usar_descanso or usar_incentivos_cierre)
            else None
        )

        try:
            res_shadow = generar_y_congelar_snapshot(
                match_id=fx.match_id,
                home_team=fx.home_team,
                away_team=fx.away_team,
                horizonte=horizonte,
                cutoff_ts=ref_utc,
                kickoff_ts=fx.kickoff_ts,
                modelo_base=modelo,
                eventos=eventos_validos,
                plantel_h=planteles.get(fx.home_team, ()),
                plantel_a=planteles.get(fx.away_team, ()),
                suspensiones_h=susp_h,
                suspensiones_a=susp_a,
                planilla_confirmada_h=plan_h,
                planilla_confirmada_a=plan_a,
                planilla_confirmada_h_ids=plan_h_ids,
                planilla_confirmada_a_ids=plan_a_ids,
                estadio=fx.estadio,
                congestion_h=ctx_fx.congestion_h if ctx_fx is not None else 0.0,
                congestion_a=ctx_fx.congestion_a if ctx_fx is not None else 0.0,
                diferencial_incentivos=ctx_fx.diferencial_incentivos if ctx_fx is not None else 0.0,
                store=None if dry_run else store,
                strict_cutoff=True,
                alpha_xi=alpha_xi,
                tau=tau,
                kappa=kappa,
                gamma=gamma,
            )
        except SnapshotYaExisteError:
            resultados.append(
                ResultadoFixtureRunner(
                    fixture=fx,
                    horizonte=horizonte,
                    estado=EstadoAccionSnapshot.OMITIDO_EXISTENTE,
                    detalle="Snapshot ya existía en disco al intentar escritura atómica.",
                    alineacion=alineacion,
                )
            )
            continue
        except Exception as exc:
            logger.exception("Error congelando snapshot %s (%s)", fx.match_id, horizonte.value)
            resultados.append(
                ResultadoFixtureRunner(
                    fixture=fx,
                    horizonte=horizonte,
                    estado=EstadoAccionSnapshot.ERROR,
                    detalle=str(exc),
                    alineacion=alineacion,
                )
            )
            continue

        pred = _construir_registro_prediccion(
            fixture=fx,
            resultado=res_shadow,
            alineacion=alineacion,
            cuota=cuota_partido,
            suspensiones_h=susp_h,
            suspensiones_a=susp_a,
            temperatura=temperatura,
            n_partidos_entrenamiento=n_partidos_train,
            snapshots_dir=store.base_dir,
        )
        if not dry_run:
            if predictions_path is not None:
                anexar_prediccion_shadow(predictions_path, pred)
            if odds_path is not None and cuota_partido is not None:
                anexar_cuota_jsonl(odds_path, cuota_partido)

        estado_final = EstadoAccionSnapshot.DRY_RUN if dry_run else EstadoAccionSnapshot.CONGELADO
        detalle_partes: list[str] = []
        if horizonte == HorizonteSnapshot.T_45M:
            detalle_partes.append(
                "planilla=confirmada"
                if (alineacion is not None and alineacion.confirmada)
                else "planilla=no_disponible"
            )
        if cuota_partido is not None:
            o_h, o_d, o_a = cuota_partido.cuotas_consenso_1x2
            detalle_partes.append(f"cuotas=({o_h:.2f},{o_d:.2f},{o_a:.2f})[{cuota_partido.fuente}]")
        resultados.append(
            ResultadoFixtureRunner(
                fixture=fx,
                horizonte=horizonte,
                estado=estado_final,
                detalle=" | ".join(detalle_partes),
                resultado_shadow=res_shadow,
                prediccion=pred,
                alineacion=alineacion,
                cuota=cuota_partido,
            )
        )

    return ReporteShadowRunner(
        ahora_utc=ref_utc,
        temporadas_entrenamiento=temps_train,
        n_partidos_entrenamiento=n_partidos_train,
        n_eventos_cargados=len(eventos_validos),
        n_fixtures_programados=len(fixtures),
        n_en_ventana=len(candidatos),
        modelo_entrenado=modelo_entrenado,
        dry_run=dry_run,
        n_clubes_plantel_xi=len(planteles),
        resultados=tuple(resultados),
        proximo_fixture=proximo,
    )


def formatear_reporte_runner(reporte: ReporteShadowRunner) -> str:
    """Formatea un resumen legible de la corrida para consola y GitHub Step Summary."""
    estado_modelo = (
        f"entrenado ({reporte.n_partidos_entrenamiento} partidos)"
        if reporte.modelo_entrenado
        else "no requerido (0 pendientes)"
    )
    lineas = [
        f"Referencia UTC           : {reporte.ahora_utc.isoformat()}",
        f"Modo                     : {'dry-run' if reporte.dry_run else 'producción (shadow)'}",
        f"Temporadas entrenamiento : {list(reporte.temporadas_entrenamiento)}",
        f"Modelo Dixon-Coles       : {estado_modelo}",
        f"Planteles XI cargados    : {reporte.n_clubes_plantel_xi} clubes",
        f"Eventos NewsEvent <= t   : {reporte.n_eventos_cargados}",
        f"Fixtures futuros ESPN    : {reporte.n_fixtures_programados}",
        f"En ventana T-24h / T-45m : {reporte.n_en_ventana}",
        f"Congelados               : {reporte.congelados}"
        + (f" (dry-run: {reporte.simulados_dry_run})" if reporte.dry_run else ""),
        f"Omitidos (ya congelados) : {reporte.omitidos_existentes}",
        f"Diferidos (sin planilla) : {reporte.diferidos_planilla}",
        f"Cuotas 1X2 capturadas    : {reporte.cuotas_capturadas}",
        f"Errores                  : {reporte.errores}",
    ]
    if reporte.proximo_fixture is not None:
        pf = reporte.proximo_fixture
        lineas.append(
            f"Próximo kickoff          : {pf.kickoff_ts.isoformat()} | "
            f"{pf.home_team} vs {pf.away_team} ({pf.match_id})"
        )

    if reporte.resultados:
        lineas.append("")
        lineas.append("Detalle por partido:")
        for item in reporte.resultados:
            fx = item.fixture
            encabezado = (
                f"  - [{item.estado.value}] {fx.match_id} ({item.horizonte.value}) "
                f"{fx.home_team} vs {fx.away_team} @ {fx.kickoff_ts.isoformat()}"
            )
            if item.prediccion is not None:
                p_base = item.prediccion.probs_base_1x2
                p_adj = item.prediccion.probs_adj_1x2
                extra = f" | {item.detalle}" if item.detalle else ""
                lineas.append(
                    f"{encabezado} | base=({p_base[0]:.3f},{p_base[1]:.3f},{p_base[2]:.3f}) "
                    f"adj=({p_adj[0]:.3f},{p_adj[1]:.3f},{p_adj[2]:.3f}) "
                    f"δ_XI_of=({item.prediccion.delta_xi_h_of:+.3f},"
                    f"{item.prediccion.delta_xi_a_of:+.3f}) "
                    f"δ_XI_def=({item.prediccion.delta_xi_h_def:+.3f},"
                    f"{item.prediccion.delta_xi_a_def:+.3f}) "
                    f"S_news=({item.prediccion.s_news_h:+.3f},{item.prediccion.s_news_a:+.3f}){extra}"
                )
            else:
                suffix = f" | {item.detalle}" if item.detalle else ""
                lineas.append(f"{encabezado}{suffix}")

    return "\n".join(lineas)


def _parsear_ahora_utc(raw: str | None) -> datetime:
    if raw is None or not raw.strip():
        return datetime.now(UTC)
    norm = raw.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _construir_parser_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m features.runner",
        description="Orquestador shadow-mode para congelar snapshots T-24h y T-45m.",
    )
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=DEFAULT_SNAPSHOTS_DIR,
        help=f"Directorio del TemporalFeatureStore (default: {DEFAULT_SNAPSHOTS_DIR}).",
    )
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
        help=f"Archivo JSONL append-only de predicciones (default: {DEFAULT_PREDICTIONS_PATH}).",
    )
    parser.add_argument(
        "--odds-out",
        type=Path,
        default=DEFAULT_ODDS_SHADOW_PATH,
        help=f"Archivo JSONL append-only de cuotas 1X2 (default: {DEFAULT_ODDS_SHADOW_PATH}).",
    )
    parser.add_argument(
        "--skip-odds",
        action="store_true",
        help="Omite la captura de cuotas 1X2 pre-partido en este ciclo.",
    )
    parser.add_argument(
        "--events-input",
        type=Path,
        default=DEFAULT_EVENTS_PATH,
        help=f"Archivo JSONL de eventos deduplicados NewsEvent (default: {DEFAULT_EVENTS_PATH}).",
    )
    parser.add_argument(
        "--squads-input",
        type=Path,
        default=DEFAULT_SQUADS_PATH,
        help=(
            "Archivo JSON de perfiles PerfilJugadorXI por club para activar δ_XI "
            f"(default: {DEFAULT_SQUADS_PATH}, si existe)."
        ),
    )
    parser.add_argument(
        "--skip-squads",
        action="store_true",
        help="Omite la carga de perfiles PerfilJugadorXI (deja δ_XI en 0.0).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Directorio de caché local para payloads ESPN (default: {DEFAULT_CACHE_DIR}).",
    )
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=None,
        help="Temporadas explícitas de entrenamiento (default: últimas 4 temporadas).",
    )
    parser.add_argument(
        "--now",
        type=str,
        default=None,
        help="Timestamp UTC de referencia ISO-8601 (default: ahora en UTC).",
    )
    parser.add_argument(
        "--t24h-min-hours",
        type=float,
        default=T24H_MIN_HORAS_DEFAULT,
        help=f"Límite inferior de ventana T-24h en horas (default: {T24H_MIN_HORAS_DEFAULT}).",
    )
    parser.add_argument(
        "--t24h-max-hours",
        type=float,
        default=T24H_MAX_HORAS_DEFAULT,
        help=f"Límite superior de ventana T-24h en horas (default: {T24H_MAX_HORAS_DEFAULT}).",
    )
    parser.add_argument(
        "--t45m-min-minutes",
        type=float,
        default=T45M_MIN_MINUTOS_DEFAULT,
        help=f"Límite inferior de ventana T-45m en minutos (default: {T45M_MIN_MINUTOS_DEFAULT}).",
    )
    parser.add_argument(
        "--t45m-max-minutes",
        type=float,
        default=T45M_MAX_MINUTOS_DEFAULT,
        help=f"Límite superior de ventana T-45m en minutos (default: {T45M_MAX_MINUTOS_DEFAULT}).",
    )
    parser.add_argument(
        "--wait-lineup-until-minutes",
        type=float,
        default=ESPERAR_PLANILLA_HASTA_MIN_DEFAULT,
        help=(
            "Si en T-45m no hay planilla confirmada y falta más que estos minutos, "
            f"difiere el corte (default: {ESPERAR_PLANILLA_HASTA_MIN_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--xi",
        type=float,
        default=XI_XG_DEFAULT,
        help=f"Decaimiento temporal diario de Dixon-Coles (default: {XI_XG_DEFAULT}).",
    )
    parser.add_argument(
        "--l2-reg",
        type=float,
        default=L2_REG_XG_DEFAULT,
        help=f"Regularización L2 para ratings de equipo (default: {L2_REG_XG_DEFAULT}).",
    )
    parser.add_argument(
        "--l2-reg-locales",
        type=float,
        default=L2_REG_LOCALES_DEFAULT,
        help=f"Regularización L2 para factores de estadio (default: {L2_REG_LOCALES_DEFAULT}).",
    )
    parser.add_argument(
        "--prior-ascendido",
        type=float,
        default=PRIOR_ASCENDIDO_DEFAULT,
        help=f"Prior log-rate para recién ascendidos (default: {PRIOR_ASCENDIDO_DEFAULT}).",
    )
    parser.add_argument(
        "--prior-grande",
        type=float,
        default=PRIOR_GRANDE_DEFAULT,
        help=f"Prior estructural para clubes grandes (default: {PRIOR_GRANDE_DEFAULT}).",
    )
    parser.add_argument(
        "--l2-adaptativo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Escala regularización L2 según masa efectiva de partidos por club (default: True).",
    )
    parser.add_argument(
        "--usar-altitud-bilateral",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Aplica choque de altura y bajada al llano en λ_H y λ_A (default: True).",
    )
    parser.add_argument(
        "--usar-estadio-alternativo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ajusta localía cuando el club juega en estadio prestado/alternativo (default: True).",
    )
    parser.add_argument(
        "--usar-descanso",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Incluye covariable de congestión de calendario (<=4.5 días descanso, default: True).",
    )
    parser.add_argument(
        "--incluir-copas-descanso",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Cruza Libertadores/Sudamericana/Copa Chile para descanso (default: False).",
    )
    parser.add_argument(
        "--usar-incentivos-cierre",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Incluye diferencial causal de incentivos en las últimas 4 fechas (default: True).",
    )
    parser.add_argument(
        "--temperatura",
        type=float,
        default=1.0,
        help="Temperatura escalar opcional para calibración 1X2 (default: 1.0 = sin escalar).",
    )
    parser.add_argument(
        "--descuento-inter-temporada",
        type=float,
        default=DESCUENTO_INTER_TEMPORADA_DEFAULT,
        help=(
            "Descuento multiplicativo por salto de temporada en (0, 1] "
            f"(default: {DESCUENTO_INTER_TEMPORADA_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--usar-factores-locales",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Activa covariables de altura y pasto sintético en Dixon-Coles (default: True).",
    )
    parser.add_argument(
        "--peso-xg",
        type=float,
        default=PESO_XG_PROD_DEFAULT,
        help=(
            f"Peso de mezcla [0, 1] para xG/xGA en Dixon-Coles (default: {PESO_XG_PROD_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--usar-xg-proxy-tiros",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Estima proxy de xG desde tiros ESPN en muestra si falta xG oficial (default: True).",
    )
    parser.add_argument(
        "--always-train",
        action="store_true",
        help="Entrena Dixon-Coles incluso si no hay fixtures en ventana activa.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simula la corrida sin escribir snapshots ni predicciones en disco.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Timeout HTTP en segundos para consultas a ESPN (default: 20).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para `python -m features.runner`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _construir_parser_cli().parse_args(argv)

    ahora_utc = _parsear_ahora_utc(args.now)
    ventanas = VentanasShadow(
        t24h_min_horas=args.t24h_min_hours,
        t24h_max_horas=args.t24h_max_hours,
        t45m_min_minutos=args.t45m_min_minutes,
        t45m_max_minutos=args.t45m_max_minutes,
        esperar_planilla_hasta_min=args.wait_lineup_until_minutes,
    )
    connector = ESPNChileConnector(
        cache_dir=args.cache_dir,
        timeout_seconds=args.timeout,
        refrescar_cache_incompleto=True,
    )
    store = TemporalFeatureStore(args.snapshots_dir)
    odds_connector = (
        None if args.skip_odds else construir_conector_cuotas_default(timeout_seconds=args.timeout)
    )

    reporte = ejecutar_ciclo_shadow(
        connector=connector,
        store=store,
        ahora_utc=ahora_utc,
        events_path=args.events_input,
        squads_path=None if args.skip_squads else args.squads_input,
        predictions_path=args.predictions_out,
        odds_connector=odds_connector,
        odds_path=None if args.skip_odds else args.odds_out,
        temporadas_entrenamiento=args.seasons,
        ventanas=ventanas,
        xi=args.xi,
        l2_reg=args.l2_reg,
        l2_reg_locales=args.l2_reg_locales,
        usar_factores_locales=args.usar_factores_locales,
        usar_altitud_bilateral=args.usar_altitud_bilateral,
        usar_estadio_alternativo=args.usar_estadio_alternativo,
        usar_descanso=args.usar_descanso,
        usar_incentivos_cierre=args.usar_incentivos_cierre,
        peso_xg=args.peso_xg,
        usar_xg_proxy_tiros=args.usar_xg_proxy_tiros,
        prior_ascendido=args.prior_ascendido,
        prior_grande=args.prior_grande,
        l2_adaptativo=args.l2_adaptativo,
        descuento_inter_temporada=args.descuento_inter_temporada,
        incluir_copas_descanso=args.incluir_copas_descanso,
        temperatura=args.temperatura,
        entrenar_siempre=args.always_train,
        dry_run=args.dry_run,
    )
    print(formatear_reporte_runner(reporte))
    return 1 if reporte.errores > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
