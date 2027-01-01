"""Orquestador *end-to-end* de *shadow mode* para congelar snapshots `T-24h` y `T-45m`.

Conecta las tres vías del proyecto bajo un corte temporal estricto (`cutoff_ts`):
    - **Vía A**: tasas base `(λ_H^base, λ_A^base, ρ)` desde `DixonColesModel`.
    - **Vía B**: eventos deduplicados `NewsEvent` filtrados con anti-humo (`c_e = 1`) y
      corte temporal estricto (`timestamp_utc <= cutoff_ts`).
    - **Vía C**: cálculo de `δ_XI` (con soporte de planilla confirmada en `T-45m`),
      evitando doble conteo en `S_news`, persistencia inmutable en `TemporalFeatureStore`
      y cálculo de probabilidades 1X2 base vs. ajustadas.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from features.delta_xi import (
    AusenciaXI,
    PerfilJugadorXI,
    SuspensionDeterminista,
    calcular_delta_xi,
    construir_ausencias_desde_eventos,
)
from features.schemas import HorizonteSnapshot, MatchSnapshot
from features.store import TemporalFeatureStore, construir_snapshot
from ingesta.catalogo import buscar_equipo
from modelo.ajuste import (
    GAMMA_DEFAULT,
    KAPPA_DEFAULT,
    TAU_DEFAULT,
    ResultadoPoisson,
    TasasAjustadas,
    acotar_rho_factible,
    ajustar_snapshot,
    calcular_matriz_poisson,
)
from modelo.dixon_coles import DixonColesModel
from noticias.schemas import CategoriaEvento, NewsEvent


@dataclass(frozen=True, slots=True)
class ResultadoShadowSnapshot:
    """Salida trazable de un corte de *shadow mode* (`T-24h` o `T-45m`)."""

    snapshot: MatchSnapshot
    ruta_snapshot: Path | None
    rho: float
    tasas_ajustadas: TasasAjustadas
    prediccion_base: ResultadoPoisson
    prediccion_ajustada: ResultadoPoisson
    ausencias_h: tuple[AusenciaXI, ...]
    ausencias_a: tuple[AusenciaXI, ...]
    eventos_blandos_h: tuple[NewsEvent, ...]
    eventos_blandos_a: tuple[NewsEvent, ...]


def _canonicalizar_equipo(nombre: str) -> str:
    club = buscar_equipo(nombre)
    return club.nombre_oficial if club is not None else nombre.strip()


def _filtrar_eventos_equipo_hasta_corte(
    eventos: Sequence[NewsEvent],
    equipo: str,
    cutoff_utc: datetime,
    *,
    strict_cutoff: bool,
) -> list[NewsEvent]:
    equipo_canon = _canonicalizar_equipo(equipo)
    filtrados: list[NewsEvent] = []
    for ev in eventos:
        if _canonicalizar_equipo(ev.equipo) != equipo_canon:
            continue
        if ev.timestamp_utc > cutoff_utc:
            if strict_cutoff:
                raise ValueError(
                    "Evento posterior al cutoff_ts detectado en shadow mode "
                    f"(riesgo de data leakage): {ev.timestamp_utc.isoformat()} > "
                    f"{cutoff_utc.isoformat()}."
                )
            continue
        filtrados.append(ev)
    return filtrados


def generar_y_congelar_snapshot(
    *,
    match_id: str,
    home_team: str,
    away_team: str,
    horizonte: HorizonteSnapshot,
    cutoff_ts: datetime,
    kickoff_ts: datetime,
    modelo_base: DixonColesModel,
    eventos: Sequence[NewsEvent] = (),
    plantel_h: Sequence[PerfilJugadorXI] = (),
    plantel_a: Sequence[PerfilJugadorXI] = (),
    suspensiones_h: Sequence[SuspensionDeterminista] = (),
    suspensiones_a: Sequence[SuspensionDeterminista] = (),
    planilla_confirmada_h: Sequence[str] | None = None,
    planilla_confirmada_a: Sequence[str] | None = None,
    planilla_confirmada_h_ids: Sequence[str] | None = None,
    planilla_confirmada_a_ids: Sequence[str] | None = None,
    estadio: str | None = None,
    congestion_h: float = 0.0,
    congestion_a: float = 0.0,
    diferencial_incentivos: float = 0.0,
    store: TemporalFeatureStore | None = None,
    evitar_doble_conteo_xi: bool = True,
    strict_cutoff: bool = True,
    alpha_xi: float = 1.0,
    tau: float = TAU_DEFAULT,
    kappa: float = KAPPA_DEFAULT,
    gamma: float = GAMMA_DEFAULT,
    pesos: Mapping[CategoriaEvento, float] | None = None,
    max_goals: int = 10,
) -> ResultadoShadowSnapshot:
    """Genera predicción multimodal pre-partido y congela el snapshot en `TemporalFeatureStore`."""
    if cutoff_ts.tzinfo is None or cutoff_ts.utcoffset() is None:
        raise ValueError("cutoff_ts debe incluir zona horaria (UTC estricto).")
    if kickoff_ts.tzinfo is None or kickoff_ts.utcoffset() is None:
        raise ValueError("kickoff_ts debe incluir zona horaria (UTC estricto).")

    cutoff_utc = cutoff_ts.astimezone(UTC)
    kickoff_utc = kickoff_ts.astimezone(UTC)

    home_canon = _canonicalizar_equipo(home_team)
    away_canon = _canonicalizar_equipo(away_team)

    pred_base_rates = modelo_base.predict_rates(
        home_canon,
        away_canon,
        estadio=estadio,
        fecha=kickoff_utc,
        congestion_h=congestion_h,
        congestion_a=congestion_a,
        diferencial_incentivos=diferencial_incentivos,
        fallback_promedio=True,
    )

    ev_h_todos = _filtrar_eventos_equipo_hasta_corte(
        eventos,
        home_canon,
        cutoff_utc,
        strict_cutoff=strict_cutoff,
    )
    ev_a_todos = _filtrar_eventos_equipo_hasta_corte(
        eventos,
        away_canon,
        cutoff_utc,
        strict_cutoff=strict_cutoff,
    )

    aus_h, cubiertos_h = construir_ausencias_desde_eventos(
        equipo=home_canon,
        plantel=plantel_h,
        eventos=ev_h_todos,
        suspensiones_deterministas=suspensiones_h,
        cutoff_ts=cutoff_utc,
        planilla_confirmada=planilla_confirmada_h,
        planilla_confirmada_ids=planilla_confirmada_h_ids,
        strict_cutoff=strict_cutoff,
    )
    aus_a, cubiertos_a = construir_ausencias_desde_eventos(
        equipo=away_canon,
        plantel=plantel_a,
        eventos=ev_a_todos,
        suspensiones_deterministas=suspensiones_a,
        cutoff_ts=cutoff_utc,
        planilla_confirmada=planilla_confirmada_a,
        planilla_confirmada_ids=planilla_confirmada_a_ids,
        strict_cutoff=strict_cutoff,
    )

    delta_h_of, delta_h_def = calcular_delta_xi(aus_h)
    delta_a_of, delta_a_def = calcular_delta_xi(aus_a)

    if evitar_doble_conteo_xi:
        ids_cubiertos_h = {id(ev) for ev in cubiertos_h}
        ids_cubiertos_a = {id(ev) for ev in cubiertos_a}
        ev_blandos_h = [ev for ev in ev_h_todos if id(ev) not in ids_cubiertos_h]
        ev_blandos_a = [ev for ev in ev_a_todos if id(ev) not in ids_cubiertos_a]
    else:
        ev_blandos_h = ev_h_todos
        ev_blandos_a = ev_a_todos

    snapshot = construir_snapshot(
        match_id=match_id,
        horizonte=horizonte,
        cutoff_ts=cutoff_utc,
        kickoff_ts=kickoff_utc,
        lambda_h_base=pred_base_rates.lambda_h_base,
        lambda_a_base=pred_base_rates.lambda_a_base,
        rho=pred_base_rates.rho,
        eventos_h=ev_blandos_h,
        eventos_a=ev_blandos_a,
        delta_xi_h_of=delta_h_of,
        delta_xi_h_def=delta_h_def,
        delta_xi_a_of=delta_a_of,
        delta_xi_a_def=delta_a_def,
        gamma=gamma,
        pesos=pesos,
    )

    ruta_guardada = store.save_snapshot(snapshot) if store is not None else None

    tasas = ajustar_snapshot(snapshot, tau=tau, kappa=kappa, alpha_xi=alpha_xi)
    rho_base = acotar_rho_factible(
        snapshot.lambda_h_base,
        snapshot.lambda_a_base,
        pred_base_rates.rho,
    )
    rho_adj = acotar_rho_factible(
        tasas.lambda_h_adj,
        tasas.lambda_a_adj,
        pred_base_rates.rho,
    )
    pred_base = calcular_matriz_poisson(
        snapshot.lambda_h_base,
        snapshot.lambda_a_base,
        max_goals=max_goals,
        rho=rho_base,
    )
    pred_adj = calcular_matriz_poisson(
        tasas.lambda_h_adj,
        tasas.lambda_a_adj,
        max_goals=max_goals,
        rho=rho_adj,
    )

    return ResultadoShadowSnapshot(
        snapshot=snapshot,
        ruta_snapshot=ruta_guardada,
        rho=pred_base_rates.rho,
        tasas_ajustadas=tasas,
        prediccion_base=pred_base,
        prediccion_ajustada=pred_adj,
        ausencias_h=tuple(aus_h),
        ausencias_a=tuple(aus_a),
        eventos_blandos_h=tuple(ev_blandos_h),
        eventos_blandos_a=tuple(ev_blandos_a),
    )
