"""Calibración regularizada de `(α_XI, τ)` y ablación multimodal (Vía C).

Implementa la Sección 4 ("Calibración con pocos datos") y Sección 6 ("Vía C — Integración
y ablación") de `docs/IDEA_PROYECTO.md`:
    - Optimiza únicamente 2 hiperparámetros escalares (`alpha_xi` y `tau`) minimizando
      Log-Loss fuera de muestra con penalización L2 hacia cero.
    - Expone una bandera explícita `muestra_suficiente` respecto al umbral conservador de
      100 partidos en *shadow mode*.
    - Ejecuta ablación limpia sobre los mismos partidos comparando:
      `Baseline` vs `T-24h` vs `T-45m` vs cuotas de cierre sin margen (*vig removed*).
"""

import argparse
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from evaluacion.metricas import (
    MetodoDevig,
    ResumenMetricas1X2,
    log_loss_1x2,
    remover_vig_1x2,
    resultado_desde_goles,
    resumen_evaluacion_1x2,
)
from features.runner import (
    DEFAULT_CACHE_DIR,
    DEFAULT_PREDICTIONS_PATH,
    DEFAULT_SNAPSHOTS_DIR,
    RegistroPrediccionShadow,
    cargar_predicciones_shadow,
)
from features.schemas import HorizonteSnapshot, MatchSnapshot
from features.store import TemporalFeatureStore
from ingesta.odds import (
    DEFAULT_ODDS_SHADOW_PATH,
    CuotaPartido1X2,
    cargar_cuotas_jsonl,
    seleccionar_cuota_cierre,
)
from ingesta.stats import ESPNChileConnector, RegistroPartido
from modelo.ajuste import (
    KAPPA_DEFAULT,
    TAU_DEFAULT,
    acotar_rho_factible,
    ajustar_snapshot,
    calcular_matriz_poisson,
)

MIN_MUESTRAS_CALIBRACION_RECOMENDADAS: int = 100
_PROBS_UNIFORME: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


@dataclass(frozen=True, slots=True)
class RegistroEvaluacionMultimodal:
    """Partido finalizado emparejado con sus snapshots congelados y cuotas de cierre."""

    match_id: str
    kickoff_ts: datetime
    home_goals: int
    away_goals: int
    rho: float = 0.0
    snapshot_t24h: MatchSnapshot | None = None
    snapshot_t45m: MatchSnapshot | None = None
    cuotas_1x2: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.home_goals < 0 or self.away_goals < 0:
            raise ValueError(
                f"Los goles deben ser >= 0; recibido ({self.home_goals}, {self.away_goals})."
            )
        if self.snapshot_t24h is None and self.snapshot_t45m is None:
            raise ValueError("Debe incluirse al menos `snapshot_t24h` o `snapshot_t45m`.")
        if (
            self.snapshot_t24h is not None
            and self.snapshot_t24h.horizonte != HorizonteSnapshot.T_24H
        ):
            raise ValueError("snapshot_t24h debe tener horizonte T-24h.")
        if (
            self.snapshot_t45m is not None
            and self.snapshot_t45m.horizonte != HorizonteSnapshot.T_45M
        ):
            raise ValueError("snapshot_t45m debe tener horizonte T-45m.")

    def snapshot_para(self, horizonte: HorizonteSnapshot) -> MatchSnapshot | None:
        """Retorna el snapshot correspondiente al horizonte solicitado."""
        return self.snapshot_t24h if horizonte == HorizonteSnapshot.T_24H else self.snapshot_t45m

    def snapshot_referencia_base(self) -> MatchSnapshot:
        """Retorna cualquier snapshot disponible para leer `(lambda_h_base, lambda_a_base)`."""
        snap = self.snapshot_t45m or self.snapshot_t24h
        assert snap is not None
        return snap


def construir_registros_evaluacion_multimodal(
    partidos_finalizados: Sequence[RegistroPartido],
    snapshots: Sequence[MatchSnapshot] | TemporalFeatureStore,
    *,
    cuotas_shadow: Sequence[CuotaPartido1X2] = (),
    predicciones_shadow: Sequence[RegistroPrediccionShadow] = (),
    strict_pre_kickoff: bool = True,
    max_desfase_kickoff_horas: float | None = 6.0,
) -> list[RegistroEvaluacionMultimodal]:
    """Empareja partidos finalizados con snapshots congelados (`T-24h`/`T-45m`) y cuotas de cierre.

    Prioridad de resolución de cuotas de cierre por `match_id` (respetando anti-*leakage*):
        1. `cuotas_shadow` (`cuotas_shadow.jsonl`), priorizando `T-45m` / captura pre-kickoff.
        2. `predicciones_shadow` (`predicciones_shadow.jsonl`), priorizando `T-45m` sobre `T-24h`.
        3. `RegistroPartido.cuotas_1x2` (cuotas históricas adjuntas al partido).

    Si `max_desfase_kickoff_horas` es distinto de `None`, descarta snapshots cuyo
    `kickoff_ts` congelado difiera en más de esas horas respecto a `partido.fecha_utc`
    (protege la calibración frente a partidos suspendidos/reprogramados días después).
    """
    lista_snaps: Sequence[MatchSnapshot] = (
        snapshots.load_all() if isinstance(snapshots, TemporalFeatureStore) else snapshots
    )

    snaps_por_match: dict[str, dict[HorizonteSnapshot, MatchSnapshot]] = defaultdict(dict)
    for snap in lista_snaps:
        snaps_por_match[snap.match_id][snap.horizonte] = snap

    cuotas_cierre = seleccionar_cuota_cierre(
        cuotas_shadow,
        strict_pre_kickoff=strict_pre_kickoff,
    )

    prioridad_pred = {HorizonteSnapshot.T_45M: 1, HorizonteSnapshot.T_24H: 0}
    preds_por_match: dict[str, RegistroPrediccionShadow] = {}
    preds_cuotas_por_match: dict[str, RegistroPrediccionShadow] = {}
    for pred in predicciones_shadow:
        if strict_pre_kickoff and pred.cutoff_ts >= pred.kickoff_ts:
            continue
        actual = preds_por_match.get(pred.match_id)
        if actual is None or (prioridad_pred[pred.horizonte], pred.cutoff_ts) > (
            prioridad_pred[actual.horizonte],
            actual.cutoff_ts,
        ):
            preds_por_match[pred.match_id] = pred

        if pred.cuotas_1x2 is not None:
            actual_c = preds_cuotas_por_match.get(pred.match_id)
            if actual_c is None or (prioridad_pred[pred.horizonte], pred.cutoff_ts) > (
                prioridad_pred[actual_c.horizonte],
                actual_c.cutoff_ts,
            ):
                preds_cuotas_por_match[pred.match_id] = pred

    registros: list[RegistroEvaluacionMultimodal] = []
    for partido in partidos_finalizados:
        mapa = snaps_por_match.get(partido.match_id)
        if not mapa:
            continue

        snap_24 = mapa.get(HorizonteSnapshot.T_24H)
        snap_45 = mapa.get(HorizonteSnapshot.T_45M)
        kickoff_utc = partido.fecha_utc.astimezone(UTC)

        if strict_pre_kickoff:
            if snap_24 is not None and snap_24.cutoff_ts >= kickoff_utc:
                snap_24 = None
            if snap_45 is not None and snap_45.cutoff_ts >= kickoff_utc:
                snap_45 = None

        if max_desfase_kickoff_horas is not None:
            max_seg = max_desfase_kickoff_horas * 3600.0
            if (
                snap_24 is not None
                and snap_24.kickoff_ts is not None
                and abs((kickoff_utc - snap_24.kickoff_ts).total_seconds()) > max_seg
            ):
                snap_24 = None
            if (
                snap_45 is not None
                and snap_45.kickoff_ts is not None
                and abs((kickoff_utc - snap_45.kickoff_ts).total_seconds()) > max_seg
            ):
                snap_45 = None

        if snap_24 is None and snap_45 is None:
            continue

        cuota_cierre = cuotas_cierre.get(partido.match_id)
        pred_cuota = preds_cuotas_por_match.get(partido.match_id)
        if cuota_cierre is not None:
            cuotas_1x2: tuple[float, float, float] | None = cuota_cierre.cuotas_consenso_1x2
        elif pred_cuota is not None and pred_cuota.cuotas_1x2 is not None:
            cuotas_1x2 = pred_cuota.cuotas_1x2
        else:
            cuotas_1x2 = partido.cuotas_1x2

        pred_ref = preds_por_match.get(partido.match_id)
        snap_ref = snap_45 or snap_24
        assert snap_ref is not None
        rho = pred_ref.rho if pred_ref is not None else snap_ref.rho

        registros.append(
            RegistroEvaluacionMultimodal(
                match_id=partido.match_id,
                kickoff_ts=kickoff_utc,
                home_goals=partido.home_goals,
                away_goals=partido.away_goals,
                rho=rho,
                snapshot_t24h=snap_24,
                snapshot_t45m=snap_45,
                cuotas_1x2=cuotas_1x2,
            )
        )

    registros.sort(key=lambda r: (r.kickoff_ts, r.match_id))
    return registros


@dataclass(frozen=True, slots=True)
class ResultadoCalibracionTemperatura:
    """Resultado de recalibración por temperatura en logits 1X2 (`p'_k ∝ p_k^(1/T)`)."""

    temperatura: float
    n_partidos: int
    log_loss_antes: float
    log_loss_despues: float
    ece_antes: float
    ece_despues: float
    converged: bool


def aplicar_temperatura_1x2(
    probs: tuple[float, float, float],
    temperatura: float,
    *,
    eps: float = 1e-12,
) -> tuple[float, float, float]:
    """Recalibra un vector de probabilidades 1X2 mediante *temperature scaling* (`T > 0`).

    `T < 1.0` aumenta la nitidez (*sharpness*) cuando el modelo es sub-confiado en favoritos;
    `T > 1.0` suaviza probabilidades sobre-confiadas; `T == 1.0` es la identidad exacta.
    """
    if not math.isfinite(temperatura) or temperatura <= 0.0:
        raise ValueError(f"temperatura debe ser finita y > 0; recibido {temperatura}.")
    if abs(temperatura - 1.0) <= 1e-12:
        return probs
    p_arr = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    logits = np.log(p_arr) / temperatura
    logits = logits - float(np.max(logits))
    exp_l = np.exp(logits)
    norm = exp_l / float(np.sum(exp_l))
    return (float(norm[0]), float(norm[1]), float(norm[2]))


def calibrar_temperatura_1x2(
    probs: Sequence[tuple[float, float, float]],
    outcomes: Sequence[int],
    *,
    l2_reg: float = 0.05,
    temp_bounds: tuple[float, float] = (0.55, 1.80),
) -> ResultadoCalibracionTemperatura:
    """Optimiza una temperatura escalar `T` minimizando Log-Loss + `0.5 * l2_reg * (ln T)^2`."""
    if not probs or len(probs) != len(outcomes):
        raise ValueError("probs y outcomes deben tener la misma longitud no vacía.")
    if l2_reg < 0.0:
        raise ValueError(f"l2_reg debe ser >= 0; recibido {l2_reg}.")

    met_antes = resumen_evaluacion_1x2(probs, outcomes)
    lo_log = math.log(temp_bounds[0])
    hi_log = math.log(temp_bounds[1])

    def objetivo(x: np.ndarray) -> float:
        log_t = float(x[0])
        temp = math.exp(log_t)
        p_cal = [aplicar_temperatura_1x2(p, temp) for p in probs]
        return log_loss_1x2(p_cal, outcomes) + 0.5 * l2_reg * (log_t**2)

    res = minimize(
        objetivo,
        np.array([0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(lo_log, hi_log)],
        options={"maxiter": 100, "ftol": 1e-10},
    )
    temp_opt = math.exp(float(res.x[0]))
    p_opt = [aplicar_temperatura_1x2(p, temp_opt) for p in probs]
    met_despues = resumen_evaluacion_1x2(p_opt, outcomes)
    return ResultadoCalibracionTemperatura(
        temperatura=temp_opt,
        n_partidos=len(probs),
        log_loss_antes=met_antes.log_loss,
        log_loss_despues=met_despues.log_loss,
        ece_antes=met_antes.ece,
        ece_despues=met_despues.ece,
        converged=bool(res.success),
    )


def calibrar_temperatura_walk_forward(
    probs: Sequence[tuple[float, float, float]],
    outcomes: Sequence[int],
    *,
    min_entrenamiento: int = 160,
    paso_recalibracion: int = 32,
    l2_reg: float = 0.05,
    temp_bounds: tuple[float, float] = (0.55, 1.80),
) -> tuple[ResumenMetricas1X2, ResumenMetricas1X2, list[float]]:
    """Evalúa *temperature scaling* estrictamente fuera de muestra en orden cronológico."""
    if len(probs) != len(outcomes):
        raise ValueError("probs y outcomes deben tener igual longitud.")
    if len(probs) <= min_entrenamiento:
        raise ValueError(
            f"Se requieren más de {min_entrenamiento} observaciones (recibidas {len(probs)})."
        )
    if paso_recalibracion < 1:
        raise ValueError("paso_recalibracion debe ser >= 1.")

    probs_base_oos: list[tuple[float, float, float]] = []
    probs_cal_oos: list[tuple[float, float, float]] = []
    outs_oos: list[int] = []
    temps: list[float] = []

    for inicio in range(min_entrenamiento, len(probs), paso_recalibracion):
        fin = min(inicio + paso_recalibracion, len(probs))
        cal = calibrar_temperatura_1x2(
            probs[:inicio],
            outcomes[:inicio],
            l2_reg=l2_reg,
            temp_bounds=temp_bounds,
        )
        temps.append(cal.temperatura)
        for p, y in zip(probs[inicio:fin], outcomes[inicio:fin], strict=True):
            probs_base_oos.append(p)
            probs_cal_oos.append(aplicar_temperatura_1x2(p, cal.temperatura))
            outs_oos.append(int(y))

    return (
        resumen_evaluacion_1x2(probs_base_oos, outs_oos),
        resumen_evaluacion_1x2(probs_cal_oos, outs_oos),
        temps,
    )


@dataclass(frozen=True, slots=True)
class ResultadoCalibracion:
    """Resultado de la calibración regularizada L2 de `(alpha_xi, tau)`."""

    alpha_xi: float
    tau: float
    n_partidos: int
    muestra_suficiente: bool
    log_loss_base: float
    log_loss_calibrado: float
    objetivo_regularizado: float
    converged: bool


@dataclass(frozen=True, slots=True)
class ResultadoAblacionMultimodal:
    """Comparación justa entre Baseline, T-24h, T-45m y cuotas de mercado sin margen."""

    n_partidos: int
    alpha_xi: float
    tau: float
    metricas_baseline: ResumenMetricas1X2
    metricas_t24h: ResumenMetricas1X2 | None
    metricas_t45m: ResumenMetricas1X2 | None
    metricas_mercado_potencia: ResumenMetricas1X2 | None
    metricas_mercado_proporcional: ResumenMetricas1X2 | None
    metricas_uniforme: ResumenMetricas1X2
    delta_ll_t24h_vs_base: float | None
    delta_ll_t45m_vs_base: float | None
    delta_ll_t45m_vs_t24h: float | None
    delta_ll_t45m_vs_mercado: float | None
    delta_ll_mercado_potencia_vs_base: float | None = None
    delta_ll_mercado_proporcional_vs_base: float | None = None
    metricas_solo_delta_xi: ResumenMetricas1X2 | None = None
    metricas_solo_s_news: ResumenMetricas1X2 | None = None
    delta_ll_solo_delta_xi_vs_base: float | None = None
    delta_ll_solo_s_news_vs_base: float | None = None


def _probs_desde_snapshot(
    snap: MatchSnapshot,
    *,
    alpha_xi: float,
    tau: float,
    kappa: float,
    rho: float,
    max_goals: int,
) -> tuple[float, float, float]:
    tasas = ajustar_snapshot(snap, tau=tau, kappa=kappa, alpha_xi=alpha_xi)
    rho_factible = acotar_rho_factible(tasas.lambda_h_adj, tasas.lambda_a_adj, rho)
    return calcular_matriz_poisson(
        tasas.lambda_h_adj,
        tasas.lambda_a_adj,
        max_goals=max_goals,
        rho=rho_factible,
    ).probs_1x2


def calibrar_hiperparametros_ajuste(
    registros: Sequence[RegistroEvaluacionMultimodal],
    *,
    horizonte: HorizonteSnapshot = HorizonteSnapshot.T_45M,
    l2_alpha: float = 0.05,
    l2_tau: float = 0.50,
    alpha_bounds: tuple[float, float] = (0.0, 2.0),
    tau_bounds: tuple[float, float] = (0.0, 0.20),
    kappa: float = KAPPA_DEFAULT,
    max_goals: int = 10,
    min_muestras_recomendadas: int = MIN_MUESTRAS_CALIBRACION_RECOMENDADAS,
) -> ResultadoCalibracion:
    """Optimiza `(alpha_xi, tau)` minimizando Log-Loss + penalización L2 hacia cero.

    Los límites conservadores (`alpha_bounds`, `tau_bounds`) y la penalización L2
    evitan sobreajustar la capa multimodal en muestras pequeñas de *shadow mode*.
    """
    if l2_alpha < 0.0 or l2_tau < 0.0:
        raise ValueError("l2_alpha y l2_tau deben ser >= 0.")

    validos = [r for r in registros if r.snapshot_para(horizonte) is not None]
    if not validos:
        raise ValueError(f"No hay registros con snapshot disponible para {horizonte.value}.")

    outcomes = [int(resultado_desde_goles(r.home_goals, r.away_goals)) for r in validos]
    snaps = [r.snapshot_para(horizonte) for r in validos]

    probs_base = [
        _probs_desde_snapshot(
            snap,
            alpha_xi=0.0,
            tau=0.0,
            kappa=kappa,
            rho=r.rho,
            max_goals=max_goals,
        )
        for r, snap in zip(validos, snaps, strict=True)
        if snap is not None
    ]
    ll_base = log_loss_1x2(probs_base, outcomes)

    def objetivo(params: np.ndarray) -> float:
        alpha_val = float(params[0])
        tau_val = float(params[1])
        probs = [
            _probs_desde_snapshot(
                snap,
                alpha_xi=alpha_val,
                tau=tau_val,
                kappa=kappa,
                rho=r.rho,
                max_goals=max_goals,
            )
            for r, snap in zip(validos, snaps, strict=True)
            if snap is not None
        ]
        ll = log_loss_1x2(probs, outcomes)
        pen = 0.5 * l2_alpha * (alpha_val**2) + 0.5 * l2_tau * (tau_val**2)
        return ll + pen

    x0 = np.array(
        [
            min(max(0.5, alpha_bounds[0]), alpha_bounds[1]),
            min(max(TAU_DEFAULT, tau_bounds[0]), tau_bounds[1]),
        ],
        dtype=np.float64,
    )
    res = minimize(
        objetivo,
        x0,
        method="L-BFGS-B",
        bounds=[alpha_bounds, tau_bounds],
        options={"maxiter": 200, "ftol": 1e-9},
    )

    alpha_opt = float(res.x[0])
    tau_opt = float(res.x[1])
    probs_opt = [
        _probs_desde_snapshot(
            snap,
            alpha_xi=alpha_opt,
            tau=tau_opt,
            kappa=kappa,
            rho=r.rho,
            max_goals=max_goals,
        )
        for r, snap in zip(validos, snaps, strict=True)
        if snap is not None
    ]
    ll_opt = log_loss_1x2(probs_opt, outcomes)

    return ResultadoCalibracion(
        alpha_xi=alpha_opt,
        tau=tau_opt,
        n_partidos=len(validos),
        muestra_suficiente=len(validos) >= min_muestras_recomendadas,
        log_loss_base=ll_base,
        log_loss_calibrado=ll_opt,
        objetivo_regularizado=float(res.fun),
        converged=bool(res.success),
    )


def calibrar_walk_forward_ajuste(
    registros: Sequence[RegistroEvaluacionMultimodal],
    *,
    horizonte: HorizonteSnapshot = HorizonteSnapshot.T_45M,
    min_entrenamiento: int = 80,
    paso_recalibracion: int = 16,
    l2_alpha: float = 0.05,
    l2_tau: float = 0.50,
    kappa: float = KAPPA_DEFAULT,
    max_goals: int = 10,
) -> tuple[ResumenMetricas1X2, ResumenMetricas1X2, list[tuple[float, float]]]:
    """Evalúa fuera de muestra la calibración cronológica de `(alpha_xi, tau)`.

    Retorna `(metricas_baseline_oos, metricas_calibrado_oos, historial_parametros)`
    asegurando que cada bloque de evaluación usa solo parámetros ajustados con partidos
    estrictamente anteriores (`kickoff_ts` previo).
    """
    validos = sorted(
        (r for r in registros if r.snapshot_para(horizonte) is not None),
        key=lambda r: (r.kickoff_ts, r.match_id),
    )
    if len(validos) <= min_entrenamiento:
        raise ValueError(
            f"Se requieren más de {min_entrenamiento} registros para walk-forward "
            f"(recibidos {len(validos)})."
        )
    if paso_recalibracion < 1:
        raise ValueError("paso_recalibracion debe ser >= 1.")

    probs_base_oos: list[tuple[float, float, float]] = []
    probs_cal_oos: list[tuple[float, float, float]] = []
    outcomes_oos: list[int] = []
    historial: list[tuple[float, float]] = []

    for inicio in range(min_entrenamiento, len(validos), paso_recalibracion):
        fin = min(inicio + paso_recalibracion, len(validos))
        lote_eval = validos[inicio:fin]
        corte_ts = lote_eval[0].kickoff_ts
        entrenamiento = [r for r in validos[:inicio] if r.kickoff_ts < corte_ts]
        if not entrenamiento:
            continue

        cal = calibrar_hiperparametros_ajuste(
            entrenamiento,
            horizonte=horizonte,
            l2_alpha=l2_alpha,
            l2_tau=l2_tau,
            kappa=kappa,
            max_goals=max_goals,
        )
        historial.append((cal.alpha_xi, cal.tau))

        for reg in lote_eval:
            snap = reg.snapshot_para(horizonte)
            assert snap is not None
            probs_base_oos.append(
                _probs_desde_snapshot(
                    snap,
                    alpha_xi=0.0,
                    tau=0.0,
                    kappa=kappa,
                    rho=reg.rho,
                    max_goals=max_goals,
                )
            )
            probs_cal_oos.append(
                _probs_desde_snapshot(
                    snap,
                    alpha_xi=cal.alpha_xi,
                    tau=cal.tau,
                    kappa=kappa,
                    rho=reg.rho,
                    max_goals=max_goals,
                )
            )
            outcomes_oos.append(int(resultado_desde_goles(reg.home_goals, reg.away_goals)))

    if not outcomes_oos:
        raise ValueError(
            "No se generaron predicciones fuera de muestra en calibración walk-forward."
        )

    return (
        resumen_evaluacion_1x2(probs_base_oos, outcomes_oos),
        resumen_evaluacion_1x2(probs_cal_oos, outcomes_oos),
        historial,
    )


def ejecutar_ablacion_multimodal(
    registros: Sequence[RegistroEvaluacionMultimodal],
    *,
    alpha_xi: float = 1.0,
    tau: float = TAU_DEFAULT,
    kappa: float = KAPPA_DEFAULT,
    max_goals: int = 10,
) -> ResultadoAblacionMultimodal:
    """Ejecuta pruebas de ablación `Baseline` vs `T-24h` vs `T-45m` vs mercado *devig*."""
    if not registros:
        raise ValueError("Se requiere al menos un registro para ejecutar la ablación.")
    if not math.isfinite(alpha_xi) or alpha_xi < 0.0:
        raise ValueError(f"alpha_xi debe ser finito y >= 0; recibido {alpha_xi}.")
    if not math.isfinite(tau) or tau < 0.0:
        raise ValueError(f"tau debe ser finito y >= 0; recibido {tau}.")

    outcomes = [int(resultado_desde_goles(r.home_goals, r.away_goals)) for r in registros]

    probs_base = [
        _probs_desde_snapshot(
            r.snapshot_referencia_base(),
            alpha_xi=0.0,
            tau=0.0,
            kappa=kappa,
            rho=r.rho,
            max_goals=max_goals,
        )
        for r in registros
    ]
    met_base = resumen_evaluacion_1x2(probs_base, outcomes)
    met_unif = resumen_evaluacion_1x2([_PROBS_UNIFORME] * len(registros), outcomes)

    # T-24h
    regs_24 = [r for r in registros if r.snapshot_t24h is not None]
    met_24: ResumenMetricas1X2 | None = None
    delta_24_vs_base: float | None = None
    if regs_24:
        out_24 = [int(resultado_desde_goles(r.home_goals, r.away_goals)) for r in regs_24]
        p_24 = [
            _probs_desde_snapshot(
                r.snapshot_t24h,
                alpha_xi=alpha_xi,
                tau=tau,
                kappa=kappa,
                rho=r.rho,
                max_goals=max_goals,
            )
            for r in regs_24
            if r.snapshot_t24h is not None
        ]
        p_base_24 = [
            _probs_desde_snapshot(
                r.snapshot_t24h,
                alpha_xi=0.0,
                tau=0.0,
                kappa=kappa,
                rho=r.rho,
                max_goals=max_goals,
            )
            for r in regs_24
            if r.snapshot_t24h is not None
        ]
        met_24 = resumen_evaluacion_1x2(p_24, out_24)
        delta_24_vs_base = met_24.log_loss - log_loss_1x2(p_base_24, out_24)

    # T-45m
    regs_45 = [r for r in registros if r.snapshot_t45m is not None]
    met_45: ResumenMetricas1X2 | None = None
    delta_45_vs_base: float | None = None
    if regs_45:
        out_45 = [int(resultado_desde_goles(r.home_goals, r.away_goals)) for r in regs_45]
        p_45 = [
            _probs_desde_snapshot(
                r.snapshot_t45m,
                alpha_xi=alpha_xi,
                tau=tau,
                kappa=kappa,
                rho=r.rho,
                max_goals=max_goals,
            )
            for r in regs_45
            if r.snapshot_t45m is not None
        ]
        p_base_45 = [
            _probs_desde_snapshot(
                r.snapshot_t45m,
                alpha_xi=0.0,
                tau=0.0,
                kappa=kappa,
                rho=r.rho,
                max_goals=max_goals,
            )
            for r in regs_45
            if r.snapshot_t45m is not None
        ]
        met_45 = resumen_evaluacion_1x2(p_45, out_45)
        delta_45_vs_base = met_45.log_loss - log_loss_1x2(p_base_45, out_45)

    # Comparación directa T-45m vs T-24h en partidos con ambos horizontes
    regs_ambos = [
        r for r in registros if r.snapshot_t24h is not None and r.snapshot_t45m is not None
    ]
    delta_45_vs_24: float | None = None
    if regs_ambos:
        out_ambos = [int(resultado_desde_goles(r.home_goals, r.away_goals)) for r in regs_ambos]
        ll_24_a = log_loss_1x2(
            [
                _probs_desde_snapshot(
                    r.snapshot_t24h,
                    alpha_xi=alpha_xi,
                    tau=tau,
                    kappa=kappa,
                    rho=r.rho,
                    max_goals=max_goals,
                )
                for r in regs_ambos
                if r.snapshot_t24h is not None
            ],
            out_ambos,
        )
        ll_45_a = log_loss_1x2(
            [
                _probs_desde_snapshot(
                    r.snapshot_t45m,
                    alpha_xi=alpha_xi,
                    tau=tau,
                    kappa=kappa,
                    rho=r.rho,
                    max_goals=max_goals,
                )
                for r in regs_ambos
                if r.snapshot_t45m is not None
            ],
            out_ambos,
        )
        delta_45_vs_24 = ll_45_a - ll_24_a

    # Ablación por componente en el horizonte principal disponible (T-45m o T-24h):
    # Base + δ_XI (tau=0) y Base + S_news (alpha_xi=0)
    regs_comp = regs_45 if regs_45 else regs_24
    horizonte_comp = HorizonteSnapshot.T_45M if regs_45 else HorizonteSnapshot.T_24H
    met_solo_xi: ResumenMetricas1X2 | None = None
    met_solo_news: ResumenMetricas1X2 | None = None
    delta_solo_xi: float | None = None
    delta_solo_news: float | None = None
    if regs_comp:
        out_comp = [int(resultado_desde_goles(r.home_goals, r.away_goals)) for r in regs_comp]
        snaps_comp = [r.snapshot_para(horizonte_comp) for r in regs_comp]
        p_base_comp = [
            _probs_desde_snapshot(
                snap,
                alpha_xi=0.0,
                tau=0.0,
                kappa=kappa,
                rho=r.rho,
                max_goals=max_goals,
            )
            for r, snap in zip(regs_comp, snaps_comp, strict=True)
            if snap is not None
        ]
        ll_base_comp = log_loss_1x2(p_base_comp, out_comp)
        p_solo_xi = [
            _probs_desde_snapshot(
                snap,
                alpha_xi=alpha_xi,
                tau=0.0,
                kappa=kappa,
                rho=r.rho,
                max_goals=max_goals,
            )
            for r, snap in zip(regs_comp, snaps_comp, strict=True)
            if snap is not None
        ]
        p_solo_news = [
            _probs_desde_snapshot(
                snap,
                alpha_xi=0.0,
                tau=tau,
                kappa=kappa,
                rho=r.rho,
                max_goals=max_goals,
            )
            for r, snap in zip(regs_comp, snaps_comp, strict=True)
            if snap is not None
        ]
        met_solo_xi = resumen_evaluacion_1x2(p_solo_xi, out_comp)
        met_solo_news = resumen_evaluacion_1x2(p_solo_news, out_comp)
        delta_solo_xi = met_solo_xi.log_loss - ll_base_comp
        delta_solo_news = met_solo_news.log_loss - ll_base_comp

    # Mercado devig
    regs_mkt = [r for r in registros if r.cuotas_1x2 is not None]
    met_mkt_pow: ResumenMetricas1X2 | None = None
    met_mkt_prop: ResumenMetricas1X2 | None = None
    delta_45_vs_mkt: float | None = None
    delta_mkt_pow_vs_base: float | None = None
    delta_mkt_prop_vs_base: float | None = None
    if regs_mkt:
        out_mkt = [int(resultado_desde_goles(r.home_goals, r.away_goals)) for r in regs_mkt]
        met_mkt_pow = resumen_evaluacion_1x2(
            [
                remover_vig_1x2(r.cuotas_1x2, metodo=MetodoDevig.POTENCIA)
                for r in regs_mkt
                if r.cuotas_1x2 is not None
            ],
            out_mkt,
        )
        met_mkt_prop = resumen_evaluacion_1x2(
            [
                remover_vig_1x2(r.cuotas_1x2, metodo=MetodoDevig.PROPORCIONAL)
                for r in regs_mkt
                if r.cuotas_1x2 is not None
            ],
            out_mkt,
        )
        # Comparación justa contra baseline exactamente sobre el mismo subconjunto con cuotas
        ll_base_en_mkt = log_loss_1x2(
            [
                _probs_desde_snapshot(
                    r.snapshot_referencia_base(),
                    alpha_xi=0.0,
                    tau=0.0,
                    kappa=kappa,
                    rho=r.rho,
                    max_goals=max_goals,
                )
                for r in regs_mkt
            ],
            out_mkt,
        )
        delta_mkt_pow_vs_base = met_mkt_pow.log_loss - ll_base_en_mkt
        delta_mkt_prop_vs_base = met_mkt_prop.log_loss - ll_base_en_mkt
        regs_45_mkt = [r for r in regs_mkt if r.snapshot_t45m is not None]
        if regs_45_mkt:
            out_45_mkt = [
                int(resultado_desde_goles(r.home_goals, r.away_goals)) for r in regs_45_mkt
            ]
            ll_45_m = log_loss_1x2(
                [
                    _probs_desde_snapshot(
                        r.snapshot_t45m,
                        alpha_xi=alpha_xi,
                        tau=tau,
                        kappa=kappa,
                        rho=r.rho,
                        max_goals=max_goals,
                    )
                    for r in regs_45_mkt
                    if r.snapshot_t45m is not None
                ],
                out_45_mkt,
            )
            ll_mkt_m = log_loss_1x2(
                [
                    remover_vig_1x2(r.cuotas_1x2, metodo=MetodoDevig.POTENCIA)
                    for r in regs_45_mkt
                    if r.cuotas_1x2 is not None
                ],
                out_45_mkt,
            )
            delta_45_vs_mkt = ll_45_m - ll_mkt_m

    return ResultadoAblacionMultimodal(
        n_partidos=len(registros),
        alpha_xi=alpha_xi,
        tau=tau,
        metricas_baseline=met_base,
        metricas_t24h=met_24,
        metricas_t45m=met_45,
        metricas_mercado_potencia=met_mkt_pow,
        metricas_mercado_proporcional=met_mkt_prop,
        metricas_uniforme=met_unif,
        delta_ll_t24h_vs_base=delta_24_vs_base,
        delta_ll_t45m_vs_base=delta_45_vs_base,
        delta_ll_t45m_vs_t24h=delta_45_vs_24,
        delta_ll_t45m_vs_mercado=delta_45_vs_mkt,
        delta_ll_mercado_potencia_vs_base=delta_mkt_pow_vs_base,
        delta_ll_mercado_proporcional_vs_base=delta_mkt_prop_vs_base,
        metricas_solo_delta_xi=met_solo_xi,
        metricas_solo_s_news=met_solo_news,
        delta_ll_solo_delta_xi_vs_base=delta_solo_xi,
        delta_ll_solo_s_news_vs_base=delta_solo_news,
    )


def formatear_reporte_ablacion_multimodal(ablacion: ResultadoAblacionMultimodal) -> str:
    """Formatea los resultados de ablación multimodal en una tabla Markdown compacta."""
    lineas = [
        "| Variante | N | Log-Loss | Brier | RPS | Acc | ΔLL vs Baseline |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    b = ablacion.metricas_baseline
    lineas.append(
        f"| baseline | {b.n_partidos} | {b.log_loss:.4f} | {b.brier_score:.4f} | "
        f"{b.rps:.4f} | {b.accuracy:.3f} | +0.0000 |"
    )
    if ablacion.metricas_t24h is not None:
        m = ablacion.metricas_t24h
        d = ablacion.delta_ll_t24h_vs_base if ablacion.delta_ll_t24h_vs_base is not None else 0.0
        lineas.append(
            f"| T-24h | {m.n_partidos} | {m.log_loss:.4f} | {m.brier_score:.4f} | "
            f"{m.rps:.4f} | {m.accuracy:.3f} | {d:+.4f} |"
        )
    if ablacion.metricas_t45m is not None:
        m = ablacion.metricas_t45m
        d = ablacion.delta_ll_t45m_vs_base if ablacion.delta_ll_t45m_vs_base is not None else 0.0
        lineas.append(
            f"| T-45m | {m.n_partidos} | {m.log_loss:.4f} | {m.brier_score:.4f} | "
            f"{m.rps:.4f} | {m.accuracy:.3f} | {d:+.4f} |"
        )
    if ablacion.metricas_solo_delta_xi is not None:
        m = ablacion.metricas_solo_delta_xi
        d = (
            ablacion.delta_ll_solo_delta_xi_vs_base
            if ablacion.delta_ll_solo_delta_xi_vs_base is not None
            else 0.0
        )
        lineas.append(
            f"| solo_delta_xi | {m.n_partidos} | {m.log_loss:.4f} | {m.brier_score:.4f} | "
            f"{m.rps:.4f} | {m.accuracy:.3f} | {d:+.4f} |"
        )
    if ablacion.metricas_solo_s_news is not None:
        m = ablacion.metricas_solo_s_news
        d = (
            ablacion.delta_ll_solo_s_news_vs_base
            if ablacion.delta_ll_solo_s_news_vs_base is not None
            else 0.0
        )
        lineas.append(
            f"| solo_s_news | {m.n_partidos} | {m.log_loss:.4f} | {m.brier_score:.4f} | "
            f"{m.rps:.4f} | {m.accuracy:.3f} | {d:+.4f} |"
        )
    if ablacion.metricas_mercado_potencia is not None:
        mk = ablacion.metricas_mercado_potencia
        d_mk = (
            ablacion.delta_ll_mercado_potencia_vs_base
            if ablacion.delta_ll_mercado_potencia_vs_base is not None
            else mk.log_loss - b.log_loss
        )
        lineas.append(
            f"| mercado_devig_potencia | {mk.n_partidos} | {mk.log_loss:.4f} | "
            f"{mk.brier_score:.4f} | {mk.rps:.4f} | {mk.accuracy:.3f} | "
            f"{d_mk:+.4f} |"
        )
    if ablacion.metricas_mercado_proporcional is not None:
        mkp = ablacion.metricas_mercado_proporcional
        d_mkp = (
            ablacion.delta_ll_mercado_proporcional_vs_base
            if ablacion.delta_ll_mercado_proporcional_vs_base is not None
            else mkp.log_loss - b.log_loss
        )
        lineas.append(
            f"| mercado_devig_proporcional | {mkp.n_partidos} | {mkp.log_loss:.4f} | "
            f"{mkp.brier_score:.4f} | {mkp.rps:.4f} | {mkp.accuracy:.3f} | "
            f"{d_mkp:+.4f} |"
        )
    u = ablacion.metricas_uniforme
    lineas.append(
        f"| uniforme_1x2 | {u.n_partidos} | {u.log_loss:.4f} | {u.brier_score:.4f} | "
        f"{u.rps:.4f} | {u.accuracy:.3f} | {u.log_loss - b.log_loss:+.4f} |"
    )
    if ablacion.delta_ll_t45m_vs_mercado is not None:
        lineas.append("")
        lineas.append(
            f"ΔLL (T-45m vs Mercado devig potencia): {ablacion.delta_ll_t45m_vs_mercado:+.4f}"
        )
    return "\n".join(lineas)


def _construir_parser_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluacion.calibracion",
        description="Ejecuta ablación multimodal sobre snapshots shadow-mode y cuotas de cierre.",
    )
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=DEFAULT_SNAPSHOTS_DIR,
        help=f"Directorio del TemporalFeatureStore (default: {DEFAULT_SNAPSHOTS_DIR}).",
    )
    parser.add_argument(
        "--predictions-input",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
        help=f"JSONL de predicciones shadow (default: {DEFAULT_PREDICTIONS_PATH}).",
    )
    parser.add_argument(
        "--odds-input",
        type=Path,
        default=DEFAULT_ODDS_SHADOW_PATH,
        help=f"JSONL de cuotas 1X2 congeladas (default: {DEFAULT_ODDS_SHADOW_PATH}).",
    )
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=[2026, 2027],
        help="Temporadas ESPN para cruzar resultados oficiales (default: 2026 2027).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Directorio de caché de resultados ESPN (default: {DEFAULT_CACHE_DIR}).",
    )
    parser.add_argument("--alpha-xi", type=float, default=1.0, help="Peso escalar alpha_xi.")
    parser.add_argument("--tau", type=float, default=TAU_DEFAULT, help="Techo tau de noticias.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para `python -m evaluacion.calibracion`."""
    args = _construir_parser_cli().parse_args(argv)
    store = TemporalFeatureStore(args.snapshots_dir)
    espn = ESPNChileConnector(cache_dir=args.cache_dir, refrescar_cache_incompleto=True)
    partidos = espn.fetch_multi_season_records(args.seasons, usar_cache=True)
    cuotas = cargar_cuotas_jsonl(args.odds_input)
    preds = cargar_predicciones_shadow(args.predictions_input)

    registros = construir_registros_evaluacion_multimodal(
        partidos,
        store,
        cuotas_shadow=cuotas,
        predicciones_shadow=preds,
    )
    if not registros:
        print(
            "Sin partidos finalizados emparejados con snapshots shadow-mode todavía "
            f"(snapshots={len(store.list_snapshots())}, cuotas={len(cuotas)})."
        )
        return 0

    con_cuotas = sum(1 for r in registros if r.cuotas_1x2 is not None)
    ablacion = ejecutar_ablacion_multimodal(
        registros,
        alpha_xi=args.alpha_xi,
        tau=args.tau,
    )
    print(f"Registros evaluados: {len(registros)} | Con cuotas de cierre: {con_cuotas}")
    print(formatear_reporte_ablacion_multimodal(ablacion))
    if len(registros) >= 20:
        horizonte_diag = (
            HorizonteSnapshot.T_45M
            if any(r.snapshot_t45m is not None for r in registros)
            else HorizonteSnapshot.T_24H
        )
        validos_diag = [r for r in registros if r.snapshot_para(horizonte_diag) is not None]
        if len(validos_diag) >= 20:
            probs_diag = [
                _probs_desde_snapshot(
                    snap,
                    alpha_xi=args.alpha_xi,
                    tau=args.tau,
                    kappa=KAPPA_DEFAULT,
                    rho=r.rho,
                    max_goals=10,
                )
                for r in validos_diag
                if (snap := r.snapshot_para(horizonte_diag)) is not None
            ]
            outs_diag = [
                int(resultado_desde_goles(r.home_goals, r.away_goals)) for r in validos_diag
            ]
            cal_t = calibrar_temperatura_1x2(probs_diag, outs_diag)
            print(
                f"\nDiagnóstico temperatura ({horizonte_diag.value}, N={cal_t.n_partidos}): "
                f"T_opt={cal_t.temperatura:.3f} | LL {cal_t.log_loss_antes:.4f} -> "
                f"{cal_t.log_loss_despues:.4f} | ECE {cal_t.ece_antes:.4f} -> "
                f"{cal_t.ece_despues:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
