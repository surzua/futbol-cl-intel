"""Validación cronológica *walk-forward* y pruebas de ablación del baseline.

Garantiza evaluación estrictamente fuera de muestra sin *data leakage*:
para predecir cualquier partido con fecha `t`, el modelo solo observa partidos
finalizados con timestamp estrictamente anterior a la fecha de corte (`fecha_utc < corte_utc`).
"""

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from evaluacion.metricas import (
    MetodoDevig,
    Resultado1X2,
    ResumenMetricas1X2,
    remover_vig_1x2,
    resultado_desde_goles,
    resumen_evaluacion_1x2,
)
from ingesta.odds import (
    DEFAULT_HISTORICAL_ODDS_PATH,
    backfill_cuotas_espn,
    cargar_cuotas_jsonl,
    enriquecer_partidos_con_cuotas,
)
from ingesta.stats import (
    ESPNChileConnector,
    EstimadorXGPorTiros,
    RegistroPartido,
    cargar_partidos_csv,
)
from modelo.dixon_coles import (
    DESCUENTO_INTER_TEMPORADA_DEFAULT,
    L2_REG_DEFAULT,
    L2_REG_LOCALES_DEFAULT,
    L2_REG_XG_DEFAULT,
    PRIOR_ASCENDIDO_DEFAULT,
    PRIOR_GRANDE_DEFAULT,
    XI_DEFAULT,
    XI_XG_DEFAULT,
    DixonColesModel,
    calcular_contexto_partido_causal,
    enriquecer_partidos_con_contexto_causal,
)

_PROBS_UNIFORME: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


@dataclass(frozen=True, slots=True)
class PrediccionWalkForward:
    """Predicción fuera de muestra de un partido individual en validación cronológica."""

    match_id: str
    fecha_utc: datetime
    season: int
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    outcome: Resultado1X2
    lambda_h_base: float
    lambda_a_base: float
    rho: float
    probs_modelo: tuple[float, float, float]
    probs_mercado_potencia: tuple[float, float, float] | None = None
    probs_mercado_proporcional: tuple[float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class ResultadoWalkForward:
    """Resumen completo de una corrida *walk-forward* fuera de muestra."""

    nombre: str
    n_entrenamiento_inicial: int
    n_reentrenamientos: int
    predicciones: tuple[PrediccionWalkForward, ...]
    metricas_modelo: ResumenMetricas1X2
    metricas_uniforme: ResumenMetricas1X2
    metricas_mercado_potencia: ResumenMetricas1X2 | None
    metricas_mercado_proporcional: ResumenMetricas1X2 | None
    metricas_por_temporada: dict[int, ResumenMetricas1X2]
    delta_log_loss_vs_uniforme: float
    delta_log_loss_vs_mercado: float | None


def _normalizar_fecha_corte(valor: date | datetime) -> datetime:
    if isinstance(valor, datetime):
        return valor.astimezone(UTC) if valor.tzinfo is not None else valor.replace(tzinfo=UTC)
    return datetime(valor.year, valor.month, valor.day, tzinfo=UTC)


def ejecutar_walk_forward(
    partidos: Sequence[RegistroPartido],
    *,
    min_partidos_entrenamiento: int = 160,
    fecha_inicio_eval: date | datetime | None = None,
    reentrenar_cada_dias: int = 7,
    xi: float = XI_DEFAULT,
    l2_reg: float = L2_REG_DEFAULT,
    l2_reg_locales: float | None = None,
    usar_factores_locales: bool = False,
    usar_altitud_bilateral: bool = False,
    usar_estadio_alternativo: bool = False,
    usar_descanso: bool = False,
    usar_incentivos_cierre: bool = False,
    peso_xg: float = 0.0,
    usar_xg_proxy_tiros: bool = False,
    prior_ascendido: float = 0.0,
    prior_grande: float = 0.0,
    l2_adaptativo: bool = False,
    descuento_inter_temporada: float = 1.0,
    partidos_copas: Sequence[tuple[datetime, str]] = (),
    max_goals: int = 10,
    nombre: str = "dixon_coles",
) -> ResultadoWalkForward:
    """Ejecuta validación *walk-forward* cronológica con ventana expansiva sin *leakage*.

    Agrupa partidos por día UTC para asegurar que encuentros de la misma jornada
    nunca contaminen el entrenamiento mutuo.
    """
    if min_partidos_entrenamiento < 2:
        raise ValueError("min_partidos_entrenamiento debe ser >= 2.")
    if reentrenar_cada_dias < 0:
        raise ValueError("reentrenar_cada_dias debe ser >= 0.")

    ordenados = sorted(partidos, key=lambda p: (p.fecha_utc, p.match_id))
    if len(ordenados) <= min_partidos_entrenamiento:
        raise ValueError(
            f"Se necesitan más de {min_partidos_entrenamiento} partidos para evaluar "
            f"(recibidos {len(ordenados)})."
        )

    inicio_eval_utc = (
        _normalizar_fecha_corte(fecha_inicio_eval) if fecha_inicio_eval is not None else None
    )

    # Agrupar por fecha calendario UTC para corte temporal limpio por día de partidos.
    por_dia: dict[date, list[RegistroPartido]] = defaultdict(list)
    for p in ordenados:
        por_dia[p.fecha_utc.astimezone(UTC).date()].append(p)
    dias_ordenados = sorted(por_dia.keys())

    historico_previo: list[RegistroPartido] = []
    modelo_actual: DixonColesModel | None = None
    ultimo_fit_dia: date | None = None
    n_reentrenamientos = 0
    n_entrenamiento_inicial = 0
    predicciones: list[PrediccionWalkForward] = []

    for dia in dias_ordenados:
        lote_dia = por_dia[dia]
        corte_utc = datetime(dia.year, dia.month, dia.day, tzinfo=UTC)

        cumple_minimo = len(historico_previo) >= min_partidos_entrenamiento
        cumple_fecha = inicio_eval_utc is None or corte_utc >= inicio_eval_utc

        if cumple_minimo and cumple_fecha:
            necesita_reentrenar = (
                modelo_actual is None
                or ultimo_fit_dia is None
                or reentrenar_cada_dias == 0
                or (dia - ultimo_fit_dia).days >= reentrenar_cada_dias
            )
            if necesita_reentrenar:
                if usar_xg_proxy_tiros and peso_xg > 0.0:
                    # Calibración estricta en muestra usando solo partidos pasados (cero leakage)
                    est_xg = EstimadorXGPorTiros.fit(historico_previo)
                    train_matches = [est_xg.a_partido_historico(p) for p in historico_previo]
                else:
                    train_matches = [p.a_partido_historico() for p in historico_previo]
                if usar_descanso or usar_incentivos_cierre:
                    train_matches = enriquecer_partidos_con_contexto_causal(
                        train_matches,
                        partidos_copas=partidos_copas,
                    )
                modelo_actual = DixonColesModel(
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
                    fecha_referencia=corte_utc,
                    temporada_referencia=lote_dia[0].season,
                )
                ultimo_fit_dia = dia
                n_reentrenamientos += 1
                if n_entrenamiento_inicial == 0:
                    n_entrenamiento_inicial = len(historico_previo)

            assert modelo_actual is not None
            hist_partidos_ctx = (
                [h.a_partido_historico() for h in historico_previo]
                if (usar_descanso or usar_incentivos_cierre)
                else ()
            )
            for p in lote_dia:
                cong_h = 0.0
                cong_a = 0.0
                dif_inc = 0.0
                if usar_descanso or usar_incentivos_cierre:
                    ctx_p = calcular_contexto_partido_causal(
                        hist_partidos_ctx,
                        home_team=p.home_team,
                        away_team=p.away_team,
                        fecha_partido=p.fecha_utc,
                        season=p.season,
                        partidos_copas=partidos_copas,
                    )
                    cong_h = ctx_p.congestion_h
                    cong_a = ctx_p.congestion_a
                    dif_inc = ctx_p.diferencial_incentivos
                pred_rates = modelo_actual.predict_rates(
                    p.home_team,
                    p.away_team,
                    estadio=p.estadio,
                    fecha=p.fecha_utc,
                    congestion_h=cong_h,
                    congestion_a=cong_a,
                    diferencial_incentivos=dif_inc,
                    fallback_promedio=True,
                )
                dist = modelo_actual.predict_poisson(
                    p.home_team,
                    p.away_team,
                    max_goals=max_goals,
                    estadio=p.estadio,
                    fecha=p.fecha_utc,
                    congestion_h=cong_h,
                    congestion_a=cong_a,
                    diferencial_incentivos=dif_inc,
                    fallback_promedio=True,
                )
                p_mkt_pow = (
                    remover_vig_1x2(p.cuotas_1x2, metodo=MetodoDevig.POTENCIA)
                    if p.cuotas_1x2 is not None
                    else None
                )
                p_mkt_prop = (
                    remover_vig_1x2(p.cuotas_1x2, metodo=MetodoDevig.PROPORCIONAL)
                    if p.cuotas_1x2 is not None
                    else None
                )
                predicciones.append(
                    PrediccionWalkForward(
                        match_id=p.match_id,
                        fecha_utc=p.fecha_utc,
                        season=p.season,
                        home_team=p.home_team,
                        away_team=p.away_team,
                        home_goals=p.home_goals,
                        away_goals=p.away_goals,
                        outcome=resultado_desde_goles(p.home_goals, p.away_goals),
                        lambda_h_base=pred_rates.lambda_h_base,
                        lambda_a_base=pred_rates.lambda_a_base,
                        rho=pred_rates.rho,
                        probs_modelo=dist.probs_1x2,
                        probs_mercado_potencia=p_mkt_pow,
                        probs_mercado_proporcional=p_mkt_prop,
                    )
                )

        # Solo después de predecir todo el día se incorpora al histórico (anti-leakage).
        historico_previo.extend(lote_dia)

    if not predicciones:
        raise ValueError(
            "No quedaron partidos en la ventana de evaluación con los parámetros indicados."
        )

    probs_mod = [p.probs_modelo for p in predicciones]
    outcomes = [int(p.outcome) for p in predicciones]
    metricas_modelo = resumen_evaluacion_1x2(probs_mod, outcomes)
    metricas_uniforme = resumen_evaluacion_1x2([_PROBS_UNIFORME] * len(predicciones), outcomes)

    con_cuotas = [p for p in predicciones if p.probs_mercado_potencia is not None]
    if con_cuotas:
        outcomes_cuotas = [int(p.outcome) for p in con_cuotas]
        metricas_mkt_pow = resumen_evaluacion_1x2(
            [p.probs_mercado_potencia for p in con_cuotas if p.probs_mercado_potencia is not None],
            outcomes_cuotas,
        )
        metricas_mkt_prop = resumen_evaluacion_1x2(
            [
                p.probs_mercado_proporcional
                for p in con_cuotas
                if p.probs_mercado_proporcional is not None
            ],
            outcomes_cuotas,
        )
        # Comparación justa exactamente sobre los mismos partidos que tienen cuotas
        metricas_mod_en_cuotas = resumen_evaluacion_1x2(
            [p.probs_modelo for p in con_cuotas],
            outcomes_cuotas,
        )
        delta_vs_mercado: float | None = metricas_mod_en_cuotas.log_loss - metricas_mkt_pow.log_loss
    else:
        metricas_mkt_pow = None
        metricas_mkt_prop = None
        delta_vs_mercado = None

    por_temporada: dict[int, list[PrediccionWalkForward]] = defaultdict(list)
    for pred in predicciones:
        por_temporada[pred.season].append(pred)
    metricas_por_temporada = {
        season: resumen_evaluacion_1x2(
            [p.probs_modelo for p in items],
            [int(p.outcome) for p in items],
        )
        for season, items in sorted(por_temporada.items())
    }

    return ResultadoWalkForward(
        nombre=nombre,
        n_entrenamiento_inicial=n_entrenamiento_inicial,
        n_reentrenamientos=n_reentrenamientos,
        predicciones=tuple(predicciones),
        metricas_modelo=metricas_modelo,
        metricas_uniforme=metricas_uniforme,
        metricas_mercado_potencia=metricas_mkt_pow,
        metricas_mercado_proporcional=metricas_mkt_prop,
        metricas_por_temporada=metricas_por_temporada,
        delta_log_loss_vs_uniforme=metricas_modelo.log_loss - metricas_uniforme.log_loss,
        delta_log_loss_vs_mercado=delta_vs_mercado,
    )


@dataclass(frozen=True, slots=True)
class ResultadoSeleccionHiperparametros:
    """Resultado de una búsqueda en grilla cronológica sin *leakage* para `(xi, l2_reg)`."""

    mejor_xi: float
    mejor_l2_reg: float
    mejor_log_loss: float
    candidatos: tuple[tuple[float, float, float], ...]


def seleccionar_hiperparametros_walk_forward(
    partidos: Sequence[RegistroPartido],
    *,
    grilla_xi: Sequence[float] = (0.0018, 0.003, 0.004),
    grilla_l2: Sequence[float] = (1.0, 4.0, 8.0, 12.0),
    min_partidos_entrenamiento: int = 240,
    fecha_inicio_eval: date | datetime | None = None,
    reentrenar_cada_dias: int = 7,
    usar_factores_locales: bool = False,
) -> ResultadoSeleccionHiperparametros:
    """Evalúa una grilla `(xi, l2_reg)` en *walk-forward* estricto y elige el menor Log-Loss."""
    if not grilla_xi or not grilla_l2:
        raise ValueError("grilla_xi y grilla_l2 deben contener al menos un valor.")

    evaluaciones: list[tuple[float, float, float]] = []
    for xi_val in grilla_xi:
        for l2_val in grilla_l2:
            res = ejecutar_walk_forward(
                partidos,
                min_partidos_entrenamiento=min_partidos_entrenamiento,
                fecha_inicio_eval=fecha_inicio_eval,
                reentrenar_cada_dias=reentrenar_cada_dias,
                xi=xi_val,
                l2_reg=l2_val,
                usar_factores_locales=usar_factores_locales,
            )
            evaluaciones.append((float(xi_val), float(l2_val), res.metricas_modelo.log_loss))

    evaluaciones.sort(key=lambda item: (item[2], item[0], item[1]))
    mejor_xi, mejor_l2, mejor_ll = evaluaciones[0]
    return ResultadoSeleccionHiperparametros(
        mejor_xi=mejor_xi,
        mejor_l2_reg=mejor_l2,
        mejor_log_loss=mejor_ll,
        candidatos=tuple(evaluaciones),
    )


def ejecutar_ablacion_baseline(
    partidos: Sequence[RegistroPartido],
    *,
    min_partidos_entrenamiento: int = 240,
    fecha_inicio_eval: date | datetime | None = None,
    reentrenar_cada_dias: int = 7,
    xi: float = XI_DEFAULT,
    l2_reg: float = L2_REG_DEFAULT,
) -> dict[str, ResultadoWalkForward]:
    """Compara Dixon-Coles puro vs. Dixon-Coles + factores locales chilenos en la misma ventana."""
    base = ejecutar_walk_forward(
        partidos,
        min_partidos_entrenamiento=min_partidos_entrenamiento,
        fecha_inicio_eval=fecha_inicio_eval,
        reentrenar_cada_dias=reentrenar_cada_dias,
        xi=xi,
        l2_reg=l2_reg,
        usar_factores_locales=False,
        nombre="dixon_coles_base",
    )
    con_factores = ejecutar_walk_forward(
        partidos,
        min_partidos_entrenamiento=min_partidos_entrenamiento,
        fecha_inicio_eval=fecha_inicio_eval,
        reentrenar_cada_dias=reentrenar_cada_dias,
        xi=xi,
        l2_reg=l2_reg,
        usar_factores_locales=True,
        nombre="dixon_coles_factores_cl",
    )
    return {
        base.nombre: base,
        con_factores.nombre: con_factores,
    }


def ejecutar_ablacion_xg(
    partidos: Sequence[RegistroPartido],
    *,
    pesos_xg: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.0),
    usar_xg_proxy_tiros: bool = True,
    usar_factores_locales: bool = True,
    usar_altitud_bilateral: bool = True,
    usar_estadio_alternativo: bool = True,
    usar_descanso: bool = True,
    usar_incentivos_cierre: bool = True,
    min_partidos_entrenamiento: int = 240,
    fecha_inicio_eval: date | datetime | None = None,
    reentrenar_cada_dias: int = 7,
    xi: float = XI_XG_DEFAULT,
    l2_reg: float = L2_REG_XG_DEFAULT,
    l2_reg_locales: float = L2_REG_LOCALES_DEFAULT,
    prior_ascendido: float = PRIOR_ASCENDIDO_DEFAULT,
    prior_grande: float = PRIOR_GRANDE_DEFAULT,
    l2_adaptativo: bool = True,
    descuento_inter_temporada: float = DESCUENTO_INTER_TEMPORADA_DEFAULT,
    partidos_copas: Sequence[tuple[datetime, str]] = (),
) -> dict[str, ResultadoWalkForward]:
    """Evalúa en *walk-forward* reemplazar o combinar goles con xG/xGA en `DixonColesModel`."""
    if not pesos_xg:
        raise ValueError("pesos_xg debe contener al menos un valor en [0, 1].")

    resultados: dict[str, ResultadoWalkForward] = {}
    for w in pesos_xg:
        etiqueta = "dixon_coles_goles" if w == 0.0 else f"dixon_coles_xg_{int(round(w * 100)):03d}"
        res = ejecutar_walk_forward(
            partidos,
            min_partidos_entrenamiento=min_partidos_entrenamiento,
            fecha_inicio_eval=fecha_inicio_eval,
            reentrenar_cada_dias=reentrenar_cada_dias,
            xi=xi,
            l2_reg=l2_reg,
            l2_reg_locales=l2_reg_locales,
            usar_factores_locales=usar_factores_locales,
            usar_altitud_bilateral=usar_altitud_bilateral,
            usar_estadio_alternativo=usar_estadio_alternativo,
            usar_descanso=usar_descanso,
            usar_incentivos_cierre=usar_incentivos_cierre,
            peso_xg=w,
            usar_xg_proxy_tiros=usar_xg_proxy_tiros,
            prior_ascendido=prior_ascendido,
            prior_grande=prior_grande,
            l2_adaptativo=l2_adaptativo,
            descuento_inter_temporada=descuento_inter_temporada,
            partidos_copas=partidos_copas,
            nombre=etiqueta,
        )
        resultados[etiqueta] = res
    return resultados


def formatear_reporte_walk_forward(resultados: Sequence[ResultadoWalkForward]) -> str:
    """Genera una tabla resumen legible para consola o reportes Markdown."""
    lineas = [
        "| Modelo | N | Log-Loss | Brier | RPS | Acc | ΔLL vs Unif | ΔLL vs Mercado |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for res in resultados:
        m = res.metricas_modelo
        delta_mkt = (
            f"{res.delta_log_loss_vs_mercado:+.4f}"
            if res.delta_log_loss_vs_mercado is not None
            else "N/A"
        )
        lineas.append(
            f"| {res.nombre} | {m.n_partidos} | {m.log_loss:.4f} | {m.brier_score:.4f} | "
            f"{m.rps:.4f} | {m.accuracy:.3f} | {res.delta_log_loss_vs_uniforme:+.4f} | "
            f"{delta_mkt} |"
        )

    if resultados:
        ref = resultados[0]
        u = ref.metricas_uniforme
        lineas.append(
            f"| uniforme_1x2 | {u.n_partidos} | {u.log_loss:.4f} | {u.brier_score:.4f} | "
            f"{u.rps:.4f} | {u.accuracy:.3f} | +0.0000 | N/A |"
        )
        if ref.metricas_mercado_potencia is not None:
            mk = ref.metricas_mercado_potencia
            lineas.append(
                f"| mercado_devig_potencia | {mk.n_partidos} | {mk.log_loss:.4f} | "
                f"{mk.brier_score:.4f} | {mk.rps:.4f} | {mk.accuracy:.3f} | "
                f"{mk.log_loss - u.log_loss:+.4f} | +0.0000 |"
            )
        if ref.metricas_mercado_proporcional is not None:
            mkp = ref.metricas_mercado_proporcional
            delta_prop = (
                f"{mkp.log_loss - ref.metricas_mercado_potencia.log_loss:+.4f}"
                if ref.metricas_mercado_potencia is not None
                else "N/A"
            )
            lineas.append(
                f"| mercado_devig_proporcional | {mkp.n_partidos} | {mkp.log_loss:.4f} | "
                f"{mkp.brier_score:.4f} | {mkp.rps:.4f} | {mkp.accuracy:.3f} | "
                f"{mkp.log_loss - u.log_loss:+.4f} | {delta_prop} |"
            )
    return "\n".join(lineas)


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta validación walk-forward y ablación baseline en Primera División CL."
    )
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=[2022, 2023, 2024, 2025, 2026],
        help="Temporadas a descargar desde ESPN (si no se entrega --csv).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Ruta opcional a un CSV local de partidos (omite descarga de ESPN).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/raw/espn"),
        help="Directorio de caché local para payloads crudos de ESPN.",
    )
    parser.add_argument(
        "--odds-jsonl",
        type=Path,
        default=DEFAULT_HISTORICAL_ODDS_PATH,
        help=(
            "Archivo JSONL de cuotas 1X2 históricas para enriquecer partidos y activar "
            f"ΔLL vs Mercado (default: {DEFAULT_HISTORICAL_ODDS_PATH}, si existe)."
        ),
    )
    parser.add_argument(
        "--fetch-missing-odds",
        action="store_true",
        help="Descarga desde ESPN Core las cuotas históricas faltantes antes de evaluar.",
    )
    parser.add_argument(
        "--no-odds",
        action="store_true",
        help="Omite el enriquecimiento con cuotas históricas incluso si existe `--odds-jsonl`.",
    )
    parser.add_argument(
        "--min-train",
        type=int,
        default=240,
        help="Mínimo de partidos históricos antes de iniciar la evaluación.",
    )
    parser.add_argument(
        "--retrain-days",
        type=int,
        default=7,
        help="Frecuencia de reentrenamiento en días calendario.",
    )
    parser.add_argument(
        "--xi",
        type=float,
        default=None,
        help="Decaimiento temporal diario (default: 0.003 en goles, 0.0025 en --eval-xg).",
    )
    parser.add_argument(
        "--l2",
        type=float,
        default=None,
        help="Regularización L2 equipos (default: 8.0 en goles, 2.5 en --eval-xg).",
    )
    parser.add_argument(
        "--l2-locales",
        type=float,
        default=L2_REG_LOCALES_DEFAULT,
        help=f"Regularización L2 para factores de estadio (default: {L2_REG_LOCALES_DEFAULT}).",
    )
    parser.add_argument(
        "--prior-ascendido",
        type=float,
        default=None,
        help="Prior log-rate para equipos recién ascendidos (default: 0.0 base, -0.15 --eval-xg).",
    )
    parser.add_argument(
        "--prior-grande",
        type=float,
        default=None,
        help=(
            "Prior estructural para clubes grandes "
            f"(default: 0.0 base, {PRIOR_GRANDE_DEFAULT} --eval-xg)."
        ),
    )
    parser.add_argument(
        "--con-copas",
        action="store_true",
        help="Incluye fechas de Libertadores/Sudamericana/Copa Chile en congestión de descanso.",
    )
    parser.add_argument(
        "--calibrar-temperatura",
        action="store_true",
        help="Evalúa temperature scaling walk-forward OOS sobre el mejor modelo del reporte.",
    )
    parser.add_argument(
        "--descuento-inter-temporada",
        type=float,
        default=None,
        help="Descuento por cambio de temporada en (0, 1] (default: 1.0 base, 0.75 --eval-xg).",
    )
    parser.add_argument(
        "--eval-xg",
        action="store_true",
        help="Ejecuta ablación walk-forward combinando goles con xG/xGA (o proxy de tiros ESPN).",
    )
    parser.add_argument(
        "--pesos-xg",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.50, 0.75, 1.0],
        help="Grilla de pesos xG en [0, 1] para `--eval-xg`.",
    )
    args = parser.parse_args()

    if args.csv is not None:
        partidos = cargar_partidos_csv(args.csv)
    else:
        conector = ESPNChileConnector(cache_dir=args.cache_dir)
        partidos = conector.fetch_multi_season_records(args.seasons)

    if not args.no_odds and args.odds_jsonl is not None:
        if args.fetch_missing_odds:
            backfill_cuotas_espn(partidos, output_path=args.odds_jsonl)
        if args.odds_jsonl.is_file():
            cuotas_hist = cargar_cuotas_jsonl(args.odds_jsonl)
            partidos = enriquecer_partidos_con_cuotas(partidos, cuotas_hist)

    n_con_cuotas = sum(1 for p in partidos if p.cuotas_1x2 is not None)
    n_con_xg = sum(1 for p in partidos if p.home_xg is not None and p.away_xg is not None)
    n_con_tiros = sum(
        1
        for p in partidos
        if p.home_shots is not None
        and p.home_shots_on_target is not None
        and p.away_shots is not None
        and p.away_shots_on_target is not None
    )
    print(
        f"Total partidos cargados: {len(partidos)} "
        f"(cuotas 1X2: {n_con_cuotas}/{len(partidos)}, "
        f"xG directo: {n_con_xg}/{len(partidos)}, "
        f"tiros ESPN: {n_con_tiros}/{len(partidos)})"
    )

    if args.eval_xg:
        xi_eff = XI_XG_DEFAULT if args.xi is None else args.xi
        l2_eff = L2_REG_XG_DEFAULT if args.l2 is None else args.l2
        prom_eff = PRIOR_ASCENDIDO_DEFAULT if args.prior_ascendido is None else args.prior_ascendido
        grande_eff = PRIOR_GRANDE_DEFAULT if args.prior_grande is None else args.prior_grande
        disc_eff = (
            DESCUENTO_INTER_TEMPORADA_DEFAULT
            if args.descuento_inter_temporada is None
            else args.descuento_inter_temporada
        )
        partidos_copas: list[tuple[datetime, str]] = []
        if args.con_copas and args.csv is None:
            partidos_copas = ESPNChileConnector(cache_dir=args.cache_dir).fetch_cup_match_dates(
                args.seasons
            )
            print(f"Partidos de copas internacionales/Copa Chile cargados: {len(partidos_copas)}")

        ablacion_xg = ejecutar_ablacion_xg(
            partidos,
            pesos_xg=args.pesos_xg,
            usar_xg_proxy_tiros=True,
            usar_factores_locales=True,
            usar_altitud_bilateral=True,
            usar_estadio_alternativo=True,
            usar_descanso=True,
            usar_incentivos_cierre=True,
            min_partidos_entrenamiento=args.min_train,
            reentrenar_cada_dias=args.retrain_days,
            xi=xi_eff,
            l2_reg=l2_eff,
            l2_reg_locales=args.l2_locales,
            prior_ascendido=prom_eff,
            prior_grande=grande_eff,
            l2_adaptativo=True,
            descuento_inter_temporada=disc_eff,
            partidos_copas=partidos_copas,
        )
        print(formatear_reporte_walk_forward(list(ablacion_xg.values())))
        mejor = min(ablacion_xg.values(), key=lambda r: r.metricas_modelo.log_loss)
        print(f"\nDesglose por temporada (mejor modelo xG: {mejor.nombre}):")
        for season, met in mejor.metricas_por_temporada.items():
            print(
                f"  {season}: N={met.n_partidos:3d} | Log-Loss={met.log_loss:.4f} | "
                f"Brier={met.brier_score:.4f} | RPS={met.rps:.4f} | Acc={met.accuracy:.3f}"
            )
        if args.calibrar_temperatura and len(mejor.predicciones) > 240:
            from evaluacion.calibracion import calibrar_temperatura_walk_forward

            probs_wf = [p.probs_modelo for p in mejor.predicciones]
            outs_wf = [int(p.outcome) for p in mejor.predicciones]
            met_antes, met_desp, temps = calibrar_temperatura_walk_forward(
                probs_wf,
                outs_wf,
                min_entrenamiento=240,
                paso_recalibracion=30,
            )
            t_media = sum(temps) / len(temps)
            print(
                f"\nCalibración por temperatura walk-forward OOS (N={met_antes.n_partidos}):\n"
                f"  Sin escalar : LL={met_antes.log_loss:.4f} | "
                f"Brier={met_antes.brier_score:.4f} | "
                f"RPS={met_antes.rps:.4f} | ECE={met_antes.ece:.4f}\n"
                f"  Con T       : LL={met_desp.log_loss:.4f} | "
                f"Brier={met_desp.brier_score:.4f} | "
                f"RPS={met_desp.rps:.4f} | ECE={met_desp.ece:.4f} "
                f"(T_media={t_media:.3f}, T_ult={temps[-1]:.3f})"
            )
        return

    xi_base = XI_DEFAULT if args.xi is None else args.xi
    l2_base = L2_REG_DEFAULT if args.l2 is None else args.l2
    ablacion = ejecutar_ablacion_baseline(
        partidos,
        min_partidos_entrenamiento=args.min_train,
        reentrenar_cada_dias=args.retrain_days,
        xi=xi_base,
        l2_reg=l2_base,
    )
    resultados = list(ablacion.values())
    print(formatear_reporte_walk_forward(resultados))
    print("\nDesglose por temporada (dixon_coles_base):")
    for season, met in ablacion["dixon_coles_base"].metricas_por_temporada.items():
        print(
            f"  {season}: N={met.n_partidos:3d} | Log-Loss={met.log_loss:.4f} | "
            f"Brier={met.brier_score:.4f} | RPS={met.rps:.4f} | Acc={met.accuracy:.3f}"
        )


if __name__ == "__main__":
    _cli()
