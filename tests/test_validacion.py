"""Pruebas unitarias para la validación cronológica walk-forward y ablación baseline."""

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from evaluacion.validacion import (
    ejecutar_ablacion_baseline,
    ejecutar_ablacion_xg,
    ejecutar_walk_forward,
    formatear_reporte_walk_forward,
    seleccionar_hiperparametros_walk_forward,
)
from ingesta.stats import EstimadorXGPorTiros, RegistroPartido
from modelo.ajuste import calcular_matriz_poisson


def _generar_dataset_walk_forward(
    *,
    seed: int = 2026,
    n_vueltas: int = 6,
    incluir_cuotas: bool = True,
) -> list[RegistroPartido]:
    """Genera un torneo sintético cronológico con cuotas de cierre realistas (margen ~5%)."""
    rng = np.random.default_rng(seed)
    equipos = [
        "Colo-Colo",
        "Universidad de Chile",
        "Cobresal",
        "Audax Italiano",
        "Everton",
        "Huachipato",
    ]
    ataques = {
        "Colo-Colo": 0.45,
        "Universidad de Chile": 0.25,
        "Cobresal": 0.05,
        "Audax Italiano": -0.05,
        "Everton": -0.25,
        "Huachipato": -0.45,
    }
    defensas = {
        "Colo-Colo": 0.35,
        "Universidad de Chile": 0.20,
        "Cobresal": 0.05,
        "Audax Italiano": -0.10,
        "Everton": -0.20,
        "Huachipato": -0.30,
    }

    partidos: list[RegistroPartido] = []
    fecha = datetime(2024, 2, 1, 20, 0, tzinfo=UTC)
    idx_partido = 0

    for vuelta in range(n_vueltas):
        season = 2024 if vuelta < n_vueltas // 2 else 2025
        for local in equipos:
            for visita in equipos:
                if local == visita:
                    continue
                idx_partido += 1
                lh = math.exp(0.15 + 0.30 + ataques[local] - defensas[visita])
                la = math.exp(0.15 + ataques[visita] - defensas[local])
                dist = calcular_matriz_poisson(lh, la, max_goals=9, rho=-0.08)

                flat = dist.matriz.ravel()
                elegido = int(rng.choice(len(flat), p=flat))
                g_h, g_a = divmod(elegido, dist.matriz.shape[1])

                cuotas: tuple[float, float, float] | None = None
                if incluir_cuotas:
                    # Cuotas con ~5% de margen sobre probabilidades verdaderas
                    margen = 1.05
                    cuotas = (
                        max(1.02, 1.0 / (dist.prob_local * margen)),
                        max(1.02, 1.0 / (dist.prob_empate * margen)),
                        max(1.02, 1.0 / (dist.prob_visita * margen)),
                    )

                partidos.append(
                    RegistroPartido(
                        match_id=f"SIM-{idx_partido:04d}",
                        season=season,
                        fecha_utc=fecha,
                        home_team=local,
                        away_team=visita,
                        home_goals=g_h,
                        away_goals=g_a,
                        cuotas_1x2=cuotas,
                    )
                )
                # Dos partidos por fecha para probar agrupación diaria anti-leakage
                if idx_partido % 2 == 0:
                    fecha += timedelta(days=3)

    return partidos


class TestWalkForward:
    """Valida orden cronológico, benchmark contra mercado/uniforme y ablación."""

    def test_walk_forward_supera_uniforme_y_compara_con_mercado_devig(self) -> None:
        partidos = _generar_dataset_walk_forward(seed=2026, n_vueltas=6, incluir_cuotas=True)
        # Pasar partidos desordenados para verificar que walk-forward ordena cronológicamente
        partidos_desordenados = list(reversed(partidos))

        res = ejecutar_walk_forward(
            partidos_desordenados,
            min_partidos_entrenamiento=60,
            reentrenar_cada_dias=14,
            xi=0.001,
            l2_reg=1e-2,
        )

        assert res.n_entrenamiento_inicial >= 60
        assert res.n_reentrenamientos >= 1
        assert res.metricas_modelo.n_partidos == len(res.predicciones)
        assert res.delta_log_loss_vs_uniforme < 0.0
        assert res.metricas_mercado_potencia is not None
        assert res.metricas_mercado_proporcional is not None
        assert res.delta_log_loss_vs_mercado is not None
        assert set(res.metricas_por_temporada.keys()) <= {2024, 2025}

        # Verificar orden cronológico estricto de las predicciones emitidas
        fechas = [p.fecha_utc for p in res.predicciones]
        assert fechas == sorted(fechas)

        tabla = formatear_reporte_walk_forward([res])
        assert "mercado_devig_potencia" in tabla
        assert "mercado_devig_proporcional" in tabla

    def test_ablacion_baseline_y_formateo_reporte(self) -> None:
        partidos = _generar_dataset_walk_forward(seed=77, n_vueltas=4, incluir_cuotas=False)
        ablacion = ejecutar_ablacion_baseline(
            partidos,
            min_partidos_entrenamiento=60,
            reentrenar_cada_dias=21,
        )

        assert set(ablacion.keys()) == {"dixon_coles_base", "dixon_coles_factores_cl"}
        r_base = ablacion["dixon_coles_base"]
        r_fact = ablacion["dixon_coles_factores_cl"]
        assert r_base.metricas_modelo.n_partidos == r_fact.metricas_modelo.n_partidos
        assert r_base.metricas_mercado_potencia is None
        assert r_base.delta_log_loss_vs_mercado is None

        tabla = formatear_reporte_walk_forward(list(ablacion.values()))
        assert "dixon_coles_base" in tabla
        assert "dixon_coles_factores_cl" in tabla
        assert "uniforme_1x2" in tabla

    def test_walk_forward_rechaza_muestra_insuficiente(self) -> None:
        partidos = _generar_dataset_walk_forward(seed=1, n_vueltas=1)
        with pytest.raises(ValueError, match="Se necesitan más de"):
            ejecutar_walk_forward(partidos, min_partidos_entrenamiento=len(partidos))

    def test_seleccion_hiperparametros_walk_forward_ordena_candidatos(self) -> None:
        partidos = _generar_dataset_walk_forward(seed=19, n_vueltas=4, incluir_cuotas=False)
        sel = seleccionar_hiperparametros_walk_forward(
            partidos,
            grilla_xi=(0.001, 0.003),
            grilla_l2=(0.5, 4.0),
            min_partidos_entrenamiento=60,
            reentrenar_cada_dias=21,
        )
        assert len(sel.candidatos) == 4
        assert sel.mejor_log_loss == sel.candidatos[0][2]
        assert sel.mejor_xi == sel.candidatos[0][0]
        assert sel.mejor_l2_reg == sel.candidatos[0][1]
        assert all(
            sel.candidatos[i][2] <= sel.candidatos[i + 1][2] for i in range(len(sel.candidatos) - 1)
        )

    def test_ablacion_xg_con_proxy_de_tiros_sin_leakage(self) -> None:
        base = _generar_dataset_walk_forward(seed=31, n_vueltas=4, incluir_cuotas=False)
        rng = np.random.default_rng(31)
        con_tiros = [
            RegistroPartido(
                match_id=p.match_id,
                season=p.season,
                fecha_utc=p.fecha_utc,
                home_team=p.home_team,
                away_team=p.away_team,
                home_goals=p.home_goals,
                away_goals=p.away_goals,
                home_shots=int(p.home_goals * 4 + rng.integers(3, 10)),
                away_shots=int(p.away_goals * 4 + rng.integers(3, 10)),
                home_shots_on_target=int(p.home_goals * 2 + rng.integers(1, 4)),
                away_shots_on_target=int(p.away_goals * 2 + rng.integers(1, 4)),
            )
            for p in base
        ]

        est = EstimadorXGPorTiros.fit(con_tiros[:80])
        assert est.peso_al_arco >= 0.0
        assert est.peso_fuera_arco >= 0.0
        assert est.n_observaciones == 160

        ablacion_xg = ejecutar_ablacion_xg(
            con_tiros,
            pesos_xg=(0.0, 0.5, 1.0),
            usar_xg_proxy_tiros=True,
            min_partidos_entrenamiento=60,
            reentrenar_cada_dias=21,
        )
        assert set(ablacion_xg.keys()) == {
            "dixon_coles_goles",
            "dixon_coles_xg_050",
            "dixon_coles_xg_100",
        }
        assert all(r.metricas_modelo.n_partidos > 0 for r in ablacion_xg.values())
