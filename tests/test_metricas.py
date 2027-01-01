"""Pruebas unitarias para métricas probabilísticas 1X2 y remoción de margen (devig)."""

import math

import pytest

from evaluacion.metricas import (
    MetodoDevig,
    Resultado1X2,
    brier_score_1x2,
    calcular_margen_cuotas,
    ece_1x2,
    log_loss_1x2,
    remover_vig_1x2,
    resultado_desde_goles,
    resumen_evaluacion_1x2,
    rps_1x2,
)


class TestMetricasProbabilisticas1X2:
    """Valida Log-Loss, Brier Score, RPS y validaciones de entrada."""

    def test_prediccion_perfecta_vs_uniforme(self) -> None:
        probs_perf = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        outcomes = [Resultado1X2.LOCAL, Resultado1X2.EMPATE, Resultado1X2.VISITA]

        assert math.isclose(log_loss_1x2(probs_perf, outcomes), 0.0, abs_tol=1e-12)
        assert math.isclose(brier_score_1x2(probs_perf, outcomes), 0.0, abs_tol=1e-12)
        assert math.isclose(rps_1x2(probs_perf, outcomes), 0.0, abs_tol=1e-12)
        assert math.isclose(ece_1x2(probs_perf, outcomes), 0.0, abs_tol=1e-12)

        unif = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        probs_unif = [unif, unif, unif]
        assert math.isclose(log_loss_1x2(probs_unif, outcomes), math.log(3.0), rel_tol=1e-12)
        # Brier para (1/3, 1/3, 1/3): (2/3)^2 + (1/3)^2 + (1/3)^2 = 6/9 = 2/3
        assert math.isclose(brier_score_1x2(probs_unif, outcomes), 2.0 / 3.0, rel_tol=1e-12)
        # Calibración perfecta sobre 3 resultados balanceados -> ECE = 0
        assert math.isclose(ece_1x2(probs_unif, outcomes), 0.0, abs_tol=1e-12)
        # Sobreconfianza extrema (predice 0.9 en clase equivocada) -> ECE alto
        assert ece_1x2([(0.9, 0.05, 0.05)], [Resultado1X2.VISITA]) > 0.5

    def test_peor_prediccion_posible_acotada_en_log_loss_y_exacta_en_brier_rps(self) -> None:
        # Predice 100% Local pero gana Visita
        probs = [(1.0, 0.0, 0.0)]
        outcomes = [Resultado1X2.VISITA]

        ll = log_loss_1x2(probs, outcomes, eps=1e-12)
        assert math.isfinite(ll)
        assert ll > 20.0
        # Brier máximo en multiclase: (1-0)^2 + (0-0)^2 + (0-1)^2 = 2.0
        assert math.isclose(brier_score_1x2(probs, outcomes), 2.0, abs_tol=1e-12)
        # RPS máximo: 0.5 * ((1-0)^2 + (1-0)^2) = 1.0
        assert math.isclose(rps_1x2(probs, outcomes), 1.0, abs_tol=1e-12)

    def test_rps_penaliza_mas_error_extremo_que_error_adyacente(self) -> None:
        # Resultado real: Local (0). Comparar predecir Empate vs predecir Visita.
        rps_empate = rps_1x2([(0.1, 0.8, 0.1)], [Resultado1X2.LOCAL])
        rps_visita = rps_1x2([(0.1, 0.1, 0.8)], [Resultado1X2.LOCAL])
        assert rps_empate < rps_visita

    def test_resumen_y_resultado_desde_goles(self) -> None:
        assert resultado_desde_goles(2, 1) == Resultado1X2.LOCAL
        assert resultado_desde_goles(1, 1) == Resultado1X2.EMPATE
        assert resultado_desde_goles(0, 3) == Resultado1X2.VISITA

        probs = [(0.6, 0.25, 0.15), (0.3, 0.4, 0.3), (0.2, 0.3, 0.5)]
        outcomes = [0, 1, 0]
        resumen = resumen_evaluacion_1x2(probs, outcomes)
        assert resumen.n_partidos == 3
        assert math.isclose(resumen.accuracy, 2.0 / 3.0, abs_tol=1e-12)
        assert math.isclose(resumen.log_loss, log_loss_1x2(probs, outcomes), abs_tol=1e-12)
        assert math.isclose(resumen.brier_score, brier_score_1x2(probs, outcomes), abs_tol=1e-12)
        assert math.isclose(resumen.rps, rps_1x2(probs, outcomes), abs_tol=1e-12)

    def test_validacion_entradas_invalidas(self) -> None:
        with pytest.raises(ValueError, match="al menos un partido"):
            log_loss_1x2([], [])

        with pytest.raises(ValueError, match="Longitudes incompatibles"):
            brier_score_1x2([(0.5, 0.3, 0.2)], [0, 1])

        with pytest.raises(ValueError, match="deben sumar 1.0"):
            log_loss_1x2([(0.5, 0.5, 0.5)], [0])

        with pytest.raises(ValueError, match="Outcome inválido"):
            log_loss_1x2([(0.5, 0.3, 0.2)], [3])

        with pytest.raises(ValueError, match="Outcome inválido"):
            log_loss_1x2([(0.5, 0.3, 0.2)], [True])


class TestRemoverVig1X2:
    """Valida cálculo de margen y métodos proporcional y potencia de devig."""

    @pytest.mark.parametrize("metodo", [MetodoDevig.PROPORCIONAL, MetodoDevig.POTENCIA])
    def test_probabilidades_devig_suman_uno_y_conservan_orden(self, metodo: MetodoDevig) -> None:
        cuotas = (1.65, 3.80, 5.50)
        margen = calcular_margen_cuotas(cuotas)
        assert margen > 0.0

        p_h, p_d, p_a = remover_vig_1x2(cuotas, metodo=metodo)
        assert math.isclose(p_h + p_d + p_a, 1.0, abs_tol=1e-12)
        assert p_h > p_d > p_a > 0.0

    def test_metodo_potencia_corrige_sesgo_favorite_longshot(self) -> None:
        # En mercados con favorito claro, el método de potencia asigna más probabilidad al
        # favorito y menos al longshot que el método proporcional simple.
        cuotas = (1.35, 4.80, 9.50)
        p_prop = remover_vig_1x2(cuotas, metodo=MetodoDevig.PROPORCIONAL)
        p_pow = remover_vig_1x2(cuotas, metodo=MetodoDevig.POTENCIA)

        assert p_pow[0] > p_prop[0]
        assert p_pow[2] < p_prop[2]

    def test_cuotas_sin_margen_se_mantienen_invariantes(self) -> None:
        # 1/2.0 + 1/4.0 + 1/4.0 = 1.0 exacto
        cuotas_justas = (2.0, 4.0, 4.0)
        assert math.isclose(calcular_margen_cuotas(cuotas_justas), 0.0, abs_tol=1e-12)
        for metodo in (MetodoDevig.PROPORCIONAL, MetodoDevig.POTENCIA):
            p = remover_vig_1x2(cuotas_justas, metodo=metodo)
            assert math.isclose(p[0], 0.5, abs_tol=1e-12)
            assert math.isclose(p[1], 0.25, abs_tol=1e-12)
            assert math.isclose(p[2], 0.25, abs_tol=1e-12)

    def test_cuotas_invalidas_son_rechazadas(self) -> None:
        with pytest.raises(ValueError, match="estrictamente > 1.0"):
            remover_vig_1x2((1.0, 3.0, 4.0))

        with pytest.raises(ValueError, match="estrictamente > 1.0"):
            calcular_margen_cuotas((-2.0, 3.0, 4.0))
