"""Pruebas unitarias para el ajuste log-lineal acotado, matriz Poisson y contratos Pydantic."""

import math
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from features.schemas import HorizonteSnapshot, MatchSnapshot
from modelo.ajuste import (
    acotar_rho_factible,
    ajustar_snapshot,
    ajustar_tasas,
    calcular_matriz_poisson,
    calcular_score_noticias,
)
from noticias.schemas import CategoriaEvento, NewsEvent


def _evento_confirmado(
    *,
    categoria: CategoriaEvento = CategoriaEvento.CONFLICTO_INSTITUCIONAL,
    equipo: str = "Colo-Colo",
    horas_antes: float = 2.0,
    cutoff: datetime | None = None,
    fuentes: list[str] | None = None,
    fuente_oficial: bool = False,
) -> NewsEvent:
    ref = cutoff or datetime(2026, 4, 10, 18, 0, tzinfo=UTC)
    return NewsEvent(
        categoria=categoria,
        equipo=equipo,
        jugador=None,
        p_ausencia=0.0,
        fuentes=fuentes or ["Emol Deportes", "AlAireLibre"],
        fuente_oficial=fuente_oficial,
        timestamp_utc=ref - timedelta(hours=horas_antes),
        resumen="Reporte confirmado previo al encuentro.",
    )


class TestTechoTanhNoticias:
    """Verifica que la señal de noticias nunca supere el techo ±τ."""

    @pytest.mark.parametrize("tau", [0.08, 0.12, 0.15])
    @pytest.mark.parametrize("n_eventos", [1, 10, 100, 500])
    def test_acumulacion_masiva_de_eventos_respeta_techo_tau(
        self,
        tau: float,
        n_eventos: int,
    ) -> None:
        cutoff = datetime(2026, 4, 10, 18, 0, tzinfo=UTC)
        eventos = [
            _evento_confirmado(
                categoria=CategoriaEvento.CONFLICTO_INSTITUCIONAL,
                horas_antes=0.1,
                cutoff=cutoff,
            )
            for _ in range(n_eventos)
        ]

        s_news = calcular_score_noticias(eventos, cutoff_ts=cutoff, gamma=0.01)
        assert s_news < 0.0

        res = ajustar_tasas(
            lambda_h_base=1.6,
            lambda_a_base=1.1,
            s_news_h=s_news,
            tau=tau,
            kappa=1.0,
        )

        assert abs(res.ajuste_news_h) <= tau
        assert res.ajuste_news_h >= -tau
        assert res.lambda_h_adj >= 1.6 * math.exp(-tau) - 1e-12
        assert res.lambda_h_adj <= 1.6 * math.exp(tau) + 1e-12

    @pytest.mark.parametrize("s_extremo", [-1e6, -100.0, 0.0, 100.0, 1e6])
    def test_scores_extremos_positivos_y_negativos_acotados(self, s_extremo: float) -> None:
        tau = 0.12
        res = ajustar_tasas(
            lambda_h_base=1.5,
            lambda_a_base=1.2,
            s_news_h=s_extremo,
            s_news_a=-s_extremo,
            tau=tau,
            kappa=0.5,
        )

        assert -tau <= res.ajuste_news_h <= tau
        assert -tau <= res.ajuste_news_a <= tau
        assert math.isclose(
            math.log(res.lambda_h_adj) - math.log(1.5),
            res.ajuste_news_h,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

    def test_filtro_anti_humo_y_proteccion_contra_leakage(self) -> None:
        cutoff = datetime(2026, 4, 10, 18, 0, tzinfo=UTC)

        # Rumor de 1 sola fuente no oficial (incluso duplicada con distinta capitalización)
        rumor = _evento_confirmado(
            fuentes=["RedGol", "redgol"],
            fuente_oficial=False,
            cutoff=cutoff,
        )
        assert rumor.num_fuentes_independientes == 1
        assert rumor.c_e == 0
        assert calcular_score_noticias([rumor], cutoff_ts=cutoff) == 0.0

        # Comunicado oficial con 1 fuente sí pasa el filtro c_e == 1
        oficial = _evento_confirmado(
            fuentes=["Conferencia oficial club"],
            fuente_oficial=True,
            cutoff=cutoff,
        )
        assert oficial.c_e == 1
        assert calcular_score_noticias([oficial], cutoff_ts=cutoff) < 0.0

        # Evento posterior al cutoff debe disparar error por data leakage
        evento_futuro = _evento_confirmado(horas_antes=-0.5, cutoff=cutoff)
        with pytest.raises(ValueError, match="data leakage"):
            calcular_score_noticias([evento_futuro], cutoff_ts=cutoff, strict_cutoff=True)

    def test_signo_delta_xi_ofensivo_y_defensivo(self) -> None:
        # Baja ofensiva local (delta_xi_h_of < 0) reduce λ_H
        res_baja_of = ajustar_tasas(1.5, 1.1, delta_xi_h_of=-0.2)
        assert res_baja_of.lambda_h_adj < 1.5

        # Baja defensiva visitante (delta_xi_a_def < 0) aumenta λ_H (-δ_XI,A^def)
        res_baja_def_visita = ajustar_tasas(1.5, 1.1, delta_xi_a_def=-0.2)
        assert res_baja_def_visita.lambda_h_adj > 1.5

    def test_cambio_dt_pretemporada_no_penaliza_pero_crisis_si(self) -> None:
        cutoff = datetime(2027, 1, 15, 18, 0, tzinfo=UTC)
        ev_pretemp = NewsEvent(
            categoria=CategoriaEvento.CAMBIO_DT,
            equipo="Audax Italiano",
            p_ausencia=0.0,
            fuentes=["RedGol", "Emol Deportes"],
            fuente_oficial=True,
            timestamp_utc=cutoff - timedelta(hours=4),
            resumen="Audax Italiano oficializó a su nuevo entrenador para la temporada 2027.",
        )
        ev_crisis = NewsEvent(
            categoria=CategoriaEvento.CAMBIO_DT,
            equipo="Audax Italiano",
            p_ausencia=0.0,
            fuentes=["RedGol", "Emol Deportes"],
            fuente_oficial=True,
            timestamp_utc=cutoff - timedelta(hours=4),
            resumen="Audax Italiano despidió al DT y asume un interino de emergencia.",
        )
        assert calcular_score_noticias([ev_pretemp], cutoff_ts=cutoff) == 0.0
        assert calcular_score_noticias([ev_crisis], cutoff_ts=cutoff) < 0.0


class TestMatrizPoisson:
    """Verifica normalización 1X2 == 1.0, simetría y marcador más probable."""

    @pytest.mark.parametrize(
        ("lambda_h", "lambda_a", "max_goals", "rho"),
        [
            (1.45, 1.10, 10, 0.0),
            (2.80, 0.65, 10, 0.0),
            (0.45, 0.40, 8, 0.0),
            (3.50, 2.90, 12, 0.0),
            (1.30, 1.05, 10, -0.05),
            (1.30, 1.05, 10, 0.04),
        ],
    )
    def test_probabilidades_1x2_suman_uno(
        self,
        lambda_h: float,
        lambda_a: float,
        max_goals: int,
        rho: float,
    ) -> None:
        res = calcular_matriz_poisson(lambda_h, lambda_a, max_goals=max_goals, rho=rho)

        assert res.matriz.shape == (max_goals + 1, max_goals + 1)
        assert math.isclose(float(res.matriz.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(
            res.prob_local + res.prob_empate + res.prob_visita,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        assert all(0.0 <= p <= 1.0 for p in res.probs_1x2)
        assert 0.0 < res.prob_marcador_mas_probable <= 1.0

    def test_orientacion_simetria_y_marcador_mas_probable(self) -> None:
        # Simetría exacta cuando λ_H == λ_A
        simetrico = calcular_matriz_poisson(1.35, 1.35)
        assert math.isclose(simetrico.prob_local, simetrico.prob_visita, abs_tol=1e-12)
        assert simetrico.marcador_mas_probable == (1, 1)

        # Superioridad clara del local: P(Local) > P(Visita) y moda Poisson (1.8, 0.7) -> (1, 0)
        favorito_local = calcular_matriz_poisson(1.8, 0.7)
        assert favorito_local.prob_local > favorito_local.prob_visita
        assert favorito_local.marcador_mas_probable == (1, 0)

    def test_acotar_rho_factible_garantiza_factores_positivos(self) -> None:
        # Caso extremo positivo: lambda_h * lambda_a * rho > 1 sin acotar
        rho_pos = acotar_rho_factible(3.0, 2.0, 0.35)
        assert rho_pos < 1.0 / 6.0
        res_pos = calcular_matriz_poisson(3.0, 2.0, rho=rho_pos)
        assert math.isclose(sum(res_pos.probs_1x2), 1.0, abs_tol=1e-12)

        # Caso extremo negativo: 1 + lambda_h * rho < 0 sin acotar
        rho_neg = acotar_rho_factible(4.0, 1.2, -0.35)
        assert rho_neg > -1.0 / 4.0
        res_neg = calcular_matriz_poisson(4.0, 1.2, rho=rho_neg)
        assert math.isclose(sum(res_neg.probs_1x2), 1.0, abs_tol=1e-12)

        # rho == 0 permanece exacto
        assert acotar_rho_factible(2.5, 1.5, 0.0) == 0.0


class TestContratosPydantic:
    """Valida reglas estrictas de `NewsEvent` y `MatchSnapshot`."""

    def test_news_event_valida_categoria_probabilidad_y_utc(self) -> None:
        ts_cl = datetime(2026, 4, 10, 14, 0, tzinfo=timezone(timedelta(hours=-4)))
        evento = NewsEvent(
            categoria=CategoriaEvento.BAJA_FISICA,
            equipo="Universidad de Chile",
            jugador="Jugador Ejemplo",
            p_ausencia=0.85,
            fuentes=["En Cancha", "Emol Deportes"],
            timestamp_utc=ts_cl,
            resumen="Desgarro muscular confirmado en entrenamiento.",
        )
        assert evento.timestamp_utc.tzinfo == UTC
        assert evento.timestamp_utc.hour == 18
        assert evento.es_confirmado is True

        # Timestamp naive rechazado
        with pytest.raises(ValidationError):
            NewsEvent(
                categoria=CategoriaEvento.SUSPENSION,
                equipo="Universidad Católica",
                p_ausencia=1.0,
                fuentes=["ANFP"],
                timestamp_utc=datetime(2026, 4, 10, 18, 0),
                resumen="Suspensión por acumulación de amarillas.",
            )

        # Probabilidad fuera de [0, 1] rechazada
        with pytest.raises(ValidationError):
            NewsEvent(
                categoria=CategoriaEvento.DUDA_FISICA,
                equipo="Universidad Católica",
                p_ausencia=1.2,
                fuentes=["RedGol"],
                timestamp_utc=ts_cl,
                resumen="Molestia física en duda.",
            )

        # Categoría fuera de taxonomía rechazada
        with pytest.raises(ValidationError):
            NewsEvent(
                categoria="rumor_fichaje",  # type: ignore[arg-type]
                equipo="Colo-Colo",
                p_ausencia=0.5,
                fuentes=["RedGol"],
                timestamp_utc=ts_cl,
                resumen="Categoría no permitida.",
            )

    def test_match_snapshot_inmutable_y_compatible_con_ajuste(self) -> None:
        cutoff = datetime(2026, 4, 10, 17, 15, tzinfo=UTC)
        kickoff = datetime(2026, 4, 10, 18, 0, tzinfo=UTC)
        snap = MatchSnapshot(
            match_id="CL-2026-F08-CC-UCH",
            horizonte=HorizonteSnapshot.T_45M,
            cutoff_ts=cutoff,
            kickoff_ts=kickoff,
            lambda_h_base=1.55,
            lambda_a_base=1.15,
            delta_xi_h_of=-0.10,
            delta_xi_a_def=-0.05,
            s_news_h=-0.50,
            s_news_a=0.0,
        )

        # Inmutabilidad
        with pytest.raises(ValidationError):
            snap.s_news_h = 0.0  # type: ignore[misc]

        # cutoff_ts posterior o igual a kickoff_ts rechazado
        with pytest.raises(ValidationError):
            MatchSnapshot(
                match_id="CL-2026-F08-CC-UCH",
                horizonte=HorizonteSnapshot.T_24H,
                cutoff_ts=kickoff,
                kickoff_ts=kickoff,
                lambda_h_base=1.5,
                lambda_a_base=1.1,
            )

        tasas = ajustar_snapshot(snap)
        poisson = calcular_matriz_poisson(tasas.lambda_h_adj, tasas.lambda_a_adj)
        assert math.isclose(sum(poisson.probs_1x2), 1.0, abs_tol=1e-12)
