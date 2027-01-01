"""Pruebas unitarias e integración para el Radar Pre-Fecha (`reportes.radar`)."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from features.runner import RegistroPrediccionShadow, anexar_prediccion_shadow
from features.schemas import HorizonteSnapshot
from noticias.schemas import CategoriaEvento, NewsEvent
from reportes.radar import (
    calcular_asimetria_mediatica,
    construir_boletin_radar,
    main,
    renderizar_radar_html,
    renderizar_radar_markdown,
)


def _prediccion_ejemplo(
    *,
    match_id: str,
    horizonte: HorizonteSnapshot,
    cutoff_ts: datetime,
    kickoff_ts: datetime,
    probs_adj: tuple[float, float, float],
    planilla_h: bool = False,
) -> RegistroPrediccionShadow:
    return RegistroPrediccionShadow(
        match_id=match_id,
        event_id="9001",
        season=2027,
        home_team="Colo-Colo",
        away_team="Cobresal",
        estadio="Estadio Monumental",
        horizonte=horizonte,
        cutoff_ts=cutoff_ts,
        kickoff_ts=kickoff_ts,
        lambda_h_base=1.65,
        lambda_a_base=1.00,
        rho=-0.04,
        lambda_h_adj=1.50 if horizonte == HorizonteSnapshot.T_24H else 1.40,
        lambda_a_adj=1.05,
        probs_base_1x2=(0.54, 0.25, 0.21),
        probs_adj_1x2=probs_adj,
        marcador_probable_base=(1, 0),
        marcador_probable_adj=(1, 1),
        delta_xi_h_of=-0.10 if planilla_h else -0.04,
        s_news_h=-0.35,
        s_news_a=0.0,
        planilla_home_confirmada=planilla_h,
        planilla_away_confirmada=planilla_h,
        cuotas_1x2=(1.85, 3.50, 4.20),
        n_partidos_entrenamiento=960,
    )


class TestAsimetriaMediatica:
    """Valida métricas y diagnóstico de sesgo de cobertura 3 grandes vs. resto."""

    def test_vacio_sin_errores(self) -> None:
        diag = calcular_asimetria_mediatica([])
        assert diag.total_eventos == 0
        assert diag.pct_grandes == 0.0
        assert "Sin eventos" in diag.alerta_sesgo

    def test_detecta_asimetria_confirmaciones_grandes_vs_resto(self) -> None:
        ahora = datetime(2027, 2, 10, 12, 0, tzinfo=UTC)
        eventos = [
            NewsEvent(
                categoria=CategoriaEvento.CONFLICTO_INSTITUCIONAL,
                equipo="Colo Colo",
                jugador=None,
                p_ausencia=0.0,
                fuentes=["RedGol", "La Tercera El Deportivo"],
                timestamp_utc=ahora - timedelta(hours=5),
                resumen="Conflicto dirigencial en el Monumental.",
            ),
            NewsEvent(
                categoria=CategoriaEvento.CAMBIO_DT,
                equipo="Cobresal",
                jugador=None,
                p_ausencia=0.0,
                fuentes=["RedGol"],
                timestamp_utc=ahora - timedelta(hours=4),
                resumen="Rumor de cambio de técnico en Cobresal.",
            ),
            NewsEvent(
                categoria=CategoriaEvento.CAMBIO_DT,
                equipo="Audax Italiano",
                jugador=None,
                p_ausencia=0.0,
                fuentes=["En Cancha"],
                timestamp_utc=ahora - timedelta(hours=3),
                resumen="Posible ajuste en cuerpo técnico de Audax.",
            ),
        ]

        diag = calcular_asimetria_mediatica(eventos)
        assert diag.total_eventos == 3
        assert diag.eventos_confirmados == 1
        assert diag.eventos_rumores == 2
        assert diag.eventos_grandes == 1
        assert diag.eventos_resto == 2
        assert diag.confirmados_grandes == 1
        assert diag.confirmados_resto == 0
        assert "100% de los eventos confirmados" in diag.alerta_sesgo


class TestConstruccionYRenderRadar:
    """Valida cruce anti-leakage, separación c_e=1/c_e=0 y render Markdown/HTML."""

    def test_boletin_combina_t24h_t45m_separa_rumores_y_filtra_leakage(self) -> None:
        ahora = datetime(2027, 3, 14, 19, 20, tzinfo=UTC)
        kickoff = ahora + timedelta(minutes=40)

        pred_24h = _prediccion_ejemplo(
            match_id="ESPN-CHI1-2027-9001",
            horizonte=HorizonteSnapshot.T_24H,
            cutoff_ts=ahora - timedelta(hours=23),
            kickoff_ts=kickoff,
            probs_adj=(0.49, 0.27, 0.24),
            planilla_h=False,
        )
        pred_45m = _prediccion_ejemplo(
            match_id="ESPN-CHI1-2027-9001",
            horizonte=HorizonteSnapshot.T_45M,
            cutoff_ts=ahora - timedelta(minutes=5),
            kickoff_ts=kickoff,
            probs_adj=(0.45, 0.28, 0.27),
            planilla_h=True,
        )
        pred_futura_leak = _prediccion_ejemplo(
            match_id="ESPN-CHI1-2027-9999",
            horizonte=HorizonteSnapshot.T_24H,
            cutoff_ts=ahora + timedelta(hours=1),
            kickoff_ts=kickoff + timedelta(days=1),
            probs_adj=(0.50, 0.25, 0.25),
        )

        eventos = [
            NewsEvent(
                categoria=CategoriaEvento.BAJA_FISICA,
                equipo="Colo Colo",
                jugador="Arturo Vidal",
                p_ausencia=1.0,
                fuentes=["Emol Deportes", "AlAireLibre"],
                timestamp_utc=ahora - timedelta(hours=10),
                resumen="Arturo Vidal descartado por desgarro <script>alert(1)</script>.",
            ),
            NewsEvent(
                categoria=CategoriaEvento.DUDA_FISICA,
                equipo="Cobresal",
                jugador="Diego Coelho",
                p_ausencia=0.5,
                fuentes=["RedGol"],
                timestamp_utc=ahora - timedelta(hours=6),
                resumen="Coelho evaluado por molestia muscular.",
            ),
            NewsEvent(
                categoria=CategoriaEvento.CAMBIO_DT,
                equipo="Ñublense",
                jugador=None,
                p_ausencia=0.0,
                fuentes=["La Tercera El Deportivo", "En Cancha"],
                timestamp_utc=ahora - timedelta(hours=12),
                resumen="Ñublense oficializó nuevo entrenador.",
            ),
            # Evento futuro (leakage) y evento muy antiguo: ambos deben excluirse
            NewsEvent(
                categoria=CategoriaEvento.SUSPENSION,
                equipo="Colo-Colo",
                jugador="Esteban Pavez",
                p_ausencia=1.0,
                fuentes=["RedGol", "Emol Deportes"],
                timestamp_utc=ahora + timedelta(minutes=15),
                resumen="Evento posterior al cutoff.",
            ),
            NewsEvent(
                categoria=CategoriaEvento.CAMBIO_DT,
                equipo="Everton",
                jugador=None,
                p_ausencia=0.0,
                fuentes=["RedGol", "En Cancha"],
                timestamp_utc=ahora - timedelta(days=15),
                resumen="Evento fuera de la ventana de 7 días.",
            ),
        ]

        boletin = construir_boletin_radar(
            eventos=eventos,
            predicciones=[pred_24h, pred_45m, pred_futura_leak],
            ahora_utc=ahora,
            ventana_eventos_horas=168.0,
            ventana_partidos_horas=168.0,
        )

        # Solo 1 partido (pred_futura_leak excluida) y activa es T-45m con T-24h preservado
        assert len(boletin.partidos) == 1
        tarjeta = boletin.partidos[0]
        assert tarjeta.prediccion_activa.horizonte == HorizonteSnapshot.T_45M
        assert tarjeta.prediccion_t24h is not None
        assert tarjeta.prediccion_t45m is not None
        assert len(tarjeta.resumen_home.confirmados) == 1
        assert len(tarjeta.resumen_home.rumores) == 0
        assert len(tarjeta.resumen_away.confirmados) == 0
        assert len(tarjeta.resumen_away.rumores) == 1

        # Ñublense queda en otros_clubes; Everton (viejo) y Pavez (futuro) excluidos
        assert [c.equipo for c in boletin.otros_clubes] == ["Ñublense"]
        assert boletin.asimetria.total_eventos == 3
        assert boletin.asimetria.eventos_confirmados == 2
        assert boletin.asimetria.eventos_rumores == 1

        md = renderizar_radar_markdown(boletin)
        assert "Colo-Colo vs. Cobresal" in md
        assert "Base Dixon-Coles" in md
        assert "Ajustado `T-24h`" in md
        assert "Ajustado `T-45m`" in md
        assert "Mercado (devig potencia)" in md
        assert "Δ Modelo vs Mercado" in md
        assert "1.85/3.50/4.20" in md
        assert "Confirmados (`c_e = 1`" in md
        assert "Rumores / 1 fuente (`c_e = 0`" in md
        assert "Ñublense" in md
        assert "Esteban Pavez" not in md
        assert "Everton" not in md

        html_doc = renderizar_radar_html(boletin)
        assert "<!DOCTYPE html>" in html_doc
        assert "<script>alert(1)</script>" not in html_doc
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
        assert "Colo-Colo vs. Cobresal" in html_doc
        assert "Mercado (devig potencia)" in html_doc
        assert "Δ Modelo vs Mercado" in html_doc
        assert "1.85/3.50/4.20" in html_doc

    def test_cli_genera_md_html_y_archivo_fechado_sin_predicciones(self, tmp_path: Path) -> None:
        ahora = datetime(2027, 1, 5, 14, 0, tzinfo=UTC)
        events_path = tmp_path / "eventos.jsonl"
        ev = NewsEvent(
            categoria=CategoriaEvento.CONFLICTO_INSTITUCIONAL,
            equipo="Colo-Colo",
            jugador=None,
            p_ausencia=0.0,
            fuentes=["RedGol", "La Tercera El Deportivo"],
            timestamp_utc=ahora - timedelta(hours=2),
            resumen="Denuncia laboral confirmada en prensa.",
        )
        events_path.write_text(ev.model_dump_json() + "\n", encoding="utf-8")

        preds_path = tmp_path / "predicciones.jsonl"
        anexar_prediccion_shadow(
            preds_path,
            _prediccion_ejemplo(
                match_id="ESPN-CHI1-2027-9002",
                horizonte=HorizonteSnapshot.T_24H,
                cutoff_ts=ahora - timedelta(hours=1),
                kickoff_ts=ahora + timedelta(hours=20),
                probs_adj=(0.50, 0.26, 0.24),
            ),
        )

        out_md = tmp_path / "out" / "radar_latest.md"
        out_html = tmp_path / "out" / "radar_latest.html"
        archive_dir = tmp_path / "out"

        rc = main(
            [
                "--events-input",
                str(events_path),
                "--predictions-input",
                str(preds_path),
                "--output-md",
                str(out_md),
                "--output-html",
                str(out_html),
                "--archive-dir",
                str(archive_dir),
                "--now",
                ahora.isoformat(),
            ]
        )
        assert rc == 0
        assert out_md.is_file()
        assert out_html.is_file()
        assert (archive_dir / "radar_2027-01-05.md").is_file()
        assert "Denuncia laboral confirmada" in out_md.read_text(encoding="utf-8")

    def test_muestra_suspensiones_deterministas_espn_en_md_y_html(self) -> None:
        ahora = datetime(2027, 3, 14, 18, 0, tzinfo=UTC)
        kickoff = ahora + timedelta(hours=20)
        pred = RegistroPrediccionShadow(
            match_id="ESPN-CHI1-2027-9100",
            event_id="9100",
            season=2027,
            home_team="Cobresal",
            away_team="Audax Italiano",
            horizonte=HorizonteSnapshot.T_24H,
            cutoff_ts=ahora - timedelta(minutes=10),
            kickoff_ts=kickoff,
            lambda_h_base=1.50,
            lambda_a_base=1.10,
            rho=0.0,
            lambda_h_adj=1.42,
            lambda_a_adj=1.10,
            probs_base_1x2=(0.48, 0.26, 0.26),
            probs_adj_1x2=(0.45, 0.27, 0.28),
            marcador_probable_base=(1, 1),
            marcador_probable_adj=(1, 1),
            suspensiones_home=["José Tiznado (tarjeta roja fecha previa)"],
            suspensiones_away=["Cesar Pinares (acumulacion 5 amarillas)"],
        )
        boletin = construir_boletin_radar(
            eventos=[],
            predicciones=[pred],
            ahora_utc=ahora,
        )
        md = renderizar_radar_markdown(boletin)
        html_doc = renderizar_radar_html(boletin)
        assert "Suspensiones automáticas ESPN" in md
        assert "José Tiznado (tarjeta roja fecha previa)" in md
        assert "Cesar Pinares (acumulacion 5 amarillas)" in md
        assert "Disciplina ESPN" in html_doc
        assert "José Tiznado (tarjeta roja fecha previa)" in html_doc
