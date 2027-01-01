"""Generador del Boletín Pre-Fecha (Producto 1: Radar de Inteligencia Deportiva).

Consolida las señales estructuradas de Vía B (`eventos_deduplicados.jsonl`) junto a las
predicciones congeladas de Vía A/C (`predicciones_shadow.jsonl`) en reportes legibles en
Markdown y HTML sin *data leakage*:

    - Eventos confirmados (`c_e = 1`) y rumores no confirmados (`c_e = 0`, marcados aparte)
      agrupados por club y categoría.
    - Comparativa de probabilidades 1X2 base (`Dixon-Coles`) vs. ajustadas (`T-24h` / `T-45m`)
      y marcador más probable por partido.
    - Diagnóstico cuantitativo de asimetría mediática (3 grandes vs. resto de la liga).
    - Sección de actualidad de clubes fuera de ventana de partido (útil en pretemporada o
      entre fechas).

Uso:
    uv run python -m reportes.radar --stdout
    uv run python -m reportes.radar --output-md data/reports/radar_latest.md \
        --output-html data/reports/radar_latest.html
"""

import argparse
import html
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from evaluacion.metricas import MetodoDevig, calcular_margen_cuotas, remover_vig_1x2
from features.runner import (
    DEFAULT_EVENTS_PATH,
    DEFAULT_PREDICTIONS_PATH,
    RegistroPrediccionShadow,
    cargar_eventos_jsonl,
    cargar_predicciones_shadow,
)
from features.schemas import HorizonteSnapshot
from ingesta.catalogo import buscar_equipo
from noticias.schemas import CategoriaEvento, NewsEvent

VENTANA_EVENTOS_HORAS_DEFAULT: float = 168.0  # 7 días previos al boletín
VENTANA_PARTIDOS_HORAS_DEFAULT: float = 168.0  # Próximos 7 días de programación
PROPORCION_BASE_GRANDES: float = 3.0 / 16.0  # 3 grandes sobre 16 clubes de Primera División

DEFAULT_OUTPUT_MD = Path("data/reports/radar_latest.md")
DEFAULT_OUTPUT_HTML = Path("data/reports/radar_latest.html")

ETIQUETAS_CATEGORIA: dict[CategoriaEvento, str] = {
    CategoriaEvento.BAJA_FISICA: "Baja física",
    CategoriaEvento.DUDA_FISICA: "Duda física",
    CategoriaEvento.SUSPENSION: "Suspensión",
    CategoriaEvento.ROTACION_COPA: "Rotación por copa",
    CategoriaEvento.CAMBIO_DT: "Cambio de DT",
    CategoriaEvento.CONFLICTO_INSTITUCIONAL: "Conflicto institucional",
}

_ORDEN_CATEGORIAS: tuple[CategoriaEvento, ...] = (
    CategoriaEvento.BAJA_FISICA,
    CategoriaEvento.SUSPENSION,
    CategoriaEvento.DUDA_FISICA,
    CategoriaEvento.ROTACION_COPA,
    CategoriaEvento.CAMBIO_DT,
    CategoriaEvento.CONFLICTO_INSTITUCIONAL,
)


@dataclass(frozen=True, slots=True)
class ConteoClubMediatico:
    """Resumen de cobertura mediática acumulada para un club."""

    equipo: str
    es_grande: bool
    total_eventos: int
    confirmados: int
    rumores: int


@dataclass(frozen=True, slots=True)
class ConteoCategoriaRadar:
    """Resumen de eventos por categoría de la taxonomía discreta."""

    categoria: CategoriaEvento
    total_eventos: int
    confirmados: int
    rumores: int


@dataclass(frozen=True, slots=True)
class DiagnosticoAsimetriaMediatica:
    """Diagnóstico de concentración de prensa entre los 3 grandes y el resto de la liga."""

    total_eventos: int
    eventos_confirmados: int
    eventos_rumores: int
    eventos_grandes: int
    eventos_resto: int
    confirmados_grandes: int
    confirmados_resto: int
    pct_grandes: float
    pct_confirmados_grandes: float
    clubes_grandes_con_cobertura: tuple[str, ...]
    clubes_resto_con_cobertura: tuple[str, ...]
    conteo_por_club: tuple[ConteoClubMediatico, ...]
    conteo_por_categoria: tuple[ConteoCategoriaRadar, ...]
    alerta_sesgo: str


@dataclass(frozen=True, slots=True)
class ResumenEquipoRadar:
    """Eventos confirmados (`c_e = 1`) y rumores (`c_e = 0`) agrupados para un club."""

    equipo: str
    es_grande: bool
    confirmados: tuple[NewsEvent, ...]
    rumores: tuple[NewsEvent, ...]

    def confirmados_por_categoria(self) -> list[tuple[CategoriaEvento, tuple[NewsEvent, ...]]]:
        """Agrupa eventos confirmados respetando el orden operativo de categorías."""
        return _agrupar_por_categoria(self.confirmados)

    def rumores_por_categoria(self) -> list[tuple[CategoriaEvento, tuple[NewsEvent, ...]]]:
        """Agrupa rumores (`c_e = 0`) respetando el orden operativo de categorías."""
        return _agrupar_por_categoria(self.rumores)


@dataclass(frozen=True, slots=True)
class TarjetaPartidoRadar:
    """Resumen accionable de un partido con snapshots congelados y noticias por club."""

    match_id: str
    kickoff_ts: datetime
    home_team: str
    away_team: str
    estadio: str | None
    prediccion_activa: RegistroPrediccionShadow
    prediccion_t24h: RegistroPrediccionShadow | None
    prediccion_t45m: RegistroPrediccionShadow | None
    resumen_home: ResumenEquipoRadar
    resumen_away: ResumenEquipoRadar


@dataclass(frozen=True, slots=True)
class BoletinRadar:
    """Boletín completo del Radar de Inteligencia Deportiva pre-fecha."""

    generado_utc: datetime
    ventana_eventos_horas: float | None
    ventana_partidos_horas: float | None
    partidos: tuple[TarjetaPartidoRadar, ...]
    otros_clubes: tuple[ResumenEquipoRadar, ...]
    asimetria: DiagnosticoAsimetriaMediatica


def _canonicalizar_equipo(nombre: str) -> str:
    club = buscar_equipo(nombre)
    return club.nombre_oficial if club is not None else nombre.strip()


def _es_club_grande(nombre: str) -> bool:
    club = buscar_equipo(nombre)
    return bool(club.es_grande) if club is not None else False


def _agrupar_por_categoria(
    eventos: Sequence[NewsEvent],
) -> list[tuple[CategoriaEvento, tuple[NewsEvent, ...]]]:
    por_cat: dict[CategoriaEvento, list[NewsEvent]] = defaultdict(list)
    for ev in eventos:
        por_cat[ev.categoria].append(ev)

    ordenados: list[tuple[CategoriaEvento, tuple[NewsEvent, ...]]] = []
    for cat in _ORDEN_CATEGORIAS:
        if cat in por_cat:
            lista = sorted(por_cat[cat], key=lambda e: e.timestamp_utc, reverse=True)
            ordenados.append((cat, tuple(lista)))
    return ordenados


def _construir_resumen_equipo(
    equipo: str,
    eventos_equipo: Sequence[NewsEvent],
) -> ResumenEquipoRadar:
    equipo_canon = _canonicalizar_equipo(equipo)
    ordenados = sorted(eventos_equipo, key=lambda e: e.timestamp_utc, reverse=True)
    confirmados = tuple(e for e in ordenados if e.es_confirmado)
    rumores = tuple(e for e in ordenados if not e.es_confirmado)
    return ResumenEquipoRadar(
        equipo=equipo_canon,
        es_grande=_es_club_grande(equipo_canon),
        confirmados=confirmados,
        rumores=rumores,
    )


def calcular_asimetria_mediatica(
    eventos: Sequence[NewsEvent],
) -> DiagnosticoAsimetriaMediatica:
    """Cuantifica la asimetría mediática entre los 3 clubes grandes y el resto de la liga."""
    total = len(eventos)
    if total == 0:
        return DiagnosticoAsimetriaMediatica(
            total_eventos=0,
            eventos_confirmados=0,
            eventos_rumores=0,
            eventos_grandes=0,
            eventos_resto=0,
            confirmados_grandes=0,
            confirmados_resto=0,
            pct_grandes=0.0,
            pct_confirmados_grandes=0.0,
            clubes_grandes_con_cobertura=(),
            clubes_resto_con_cobertura=(),
            conteo_por_club=(),
            conteo_por_categoria=(),
            alerta_sesgo="Sin eventos en la ventana analizada para medir asimetría mediática.",
        )

    por_club: dict[str, list[NewsEvent]] = defaultdict(list)
    por_cat: dict[CategoriaEvento, list[NewsEvent]] = defaultdict(list)
    for ev in eventos:
        por_club[_canonicalizar_equipo(ev.equipo)].append(ev)
        por_cat[ev.categoria].append(ev)

    eventos_grandes = 0
    eventos_resto = 0
    confirmados_grandes = 0
    confirmados_resto = 0
    grandes_vistos: list[str] = []
    resto_vistos: list[str] = []
    conteos_club: list[ConteoClubMediatico] = []

    for equipo, evs in por_club.items():
        grande = _es_club_grande(equipo)
        n_tot = len(evs)
        n_conf = sum(1 for e in evs if e.es_confirmado)
        n_rum = n_tot - n_conf
        if grande:
            eventos_grandes += n_tot
            confirmados_grandes += n_conf
            grandes_vistos.append(equipo)
        else:
            eventos_resto += n_tot
            confirmados_resto += n_conf
            resto_vistos.append(equipo)
        conteos_club.append(
            ConteoClubMediatico(
                equipo=equipo,
                es_grande=grande,
                total_eventos=n_tot,
                confirmados=n_conf,
                rumores=n_rum,
            )
        )

    conteos_club.sort(
        key=lambda c: (-c.confirmados, -c.total_eventos, not c.es_grande, c.equipo),
    )

    conteos_cat: list[ConteoCategoriaRadar] = []
    for cat in _ORDEN_CATEGORIAS:
        evs_cat = por_cat.get(cat, [])
        if not evs_cat:
            continue
        n_conf_cat = sum(1 for e in evs_cat if e.es_confirmado)
        conteos_cat.append(
            ConteoCategoriaRadar(
                categoria=cat,
                total_eventos=len(evs_cat),
                confirmados=n_conf_cat,
                rumores=len(evs_cat) - n_conf_cat,
            )
        )

    total_conf = confirmados_grandes + confirmados_resto
    pct_grandes = eventos_grandes / total
    pct_conf_grandes = (confirmados_grandes / total_conf) if total_conf > 0 else 0.0

    if total_conf > 0 and confirmados_resto == 0 and confirmados_grandes > 0:
        alerta = (
            "Alta asimetría en confirmaciones: el 100% de los eventos confirmados (c_e = 1) "
            "pertenece a los 3 grandes; los clubes del resto solo tienen reportes de 1 fuente."
        )
    elif pct_grandes >= 0.50:
        alerta = (
            f"Concentración mediática alta: los 3 grandes concentran {pct_grandes:.0%} de los "
            f"eventos (vs. {PROPORCION_BASE_GRANDES:.1%} de los equipos de la liga)."
        )
    elif pct_grandes >= 0.30:
        alerta = (
            f"Concentración mediática moderada: los 3 grandes concentran {pct_grandes:.0%} de los "
            f"eventos (referencia uniforme: {PROPORCION_BASE_GRANDES:.1%})."
        )
    else:
        alerta = (
            f"Cobertura balanceada en la ventana actual: los 3 grandes representan "
            f"{pct_grandes:.0%} de los eventos ({eventos_grandes}/{total})."
        )

    return DiagnosticoAsimetriaMediatica(
        total_eventos=total,
        eventos_confirmados=total_conf,
        eventos_rumores=total - total_conf,
        eventos_grandes=eventos_grandes,
        eventos_resto=eventos_resto,
        confirmados_grandes=confirmados_grandes,
        confirmados_resto=confirmados_resto,
        pct_grandes=pct_grandes,
        pct_confirmados_grandes=pct_conf_grandes,
        clubes_grandes_con_cobertura=tuple(sorted(grandes_vistos)),
        clubes_resto_con_cobertura=tuple(sorted(resto_vistos)),
        conteo_por_club=tuple(conteos_club),
        conteo_por_categoria=tuple(conteos_cat),
        alerta_sesgo=alerta,
    )


def construir_boletin_radar(
    *,
    eventos: Sequence[NewsEvent],
    predicciones: Sequence[RegistroPrediccionShadow] = (),
    ahora_utc: datetime | None = None,
    ventana_eventos_horas: float | None = VENTANA_EVENTOS_HORAS_DEFAULT,
    ventana_partidos_horas: float | None = VENTANA_PARTIDOS_HORAS_DEFAULT,
    incluir_partidos_pasados: bool = False,
) -> BoletinRadar:
    """Ensambla un `BoletinRadar` anti-*leakage* cruzando eventos y snapshots congelados."""
    ref_utc = (ahora_utc or datetime.now(UTC)).astimezone(UTC)

    if ventana_eventos_horas is not None and ventana_eventos_horas < 0.0:
        raise ValueError(f"ventana_eventos_horas debe ser >= 0; recibido {ventana_eventos_horas}.")
    if ventana_partidos_horas is not None and ventana_partidos_horas < 0.0:
        raise ValueError(
            f"ventana_partidos_horas debe ser >= 0; recibido {ventana_partidos_horas}."
        )

    # 1. Filtrar eventos con corte temporal estricto (anti-leakage) y ventana reciente
    limite_inferior_ev = (
        ref_utc - timedelta(hours=ventana_eventos_horas)
        if ventana_eventos_horas is not None
        else None
    )
    eventos_filtrados: list[NewsEvent] = []
    for ev in eventos:
        if ev.timestamp_utc > ref_utc:
            continue
        if limite_inferior_ev is not None and ev.timestamp_utc < limite_inferior_ev:
            continue
        eventos_filtrados.append(ev)

    eventos_por_equipo: dict[str, list[NewsEvent]] = defaultdict(list)
    for ev in eventos_filtrados:
        eventos_por_equipo[_canonicalizar_equipo(ev.equipo)].append(ev)

    # 2. Agrupar predicciones congeladas por match_id respetando corte temporal
    limite_superior_fx = (
        ref_utc + timedelta(hours=ventana_partidos_horas)
        if ventana_partidos_horas is not None
        else None
    )
    preds_por_partido: dict[str, list[RegistroPrediccionShadow]] = defaultdict(list)
    for pred in predicciones:
        if pred.cutoff_ts > ref_utc:
            continue
        if not incluir_partidos_pasados and pred.kickoff_ts < ref_utc:
            continue
        if limite_superior_fx is not None and pred.kickoff_ts > limite_superior_fx:
            continue
        preds_por_partido[pred.match_id].append(pred)

    tarjetas: list[TarjetaPartidoRadar] = []
    equipos_en_partidos: set[str] = set()

    for match_id, lista_preds in preds_por_partido.items():
        lista_preds.sort(key=lambda p: p.cutoff_ts)
        pred_24h = next(
            (p for p in reversed(lista_preds) if p.horizonte == HorizonteSnapshot.T_24H),
            None,
        )
        pred_45m = next(
            (p for p in reversed(lista_preds) if p.horizonte == HorizonteSnapshot.T_45M),
            None,
        )
        activa = pred_45m or pred_24h or lista_preds[-1]
        home_canon = _canonicalizar_equipo(activa.home_team)
        away_canon = _canonicalizar_equipo(activa.away_team)
        equipos_en_partidos.add(home_canon)
        equipos_en_partidos.add(away_canon)

        tarjetas.append(
            TarjetaPartidoRadar(
                match_id=match_id,
                kickoff_ts=activa.kickoff_ts,
                home_team=home_canon,
                away_team=away_canon,
                estadio=activa.estadio,
                prediccion_activa=activa,
                prediccion_t24h=pred_24h,
                prediccion_t45m=pred_45m,
                resumen_home=_construir_resumen_equipo(
                    home_canon,
                    eventos_por_equipo.get(home_canon, ()),
                ),
                resumen_away=_construir_resumen_equipo(
                    away_canon,
                    eventos_por_equipo.get(away_canon, ()),
                ),
            )
        )

    tarjetas.sort(key=lambda t: (t.kickoff_ts, t.match_id))

    # 3. Clubes con actividad noticiosa fuera de los partidos en ventana
    otros_clubes: list[ResumenEquipoRadar] = []
    for equipo, evs in eventos_por_equipo.items():
        if equipo in equipos_en_partidos:
            continue
        otros_clubes.append(_construir_resumen_equipo(equipo, evs))

    otros_clubes.sort(
        key=lambda r: (-len(r.confirmados), -len(r.rumores), not r.es_grande, r.equipo),
    )

    asimetria = calcular_asimetria_mediatica(eventos_filtrados)

    return BoletinRadar(
        generado_utc=ref_utc,
        ventana_eventos_horas=ventana_eventos_horas,
        ventana_partidos_horas=ventana_partidos_horas,
        partidos=tuple(tarjetas),
        otros_clubes=tuple(otros_clubes),
        asimetria=asimetria,
    )


def _fmt_pct(prob: float) -> str:
    return f"{prob * 100.0:.1f}%"


def _fmt_delta_pp(prob_adj: float, prob_base: float) -> str:
    delta = (prob_adj - prob_base) * 100.0
    if abs(delta) < 0.05:
        return "0.0 pp"
    return f"{delta:+.1f} pp"


def _fmt_marcador(marcador: tuple[int, int]) -> str:
    return f"{marcador[0]}-{marcador[1]}"


def _calcular_mercado_devig(
    cuotas_1x2: tuple[float, float, float] | None,
) -> tuple[tuple[float, float, float], float] | None:
    """Retorna `(probs_devig_potencia, margen_vig)` o `None` si no hay cuotas válidas."""
    if cuotas_1x2 is None:
        return None
    try:
        probs = remover_vig_1x2(cuotas_1x2, metodo=MetodoDevig.POTENCIA)
        vig = calcular_margen_cuotas(cuotas_1x2)
    except ValueError:
        return None
    return probs, vig


def _fmt_evento_md(ev: NewsEvent) -> str:
    etiqueta_cat = ETIQUETAS_CATEGORIA.get(ev.categoria, ev.categoria.value)
    prefijo_jug = f"**{ev.jugador}** — " if ev.jugador else ""
    extra_p = f" (`p_aus={ev.p_ausencia:.2f}`)" if ev.p_ausencia > 0.0 else ""
    badge_oficial = " *(oficial)*" if ev.fuente_oficial else ""
    fuentes = ", ".join(ev.fuentes)
    ts = ev.timestamp_utc.strftime("%Y-%m-%d %H:%M UTC")
    return (
        f"- **[{etiqueta_cat}]** {prefijo_jug}{ev.resumen}{extra_p} "
        f"— *Fuentes: {fuentes}{badge_oficial}* (`{ts}`)"
    )


def _render_bloque_equipo_md(
    resumen: ResumenEquipoRadar, *, nivel_titulo: str = "####"
) -> list[str]:
    badge = " *(Grande)*" if resumen.es_grande else ""
    lineas = [f"{nivel_titulo} {resumen.equipo}{badge}"]
    if not resumen.confirmados and not resumen.rumores:
        lineas.append("- Sin novedades relevantes registradas en la ventana.")
        return lineas

    if resumen.confirmados:
        lineas.append(f"- **Confirmados (`c_e = 1` · {len(resumen.confirmados)}):**")
        for _cat, evs in resumen.confirmados_por_categoria():
            for ev in evs:
                lineas.append(f"  {_fmt_evento_md(ev)}")
    else:
        lineas.append("- **Confirmados (`c_e = 1`):** ninguno.")

    if resumen.rumores:
        lineas.append(
            f"- **Rumores / 1 fuente (`c_e = 0`, excluidos del modelo · {len(resumen.rumores)}):**"
        )
        for _cat, evs in resumen.rumores_por_categoria():
            for ev in evs:
                lineas.append(f"  {_fmt_evento_md(ev)}")

    return lineas


def renderizar_radar_markdown(boletin: BoletinRadar) -> str:
    """Renderiza el `BoletinRadar` en Markdown compatible con GitHub Issues y Step Summary."""
    fecha_str = boletin.generado_utc.strftime("%Y-%m-%d %H:%M UTC")
    ventana_txt = (
        f"últimas {boletin.ventana_eventos_horas:.0f}h"
        if boletin.ventana_eventos_horas is not None
        else "histórico completo <= corte"
    )
    asimetria = boletin.asimetria

    lineas: list[str] = [
        f"# 📡 Radar de Inteligencia Deportiva — Primera División Chile ({fecha_str})",
        "",
        f"> **Ventana de noticias:** {ventana_txt} · "
        f"**Partidos con snapshot:** {len(boletin.partidos)} · "
        f"**Confirmados (`c_e = 1`):** {asimetria.eventos_confirmados} · "
        f"**Rumores (`c_e = 0`):** {asimetria.eventos_rumores}",
        "",
    ]

    # 1. Partidos con snapshot congelado
    lineas.append("## ⚽ Partidos de la fecha (Base Dixon-Coles vs. Ajustado)")
    lineas.append("")
    if not boletin.partidos:
        lineas.append(
            "_No hay partidos con snapshots congelados (`T-24h` / `T-45m`) en la ventana actual. "
            "Los eventos de la liga se resumen en la sección de actualidad de clubes._"
        )
        lineas.append("")
    else:
        for tarjeta in boletin.partidos:
            pred = tarjeta.prediccion_activa
            kickoff_str = tarjeta.kickoff_ts.strftime("%Y-%m-%d %H:%M UTC")
            estadio_str = f" · {tarjeta.estadio}" if tarjeta.estadio else ""
            lineas.append(
                f"### {tarjeta.home_team} vs. {tarjeta.away_team} "
                f"(`{pred.horizonte.value}` · {kickoff_str}{estadio_str})"
            )
            lineas.append("")
            lineas.append(
                "| Corte | Local (1) | Empate (X) | Visita (2) | Marcador probable | λ_H / λ_A |"
            )
            lineas.append("| --- | ---: | ---: | ---: | :---: | :---: |")

            pb = pred.probs_base_1x2
            lineas.append(
                f"| **Base Dixon-Coles** | {_fmt_pct(pb[0])} | {_fmt_pct(pb[1])} | "
                f"{_fmt_pct(pb[2])} | `{_fmt_marcador(pred.marcador_probable_base)}` | "
                f"{pred.lambda_h_base:.2f} / {pred.lambda_a_base:.2f} |"
            )
            if tarjeta.prediccion_t24h is not None:
                p24 = tarjeta.prediccion_t24h.probs_adj_1x2
                lineas.append(
                    f"| **Ajustado `T-24h`** | {_fmt_pct(p24[0])} | {_fmt_pct(p24[1])} | "
                    f"{_fmt_pct(p24[2])} | "
                    f"`{_fmt_marcador(tarjeta.prediccion_t24h.marcador_probable_adj)}` | "
                    f"{tarjeta.prediccion_t24h.lambda_h_adj:.2f} / "
                    f"{tarjeta.prediccion_t24h.lambda_a_adj:.2f} |"
                )
            if tarjeta.prediccion_t45m is not None:
                p45 = tarjeta.prediccion_t45m.probs_adj_1x2
                lineas.append(
                    f"| **Ajustado `T-45m`** | {_fmt_pct(p45[0])} | {_fmt_pct(p45[1])} | "
                    f"{_fmt_pct(p45[2])} | "
                    f"`{_fmt_marcador(tarjeta.prediccion_t45m.marcador_probable_adj)}` | "
                    f"{tarjeta.prediccion_t45m.lambda_h_adj:.2f} / "
                    f"{tarjeta.prediccion_t45m.lambda_a_adj:.2f} |"
                )

            pa = pred.probs_adj_1x2
            lineas.append(
                f"| **Δ Ajuste ({pred.horizonte.value} vs Base)** | "
                f"{_fmt_delta_pp(pa[0], pb[0])} | {_fmt_delta_pp(pa[1], pb[1])} | "
                f"{_fmt_delta_pp(pa[2], pb[2])} | — | — |"
            )
            mercado = _calcular_mercado_devig(pred.cuotas_1x2)
            if mercado is not None and pred.cuotas_1x2 is not None:
                pm, vig = mercado
                o_h, o_d, o_a = pred.cuotas_1x2
                lineas.append(
                    f"| **Mercado (devig potencia)** | {_fmt_pct(pm[0])} | {_fmt_pct(pm[1])} | "
                    f"{_fmt_pct(pm[2])} | — | `{o_h:.2f}/{o_d:.2f}/{o_a:.2f}` "
                    f"(vig {vig * 100.0:.1f}%) |"
                )
                lineas.append(
                    f"| **Δ Modelo vs Mercado** | "
                    f"{_fmt_delta_pp(pa[0], pm[0])} | {_fmt_delta_pp(pa[1], pm[1])} | "
                    f"{_fmt_delta_pp(pa[2], pm[2])} | — | — |"
                )
            lineas.append("")

            planilla_txt = (
                f"Local={'sí' if pred.planilla_home_confirmada else 'no'}, "
                f"Visita={'sí' if pred.planilla_away_confirmada else 'no'}"
            )
            fuente_cuotas_txt = f" ({pred.fuente_cuotas})" if pred.fuente_cuotas else ""
            cuotas_txt = (
                f" · **Cuotas 1X2:** `{pred.cuotas_1x2[0]:.2f} / {pred.cuotas_1x2[1]:.2f} / "
                f"{pred.cuotas_1x2[2]:.2f}`{fuente_cuotas_txt}"
                if pred.cuotas_1x2 is not None
                else ""
            )
            lineas.append(
                f"- **Señales:** `S_news = ({pred.s_news_h:+.3f}, {pred.s_news_a:+.3f})` · "
                f"`δ_XI^of = ({pred.delta_xi_h_of:+.3f}, {pred.delta_xi_a_of:+.3f})` · "
                f"`δ_XI^def = ({pred.delta_xi_h_def:+.3f}, {pred.delta_xi_a_def:+.3f})` · "
                f"**Planillas confirmadas:** {planilla_txt}{cuotas_txt}"
            )
            if pred.suspensiones_home or pred.suspensiones_away:
                partes_susp: list[str] = []
                if pred.suspensiones_home:
                    partes_susp.append(f"{tarjeta.home_team}: {', '.join(pred.suspensiones_home)}")
                if pred.suspensiones_away:
                    partes_susp.append(f"{tarjeta.away_team}: {', '.join(pred.suspensiones_away)}")
                lineas.append(
                    f"- **Suspensiones automáticas ESPN (disciplina oficial):** "
                    f"{' · '.join(partes_susp)}"
                )
            lineas.append("")
            lineas.extend(_render_bloque_equipo_md(tarjeta.resumen_home))
            lineas.append("")
            lineas.extend(_render_bloque_equipo_md(tarjeta.resumen_away))
            lineas.append("")

    # 2. Clubes con noticias fuera de partidos en ventana
    if boletin.otros_clubes:
        lineas.append("## 🗞️ Actualidad de clubes sin partido en ventana")
        lineas.append("")
        for resumen in boletin.otros_clubes:
            lineas.extend(_render_bloque_equipo_md(resumen, nivel_titulo="###"))
            lineas.append("")

    # 3. Diagnóstico de asimetría mediática
    lineas.append("## 📊 Diagnóstico de asimetría mediática (3 Grandes vs. Resto)")
    lineas.append("")
    lineas.append(f"> {asimetria.alerta_sesgo}")
    lineas.append("")
    lineas.append("| Segmento | Eventos totales | Confirmados (`c_e = 1`) | Rumores (`c_e = 0`) |")
    lineas.append("| --- | ---: | ---: | ---: |")
    lineas.append(
        f"| **3 Grandes** (Colo-Colo, U. de Chile, U. Católica) | "
        f"{asimetria.eventos_grandes} ({asimetria.pct_grandes:.0%}) | "
        f"{asimetria.confirmados_grandes} ({asimetria.pct_confirmados_grandes:.0%}) | "
        f"{asimetria.eventos_grandes - asimetria.confirmados_grandes} |"
    )
    pct_resto = (1.0 - asimetria.pct_grandes) if asimetria.total_eventos > 0 else 0.0
    pct_conf_resto = (
        (1.0 - asimetria.pct_confirmados_grandes) if asimetria.eventos_confirmados > 0 else 0.0
    )
    lineas.append(
        f"| **Resto de la liga** (13 clubes) | "
        f"{asimetria.eventos_resto} ({pct_resto:.0%}) | "
        f"{asimetria.confirmados_resto} ({pct_conf_resto:.0%}) | "
        f"{asimetria.eventos_resto - asimetria.confirmados_resto} |"
    )
    lineas.append(
        f"| **Total** | **{asimetria.total_eventos}** | "
        f"**{asimetria.eventos_confirmados}** | **{asimetria.eventos_rumores}** |"
    )
    lineas.append("")

    if asimetria.conteo_por_categoria:
        lineas.append("### Distribución por categoría")
        lineas.append("")
        lineas.append("| Categoría | Total | Confirmados (`c_e = 1`) | Rumores (`c_e = 0`) |")
        lineas.append("| --- | ---: | ---: | ---: |")
        for c_cat in asimetria.conteo_por_categoria:
            etiqueta = ETIQUETAS_CATEGORIA.get(c_cat.categoria, c_cat.categoria.value)
            lineas.append(
                f"| {etiqueta} | {c_cat.total_eventos} | {c_cat.confirmados} | {c_cat.rumores} |"
            )
        lineas.append("")

    if asimetria.conteo_por_club:
        lineas.append("### Cobertura por club")
        lineas.append("")
        lineas.append("| Club | Segmento | Total | Confirmados (`c_e = 1`) | Rumores (`c_e = 0`) |")
        lineas.append("| --- | --- | ---: | ---: | ---: |")
        for c_club in asimetria.conteo_por_club:
            seg = "Grande" if c_club.es_grande else "Resto"
            lineas.append(
                f"| {c_club.equipo} | {seg} | {c_club.total_eventos} | "
                f"{c_club.confirmados} | {c_club.rumores} |"
            )
        lineas.append("")

    return "\n".join(lineas).rstrip() + "\n"


def _render_evento_html(ev: NewsEvent) -> str:
    etiqueta_cat = html.escape(ETIQUETAS_CATEGORIA.get(ev.categoria, ev.categoria.value))
    jug = f"<strong>{html.escape(ev.jugador)}</strong> — " if ev.jugador else ""
    resumen = html.escape(ev.resumen)
    fuentes = html.escape(", ".join(ev.fuentes))
    ts = html.escape(ev.timestamp_utc.strftime("%Y-%m-%d %H:%M UTC"))
    oficial = ' <span class="badge oficial">oficial</span>' if ev.fuente_oficial else ""
    p_aus = f' <span class="meta">p_aus={ev.p_ausencia:.2f}</span>' if ev.p_ausencia > 0.0 else ""
    return (
        f'<li><span class="badge cat">{etiqueta_cat}</span> '
        f'{jug}{resumen}{p_aus} <span class="meta">({fuentes}{oficial} · {ts})</span></li>'
    )


def _render_bloque_equipo_html(resumen: ResumenEquipoRadar) -> str:
    nombre = html.escape(resumen.equipo)
    badge_grande = ' <span class="badge grande">Grande</span>' if resumen.es_grande else ""
    partes = [f'<div class="club-block"><h4>{nombre}{badge_grande}</h4>']
    if not resumen.confirmados and not resumen.rumores:
        partes.append('<p class="muted">Sin novedades relevantes en la ventana.</p>')
    else:
        if resumen.confirmados:
            partes.append(
                f'<p class="subhead"><span class="badge conf">Confirmados (c_e = 1)</span> '
                f"({len(resumen.confirmados)})</p><ul>"
            )
            for _cat, evs in resumen.confirmados_por_categoria():
                for ev in evs:
                    partes.append(_render_evento_html(ev))
            partes.append("</ul>")
        if resumen.rumores:
            partes.append(
                f'<p class="subhead"><span class="badge rumor">Rumores / 1 fuente (c_e = 0)</span> '
                f"({len(resumen.rumores)})</p><ul>"
            )
            for _cat, evs in resumen.rumores_por_categoria():
                for ev in evs:
                    partes.append(_render_evento_html(ev))
            partes.append("</ul>")
    partes.append("</div>")
    return "\n".join(partes)


def renderizar_radar_html(boletin: BoletinRadar) -> str:
    """Renderiza el `BoletinRadar` como documento HTML5 autocontenido y seguro."""
    fecha_str = html.escape(boletin.generado_utc.strftime("%Y-%m-%d %H:%M UTC"))
    asimetria = boletin.asimetria

    secciones_partidos: list[str] = []
    if not boletin.partidos:
        secciones_partidos.append(
            '<p class="muted">No hay partidos con snapshots congelados (T-24h / T-45m) en la '
            "ventana actual.</p>"
        )
    else:
        for tarjeta in boletin.partidos:
            pred = tarjeta.prediccion_activa
            pb = pred.probs_base_1x2
            pa = pred.probs_adj_1x2
            estadio = f" · {html.escape(tarjeta.estadio)}" if tarjeta.estadio else ""
            filas = [
                f"<tr><td><strong>Base Dixon-Coles</strong></td>"
                f"<td>{_fmt_pct(pb[0])}</td><td>{_fmt_pct(pb[1])}</td><td>{_fmt_pct(pb[2])}</td>"
                f"<td><code>{_fmt_marcador(pred.marcador_probable_base)}</code></td>"
                f"<td>{pred.lambda_h_base:.2f} / {pred.lambda_a_base:.2f}</td></tr>"
            ]
            if tarjeta.prediccion_t24h is not None:
                p24 = tarjeta.prediccion_t24h.probs_adj_1x2
                filas.append(
                    f"<tr><td><strong>Ajustado T-24h</strong></td>"
                    f"<td>{_fmt_pct(p24[0])}</td><td>{_fmt_pct(p24[1])}</td>"
                    f"<td>{_fmt_pct(p24[2])}</td>"
                    f"<td><code>{_fmt_marcador(tarjeta.prediccion_t24h.marcador_probable_adj)}"
                    f"</code></td>"
                    f"<td>{tarjeta.prediccion_t24h.lambda_h_adj:.2f} / "
                    f"{tarjeta.prediccion_t24h.lambda_a_adj:.2f}</td></tr>"
                )
            if tarjeta.prediccion_t45m is not None:
                p45 = tarjeta.prediccion_t45m.probs_adj_1x2
                filas.append(
                    f"<tr><td><strong>Ajustado T-45m</strong></td>"
                    f"<td>{_fmt_pct(p45[0])}</td><td>{_fmt_pct(p45[1])}</td>"
                    f"<td>{_fmt_pct(p45[2])}</td>"
                    f"<td><code>{_fmt_marcador(tarjeta.prediccion_t45m.marcador_probable_adj)}"
                    f"</code></td>"
                    f"<td>{tarjeta.prediccion_t45m.lambda_h_adj:.2f} / "
                    f"{tarjeta.prediccion_t45m.lambda_a_adj:.2f}</td></tr>"
                )
            filas.append(
                f"<tr><td><strong>Δ Ajuste ({html.escape(pred.horizonte.value)})</strong></td>"
                f"<td>{_fmt_delta_pp(pa[0], pb[0])}</td><td>{_fmt_delta_pp(pa[1], pb[1])}</td>"
                f"<td>{_fmt_delta_pp(pa[2], pb[2])}</td><td>—</td><td>—</td></tr>"
            )
            mercado = _calcular_mercado_devig(pred.cuotas_1x2)
            if mercado is not None and pred.cuotas_1x2 is not None:
                pm, vig = mercado
                o_h, o_d, o_a = pred.cuotas_1x2
                filas.append(
                    f"<tr><td><strong>Mercado (devig potencia)</strong></td>"
                    f"<td>{_fmt_pct(pm[0])}</td><td>{_fmt_pct(pm[1])}</td>"
                    f"<td>{_fmt_pct(pm[2])}</td><td>—</td>"
                    f"<td><code>{o_h:.2f}/{o_d:.2f}/{o_a:.2f}</code> "
                    f"(vig {vig * 100.0:.1f}%)</td></tr>"
                )
                filas.append(
                    f"<tr><td><strong>Δ Modelo vs Mercado</strong></td>"
                    f"<td>{_fmt_delta_pp(pa[0], pm[0])}</td>"
                    f"<td>{_fmt_delta_pp(pa[1], pm[1])}</td>"
                    f"<td>{_fmt_delta_pp(pa[2], pm[2])}</td><td>—</td><td>—</td></tr>"
                )
            kickoff_html = html.escape(tarjeta.kickoff_ts.strftime("%Y-%m-%d %H:%M UTC"))
            planilla_html = (
                f"Local={'sí' if pred.planilla_home_confirmada else 'no'}, "
                f"Visita={'sí' if pred.planilla_away_confirmada else 'no'}"
            )
            cuotas_html = ""
            if pred.cuotas_1x2 is not None:
                fuente_html = f" ({html.escape(pred.fuente_cuotas)})" if pred.fuente_cuotas else ""
                cuotas_html = (
                    f" · Cuotas 1X2: <code>{pred.cuotas_1x2[0]:.2f} / "
                    f"{pred.cuotas_1x2[1]:.2f} / {pred.cuotas_1x2[2]:.2f}</code>{fuente_html}"
                )
            susp_html = ""
            if pred.suspensiones_home or pred.suspensiones_away:
                partes_sh: list[str] = []
                if pred.suspensiones_home:
                    items_h = ", ".join(html.escape(s) for s in pred.suspensiones_home)
                    partes_sh.append(
                        f"<strong>{html.escape(tarjeta.home_team)}:</strong> {items_h}"
                    )
                if pred.suspensiones_away:
                    items_a = ", ".join(html.escape(s) for s in pred.suspensiones_away)
                    partes_sh.append(
                        f"<strong>{html.escape(tarjeta.away_team)}:</strong> {items_a}"
                    )
                susp_html = (
                    '<p class="meta"><span class="badge conf">Disciplina ESPN</span> '
                    f"{' · '.join(partes_sh)}</p>"
                )
            secciones_partidos.append(
                f'<section class="card">'
                f"<h3>{html.escape(tarjeta.home_team)} vs. {html.escape(tarjeta.away_team)} "
                f'<span class="badge">{html.escape(pred.horizonte.value)}</span></h3>'
                f'<p class="meta">{kickoff_html}{estadio}</p>'
                f"<table><thead><tr><th>Corte</th><th>Local</th><th>Empate</th><th>Visita</th>"
                f"<th>Marcador</th><th>λ_H / λ_A</th></tr></thead>"
                f"<tbody>{''.join(filas)}</tbody></table>"
                f'<p class="meta">Señales: <code>S_news=({pred.s_news_h:+.3f}, '
                f"{pred.s_news_a:+.3f})</code> · <code>δ_XI^of=({pred.delta_xi_h_of:+.3f}, "
                f"{pred.delta_xi_a_of:+.3f})</code> · <code>δ_XI^def=({pred.delta_xi_h_def:+.3f}, "
                f"{pred.delta_xi_a_def:+.3f})</code> · Planillas: {planilla_html}"
                f"{cuotas_html}</p>"
                f"{susp_html}"
                f'<div class="grid-2">'
                f"{_render_bloque_equipo_html(tarjeta.resumen_home)}"
                f"{_render_bloque_equipo_html(tarjeta.resumen_away)}"
                f"</div></section>"
            )

    bloque_otros = ""
    if boletin.otros_clubes:
        tarjetas_otros = "\n".join(_render_bloque_equipo_html(r) for r in boletin.otros_clubes)
        bloque_otros = (
            f"<h2>Actualidad de clubes sin partido en ventana</h2>"
            f'<div class="card">{tarjetas_otros}</div>'
        )

    filas_club = "".join(
        f"<tr><td>{html.escape(c.equipo)}</td>"
        f"<td>{'Grande' if c.es_grande else 'Resto'}</td>"
        f"<td>{c.total_eventos}</td><td>{c.confirmados}</td><td>{c.rumores}</td></tr>"
        for c in asimetria.conteo_por_club
    )
    tabla_clubes = (
        f"<table><thead><tr><th>Club</th><th>Segmento</th><th>Total</th>"
        f"<th>Confirmados</th><th>Rumores</th></tr></thead><tbody>{filas_club}</tbody></table>"
        if filas_club
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Radar Pre-Fecha — futbol-cl-intel ({fecha_str})</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      max-width: 960px; margin: 2rem auto; padding: 0 1rem;
      color: #1f2937; background: #f9fafb;
    }}
    h1, h2, h3, h4 {{ color: #111827; }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 0.75rem; margin: 1rem 0 1.5rem;
    }}
    .kpi {{
      background: #fff; border: 1px solid #e5e7eb;
      border-radius: 8px; padding: 0.75rem 1rem;
    }}
    .kpi .val {{ font-size: 1.4rem; font-weight: 700; }}
    .card {{
      background: #fff; border: 1px solid #e5e7eb;
      border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 1rem;
    }}
    .grid-2 {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 1rem; margin-top: 0.75rem;
    }}
    table {{ width: 100%; border-collapse: collapse; margin: 0.75rem 0; font-size: 0.92rem; }}
    th, td {{ border-bottom: 1px solid #e5e7eb; padding: 0.45rem 0.6rem; text-align: left; }}
    th {{ background: #f3f4f6; }}
    .badge {{
      display: inline-block; padding: 0.1rem 0.45rem; border-radius: 999px;
      font-size: 0.78rem; font-weight: 600; background: #e5e7eb; color: #1f2937;
    }}
    .badge.conf {{ background: #dcfce7; color: #166534; }}
    .badge.rumor {{ background: #fef3c7; color: #92400e; }}
    .badge.grande {{ background: #dbeafe; color: #1e40af; }}
    .badge.cat {{ background: #ede9fe; color: #5b21b6; }}
    .badge.oficial {{ background: #cffafe; color: #155e75; }}
    .meta {{ color: #6b7280; font-size: 0.85rem; }}
    .muted {{ color: #6b7280; font-style: italic; }}
    .alert {{
      background: #eff6ff; border-left: 4px solid #2563eb;
      padding: 0.75rem 1rem; border-radius: 4px;
    }}
    ul {{ padding-left: 1.2rem; margin: 0.25rem 0 0.75rem; }}
    li {{ margin-bottom: 0.35rem; line-height: 1.4; }}
  </style>
</head>
<body>
  <h1>📡 Radar de Inteligencia Deportiva — Primera División Chile</h1>
  <p class="meta">Generado: {fecha_str}</p>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="meta">Partidos con snapshot</div>
      <div class="val">{len(boletin.partidos)}</div>
    </div>
    <div class="kpi">
      <div class="meta">Confirmados (c_e = 1)</div>
      <div class="val">{asimetria.eventos_confirmados}</div>
    </div>
    <div class="kpi">
      <div class="meta">Rumores (c_e = 0)</div>
      <div class="val">{asimetria.eventos_rumores}</div>
    </div>
    <div class="kpi">
      <div class="meta">Cobertura 3 Grandes</div>
      <div class="val">{asimetria.pct_grandes:.0%}</div>
    </div>
  </div>
  <h2>Partidos de la fecha</h2>
  {"".join(secciones_partidos)}
  {bloque_otros}
  <h2>Diagnóstico de asimetría mediática</h2>
  <div class="card">
    <p class="alert">{html.escape(asimetria.alerta_sesgo)}</p>
    {tabla_clubes}
  </div>
</body>
</html>
"""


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
        prog="python -m reportes.radar",
        description="Genera el boletín pre-fecha del Radar de Inteligencia Deportiva (MD/HTML).",
    )
    parser.add_argument(
        "--events-input",
        type=Path,
        default=DEFAULT_EVENTS_PATH,
        help=f"Archivo JSONL de eventos NewsEvent (default: {DEFAULT_EVENTS_PATH}).",
    )
    parser.add_argument(
        "--predictions-input",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
        help=f"Archivo JSONL de predicciones shadow (default: {DEFAULT_PREDICTIONS_PATH}).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=DEFAULT_OUTPUT_MD,
        help=f"Ruta de salida del boletín Markdown (default: {DEFAULT_OUTPUT_MD}).",
    )
    parser.add_argument(
        "--output-html",
        type=Path,
        default=None,
        help="Ruta opcional de salida del boletín HTML autocontenido.",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Directorio opcional para guardar copia fechada `radar_YYYY-MM-DD.md`.",
    )
    parser.add_argument(
        "--window-hours",
        type=float,
        default=VENTANA_EVENTOS_HORAS_DEFAULT,
        help=(
            "Ventana retrospectiva de noticias en horas "
            f"(default: {VENTANA_EVENTOS_HORAS_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--match-window-hours",
        type=float,
        default=VENTANA_PARTIDOS_HORAS_DEFAULT,
        help=(
            "Horizonte futuro de partidos con snapshot en horas "
            f"(default: {VENTANA_PARTIDOS_HORAS_DEFAULT})."
        ),
    )
    parser.add_argument(
        "--include-past-matches",
        action="store_true",
        help="Incluye partidos cuyo kickoff ya ocurrió (útil para auditoría post-fecha).",
    )
    parser.add_argument(
        "--now",
        type=str,
        default=None,
        help="Timestamp UTC de referencia ISO-8601 (default: ahora en UTC).",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Imprime el boletín Markdown completo por salida estándar.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para `python -m reportes.radar`."""
    args = _construir_parser_cli().parse_args(argv)
    ahora_utc = _parsear_ahora_utc(args.now)

    eventos = cargar_eventos_jsonl(args.events_input)
    predicciones = cargar_predicciones_shadow(args.predictions_input)

    boletin = construir_boletin_radar(
        eventos=eventos,
        predicciones=predicciones,
        ahora_utc=ahora_utc,
        ventana_eventos_horas=args.window_hours,
        ventana_partidos_horas=args.match_window_hours,
        incluir_partidos_pasados=args.include_past_matches,
    )

    markdown = renderizar_radar_markdown(boletin)
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown, encoding="utf-8")

    if args.archive_dir is not None:
        args.archive_dir.mkdir(parents=True, exist_ok=True)
        fecha_archivo = ahora_utc.strftime("%Y-%m-%d")
        (args.archive_dir / f"radar_{fecha_archivo}.md").write_text(markdown, encoding="utf-8")

    if args.output_html is not None:
        html_doc = renderizar_radar_html(boletin)
        args.output_html.parent.mkdir(parents=True, exist_ok=True)
        args.output_html.write_text(html_doc, encoding="utf-8")

    if args.stdout:
        print(markdown)
    else:
        print(
            f"Boletín generado ({boletin.generado_utc.isoformat()}): "
            f"partidos={len(boletin.partidos)}, "
            f"confirmados={boletin.asimetria.eventos_confirmados}, "
            f"rumores={boletin.asimetria.eventos_rumores}, "
            f"md={args.output_md}" + (f", html={args.output_html}" if args.output_html else "")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
