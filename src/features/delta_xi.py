"""Cálculo del impacto cuantitativo de bajas y rotaciones (`δ_XI`).

Implementa la formulación de `docs/IDEA_PROYECTO.md` (Sección 4 y Sección 5):

    δ_XI^of  = -sum_{i in XI habitual} p_i * (v_i^of  - v_reemplazo(i)^of)
    δ_XI^def = -sum_{i in XI habitual} p_i * (v_i^def - v_reemplazo(i)^def)

Soporta ambos horizontes discretos:
    - `T-24h`: usa probabilidades fraccionarias `p_i in [0, 1]` provenientes de `NewsEvent`
      confirmados de baja física, duda física o suspensión.
    - `T-45m`: al recibir la planilla oficial confirmada, colapsa la incertidumbre a
      `p_i in {0.0, 1.0}` según si cada titular habitual figura o no en el XI inicial.
"""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from ingesta.catalogo import buscar_equipo
from noticias.deduplicador import jugadores_coinciden
from noticias.schemas import CategoriaEvento, NewsEvent

if TYPE_CHECKING:
    from ingesta.stats import RegistroPartido

_CATEGORIAS_AUSENCIA_JUGADOR: frozenset[CategoriaEvento] = frozenset(
    {
        CategoriaEvento.BAJA_FISICA,
        CategoriaEvento.DUDA_FISICA,
        CategoriaEvento.SUSPENSION,
    }
)

# Ventanas máximas de vigencia por categoría para evitar ausencias perpetuas en T-24h.
VENTANA_AUSENCIA_HORAS_DEFAULT: dict[CategoriaEvento, float] = {
    CategoriaEvento.DUDA_FISICA: 120.0,  # 5 días
    CategoriaEvento.SUSPENSION: 168.0,  # 7 días
    CategoriaEvento.BAJA_FISICA: 240.0,  # 10 días
}

_DELTA_REEMPLAZO_REAL_MIN: float = -0.04
_DELTA_REEMPLAZO_REAL_MAX: float = 0.18
_MIN_MINUTOS_REEMPLAZO_MEJORA: float = 270.0


@dataclass(frozen=True, slots=True)
class AusenciaXI:
    """Jugador titular habitual con probabilidad de ausencia y métricas por 90 min."""

    jugador: str
    p_ausencia: float
    valor_titular_of: float
    valor_reemplazo_of: float
    valor_titular_def: float
    valor_reemplazo_def: float

    def __post_init__(self) -> None:
        if not self.jugador.strip():
            raise ValueError("jugador debe ser una cadena no vacía.")
        if not math.isfinite(self.p_ausencia) or not (0.0 <= self.p_ausencia <= 1.0):
            raise ValueError(
                f"p_ausencia debe ser finito y estar en [0, 1]; recibido {self.p_ausencia}."
            )
        for nombre, valor in (
            ("valor_titular_of", self.valor_titular_of),
            ("valor_reemplazo_of", self.valor_reemplazo_of),
            ("valor_titular_def", self.valor_titular_def),
            ("valor_reemplazo_def", self.valor_reemplazo_def),
        ):
            if not math.isfinite(valor):
                raise ValueError(f"{nombre} debe ser finito; recibido {valor}.")


@dataclass(frozen=True, slots=True)
class PerfilJugadorXI:
    """Perfil regularizado de contribución ofensiva y defensiva por 90 min de un titular."""

    jugador: str
    equipo: str
    valor_of: float
    valor_def: float
    reemplazo_valor_of: float
    reemplazo_valor_def: float
    es_titular_habitual: bool = True
    athlete_id: str | None = None
    posicion: str | None = None
    minutos_efectivos: float = 0.0
    titularidades: int = 0

    def __post_init__(self) -> None:
        if not self.jugador.strip() or not self.equipo.strip():
            raise ValueError("jugador y equipo deben ser cadenas no vacías.")
        for nombre, valor in (
            ("valor_of", self.valor_of),
            ("valor_def", self.valor_def),
            ("reemplazo_valor_of", self.reemplazo_valor_of),
            ("reemplazo_valor_def", self.reemplazo_valor_def),
            ("minutos_efectivos", self.minutos_efectivos),
        ):
            if not math.isfinite(valor):
                raise ValueError(f"{nombre} debe ser finito; recibido {valor}.")
        if self.minutos_efectivos < 0.0:
            raise ValueError(f"minutos_efectivos debe ser >= 0; recibido {self.minutos_efectivos}.")
        if self.titularidades < 0:
            raise ValueError(f"titularidades debe ser >= 0; recibido {self.titularidades}.")

    @property
    def impacto_baja_of(self) -> float:
        """Pérdida ofensiva `v_titular_of - v_reemplazo_of` ante ausencia completa."""
        return self.valor_of - self.reemplazo_valor_of

    @property
    def impacto_baja_def(self) -> float:
        """Pérdida defensiva `v_titular_def - v_reemplazo_def` ante ausencia completa."""
        return self.valor_def - self.reemplazo_valor_def

    def a_dict(self) -> dict[str, object]:
        """Serializa el perfil a un diccionario JSON-friendly auditable."""
        return {
            "jugador": self.jugador,
            "equipo": self.equipo,
            "athlete_id": self.athlete_id,
            "posicion": self.posicion,
            "es_titular_habitual": self.es_titular_habitual,
            "minutos_efectivos": round(self.minutos_efectivos, 1),
            "titularidades": self.titularidades,
            "valor_of": round(self.valor_of, 5),
            "valor_def": round(self.valor_def, 5),
            "reemplazo_valor_of": round(self.reemplazo_valor_of, 5),
            "reemplazo_valor_def": round(self.reemplazo_valor_def, 5),
        }

    @classmethod
    def desde_dict(cls, data: dict[str, object]) -> "PerfilJugadorXI":
        """Reconstruye `PerfilJugadorXI` desde un diccionario serializado en JSON."""
        raw_aid = data.get("athlete_id")
        raw_pos = data.get("posicion")
        return cls(
            jugador=str(data["jugador"]),
            equipo=str(data["equipo"]),
            valor_of=float(data["valor_of"]),  # type: ignore[arg-type]
            valor_def=float(data["valor_def"]),  # type: ignore[arg-type]
            reemplazo_valor_of=float(data["reemplazo_valor_of"]),  # type: ignore[arg-type]
            reemplazo_valor_def=float(data["reemplazo_valor_def"]),  # type: ignore[arg-type]
            es_titular_habitual=bool(data.get("es_titular_habitual", True)),
            athlete_id=(
                str(raw_aid).strip() if raw_aid is not None and str(raw_aid).strip() else None
            ),
            posicion=(
                str(raw_pos).strip() if raw_pos is not None and str(raw_pos).strip() else None
            ),
            minutos_efectivos=float(data.get("minutos_efectivos", 0.0)),  # type: ignore[arg-type]
            titularidades=int(data.get("titularidades", 0)),  # type: ignore[arg-type]
        )


def _canonicalizar_equipo(nombre: str) -> str:
    club = buscar_equipo(nombre)
    return club.nombre_oficial if club is not None else nombre.strip()


def calcular_delta_xi(ausencias: Sequence[AusenciaXI]) -> tuple[float, float]:
    """Retorna `(delta_xi_of, delta_xi_def)` a partir de las bajas/dudas del XI habitual.

    Convención de signos (coherente con `modelo.ajuste.ajustar_tasas`):
        - Si falta un titular mejor que su reemplazo (`v_titular > v_reemplazo`),
          `delta_xi < 0`:
            * `delta_xi_h_of < 0` reduce `λ_H`.
            * `delta_xi_a_def < 0` incrementa `λ_H` (vía `-delta_xi_a_def`).
    """
    delta_of = 0.0
    delta_def = 0.0

    for ausencia in ausencias:
        delta_of -= ausencia.p_ausencia * (ausencia.valor_titular_of - ausencia.valor_reemplazo_of)
        delta_def -= ausencia.p_ausencia * (
            ausencia.valor_titular_def - ausencia.valor_reemplazo_def
        )

    return (delta_of, delta_def)


def _jugador_en_planilla(
    perfil: PerfilJugadorXI,
    planilla_nombres: Sequence[str],
    ids_planilla: set[str],
) -> bool:
    en_planilla_id = (
        perfil.athlete_id is not None and bool(ids_planilla) and perfil.athlete_id in ids_planilla
    )
    if en_planilla_id:
        return True
    return any(jugadores_coinciden(perfil.jugador, nombre_xi) for nombre_xi in planilla_nombres)


def _acotar_valor_reemplazo(
    valor_titular: float,
    valor_reemplazo: float,
    *,
    permitir_mejora: bool = True,
) -> float:
    delta = valor_titular - valor_reemplazo
    piso = _DELTA_REEMPLAZO_REAL_MIN if permitir_mejora else 0.0
    delta_acotado = min(max(delta, piso), _DELTA_REEMPLAZO_REAL_MAX)
    return max(0.0, valor_titular - delta_acotado)


def _emparejar_reemplazo_real(
    titular: PerfilJugadorXI,
    suplentes_disponibles: list[PerfilJugadorXI],
) -> PerfilJugadorXI | None:
    """Empareja 1-a-1 un titular ausente con un suplente confirmado en planilla."""
    if not suplentes_disponibles:
        return None
    if titular.posicion is not None:
        for idx, sup in enumerate(suplentes_disponibles):
            if sup.posicion == titular.posicion:
                return suplentes_disponibles.pop(idx)
    return suplentes_disponibles.pop(0)


@dataclass(frozen=True, slots=True)
class SuspensionDeterminista:
    """Suspensión automática deducida de tarjetas oficiales (roja o 5ª/8ª/11ª amarilla)."""

    equipo: str
    jugador: str
    motivo: str
    fecha_partido_utc: datetime
    athlete_id: str | None = None
    p_ausencia: float = 1.0

    def __post_init__(self) -> None:
        if not self.equipo.strip() or not self.jugador.strip():
            raise ValueError("equipo y jugador deben ser cadenas no vacías.")
        if self.fecha_partido_utc.tzinfo is None or self.fecha_partido_utc.utcoffset() is None:
            raise ValueError("fecha_partido_utc debe incluir zona horaria (UTC estricto).")
        if not math.isfinite(self.p_ausencia) or not (0.0 <= self.p_ausencia <= 1.0):
            raise ValueError(f"p_ausencia debe estar en [0, 1]; recibido {self.p_ausencia}.")


def calcular_suspensiones_deterministas(
    partidos_historico: Sequence["RegistroPartido"],
    *,
    equipo: str,
    season: int,
    cutoff_ts: datetime,
    primera_sancion_amarillas: int = 5,
    paso_sancion_amarillas: int = 3,
    strict_cutoff: bool = True,
) -> list[SuspensionDeterminista]:
    """Deduce suspensiones vigentes para la próxima fecha del club sin sesgo mediático.

    Reglas del Reglamento ANFP de Primera División de Chile (anti-*leakage* estricto):
        - Solo considera partidos disputados del club en `season` con `fecha_utc <= cutoff_ts`.
        - Tarjeta roja en el último partido disputado por el club -> suspendido (`p_ausencia=1.0`).
        - Acumulación de tarjetas amarillas al cruzar el umbral `5, 8, 11, ...` exactamente en el
          último partido disputado por el club -> suspendido (`p_ausencia=1.0`).
    """
    if cutoff_ts.tzinfo is None or cutoff_ts.utcoffset() is None:
        raise ValueError("cutoff_ts debe incluir zona horaria (UTC estricto).")
    cutoff_utc = cutoff_ts.astimezone(UTC)
    equipo_canon = _canonicalizar_equipo(equipo)

    partidos_club: list[RegistroPartido] = []
    for p in partidos_historico:
        if p.season != season:
            continue
        if (
            _canonicalizar_equipo(p.home_team) != equipo_canon
            and _canonicalizar_equipo(p.away_team) != equipo_canon
        ):
            continue
        if p.fecha_utc > cutoff_utc:
            if strict_cutoff:
                raise ValueError(
                    "Partido posterior a cutoff_ts al calcular suspensiones deterministas "
                    f"(data leakage): {p.fecha_utc.isoformat()} > {cutoff_utc.isoformat()}."
                )
            continue
        partidos_club.append(p)

    if not partidos_club:
        return []

    partidos_club.sort(key=lambda r: (r.fecha_utc, r.match_id))
    ultimo_partido = partidos_club[-1]
    previos = partidos_club[:-1]

    def _clave_jugador_disc(athlete_id: str | None, nombre: str) -> str:
        return f"id:{athlete_id}" if athlete_id else f"n:{nombre.casefold().strip()}"

    amarillas_previas: Counter[str] = Counter()
    for p in previos:
        vistos_en_partido: set[str] = set()
        for ev in p.eventos_disciplinarios:
            if _canonicalizar_equipo(ev.equipo) != equipo_canon:
                continue
            if ev.es_amarilla and not ev.es_roja:
                clave = _clave_jugador_disc(ev.athlete_id, ev.jugador)
                # Dos amarillas en el mismo partido derivan en roja, no suman 2 al acumulado
                if clave not in vistos_en_partido:
                    amarillas_previas[clave] += 1
                    vistos_en_partido.add(clave)

    rojas_ultimo: dict[str, tuple[str, str | None]] = {}
    amarillas_ultimo: dict[str, tuple[str, str | None]] = {}
    for ev in ultimo_partido.eventos_disciplinarios:
        if _canonicalizar_equipo(ev.equipo) != equipo_canon:
            continue
        clave = _clave_jugador_disc(ev.athlete_id, ev.jugador)
        if ev.es_roja:
            rojas_ultimo[clave] = (ev.jugador, ev.athlete_id)
        elif ev.es_amarilla:
            amarillas_ultimo[clave] = (ev.jugador, ev.athlete_id)

    suspensiones: list[SuspensionDeterminista] = []
    claves_suspendidas: set[str] = set()

    for clave, (nombre, aid) in sorted(rojas_ultimo.items()):
        claves_suspendidas.add(clave)
        suspensiones.append(
            SuspensionDeterminista(
                equipo=equipo_canon,
                jugador=nombre,
                athlete_id=aid,
                motivo="tarjeta_roja_fecha_previa",
                fecha_partido_utc=ultimo_partido.fecha_utc,
                p_ausencia=1.0,
            )
        )

    for clave, (nombre, aid) in sorted(amarillas_ultimo.items()):
        if clave in claves_suspendidas:
            continue
        total_amarillas = amarillas_previas[clave] + 1
        cruza_umbral = total_amarillas >= primera_sancion_amarillas and (
            (total_amarillas - primera_sancion_amarillas) % paso_sancion_amarillas == 0
        )
        if cruza_umbral:
            claves_suspendidas.add(clave)
            suspensiones.append(
                SuspensionDeterminista(
                    equipo=equipo_canon,
                    jugador=nombre,
                    athlete_id=aid,
                    motivo=f"acumulacion_{total_amarillas}_amarillas",
                    fecha_partido_utc=ultimo_partido.fecha_utc,
                    p_ausencia=1.0,
                )
            )

    return suspensiones


def _suspension_coincide_titular(
    titular: PerfilJugadorXI,
    susp: SuspensionDeterminista,
) -> bool:
    if titular.athlete_id is not None and susp.athlete_id is not None:
        return titular.athlete_id == susp.athlete_id
    return jugadores_coinciden(titular.jugador, susp.jugador)


def construir_ausencias_desde_eventos(
    *,
    equipo: str,
    plantel: Sequence[PerfilJugadorXI],
    eventos: Sequence[NewsEvent] = (),
    suspensiones_deterministas: Sequence[SuspensionDeterminista] = (),
    cutoff_ts: datetime | None = None,
    planilla_confirmada: Sequence[str] | None = None,
    planilla_confirmada_ids: Sequence[str] | None = None,
    solo_confirmados: bool = True,
    strict_cutoff: bool = True,
    ventanas_expiracion_horas: Mapping[CategoriaEvento, float] | None = None,
    usar_reemplazo_real_planilla: bool = True,
) -> tuple[list[AusenciaXI], list[NewsEvent]]:
    """Mapea noticias o planilla oficial al listado de `AusenciaXI` del club.

    Retorna `(ausencias, eventos_cubiertos)` donde `eventos_cubiertos` contiene los
    `NewsEvent` ya absorbidos en `δ_XI` para evitar doble conteo dentro de `S_news`.

    Reglas:
        - Si `planilla_confirmada` es provista (horizonte `T-45m`), colapsa la
          incertidumbre a `p_ausencia ∈ {0.0, 1.0}`: todo titular habitual ausente de
          la planilla confirmada entra con `p_ausencia = 1.0`. Si además se entregan
          `planilla_confirmada_ids` y el `PerfilJugadorXI` posee `athlete_id`, cruza
          primero por ID exacto antes de recurrir al matching por nombre. Cuando
          `usar_reemplazo_real_planilla=True`, usa el perfil real del suplente que
          ingresó en la planilla confirmada (priorizando misma posición) y cae al
          reemplazo esperado promedio si el reemplazante no figura en `plantel`.
        - Si `planilla_confirmada` es `None` (horizonte `T-24h`), toma el evento más
          reciente por titular habitual (en categorías `baja_fisica`, `duda_fisica` o
          `suspension`) dentro de la ventana de vigencia (`ventanas_expiracion_horas`),
          respetando `cutoff_ts` y el filtro anti-humo `solo_confirmados`.
    """
    equipo_canon = _canonicalizar_equipo(equipo)
    plantel_club = [p for p in plantel if _canonicalizar_equipo(p.equipo) == equipo_canon]
    titulares = [p for p in plantel_club if p.es_titular_habitual]
    if not titulares:
        return [], []

    cutoff_utc: datetime | None = None
    if cutoff_ts is not None:
        if cutoff_ts.tzinfo is None or cutoff_ts.utcoffset() is None:
            raise ValueError("cutoff_ts debe incluir zona horaria (UTC estricto).")
        cutoff_utc = cutoff_ts.astimezone(UTC)

    ventanas_eff = (
        VENTANA_AUSENCIA_HORAS_DEFAULT
        if ventanas_expiracion_horas is None
        else ventanas_expiracion_horas
    )

    # Validar corte temporal y filtrar eventos del equipo en categorías de ausencia individual
    eventos_validos: list[NewsEvent] = []
    for ev in eventos:
        if _canonicalizar_equipo(ev.equipo) != equipo_canon:
            continue
        if cutoff_utc is not None and ev.timestamp_utc > cutoff_utc:
            if strict_cutoff:
                raise ValueError(
                    "Evento posterior al cutoff_ts detectado al calcular δ_XI "
                    f"(riesgo de data leakage): {ev.timestamp_utc.isoformat()} > "
                    f"{cutoff_utc.isoformat()}."
                )
            continue
        if ev.categoria not in _CATEGORIAS_AUSENCIA_JUGADOR or ev.jugador is None:
            continue
        if solo_confirmados and not ev.es_confirmado:
            continue
        if cutoff_utc is not None and ev.categoria in ventanas_eff:
            max_horas = float(ventanas_eff[ev.categoria])
            if (cutoff_utc - ev.timestamp_utc) > timedelta(hours=max_horas):
                continue
        eventos_validos.append(ev)

    eventos_validos.sort(key=lambda e: e.timestamp_utc)

    # Modo T-45m: planilla oficial colapsa incertidumbre a {0.0, 1.0}
    if planilla_confirmada is not None:
        ids_planilla = {
            str(aid).strip() for aid in (planilla_confirmada_ids or ()) if str(aid).strip()
        }
        suplentes_ingresados: list[PerfilJugadorXI] = []
        if usar_reemplazo_real_planilla:
            suplentes_ingresados = [
                p
                for p in plantel_club
                if not p.es_titular_habitual
                and _jugador_en_planilla(p, planilla_confirmada, ids_planilla)
            ]

        ausencias: list[AusenciaXI] = []
        for titular in titulares:
            if not _jugador_en_planilla(titular, planilla_confirmada, ids_planilla):
                rep_real = (
                    _emparejar_reemplazo_real(titular, suplentes_ingresados)
                    if usar_reemplazo_real_planilla
                    else None
                )
                if rep_real is not None:
                    puede_mejorar = rep_real.minutos_efectivos >= _MIN_MINUTOS_REEMPLAZO_MEJORA
                    rep_of = _acotar_valor_reemplazo(
                        titular.valor_of,
                        rep_real.valor_of,
                        permitir_mejora=puede_mejorar,
                    )
                    rep_def = _acotar_valor_reemplazo(
                        titular.valor_def,
                        rep_real.valor_def,
                        permitir_mejora=puede_mejorar,
                    )
                else:
                    rep_of = titular.reemplazo_valor_of
                    rep_def = titular.reemplazo_valor_def

                ausencias.append(
                    AusenciaXI(
                        jugador=titular.jugador,
                        p_ausencia=1.0,
                        valor_titular_of=titular.valor_of,
                        valor_reemplazo_of=rep_of,
                        valor_titular_def=titular.valor_def,
                        valor_reemplazo_def=rep_def,
                    )
                )

        # Todos los eventos individuales de titulares quedan resueltos por la planilla oficial
        cubiertos = [
            ev
            for ev in eventos_validos
            if any(jugadores_coinciden(t.jugador, ev.jugador) for t in titulares)
        ]
        return ausencias, cubiertos

    # Modo T-24h: probabilidad fraccionaria desde el evento más reciente por titular
    # + suspensiones deterministas oficiales (rojas / acumulación amarillas) sin sesgo mediático.
    ultimo_evento_por_titular: dict[str, NewsEvent] = {}
    cubiertos_24h: list[NewsEvent] = []
    for ev in eventos_validos:
        for titular in titulares:
            if jugadores_coinciden(titular.jugador, ev.jugador):
                ultimo_evento_por_titular[titular.jugador] = ev
                cubiertos_24h.append(ev)
                break

    susp_por_titular: dict[str, float] = {}
    for susp in suspensiones_deterministas:
        if _canonicalizar_equipo(susp.equipo) != equipo_canon:
            continue
        if cutoff_utc is not None and susp.fecha_partido_utc > cutoff_utc:
            if strict_cutoff:
                raise ValueError(
                    "Suspensión determinista posterior al cutoff_ts (data leakage): "
                    f"{susp.fecha_partido_utc.isoformat()} > {cutoff_utc.isoformat()}."
                )
            continue
        for titular in titulares:
            if _suspension_coincide_titular(titular, susp):
                prev_p = susp_por_titular.get(titular.jugador, 0.0)
                susp_por_titular[titular.jugador] = max(prev_p, susp.p_ausencia)
                break

    ausencias_24h: list[AusenciaXI] = []
    for titular in titulares:
        ev_tit = ultimo_evento_por_titular.get(titular.jugador)
        p_ev = ev_tit.p_ausencia if ev_tit is not None else 0.0
        p_susp = susp_por_titular.get(titular.jugador, 0.0)
        p_final = max(p_ev, p_susp)
        if p_final <= 0.0:
            continue
        ausencias_24h.append(
            AusenciaXI(
                jugador=titular.jugador,
                p_ausencia=p_final,
                valor_titular_of=titular.valor_of,
                valor_reemplazo_of=titular.reemplazo_valor_of,
                valor_titular_def=titular.valor_def,
                valor_reemplazo_def=titular.reemplazo_valor_def,
            )
        )

    return ausencias_24h, cubiertos_24h
