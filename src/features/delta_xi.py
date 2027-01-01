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
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from ingesta.catalogo import buscar_equipo
from noticias.deduplicador import jugadores_coinciden
from noticias.schemas import CategoriaEvento, NewsEvent

_CATEGORIAS_AUSENCIA_JUGADOR: frozenset[CategoriaEvento] = frozenset(
    {
        CategoriaEvento.BAJA_FISICA,
        CategoriaEvento.DUDA_FISICA,
        CategoriaEvento.SUSPENSION,
    }
)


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


def construir_ausencias_desde_eventos(
    *,
    equipo: str,
    plantel: Sequence[PerfilJugadorXI],
    eventos: Sequence[NewsEvent] = (),
    cutoff_ts: datetime | None = None,
    planilla_confirmada: Sequence[str] | None = None,
    planilla_confirmada_ids: Sequence[str] | None = None,
    solo_confirmados: bool = True,
    strict_cutoff: bool = True,
) -> tuple[list[AusenciaXI], list[NewsEvent]]:
    """Mapea noticias o planilla oficial al listado de `AusenciaXI` del club.

    Retorna `(ausencias, eventos_cubiertos)` donde `eventos_cubiertos` contiene los
    `NewsEvent` ya absorbidos en `δ_XI` para evitar doble conteo dentro de `S_news`.

    Reglas:
        - Si `planilla_confirmada` es provista (horizonte `T-45m`), colapsa la
          incertidumbre a `p_ausencia ∈ {0.0, 1.0}`: todo titular habitual ausente de
          la planilla confirmada entra con `p_ausencia = 1.0`. Si además se entregan
          `planilla_confirmada_ids` y el `PerfilJugadorXI` posee `athlete_id`, cruza
          primero por ID exacto antes de recurrir al matching por nombre.
        - Si `planilla_confirmada` es `None` (horizonte `T-24h`), toma el evento más
          reciente por titular habitual (en categorías `baja_fisica`, `duda_fisica` o
          `suspension`), respetando `cutoff_ts` y el filtro anti-humo `solo_confirmados`.
    """
    equipo_canon = _canonicalizar_equipo(equipo)
    titulares = [
        p
        for p in plantel
        if p.es_titular_habitual and _canonicalizar_equipo(p.equipo) == equipo_canon
    ]
    if not titulares:
        return [], []

    cutoff_utc: datetime | None = None
    if cutoff_ts is not None:
        if cutoff_ts.tzinfo is None or cutoff_ts.utcoffset() is None:
            raise ValueError("cutoff_ts debe incluir zona horaria (UTC estricto).")
        cutoff_utc = cutoff_ts.astimezone(UTC)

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
        eventos_validos.append(ev)

    eventos_validos.sort(key=lambda e: e.timestamp_utc)

    # Modo T-45m: planilla oficial colapsa incertidumbre a {0.0, 1.0}
    if planilla_confirmada is not None:
        ids_planilla = {
            str(aid).strip() for aid in (planilla_confirmada_ids or ()) if str(aid).strip()
        }
        ausencias: list[AusenciaXI] = []
        for titular in titulares:
            en_planilla_id = (
                titular.athlete_id is not None
                and bool(ids_planilla)
                and titular.athlete_id in ids_planilla
            )
            en_planilla = en_planilla_id or any(
                jugadores_coinciden(titular.jugador, nombre_xi) for nombre_xi in planilla_confirmada
            )
            if not en_planilla:
                ausencias.append(
                    AusenciaXI(
                        jugador=titular.jugador,
                        p_ausencia=1.0,
                        valor_titular_of=titular.valor_of,
                        valor_reemplazo_of=titular.reemplazo_valor_of,
                        valor_titular_def=titular.valor_def,
                        valor_reemplazo_def=titular.reemplazo_valor_def,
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
    ultimo_evento_por_titular: dict[str, NewsEvent] = {}
    cubiertos_24h: list[NewsEvent] = []
    for ev in eventos_validos:
        for titular in titulares:
            if jugadores_coinciden(titular.jugador, ev.jugador):
                ultimo_evento_por_titular[titular.jugador] = ev
                cubiertos_24h.append(ev)
                break

    ausencias_24h: list[AusenciaXI] = []
    for titular in titulares:
        ev_tit = ultimo_evento_por_titular.get(titular.jugador)
        if ev_tit is None or ev_tit.p_ausencia <= 0.0:
            continue
        ausencias_24h.append(
            AusenciaXI(
                jugador=titular.jugador,
                p_ausencia=ev_tit.p_ausencia,
                valor_titular_of=titular.valor_of,
                valor_reemplazo_of=titular.reemplazo_valor_of,
                valor_titular_def=titular.valor_def,
                valor_reemplazo_def=titular.reemplazo_valor_def,
            )
        )

    return ausencias_24h, cubiertos_24h
