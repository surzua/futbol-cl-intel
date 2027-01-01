# ⚽ futbol-cl-intel

[![CI](https://github.com/surzua/futbol-cl-intel/actions/workflows/ci.yml/badge.svg)](https://github.com/surzua/futbol-cl-intel/actions/workflows/ci.yml)
[![Capture RSS](https://github.com/surzua/futbol-cl-intel/actions/workflows/capture-rss.yml/badge.svg)](https://github.com/surzua/futbol-cl-intel/actions/workflows/capture-rss.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://docs.astral.sh/uv)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://docs.astral.sh/ruff/)

Pipeline multimodal *end-to-end* de **inteligencia deportiva** y **predicción probabilística** para la **Primera División de Chile**.

> 📖 La arquitectura, restricciones del dominio chileno y formulación matemática completa están documentadas en [`docs/IDEA_PROYECTO.md`](docs/IDEA_PROYECTO.md). El plan operativo de próximas sesiones está en [`docs/ROADMAP.md`](docs/ROADMAP.md).

---

## 🎯 Principios de diseño

El proyecto separa explícitamente dos productos para evitar *overfitting* y *data leakage* en un torneo de muestra pequeña (16 equipos, ~240 partidos por temporada):

1. **Radar de inteligencia deportiva:** monitoreo estructurado pre-partido (bajas físicas, dudas, suspensiones, rotaciones por copa, cambios de DT y conflictos institucionales) con filtro anti-humo ($c_e = 1$ solo con $\ge 2$ fuentes independientes o fuente oficial).
2. **Motor probabilístico conservador:** modelo base estadístico (**Dixon-Coles MLE** con decaimiento temporal y factores locales chilenos de altitud y césped sintético) ajustado mediante una **fórmula log-lineal acotada**, sin entrenar ML directamente sobre texto ni usar análisis de sentimiento genérico.

---

## 🏗️ Arquitectura del pipeline

```mermaid
flowchart LR
    CRON["cron-job.org<br/>(workflow_dispatch)"] --> GHA["GitHub Actions<br/>capture-rss.yml"]
    GHA -- "append-only" --> SHADOW["Rama data-shadow<br/>rss/noticias_raw.jsonl"]
    SHADOW --> B["2. Radar Noticias<br/>src/noticias/<br/>(Pre-filtro + LLM + Dedup)"]
    A["1. Ingesta Stats<br/>src/ingesta/<br/>(ESPN chi.1 + Catálogo)"] --> C["3. Feature Store Temporal<br/>src/features/<br/>(δ_XI + Cutoffs T-24h / T-45m)"]
    B -- "NewsEvent (c_e ∈ {0,1})" --> C
    C -- "MatchSnapshot inmutable" --> D["4. Modelo Híbrido<br/>src/modelo/<br/>(Dixon-Coles + tanh)"]
    D -- "Matriz Poisson & 1X2" --> E["5. Evaluación y Calibración<br/>src/evaluacion/<br/>(Log-Loss, Brier, L2, Ablación)"]
```

### Formulación del ajuste log-lineal acotado

Las tasas base de goles esperados ($\lambda_H^{\text{base}}, \lambda_A^{\text{base}}$) provenientes de Dixon-Coles se ajustan en escala logarítmica con un techo estricto $\pm\tau$ para la señal de noticias:

$$\ln(\lambda_H^{\text{adj}}) = \ln(\lambda_H^{\text{base}}) + \alpha_{\text{XI}} \cdot \left(\delta_{\text{XI}, H}^{\text{of}} - \delta_{\text{XI}, A}^{\text{def}}\right) + \tau \cdot \tanh\!\left(\frac{S_{\text{news}, H}}{\kappa}\right)$$

$$S_{\text{news}, H} = \sum_{e:\, t_e \le t_{\text{cutoff}}} w_{\text{cat}(e)} \cdot c_e \cdot \exp(-\gamma \cdot \Delta t_e)$$

* **Sin doble conteo:** las bajas/dudas/suspensiones ya absorbidas por $\delta_{\text{XI}}$ se excluyen automáticamente de $S_{\text{news}}$.
* **Dos horizontes discretos:** `T-24h` (previa con incertidumbre $p_i \in [0, 1]$) y `T-45m` (planilla oficial confirmada con $p_i \in \{0, 1\}$).
* **Calibración conservadora:** solo 2 hiperparámetros escalares $(\alpha_{\text{XI}}, \tau)$ optimizados fuera de muestra con penalización L2 hacia cero una vez acumulados $\ge 100$ partidos en *shadow mode*.

---

## 📡 Captura en *Shadow Mode* (RSS Automatizado)

Para eliminar el *data leakage* por artículos editados post-partido, la ingesta de noticias corre en modo *append-only* desde el día 1:

* **Disparador:** `cron-job.org` invoca el workflow [`.github/workflows/capture-rss.yml`](.github/workflows/capture-rss.yml) vía `workflow_dispatch`.
* **Almacenamiento desacoplado:** los artículos nuevos se congelan con `published_at_utc` y `fetched_at_utc` en la rama huérfana `data-shadow` (`rss/noticias_raw.jsonl`), manteniendo limpio el historial de `main`.
* **6 fuentes deportivas chilenas activas:** AlAireLibre, AS Chile Fútbol, La Tercera El Deportivo, RedGol, En Cancha y Emol Deportes.
* **Sincronización local:**

```bash
make pull-shadow-rss   # Descarga rss/noticias_raw.jsonl desde origin/data-shadow
make radar-dry-run     # Evalúa el pre-filtro local (~85%+ ahorro de llamadas LLM)
```

---

## 📊 Benchmark Baseline (Walk-Forward vs. Mercado *devig*)

Validación cronológica estrictamente fuera de muestra (`make benchmark` y `make benchmark-xg`) sobre **1.200 partidos** de Primera División de Chile descargados desde ESPN (`chi.1`, temporadas 2022–2026; **1.182/1.200** con cuotas de cierre 1X2 reales de ESPN Core vía `make backfill-odds`; evaluación en 960 partidos de 2023–2026, 942 con cuota de cierre, ventana expansiva y reentrenamiento semanal):

| Modelo | Partidos ($N$) | Log-Loss | Brier Score | RPS | Accuracy | $\Delta$ LL vs Uniforme | $\Delta$ LL vs Mercado |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dixon_coles_base` *(goles)* | 960 | 1.0369 | 0.6228 | 0.2250 | 47.7% | -0.0617 | +0.0260 |
| `dixon_coles_factores_cl` *(goles + estadio)* | 960 | 1.0364 | 0.6224 | 0.2248 | 47.4% | -0.0622 | +0.0257 |
| `dixon_coles_xg_075` *(xG + altitud bilateral + priors jerárquicos + L2 adaptativo + descanso/cierre)* | 960 | **1.0240** | **0.6137** | **0.2205** | **49.9%** | **-0.0746** | **+0.0145** |
| `uniforme_1x2` | 960 | 1.0986 | 0.6667 | 0.2408 | 46.3% | +0.0000 | N/A |
| `mercado_devig_potencia` *(familias deduplicadas)* | 942 | **1.0108** | **0.6047** | **0.2156** | **51.3%** | -0.0878 | +0.0000 |
| `mercado_devig_proporcional` *(familias deduplicadas)* | 942 | 1.0124 | 0.6059 | 0.2160 | 51.3% | -0.0862 | +0.0016 |

> *Lectura empírica:* combinar mezcla xG-proxy por tiros (`peso_xg=0.75`), altitud bilateral (choque de altura y bajada al llano en $\lambda_H$ y $\lambda_A$), localía prestada, priors jerárquicos (`prior_grande=+0.18`, `prior_ascendido=-0.15`), L2 adaptativo por muestra efectiva (`l2_reg=2.5`), congestión de descanso ($\le 4.5$ días) e incentivos en cierre de torneo (fechas 27–30) redujo el Log-Loss OOS de `1.0489` → `1.0364` → `1.0262` → **`1.0240`**. Además, deduplicar clones regionales de casas de apuestas (`Caesars`, `DraftKings`) afinó el benchmark de mercado de `1.0127` → **`1.0108`**.

---

## 📁 Estructura del repositorio

```text
futbol-cl-intel/
├── .github/workflows/
│   ├── ci.yml                  # CI: ruff lint/format + pytest con uv
│   ├── capture-rss.yml         # Captura RSS append-only hacia rama data-shadow
│   ├── extract-news.yml        # Extracción LLM incremental encadenada a capture-rss
│   ├── freeze-snapshots.yml    # Congelamiento automático de snapshots T-24h / T-45m
│   └── radar-report.yml        # Boletín pre-fecha MD/HTML en Step Summary, data-shadow e Issue
├── docs/
│   ├── IDEA_PROYECTO.md        # Fuente de verdad de arquitectura y matemática
│   └── ROADMAP.md              # Plan operativo por fases y sesiones de trabajo
├── data/                       # Datos locales (ignorados en Git)
│   ├── raw/
│   │   ├── espn/               # Caché histórico ESPN chi.1 (2022–2026)
│   │   └── rss/                # Copia local de noticias_raw.jsonl (data-shadow)
│   ├── interim/                # Eventos NewsEvent extraídos y deduplicados
│   └── processed/              # MatchSnapshot inmutables (T-24h / T-45m)
├── src/
│   ├── ingesta/
│   │   ├── catalogo.py         # 26 clubes chilenos, alias, altitud y superficie
│   │   ├── stats.py            # Conector ESPN chi.1 (histórico, fixtures, planillas) + CSV
│   │   ├── odds.py             # Cuotas 1X2 pre-partido y de cierre (The Odds API + ESPN Core)
│   │   └── rss.py              # Colector RSS multi-fuente + JSONL append-only
│   ├── noticias/
│   │   ├── schemas.py          # Contratos Pydantic NewsEvent y taxonomía discreta
│   │   ├── deduplicador.py     # Similitud semántica y fusión de fuentes (c_e = 1)
│   │   └── extractor.py        # Pre-filtro determinista + extractor LLM estructurado
│   ├── features/
│   │   ├── schemas.py          # Contrato MatchSnapshot y horizontes T-24h / T-45m
│   │   ├── delta_xi.py         # Cálculo de δ_XI (probabilístico y planilla oficial)
│   │   ├── store.py            # TemporalFeatureStore inmutable anti-leakage
│   │   ├── shadow_mode.py      # Orquestador end-to-end de snapshots pre-partido
│   │   └── runner.py           # CLI automático de ventanas T-24h / T-45m + JSONL shadow
│   ├── modelo/
│   │   ├── dixon_coles.py      # Modelo baseline Dixon-Coles MLE + factores CL
│   │   └── ajuste.py           # Ajuste log-lineal tanh + matriz Poisson bivariada
│   ├── evaluacion/
│   │   ├── metricas.py         # Log-Loss, Brier, RPS y devig 1X2 (potencia/prop.)
│   │   ├── validacion.py       # Validación walk-forward cronológica y ablación base
│   │   └── calibracion.py      # Calibración regularizada L2 (α_XI, τ) y ablación multimodal
│   └── reportes/
│       └── radar.py            # Producto 1: boletín pre-fecha MD/HTML + asimetría mediática
├── tests/                      # 16 módulos de pruebas unitarias e integración
├── Makefile                    # Atajos de desarrollo, benchmark y captura RSS
├── pyproject.toml              # Dependencias y configuración (uv, pytest, ruff)
└── .env.example                # Plantilla de credenciales locales
```

---

## 🚀 Inicio rápido

Requisitos: **Python 3.11+** y **[`uv`](https://docs.astral.sh/uv/)**.

```bash
# 1. Instalar dependencias y crear entorno virtual (.venv)
uv sync

# 2. Verificar calidad de código y suite completa de tests
make check
```

### Comandos disponibles (`Makefile`)

| Comando | Descripción |
| --- | --- |
| `make sync` | Sincroniza dependencias con `uv sync` |
| `make test` | Ejecuta la suite completa de tests (`pytest -v`) |
| `make lint` | Verifica lint y formato con `ruff` |
| `make format` | Formatea código y aplica correcciones automáticas de `ruff` |
| `make check` | Ejecuta `lint` + `test` |
| `make benchmark` | Corre validación *walk-forward* y ablación baseline (2022–2026) con cuotas *devig* |
| `make benchmark-xg` | Corre validación *walk-forward* xG-blended + factores locales + prior ascendidos |
| `make build-squads` | Descarga/consolida planteles ESPN y genera `data/processed/planteles_xi.json` (`δ_XI`) |
| `make backfill-odds` | Descarga incremental de cuotas de cierre 1X2 históricas (2022–2026) desde ESPN Core |
| `make fetch-odds` | Consulta cuotas 1X2 en vivo para próximos partidos (The Odds API → ESPN Core) |
| `make eval-multimodal` | Ejecuta ablación multimodal (`Baseline` vs `T-24h` vs `T-45m` vs mercado *devig*) |
| `make capture-rss` | Captura local *append-only* de los 6 feeds RSS chilenos |
| `make pull-shadow-rss` | Sincroniza `data/raw/rss/noticias_raw.jsonl` desde `origin/data-shadow` |
| `make pull-shadow-all` | Sincroniza RSS, eventos deduplicados, cursor y snapshots/predicciones desde `origin/data-shadow` |
| `make radar-dry-run` | Ejecuta el pre-filtro local y cursor en modo lectura sin consumir tokens LLM |
| `make extract-news` | Ejecuta la extracción LLM incremental sobre artículos pendientes |
| `make freeze-snapshots-dry-run` | Simula el orquestador de snapshots `T-24h` / `T-45m` sin escribir en disco |
| `make freeze-snapshots` | Ejecuta el orquestador y congela snapshots inmutables + predicciones *shadow* |
| `make radar-report` | Genera el boletín pre-fecha en Markdown y HTML (`data/reports/radar_latest.*`) |
| `make clean` | Limpia cachés temporales de `pytest` y `ruff` |

### Configuración de entorno (opcional para extracción LLM)

Copia `.env.example` a `.env` para habilitar la extracción estructurada con **cadena automática de fallback multi-modelo** entre proveedores gratuitos o comerciales (`groq` → `gemini` → `openrouter` → `nvidia` → `cerebras` → `mistral` → `github` → `openai`):

```bash
cp .env.example .env
# Completa una o más API keys (ej. GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, NVIDIA_API_KEY)
make extract-news
```

### Ejemplo mínimo de uso en Python

```python
from datetime import UTC, datetime

from features.schemas import HorizonteSnapshot, MatchSnapshot
from modelo.ajuste import ajustar_snapshot, calcular_matriz_poisson

snapshot = MatchSnapshot(
    match_id="CL-2026-F08-CC-UCH",
    horizonte=HorizonteSnapshot.T_45M,
    cutoff_ts=datetime(2026, 4, 10, 17, 15, tzinfo=UTC),
    kickoff_ts=datetime(2026, 4, 10, 18, 0, tzinfo=UTC),
    lambda_h_base=1.55,
    lambda_a_base=1.15,
    delta_xi_h_of=-0.10,
    delta_xi_a_def=-0.05,
    s_news_h=-0.50,
    s_news_a=0.0,
)

tasas = ajustar_snapshot(snapshot, tau=0.12)
res = calcular_matriz_poisson(tasas.lambda_h_adj, tasas.lambda_a_adj)

print(f"1X2: Local={res.prob_local:.3f}, Empate={res.prob_empate:.3f}, Visita={res.prob_visita:.3f}")
print(f"Marcador más probable: {res.marcador_mas_probable} ({res.prob_marcador_mas_probable:.3f})")
```

---

## 🗺️ Hoja de ruta

### Ingeniería del pipeline (Core)

| Vía | Alcance | Estado |
| --- | --- | --- |
| **Base** | Estructura modular (`uv`), contratos Pydantic (`NewsEvent`, `MatchSnapshot`), ajuste `tanh` + matriz Poisson, CI y tests | ✅ Completado |
| **Vía A** | Catálogo canónico (26 clubes), conector histórico ESPN (`chi.1`) + CSV, métricas 1X2 + *devig*, Dixon-Coles MLE y *walk-forward* (`make benchmark`) | ✅ Completado |
| **Vía B** | Capturador RSS *append-only* (6 medios), pre-filtro local + extractor LLM estructurado, deduplicador con fusión de fuentes (`c_e = 1`) y `TemporalFeatureStore` | ✅ Completado |
| **Vía C** | Cálculo de $\delta_{\text{XI}}$ (`T-24h` / `T-45m`), orquestador *shadow mode* sin doble conteo, calibración L2 de $(\alpha_{\text{XI}}, \tau)$ y ablación multimodal | ✅ Completado |

### Operación en vivo y próximos hitos

> 📋 Checklist detallado por sesión de trabajo disponible en [`docs/ROADMAP.md`](docs/ROADMAP.md).

| Hito | Descripción | Estado |
| --- | --- | --- |
| **Captura RSS automatizada** | Cron vía `cron-job.org` → GitHub Actions (`capture-rss.yml`) → rama huérfana `data-shadow` | ✅ En operación |
| **Extracción LLM incremental** | Workflow encadenado (`extract-news.yml`) con cursor `extractor_state.json`, pre-filtro afinado y cadena fallback multi-proveedor (`groq` → `gemini` → `openrouter` → `nvidia`) | ✅ En operación |
| **Orquestación de fixtures y cortes** | Runner CLI (`features.runner`) + workflow (`freeze-snapshots.yml`) para congelar automáticamente snapshots `T-24h` y `T-45m` con planillas ESPN `summary` | ✅ Implementado (listo para fecha 2027) |
| **Datos de jugadores (`δ_XI`) y xG** | Conector de métricas individuales por 90 min (`ingesta.jugadores`, `features.planteles`), reemplazo real en `T-45m`, expiración en `T-24h` y baseline xG-blended validado (`LL=1.0262`) | ✅ Completado |
| **Cuotas de cierre 1X2** | Conectores pre-partido e históricos (`ingesta.odds`: The Odds API + ESPN Core), congelamiento en `cuotas_shadow.jsonl`, cruce en `calibracion.py` y benchmark real (`1.182/1.200` partidos 2022–2026) | ✅ Completado |
| **Radar de inteligencia (Producto 1)** | Boletín pre-fecha MD/HTML (`reportes.radar` + `radar-report.yml`) con alertas confirmadas (`c_e = 1`), rumores aparte, 1X2 base vs. ajustada y diagnóstico de asimetría mediática | ✅ Completado |
| **Calibración empírica L2** | Acumular $\ge 100$ partidos en *shadow mode* y ejecutar ablación multimodal real (`Baseline` vs `T-24h` vs `T-45m` vs mercado) | ⏳ Pendiente |
