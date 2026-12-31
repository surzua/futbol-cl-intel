# ⚽ futbol-cl-intel

[![CI](https://github.com/surzua/futbol-cl-intel/actions/workflows/ci.yml/badge.svg)](https://github.com/surzua/futbol-cl-intel/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://docs.astral.sh/ruff/)

Pipeline multimodal *end-to-end* de **inteligencia deportiva** y **predicción probabilística** para la **Primera División de Chile**.

> 📖 La arquitectura, supuestos del dominio y restricciones matemáticas completas están documentadas en [`docs/IDEA_PROYECTO.md`](docs/IDEA_PROYECTO.md).

---

## 🎯 Principios de diseño

El proyecto separa explícitamente dos productos para evitar *overfitting* y *data leakage* en un torneo de muestra pequeña (~240 partidos por temporada):

1. **Radar de inteligencia deportiva:** monitoreo estructurado pre-partido (bajas físicas, suspensiones, rotaciones por copa, cambios de DT y conflictos institucionales) validado con filtro anti-humo ($\ge 2$ fuentes independientes o fuente oficial).
2. **Motor probabilístico conservador:** modelo base estadístico (Dixon-Coles con factores locales chilenos) ajustado mediante una **fórmula log-lineal acotada**, sin entrenar ML directamente sobre texto ni análisis de sentimiento genérico.

---

## 🏗️ Arquitectura del pipeline

```mermaid
flowchart LR
    A["1. Ingesta<br/>src/ingesta/"] --> B["2. Radar Noticias<br/>src/noticias/"]
    A --> C["3. Feature Store Temporal<br/>src/features/<br/>(Cutoffs T-24h / T-45m)"]
    B -- "NewsEvent (c_e ∈ {0,1})" --> C
    C -- "MatchSnapshot inmutable" --> D["4. Modelo Híbrido<br/>src/modelo/<br/>(Dixon-Coles + tanh)"]
    D -- "Matriz Poisson & 1X2" --> E["5. Evaluación<br/>src/evaluacion/<br/>(Log-Loss, Brier, Walk-forward)"]
```

### Ajuste log-lineal acotado (Sección 4)

Las tasas base de goles esperados ($\lambda_H^{\text{base}}, \lambda_A^{\text{base}}$) se ajustan en escala logarítmica con techo estricto $\pm\tau$ para la señal de noticias:

$$\ln(\lambda_H^{\text{adj}}) = \ln(\lambda_H^{\text{base}}) + \alpha_{\text{XI}} \cdot \left(\delta_{\text{XI}, H}^{\text{of}} - \delta_{\text{XI}, A}^{\text{def}}\right) + \tau \cdot \tanh\!\left(\frac{S_{\text{news}, H}}{\kappa}\right)$$

$$S_{\text{news}, H} = \sum_{e:\, t_e \le t_{\text{cutoff}}} w_{\text{cat}(e)} \cdot c_e \cdot \exp(-\gamma \cdot \Delta t_e)$$

---

## 📁 Estructura del repositorio

```text
futbol-cl-intel/
├── .github/workflows/ci.yml    # CI: lint, formato y tests con uv
├── docs/
│   └── IDEA_PROYECTO.md        # Fuente de verdad de arquitectura y matemática
├── data/                       # Datos locales (ignorados en Git)
│   ├── raw/                    # Datos crudos de ingesta
│   ├── interim/                # Eventos normalizados y deduplicados
│   └── processed/              # Snapshots inmutables (T-24h / T-45m)
├── src/
│   ├── ingesta/                # Conectores de stats y feeds RSS
│   ├── noticias/               # Contratos NewsEvent, deduplicación y extractor LLM
│   ├── features/               # MatchSnapshot, feature store temporal y cálculo δ_XI
│   ├── modelo/                 # Baseline Dixon-Coles y ajuste log-lineal + Poisson
│   └── evaluacion/             # Log-Loss, Brier Score, walk-forward y ablación
├── tests/
│   └── test_ajuste.py          # Pruebas unitarias de techo ±τ, 1X2 = 1.0 y contratos
├── Makefile                    # Comandos frecuentes de desarrollo
├── pyproject.toml              # Dependencias y configuración (uv, pytest, ruff)
└── .env.example                # Plantilla de variables de entorno
```

---

## 🚀 Inicio rápido

Requisitos: **Python 3.11+** y **[`uv`](https://docs.astral.sh/uv/)**.

```bash
# 1. Instalar dependencias y crear entorno virtual (.venv)
uv sync

# 2. Ejecutar suite de tests
uv run pytest -v

# 3. Verificar lint y formato
uv run ruff check src tests
uv run ruff format --check src tests
```

También puedes usar el `Makefile` incluido:

```bash
make sync         # uv sync
make test         # uv run pytest -v
make lint         # ruff check + ruff format --check
make format       # ruff format + ruff check --fix
make check        # lint + test
make benchmark      # walk-forward y ablación baseline en Primera División CL
make capture-rss    # captura append-only de feeds RSS deportivos chilenos
make radar-dry-run  # pre-filtro local de relevancia sobre noticias crudas sin gastar LLM
```

### Ejemplo mínimo de uso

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

| Vía | Alcance | Estado |
| --- | --- | --- |
| **Base** | Estructura modular (`uv`), contratos Pydantic (`NewsEvent`, `MatchSnapshot`), ajuste `tanh` + matriz Poisson y tests | ✅ Completado |
| **Vía A** | Catálogo canónico, conector histórico ESPN (`chi.1`) + CSV, métricas 1X2 + *devig*, Dixon-Coles MLE y validación *walk-forward* con ablación (`make benchmark`) | ✅ Completado |
| **Vía B** | Capturador RSS append-only (`make capture-rss`), pre-filtro + extractor LLM estructurado, deduplicación con fusión de fuentes (`c_e = 1`) y `TemporalFeatureStore` inmutable | ✅ Completado |
| **Vía C** | Cálculo de $\delta_{\text{XI}}$ (`T-24h` / `T-45m`), orquestador *shadow mode* sin doble conteo, calibración regularizada L2 de $(\alpha_{\text{XI}}, \tau)$ y ablación multimodal (`Baseline` vs `T-24h` vs `T-45m` vs mercado *devig*) | ✅ Completado |
