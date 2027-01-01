# 🗺️ Roadmap de Trabajo — `futbol-cl-intel`

Plan operativo para llevar el pipeline desde el **core implementado + captura RSS activa** hasta un sistema *end-to-end* en producción en *shadow mode* (acumulando snapshots reales `T-24h` y `T-45m`, alertas pre-fecha y benchmark contra cuotas de cierre).

> 📖 Arquitectura y matemática base: [`docs/IDEA_PROYECTO.md`](IDEA_PROYECTO.md)

---

## ✅ Línea base completada

Antes de iniciar las fases operativas siguientes, el proyecto ya cuenta con:

* **Vías A, B y C implementadas y probadas** (`165 tests`, `ruff` limpio, CI en `.github/workflows/ci.yml`).
* **Baseline walk-forward validado** sobre 1.200 partidos ESPN `chi.1` (2022–2026; Log-Loss **`1.0240`** con xG-blended + altitud bilateral + localía prestada + priors jerárquicos + L2 adaptativo + descanso/incentivos de cierre vs uniforme `1.0986` y mercado *devig* con familias deduplicadas **`1.0108`**).
* **Captura RSS *shadow mode* en operación:** `cron-job.org` → `.github/workflows/capture-rss.yml` → rama huérfana *append-only* `data-shadow` (`rss/noticias_raw.jsonl`, 6 medios chilenos).

---

## 🔄 Fases pendientes (por sesiones de trabajo)

### Fase 1 — Extractor LLM incremental y limpieza del pre-filtro *(✅ Completada)*

**Objetivo:** transformar las noticias crudas acumuladas en `data-shadow` en eventos estructurados y deduplicados (`NewsEvent`, `c_e ∈ {0, 1}`) sin reprocesar artículos ya evaluados ni gastar tokens en notas viejas.

* **Prerrequisitos:** definir proveedor y modelo económico con salida JSON estructurada (`LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL` en `.env` local y GitHub Secrets).
* **Tareas:**
  * [x] Agregar filtro de antigüedad máxima en `src/noticias/extractor.py` (ej. descartar notas con `published_at_utc` mayor a 14 días respecto a `fetched_at_utc`, para evitar artículos históricos antiguos captados por RSS).
  * [x] Afinar `_KEYWORDS_SENAL_RE` en `src/noticias/extractor.py` para reducir falsos positivos evidentes (p. ej. notas de mercado/fichajes o crónicas históricas) manteniendo alto *recall*.
  * [x] Implementar estado incremental de procesamiento (`processed_item_ids` / cursor persistido) para procesar únicamente artículos nuevos desde `noticias_raw.jsonl` y fusionar eventos nuevos con la ventana reciente de `eventos_deduplicados.jsonl` (72h).
  * [x] Agregar tests unitarios para el cursor incremental y el filtro de antigüedad en `tests/test_extractor.py`.
  * [x] Crear workflow o paso automatizado (en `.github/workflows/`) que ejecute la extracción incremental y persista `interim/eventos_deduplicados.jsonl` en la rama `data-shadow`.
  * [x] Agregar atajo `make pull-shadow-all` (o ampliar `make pull-shadow-rss`) en `Makefile` para traer noticias crudas + eventos deduplicados en local.
  * [x] Implementar cadena de fallback multi-proveedor / multi-modelo (`FallbackLLMClient`) con *circuit breaker*, header `User-Agent`, `thinkingBudget=0` en Gemini y recorte de resúmenes largos (`MAX_RESUMEN_PROMPT_CHARS=1500`) para operar sobre *free tiers* (`groq`, `gemini`, `openrouter`, `nvidia`, `cerebras`, `mistral`, `github`).
  * [x] Cargar las API keys en GitHub Repository Secrets (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `NVIDIA_API_KEY`), subir a `main` y verificar la primera corrida automatizada en `data-shadow`.
* **Criterio de terminado:** tras correr el extractor sobre `data-shadow`, `eventos_deduplicados.jsonl` contiene `NewsEvent` válidos con trazabilidad de fuentes, una segunda ejecución sobre los mismos artículos realiza `0` llamadas al LLM, y se observan eventos confirmados (`c_e = 1`) reales.

---

### Fase 2 — Orquestador de calendario y congelamiento automático de snapshots (`T-24h` / `T-45m`) *(✅ Implementada — lista para primera fecha en vivo)*

**Objetivo:** empezar a acumular los 100–150 partidos reales en *shadow mode* con cortes estrictos anti-*leakage* (`T-24h` y `T-45m`).

* **Prerrequisitos:** Fase 1 operativa (o al menos eventos `NewsEvent` disponibles; si aún no existe Fase 3, $\delta_{\text{XI}}$ arranca en `0.0` y se va enriqueciendo después).
* **Tareas:**
  * [x] Extender `src/ingesta/stats.py` para consultar **próximos fixtures programados** (`PartidoProgramado`, `kickoff_ts` en UTC, local y visita normalizados contra `ingesta.catalogo`) además de partidos finalizados.
  * [x] Verificar y conectar la lectura de **alineaciones oficiales confirmadas** (~45–60 min antes del pitazo) desde el endpoint `summary` (`rosters`) de ESPN `chi.1` (`AlineacionPartido`, `fetch_lineup`).
  * [x] Crear un runner CLI (`src/features/runner.py`) que:
    * Actualice partidos finalizados de la temporada en curso (`fecha_utc < ahora_utc`) y reentrene `DixonColesModel` cuando existan snapshots pendientes.
    * Detecte partidos que entren en ventana `T-24h` (12h–26h antes del kickoff) y congele su `MatchSnapshot` en `TemporalFeatureStore` si no existe aún.
    * Detecte partidos en ventana `T-45m` (15m–75m antes del kickoff), difiera el corte mientras falte tiempo suficiente y aún no se publique la planilla oficial (`esperar_planilla_hasta_min=35m`), y congele el snapshot final + predicción *append-only* (`processed/predicciones_shadow.jsonl`).
  * [x] Automatizar el runner vía GitHub Actions (`.github/workflows/freeze-snapshots.yml`, disparado por `workflow_dispatch` / `cron-job.org` y encadenado a `Extract News`) persistiendo `processed/snapshots/` y `processed/predicciones_shadow.jsonl` en la rama `data-shadow`, más atajos `make freeze-snapshots` y `make freeze-snapshots-dry-run`.
  * [x] Agregar pruebas de integración para selección de ventanas temporales, espera/fallback de planillas, anti-*leakage* e idempotencia (`tests/test_runner.py` y `tests/test_stats.py`).
* **Criterio de terminado:** al menos una fecha completa de Primera División queda registrada automáticamente en `data-shadow` con snapshots inmutables `T-24h` y `T-45m` generados antes de cada `kickoff_ts` *(pendiente únicamente de verificación en vivo al iniciar el fixture 2027)*.

---

### Fase 3 — Producto 1: Radar de Inteligencia Deportiva pre-fecha *(✅ Completada)*

**Objetivo:** materializar el primer producto del proyecto (útil desde el día 1, incluso antes de calibrar el modelo multimodal) con reportes claros y accionables por fecha.

* **Prerrequisitos:** Fases 1 y 2 funcionando (o Fase 1 como versión mínima del radar de noticias).
* **Tareas:**
  * [x] Crear un generador de reporte pre-fecha (`src/reportes/radar.py`) en Markdown y HTML autocontenido que resuma por partido:
    * Eventos confirmados (`c_e = 1`) y rumores no confirmados (`c_e = 0`, marcados aparte) agrupados por club y categoría, más sección de actualidad de clubes fuera de ventana de partido.
    * Probabilidades 1X2 base (`Dixon-Coles`) vs. ajustadas (`T-24h` / `T-45m`), $\Delta$ en puntos porcentuales y marcador más probable.
    * Diagnóstico cuantitativo de asimetría mediática (cobertura de los 3 grandes vs. resto de la liga, desglosado por club y categoría).
  * [x] Definir canal de entrega automática (`.github/workflows/radar-report.yml`, encadenado a `Freeze Snapshots` y ejecutable manualmente vía `workflow_dispatch`): publica el boletín en GitHub Step Summary, persiste `reports/radar_latest.md`, `reports/radar_latest.html` y archivo fechado `reports/radar_YYYY-MM-DD.md` en `data-shadow`, y permite publicar/actualizar un GitHub Issue etiquetado (`publish_issue=true`).
  * [x] Añadir comando `make radar-report` en `Makefile` (y sincronización en `make pull-shadow-all`) + tests unitarios e integración en `tests/test_radar.py`.
* **Criterio de terminado:** cada fecha genera automáticamente un boletín legible previo a los partidos sin intervención manual.

---

### Fase 4 — Conector de cuotas de cierre 1X2 (Benchmark duro del mercado) *(✅ Completada)*

**Objetivo:** habilitar la comparación real contra probabilidades implícitas del mercado sin margen (*vig removed*) en `make benchmark` y en la ablación multimodal.

* **Prerrequisitos:** elegir fuente de cuotas (The Odds API free tier + fallback gratuito sin API key a ESPN Core `soccer/chi.1`).
* **Tareas:**
  * [x] Implementar conector de cuotas 1X2 pre-partido en `src/ingesta/odds.py` (`TheOddsAPIConnector` para `soccer_chile_campeonato`, `ESPNOddsConnector` sin API key sobre ESPN Core y `FallbackOddsConnector`, normalizados a `match_id` / clubes canónicos y timestamp UTC).
  * [x] Congelar cuotas en los cortes `T-24h` y `T-45m` (cierre) junto a los snapshots en `data-shadow` (`processed/cuotas_shadow.jsonl` + metadatos en `processed/predicciones_shadow.jsonl`, cableados en `features.runner` y `.github/workflows/freeze-snapshots.yml`).
  * [x] Conectar las cuotas capturadas al flujo de `RegistroEvaluacionMultimodal` en `src/evaluacion/calibracion.py` (`construir_registros_evaluacion_multimodal`, reporte con `mercado_devig_potencia`/`mercado_devig_proporcional` y CLI `make eval-multimodal`).
  * [x] Enriquecer el dataset histórico 2022–2026 con cuotas de cierre reales desde ESPN Core (`make backfill-odds`: **1.182 / 1.200 partidos**, 98.5% cobertura) y activar `ΔLL vs Mercado` (`+0.0384` vs `mercado_devig_potencia` `1.0127`) en `make benchmark`.
* **Criterio de terminado:** las corridas de evaluación reportan `metricas_mercado_potencia` (`1.0127`), `metricas_mercado_proporcional` (`1.0146`) y `ΔLL vs Mercado` (`+0.0384`) con datos reales sobre 942 partidos fuera de muestra (2023–2026).

---

### Fase 5 — Métricas individuales por jugador (`δ_XI`) y xG/xGA *(✅ Completada)*

**Objetivo:** activar el término cuantitativo $\delta_{\text{XI}}$ en producción (actualmente soportado en código, pendiente de alimentación real de planteles) y evaluar si incorporar xG/xGA mejora el baseline.

* **Prerrequisitos:** evaluación de cobertura gratuita para Primera División de Chile resuelta con **ESPN (`site.api.espn.com` + `sports.core.api.espn.com`, sin API key)** para planteles/estadísticas individuales por 90 min y tiros por partido (99.9% cobertura 2022–2026), más soporte de importación CSV/JSONL para datos externos (FBref / API-Football / FootyStats).
* **Tareas:**
  * [x] Implementar `fetch_player_stats` (`src/ingesta/jugadores.py` + `ESPNChileConnector.fetch_player_stats`, cumpliendo `StatsConnector`) con normalización robusta de nombres compuestos (`normalizar_nombre_jugador` / `jugadores_coinciden`), caché local por temporada y consolidación de traspasos/ascensos (`consolidar_planteles_temporada`).
  * [x] Construir el pipeline de generación de `PerfilJugadorXI` por club (`src/features/planteles.py`, CLI `make build-squads`): identificación del XI habitual con cuotas posicionales mínimas (`1 G`, `>=3 D`, `>=2 M`, `>=1 F`), contracción empírica Bayesiana por 90 min en escala `ln(λ)` y perfil del reemplazo esperado por posición (`data/processed/planteles_xi.json`).
  * [x] Conectar los perfiles generados al orquestador `generar_y_congelar_snapshot` / `features.runner` (y `.github/workflows/freeze-snapshots.yml`) para que $\delta_{\text{XI}}$ opere en `T-24h` (fraccionario) y `T-45m` (binario con planilla confirmada y cruce exacto por `athlete_id`), exponiendo `δ_XI^of` y `δ_XI^def` en `reportes.radar`.
  * [x] Evaluar en *walk-forward* estricto (`2022–2026`, `make benchmark-xg`, 960 partidos fuera de muestra sin *leakage*) la mezcla de goles con xG/xGA (`DixonColesModel(..., peso_xg=...)` + `EstimadorXGPorTiros` calibrado en muestra): `peso_xg=0.75` reduce el Log-Loss de **`1.0369` → `1.0306`** (`-0.0063`), Brier `0.6228` → `0.6186`, RPS `0.2250` → `0.2229`, Accuracy `0.477` → `0.487` y recorta `ΔLL vs Mercado` de **`+0.0260` → `+0.0188`** (~28% menos brecha contra cuotas de cierre).
* **Criterio de terminado:** los snapshots congelados registran valores reales y auditables de `delta_xi_h_of`, `delta_xi_h_def`, `delta_xi_a_of`, `delta_xi_a_def` ante bajas confirmadas de titulares, y el baseline xG-blended queda validado fuera de muestra y activado en el workflow de *shadow mode*.

---

### Fase 6 — Observabilidad del *shadow mode* y Calibración empírica L2 *(Mediano plazo)*

**Objetivo:** asegurar la salud continua de los crons mientras se acumula muestra y, al superar el umbral estadístico, calibrar empíricamente el modelo multimodal.

* **Tareas de observabilidad (continuas):**
  * [x] Agregar chequeo de salud de feeds RSS en `.github/workflows/capture-rss.yml` (`--health-state shadow_data/rss/feed_health.json`, alertando en Step Summary si una fuente devuelve `0` ítems o error HTTP durante $\ge 3$ corridas seguidas) + filtrado de promos de apuestas y desambiguación de Everton.
  * [ ] Auditar periódicamente `src/ingesta/catalogo.py` al inicio de cada temporada (ascensos/descensos, cambios de estadio o césped sintético/natural).
  * [ ] Controlar el tamaño de la rama `data-shadow` (rotación o compresión anual si supera decenas de MB).
* **Tareas de calibración (al acumular $\ge 100$–$150$ partidos reales en *shadow mode*):**
  * [ ] Emparejar snapshots congelados (`T-24h` y `T-45m`) con resultados oficiales y cuotas de cierre en `RegistroEvaluacionMultimodal`.
  * [ ] Ejecutar `calibrar_walk_forward_multimodal` (`src/evaluacion/calibracion.py`) para optimizar $(\alpha_{\text{XI}}, \tau)$ con regularización L2 hacia cero.
  * [ ] Ejecutar `ejecutar_ablacion_multimodal` comparando `Baseline` vs `T-24h` vs `T-45m` vs mercado *devig* y documentar conclusiones (decidir si $\delta_{\text{XI}}$ y $S_{\text{news}}$ aportan mejora real fuera de muestra).
* **Criterio de terminado:** reporte empírico de ablación multimodal publicado con $\ge 100$ partidos fuera de muestra sin *leakage* y decisión fundada sobre los hiperparámetros de producción.

---

## ⚡ Guía rápida para retomar en la próxima sesión

```bash
# 1. Traer últimos artículos, eventos y snapshots desde data-shadow
make pull-shadow-all

# 2. Verificar salud del repo y tests
make check

# 3. Construir/refrescar planteles XI (δ_XI) y correr benchmark con mezcla xG vs mercado
make build-squads
make benchmark-xg

# 4. Generar el boletín pre-fecha en local (Markdown + HTML)
make radar-report
```

> **Siguiente paso recomendado:** subir Fase 5 a `main`, verificar en vivo los primeros snapshots `T-24h` / `T-45m` con `δ_XI` y `peso_xg=0.75` al arrancar el torneo 2027, y avanzar a **Fase 6** (observabilidad continua de feeds RSS, auditoría de catálogo y calibración empírica L2 al superar $\ge 100$–$150$ partidos).
