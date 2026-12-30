# Inteligencia y Predicción para el Fútbol Chileno (Pipeline Multimodal)

## 1. Visión y objetivo del proyecto

Construir un sistema de ciencia de datos *end-to-end* para monitorear la Primera División de Chile que integre tres capas de información:

1. **Histórico y rendimiento de equipos** (resultados, xG/xGA, factores estructurales locales).
2. **Rendimiento individual por jugador** condensado en la fuerza del XI esperado frente al XI habitual.
3. **Señales de noticias en tiempo real** (lesiones, suspensiones, rotaciones, cambios de DT, conflictos institucionales) extraídas mediante LLM con salida estructurada.

### Principio rector
Separar dos objetivos desde el inicio:
* **Radar de inteligencia deportiva:** 100% factible y de alto valor inmediato (monitoreo centralizado y alertas pre-partido).
* **Predicción probabilística de resultados:** se aborda con un enfoque conservador y regularizado, **sin entrenar modelos de Machine Learning sobre las noticias directamente**, para evitar *overfitting* y *data leakage*.

---

## 2. Restricciones reales del dominio (Fútbol Chileno)

1. **Tamaño de muestra pequeño y alta entropía:** 16 equipos y ~240 partidos por temporada. Mezclar features de equipo, 22 jugadores y embeddings de noticias en un clasificador estándar (LightGBM/NN) sobreajusta rápidamente.
2. **Riesgo de *data leakage* en *backtesting* con noticias:** hacer *scraping* retrospectivo de artículos antiguos contamina el entrenamiento porque muchos se editan post-partido o narran el resultado. Las noticias solo son válidas con *timestamp* real previo al encuentro (*shadow mode* hacia adelante).
3. **Asimetría mediática:** Colo-Colo, Universidad de Chile y Universidad Católica concentran la gran mayoría de la cobertura. Usar volumen de menciones o sentimiento crudo termina siendo un *proxy* de popularidad del club, no de rendimiento.
4. **Desfase de la planilla confirmada:** las alineaciones oficiales se conocen ~45–60 min antes del pitazo inicial; antes de eso se trabaja con un XI probable con incertidumbre.

---

## 3. Arquitectura del pipeline (5 etapas)

1. **Ingesta Estructurada (`ingesta_stats`)**
   * **Fuentes:** API-Football, FootyStats, FBref.
   * **Datos:** resultados históricos, xG/xGA por partido, estadísticas por jugador (métricas por 90 min).
   * **Factores estructurales de Chile:** altitud (El Salvador, Calama), superficie sintética (ej. La Calera, La Florida), descanso y viajes/desgaste por copas internacionales.
   * **Stack sugerido:** Python, Polars/Pandas, DuckDB/Parquet.
   * **Riesgo crítico:** cambios de nombres de jugadores y falta de datos en equipos recién ascendidos.

2. **Radar de Noticias y LLM (`radar_noticias`)**
   * **Fuentes:** feeds RSS y portales chilenos (AlAireLibre, Emol Deportes, RedGol, En Cancha) + seguimiento de reportes partidarios previos a la fecha.
   * **Transformaciones:** deduplicación por similitud semántica y extracción con LLM a JSON estricto (Pydantic). **Nunca** análisis de sentimiento genérico ni *clickbait*.
   * **Taxonomía de eventos discretos:**
     * *Baja o duda física:* jugador específico, lesión muscular vs. golpe, probabilidad de jugar.
     * *Suspensión disciplinaria:* acumulación de amarillas o roja directa.
     * *Rotación por copa:* declaración del DT de guardar titulares.
     * *Cambio de DT / interinato:* despido reciente o debut de cuerpo técnico.
     * *Conflicto institucional:* sueldos impagos, quiebre de camarín (validado en al menos 2 fuentes independientes).
   * **Riesgo crítico:** sesgo de cobertura hacia los 3 clubes grandes.

3. **Feature Store Temporal (`feature_store`)**
   * **Función:** unir métricas móviles de equipo/jugador con eventos JSON bajo un corte temporal estricto (`cutoff` obligatorio).
   * **Transformaciones:** cálculo de "Fuerza del XI Esperado vs. XI Habitual" y persistencia de *snapshots* inmutables (`T-24h` y `T-45m`).
   * **Riesgo crítico:** *data leakage* por artículos editados post-partido.

4. **Modelo Híbrido Probabilístico (`modelo_hibrido`)**
   * **Ancla estadística:** Dixon-Coles (Poisson bivariado con decaimiento temporal y corrección de empates) o Elo/Glicko-2 alimentado por xG/xGA + factores locales chilenos.
   * **Ajuste externo:** fórmula log-lineal acotada sobre las tasas de goles esperados ($\lambda_H, \lambda_A$) — no se tocan las probabilidades 1X2 directamente.

5. **Calibración y Benchmark (`calibracion`)**
   * **Métricas:** Log-Loss y Brier Score sobre probabilidades calibradas (evitar *accuracy* simple).
   * **Evaluación:** validación *walk-forward* y pruebas de ablación (`Baseline` vs. `T-24h` vs. `T-45m`).
   * **Benchmark duro:** probabilidades implícitas de casas de apuestas sin margen (*vig removed*).

---

## 4. Formulación matemática del ajuste (sin ML sobre noticias)

En lugar de sumar/restar puntos a las probabilidades 1X2, el ajuste se aplica de forma multiplicativa en la escala logarítmica de las tasas de goles esperados ($\lambda_H, \lambda_A$):

$$\ln(\lambda_H^{\text{adj}}) = \ln(\lambda_H^{\text{base}}) + \delta_{\text{XI}, H}^{\text{of}} - \delta_{\text{XI}, A}^{\text{def}} + \tau \cdot \tanh\!\left(\frac{S_{\text{news}, H}}{\kappa}\right)$$

*(Análogo para $\lambda_A^{\text{adj}}$).*

### Desglose de términos

* **$\lambda_H^{\text{base}}$ (ancla estadística):** proviene del modelo base de equipos (Dixon-Coles / Elo con xG). Concentra el ~85%–90% del poder predictivo.
* **$\delta_{\text{XI}}$ (impacto cuantitativo de bajas y rotaciones):**
  $$\delta_{\text{XI}, H}^{\text{of}} = -\sum_{i \in \text{XI habitual}} p_i \cdot \left(v_i^{\text{of}} - v_{\text{reemplazo}(i)}^{\text{of}}\right)$$
  * $p_i \in [0, 1]$: probabilidad de ausencia (ej. descartado = $1.0$, duda = $0.5$, probable = $0.15$).
  * $v_i$: métrica móvil regularizada de contribución ofensiva o defensiva por 90 minutos (ej. xG + xA por 90 o *rating* ajustado).
* **$S_{\text{news}, H}$ (score de señales blandas):**
  $$S_{\text{news}, H} = \sum_{e} w_{\text{cat}(e)} \cdot c_e \cdot \exp(-\gamma \cdot \Delta t_e)$$
  * $w_{\text{cat}(e)}$: peso fijo inicial por categoría de evento.
  * $c_e \in \{0, 1\}$: filtro anti-humo ($1$ solo si se confirma en ≥ 2 fuentes independientes o conferencia oficial).
  * $\exp(-\gamma \cdot \Delta t_e)$: decaimiento exponencial según las horas transcurridas desde el evento.
* **$\tau \cdot \tanh(S / \kappa)$ (candado anti-ruido):** garantiza rendimientos decrecientes y un techo estricto. Por ejemplo, $\tau = 0.12$ limita el ajuste máximo a ~$\pm 12\%$ sobre $\lambda$, evitando que una semana con muchos titulares negativos sobre un mismo conflicto sobrerreaccione el modelo.

### Calibración con pocos datos
1. Arrancar con *priors* conservadores definidos por dominio ($\tau \approx 0.10$–$0.12$).
2. Recién tras acumular **100–150 partidos en *shadow mode***, optimizar solo 2–3 hiperparámetros escalares ($\alpha_{\text{XI}}$ y $\tau$) minimizando Log-Loss fuera de muestra con validación *walk-forward* y penalización L2 hacia cero.

---

## 5. Estrategia de horizontes temporales

No entrenar modelos distintos por ventana horaria. Usar **un único motor probabilístico que actualiza su estado** en dos cortes discretos:

* **`T-24h` a `T-12h` (Snapshot 1 — Previa):** las noticias operan con incertidumbre ($p_i$ fraccionario). Sirve para monitoreo semanal y detección temprana.
* **`T-60m` a `T-45m` (Snapshot 2 — Planilla oficial):** colapsa la incertidumbre del XI ($p_i \in \{0, 1\}$). Es el hito principal para evaluar precisión.
* **Qué omitir en Fase 1:**
  * `T-30m` como cron fijo (redundante; mejor disparar el recálculo por evento al salir la planilla oficial).
  * Cálculo *in-play* (en vivo): requiere otro modelo matemático (procesos de Poisson no homogéneos / Markov sensibles al *game state*) y feeds de baja latencia; queda para una eventual Fase 2.

---

## 6. Hoja de ruta de implementación (2 velocidades)

1. **Vía A — Modelo base histórico (validable hacia atrás):**
   * Ingesta de temporadas pasadas (resultados + xG/xGA + factores locales).
   * Implementación de Dixon-Coles con decaimiento temporal y validación *walk-forward*.
2. **Vía B — Radar de noticias en *shadow mode* (hacia adelante):**
   * Ingesta RSS + extractor LLM con esquema Pydantic estricto + deduplicación.
   * Guardado de eventos y predicciones en *snapshots* (`T-24h` y `T-45m`) con *timestamp* real desde el día 1.
3. **Vía C — Integración y ablación:**
   * Cálculo de $\delta_{\text{XI}}$ y $S_{\text{news}}$ sobre el modelo base.
   * Comparación de Log-Loss y Brier Score entre `Baseline`, `T-24h`, `T-45m` y cuotas de cierre sin margen.