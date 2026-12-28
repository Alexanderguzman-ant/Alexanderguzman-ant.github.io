# People Analytics — Laboratorio Analítico y Dashboard Power BI (PBIP)

Proyecto de validación metodológica en **People Analytics** sobre una organización sintética chilena (`1.500` personas iniciales → **`1.695`** al cierre de `nov-2026`, `2.882` personas únicas, 6 áreas y 40 equipos) durante **60 meses (`dic-2021` a `nov-2026`, `seed = 42`)**, implementado en Power BI (`TMDL` + `PBIR`) con **7 páginas visibles + 5 páginas ocultas de pop-up explicativo (*Report Page Tooltips*)**:

1. **Resumen ejecutivo** — Evolución de dotación (`1.500 → 1.695`; renuncia anualizada 60m: `12,8 %`), ventana móvil 12m al cierre `nov-2026` (dotación promedio `1.695,8`; rotación voluntaria **`13,1 %`** con `222` renuncias vs involuntaria **`1,7 %`** con `29` despidos; rotación temprana `< 12m`: **`20,9 %`**), formación electiva 12m (`19,6 %` de participación y `7,69` h/persona) e indicadores del último mes (`nov-2026`: teletrabajo `51,1 %`, ausentismo excl. vacaciones `3,4 %`, engagement `65,4` pts).
2. **Rotación y dotación** — Puente contable exacto (blindado frente a filtros de cargo y antigüedad), tabla de vida sintética de período causa-específica con censura de despidos y resguardo de soporte muestral `n ≥ 10` por mes de antigüedad (`25,2 %` de las renuncias 12m ocurren en el primer año; antigüedad media al renunciar: `3,69` años), mapa de calor área × antigüedad (`n ≥ 20`), estacionalidad sobre 5 ciclos anuales y ranking de equipos.
3. **Formación** — Serie de horas obligatorias (hito normativo Ley Karin `ago–sep 2024` y ciclos de Seguridad) vs electivas, cobertura 12m (`332` personas distintas, `527` inscripciones, tasa de finalización `88,8 %`), inversión directa bruta **`$241,2M CLP`** (`$241.218.000`; `$142.242 CLP`/persona), sesgo de selección observable por nivel × antigüedad (`n ≥ 20`) y distinción explícita entre asociación descriptiva y causalidad.
4. **Efecto causal y ROI** — Diseño de cohorte *landmark* sobre todas las oportunidades elegibles (`1.859` iniciaciones tratadas y `69.793` controles en 48 cohortes; `StratifiedGroupKFold` por empleado, **DML/Hájek-AIPW** 3-fold con regularización L2 por CV en tratados [`C = 0,01`], efectos fijos de `equipo_id` que absorben apoyo de jefatura y estimación CATE por subgrupos mediante *scores* doblemente robustos; Chernozhukov et al., 2018; Kennedy, 2023):
   - **ATE contrafactual exacto del DGP a 12m** (con *crossover* natural y despido competitivo): **`−1,53 pp`** (`−1,531 pp`, EE `0,012`; heterogeneidad por nivel: `Analista Jr −1,94 pp`, `Analista −1,69 pp`, `Senior −1,10 pp`, `Jefatura −0,99 pp`).
   - **Sesgo por confusión no observada `U` y doble robustez (`Sensibilidad_U`, 20 réplicas CRN)**: en `seed = 42` (`U = 1,0×`), la ambición latente `U` sesga positivamente `AIPW` a `+1,64 pp` (IC 95 % `[−0,60; +3,89]`, no significativo); al apagar `U = 0`, `AIPW` (`−1,73 pp`) y `Regresión ajustada` (`−1,43 pp`) rodean el `−1,53 pp` verdadero (mientras `Ingenuo` sesga a `−4,77 pp`).
   - **Productividad causal 100 % observable (`Efecto_Productividad.csv`, Proyecciones Locales TWFE con FE de individuo + mes; Jordà, 2005)**: absorbe `emp_id` eliminando el 100 % de la confusión fija `U`, supera ambos placebos pre-tendencia (`h = −2: p = 0,78`; `h = −1: p = 0,33`) y recupera la ganancia causal de desempeño post-curso (`h = +1: +0,161 pts` vs `+0,160` DGP; `h = +12: +0,072` vs `+0,072` DGP; promedio 12m **`+0,20 DE`**, `p < 0,0001`).
   - **ROI Integral + Franquicia Tributaria SENCE (Ley N° 19.518) con 2 escenarios (`Dim_Escenario_ROI`)**: costo total 12m de `$406,6M CLP` (`$241,2M` directo + `$165,4M` horas) y crédito SENCE estimado de **`$58,5M CLP`** (`$58.477.668`, Art. 37 bruto UTM + tope Art. 36 del `1 %` planilla RUT). Bajo **ROI Integral (Retención + Productividad)** (preseleccionado por defecto, valorizando `+0,20 DE` con $SD_y = 15\\%$ conservador; Schmidt & Hunter, 1998), suma `+$162,0M` por `8,07` renuncias evitadas + **`+$371,0M`** por productividad = **`+$533,0M CLP`**, logrando **ROI bruto `+31,1 %`** y **ROI con SENCE `+53,1 %`** (`+22,0 pp`; positivo en todo el rango `0,25×–2,00×`). Incluye además el escenario conmutable **Solo Retención (sin productividad)** (`−60,2 %` bruto / `−53,5 %` SENCE) y línea de referencia en G6 para contrastar que la retención por sí sola recupera menos del 40 % del costo total.
   - **Presencialidad TWFE intra-equipo (`96.058` obs.)**: absorbe efectos fijos interactuados **`equipo × tramo` y `mes × tramo`** para aislar exclusivamente la variación intra-equipo de `mes_critico` (eliminando el `95,4 %` de variación transversal entre equipos). Resultado: efecto total `+1,29 pp/año` (`p = 0,14`), `≤ 30 min: −1,30 pp` (`p = 0,58`), `31–60 min: +1,85 pp` (`p = 0,16`), `> 60 min: +2,88 pp/año` (IC 95 % `[−0,60; +6,36]`, `p = 0,105`) e interacción continua **`+1,87 pp/año por +1 DE`** (`p = 0,0845`, evidencia direccional marginal al 10 %), ilustrando con transparencia el compromiso entre identificación intra-equipo limpia y potencia estadística finita.
5. **Riesgo predictivo (horizonte 6m)** — Entrenamiento 32m (`50.231` filas, **`598` renuncias únicas, `37` df de rango completo, `EPV = 16,2 ≥ 15`**), validación cruzada expansiva 12m OOF, embargo estricto de 5 meses (López de Prado, 2018) y prueba out-of-time de 12 meses (`20.092` filas, **`293` renuncias únicas, tasa base `6,16 %`**; Riley et al., 2020/2021). En prueba, **Regresión logística** (preseleccionada por defecto) alcanza `PR-AUC = 0,118`, `ROC-AUC = 0,669`, `Recall Top 10 % mensual = 21,4 %` (`Top 20 % = 36,1 %`), `Brier = 0,0565`, sesgo de calibración out-of-time de **`−2,3 %`** (`pred 6,01 % vs obs 6,16 %`; frente a `−7,8 %` en `Gradient Boosting` calibrado con `PR-AUC = 0,119`) y evaluación **Landmark transversal mensual promedio** (12 cortes mensuales, 1 observación pre-evento por persona, van Houwelingen & Putter, 2012: **`ROC-AUC persona = 0,668`, `PR-AUC persona = 0,124`**; GB `0,661` / `0,127`). Incluye valores de **Shapley intervencionales agrupados sobre 15 coaliciones coherentes** (agrupando familias acopladas como presencialidad × traslado, antigüedad, engagement y desempeño para eliminar extrapolación *off-manifold*; Aas et al., 2021; 32 permutaciones antitéticas, eficiencia `< 1e-6`, donde ambos modelos convergen en el Top 3: *Engagement promedio del equipo*, *Área de negocio* y *Salario relativo a la banda*), auditoría de equidad por género con personas y renuncias únicas, y *Privacy by Design* (sin `emp_id` ni puntajes individuales en disco y supresión `n < 20`).
6. **Conclusiones y calidad** — 3 conclusiones ejecutivas principales, **`26` controles automáticos verificables (`26/26 OK`)**, `17` supuestos explícitos (incluyendo sensibilidad formal *E-value*; VanderWeele & Ding, 2017), diccionario de **`188` columnas CSV activas en el modelo Power BI** y síntesis transparente de alcance y límites metodológicos.
7. **Glosario y bibliografía (+ 5 hojas pop-up *Report Page Tooltips*)** — Glosario accesible de **`23` siglas y métodos** (`Glosario_Siglas.csv`), bibliografía académica completa en formato APA y marco legal chileno de **`18` referencias** (`Bibliografia.csv`), y 5 páginas ocultas de pop-up interactivo conectadas a tarjetas KPI y gráficos categóricos de P4 y P5 para mostrar al pasar el cursor su descripción, qué calcula, IC 95 % y cita clave.

---

## Reproducibilidad (1 comando)

```bash
pip install -r requirements.txt
python run_pipeline.py
python -m unittest discover -s tests -v
```

`run_pipeline.py` ejecuta en orden determinista:
1. `simulate.py --seed 42` → genera tablas base en `data/Tablas_people_analytics/` y contrafactuales/latentes de auditoría en `data/_oculto/` (excluida del modelo Power BI).
2. `analisis_causal_roi.py` (`SEED = 1`) → genera 8 tablas causales, productividad FE, presencialidad TWFE intra-equipo y ROI/SENCE en `data/Tablas_modelos/`.
3. `modelo_predictivo.py` (`SEED = 1`) → genera 6 tablas agregadas, importancia Shapley por coaliciones y métricas predictivas (persona-mes y *Landmark* por persona) en `data/Tablas_modelos/`.
4. `generar_calidad_metadatos.py` → ejecuta las **26 validaciones automáticas** (incluyendo suficiencia `EPV ≥ 15`, placebos pre-tendencia FE, auditoría AST de no-fuga y calibración out-of-time) y `run_pipeline.py` actualiza `data/audit_manifest.json` con hashes SHA-256.

---

## Abrir en Power BI Desktop tras clonar

El modelo semántico centraliza la ruta local en un único parámetro de Power Query (`pRutaDatos` en `People_analytics_portafolio.SemanticModel/definition/expressions.tmdl`):

1. Abrir `People_analytics_portafolio.pbip` en Power BI Desktop (versión con soporte PBIP/TMDL/PBIR).
2. En **Transformar datos → Editar parámetros**, reemplazar `pRutaDatos` por la ruta local a `<tu-clone>/datos/People_analytics/data`.
3. Hacer clic en **Actualizar** (Refresh).

---

## Aviso metodológico y ético

- Los datos son **100 % sintéticos**: demuestran rigor estadístico, causal y de gobernanza en People Analytics; no representan evidencia empírica sobre personas reales.
- Ningún modelo predictivo ni tabla de Power BI consume `data/_oculto/` ni expone puntajes de riesgo individuales.
