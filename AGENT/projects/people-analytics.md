---
titulo: "Laboratorio de People Analytics: rotación y decisiones de retención"
url_html: "https://alexanderguzman-ant.github.io/people-analytics.html"
tipo: "Laboratorio de People Analytics, inferencia causal, economía de la formación y modelamiento predictivo ético"
pilar_marca: "Traducir a decisiones"
metodos:
  - "Simulación sintética con proceso generador de datos conocido (DGP, 60 meses, semilla fija)"
  - "Inferencia causal: DML/Hájek-AIPW, IPW, regresión ajustada y estrés de confusión no observada (U)"
  - "Proyecciones locales con efectos fijos de empleado y mes (productividad)"
  - "Regresión TWFE intra-equipo (efectos fijos equipo×tramo y mes×tramo para presencialidad)"
  - "Evaluación económica de ROI con franquicia tributaria SENCE Chile (Ley N° 19.518)"
  - "Predicción ética de renuncia a 6 meses con embargo temporal, calibración, Shapley agrupado y privacidad por diseño (n ≥ 20)"
herramientas:
  - "Python (pandas, numpy, scipy, scikit-learn, statsmodels)"
  - "Power BI (PBIP / TMDL / PBIR)"
  - "Chart.js 4 + HTML/CSS/JavaScript estático responsivo"
estado: "publicado"
actualizado: "2026-12-28"
---

# Laboratorio de People Analytics: rotación y decisiones de retención

Este proyecto es un laboratorio reproducible de People Analytics construido sobre una organización sintética chilena de 60 meses (diciembre 2021 – noviembre 2026; dotación inicial 1.500, cierre 1.695, 2.882 personas únicas, 6 áreas, 40 equipos y 96.058 observaciones persona-mes). Su propósito es mostrar cómo pasar del reporte descriptivo de recursos humanos a decisiones basadas en evidencia, separando explícitamente cuatro niveles analíticos: **descriptivo**, **causal**, **económico (ROI + SENCE)** y **predictivo ético**.

Dentro de mi posicionamiento profesional, este caso corresponde al pilar de **traducir a decisiones**: convertir datos organizacionales complejos en un tablero interactivo de 7 vistas (disponible tanto en versión web responsiva para móvil y computador como en proyecto Power BI PBIP en GitHub), con glosario accesible, bibliografía y auditoría técnica abierta.

## Por qué datos sintéticos con verdad conocida

En recursos humanos casi nunca se observa la motivación latente o ambición de carrera de cada persona. Con datos reales observacionales es muy difícil comprobar si un modelo causal realmente elimina el sesgo de selección o si lo empeora. Al simular una empresa con un proceso generador de datos (DGP) realista y documentado (`semilla = 42`), se conoce el efecto contrafactual verdadero y se puede auditar en frío cuándo los estimadores funcionan, cuándo fallan por confusión no observada (`U`) y qué tan robusto es el retorno financiero.

La carpeta `datos/People_analytics/data/_oculto/` se conserva versionada en el repositorio únicamente como **referencia sintética** para que cualquier lector comprenda cómo opera el confusor latente `U`. Una auditoría automática del árbol de sintaxis (AST) verifica en cada corrida que ningún modelo causal, ningún modelo predictivo y ninguna tabla de Power BI importa ni lee esa carpeta (`100 %` variables observables).

## Estructura del tablero (7 páginas)

1. **P1 · Resumen ejecutivo:** pulso mensual de dotación (1.695 al cierre), rotación voluntaria 12m (13,1 %; 222 renuncias), rotación temprana (< 12m: 20,9 %), participación en formación electiva (19,6 %), teletrabajo (51,1 %), ausentismo (3,4 %), engagement (65,4 pts) e inversión directa 12m ($241,2 millones CLP), junto al puente de dotación de 60 meses con cuadratura exacta (`1.500 + 1.382 ingresos − 1.022 renuncias − 165 despidos = 1.695`).
2. **P2 · Rotación y dotación:** mapa de rotación por área y antigüedad, curva de riesgo por permanencia (pico en el primer año), balance neto de movimientos y distribución salarial por nivel jerárquico.
3. **P3 · Formación y desarrollo:** inversión directa y horas electivas por área/categoría, tasa de completación, matriz de participación por área y nivel, y evolución de horas electivas vs. obligatorias.
4. **P4 · Efecto causal y ROI (núcleo analítico):**
   - **Retención (cohorte landmark, 1.859 tratados vs. 69.793 controles):** efecto verdadero del DGP `−1,53 pp` (mayor efecto en Analista Jr `−1,94 pp` vs. Jefatura `−0,99 pp`). En el experimento de estrés (`20` réplicas CRN), cuando `U = 0`, AIPW (`−1,73 pp`) y regresión ajustada (`−1,43 pp`) rodean la verdad; cuando `U = 1,0×`, la ambición latente sesga los estimadores observacionales hasta signo positivo (`AIPW +1,64 pp`, IC 95 % `[−0,60; +3,89] pp`, no significativo).
   - **Productividad (Proyecciones Locales con efectos fijos de empleado y mes):** sobre cursos electivos completados (`h = −2, −1` meses de control previos sin alza previa, `h = 0` mes cursando el electivo, `h = +1..+12` meses posteriores), ganancia media de `+0,20 DE` (`+1,48` puntos de desempeño a 12 meses, `p < 0,001`).
   - **Presencialidad (efectos fijos bidireccionales intra-equipo, 96.058 obs., efectos fijos `equipo×tramo` y `mes×tramo`):** cada día presencial semanal adicional en personas con traslado `> 60 min` se asocia a `+2,88 pp/año` en renuncia (`p = 0,105`), y la especificación continua marca `+1,87 pp/DE` (`p = 0,085`, significancia marginal al 10 %).
   - **Evaluación económica (ROI + SENCE Ley N° 19.518):** costo total 12m `$406,6 M` (`$241,2 M` directo + `$165,4 M` horas laborales); crédito tributario SENCE estimado `$58,5 M` (`14,4 %` del costo total). En el escenario **Solo Retención** (`~8,07` renuncias evitadas, `$162,0 M`), el ROI es negativo (`−60,2 %` bruto / `−53,5 %` con SENCE) y solo alcanza equilibrio en `~1,61×` salario anual como costo de reemplazo. En el escenario **ROI Integral (Retención + Productividad)** (`$162,0 M` retención + `$371,0 M` productividad), el retorno pasa a **`+31,1 %` bruto** y **`+53,1 %` con SENCE**.
5. **P5 · Riesgo predictivo (horizonte 6 meses):**
   - Validación estricta sin fuga temporal: entrenamiento 32m (`50.231` filas, `598` renuncias únicas, `37` grados de libertad rango completo, `EPV = 16,2 ≥ 15`) → validación cruzada expansiva 12m → embargo temporal 5m → prueba out-of-time 12m (`20.092` filas, `293` renuncias, tasa base `6,2 %`) + 12 cortes *Landmark* mensuales.
   - La **Regresión Logística** (`PR-AUC 0,118`, `ROC-AUC 0,669`, `Landmark 0,668`, `Recall Top 10 % = 21,4 %`, `Brier 0,0565`, sesgo de calibración `−2,3 %`) calibra mejor que *Gradient Boosting* (`−7,8 %`).
   - Explicabilidad mediante **Shapley agrupado** en 15 coaliciones acopladas (Aas et al., 2021): el top 3 lo lideran el engagement promedio del equipo, el área de negocio y el salario relativo a la banda.
   - **Privacidad por diseño y equidad:** cero `emp_id` en salidas predictivas, supresión estricta de cualquier celda con `n < 20` y exclusión del género como predictor, auditándolo luego en la tabla de equidad (con advertencia explícita por muestra pequeña en la categoría `Otro`).
6. **P6 · Conclusiones, calidad y diccionario:** 3 conclusiones ejecutivas, semáforo de `26/26` validaciones automáticas OK (`15/15` tests unitarios en `pytest`/`unittest`), `17` supuestos declarados, limitaciones explícitas (incluyendo incertidumbre de los IC 95 % y poder estadístico finito) y diccionario buscable de las `188` columnas del modelo.
7. **P7 · Glosario y bibliografía:** `23` conceptos y siglas técnicas explicados con descripción clara y qué calculan, más `18` referencias académicas y normativas (APA 7 + Ley N° 19.518 SENCE Chile).

## Conclusiones sustantivas

1. **La formación electiva por sí sola explica poco la rotación:** incluso bajo el efecto verdadero del DGP (`−1,53 pp`, equivalente a `~8,07` renuncias evitadas al año), ahorrar rotación no paga el programa (`ROI −53,5 %` con SENCE). El retorno positivo (`+53,1 %`) aparece cuando se contabiliza la ganancia en desempeño/productividad (`+0,20 DE`), especialmente al focalizar en niveles de entrada (`Analista Jr`).
2. **La franquicia tributaria SENCE alivia, pero no cambia por sí sola un mal proyecto:** el crédito estimado (`$58,5 M`) cubre una fracción acotada del costo total (`14,4 %`, o `24,3 %` del gasto directo) debido a los topes de la Ley N° 19.518 (1 % de remuneraciones imponibles y tramos de cobertura según renta); mejora el ROI en `+6,7 pp` (solo retención) o `+22,0 pp` (escenario integral), pero no convierte un programa sin retorno productivo en rentable.
3. **La prevención de renuncia debe ser colectiva y transparente con la incertidumbre:** los principales impulsores predictivos son estructurales y de equipo (clima/engagement del equipo, área y posición salarial), no etiquetas individuales; y tanto en causalidad como en presencialidad, los intervalos de confianza al 95 % muestran cuándo una estimación es compatible con efecto nulo y no justifica decisiones punitivas o rígidas.

## Limitaciones declaradas

- **Datos sintéticos:** los resultados validan arquitectura, rigor econométrico y lectura ejecutiva; no constituyen hallazgos empíricos sobre una empresa real.
- **Incertidumbre e intervalos de confianza (IC 95 %):** en la muestra finita de 60 meses, los estimadores observacionales de formación bajo confusión latente (`U`) y el efecto por tramo de presencialidad presentan intervalos de confianza amplios que cruzan cero (`n.s.`). Que un IC 95 % cruce cero significa que la evidencia de esa muestra no permite descartar un efecto nulo al 95 % de confianza, no que el efecto real sea cero.
- **Sensibilidad económica del ROI:** el beneficio por retención depende del supuesto de costo de reemplazo (`0,75×` salario anual base; la curva de sensibilidad recorre `0,25×` a `2,00×`) y el beneficio productivo depende del valor monetario asignado a una desviación estándar de desempeño (`15 %` del salario anual, acotado al horizonte de 12 meses).
- **Sesgo de Nickell y placebo condicional en productividad:** documentados explícitamente en la tabla de supuestos del proyecto.

## Reproducibilidad

El pipeline completo en Python, las pruebas unitarias, el exportador JSON del dashboard web y el proyecto Power BI PBIP están versionados en GitHub:

- Carpeta completa del proyecto: https://github.com/Alexanderguzman-ant/Alexanderguzman-ant.github.io/tree/main/datos/People_analytics
- Documentación técnica y arquitectura (`README.md`): https://github.com/Alexanderguzman-ant/Alexanderguzman-ant.github.io/blob/main/datos/People_analytics/README.md
- Exportador web JSON (`exportar_web_json.py`): https://github.com/Alexanderguzman-ant/Alexanderguzman-ant.github.io/blob/main/datos/People_analytics/exportar_web_json.py
- Proyecto Power BI PBIP (`dashboard/`): https://github.com/Alexanderguzman-ant/Alexanderguzman-ant.github.io/tree/main/datos/People_analytics/dashboard
- Referencia sintética del confusor latente `U` (`data/_oculto/`, auditada como excluida de todos los modelos): https://github.com/Alexanderguzman-ant/Alexanderguzman-ant.github.io/tree/main/datos/People_analytics/data/_oculto
