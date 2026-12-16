---
titulo: "Observatorio territorial de situación calle"
url_html: "https://alexanderguzman-ant.github.io/observatorio.html"
tipo: "Producto de datos y análisis estadístico territorial"
pilar_marca: "Medir a escala"
metodos:
  - "Procesamiento de microdatos censales"
  - "Análisis territorial y cartografía coroplética"
  - "Modelo hurdle en dos etapas (logit de presencia y Binomial Negativa con offset poblacional)"
  - "Análisis de sensibilidad (cuatro chequeos de robustez)"
herramientas:
  - "Python (pandas, numpy, statsmodels)"
  - "Leaflet"
  - "GeoJSON"
  - "HTML/CSS/JavaScript estático"
estado: "publicado"
actualizado: "2026-12-15"
---

# Observatorio territorial de situación calle

El Censo de Población y Vivienda 2024 registró 21.750 personas en situación de calle sobre una población total de 18.480.432 habitantes en las 346 comunas de Chile. Este observatorio nace como continuidad del trabajo etnográfico previo en una comuna de Santiago para contrastar a escala nacional lo observado en terreno: dónde se concentra la población en situación de calle y con qué características territoriales se asocia.

Dentro de mi posicionamiento profesional, este proyecto corresponde al pilar de **medir a escala**: transformar microdatos abiertos en una herramienta interactiva y en evidencia estadística reproducible que dialoga con la investigación cualitativa.

## Fuentes y producto interactivo

El observatorio cruza dos fuentes públicas a nivel comunal:

- Microdatos del Censo 2024 (INE, publicación diciembre 2025): conteo comunal de personas en situación de calle, población total y atributos sociodemográficos (edad, sexo, escolaridad y discapacidad) ponderados por el número de personas en calle.
- Índice General de Vulnerabilidad Socioterritorial (IGVUST/SIVUST, Ministerio de Desarrollo Social, octubre 2025, CC BY 4.0): cuartil de vulnerabilidad comunal (1 = mayor vulnerabilidad, 4 = menor) y clasificación territorial (Urbana, Mixta, Rural).

La aplicación estática en Leaflet ofrece un mapa coroplético por cuartil IGVUST, círculos proporcionales al conteo comunal, selector por región, buscador de comunas, indicadores dinámicos (nacionales, regionales y comunales) y rankings de las 10 comunas con mayor conteo y mayor tasa por 1.000 habitantes. En el ranking por tasa se excluyen las 51 comunas bajo umbral estadístico de publicación del INE (6 de ellas con registros de personas en calle) por la inestabilidad de sus denominadores pequeños.

## Estrategia estadística (modelo hurdle)

Para examinar la distribución comunal sin descartar los ceros ni tratar igual a comunas de distinto tamaño, se ajustó un modelo en dos etapas (tipo *hurdle*):

1. **Presencia (`n = 346` comunas: 202 con registro y 144 sin registro):** regresión logística con cuartil IGVUST, `log(población)` y efectos fijos regionales (`pseudo-R² = 0,513`). La clasificación urbana no entra como regresor porque separa perfectamente el resultado (100% registra personas en calle).
2. **Intensidad (`n = 202` comunas con registro):** regresión Binomial Negativa (sobredispersión significativa respecto de Poisson, `p < 0,001`) con offset `log(población)`, cuartil IGVUST, clasificación territorial (referencia: Rural) y efectos fijos regionales.

Para evaluar la estabilidad de los resultados, el modelo de intensidad se reestimó bajo cuatro chequeos de robustez: (a) sin las 51 comunas bajo umbral estadístico INE (`n = 295`, `n_pos = 196`), (b) sin Colchane (`n = 345`, `n_pos = 201`), (c) sin el corredor fronterizo norte —Arica, Colchane y Pozo Almonte— (`n = 343`, `n_pos = 199`) y (d) solo comunas urbanas (`n = 82`).

## Hallazgos principales

### 1. Concentración urbana clara en presencia, pero cautela en intensidad
La presencia del fenómeno se concentra con claridad en lo urbano: el 100% de las comunas urbanas (82 de 82) registra personas en situación de calle, frente al 65,4% de las mixtas (51 de 78) y el 37,3% de las rurales (69 de 185; Antártica no posee clasificación SIVUST y se asigna a Rural sin alterar los porcentajes). De las 144 comunas sin registro, ocho de cada diez son rurales.

En la etapa de intensidad (`n = 202`), en cambio, la magnitud del diferencial urbano frente a lo rural depende fuertemente de casos extremos. En el modelo completo la razón de tasas (IRR) marca 3,99 (IC 95%: 2,22–7,16; `p < 0,001`), pero esa cifra está distorsionada por Colchane (106 personas en situación de calle en 790 habitantes; 134,18 por 1.000 hab.). Al excluir Colchane, la razón urbana vs. rural cae a 1,68 (IC 95%: 1,00–2,83; `p = 0,050`); sin el corredor fronterizo norte queda en 1,63 (IC 95%: 0,97–2,76; `p = 0,068`), y sin las 51 comunas bajo umbral INE baja a 1,44 (IC 95%: 0,85–2,44; `p = 0,175`). El diferencial de intensidad se mueve así en un rango de 1,4–1,7 y bordea o pierde la significancia estadística al controlar casos atípicos.

### 2. Vulnerabilidad comunal (IGVUST): falta de evidencia, no evidencia de ausencia
Una vez considerados el tamaño poblacional, el carácter urbano y los efectos fijos regionales, ningún cuartil de vulnerabilidad (Q2, Q3 ni Q4 frente a Q1) alcanza significancia estadística ni en la presencia ni en la intensidad, en ninguna de las variantes (`p > 0,07` en todos los modelos). Sin embargo, los intervalos de confianza son anchos (por ejemplo, en el logit principal Q4 va de 0,37 a 5,16; en la intensidad principal, de 0,39 a 1,04; en solo urbanas, de 0,13 a 1,27). Esto apunta a falta de evidencia concluyente de una asociación entre el cuartil IGVUST y la distribución comunal, no a evidencia de ausencia de relación: con datos agregados a nivel comunal no es posible descartar efectos menores o heterogéneos.

### 3. Colchane como caso anómalo y relación con el tamaño poblacional
Colchane opera como un proceso distinto al resto del país, asociado a flujos migratorios en tránsito a la espera en el paso fronterizo (106 personas en calle en 790 habitantes, marcada bajo umbral INE), y distorsiona las estimaciones del modelo completo. Al removerlo —o al excluir el corredor fronterizo norte o las comunas bajo umbral INE—, la relación entre tamaño poblacional e intensidad pasa de no significativa (`IRR = 0,83`; `p = 0,092`) a positiva y significativa (`IRR` entre 1,35 y 1,53; `p ≤ 0,005`).

### 4. Diálogo con la etnografía
Quienes viven en calle no provienen necesariamente de la comuna donde fueron censados. El trabajo etnográfico previo muestra trayectorias de movilidad intercomunal, redes de apoyo y formas de arraigo que el dato censal agregado no captura por sí solo. La hipótesis interpretativa que emerge del cruce entre ambos métodos es que la tolerancia institucional y vecinal no produce la situación de calle, sino que incide en su **visibilidad**: dónde el fenómeno puede instalarse, permanecer y ser contado.

## Decisiones que habilita

- Priorizar recursos y cobertura territorial diferenciando presencia urbana extendida de tasas extremas con denominadores pequeños (bajo umbral INE).
- Separar el diseño de respuestas para dinámicas fronterizas y migratorias (como Colchane) de la intervención sobre situación de calle urbana crónica.
- Combinar indicadores comunales con diagnósticos cualitativos locales antes de asignar o rediseñar dispositivos de apoyo.

## Limitaciones declaradas

- **Corte transversal y agregación comunal:** los resultados expresan asociaciones entre territorios, no causalidad ni conductas individuales (riesgo de falacia ecológica).
- **Desfase temporal entre fuentes:** el operativo del Censo 2024 se realizó entre marzo y julio de 2024, mientras que el corte del SIVUST/IGVUST utilizado corresponde a octubre de 2025 (~15 meses después). Dado que el IGVUST resume vulnerabilidad socioterritorial estructural (con insumos administrativos rezagados) y entra al modelo en cuartiles amplios, se espera alta estabilidad interanual; con todo, el desfase refuerza que los resultados deben leerse como asociaciones exploratorias y no como causalidad.
- **Aproximación exploratoria en intensidad:** la segunda etapa se estima sobre conteos positivos sin ajuste formal de truncamiento en cero.
- **Autocorrelación espacial:** no se calculó el índice I de Moran por disponibilidad de librerías; los efectos fijos regionales absorben solo parte de la estructura espacial.
- **Subregistro y calle oculta:** el censo puede subregistrar poblaciones móviles o no visibles y el esfuerzo de conteo varía entre comunas. La ausencia de registro en 144 comunas rurales puede dialogar con lo que la literatura denomina *hidden homelessness* (calle oculta), una hipótesis conceptual que estos datos no permiten confirmar para Chile.

## Reproducibilidad

El pipeline completo y las salidas estadísticas están versionados en el repositorio:

- Script del modelo hurdle: https://github.com/Alexanderguzman-ant/Alexanderguzman-ant.github.io/blob/main/datos/Observatorio%20situaci%C3%B3n%20calle/analisis_hurdle_psc.py
- Coeficientes e intervalos de confianza (CSV): https://github.com/Alexanderguzman-ant/Alexanderguzman-ant.github.io/blob/main/datos/Observatorio%20situaci%C3%B3n%20calle/resultados_hurdle_psc.csv
- Diagnósticos de variantes y distancia de Cook (CSV): https://github.com/Alexanderguzman-ant/Alexanderguzman-ant.github.io/blob/main/datos/Observatorio%20situaci%C3%B3n%20calle/resultados_hurdle_diagnosticos.csv

## Cierre

La lectura más sólida que resiste los chequeos de robustez está en la presencia: la situación de calle registrada en el Censo 2024 aparece en todas las comunas urbanas y en una fracción menor de las rurales. Respecto de la intensidad y la vulnerabilidad comunal, los datos agregados muestran sensibilidad a casos extremos (especialmente Colchane) e intervalos amplios que exigen cautela. Por eso el observatorio fija un piso empírico reproducible, no una explicación cerrada: delimita dónde el fenómeno es visible a escala país y dónde hace falta volver al terreno etnográfico para comprender sus mecanismos.
