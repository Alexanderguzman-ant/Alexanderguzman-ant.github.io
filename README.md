# Portafolio — Alexander Guzmán Yañez

Sitio estático (HTML/CSS/JS, sin servidor ni build) con mi presentación
profesional y el Observatorio territorial de situación de calle.

## Situación de calle en Chile: de la etnografía a los datos

Este proyecto nace del trabajo de campo. Primero observé la problemática
etnográficamente —una temporada acompañando a personas en situación de calle
en una comuna de Santiago— y esa experiencia dejó preguntas que el terreno
solo no podía responder: ¿el patrón que veía en esa comuna era local o
general? ¿dónde se concentra el fenómeno a escala nacional y con qué se
relaciona?

El recorrido del proyecto sigue esa intuición, en tres movimientos:

1. **Etnografía** (`caso-situacion-calle.html`). El trabajo cualitativo
   muestra que quienes viven en calle no son necesariamente originarios del
   territorio donde se les encuentra: hay trayectorias de movimiento, redes
   de apoyo y formas de arraigo que hacen que una comuna reciba o expulse
   personas. La calle no se distribuye al azar; se instala donde es tolerada.
2. **Microdatos** (`observatorio.html`). Para contrastar esa experiencia con
   el fenómeno a escala macro, procesé los microdatos del Censo 2024 (INE):
   18,5 millones de personas censadas, de las cuales 21.750 fueron registradas
   en situación de calle. El observatorio es un mapa comunal interactivo
   (coroplético por cuartil de vulnerabilidad IGVUST del MDS, círculos
   proporcionales al conteo, tasas por 1.000 habitantes) con indicadores
   comunales, regionales y nacionales.
3. **Contraste y matiz** (`datos/Observatorio situación calle/analisis_hurdle_psc.py`). El análisis
   estadístico comunal (modelo hurdle: dónde aparece el fenómeno y con qué
   intensidad) pone a prueba la lectura etnográfica y la matiza desde un
   ángulo más estructural.

### Resultados principales

- La **presencia** se concentra en lo urbano: el 100% de las comunas urbanas
  (82 de 82) registra al menos una persona en calle, frente a 65,4% de las
  mixtas y 37,3% de las rurales; 144 comunas (ocho de cada diez rurales) no
  registran ninguna. En **intensidad**, en cambio, el diferencial urbano vs.
  rural es sensible a casos extremos: marca 3,99 en el modelo completo, pero
  al excluir Colchane o las comunas bajo umbral INE cae a un rango de 1,4–1,7
  y bordea o pierde la significancia estadística.
- **Vulnerabilidad comunal (IGVUST) sin evidencia concluyente**: ningún
  cuartil alcanza significancia estadística al controlar tamaño poblacional,
  carácter urbano y efectos regionales, pero los intervalos de confianza son
  anchos. Esto refleja falta de evidencia concluyente, no evidencia de
  ausencia de relación.
- **Colchane** es un caso anómalo que distorsiona el modelo completo:
  registra 106 personas en calle sobre 790 habitantes (134,18 por 1.000 hab.),
  asociado a los flujos migratorios en tránsito en el paso fronterizo, un
  proceso distinto al del resto del país.
- El diálogo entre ambos métodos es el punto: los datos dicen *dónde* se
  concentra el fenómeno; la etnografía aporta el *mecanismo* (restricciones
  de arraigo y tolerancia institucional de cada territorio). La tolerancia no
  produce la calle — se relaciona con su **visibilidad**: dónde puede
  instalarse, permanecer y ser contada.

## Reproducibilidad

Todo el proceso desde los microdatos hasta el mapa está versionado:

```
datos/Observatorio situación calle/
├── 202510_igvust_comunal_cuartil.xlsx    # Clasificación IGVUST comunal (MDS)
├── poblacion_comunal_censo2024.xlsx      # Población por comuna, Censo 2024
├── generar_comuna_indicadores.py         # Microdatos Censo 2024 → JSON del mapa
├── analisis_hurdle_psc.py                # Modelo hurdle comunal (presencia e intensidad)
├── resultados_hurdle_psc.csv             # Coeficientes de todas las variantes
└── resultados_hurdle_diagnosticos.csv    # Diagnósticos y comunas influyentes
```

- Los microdatos del Censo 2024 no se versionan (se descargan del INE);
  `generar_comuna_indicadores.py` documenta el formato esperado y reproduce
  `assets/observatorio/comuna_indicadores.json` byte a byte.
- Las geometrías comunales (`assets/observatorio/comunas.geojson`) provienen
  de la División Político-Administrativa oficial (SUBDERE/MINVU),
  simplificadas preservando topología.
- Para replicar el análisis: `python "datos/Observatorio situación calle/analisis_hurdle_psc.py"`
  desde la raíz del repositorio (o `python analisis_hurdle_psc.py` dentro de
  `datos/Observatorio situación calle/`; el script documenta decisiones
  analíticas y limitaciones).

## Estructura del sitio

```
├── index.html                 # Inicio, sobre mí, proyectos
├── caso-situacion-calle.html  # Caso de estudio etnográfico
├── observatorio.html          # Observatorio territorial (mapa + indicadores)
├── styles.css                 # Estilo
├── assets/observatorio/       # GeoJSON comunal + indicadores por comuna
├── datos/                     # Insumos, pipeline y resultados del analisis por proyecto
└── img/                       # Fotografías
```

## Publicación

El sitio es estático: basta servir la carpeta tal cual.
Está pensado para GitHub Pages (`usuario.github.io`), pero funciona en
cualquier hosting estático (Netlify, Cloudflare Pages, etc.).
