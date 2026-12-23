# `data/_oculto/` — Verdad terreno sintética (solo validación causal)

Esta carpeta contiene variables latentes y parámetros del proceso generador de datos sintéticos (`simulate.py`, semilla 42):

- `oculto_empleados.csv`: motivación/ambición no observada (`motivacion_U`).
- `oculto_equipos.csv`: exigencia, apoyo de jefatura y efecto de equipo no observados.
- `parametros_verdaderos.json`: parámetros reales del proceso generador.

**Regla metodológica estricta:**
1. Estos archivos son **100 % sintéticos** (no corresponden a personas ni organizaciones reales).
2. **Nunca** se cargan en Power BI ni se usan para entrenar modelos predictivos ni estimadores observacionales (`IPW`/`AIPW`).
3. Su único propósito es servir de referencia contrafactual para auditar cuánto sesgo corrige cada método causal frente a confusión no observada.
