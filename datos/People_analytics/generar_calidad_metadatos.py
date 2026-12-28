#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
generar_calidad_metadatos.py — Fase 6 de People Analytics (Calidad y metodología)
=================================================================================
Genera las 5 tablas contractuales de gobernanza, calidad, glosario y bibliografía
en `data/Tablas_modelos/`:
  - Validaciones.csv      (26 chequeos dinámicos de integridad, AST, pre-tendencias FE, embargo, calibración y ética)
  - Supuestos.csv         (17 supuestos metodológicos, productividad FE, E-value, ROI, SENCE y gobernanza)
  - Diccionario_Datos.csv (metadatos completos de tablas activas en Power BI)
  - Glosario_Siglas.csv   (23 siglas y métodos explicados con descripciones claras + citas)
  - Bibliografia.csv      (18 referencias académicas APA y marco normativo Chile)
"""
from pathlib import Path
import ast
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data" / "Tablas_people_analytics"
MOD_DIR = BASE / "data" / "Tablas_modelos"
MODEL_TMDL = BASE / "People_analytics_portafolio.SemanticModel" / "definition" / "tables"
MOD_DIR.mkdir(parents=True, exist_ok=True)

_SIMBOLOS_PROHIBIDOS_PRED = (
    "oculto_empleados",
    "oculto_equipos",
    "_oculto",
    "motivacion_U",
    "apoyo_jefatura",
    "efecto_equipo_renuncia",
    "_dgp_ctx",
    "incluir_latentes",
)

_SIMBOLOS_PROHIBIDOS_CAUSAL_OBS = (
    "_oculto",
    "oculto_empleados",
    "oculto_equipos",
    "motivacion_U",
    "apoyo_jefatura",
    "efecto_equipo_renuncia",
    "incluir_latentes",
    "_dgp_ctx",
)

_FUNCIONES_CAUSALES_OBSERVACIONALES = (
    "preparar_cohorte_causal",
    "matriz_covariables",
    "_ajustar_nuisance_dml",
    "_resumen_metodos_en_mascara",
    "estimar_metodos",
    "estimar_dml_global_y_subgrupos",
    "calcular_proxies_equipo_pretratamiento",
    "_demean_twfe",
    "estimar_productividad_fe",
    "estimar_credito_sence",
    "calcular_roi",
    "analizar_presencialidad_fe",
)


def _recolectar_docstring_ids(tree: ast.AST) -> set[int]:
    """Identifica únicamente los nodos ast.Constant que son docstrings de módulo, clase o función."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                doc_ids.add(id(first.value))
    return doc_ids


def _plegar_concat_literales(node: ast.AST) -> str | None:
    """Evalúa concatenaciones explícitas de literales string ('_ocu' + 'lto') para evitar evasión."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        izq = _plegar_concat_literales(node.left)
        der = _plegar_concat_literales(node.right)
        if izq is not None and der is not None:
            return izq + der
    return None


def _ast_contiene_prohibidos(root: ast.AST, prohibidos: tuple[str, ...], doc_ids: set[int]) -> bool:
    """
    Recorre un subárbol AST ejecutable sin filtros de longitud e inspecciona constantes string/bytes,
    concatenaciones literales, f-strings (ast.JoinedStr) y accesos por identificador, atributo o keyword.
    """
    for node in ast.walk(root):
        if isinstance(node, ast.Constant) and id(node) not in doc_ids:
            if isinstance(node.value, (str, bytes)):
                txt = node.value.decode("utf-8", errors="ignore") if isinstance(node.value, bytes) else node.value
                if any(p in txt for p in prohibidos):
                    return True
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            plegado = _plegar_concat_literales(node)
            if plegado is not None and any(p in plegado for p in prohibidos):
                return True
        elif isinstance(node, ast.JoinedStr):
            literal_unido = "".join(
                v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
            )
            repr_src = ast.unparse(node)
            if any(p in literal_unido or p in repr_src for p in prohibidos):
                return True
        elif isinstance(node, ast.Name):
            if any(p in node.id for p in prohibidos):
                return True
        elif isinstance(node, ast.Attribute):
            if any(p in node.attr for p in prohibidos):
                return True
        elif isinstance(node, ast.keyword) and node.arg is not None:
            if any(p in node.arg for p in prohibidos):
                return True
        elif isinstance(node, ast.alias):
            if any(p in node.name or (node.asname and p in node.asname) for p in prohibidos):
                return True
    return False


def _verificar_codigo_sin_oculto(script_path: Path) -> bool:
    """
    Audita el AST completo ejecutable de un script Python (p. ej. `modelo_predictivo.py`)
    exigiendo cero referencias a archivos `_oculto` o variables latentes del DGP fuera de docstrings,
    sin ningún límite de longitud en literales string ni atajos léxicos.
    """
    if not script_path.exists():
        return False
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    doc_ids = _recolectar_docstring_ids(tree)
    return not _ast_contiene_prohibidos(tree, _SIMBOLOS_PROHIBIDOS_PRED, doc_ids)


def _verificar_aislamiento_causal_ast(script_path: Path) -> bool:
    """
    Audita el AST de `analisis_causal_roi.py` verificando que:
      1. Existan todas las funciones observacionales requeridas del pipeline causal/ROI.
      2. Ninguna sentencia a nivel módulo ni ninguna función distinta de `calcular_efecto_verdadero_12m`
         (incluyendo todas las funciones observacionales, Monte Carlo, sensibilidad y `main`)
         referencie `_oculto`, `oculto_empleados`, `oculto_equipos`, `motivacion_U`,
         `apoyo_jefatura`, `efecto_equipo_renuncia`, `incluir_latentes` ni `_dgp_ctx`.
      3. Incluso `calcular_efecto_verdadero_12m` jamás lea archivos CSV de `_oculto`.
    """
    if not script_path.exists():
        return False
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    doc_ids = _recolectar_docstring_ids(tree)

    funciones_top: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funciones_top[stmt.name] = stmt
        else:
            # Sentencias ejecutables de nivel módulo (excluyendo docstring de módulo)
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and id(stmt.value) in doc_ids
            ):
                continue
            if _ast_contiene_prohibidos(stmt, _SIMBOLOS_PROHIBIDOS_CAUSAL_OBS, doc_ids):
                return False

    if not set(_FUNCIONES_CAUSALES_OBSERVACIONALES).issubset(funciones_top.keys()):
        return False

    for fname, fn_node in funciones_top.items():
        if fname == "calcular_efecto_verdadero_12m":
            if _ast_contiene_prohibidos(fn_node, ("_oculto", "oculto_empleados", "oculto_equipos"), doc_ids):
                return False
        else:
            if _ast_contiene_prohibidos(fn_node, _SIMBOLOS_PROHIBIDOS_CAUSAL_OBS, doc_ids):
                return False

    return True


def correr_validaciones():
    f = pd.read_csv(DATA_DIR / "Fact_Empleado_Mes.csv", parse_dates=["mes"])
    fo = pd.read_csv(DATA_DIR / "Fact_Formacion.csv", parse_dates=["fecha_inicio"])
    e = pd.read_csv(DATA_DIR / "Dim_Empleado.csv", parse_dates=["fecha_nacimiento", "fecha_ingreso", "fecha_salida"])
    df_fecha = pd.read_csv(DATA_DIR / "Dim_Fecha.csv", parse_dates=["inicio_mes"])
    cal = df_fecha.groupby("inicio_mes", as_index=False)["es_habil"].sum().rename(columns={"es_habil": "dias_habiles"})

    chk = []
    chk.append(("Clave única (emp_id, mes) en Fact_Empleado_Mes", not f.duplicated(["emp_id", "mes"]).any()))

    din = f.groupby("mes").agg(
        dot=("emp_id", "size"),
        sal=("salida_mes", "sum"),
        alt=("antiguedad_meses", lambda s: int((s == 0).sum())),
    )
    esperado = din["dot"].shift(1) - din["sal"].shift(1) + din["alt"]
    chk.append(("Dotación cuadra mes a mes (inicio - salidas + altas = fin)",
                bool((din["dot"].iloc[1:] == esperado.iloc[1:]).all())))

    ultimo = f.groupby("emp_id")["mes"].max()
    sal = f[f.salida_mes == 1].set_index("emp_id")["mes"]
    chk.append(("Nadie reaparece después de salir", bool((ultimo.loc[sal.index] == sal).all())))
    chk.append(("Renuncia y despido mutuamente excluyentes", not ((f.renuncia_mes + f.despido_mes) > 1).any()))

    casos_sal_elec = int(((f["salida_mes"] == 1) & (f["inicio_formacion_elec"] == 1)).sum())
    chk.append((f"Sin inicio de formación electiva en el mismo mes de salida ({casos_sal_elec} casos)",
                casos_sal_elec == 0))

    dias_cols = ["dias_presenciales", "dias_teletrabajo", "dias_licencia", "dias_vacaciones", "dias_permiso"]
    chk.append(("Presencial + teletrabajo + ausencias = días hábiles del mes",
                bool((f[dias_cols].sum(axis=1) == f.dias_habiles_mes).all())))
    chk.append(("Ningún componente de días es negativo", bool((f[dias_cols] >= 0).all().all())))

    karin = fo[fo.curso_id == "OBL02"]
    chk.append(("Ley Karin: nadie la toma más de una vez", not karin.emp_id.duplicated().any()))
    chk.append(("Ley Karin: sin cursos antes de agosto de 2024", bool((karin.fecha_inicio >= "2024-08-01").all())))
    activos_sep = set(f.loc[f.mes == "2024-09-01", "emp_id"])
    chk.append(("Ley Karin: toda la dotación de sep-2024 la completó", activos_sep <= set(karin.emp_id)))

    mm = f[["mes", "dias_habiles_mes"]].drop_duplicates().merge(cal, left_on="mes", right_on="inicio_mes")
    chk.append(("Días hábiles del hecho coinciden con Dim_Fecha (esquema estrella)",
                bool((mm.dias_habiles_mes == mm.dias_habiles).all())))
    chk.append(("Desempeño dentro de rango [1, 5]", bool(f.desempeno.between(1, 5).all())))
    chk.append(("Engagement dentro de rango [0, 100]", bool(f.engagement.between(0, 100).all())))
    chk.append(("Salarios mensuales estrictamente positivos", bool((f.salario_mensual > 0).all())))
    chk.append(("Antigüedad no negativa", bool((f.antiguedad_meses >= 0).all())))

    con_salida = e.dropna(subset=["fecha_salida"])
    chk.append(("fecha_salida >= fecha_ingreso en Dim_Empleado",
                bool((con_salida.fecha_salida >= con_salida.fecha_ingreso).all())))

    edad_ing = (e["fecha_ingreso"] - e["fecha_nacimiento"]).dt.days / 365.25
    chk.append((f"Edad al ingreso >= 18 años (cumplimiento laboral Chile; mín {edad_ing.min():.1f} años)",
                bool((edad_ing >= 18.0).all())))

    jr_5p = f[(f["cargo_id"].str.endswith("-N1")) & (f["antiguedad_meses"] >= 60)]
    chk.append((f"Coherencia de carrera: sin Analistas Jr con 5+ años de antigüedad (casos: {len(jr_5p)})",
                len(jr_5p) == 0))

    tasa = f.renuncia_mes.sum() / len(f) * 12
    chk.append((f"Renuncia anualizada plausible ({tasa:.1%} en 8%–16%)", bool(0.08 <= tasa <= 0.16)))

    # Chequeos reales de higiene del modelo Power BI y pipeline P4-P5 (sin True hardcodeado)
    tmdl_files = list(MODEL_TMDL.glob("*.tmdl")) if MODEL_TMDL.exists() else []
    tmdl_txt = "\n".join(p.read_text(encoding="utf-8") for p in tmdl_files)
    chk.append(("Carpeta data/_oculto/ excluida del modelo Power BI",
                bool(len(tmdl_files) > 0 and "_oculto" not in tmdl_txt)))

    pred_path = MOD_DIR / "Pred_Riesgo_Agregado.csv"
    pr = pd.read_csv(pred_path, parse_dates=["mes"])
    m_tr_max = pr.loc[pr.particion == "entrenamiento", "mes"].max()
    m_te_min = pr.loc[pr.particion == "prueba", "mes"].min()
    gap = (m_te_min.year - m_tr_max.year) * 12 + (m_te_min.month - m_tr_max.month)
    chk.append(("Embargo temporal >= 5 meses entre desarrollo (jun-22..ene-25) y prueba (jul-25..jun-26)",
                bool(gap >= 6)))
    chk.append(("Privacy by Design: Pred_Riesgo_Agregado sin emp_id ni puntajes individuales",
                bool("emp_id" not in pr.columns and not (MOD_DIR / "Pred_Riesgo.csv").exists())))
    suprimido_ok = bool(pr.loc[pr["n"] < 20, ["prob_media_6m", "pct_riesgo_alto"]].isna().all().all())
    chk.append(("Supresión ética/estadística: celdas con n < 20 sin puntajes", suprimido_ok))

    # Auditoría AST real sobre modelo_predictivo.py y funciones observacionales de analisis_causal_roi.py
    sin_oculto_pred = _verificar_codigo_sin_oculto(BASE / "modelo_predictivo.py")
    aislamiento_causal = _verificar_aislamiento_causal_ast(BASE / "analisis_causal_roi.py")
    chk.append(("Auditoría AST: modelo_predictivo.py y funciones observacionales causales sin _oculto/ ni latentes",
                bool(sin_oculto_pred and aislamiento_causal)))

    # Calibración out-of-time conjunta de AMBOS modelos en la partición de prueba
    cal_df = pd.read_csv(MOD_DIR / "Calibracion.csv")
    sesgos_oot: dict[str, float] = {}
    for m_name in ("Regresión logística", "Gradient Boosting"):
        sub = cal_df[(cal_df["modelo"] == m_name) & (cal_df["particion"] == "prueba")]
        if sub.empty:
            sesgos_oot[m_name] = 1.0
        else:
            p_m = float(np.average(sub["prob_media_pred"], weights=sub["n"]))
            y_m = float(np.average(sub["tasa_observada"], weights=sub["n"]))
            sesgos_oot[m_name] = abs(p_m - y_m) / max(y_m, 1e-6)

    cal_conjunta_ok = bool(
        sesgos_oot["Regresión logística"] <= 0.15 and sesgos_oot["Gradient Boosting"] <= 0.15
    )
    chk.append((
        f"Calibración out-of-time en prueba <= 15% "
        f"(LogReg {sesgos_oot['Regresión logística']:.1%}, Gradient Boosting {sesgos_oot['Gradient Boosting']:.1%})",
        cal_conjunta_ok,
    ))

    # Validación #26: Proyecciones Locales FE sobre desempeño (placebos pre-tendencia n.s. y ganancia post > 0)
    prod_path = MOD_DIR / "Efecto_Productividad.csv"
    prod_ok = False
    prod_lbl = "Proyecciones Locales FE desempeño: archivo faltante"
    if prod_path.exists():
        pdf = pd.read_csv(prod_path)
        pre = pdf[pdf["horizonte_mes"] < 0]
        post = pdf[pdf["horizonte_mes"] >= 1]
        pre_ok = bool((pre["p_valor"] > 0.05).all()) if not pre.empty else False
        post_ok = bool((post["efecto_desempeno_pts"] > 0).all() and (post["p_valor"] < 0.01).all()) if not post.empty else False
        prod_ok = pre_ok and post_ok
        avg_de = float(post["efecto_desempeno_de"].mean()) if not post.empty else 0.0
        prod_lbl = f"Proyecciones Locales FE desempeño: placebos pre-tendencia n.s. (p > 0,05) y ganancia +{avg_de:.2f} DE (p < 0,01)"
    chk.append((prod_lbl, prod_ok))

    assert len(chk) == 26, f"Se esperaban exactamente 26 controles en Validaciones.csv, obtenidos: {len(chk)}"
    return pd.DataFrame([{"chequeo": n, "resultado": "OK" if ok else "FALLA"} for n, ok in chk])


def construir_supuestos():
    f = pd.read_csv(DATA_DIR / "Fact_Empleado_Mes.csv", parse_dates=["mes"])
    met = pd.read_csv(MOD_DIR / "Metricas_Modelo.csv")
    verd = pd.read_csv(MOD_DIR / "Efecto_Verdadero.csv")
    prod = pd.read_csv(MOD_DIR / "Efecto_Productividad.csv")
    n_meses = int(f["mes"].nunique())
    n_obs_str = f"{len(f):,}".replace(",", ".")
    tr_row = met[(met["modelo"] == "Regresión logística") & (met["particion"] == "entrenamiento")].iloc[0]
    te_row = met[(met["modelo"] == "Regresión logística") & (met["particion"] == "prueba")].iloc[0]
    n_ren_tr = int(tr_row["n_renuncias_unicas"])
    n_ren_te = int(te_row["n_renuncias_unicas"])
    epv_tr = n_ren_tr / 37.0

    # Cálculo dinámico de E-value (VanderWeele & Ding, 2017) sobre ATE DGP retención y ganancia desempeño FE
    tasa_12m_base = float(f["renuncia_mes"].mean() * 12.0)
    ate_ret = float(verd.loc[verd["segmento_tipo"] == "Total", "efecto_verdadero_pp"].iloc[0])
    ate_pp = abs(ate_ret) / 100.0
    rr_inv = tasa_12m_base / max(tasa_12m_base - ate_pp, 1e-4)
    evalue_ret = rr_inv + np.sqrt(rr_inv * max(rr_inv - 1.0, 0.0))
    gan_prod_de = float(prod.loc[prod["horizonte_mes"] >= 1, "efecto_desempeno_de"].mean())
    rr_prod = float(np.exp(0.91 * gan_prod_de))
    evalue_prod = rr_prod + np.sqrt(rr_prod * max(rr_prod - 1.0, 0.0))

    rows = [
        (
            "Naturaleza de los datos",
            f"100 % sintéticos ({n_meses} meses: dic-2021 a nov-2026; semilla 42)",
            "Validación metodológica de People Analytics; no constituye evidencia empírica sobre personas reales.",
        ),
        (
            "Coherencia demográfica y carrera",
            "Edad ingreso >= 19 años; progresión Jr->Analista; 0 inicios de formación electiva en mes de salida",
            "Evita contrataciones menores de edad, Analistas Jr estancados >5 años, penalización salarial al ascender y colisión temporal formación-salida.",
        ),
        (
            "Calendario laboral",
            "Chile (feriados legales 2021–2026 + Ley Karin ago-2024)",
            "Feriados legales oficiales de Chile integrados de forma determinista en simulate.py y persistidos en Dim_Fecha.csv (esquema estrella puro).",
        ),
        (
            "Convención temporal",
            "Estado al inicio del mes; eventos durante el mes; proxies de equipo < t (leave-one-out)",
            "Evita fugas futuras (lookahead), contaminación post-tratamiento y auto-inclusión en variables contextuales de equipo.",
        ),
        (
            "Salario relativo contemporáneo",
            "log(salario_mensual / ref_contemporanea(cargo_id, mes)) vía utils_pa.py",
            "Usa mediana contemporánea en estratos amplios (n >= 15) con ajuste LOO geométrico en estratos pequeños (n < 15); 100 % observable y libre de deriva inflacionaria.",
        ),
        (
            "Umbral muestral (n mínimo)",
            "Dotación promedio >= 20 personas",
            "Oculta tasas y puntajes volátiles en equipos o celdas pequeñas (ej. Analista Jr 3–5a o Jefatura 0–1a).",
        ),
        (
            "Curva de retención (P2)",
            "Tabla de vida sintética de período (causa-específica)",
            "Trata despidos como censura derecha; requiere soporte n >= 10 por mes de antigüedad y no representa seguimiento de una cohorte única.",
        ),
        (
            "Costo formación en P3",
            "Costo directo bruto (precio mercado CLP indexado a inflación)",
            "No descuenta Franquicia Tributaria SENCE en P3; sirve para comparar eficiencia bruta entre cursos.",
        ),
        (
            "Franquicia Tributaria SENCE (P4)",
            "Ley N° 19.518: tramos Art. 37 sobre sueldo bruto en UTM ($69.000) y tope Art. 36 (1 % planilla imponible RUT)",
            "Tramos Art. 37 sobre sueldo bruto mensual sin truncar (100 % <=25 UTM, 50 % 25–50 UTM, 15 % >50 UTM), excluye EL12 e incompletos, y aplica tope 1 % de planilla anual imponible ($3,38M tope imponible) a nivel RUT empresa con prorrateo aditivo por segmento.",
        ),
        (
            "Múltiplo costo de reemplazo y escenarios ROI",
            "0,75× salario anual (What-if 0,25–2,00×), 176 h/mes y 2 escenarios (ROI Integral y Solo Retención sin productividad)",
            "Alinea el volumen económico al evento de iniciación electiva, contabiliza horas efectivas (100 % completos, 40 % incompletos) y separa ROI Integral (retención + productividad) de la cota inferior de solo retención. Nota de composición: Total aplica el ATE de la cohorte elegible sobre 527 inicios (vs. suma por Nivel donde Senior/Jefatura se capacitan más y tienen menor efecto protector), y los IC de ROI propagan el EE de retención condicional a SD_y = 15 % y +0,20 DE.",
        ),
        (
            "Canal de productividad (FE empleado + Utility Analysis)",
            f"Proyecciones Locales TWFE (FE emp_id + mes): +{gan_prod_de:.2f} DE en 12m (p < 0,01) valorizado con SD_y = 15 %",
            "Absorber efectos fijos de individuo elimina el 100 % de la confusión fija U usando solo datos observables (Jordà, 2005); los placebos h = −2, −1 validan ausencia de pre-tendencias condicionales al estado basal (desempeno_t, engagement_t) con sesgo de Nickell O(1/T) despreciable (T ≈ 33 meses). Se monetiza con SD_y = 15 % del salario anual por +1 DE de desempeño, cota conservadora frente al 20 %–40 % de Schmidt & Hunter (1998) y Cascio & Boudreau (2011).",
        ),
        (
            "Sensibilidad formal en datos reales (E-value)",
            f"Retención (ATE {ate_ret:+.2f} pp): E-value = {evalue_ret:.2f} | Productividad (+{gan_prod_de:.2f} DE): E-value = {evalue_prod:.2f}",
            "Cuantifica la asociación mínima que un confusor no observado necesitaría con tratamiento y resultado para anular el efecto (VanderWeele & Ding, 2017). Un E-value moderado en retención explica por qué U sesga AIPW; en productividad los FE de empleado ya eliminan la confusión fija.",
        ),
        (
            "Identificación causal formación",
            "Cohorte landmark elegible (antigüedad >= 3m) → renuncia t+1..t+12 (DML/Hájek-AIPW 3-fold por emp_id + EF equipo_id + L2 CV en m1)",
            "Ajusta nuisance (ps, mu1, mu0) una sola vez en el panel completo con StratifiedGroupKFold por emp_id y regularización L2 por CV en tratados (Chernozhukov et al., 2018; Kennedy, 2023), proyectando CATE por subgrupo sin sobreajuste y auditando estrés U en 20 réplicas CRN.",
        ),
        (
            "Identificación causal presencialidad",
            f"TWFE intra-equipo absorbiendo equipo × tramo y mes × tramo ({n_obs_str} obs.)",
            "Aísla la variación intra-equipo de mes_critico sin contaminación transversal entre equipos (SE cluster equipo_id; interacción continua +1,87 pp/año por +1 DE, p = 0,0845).",
        ),
        (
            "Separación temporal predictiva",
            "Desarrollo jun-22..ene-25 (32m, CV 12m OOF) | Embargo 5m | Prueba jul-25..jun-26 (12m)",
            "Embargo estricto de 5 meses (López de Prado, 2018) evita traslape en etiquetas a 6m; CV expansiva y prueba cubren ciclos estacionales completos de 12 meses.",
        ),
        (
            "Suficiencia muestral (eventos únicos)",
            f"Train: {n_ren_tr} renuncias únicas (37 df rango completo, EPV {epv_tr:.1f}) | Prueba: {n_ren_te} renuncias únicas",
            "Matriz de rango completo (37 df sin diferencias colineales exactas) supera Collins et al. (2016, >=100) y Riley et al. (2020/2021, >=200 eventos prueba y EPV >=15). Evaluación persona única vía promedio de cortes Landmark transversales mensuales (van Houwelingen & Putter, 2012).",
        ),
        (
            "Ética y gobernanza predictiva",
            "Top 10 % operativo mensual unificado (0 discordancias), solo agregados n >= 20, Shapley agrupado (15 coaliciones)",
            "Selección decil 10 intra-mes idéntica en todas las tablas; género excluido del entrenamiento; Shapley intervencional sobre 15 coaliciones acopladas (presencialidad × traslado, antigüedad, engagement, desempeño, área y mes; Aas et al., 2021) eliminando extrapolación off-manifold con axioma de eficiencia < 1e-6.",
        ),
    ]
    assert len(rows) == 17, f"Se esperaban 17 supuestos contractuales, obtenidos: {len(rows)}"
    return pd.DataFrame(rows, columns=["parametro", "valor", "justificacion"])


def construir_glosario():
    """Glosario de siglas y conceptos técnicos en lenguaje simple (alimenta P7 y pop-ups de Power BI)."""
    rows = [
        ("ATE", "Average Treatment Effect (Efecto Promedio del Tratamiento)", "Inferencia causal",
         "Diferencia promedio en la probabilidad de renunciar si todas las personas elegibles tomaran el curso frente a que ninguna lo tomara.",
         "E[Y(1) − Y(0)] en puntos porcentuales (pp); un valor negativo indica que la formación reduce renuncias.",
         "Hernán & Robins (2020)"),
        ("DGP", "Data Generating Process (Proceso Generador de Datos)", "Inferencia causal",
         "Las reglas y ecuaciones exactas del simulador que crearon los datos sintéticos. Sirve como 'verdad de laboratorio' para auditar métodos.",
         "Evoluciona cada persona en dos mundos paralelos (con y sin curso) para obtener el ATE contrafactual exacto.",
         "Imbens & Wooldridge (2009)"),
        ("Ingenuo", "Diferencia simple sin ajuste", "Inferencia causal",
         "Compara directamente cuánto renuncian quienes tomaron cursos frente a quienes no, sin corregir diferencias previas entre grupos.",
         "Tasa de renuncia(tratados) − Tasa de renuncia(controles). Suele confundir efecto real con sesgo de selección.",
         "Angrist & Pischke (2009)"),
        ("Regresión ajustada", "Ajuste paramétrico por covariables observables", "Inferencia causal",
         "Compara personas con características observables similares (antigüedad, salario, equipo, desempeño y engagement previos).",
         "Modelo logístico de renuncia ajustado por controles observables y efectos fijos de equipo, promediando la diferencia predicha.",
         "Hernán & Robins (2020)"),
        ("IPW", "Inverse Probability Weighting (Ponderación por Probabilidad Inversa)", "Inferencia causal",
         "Da más peso a las personas comparables menos probables en cada grupo para equilibrar tratados y controles como en un experimento.",
         "Estima la probabilidad de capacitarse e(X) (propensity score) y pondera tratados por 1/e(X) y controles por 1/(1−e(X)).",
         "Rosenbaum & Rubin (1983); Hernán & Robins (2020)"),
        ("AIPW", "Augmented Inverse Probability Weighting (Estimador Doblemente Robusto)", "Inferencia causal",
         "Combina IPW con un modelo de resultado: basta con que uno de los dos esté bien especificado para eliminar sesgo observable.",
         "Versión Hájek auto-normalizada con cross-fitting por empleado (DML). Sigue siendo vulnerable si existe un confusor oculto U.",
         "Chernozhukov et al. (2018); Hernán & Robins (2020)"),
        ("DML / CATE", "Double/Debiased Machine Learning y Efecto Heterogéneo por Subgrupo", "Inferencia causal",
         "Estima el efecto causal promedio y por segmento (nivel, área, antigüedad) sin sobreajustar en grupos pequeños.",
         "Ajusta propensión y resultado una sola vez en todo el panel con cross-fitting y proyecta los scores doblemente robustos por segmento.",
         "Chernozhukov et al. (2018); Kennedy (2023)"),
        ("U (Confusor oculto)", "Variable confusora no observada", "Inferencia causal",
         "Factor real que las bases de RR.HH. no miden (ej. ambición o motivación individual) y que influye a la vez en capacitarse y renunciar.",
         "En G3 se varía su intensidad (0× a 2×) en 20 réplicas CRN para mostrar cuándo los métodos observacionales fallan.",
         "VanderWeele & Ding (2017)"),
        ("TWFE", "Two-Way Fixed Effects (Efectos Fijos Bidireccionales)", "Inferencia causal",
         "Compara a cada equipo o persona consigo mismo en el tiempo, descontando características fijas y choques comunes de cada mes.",
         "En P4 G4 absorbe equipo × tramo y mes × tramo para aislar solo cambios intra-equipo de presencialidad en meses críticos.",
         "Angrist & Pischke (2009)"),
        ("Local Projections (FE)", "Proyecciones Locales con Efectos Fijos de Individuo", "Inferencia causal",
         "Sigue el desempeño de cada persona mes a mes antes y después de completar un curso, eliminando 100 % su motivación fija oculta U.",
         "Regresa desempeño en t+h (h = −2..+12) contra curso completado con FE de empleado y mes; valida tendencias paralelas en h < 0.",
         "Jordà (2005); Sun & Abraham (2021)"),
        ("E-value", "Valor E de sensibilidad a confusión no observada", "Inferencia causal",
         "Mide cuán fuerte tendría que ser un factor oculto para explicar por completo el efecto causal encontrado en datos reales.",
         "Razón de riesgo mínima RR + √(RR·(RR−1)) que debería tener un confusor con tratamiento y resultado para anular el efecto.",
         "VanderWeele & Ding (2017)"),
        ("ROI", "Return on Investment (Retorno sobre la Inversión)", "ROI y normativa Chile",
         "Porcentaje de ganancia o pérdida neta por cada peso invertido en formación (costo directo de cursos más horas laborales).",
         "(Beneficio total − Costo total) / Costo total. Positivo (> 0 %) significa que los beneficios superan el costo del programa.",
         "Cascio & Boudreau (2011)"),
        ("SENCE (Ley N° 19.518)", "Franquicia Tributaria de Capacitación de Chile", "ROI y normativa Chile",
         "Beneficio tributario chileno que permite a la empresa descontar de impuestos parte del costo directo de cursos aprobados.",
         "Tramos Art. 37 según sueldo bruto en UTM (100 % ≤25, 50 % 25–50, 15 % >50 UTM), topes valor-hora y tope Art. 36 del 1 % de planilla imponible.",
         "Ley N° 19.518 (Chile)"),
        ("SD_y (Utility Analysis)", "Valor económico de 1 desviación estándar de desempeño", "ROI y normativa Chile",
         "Traduce mejoras en evaluación de desempeño a valor económico para la organización como fracción del salario anual.",
         "Se usa 15 % del salario anual por +1 DE de desempeño, cota más conservadora que el rango clásico de 20 %–40 %.",
         "Schmidt & Hunter (1998); Cascio & Boudreau (2011)"),
        ("Ley Karin (Ley N° 21.643)", "Normativa chilena de prevención de acoso y violencia laboral", "ROI y normativa Chile",
         "Ley vigente en Chile desde agosto de 2024 que exige capacitar a toda la dotación; en P3 se separa como formación obligatoria.",
         "Curso obligatorio OBL02 aplicado a 100 % de dotación en ago–sep 2024 y luego a cada nuevo ingreso (excluido del ROI electivo).",
         "Ley N° 21.643 (Chile)"),
        ("PR-AUC", "Área bajo la curva Precisión–Recall (Precision-Recall AUC)", "Predictivo y XAI",
         "Mide qué tan bien encuentra el modelo a quienes renuncian cuando renunciar es poco frecuente (solo 6 de cada 100 personas en 6 meses). Va de 0 a 1: elegir al azar daría 0,06 (la tasa real); aquí logra 0,12, es decir, duplica la concentración de renuncias reales respecto a elegir al azar.",
         "Resume el equilibrio entre acertar al señalar riesgo (precisión) y detectar a la mayor parte de quienes renuncian (recall) en todos los umbrales de corte.",
         "Riley et al. (2020)"),
        ("ROC-AUC", "Área bajo la curva ROC (Capacidad de ordenamiento)", "Predictivo y XAI",
         "Mide si el modelo ordena bien de mayor a menor riesgo. Si tomas al azar a 1 persona que sí renuncia y a 1 que se queda, es la probabilidad de que el modelo le asigne mayor riesgo a quien renuncia (50 % = lanzar una moneda; 67 % aquí; 100 % = perfecto).",
         "Área bajo la curva Sensibilidad vs. Tasa de falsas alarmas en horizonte 6 meses (0,669 persona-mes; 0,668 promedio Landmark por persona).",
         "Collins et al. (2016)"),
        ("Brier Score", "Error cuadrático medio probabilístico (realismo del porcentaje)", "Predictivo y XAI",
         "Mide si los porcentajes de riesgo que entrega el modelo son realistas y confiables. Va de 0 (predicción perfecta) a 1 (pésima): mientras más cercano a 0, mejor coinciden las probabilidades con lo que ocurre de verdad (aquí predice 6,0 % vs. 6,2 % real).",
         "Promedio de (probabilidad predicha − resultado real 0 o 1)² en la partición de prueba. Complementa la curva de calibración por decil (G2).",
         "Riley et al. (2021)"),
        ("EPV", "Events Per Variable (Eventos por grado de libertad)", "Predictivo y XAI",
         "Chequeo de tamaño muestral: garantiza suficientes renuncias reales por cada variable del modelo para evitar sobreajuste.",
         "Renuncias únicas en entrenamiento / grados de libertad del modelo (aquí 598 / 37 = 16,2 ≥ 15).",
         "Riley et al. (2020); Collins et al. (2016)"),
        ("Embargo (5 meses)", "Ventana temporal de purga entre entrenamiento y prueba", "Predictivo y XAI",
         "Brecha vacía de 5 meses entre desarrollo y prueba para impedir que una misma renuncia a 6 meses aparezca en ambos lados.",
         "Bloquea feb–jun 2025 entre entrenamiento (hasta ene-2025) y prueba (desde jul-2025), garantizando cero fuga temporal.",
         "López de Prado (2018)"),
        ("Landmark mensual", "Evaluación transversal a nivel persona única", "Predictivo y XAI",
         "Evalúa el modelo mes por mes contando a cada persona una sola vez, evitando inflar métricas por repetir meses de quien sigue activo.",
         "Promedio de PR-AUC y ROC-AUC sobre los 12 cortes mensuales de prueba (1 fila pre-evento por persona en cada mes).",
         "van Houwelingen & Putter (2012)"),
        ("SHAP agrupado", "Valores de Shapley intervencionales por coaliciones", "Predictivo y XAI",
         "Explica cuánto empuja cada bloque de variables (clima de equipo, área, salario, etc.) el riesgo predicho; no implica causalidad.",
         "Permuta 15 coaliciones coherentes (agrupando variables acopladas como presencialidad × traslado) cumpliendo eficiencia exacta (< 1e-6).",
         "Lundberg & Lee (2017); Aas, Jullum & Løland (2021)"),
        ("Privacy by Design (n ≥ 20)", "Privacidad por diseño y supresión estadística", "Calidad y ética",
         "Regla ética que impide generar listas individuales de riesgo o mostrar tasas en grupos pequeños donde se podría identificar a alguien.",
         "Elimina emp_id de tablas predictivas en disco y deja en blanco toda celda o equipo con dotación promedio < 20 personas.",
         "Gobernanza People Analytics"),
    ]
    return pd.DataFrame(rows, columns=[
        "sigla", "nombre_completo", "categoria", "explicacion_simple", "que_calcula", "cita_corta"
    ])


def construir_bibliografia():
    """Bibliografía académica completa (formato APA) y marco legal chileno usados en el proyecto."""
    rows = [
        (1, "Inferencia causal", "Angrist & Pischke (2009)",
         "Angrist, J. D., & Pischke, J.-S. (2009). Mostly Harmless Econometrics: An Empiricist's Companion. Princeton University Press.",
         "Fundamento de sesgo de selección, regresión ajustada y modelos de efectos fijos bidireccionales (TWFE) en P4."),
        (2, "Inferencia causal", "Rosenbaum & Rubin (1983)",
         "Rosenbaum, P. R., & Rubin, D. B. (1983). The central role of the propensity score in observational studies for causal effects. Biometrika, 70(1), 41–55.",
         "Base teórica del puntaje de propensión (propensity score) utilizado en IPW y AIPW (P4 G1 y G3)."),
        (3, "Inferencia causal", "Hernán & Robins (2020)",
         "Hernán, M. A., & Robins, J. M. (2020). Causal Inference: What If. Chapman & Hall/CRC.",
         "Marco de resultados potenciales, estimandos ATE/contrafactual, ponderación IPW y doble robustez AIPW (P4)."),
        (4, "Inferencia causal", "Imbens & Wooldridge (2009)",
         "Imbens, G. W., & Wooldridge, J. M. (2009). Recent developments in the econometrics of program evaluation. Journal of Economic Literature, 47(1), 5–86.",
         "Evaluación de programas observacionales, solapamiento y control de rezagos en datos de panel (P4)."),
        (5, "Inferencia causal", "Chernozhukov et al. (2018)",
         "Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. The Econometrics Journal, 21(1), C1–C68.",
         "Cross-fitting agrupado por empleado y estimación doblemente robusta DML/Hájek-AIPW (P4 G1 y G3)."),
        (6, "Inferencia causal", "Kennedy (2023)",
         "Kennedy, E. H. (2023). Towards optimal doubly robust estimation of heterogeneous causal effects. Electronic Journal of Statistics, 17(2), 3008–3049.",
         "Estimación de efectos heterogéneos por subgrupo (CATE) proyectando scores doblemente robustos sin sobreajuste (P4)."),
        (7, "Inferencia causal", "Jordà (2005)",
         "Jordà, Ò. (2005). Estimation and inference of impulse responses by local projections. American Economic Review, 95(1), 161–182.",
         "Proyecciones Locales con efectos fijos de individuo y mes para identificar el efecto causal sobre desempeño eliminando U (P4)."),
        (8, "Inferencia causal", "Sun & Abraham (2021)",
         "Sun, L., & Abraham, S. (2021). Estimating dynamic treatment effects in event studies with heterogeneous treatment effects. Journal of Econometrics, 225(2), 175–199.",
         "Criterios de verificación de tendencias paralelas (placebos pre-tratamiento) y dinámica post-curso en estudios de eventos (P4)."),
        (9, "Inferencia causal", "VanderWeele & Ding (2017)",
         "VanderWeele, T. J., & Ding, P. (2017). Sensitivity analysis in observational research: Introducing the E-value. Annals of Internal Medicine, 167(4), 268–274.",
         "Métrica formal E-value de sensibilidad ante confusión no observada aplicable en empresas reales sin DGP conocido (P6)."),
        (10, "ROI y normativa Chile", "Schmidt & Hunter (1998)",
         "Schmidt, F. L., & Hunter, J. E. (1998). The validity and utility of selection methods in personnel psychology: Practical and theoretical implications of 85 years of research findings. Psychological Bulletin, 124(2), 262–274.",
         "Referencia de análisis de utilidad en economía laboral (SD_y = 20 %–40 % del salario anual; se adopta 15 % conservador en P4)."),
        (11, "ROI y normativa Chile", "Cascio & Boudreau (2011)",
         "Cascio, W. F., & Boudreau, J. W. (2011). Investing in People: Financial Impact of Human Resource Initiatives (2nd ed.). FT Press.",
         "Marco financiero de costo de rotación, valoración de horas laborales y ROI integral de iniciativas de capacitación (P4)."),
        (12, "ROI y normativa Chile", "Ley N° 19.518 (Chile)",
         "Congreso Nacional de Chile. (1997). Ley N° 19.518: Fija Nuevo Estatuto de Capacitación y Empleo (Franquicia Tributaria SENCE, Arts. 36 y 37).",
         "Cálculo de crédito tributario SENCE en P4: tramos Art. 37 en UTM sobre sueldo bruto, topes valor-hora y tope Art. 36 del 1 % de planilla imponible."),
        (13, "ROI y normativa Chile", "Ley N° 21.643 (Chile)",
         "Congreso Nacional de Chile. (2024). Ley N° 21.643 (Ley Karin): Modifica el Código del Trabajo en materia de prevención, investigación y sanción del acoso laboral, sexual o de violencia en el trabajo.",
         "Hito obligatorio de capacitación en agosto–septiembre 2024 en P3 (separado de la formación electiva para el ROI)."),
        (14, "Predictivo y XAI", "Collins et al. (2016)",
         "Collins, G. S., Ogundimu, E. O., & Altman, D. G. (2016). Sample size considerations for the external validation of a multivariable prognostic model: A resampling study. Statistics in Medicine, 35(2), 214–226.",
         "Criterio mínimo de eventos únicos (≥ 100) para validación externa confiable del modelo predictivo de renuncia (P5)."),
        (15, "Predictivo y XAI", "Riley et al. (2020 / 2021)",
         "Riley, R. D., Ensor, J., Snell, K. I. E., Harrell, F. E., Martin, G. P., Reitsma, J. B., Moons, K. G. M., Collins, G., & van Smeden, M. (2020). Calculating the sample size required for developing a clinical prediction model. BMJ, 368, m441; & Statistics in Medicine (2021).",
         "Estándar de suficiencia muestral (EPV ≥ 15 en entrenamiento y ≥ 200 eventos en prueba out-of-time) y calibración en P5."),
        (16, "Predictivo y XAI", "López de Prado (2018)",
         "López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley.",
         "Validación cruzada expansiva con purga y embargo estricto de 5 meses para eliminar traslape de etiquetas a 6m (P5)."),
        (17, "Predictivo y XAI", "van Houwelingen & Putter (2012)",
         "van Houwelingen, H., & Putter, H. (2012). Dynamic Prediction in Clinical Survival Analysis. Chapman & Hall/CRC.",
         "Evaluación Landmark transversal mensual para medir PR-AUC y ROC-AUC a nivel persona sin sesgo de supervivencia (P5)."),
        (18, "Predictivo y XAI", "Lundberg & Lee (2017); Aas et al. (2021)",
         "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions (SHAP). NeurIPS; & Aas, K., Jullum, M., & Løland, A. (2021). Explaining individual predictions when features are dependent: More accurate approximations to Shapley values. Artificial Intelligence, 298, 103502.",
         "Valores de Shapley agrupados por 15 coaliciones coherentes para evitar extrapolación off-manifold entre variables acopladas (P5 G3)."),
    ]
    return pd.DataFrame(rows, columns=[
        "orden", "categoria", "cita_corta", "referencia_apa", "uso_en_informe"
    ])


def construir_diccionario():
    desc_map = {
        ("Fact_Empleado_Mes", "emp_id"): "Identificador anónimo de la persona (PK parcial).",
        ("Dim_Empleado", "equipo_id"): "Equipo de referencia inicial en el CSV base (excluido al importar en Power Query para usar la asignación mensual vigente en Fact_Empleado_Mes).",
        ("Fact_Empleado_Mes", "mes"): "Primer día del mes observado (PK parcial; relaciona con Dim_Fecha).",
        ("Fact_Empleado_Mes", "equipo_id"): "Equipo vigente en el mes (FK a Dim_Equipo).",
        ("Fact_Empleado_Mes", "cargo_id"): "Cargo vigente en el mes; cambia con promociones (FK a Dim_Cargo).",
        ("Fact_Empleado_Mes", "antiguedad_meses"): "Meses cumplidos desde el ingreso al inicio del mes.",
        ("Fact_Empleado_Mes", "salario_mensual"): "Remuneración mensual bruta en CLP al inicio del mes.",
        ("Fact_Empleado_Mes", "desempeno"): "Evaluación de desempeño escala 1–5 medida al inicio del mes.",
        ("Fact_Empleado_Mes", "engagement"): "Índice de compromiso escala 0–100 al inicio del mes.",
        ("Fact_Empleado_Mes", "dias_habiles_mes"): "Días hábiles del mes en Chile (lun–vie sin feriados legales).",
        ("Fact_Empleado_Mes", "dias_politica_presencial"): "Días presenciales fijados por política del equipo ese mes.",
        ("Fact_Empleado_Mes", "dias_presenciales"): "Días efectivamente trabajados en modalidad presencial.",
        ("Fact_Empleado_Mes", "dias_teletrabajo"): "Días trabajables realizados en modalidad remota.",
        ("Fact_Empleado_Mes", "ausentismo_dias"): "Licencia médica + permisos (excluye vacaciones planificadas).",
        ("Fact_Empleado_Mes", "inicio_formacion_elec"): "Indicador 0/1: inicia formación electiva durante el mes (0 si salida_mes = 1).",
        ("Fact_Empleado_Mes", "renuncia_mes"): "Indicador 0/1: renuncia voluntaria durante el mes (resultado).",
        ("Fact_Empleado_Mes", "despido_mes"): "Indicador 0/1: desvinculación involuntaria (evento competidor).",
        ("Fact_Empleado_Mes", "salida_mes"): "Indicador 0/1: renuncia_mes + despido_mes.",
        ("Fact_Formacion", "costo_directo"): "Costo directo bruto del curso en CLP (precio mercado sin SENCE).",
        ("Fact_Formacion", "completo"): "Indicador 0/1: la persona completó el curso.",
        ("Efecto_Causal", "efecto_pp"): "Efecto causal estimado sobre renuncia 12m por oportunidad elegible de iniciación electiva en pp (negativo = reduce renuncia).",
        ("Efecto_Verdadero", "efecto_verdadero_pp"): "ATE contrafactual verdadero exacto del DGP a 12m (en pp) sobre la cohorte landmark elegible, incluyendo crossover y despido competitivo.",
        ("Efecto_Presencialidad", "efecto_anual_pp_por_dia_sem"): "Efecto anualizado en pp por +1 día presencial/semana estimado vía TWFE intra-equipo (equipo × tramo y mes × tramo).",
        ("Sensibilidad_U", "ee_mc_pp"): "Error estándar Monte Carlo (pp) sobre 20 réplicas con números aleatorios comunes (CRN).",
        ("ROI_Formacion", "escenario"): "Escenario usado para valorizar el ROI ('ROI Integral (Retención + Productividad)' o 'Solo Retención (sin productividad)').",
        ("ROI_Formacion", "beneficio_clp"): "Beneficio anual estimado solo por ahorro de retención (renuncias evitadas × salario anual tratados × 0,75×).",
        ("ROI_Formacion", "beneficio_productividad_clp"): "Beneficio anual estimado por ganancia causal de desempeño (+DE vía Proyecciones Locales FE empleado × SD_y = 15 % × salario anual de cursos completados).",
        ("ROI_Formacion", "credito_sence_est_clp"): "Crédito tributario SENCE estimado (Art. 37 sobre sueldo bruto en UTM y tope Art. 36 del 1 % planilla imponible RUT prorrateado aditivamente).",
        ("ROI_Formacion", "roi"): "Retorno neto (beneficio total − costo total) / costo total con costo directo bruto y horas efectivas por iniciación electiva.",
        ("ROI_Formacion", "roi_con_sence"): "Retorno neto incorporando Franquicia Tributaria SENCE (Ley N° 19.518 con tramos UTM brutos y tope legal 1 % planilla imponible a nivel RUT).",
        ("ROI_Formacion", "significativo_95"): "Indicador 0/1: 1 si el IC 95 % del escenario excluye cero; 0 si no es estadísticamente significativo.",
        ("Efecto_Productividad", "horizonte_mes"): "Mes relativo al curso electivo completado (h = −2, −1 placebos pre-tendencia; h = +1..+12 post-curso).",
        ("Efecto_Productividad", "efecto_desempeno_pts"): "Efecto causal estimado sobre desempeño (escala 1–5) vía Proyecciones Locales TWFE con FE emp_id + mes (elimina U).",
        ("Efecto_Productividad", "efecto_desempeno_de"): "Efecto causal sobre desempeño expresado en desviaciones estándar (DE) de la distribución de desempeño.",
        ("Glosario_Siglas", "sigla"): "Sigla o término técnico usado en el informe.",
        ("Glosario_Siglas", "explicacion_simple"): "Definición en lenguaje simple orientada a audiencias no especializadas.",
        ("Bibliografia", "referencia_apa"): "Referencia académica o normativa completa en formato APA.",
        ("Sensibilidad_ROI", "escenario"): "Escenario usado en la curva de sensibilidad ('ROI Integral (Retención + Productividad)' o 'Solo Retención (sin productividad)').",
        ("Pred_Riesgo_Agregado", "nivel_agregacion"): "Nivel de agregación ética ('Área', 'Área × Nivel', 'Equipo'); evita doble conteo y elimina emp_id.",
        ("Pred_Riesgo_Agregado", "prob_media_6m"): "Probabilidad promedio predicha de renuncia en t..t+5 (en blanco si n < 20).",
        ("Pred_Riesgo_Agregado", "pct_riesgo_alto"): "Proporción de dotación en riesgo alto según umbral operativo Top 10 % intra-mes unificado (en blanco si n < 20).",
        ("Curva_Captura", "pct_renuncias_capturadas"): "Proporción acumulada de renuncias 6m capturadas ordenando por cuantiles operativos intra-mes (coincide exacto al 10 % con recall_top10).",
        ("Metricas_Modelo", "recall_top10"): "Proporción de renuncias 6m capturadas por la selección operativa Top 10 % calculada estrictamente dentro de cada mes.",
        ("Metricas_Modelo", "precision_top10"): "Precisión positiva dentro del Top 10 % operativo seleccionado estrictamente intra-mes.",
        ("Metricas_Modelo", "pr_auc_persona"): "PR-AUC promedio sobre todos los cortes Landmark transversales mensuales de la partición (1 fila pre-evento por emp_id en cada mes, horizonte fijo 6m, sin truncamiento ni sesgo estacional).",
        ("Metricas_Modelo", "roc_auc_persona"): "ROC-AUC promedio sobre todos los cortes Landmark transversales mensuales de la partición (1 fila pre-evento por emp_id en cada mes, horizonte fijo 6m, sin truncamiento ni sesgo estacional).",
        ("Metricas_Modelo", "n_personas"): "Personas únicas evaluadas en la partición.",
        ("Metricas_Modelo", "n_renuncias_unicas"): "Personas únicas que registran renuncia voluntaria en la partición (base de cálculo EPV = n_renuncias_unicas / 37).",
        ("Importancia_SHAP", "modelo"): "Modelo predictivo explicado ('Regresión logística' o 'Gradient Boosting').",
        ("Importancia_SHAP", "variable"): "Coalición conceptual coherente de variables observables (15 bloques que agrupan familias acopladas como presencialidad × traslado, antigüedad, engagement, desempeño, área y mes).",
        ("Importancia_SHAP", "importancia_media_abs"): "Importancia media |phi_g| en escala de probabilidad mediante valores de Shapley intervencionales sobre 15 coaliciones coherentes (32 permutaciones antitéticas Monte Carlo, axioma de eficiencia < 1e-6).",
        ("Equidad", "tasa_seleccion"): "Proporción del grupo demográfico seleccionada en el Top 10 % operativo mensual unificado.",
        ("Equidad", "n_personas"): "Cantidad de personas distintas en el grupo demográfico dentro de la partición.",
        ("Equidad", "n_renuncias_unicas"): "Cantidad de personas distintas que renunciaron en el horizonte 6m dentro del grupo.",
    }

    rows = []
    dic_self_cols = [
        ("tabla", "object", "Nombre de la tabla física CSV documentada."),
        ("columna", "object", "Nombre del campo o columna dentro de la tabla."),
        ("tipo", "object", "Tipo de dato inferido en pandas al cargar la tabla."),
        ("descripcion", "object", "Definición funcional, metodológica y reglas de negocio del campo."),
    ]
    # Excluir tablas legadas que no pertenecen al modelo semántico activo en Power BI
    tablas_fuera_modelo = {"Dim_Calendario_Mes", "Param_Costos"}
    seen_tables = set()
    for folder in [DATA_DIR, MOD_DIR]:
        for csv_path in sorted(folder.glob("*.csv")):
            tname = csv_path.stem
            if tname in tablas_fuera_modelo:
                continue
            if tname == "Diccionario_Datos":
                for col, dtype, desc in dic_self_cols:
                    rows.append(dict(tabla=tname, columna=col, tipo=dtype, descripcion=desc))
                seen_tables.add(tname)
                continue
            df_head = pd.read_csv(csv_path, nrows=50)
            for col in df_head.columns:
                dtype = str(df_head[col].dtype)
                desc = desc_map.get((tname, col), f"Campo '{col}' de la tabla {tname}.")
                rows.append(dict(tabla=tname, columna=col, tipo=dtype, descripcion=desc))
            seen_tables.add(tname)

    if "Diccionario_Datos" not in seen_tables:
        for col, dtype, desc in dic_self_cols:
            rows.append(dict(tabla="Diccionario_Datos", columna=col, tipo=dtype, descripcion=desc))

    return pd.DataFrame(rows)


def main():
    val_df = correr_validaciones()
    sup_df = construir_supuestos()
    glo_df = construir_glosario()
    bib_df = construir_bibliografia()

    val_df.to_csv(MOD_DIR / "Validaciones.csv", index=False, encoding="utf-8")
    sup_df.to_csv(MOD_DIR / "Supuestos.csv", index=False, encoding="utf-8")
    glo_df.to_csv(MOD_DIR / "Glosario_Siglas.csv", index=False, encoding="utf-8")
    bib_df.to_csv(MOD_DIR / "Bibliografia.csv", index=False, encoding="utf-8")

    dic_df = construir_diccionario()
    dic_df.to_csv(MOD_DIR / "Diccionario_Datos.csv", index=False, encoding="utf-8")

    print("VALIDACIONES P6:")
    print(val_df.to_string(index=False))
    n_fail = int((val_df["resultado"] != "OK").sum())
    print(
        f"\nResumen: {len(val_df) - n_fail}/{len(val_df)} OK | Supuestos: {len(sup_df)} | "
        f"Glosario: {len(glo_df)} | Bibliografía: {len(bib_df)} | Diccionario: {len(dic_df)} columnas."
    )
    if n_fail > 0:
        raise SystemExit(f"FALLARON {n_fail} validaciones de calidad.")


if __name__ == "__main__":
    main()
