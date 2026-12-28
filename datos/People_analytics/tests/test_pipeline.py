"""
Suite de pruebas automatizadas de regresión (auditoría de datos, contratos, AST, privacidad, SENCE y PBIR/TMDL).
Ejecutar con: pytest -v   (o python -m unittest tests/test_pipeline.py)
"""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from generar_calidad_metadatos import (
    _verificar_aislamiento_causal_ast,
    _verificar_codigo_sin_oculto,
)

DATA_BASE = BASE / "data" / "Tablas_people_analytics"
DATA_MOD = BASE / "data" / "Tablas_modelos"
MODEL_DEF = BASE / "People_analytics_portafolio.SemanticModel" / "definition"
REPORT_DEF = BASE / "People_analytics_portafolio.Report" / "definition"


class TestPeopleAnalyticsPipeline(unittest.TestCase):
    def test_validaciones_todas_ok(self):
        val = pd.read_csv(DATA_MOD / "Validaciones.csv")
        self.assertEqual(len(val), 26, f"Se esperaban exactamente 26 controles en Validaciones.csv, obtenidos {len(val)}")
        fallas = val[val["resultado"] != "OK"]
        self.assertEqual(len(fallas), 0, f"Fallaron validaciones: {fallas.to_dict('records')}")

    def test_coherencia_edad_y_carrera_jr(self):
        emp = pd.read_csv(DATA_BASE / "Dim_Empleado.csv", parse_dates=["fecha_nacimiento", "fecha_ingreso"])
        edad_ing = (emp["fecha_ingreso"] - emp["fecha_nacimiento"]).dt.days / 365.25
        self.assertGreaterEqual(edad_ing.min(), 18.0, "Existen ingresos menores de 18 años")

        fact = pd.read_csv(DATA_BASE / "Fact_Empleado_Mes.csv")
        jr_5p = fact[(fact["cargo_id"].str.endswith("-N1")) & (fact["antiguedad_meses"] >= 60)]
        self.assertEqual(len(jr_5p), 0, "Existen Analistas Jr con 5+ años de antigüedad")

    def test_sin_formacion_en_mes_salida(self):
        fact = pd.read_csv(DATA_BASE / "Fact_Empleado_Mes.csv")
        colisiones = int(((fact["salida_mes"] == 1) & (fact["inicio_formacion_elec"] == 1)).sum())
        self.assertEqual(colisiones, 0, f"Existen {colisiones} filas con salida_mes == 1 e inicio_formacion_elec == 1")

    def test_epv_rango_completo_y_landmark_sin_inflacion(self):
        met = pd.read_csv(DATA_MOD / "Metricas_Modelo.csv")
        tr = met[met["particion"] == "entrenamiento"]
        self.assertEqual(len(tr), 2)
        for _, row in tr.iterrows():
            epv = float(row["n_renuncias_unicas"]) / 37.0
            self.assertGreaterEqual(
                epv, 15.0,
                f"{row['modelo']}: EPV insuficiente con 37 df ({epv:.2f} < 15.0)",
            )
            self.assertLess(
                float(row["pr_auc_persona"]), 0.30,
                f"{row['modelo']}: pr_auc_persona sospechosamente inflado por sesgo de supervivencia ({row['pr_auc_persona']})",
            )

    def test_privacidad_y_top10_unificado(self):
        self.assertFalse((DATA_MOD / "Pred_Riesgo.csv").exists(), "Archivo individual Pred_Riesgo.csv no debe existir")
        pr = pd.read_csv(DATA_MOD / "Pred_Riesgo_Agregado.csv")
        self.assertNotIn("emp_id", pr.columns)
        # Supresión n < 20
        chicos = pr[pr["n"] < 20]
        self.assertTrue(chicos[["prob_media_6m", "pct_riesgo_alto"]].isna().all().all())
        # Riesgo alto unificado en Top 10% (decil 10)
        area_pr = pr[(pr["nivel_agregacion"] == "Área") & (pr["particion"] == "prueba") & (pr["modelo"] == "Regresión logística")]
        pct_top = np.average(area_pr["pct_riesgo_alto"], weights=area_pr["n"])
        self.assertTrue(0.08 <= pct_top <= 0.12, f"pct_riesgo_alto promedio esperado ~10%, obtenido {pct_top:.2%}")

    def test_top10_mensual_unificado_sin_discordancia(self):
        met = pd.read_csv(DATA_MOD / "Metricas_Modelo.csv")
        cap = pd.read_csv(DATA_MOD / "Curva_Captura.csv")
        eq = pd.read_csv(DATA_MOD / "Equidad.csv")
        pr = pd.read_csv(DATA_MOD / "Pred_Riesgo_Agregado.csv")

        cap10 = cap[cap["pct_poblacion"] == 10.0].merge(met, on=["modelo", "particion"], how="inner")
        self.assertEqual(len(cap10), 6, "Deben existir las 6 combinaciones (2 modelos × 3 particiones)")

        for _, row in cap10.iterrows():
            mod = row["modelo"]
            part = row["particion"]
            diff_cap = abs(float(row["pct_renuncias_capturadas"]) - float(row["recall_top10"]))
            self.assertLess(
                diff_cap, 1e-4,
                f"Discordancia Curva_Captura@10% vs recall_top10 en ({mod}, {part}): {diff_cap:.6f}",
            )

            sub_eq = eq[(eq["modelo"] == mod) & (eq["particion"] == part)]
            sub_pr = pr[(pr["modelo"] == mod) & (pr["particion"] == part) & (pr["nivel_agregacion"] == "Área")]
            self.assertEqual(int(sub_pr["pct_riesgo_alto"].isna().sum()), 0, "Nivel Área no debe tener celdas suprimidas")

            tasa_eq = float(np.average(sub_eq["tasa_seleccion"], weights=sub_eq["n"]))
            tasa_pr = float(np.average(sub_pr["pct_riesgo_alto"], weights=sub_pr["n"]))
            self.assertLess(
                abs(tasa_eq - tasa_pr), 1e-4,
                f"Discordancia tasa Top 10% Equidad ({tasa_eq:.6f}) vs Pred_Riesgo_Agregado ({tasa_pr:.6f}) en ({mod}, {part})",
            )
            self.assertTrue(0.098 <= tasa_eq <= 0.102, f"Tasa Top 10% fuera de rango intra-mes en ({mod}, {part}): {tasa_eq:.4f}")

    def test_calibracion_out_of_time_sin_deriva(self):
        cal = pd.read_csv(DATA_MOD / "Calibracion.csv")
        for modelo in ["Regresión logística", "Gradient Boosting"]:
            sub = cal[(cal["modelo"] == modelo) & (cal["particion"] == "prueba")]
            p_m = np.average(sub["prob_media_pred"], weights=sub["n"])
            y_m = np.average(sub["tasa_observada"], weights=sub["n"])
            sesgo_rel = abs(p_m - y_m) / y_m
            self.assertLessEqual(sesgo_rel, 0.15, f"{modelo}: sesgo de calibración excesivo ({sesgo_rel:.1%})")

    def test_sence_respeta_tope_1pct_planilla(self):
        roi = pd.read_csv(DATA_MOD / "ROI_Formacion.csv")
        fact = pd.read_csv(DATA_BASE / "Fact_Empleado_Mes.csv", parse_dates=["mes"])
        f12 = fact[fact["mes"] >= fact["mes"].max() - pd.DateOffset(months=11)]
        tope_1pct = 0.01 * np.minimum(f12["salario_mensual"], 3_380_000).sum()
        self.assertIn("escenario", roi.columns)
        self.assertIn("beneficio_productividad_clp", roi.columns)
        for esc in ("ROI Integral (Retención + Productividad)", "Solo Retención (sin productividad)"):
            sub = roi[(roi["escenario"] == esc) & (roi["segmento_tipo"] == "Total")]
            self.assertEqual(len(sub), 1, f"Falta fila Total para escenario '{esc}'")
            cred_tot = float(sub["credito_sence_est_clp"].iloc[0])
            self.assertLessEqual(cred_tot, tope_1pct + 1.0)

    def test_productividad_fe_y_roi_integral_positivo(self):
        prod = pd.read_csv(DATA_MOD / "Efecto_Productividad.csv")
        pre = prod[prod["horizonte_mes"] < 0]
        post = prod[prod["horizonte_mes"] >= 1]
        self.assertGreaterEqual(len(pre), 2)
        self.assertEqual(len(post), 12)
        self.assertTrue((pre["p_valor"] > 0.05).all(), "Placebos pre-tendencia de desempeño deben ser n.s. (p > 0.05)")
        self.assertTrue((post["efecto_desempeno_pts"] > 0).all() and (post["p_valor"] < 0.01).all())

        roi = pd.read_csv(DATA_MOD / "ROI_Formacion.csv")
        row_int = roi[(roi["escenario"] == "ROI Integral (Retención + Productividad)") & (roi["segmento_tipo"] == "Total")].iloc[0]
        self.assertGreater(float(row_int["beneficio_productividad_clp"]), 0.0)
        self.assertGreater(float(row_int["roi"]), 0.0, "ROI Integral bruto debe ser positivo al incluir productividad FE")
        self.assertGreater(float(row_int["roi_con_sence"]), float(row_int["roi"]), "SENCE debe mejorar el ROI Integral")

        glo = pd.read_csv(DATA_MOD / "Glosario_Siglas.csv")
        bib = pd.read_csv(DATA_MOD / "Bibliografia.csv")
        self.assertGreaterEqual(len(glo), 20)
        self.assertGreaterEqual(len(bib), 15)

    def test_sence_tramo_15pct_activo_y_aditividad_rut(self):
        utm_clp = 69_000
        tope_imponible = 3_380_000

        roi = pd.read_csv(DATA_MOD / "ROI_Formacion.csv")
        sens_roi = pd.read_csv(DATA_MOD / "Sensibilidad_ROI.csv")
        fact = pd.read_csv(DATA_BASE / "Fact_Empleado_Mes.csv", parse_dates=["mes"])
        form = pd.read_csv(DATA_BASE / "Fact_Formacion.csv", parse_dates=["fecha_inicio"])
        cur = pd.read_csv(DATA_BASE / "Dim_Curso.csv")

        ini_12m = fact["mes"].max() - pd.DateOffset(months=11)
        f12 = fact[fact["mes"] >= ini_12m].copy()
        ff12 = form[(form["fecha_inicio"] >= ini_12m) & (form["tipo"] == "Electivo")].copy()
        ff12["mes"] = ff12["fecha_inicio"].values.astype("datetime64[M]")
        m = ff12.merge(f12[["emp_id", "mes", "salario_mensual"]], on=["emp_id", "mes"], how="left")
        m = m.merge(cur[["curso_id", "modalidad"]], on="curso_id", how="left")

        # 1) Existen capacitados en el tramo > 50 UTM ($3.450.000)
        n_tramo_15 = int((m["salario_mensual"] > 50 * utm_clp).sum())
        self.assertGreater(n_tramo_15, 0, "Deben existir capacitados con salario_mensual > 50 UTM en los últimos 12m")

        # 2) El crédito total es estrictamente menor que si se truncara salario a $3,38M antes del corte UTM
        vh = m["modalidad"].map({"Presencial": 10_800.0, "Mixta": 8_400.0, "Online": 6_720.0}).fillna(6_720.0)
        tope_curso = np.minimum(m["costo_directo"], m["horas"] * vh)
        elegible = (m["completo"] == 1) & (m["curso_id"] != "EL12")
        tope_1pct_rut = 0.01 * float(np.minimum(f12["salario_mensual"], tope_imponible).sum())

        sal_trunc = np.minimum(m["salario_mensual"], tope_imponible)
        tramo_trunc = np.select(
            [sal_trunc <= 25 * utm_clp, sal_trunc <= 50 * utm_clp],
            [1.00, 0.50],
            default=0.15,
        )
        cred_si_truncara = min(float(np.where(elegible, tope_curso * tramo_trunc, 0.0).sum()), tope_1pct_rut)

        roi_dgp = roi[roi["escenario"] == "Solo Retención (sin productividad)"]
        row_tot_dgp = roi_dgp[roi_dgp["segmento_tipo"] == "Total"].iloc[0]
        cred_tot = int(row_tot_dgp["credito_sence_est_clp"])
        self.assertLess(
            float(cred_tot), cred_si_truncara,
            "El crédito SENCE debe ser estrictamente menor que el obtenido truncando el salario a $3,38M antes del corte UTM",
        )
        self.assertLessEqual(float(cred_tot), tope_1pct_rut + 1.0)

        # 3) Coherencia económica en escenarios con beneficio > 0: SENCE mejora ROI y G6 crece con múltiplo
        for esc_pos in ("ROI Integral (Retención + Productividad)", "Solo Retención (sin productividad)"):
            row_p = roi[(roi["escenario"] == esc_pos) & (roi["segmento_tipo"] == "Total")].iloc[0]
            self.assertGreater(float(row_p["beneficio_clp"]) + float(row_p["beneficio_productividad_clp"]), 0.0)
            self.assertGreater(float(row_p["roi_con_sence"]), float(row_p["roi"]))
            sr_p = sens_roi[sens_roi["escenario"] == esc_pos].sort_values("multiplo_costo_reemplazo")
            self.assertTrue((np.diff(sr_p["roi"].to_numpy()) > 0).all(), f"Sensibilidad ROI ({esc_pos}) debe crecer con múltiplo")
            self.assertTrue((sr_p["roi_con_sence"] > sr_p["roi"]).all(), f"SENCE debe mejorar ROI en todo el rango ({esc_pos})")

        # 4) Aditividad exacta de segmentos respecto al Total RUT en los 2 escenarios
        for esc in ("ROI Integral (Retención + Productividad)", "Solo Retención (sin productividad)"):
            sub_e = roi[roi["escenario"] == esc]
            tot_e = int(sub_e.loc[sub_e["segmento_tipo"] == "Total", "credito_sence_est_clp"].iloc[0])
            for seg_tipo in ("Área", "Nivel", "Antigüedad"):
                suma_seg = int(sub_e.loc[sub_e["segmento_tipo"] == seg_tipo, "credito_sence_est_clp"].sum())
                self.assertAlmostEqual(
                    suma_seg, tot_e, delta=5,
                    msg=f"Suma SENCE en '{seg_tipo}' ({suma_seg}) no cuadra con Total RUT ({tot_e}) en '{esc}'",
                )

    def test_shap_coaliciones_coherentes_sin_extrapolacion(self):
        imp = pd.read_csv(DATA_MOD / "Importancia_SHAP.csv")
        for mod in ("Regresión logística", "Gradient Boosting"):
            sub = imp[imp["modelo"] == mod].sort_values("importancia_media_abs", ascending=False)
            self.assertEqual(len(sub), 15, f"Se esperaban 15 coaliciones coherentes en {mod}, obtenidas {len(sub)}")
            self.assertIn("Presencialidad y traslado", set(sub["variable"]))
            self.assertNotIn("Interacción presencialidad × traslado", set(sub["variable"]))
            self.assertNotEqual(
                sub.iloc[0]["variable"], "Presencialidad y traslado",
                f"Posible extrapolación off-manifold: Presencialidad y traslado no debe dominar artificialmente en {mod}",
            )

    def test_auditoria_ast_sin_atajos(self):
        self.assertTrue(_verificar_codigo_sin_oculto(BASE / "modelo_predictivo.py"))
        self.assertTrue(_verificar_aislamiento_causal_ast(BASE / "analisis_causal_roi.py"))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # 1) String largo (>= 120 chars) con ruta _oculto NO debe evadir la auditoría
            p_largo = tmp / "evasion_larga.py"
            relleno = "x" * 160
            p_largo.write_text(f'RUTA = "data/_oculto/oculto_empleados.csv?pad={relleno}"\n', encoding="utf-8")
            self.assertFalse(_verificar_codigo_sin_oculto(p_largo))

            # 2) f-string y acceso por atributo/clave deben ser detectados
            p_fstr = tmp / "evasion_fstr.py"
            p_fstr.write_text('carpeta = "_oculto"\nx = f"data/{carpeta}/a.csv"\n', encoding="utf-8")
            self.assertFalse(_verificar_codigo_sin_oculto(p_fstr))

            p_attr = tmp / "evasion_attr.py"
            p_attr.write_text("val = df.motivacion_U\n", encoding="utf-8")
            self.assertFalse(_verificar_codigo_sin_oculto(p_attr))

            # 3) Aislamiento causal: prohibido usar latentes en funciones observacionales
            src_real = (BASE / "analisis_causal_roi.py").read_text(encoding="utf-8")
            p_causal_fuga = tmp / "causal_con_fuga.py"
            p_causal_fuga.write_text(
                src_real.replace(
                    "def matriz_covariables(df):",
                    "def matriz_covariables(df):\n    _fuga = 'apoyo_jefatura'",
                ),
                encoding="utf-8",
            )
            self.assertFalse(_verificar_aislamiento_causal_ast(p_causal_fuga))

    def test_modelo_tmdl_y_referencias_pbir(self):
        model_txt = (MODEL_DEF / "model.tmdl").read_text(encoding="utf-8")
        self.assertIn("ref table Dim_Banda_Antiguedad", model_txt)
        entities = {}
        for tf in (MODEL_DEF / "tables").glob("*.tmdl"):
            txt = tf.read_text(encoding="utf-8")
            m = re.search(r"^table\s+(?:'([^']+)'|([^\s]+))", txt, re.M)
            if not m:
                continue
            tname = m.group(1) or m.group(2)
            props = {mm.group(1) or mm.group(2) for mm in re.finditer(r"^\s*(?:column|measure)\s+(?:'([^']+)'|([^\s=]+))", txt, re.M)}
            entities[tname] = props

        bad = []

        def walk(obj, ctx):
            if isinstance(obj, dict):
                for kind in ("Column", "Measure"):
                    if kind in obj and isinstance(obj[kind], dict):
                        ent = obj[kind].get("Expression", {}).get("SourceRef", {}).get("Entity")
                        prop = obj[kind].get("Property")
                        if ent and prop and (ent not in entities or prop not in entities[ent]):
                            bad.append(f"{ctx}: {ent}.{prop}")
                for v in obj.values():
                    walk(v, ctx)
            elif isinstance(obj, list):
                for it in obj:
                    walk(it, ctx)

        for vf in (REPORT_DEF / "pages").glob("*/visuals/*/visual.json"):
            walk(json.loads(vf.read_text(encoding="utf-8")), vf.parent.name)
        self.assertEqual(bad, [], f"Referencias PBIR inválidas: {bad[:10]}")

    def test_higiene_kimball_tmdl_y_pbir(self):
        model_txt = (MODEL_DEF / "model.tmdl").read_text(encoding="utf-8")
        rel_txt = (MODEL_DEF / "relationships.tmdl").read_text(encoding="utf-8")

        # 1) Eliminación de tablas obsoletas (Dim_calendario_mes, Param_costos), preservación de Monte_Carlo y existencia de Dim_Metodo + Dim_Escenario_ROI
        self.assertNotIn("dim_calendario_mes", model_txt.lower(), "Dim_calendario_mes (snowflake) no debe existir en model.tmdl")
        self.assertFalse((MODEL_DEF / "tables" / "Dim_calendario_mes.tmdl").exists(), "Archivo Dim_calendario_mes.tmdl no debe existir")
        self.assertNotIn("param_costos", model_txt.lower(), "Param_costos (huérfana) no debe existir en model.tmdl")
        self.assertFalse((MODEL_DEF / "tables" / "Param_costos.tmdl").exists(), "Archivo Param_costos.tmdl no debe existir")
        self.assertIn("ref table Monte_Carlo", model_txt, "Monte_Carlo debe mantenerse en model.tmdl")
        self.assertIn("ref table Dim_Metodo", model_txt, "Dim_Metodo debe estar referenciada en model.tmdl")
        self.assertTrue((MODEL_DEF / "tables" / "Dim_Metodo.tmdl").exists(), "Falta Dim_Metodo.tmdl")
        self.assertIn("toColumn: Dim_Metodo.metodo", rel_txt, "Dim_Metodo debe estar relacionada en relationships.tmdl")
        self.assertIn("ref table Dim_Escenario_ROI", model_txt, "Dim_Escenario_ROI debe estar referenciada en model.tmdl")
        self.assertTrue((MODEL_DEF / "tables" / "Dim_Escenario_ROI.tmdl").exists(), "Falta Dim_Escenario_ROI.tmdl")
        self.assertIn("toColumn: Dim_Escenario_ROI.escenario", rel_txt, "Dim_Escenario_ROI debe estar relacionada en relationships.tmdl")

        # 1b) Todas las particiones CSV en Power Query usan QuoteStyle.Csv y Diccionario excluye tablas fuera del modelo
        for tf in (MODEL_DEF / "tables").glob("*.tmdl"):
            t_txt = tf.read_text(encoding="utf-8")
            if "Csv.Document" in t_txt:
                self.assertNotIn("QuoteStyle.None", t_txt, f"{tf.name} aún usa QuoteStyle.None en vez de QuoteStyle.Csv")
        dic = pd.read_csv(DATA_MOD / "Diccionario_Datos.csv")
        self.assertNotIn("Dim_Calendario_Mes", set(dic["tabla"]))
        self.assertNotIn("Param_Costos", set(dic["tabla"]))

        # 2) Columnas dimensionales / no aditivas clave con summarizeBy: none
        esperados_none = [
            ("Fact_empleado_mes", "engagement"),
            ("Fact_empleado_mes", "desempeno"),
            ("Dim_Fecha", "anio"),
            ("Dim_cargo", "nivel"),
        ]
        for tabla, col in esperados_none:
            tpath = MODEL_DEF / "tables" / f"{tabla}.tmdl"
            txt = tpath.read_text(encoding="utf-8")
            patron = rf"^\tcolumn\s+{re.escape(col)}\b([\s\S]*?)(?=^\t(?:column|measure|partition)\b|\Z)"
            m = re.search(patron, txt, re.M)
            self.assertIsNotNone(m, f"No se encontró columna {tabla}.{col} en {tpath.name}")
            bloque = m.group(1)
            m_sum = re.search(r"^\t\tsummarizeBy:\s*(\w+)", bloque, re.M)
            self.assertIsNotNone(m_sum, f"Falta propiedad summarizeBy en {tabla}.{col}")
            self.assertEqual(
                m_sum.group(1), "none",
                f"{tabla}.{col} debe tener summarizeBy: none, encontrado: {m_sum.group(1)}",
            )

        # 3) Todos los page.json y visual.json del reporte PBIR son JSON válidos (incl. P7 y 5 hojas Tooltip)
        page_files = list((REPORT_DEF / "pages").glob("*/page.json"))
        visual_files = list((REPORT_DEF / "pages").glob("*/visuals/*/visual.json"))
        self.assertGreaterEqual(len(page_files), 12, "Se esperaban 7 páginas visibles + 5 páginas Tooltip en PBIR")
        self.assertGreater(len(visual_files), 0, "No se encontraron visual.json en el reporte PBIR")

        for pf in page_files:
            data_p = json.loads(pf.read_text(encoding="utf-8"))
            self.assertIsInstance(data_p, dict)

        for vf in visual_files:
            data_v = json.loads(vf.read_text(encoding="utf-8"))
            self.assertIsInstance(data_v, dict)

        # Reutiliza chequeo integral de referencias (Entity, Property)
        self.test_modelo_tmdl_y_referencias_pbir()

    def test_manifiesto_auditoria_presente(self):
        mpath = BASE / "data" / "audit_manifest.json"
        self.assertTrue(mpath.exists(), "Falta data/audit_manifest.json (ejecutar run_pipeline.py)")
        m = json.loads(mpath.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(m.get("artifacts", {})), 20)


if __name__ == "__main__":
    unittest.main()
