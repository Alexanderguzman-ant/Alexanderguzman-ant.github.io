#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
exportar_web_json.py — Exporta datos agregados para el dashboard web interactivo
================================================================================
Lee las tablas CSV verificadas en `data/Tablas_people_analytics/` y `data/Tablas_modelos/`
(sin tocar `data/_oculto/` ni exponer `emp_id` ni puntajes individuales) y genera
`../../assets/people-analytics/dashboard_data.json` para `people-analytics.html`.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_BASE = BASE / "data" / "Tablas_people_analytics"
DATA_MOD = BASE / "data" / "Tablas_modelos"
OUT_PATH = BASE.parents[1] / "assets" / "people-analytics" / "dashboard_data.json"

NIVEL_MAP = {1: "Analista Jr", 2: "Analista", 3: "Senior", 4: "Jefatura"}
BANDAS_ORDEN = ["0-1 año", "1-3 años", "3-5 años", "5+ años"]
NIVELES_ORDEN = ["Analista Jr", "Analista", "Senior", "Jefatura"]
MESES_ES = {
    1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic",
}


def asignar_banda(ant):
    return np.where(
        ant < 12, "0-1 año",
        np.where(ant < 36, "1-3 años", np.where(ant < 60, "3-5 años", "5+ años")),
    )


def r_or_none(val, ndigits=4):
    if pd.isna(val):
        return None
    return round(float(val), ndigits)


def build_p1_p2_p3(fact, form, dim_eq, dim_cargo, dim_curso):
    fact = fact.copy()
    form = form.copy()
    fact["mes"] = pd.to_datetime(fact["mes"])
    form["fecha_inicio"] = pd.to_datetime(form["fecha_inicio"])
    form["mes"] = form["fecha_inicio"].values.astype("datetime64[M]")

    fact = fact.merge(dim_eq[["equipo_id", "area"]], on="equipo_id", how="left")
    fact = fact.merge(dim_cargo[["cargo_id", "nivel"]], on="cargo_id", how="left")
    fact["nombre_nivel"] = fact["nivel"].map(NIVEL_MAP)
    fact["banda"] = asignar_banda(fact["antiguedad_meses"].to_numpy())
    fact["ingreso_flag"] = (fact["antiguedad_meses"] == 0).astype(int)
    fact["ausencia_total"] = fact["dias_licencia"] + fact["dias_vacaciones"] + fact["dias_permiso"]

    form = form.merge(
        fact[["emp_id", "mes", "equipo_id", "area", "nombre_nivel", "banda"]],
        on=["emp_id", "mes"], how="left"
    )
    form = form.merge(dim_curso[["curso_id", "categoria", "modalidad", "nombre"]], on="curso_id", how="left")

    meses = sorted(fact["mes"].unique())
    meses_str = [pd.Timestamp(m).strftime("%Y-%m") for m in meses]
    max_mes = meses[-1]
    ini_12m = max_mes - pd.DateOffset(months=11)
    ini_12m_aa = ini_12m - pd.DateOffset(months=12)
    fin_12m_aa = max_mes - pd.DateOffset(months=12)
    areas = sorted(dim_eq["area"].unique().tolist())

    # --- P1: Series mensuales y KPIs por Área ("Todas" + 6 áreas) ---
    p1_by_area = {}
    for scope in ["Todas"] + areas:
        sub = fact if scope == "Todas" else fact[fact["area"] == scope]
        sub_f = form if scope == "Todas" else form[form["area"] == scope]

        m_grp = sub.groupby("mes").agg(
            dot=("emp_id", "size"),
            ing=("ingreso_flag", "sum"),
            sal=("salida_mes", "sum"),
            ren=("renuncia_mes", "sum"),
            des=("despido_mes", "sum"),
            pres=("dias_presenciales", "sum"),
            tele=("dias_teletrabajo", "sum"),
            aus=("ausentismo_dias", "sum"),
            hab=("dias_habiles_mes", "sum"),
            eng=("engagement", "mean"),
            h_elec=("horas_formacion_elec", "sum"),
            h_obl=("horas_formacion_obl", "sum"),
            ren_temp=("renuncia_mes", lambda s: int(s[sub.loc[s.index, "antiguedad_meses"] < 12].sum())),
            dot_temp=("antiguedad_meses", lambda s: int((s < 12).sum())),
        ).reindex(meses, fill_value=0)

        # Rolling 12m rotation (first 11 months None by design)
        rot_vol_12m = []
        rot_inv_12m = []
        for i in range(len(meses)):
            if i < 11:
                rot_vol_12m.append(None)
                rot_inv_12m.append(None)
            else:
                w = m_grp.iloc[i - 11:i + 1]
                d_avg = w["dot"].mean()
                rot_vol_12m.append(round(float(w["ren"].sum() / d_avg * 100), 2) if d_avg > 0 else None)
                rot_inv_12m.append(round(float(w["des"].sum() / d_avg * 100), 2) if d_avg > 0 else None)

        # KPIs at closing 12m and AA
        f12 = sub[sub["mes"] >= ini_12m]
        f12_aa = sub[(sub["mes"] >= ini_12m_aa) & (sub["mes"] <= fin_12m_aa)]
        last_m = m_grp.loc[max_mes]
        last_m_aa = m_grp.loc[fin_12m_aa]

        dot_cierre = int(last_m["dot"] - last_m["sal"])
        dot_cierre_aa = int(last_m_aa["dot"] - last_m_aa["sal"])
        dot_avg_12m = float(f12.groupby("mes")["emp_id"].size().mean())
        dot_avg_12m_aa = float(f12_aa.groupby("mes")["emp_id"].size().mean())
        ren_12m = int(f12["renuncia_mes"].sum())
        ren_12m_aa = int(f12_aa["renuncia_mes"].sum())
        des_12m = int(f12["despido_mes"].sum())

        rot_vol = ren_12m / dot_avg_12m * 100.0
        rot_vol_aa = ren_12m_aa / dot_avg_12m_aa * 100.0
        rot_inv = des_12m / dot_avg_12m * 100.0

        f12_t = f12[f12["antiguedad_meses"] < 12]
        f12_t_aa = f12_aa[f12_aa["antiguedad_meses"] < 12]
        dot_t_avg = float(f12_t.groupby("mes")["emp_id"].size().mean()) if not f12_t.empty else 0.0
        dot_t_avg_aa = float(f12_t_aa.groupby("mes")["emp_id"].size().mean()) if not f12_t_aa.empty else 0.0
        rot_temp = float(f12_t["renuncia_mes"].sum() / dot_t_avg * 100.0) if dot_t_avg > 0 else 0.0
        rot_temp_aa = float(f12_t_aa["renuncia_mes"].sum() / dot_t_avg_aa * 100.0) if dot_t_avg_aa > 0 else 0.0

        ff12_e = sub_f[(sub_f["mes"] >= ini_12m) & (sub_f["tipo"] == "Electivo")]
        ff12_e_aa = sub_f[(sub_f["mes"] >= ini_12m_aa) & (sub_f["mes"] <= fin_12m_aa) & (sub_f["tipo"] == "Electivo")]
        part_12m = float(ff12_e["emp_id"].nunique() / dot_avg_12m * 100.0) if dot_avg_12m > 0 else 0.0
        part_12m_aa = float(ff12_e_aa["emp_id"].nunique() / dot_avg_12m_aa * 100.0) if dot_avg_12m_aa > 0 else 0.0
        hrs_elec_pp = float(f12["horas_formacion_elec"].sum() / dot_avg_12m) if dot_avg_12m > 0 else 0.0

        tele_pct = float(last_m["tele"] / max(last_m["pres"] + last_m["tele"], 1) * 100.0)
        tele_pct_aa = float(last_m_aa["tele"] / max(last_m_aa["pres"] + last_m_aa["tele"], 1) * 100.0)
        aus_pct = float(last_m["aus"] / max(last_m["hab"], 1) * 100.0)
        aus_pct_aa = float(last_m_aa["aus"] / max(last_m_aa["hab"], 1) * 100.0)
        eng_val = float(last_m["eng"])
        eng_val_aa = float(last_m_aa["eng"])

        # Puente 60m exacto: base (inicio dic-2021) + ingresos(m1..m59) - renuncias(m0..m59) - despidos(m0..m59) == cierre(fin nov-2026)
        dot_base_60m = int(m_grp.iloc[0]["dot"])
        ing_60m = int(m_grp.iloc[1:]["ing"].sum())
        ren_60m = int(m_grp["ren"].sum())
        des_60m = int(m_grp["des"].sum())
        # Note exact bridge reconciliation: start + ing(m1..m59) - ren(m0..m58) - des(m0..m58) == end
        # (for areas, transfers can slightly differ if any; check exact diff)
        p1_by_area[scope] = {
            "kpis": {
                "dot_cierre": dot_cierre,
                "dot_cierre_aa": dot_cierre_aa,
                "rot_vol_12m": round(rot_vol, 1),
                "rot_vol_12m_aa": round(rot_vol_aa, 1),
                "renuncias_12m": ren_12m,
                "rot_inv_12m": round(rot_inv, 1),
                "despidos_12m": des_12m,
                "rot_temp_12m": round(rot_temp, 1),
                "rot_temp_12m_aa": round(rot_temp_aa, 1),
                "part_elec_12m": round(part_12m, 1),
                "part_elec_12m_aa": round(part_12m_aa, 1),
                "hrs_elec_pp": round(hrs_elec_pp, 2),
                "tele_pct": round(tele_pct, 1),
                "tele_pct_aa": round(tele_pct_aa, 1),
                "aus_pct": round(aus_pct, 1),
                "aus_pct_aa": round(aus_pct_aa, 1),
                "engagement": round(eng_val, 1),
                "engagement_aa": round(eng_val_aa, 1),
                "personas_elec_12m": int(ff12_e["emp_id"].nunique()),
                "inscripciones_elec_12m": int(len(ff12_e)),
                "tasa_fin_12m": round(float(ff12_e["completo"].mean() * 100.0), 1) if len(ff12_e) else 0.0,
                "inversion_elec_12m": int(round(ff12_e["costo_directo"].sum())),
            },
            "series": {
                "dot": [int(d - s) for d, s in zip(m_grp["dot"], m_grp["sal"])],
                "ing": [int(x) for x in m_grp["ing"]],
                "sal": [int(x) for x in m_grp["sal"]],
                "rot_vol_12m": rot_vol_12m,
                "rot_inv_12m": rot_inv_12m,
                "h_elec": [round(float(x), 1) for x in m_grp["h_elec"]],
                "h_obl": [round(float(x), 1) for x in m_grp["h_obl"]],
            },
            "puente_60m": {
                "base": dot_base_60m,
                "ingresos": ing_60m,
                "renuncias": -ren_60m,
                "despidos": -des_60m,
                "cierre": dot_cierre,
            },
        }

    # --- P1 G3 (Rotación por área 12m), G4 (Rotación por banda 12m), G5 (Modalidad 60m por área) ---
    f12_all = fact[fact["mes"] >= ini_12m]
    rot_area = []
    for a in areas:
        sa = f12_all[f12_all["area"] == a]
        d_avg = sa.groupby("mes")["emp_id"].size().mean()
        r_sum = int(sa["renuncia_mes"].sum())
        rot_area.append({"area": a, "rot": round(float(r_sum / d_avg * 100), 1), "ren": r_sum, "dot": round(float(d_avg), 1)})
    rot_area.sort(key=lambda x: x["rot"], reverse=True)

    rot_banda = []
    for b in BANDAS_ORDEN:
        sb = f12_all[f12_all["banda"] == b]
        d_avg = sb.groupby("mes")["emp_id"].size().mean()
        r_sum = int(sb["renuncia_mes"].sum())
        rot_banda.append({"banda": b, "rot": round(float(r_sum / d_avg * 100), 1), "ren": r_sum, "dot": round(float(d_avg), 1)})

    mod_area = []
    for a in areas:
        sa = fact[fact["area"] == a]
        pres = float(sa["dias_presenciales"].sum())
        tele = float(sa["dias_teletrabajo"].sum())
        aus = float(sa["ausencia_total"].sum())
        tot = pres + tele + aus
        mod_area.append({
            "area": a,
            "pres_pct": round(pres / tot * 100, 1),
            "tele_pct": round(tele / tot * 100, 1),
            "aus_pct": round(aus / tot * 100, 1),
        })

    # --- P2: Curva retención (tabla de vida sintética 0..59m), Heatmap Área×Banda, Estacionalidad, Equipos ---
    surv_rows = []
    S = 1.0
    for t in range(60):
        st = fact[fact["antiguedad_meses"] == t]
        n_risk = len(st)
        if n_risk < 10:
            break
        q = float(st["renuncia_mes"].sum()) / n_risk
        S *= (1.0 - q)
        surv_rows.append({"mes_ant": t, "retencion_pct": round(S * 100, 2), "n": int(n_risk)})

    hm_rot = []
    for a in areas:
        row_vals = []
        for b in BANDAS_ORDEN:
            sub = f12_all[(f12_all["area"] == a) & (f12_all["banda"] == b)]
            d_avg = float(sub.groupby("mes")["emp_id"].size().mean()) if not sub.empty else 0.0
            if d_avg < 20:
                row_vals.append({"rot": None, "dot": round(d_avg, 1), "ren": int(sub["renuncia_mes"].sum())})
            else:
                r_sum = int(sub["renuncia_mes"].sum())
                row_vals.append({"rot": round(r_sum / d_avg * 100, 1), "dot": round(d_avg, 1), "ren": r_sum})
        hm_rot.append({"area": a, "celdas": row_vals})

    fact["mes_num"] = fact["mes"].dt.month
    estac = []
    for mn in range(1, 13):
        sm = fact[fact["mes_num"] == mn]
        estac.append({
            "mes": MESES_ES[mn],
            "tasa_pct": round(float(sm["renuncia_mes"].mean() * 100), 2),
        })

    # Equipos (12m): dotación promedio, rotación, participación electiva (para P2 G5/G6 y P3 G6)
    ff12_all = form[(form["mes"] >= ini_12m) & (form["tipo"] == "Electivo")]
    emp_rot_12m = float(f12_all["renuncia_mes"].sum() / f12_all.groupby("mes")["emp_id"].size().mean() * 100.0)
    equipos = []
    for eq_id, grp in f12_all.groupby("equipo_id"):
        area = str(grp["area"].iloc[0])
        d_avg = float(grp.groupby("mes")["emp_id"].size().mean())
        r_sum = int(grp["renuncia_mes"].sum())
        rot = float(r_sum / d_avg * 100.0) if d_avg > 0 else 0.0
        n_elec = int(ff12_all[ff12_all["equipo_id"] == eq_id]["emp_id"].nunique())
        part = float(n_elec / d_avg * 100.0) if d_avg > 0 else 0.0
        equipos.append({
            "equipo_id": eq_id,
            "area": area,
            "dot": round(d_avg, 1),
            "ren": r_sum,
            "rot": round(rot, 1),
            "brecha_pp": round(rot - emp_rot_12m, 1),
            "part_elec": round(part, 1),
        })
    top10_eq = sorted([e for e in equipos if e["dot"] >= 20], key=lambda x: x["rot"], reverse=True)[:10]

    # --- P3: Participación por área, Heatmap Nivel×Banda, Inversión por categoría ---
    part_area = []
    for a in areas:
        sa = f12_all[f12_all["area"] == a]
        d_avg = float(sa.groupby("mes")["emp_id"].size().mean())
        n_e = int(ff12_all[ff12_all["area"] == a]["emp_id"].nunique())
        part_area.append({"area": a, "part": round(n_e / d_avg * 100, 1), "personas": n_e, "dot": round(d_avg, 1)})
    part_area.sort(key=lambda x: x["part"], reverse=True)

    hm_form = []
    for niv in NIVELES_ORDEN:
        row_vals = []
        for b in BANDAS_ORDEN:
            sub = f12_all[(f12_all["nombre_nivel"] == niv) & (f12_all["banda"] == b)]
            d_avg = float(sub.groupby("mes")["emp_id"].size().mean()) if not sub.empty else 0.0
            if d_avg < 20:
                row_vals.append({"part": None, "dot": round(d_avg, 1), "personas": 0})
            else:
                n_e = int(ff12_all[(ff12_all["nombre_nivel"] == niv) & (ff12_all["banda"] == b)]["emp_id"].nunique())
                row_vals.append({"part": round(n_e / d_avg * 100, 1), "dot": round(d_avg, 1), "personas": n_e})
        hm_form.append({"nivel": niv, "celdas": row_vals})

    inv_cat = []
    for cat, grp in ff12_all.groupby("categoria"):
        inv_cat.append({
            "categoria": str(cat),
            "inversion_clp": int(round(grp["costo_directo"].sum())),
            "inscripciones": int(len(grp)),
            "tasa_fin": round(float(grp["completo"].mean() * 100), 1),
        })
    inv_cat.sort(key=lambda x: x["inversion_clp"], reverse=True)

    return {
        "meses": meses_str,
        "areas": areas,
        "bandas": BANDAS_ORDEN,
        "niveles": NIVELES_ORDEN,
        "p1_by_area": p1_by_area,
        "p1_rot_area": rot_area,
        "p1_rot_banda": rot_banda,
        "p1_mod_area": mod_area,
        "p2_supervivencia": surv_rows,
        "p2_heatmap": hm_rot,
        "p2_estacionalidad": estac,
        "p2_equipos": equipos,
        "p2_top10": top10_eq,
        "p3_part_area": part_area,
        "p3_heatmap": hm_form,
        "p3_inv_cat": inv_cat,
    }


def build_p4_p5_p6_p7():
    ef_c = pd.read_csv(DATA_MOD / "Efecto_Causal.csv")
    ef_v = pd.read_csv(DATA_MOD / "Efecto_Verdadero.csv")
    sens_u = pd.read_csv(DATA_MOD / "Sensibilidad_U.csv")
    ef_pres = pd.read_csv(DATA_MOD / "Efecto_Presencialidad.csv")
    ef_prod = pd.read_csv(DATA_MOD / "Efecto_Productividad.csv")
    roi = pd.read_csv(DATA_MOD / "ROI_Formacion.csv")
    sens_roi = pd.read_csv(DATA_MOD / "Sensibilidad_ROI.csv")

    met = pd.read_csv(DATA_MOD / "Metricas_Modelo.csv")
    cap = pd.read_csv(DATA_MOD / "Curva_Captura.csv")
    cal = pd.read_csv(DATA_MOD / "Calibracion.csv")
    shap = pd.read_csv(DATA_MOD / "Importancia_SHAP.csv")
    pred_ag = pd.read_csv(DATA_MOD / "Pred_Riesgo_Agregado.csv")
    eq = pd.read_csv(DATA_MOD / "Equidad.csv")

    val = pd.read_csv(DATA_MOD / "Validaciones.csv")
    sup = pd.read_csv(DATA_MOD / "Supuestos.csv")
    dic = pd.read_csv(DATA_MOD / "Diccionario_Datos.csv")
    glo = pd.read_csv(DATA_MOD / "Glosario_Siglas.csv")
    bib = pd.read_csv(DATA_MOD / "Bibliografia.csv")

    # P4 G1 (Total methods)
    met_order = ["Ingenuo", "Regresión ajustada", "IPW", "AIPW"]
    g1_rows = []
    sub_tot = ef_c[ef_c["segmento_tipo"] == "Total"].set_index("metodo")
    for m in met_order:
        r = sub_tot.loc[m]
        g1_rows.append({
            "metodo": m,
            "efecto_pp": round(float(r["efecto_pp"]), 2),
            "ic_inf": round(float(r["ic95_inf_pp"]), 2),
            "ic_sup": round(float(r["ic95_sup_pp"]), 2),
            "n_trat": int(r["n_tratados"]),
            "n_ctrl": int(r["n_controles"]),
        })

    # P4 G2 (Heterogeneous true effect by segment type)
    g2_by_seg = {}
    for st in ["Nivel", "Área", "Antigüedad"]:
        s = ef_v[ef_v["segmento_tipo"] == st].copy()
        if st == "Nivel":
            s["ord"] = s["segmento"].map({k: i for i, k in enumerate(NIVELES_ORDEN)})
            s = s.sort_values("ord")
        elif st == "Antigüedad":
            s["ord"] = s["segmento"].map({k: i for i, k in enumerate(BANDAS_ORDEN)})
            s = s.sort_values("ord")
        else:
            s = s.sort_values("efecto_verdadero_pp")
        g2_by_seg[st] = [
            {"segmento": str(r["segmento"]), "efecto_pp": round(float(r["efecto_verdadero_pp"]), 2), "ee_pp": round(float(r["ee_pp"]), 3)}
            for _, r in s.iterrows()
        ]
    ate_total = round(float(ef_v.loc[ef_v["segmento_tipo"] == "Total", "efecto_verdadero_pp"].iloc[0]), 2)

    # P4 G3 (Sensibilidad U)
    fuerzas = sorted(sens_u["fuerza_U"].unique().tolist())
    g3_series = {}
    for m in met_order:
        sm = sens_u[sens_u["metodo"] == m].sort_values("fuerza_U")
        g3_series[m] = [round(float(x), 2) for x in sm["efecto_pp"]]

    # P4 G4 (Presencialidad TWFE)
    pres_order = ["> 60 min", "31–60 min", "≤ 30 min", "Total"]
    ep_idx = ef_pres.set_index("grupo_traslado")
    g4_rows = []
    for g in pres_order:
        r = ep_idx.loc[g]
        g4_rows.append({
            "grupo": g,
            "efecto_pp": round(float(r["efecto_anual_pp_por_dia_sem"]), 2),
            "ic_inf": round(float(r["ic95_inf_pp"]), 2),
            "ic_sup": round(float(r["ic95_sup_pp"]), 2),
            "p_valor": round(float(r["p_valor"]), 4),
            "n_obs": int(r["n_obs"]),
        })

    # P4 Productivity Local Projections
    prod_rows = [
        {
            "h": int(r["horizonte_mes"]),
            "tipo": str(r["tipo_periodo"]),
            "pts": round(float(r["efecto_desempeno_pts"]), 4),
            "de": round(float(r["efecto_desempeno_de"]), 4),
            "ic_inf": round(float(r["ic95_inf_pts"]), 4),
            "ic_sup": round(float(r["ic95_sup_pts"]), 4),
            "p_valor": round(float(r["p_valor"]), 4),
        }
        for _, r in ef_prod.sort_values("horizonte_mes").iterrows()
    ]
    prod_avg_de = round(float(ef_prod.loc[ef_prod["horizonte_mes"] >= 1, "efecto_desempeno_de"].mean()), 2)

    # P4 ROI (2 scenarios Total rows + sensitivity curves)
    roi_tot = {}
    for _, r in roi[roi["segmento_tipo"] == "Total"].iterrows():
        roi_tot[str(r["escenario"])] = {
            "costo_directo": int(r["costo_directo_clp"]),
            "costo_horas": int(r["costo_horas_clp"]),
            "credito_sence": int(r["credito_sence_est_clp"]),
            "renuncias_evitadas": round(float(r["renuncias_evitadas"]), 2),
            "beneficio_retencion_base": int(r["beneficio_clp"]),
            "beneficio_productividad": int(r["beneficio_productividad_clp"]),
        }

    sens_roi_data = {}
    for esc, grp in sens_roi.groupby("escenario"):
        g = grp.sort_values("multiplo_costo_reemplazo")
        sens_roi_data[str(esc)] = {
            "multiplos": [round(float(x), 2) for x in g["multiplo_costo_reemplazo"]],
            "roi_bruto": [round(float(x) * 100, 1) for x in g["roi"]],
            "roi_sence": [round(float(x) * 100, 1) for x in g["roi_con_sence"]],
        }

    # P5: All (modelo, particion) slices
    modelos = ["Regresión logística", "Gradient Boosting"]
    particiones = ["prueba", "validacion_cv", "entrenamiento"]
    p5_slices = {}
    for mod in modelos:
        for part in particiones:
            key = f"{mod}|{part}"
            mr = met[(met["modelo"] == mod) & (met["particion"] == part)].iloc[0]
            sc = cap[(cap["modelo"] == mod) & (cap["particion"] == part)].sort_values("pct_poblacion")
            sca = cal[(cal["modelo"] == mod) & (cal["particion"] == part)].sort_values("tramo")
            seq = eq[(eq["modelo"] == mod) & (eq["particion"] == part)]

            # G4: Área (weighted average across months)
            pa_area = pred_ag[(pred_ag["modelo"] == mod) & (pred_ag["particion"] == part) & (pred_ag["nivel_agregacion"] == "Área")]
            g4_area = []
            for a, grp in pa_area.groupby("area"):
                valid = grp.dropna(subset=["pct_riesgo_alto"])
                if valid.empty:
                    continue
                n_tot = int(valid["n"].sum())
                pct_hi = float(np.average(valid["pct_riesgo_alto"], weights=valid["n"]) * 100.0)
                prob_m = float(np.average(valid["prob_media_6m"], weights=valid["n"]) * 100.0)
                g4_area.append({"area": str(a), "pct_alto": round(pct_hi, 1), "prob_6m": round(prob_m, 1), "n": n_tot})
            g4_area.sort(key=lambda x: x["pct_alto"], reverse=True)

            # G5: Matriz Área × Nivel
            pa_mat = pred_ag[(pred_ag["modelo"] == mod) & (pred_ag["particion"] == part) & (pred_ag["nivel_agregacion"] == "Área × Nivel")]
            areas_m = sorted(pa_mat["area"].dropna().unique().tolist())
            g5_mat = []
            for a in areas_m:
                celdas = []
                for niv in NIVELES_ORDEN:
                    sub = pa_mat[(pa_mat["area"] == a) & (pa_mat["nivel"] == niv)].dropna(subset=["pct_riesgo_alto"])
                    if sub.empty:
                        celdas.append(None)
                    else:
                        celdas.append(round(float(np.average(sub["pct_riesgo_alto"], weights=sub["n"]) * 100.0), 1))
                g5_mat.append({"area": a, "celdas": celdas})

            p5_slices[key] = {
                "kpis": {
                    "pr_auc": round(float(mr["pr_auc"]), 3),
                    "roc_auc": round(float(mr["roc_auc"]), 3),
                    "recall_top10": round(float(mr["recall_top10"]) * 100, 1),
                    "precision_top10": round(float(mr["precision_top10"]) * 100, 1),
                    "brier": round(float(mr["brier"]), 4),
                    "tasa_base": round(float(mr["tasa_base"]) * 100, 1),
                    "pr_auc_persona": round(float(mr["pr_auc_persona"]), 3),
                    "roc_auc_persona": round(float(mr["roc_auc_persona"]), 3),
                    "n_personas": int(mr["n_personas"]),
                    "n_renuncias": int(mr["n_renuncias_unicas"]),
                },
                "captura": {
                    "x": [round(float(x), 1) for x in sc["pct_poblacion"]],
                    "y": [round(float(y) * 100, 1) for y in sc["pct_renuncias_capturadas"]],
                },
                "calibracion": {
                    "tramo": [int(x) for x in sca["tramo"]],
                    "pred": [round(float(x) * 100, 2) for x in sca["prob_media_pred"]],
                    "obs": [round(float(x) * 100, 2) for x in sca["tasa_observada"]],
                },
                "riesgo_area": g4_area,
                "matriz": g5_mat,
                "equidad": [
                    {
                        "grupo": str(r["grupo"]),
                        "sel": round(float(r["tasa_seleccion"]) * 100, 1),
                        "recall": round(float(r["recall"]) * 100, 1),
                        "prec": round(float(r["precision"]) * 100, 1),
                        "n": int(r["n"]),
                        "personas": int(r["n_personas"]),
                        "renuncias": int(r["n_renuncias_unicas"]),
                    }
                    for _, r in seq.iterrows()
                ],
            }

    p5_shap = {}
    for mod in modelos:
        s = shap[shap["modelo"] == mod].sort_values("importancia_media_abs", ascending=False).head(10)
        p5_shap[mod] = [
            {"variable": str(r["variable"]), "val": round(float(r["importancia_media_abs"]), 4)}
            for _, r in s.iterrows()
        ]

    return {
        "p4": {
            "ate_total": ate_total,
            "g1_metodos": g1_rows,
            "g2_hetero": g2_by_seg,
            "g3_fuerzas": fuerzas,
            "g3_series": g3_series,
            "g4_presencialidad": g4_rows,
            "productividad_lp": prod_rows,
            "prod_avg_de": prod_avg_de,
            "roi_total": roi_tot,
            "sensibilidad_roi": sens_roi_data,
        },
        "p5": {
            "modelos": modelos,
            "particiones": particiones,
            "slices": p5_slices,
            "shap": p5_shap,
        },
        "p6": {
            "validaciones": val.to_dict(orient="records"),
            "supuestos": sup.to_dict(orient="records"),
            "diccionario": dic.to_dict(orient="records"),
        },
        "p7": {
            "glosario": glo.to_dict(orient="records"),
            "bibliografia": bib.to_dict(orient="records"),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    fact = pd.read_csv(DATA_BASE / "Fact_Empleado_Mes.csv")
    form = pd.read_csv(DATA_BASE / "Fact_Formacion.csv")
    dim_eq = pd.read_csv(DATA_BASE / "Dim_Equipo.csv")
    dim_cargo = pd.read_csv(DATA_BASE / "Dim_Cargo.csv")
    dim_curso = pd.read_csv(DATA_BASE / "Dim_Curso.csv")

    payload = build_p1_p2_p3(fact, form, dim_eq, dim_cargo, dim_curso)
    payload.update(build_p4_p5_p6_p7())

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported {out_path} ({size_kb:.1f} KB)")
    k = payload["p1_by_area"]["Todas"]["kpis"]
    print("P1 Todas KPIs:", k)
    print("P4 ATE total:", payload["p4"]["ate_total"], "| ROI Integral:", payload["p4"]["roi_total"]["ROI Integral (Retención + Productividad)"])


if __name__ == "__main__":
    main()
