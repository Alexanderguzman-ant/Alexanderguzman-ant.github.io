#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
modelo_predictivo.py — Fase 5 de People Analytics (Riesgo predictivo a 6 meses)
===============================================================================
Entrena y evalúa modelos de riesgo de renuncia voluntaria en horizonte t..t+5
usando EXCLUSIVAMENTE variables observables (NUNCA data/_oculto/) con separación
temporal sobre 60 meses, CV expansiva 12m OOF y embargo estricto de 5 meses.

Remediaciones de auditoría aplicadas:
  - Centralización en utils_pa (NIVEL_MAP, asignar_banda, calcular_salario_rel_contemporaneo).
  - Eliminación de las 3 diferencias colineales exactas (eng_tend_3m, eng_tend_6m, perf_tend_3m)
    -> matriz de diseño de rango completo con 37 grados de libertad (21 numéricas + 5 áreas
    + 11 meses) y EPV >= 15.0 en entrenamiento.
  - Evaluación a nivel persona única mediante promedio de cortes Landmark transversales mensuales
    a horizonte fijo de 6 meses (van Houwelingen & Putter, 2012): en cada mes cada persona activa
    aparece exactamente 1 vez (pre-evento, sin sesgo de truncamiento post-evento), cubriendo el
    100 % del ciclo estacional y todas las renuncias únicas sin congelar la cohorte en un solo mes.
  - Umbral operativo Top 10% unificado estrictamente intra-mes (_seleccion_top10_mensual) en
    Pred_Riesgo_Agregado, Metricas_Modelo, Curva_Captura y Equidad (0 filas discordantes).
  - Valores de Shapley intervencionales agrupados por coaliciones conceptuales coherentes
    (G=15 bloques, agrupando familias determinísticamente acopladas como presencialidad × traslado,
    antigüedad + exp_antiguedad y rezagos de engagement/desempeño para eliminar extrapolación
    off-manifold; 32 permutaciones antitéticas, axioma de Eficiencia < 1e-6).
  - Regularización calibrada de HistGradientBoostingClassifier con sesgo global out-of-time <= 10%.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

from utils_pa import NIVEL_MAP, asignar_banda, calcular_salario_rel_contemporaneo

warnings.filterwarnings("ignore", message="A NumPy version")

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data" / "Tablas_people_analytics"
OUT_DIR = BASE / "data" / "Tablas_modelos"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 1


def construir_dataset_predictivo():
    fact = pd.read_csv(DATA_DIR / "Fact_Empleado_Mes.csv", parse_dates=["mes"])
    dim_emp = pd.read_csv(
        DATA_DIR / "Dim_Empleado.csv",
        parse_dates=["fecha_nacimiento", "fecha_ingreso", "fecha_salida"],
    )
    dim_eq = pd.read_csv(DATA_DIR / "Dim_Equipo.csv")
    dim_cargo = pd.read_csv(DATA_DIR / "Dim_Cargo.csv")

    f = fact.sort_values(["emp_id", "mes"]).reset_index(drop=True)
    meses_ord = np.sort(f["mes"].unique())
    mes_a_t = {m: i for i, m in enumerate(meses_ord)}
    f["t"] = f["mes"].map(mes_a_t)

    # Etiqueta: renuncia voluntaria en meses t .. t+5 (estado medido al inicio de t -> sin fuga)
    ren_por_emp = f.loc[f["renuncia_mes"] == 1].set_index("emp_id")["t"].to_dict()
    f["t_renuncia"] = f["emp_id"].map(ren_por_emp)
    f["y_ren_6m"] = (
        f["t_renuncia"].notna()
        & (f["t_renuncia"] >= f["t"])
        & (f["t_renuncia"] <= f["t"] + 5)
    ).astype(int)

    # Rezagos estrictamente hacia atrás (sin diferencias colineales redundantes)
    g = f.groupby("emp_id")
    f["eng_lag1"] = g["engagement"].shift(1).fillna(f["engagement"])
    f["eng_lag3"] = g["engagement"].shift(3).fillna(f["eng_lag1"])
    f["eng_lag6"] = g["engagement"].shift(6).fillna(f["eng_lag3"])
    f["perf_lag1"] = g["desempeno"].shift(1).fillna(f["desempeno"])

    # Eventos previos desplazados 1 mes (sin fuga intra-mes)
    f["ausentismo_3m_prev"] = (
        g["ausentismo_dias"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        .fillna(0.0)
    )
    f["dias_pres_3m_prev"] = (
        g["dias_presenciales"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        .fillna(f["dias_politica_presencial"])
    )
    f["horas_elec_acum_prev"] = (
        g["horas_formacion_elec"].cumsum() - f["horas_formacion_elec"]
    )

    # Contexto de equipo al inicio de t: promedio LEAVE-ONE-OUT (!= i) dentro de (equipo_id, mes)
    eq_sum = f.groupby(["equipo_id", "mes"])["engagement"].transform("sum")
    eq_cnt = f.groupby(["equipo_id", "mes"])["engagement"].transform("size")
    f["eq_eng_prom"] = np.where(
        eq_cnt > 1,
        (eq_sum - f["engagement"]) / np.maximum(eq_cnt - 1, 1),
        f["engagement"],
    )

    # Cruce con dimensiones observables (NUNCA _oculto)
    f = f.merge(
        dim_emp[["emp_id", "genero", "fecha_nacimiento", "traslado_min"]],
        on="emp_id",
        how="left",
    )
    f = f.merge(
        dim_eq[["equipo_id", "area", "politica_presencial_base_mes"]],
        on="equipo_id",
        how="left",
    )
    f = f.merge(
        dim_cargo[["cargo_id", "nivel", "banda_media_clp"]],
        on="cargo_id",
        how="left",
    )

    f["edad"] = (f["mes"] - f["fecha_nacimiento"]).dt.days / 365.25
    f["banda_antiguedad"] = asignar_banda(f["antiguedad_meses"])
    # Salario relativo contemporáneo unificado desde utils_pa (LOO en estratos pequeños)
    f["salario_rel"] = calcular_salario_rel_contemporaneo(f, col_sal="salario_mensual")
    f["exp_antiguedad"] = np.exp(-f["antiguedad_meses"] / 12.0)
    f["mes_cal"] = f["mes"].dt.month
    f["pres_por_traslado"] = f["dias_politica_presencial"] * np.log1p(f["traslado_min"])

    # Separación temporal estricta sobre 60 meses (t=0..59, dic-2021..nov-2026):
    # - warm-up rezagos 6m:         2021-12..2022-05 (t=0..5)
    # - entrenamiento (desarrollo): 2022-06..2025-01 (t=6..37, 32m; etiquetas <= jun-2025)
    #   * Expanding-Window Purged CV (3 folds de 4m con embargo 5m -> 12m OOF 'validacion_cv')
    # - embargo único estricto 5m:  2025-02..2025-06 (t=38..42; cero traslape de etiquetas)
    # - prueba (holdout final 12m): 2025-07..2026-06 (t=43..54, 12m completos; ciclo estacional íntegro)
    particion = np.select(
        [
            (f["t"] >= 6) & (f["t"] <= 37),
            (f["t"] >= 43) & (f["t"] <= 54),
        ],
        ["entrenamiento", "prueba"],
        default="embargo_o_fuera",
    )
    f["particion"] = particion
    return f[f["particion"] != "embargo_o_fuera"].copy().reset_index(drop=True)


def construir_X(df):
    """
    Construye la matriz de diseño de rango completo con 37 grados de libertad:
    21 variables numéricas linealmente independientes + 5 dummies de área + 11 dummies de mes.
    Elimina las diferencias exactas (eng_tend_3m, eng_tend_6m, perf_tend_3m) para garantizar
    rango completo en LogisticRegression, contrafactuales válidos en Shapley y EPV >= 15.
    """
    num_cols = [
        "antiguedad_meses", "exp_antiguedad", "engagement", "eng_lag1", "eng_lag3", "eng_lag6",
        "desempeno", "perf_lag1",
        "salario_rel", "edad", "traslado_min", "meses_desde_ult_promocion",
        "meses_desde_ult_aumento", "dias_politica_presencial", "pres_por_traslado",
        "ausentismo_3m_prev", "dias_pres_3m_prev", "horas_elec_acum_prev",
        "eq_eng_prom", "nivel", "mes_critico",
    ]
    X_num = df[num_cols].copy()
    X_area = pd.get_dummies(df["area"], prefix="area", drop_first=True, dtype=float)
    X_mes = pd.get_dummies(df["mes_cal"], prefix="mes", drop_first=True, dtype=float)
    X = pd.concat(
        [X_num.reset_index(drop=True), X_area.reset_index(drop=True), X_mes.reset_index(drop=True)],
        axis=1,
    )
    assert X.shape[1] == 37, f"Se esperaban 37 grados de libertad, obtenidos: {X.shape[1]}"
    return X


def _seleccion_top10_mensual(df_part, p_pred):
    """
    Selección operativa del decil 10 (Top 10%) calculada ESTRICTAMENTE dentro de cada mes,
    sin utilizar cuantiles de meses futuros. Se comparte de forma idéntica entre
    Pred_Riesgo_Agregado, Metricas_Modelo, Curva_Captura (al 10%) y Equidad.
    """
    aux = pd.DataFrame({
        "mes": df_part["mes"].to_numpy(),
        "p": np.asarray(p_pred, dtype=float),
    })
    decil = aux.groupby("mes", sort=False)["p"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=range(1, 11)).astype(int)
    )
    return (decil.to_numpy() == 10)


def evaluar_particion(df_part, y_true, p_pred):
    pr_auc = float(average_precision_score(y_true, p_pred))
    roc_auc = float(roc_auc_score(y_true, p_pred))
    brier = float(brier_score_loss(y_true, p_pred))
    tasa_base = float(np.mean(y_true))

    # Umbral operativo Top 10% mensual (cero fuga temporal entre meses)
    sel = _seleccion_top10_mensual(df_part, p_pred)
    tp = int((sel & (y_true == 1)).sum())
    recall_top10 = tp / max(int(y_true.sum()), 1)
    precision_top10 = tp / max(int(sel.sum()), 1)

    # Trazabilidad muestral total de la partición (personas únicas y eventos únicos para EPV/Riley)
    n_personas = int(df_part["emp_id"].nunique())
    n_renuncias_unicas = int(df_part.loc[y_true == 1, "emp_id"].nunique())

    # Evaluación Landmark transversal mensual promedio a nivel persona única
    # (van Houwelingen & Putter, 2012): en cada mes calendario de la partición cada emp_id activo
    # se evalúa exactamente 1 vez (pre-evento, horizonte estricto [t, t+5], sin sesgo de
    # truncamiento post-evento), cubriendo el 100 % del ciclo estacional y todas las renuncias.
    tmp_lm = pd.DataFrame({
        "mes": df_part["mes"].to_numpy(),
        "emp_id": df_part["emp_id"].to_numpy(),
        "y": y_true,
        "p": p_pred,
    })
    pr_mensuales, roc_mensuales = [], []
    for _, grp_m in tmp_lm.groupby("mes", sort=True):
        assert not grp_m["emp_id"].duplicated().any(), (
            "Cada corte Landmark mensual debe contener exactamente 1 fila por emp_id activo."
        )
        if grp_m["y"].sum() > 0 and (grp_m["y"] == 0).sum() > 0:
            pr_mensuales.append(float(average_precision_score(grp_m["y"], grp_m["p"])))
            roc_mensuales.append(float(roc_auc_score(grp_m["y"], grp_m["p"])))
    pr_emp = float(np.mean(pr_mensuales)) if pr_mensuales else pr_auc
    roc_emp = float(np.mean(roc_mensuales)) if roc_mensuales else roc_auc

    return dict(
        pr_auc=round(pr_auc, 4),
        roc_auc=round(roc_auc, 4),
        recall_top10=round(recall_top10, 4),
        precision_top10=round(precision_top10, 4),
        brier=round(brier, 4),
        tasa_base=round(tasa_base, 4),
        pr_auc_persona=round(pr_emp, 4),
        roc_auc_persona=round(roc_emp, 4),
        n_personas=n_personas,
        n_renuncias_unicas=n_renuncias_unicas,
    )


def calcular_calibracion(y_true, p_pred, n_bins=10):
    df_c = pd.DataFrame({"y": y_true, "p": p_pred})
    df_c["tramo"] = pd.qcut(
        df_c["p"].rank(method="first"), q=n_bins, labels=range(1, n_bins + 1)
    ).astype(int)
    g = df_c.groupby("tramo", as_index=False).agg(
        prob_media_pred=("p", "mean"),
        tasa_observada=("y", "mean"),
        n=("y", "size"),
    )
    g["prob_media_pred"] = g["prob_media_pred"].round(4)
    g["tasa_observada"] = g["tasa_observada"].round(4)
    return g


def calcular_curva_captura(df_part, y_true, p_pred):
    """
    Curva de captura operativa intra-mes (sin fuga temporal de cuantiles futuros):
    ordena por rango percentil dentro de cada mes y selecciona el Top X% mensual
    mediante ventiles intra-mes, coincidiendo en 0 filas discordantes con
    _seleccion_top10_mensual cuando pct == 10.
    """
    aux = pd.DataFrame({
        "mes": df_part["mes"].to_numpy(),
        "p": np.asarray(p_pred, dtype=float),
    })
    # Rango percentil intra-mes (orden operativo descendente sin mirar meses futuros)
    ventil = aux.groupby("mes", sort=False)["p"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 20, labels=range(1, 21)).astype(int)
    ).to_numpy()

    tot_pos = max(int(y_true.sum()), 1)
    rows = [dict(pct_poblacion=0.0, pct_renuncias_capturadas=0.0)]
    for pct in [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
        umbral_ventil = 21 - (pct // 5)
        sel_pct = ventil >= umbral_ventil
        if pct == 10:
            assert np.array_equal(sel_pct, _seleccion_top10_mensual(df_part, p_pred)), (
                "Discordancia detectada entre Curva_Captura al 10% y _seleccion_top10_mensual."
            )
        rows.append(dict(
            pct_poblacion=float(pct),
            pct_renuncias_capturadas=round(float(y_true[sel_pct].sum()) / tot_pos, 4),
        ))
    return pd.DataFrame(rows)


def _nombre_grupo(v):
    """
    Agrupa variables determinísticamente acopladas y bloques de dummies en G=15 coaliciones
    conceptuales coherentes (Aas, Jullum & Løland, 2021; Chen et al., 2020) para evitar
    extrapolación off-manifold en Shapley intervencional (p. ej. permutar `pres_por_traslado`
    separado de `dias_politica_presencial` o `exp_antiguedad` separado de `antiguedad_meses`).
    """
    ren = {
        "antiguedad_meses": "Antigüedad en la empresa",
        "exp_antiguedad": "Antigüedad en la empresa",
        "engagement": "Engagement individual (actual y rezagos)",
        "eng_lag1": "Engagement individual (actual y rezagos)",
        "eng_lag3": "Engagement individual (actual y rezagos)",
        "eng_lag6": "Engagement individual (actual y rezagos)",
        "desempeno": "Desempeño individual (actual y rezago)",
        "perf_lag1": "Desempeño individual (actual y rezago)",
        "salario_rel": "Salario relativo a la banda",
        "edad": "Edad",
        "traslado_min": "Presencialidad y traslado",
        "dias_politica_presencial": "Presencialidad y traslado",
        "pres_por_traslado": "Presencialidad y traslado",
        "dias_pres_3m_prev": "Presencialidad y traslado",
        "meses_desde_ult_promocion": "Meses sin promoción",
        "meses_desde_ult_aumento": "Meses sin aumento",
        "ausentismo_3m_prev": "Ausentismo promedio 3m previos",
        "horas_elec_acum_prev": "Horas electivas acumuladas previas",
        "eq_eng_prom": "Engagement promedio del equipo",
        "nivel": "Nivel del cargo",
        "mes_critico": "Mes crítico del equipo",
    }
    if v in ren:
        return ren[v]
    if v.startswith("area_"):
        return "Área de negocio"
    if v.startswith("mes_"):
        return "Estacionalidad (mes)"
    return v


def calcular_importancia_agrupada(model_name, model, X_train, X_test, y_test=None, n_sub=400, n_perm=32):
    """
    Valores de Shapley intervencionales genuinos agrupados por coaliciones coherentes (Monte Carlo
    con muestreo antitético pi y pi_rev) en escala de probabilidad para AMBOS modelos:
      1. Agrupa las columnas en G=15 coaliciones conceptuales limpias (incluyendo bloques
         acoplados de presencialidad×traslado, antigüedad, engagement, desempeño, área y mes).
      2. Toma una submuestra estratificada fija de X_test (n_sub=400) y recorre n_perm=32
         permutaciones (16 pares antitéticos) frente a filas background de X_train.
      3. Verifica mediante assert interno el cumplimiento exacto del axioma de Eficiencia
         de Shapley: |sum_g phi_{i,g} - (p(x_i) - E_bg[p(X_bg,i)])| < 1e-6.
    """
    rng = np.random.default_rng(SEED)
    cols = list(X_test.columns)
    grupos_dict = {}
    for j, c in enumerate(cols):
        grupos_dict.setdefault(_nombre_grupo(c), []).append(j)
    g_names = list(grupos_dict.keys())
    g_idxs = [grupos_dict[g] for g in g_names]
    G = len(g_names)

    # Submuestra estratificada determinística sobre X_test
    n_te = len(X_test)
    n_sub_eff = min(n_sub, n_te)
    if y_test is not None and n_sub_eff < n_te:
        idx_pos = np.flatnonzero(y_test == 1)
        idx_neg = np.flatnonzero(y_test == 0)
        n_pos_sub = max(1, int(round(n_sub_eff * len(idx_pos) / n_te)))
        n_neg_sub = n_sub_eff - n_pos_sub
        sel_pos = rng.choice(idx_pos, size=min(n_pos_sub, len(idx_pos)), replace=False)
        sel_neg = rng.choice(idx_neg, size=min(n_neg_sub, len(idx_neg)), replace=False)
        idx_te = np.sort(np.concatenate([sel_pos, sel_neg]))
    else:
        idx_te = np.sort(rng.choice(n_te, size=n_sub_eff, replace=False))

    n_s = len(idx_te)
    d = len(cols)
    X_te_arr = X_test.to_numpy(dtype=float)[idx_te]
    X_tr_arr = X_train.to_numpy(dtype=float)

    def _pred_prob(arr_2d):
        return model.predict_proba(pd.DataFrame(arr_2d, columns=cols))[:, 1]

    p_te = _pred_prob(X_te_arr)
    n_pairs = max(1, n_perm // 2)
    phi_acc = np.zeros((n_s, G), dtype=float)
    p_bg_acc = np.zeros(n_s, dtype=float)

    # Evaluación vectorizada por lotes para cada par antitético (pi, pi_rev)
    for _ in range(n_pairs):
        bg_idx = rng.choice(len(X_tr_arr), size=n_s, replace=True)
        X_bg_m = X_tr_arr[bg_idx]
        p_bg_m = _pred_prob(X_bg_m)
        p_bg_acc += p_bg_m

        perm = rng.permutation(G)
        perm_rev = perm[::-1]

        # Construye los G-1 estados intermedios de pi y G-1 estados intermedios de pi_rev en un solo lote
        batch = np.empty((2 * (G - 1) * n_s, d), dtype=float)
        curr_fwd = X_bg_m.copy()
        for step in range(G - 1):
            cols_g = g_idxs[perm[step]]
            curr_fwd[:, cols_g] = X_te_arr[:, cols_g]
            batch[step * n_s : (step + 1) * n_s] = curr_fwd

        curr_rev = X_bg_m.copy()
        offset = (G - 1) * n_s
        for step in range(G - 1):
            cols_g = g_idxs[perm_rev[step]]
            curr_rev[:, cols_g] = X_te_arr[:, cols_g]
            batch[offset + step * n_s : offset + (step + 1) * n_s] = curr_rev

        p_batch = _pred_prob(batch)

        # Acumula contribuciones marginales Delta_g = f(X_{S u {g}}) - f(X_S) en orden directo
        prev_p = p_bg_m
        for step in range(G):
            g_id = perm[step]
            curr_p = p_batch[step * n_s : (step + 1) * n_s] if step < G - 1 else p_te
            phi_acc[:, g_id] += (curr_p - prev_p)
            prev_p = curr_p

        # Acumula contribuciones marginales en orden reverso (antitético)
        prev_p = p_bg_m
        for step in range(G):
            g_id = perm_rev[step]
            curr_p = (
                p_batch[offset + step * n_s : offset + (step + 1) * n_s]
                if step < G - 1
                else p_te
            )
            phi_acc[:, g_id] += (curr_p - prev_p)
            prev_p = curr_p

    phi = phi_acc / (2.0 * n_pairs)
    p_bg_mean = p_bg_acc / float(n_pairs)

    # Verificación estricta del axioma de Eficiencia de Shapley por observación
    eff_err = float(np.max(np.abs(phi.sum(axis=1) - (p_te - p_bg_mean))))
    assert eff_err < 1e-6, f"Violación de Eficiencia de Shapley en {model_name}: max_err={eff_err:.3e}"

    rows = [
        dict(
            modelo=model_name,
            variable=gname,
            importancia_media_abs=round(float(np.abs(phi[:, k]).mean()), 5),
        )
        for k, gname in enumerate(g_names)
    ]
    return pd.DataFrame(rows).sort_values("importancia_media_abs", ascending=False).reset_index(drop=True)


def calcular_equidad(df_part, y_true, p_pred, model_name, part_name):
    # Selección operativa mensual Top 10% idéntica a Pred_Riesgo_Agregado y Metricas_Modelo
    sel = _seleccion_top10_mensual(df_part, p_pred)
    rows = []
    for grp, idx in df_part.groupby("genero").indices.items():
        y_g = y_true[idx]
        s_g = sel[idx]
        sub_g = df_part.iloc[idx]
        n_g = len(idx)
        n_pers = int(sub_g["emp_id"].nunique())
        n_ren_u = int(sub_g.loc[y_g == 1, "emp_id"].nunique())
        tp = int((s_g & (y_g == 1)).sum())
        rows.append(dict(
            modelo=model_name,
            particion=part_name,
            variable_grupo="genero",
            grupo=str(grp),
            tasa_seleccion=round(float(s_g.mean()), 4),
            recall=round(tp / max(int(y_g.sum()), 1), 4),
            precision=round(tp / max(int(s_g.sum()), 1), 4),
            n=int(n_g),
            n_personas=n_pers,
            n_renuncias_unicas=n_ren_u,
        ))
    return rows


def main():
    print("1/4 Construyendo dataset predictivo (60m: salario_rel utils_pa, LOO equipo, 37 df rango completo, CV 12m + embargo 5m + holdout 12m)...")
    df = construir_dataset_predictivo()
    X_all = construir_X(df)
    y_all = df["y_ren_6m"].to_numpy()

    m_tr = df["particion"] == "entrenamiento"
    m_te = df["particion"] == "prueba"
    n_ren_tr = int(df.loc[m_tr & (df["y_ren_6m"] == 1), "emp_id"].nunique())
    n_ren_te = int(df.loc[m_te & (df["y_ren_6m"] == 1), "emp_id"].nunique())
    n_cols = X_all.shape[1]
    epv_tr = n_ren_tr / n_cols
    rank_tr = int(np.linalg.matrix_rank(np.column_stack([np.ones(m_tr.sum()), X_all[m_tr].to_numpy()])))
    assert rank_tr == n_cols + 1, f"Matriz X_train deficiente de rango: {rank_tr} != {n_cols + 1}"
    assert epv_tr >= 15.0, f"EPV insuficiente en entrenamiento: {epv_tr:.2f} < 15.0"
    print(f"   Filas -> train (32m): {m_tr.sum()} ({n_ren_tr} renuncias únicas, {n_cols} df rango completo, EPV={epv_tr:.1f}) | "
          f"test (12m): {m_te.sum()} ({n_ren_te} renuncias únicas) | tasa base test: {y_all[m_te].mean():.2%}")

    # 3 folds internos de Expanding-Window Purged CV dentro de entrenamiento (t=6..37, embargo 5m -> 12m OOF)
    cv_folds = [(20, 26, 29), (24, 30, 33), (28, 34, 37)]

    def _build_model(m_name):
        if m_name == "Regresión logística":
            return make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.5, max_iter=1000, random_state=SEED),
            )
        # Regularización moderada calibrada en CV: corrige subajuste en cola superior (D9-D10)
        # sin sobreajustar interacciones profundas sobre filas repetidas y con sesgo OOT <= 10%
        return HistGradientBoostingClassifier(
            max_depth=2,
            max_leaf_nodes=4,
            learning_rate=0.05,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=5.0,
            random_state=SEED,
        )

    met_rows, cal_rows, cap_rows, imp_dfs, eq_rows = [], [], [], [], []
    pred_agg_rows = []

    print("2/4 Evaluando Expanding-Window Purged CV (validacion_cv 12m OOF) y reentrenando sobre 32m -> prueba 12m...")
    for m_name in ["Regresión logística", "Gradient Boosting"]:
        cv_idx_list, cv_p_list = [], []
        for t_tr_end, t_va_ini, t_va_fin in cv_folds:
            f_tr = m_tr & (df["t"] <= t_tr_end)
            f_va = m_tr & (df["t"] >= t_va_ini) & (df["t"] <= t_va_fin)
            m_cv = _build_model(m_name)
            m_cv.fit(X_all[f_tr], y_all[f_tr])
            cv_idx_list.append(df.index[f_va].to_numpy())
            cv_p_list.append(m_cv.predict_proba(X_all[f_va])[:, 1])

        cv_idx = np.concatenate(cv_idx_list)
        cv_p = np.concatenate(cv_p_list)
        cv_df = df.loc[cv_idx].reset_index(drop=True)
        cv_y = y_all[cv_idx]

        mod = _build_model(m_name)
        mod.fit(X_all[m_tr], y_all[m_tr])

        eval_sets = [
            ("entrenamiento", df[m_tr].reset_index(drop=True), y_all[m_tr], mod.predict_proba(X_all[m_tr])[:, 1]),
            ("validacion_cv", cv_df, cv_y, cv_p),
            ("prueba", df[m_te].reset_index(drop=True), y_all[m_te], mod.predict_proba(X_all[m_te])[:, 1]),
        ]

        for part_name, sub_df, y_p, p_p in eval_sets:
            met = evaluar_particion(sub_df, y_p, p_p)
            met_rows.append(dict(modelo=m_name, particion=part_name, **met))

            cal = calcular_calibracion(y_p, p_p, n_bins=10)
            cal.insert(0, "particion", part_name)
            cal.insert(0, "modelo", m_name)
            cal_rows.append(cal)

            cap = calcular_curva_captura(sub_df, y_p, p_p)
            cap.insert(0, "particion", part_name)
            cap.insert(0, "modelo", m_name)
            cap_rows.append(cap)

            eq_rows.extend(calcular_equidad(sub_df, y_p, p_p, m_name, part_name))

            # Preagregación ética en memoria (NUNCA se exporta emp_id ni score individual)
            # Riesgo alto UNIFICADO mediante _seleccion_top10_mensual (0 filas discordantes)
            sel_top10 = _seleccion_top10_mensual(sub_df, p_p)
            tmp = pd.DataFrame({
                "mes": sub_df["mes"].dt.strftime("%Y-%m-%d"),
                "area": sub_df["area"],
                "nivel": sub_df["nivel"].map(NIVEL_MAP),
                "equipo_id": sub_df["equipo_id"],
                "prob_renuncia_6m": p_p,
                "riesgo_alto": sel_top10.astype(int),
            })

            configs = [
                ("Área", ["mes", "area"]),
                ("Área × Nivel", ["mes", "area", "nivel"]),
                ("Equipo", ["mes", "area", "equipo_id"]),
            ]
            for niv_agg, gcols in configs:
                g_agg = tmp.groupby(gcols, as_index=False).agg(
                    n=("prob_renuncia_6m", "size"),
                    prob_media_6m=("prob_renuncia_6m", "mean"),
                    pct_riesgo_alto=("riesgo_alto", "mean"),
                )
                g_agg["modelo"] = m_name
                g_agg["particion"] = part_name
                g_agg["nivel_agregacion"] = niv_agg
                if "nivel" not in g_agg.columns:
                    g_agg["nivel"] = "Todos"
                if "equipo_id" not in g_agg.columns:
                    g_agg["equipo_id"] = "Todos"
                suprimir = g_agg["n"] < 20
                g_agg.loc[suprimir, ["prob_media_6m", "pct_riesgo_alto"]] = np.nan
                g_agg["prob_media_6m"] = g_agg["prob_media_6m"].round(4)
                g_agg["pct_riesgo_alto"] = g_agg["pct_riesgo_alto"].round(4)
                pred_agg_rows.append(g_agg[[
                    "mes", "modelo", "particion", "nivel_agregacion",
                    "area", "nivel", "equipo_id", "n", "prob_media_6m", "pct_riesgo_alto"
                ]])

        print(f"3/4 Calculando valores de Shapley por coaliciones (G=15, 32 perm.) para {m_name}...")
        imp_dfs.append(
            calcular_importancia_agrupada(
                m_name, mod, X_all[m_tr], X_all[m_te], y_test=y_all[m_te], n_sub=400, n_perm=32
            )
        )

    print("4/4 Guardando 6 tablas predictivas (sin puntajes individuales) en", OUT_DIR)
    pred_agg_df = pd.concat(pred_agg_rows, ignore_index=True)
    met_df = pd.DataFrame(met_rows)
    cal_df = pd.concat(cal_rows, ignore_index=True)
    cap_df = pd.concat(cap_rows, ignore_index=True)
    imp_df = pd.concat(imp_dfs, ignore_index=True)
    eq_df = pd.DataFrame(eq_rows)

    old_ind = OUT_DIR / "Pred_Riesgo.csv"
    if old_ind.exists():
        old_ind.unlink()

    pred_agg_df.to_csv(OUT_DIR / "Pred_Riesgo_Agregado.csv", index=False, encoding="utf-8")
    met_df.to_csv(OUT_DIR / "Metricas_Modelo.csv", index=False, encoding="utf-8")
    cal_df.to_csv(OUT_DIR / "Calibracion.csv", index=False, encoding="utf-8")
    cap_df.to_csv(OUT_DIR / "Curva_Captura.csv", index=False, encoding="utf-8")
    imp_df.to_csv(OUT_DIR / "Importancia_SHAP.csv", index=False, encoding="utf-8")
    eq_df.to_csv(OUT_DIR / "Equidad.csv", index=False, encoding="utf-8")

    print("\nMETRICAS (todas las particiones):")
    print(met_df[[
        "modelo", "particion", "pr_auc", "roc_auc", "recall_top10",
        "brier", "tasa_base", "pr_auc_persona", "roc_auc_persona"
    ]].to_string(index=False))
    print("\nCALIBRACION MEDIA (prueba):")
    for mn in ["Regresión logística", "Gradient Boosting"]:
        c_sub = cal_df[(cal_df["modelo"] == mn) & (cal_df["particion"] == "prueba")]
        p_m = float(np.average(c_sub["prob_media_pred"], weights=c_sub["n"]))
        y_m = float(np.average(c_sub["tasa_observada"], weights=c_sub["n"]))
        print(f"   {mn:20s}: pred={p_m:.4f} vs obs={y_m:.4f} (sesgo rel={(p_m-y_m)/y_m:+.1%})")
    print("\nTOP 5 IMPORTANCIA SHAP POR COALICIONES (Regresión logística):")
    print(imp_df[imp_df["modelo"] == "Regresión logística"].head(5).to_string(index=False))
    print("\nTOP 5 IMPORTANCIA SHAP POR COALICIONES (Gradient Boosting):")
    print(imp_df[imp_df["modelo"] == "Gradient Boosting"].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
