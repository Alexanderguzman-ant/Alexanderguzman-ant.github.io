#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analisis_causal_roi.py — Fases 3 y 4 de People Analytics (Inferencia Causal y ROI)
===================================================================================
Genera las 8 tablas contractuales para la Página 4 (Efecto causal y ROI) en
`data/Tablas_modelos/` sin alterar `data/Tablas_people_analytics/` ni exponer `_oculto/`.

Remediaciones metodológicas y legales aplicadas:
  - Utilidades transversales centralizadas desde `utils_pa.py` (sin duplicación).
  - Cohorte causal landmark sobre todas las oportunidades elegibles de iniciar formación electiva
    (`antiguedad_meses >= 3`, `salida_mes == 0`, `t <= t_max - 12`), controlando stock previo
    (`cum_elec_prev`, `horas_elec_acum_prev`) y dummies observables de `equipo_id` (absorbe 100 %
    `apoyo_jefatura` y `efecto_equipo_renuncia`).
  - Cross-fitting con `StratifiedGroupKFold(groups=emp_id)` (0 % fuga inter-fold entre meses de
    la misma persona), propensiones recortadas en `[0.01, 0.99]` y AIPW auto-normalizado tipo Hájek
    con regularización L2 adaptativa (`LogisticRegressionCV` en `m1_mod` de tratados donde los
    eventos son más escasos) y función de influencia centrada exacta clusterizada por empleado.
  - Estimación DML/CATE por subgrupos (Chernozhukov et al., 2018; Kennedy, 2023): las funciones
    nuisance (`ps`, `mu1`, `mu0`) se estiman una sola vez en el panel completo con cross-fitting
    y se proyectan dentro de cada subgrupo, eliminando el sobreajuste severo de reajustar 67–70
    parámetros en segmentos pequeños (`Jefatura`, `Personas`, `0-1 año`).
  - `Efecto_Productividad`: identificación 100 % observable del canal de desempeño (`desempeno`)
    mediante Proyecciones Locales TWFE (Jordà, 2005) con efectos fijos de individuo (`emp_id`) y
    mes (`mes`) más controles de rezago (`desempeno_t`, `engagement_t`), eliminando 100 % la
    confusión fija no observada `U`, validando placebos pre-tendencia (`h = -2, -1`) y recuperando
    el efecto causal mes a mes en `h = +1..+12`.
  - `Efecto_Verdadero` alineado 1 a 1 con el estimando observacional, evolucionando vectorizadamente
    el DGP completo (`simulate.evolucionar_contrafactual_12m`) desde el estado latente verdadero.
  - `ROI_Formacion` y `Sensibilidad_ROI` con 2 escenarios explícitos:
      1) `ROI Integral (Retención + Productividad)` (valoriza retención DGP + productividad FE
         con parámetro conservador SD_y = 15 % del salario anual; Schmidt & Hunter, 1998;
         Cascio & Boudreau, 2011),
      2) `Solo Retención (sin productividad)` (cota inferior conservadora sin monetizar desempeño).
         El sesgo observacional por `U` en AIPW se reporta en `Efecto_Causal` y `Sensibilidad_U`
         sin trasladar estimaciones no significativas a la calculadora financiera de ROI.
    Aplica Franquicia SENCE Chile (Ley N° 19.518): tramos Art. 37 (100 % / 50 % / 15 % en UTM)
    sobre remuneración bruta mensual sin truncar y tope Art. 36 del 1 % de la planilla anual
    imponible a nivel empresa (RUT) con prorrateo aditivo exacto.
  - `Efecto_Presencialidad` TWFE libre de contaminación transversal entre equipos (`equipo_id × tramo`
    y `mes × tramo`; e interacción continua absorbiendo `equipo_id × traslado_z` y `mes × traslado_z`),
    identificado exclusivamente por la variación intra-equipo de `mes_critico`, SE cluster por `equipo_id`.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold

import simulate as sim
from utils_pa import NIVEL_MAP, asignar_banda, calcular_salario_rel_contemporaneo

warnings.filterwarnings("ignore", message="A NumPy version")

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data" / "Tablas_people_analytics"
OUT_DIR = BASE / "data" / "Tablas_modelos"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 1
UTM_CLP = 69_000                # Referencia Chile 2025-2026 (Art. 37 Ley N° 19.518 SENCE)
TOPE_IMPONIBLE_CLP = 3_380_000  # Tope imponible previsional (~87,8 UF) para planilla Art. 36
SD_Y_PRODUCTIVIDAD = 0.15       # Parámetro conservador Utility Analysis (15% salario anual por +1 DE desempeño; Schmidt & Hunter, 1998: 20-40%)


def calcular_proxies_equipo_pretratamiento(f):
    """
    Calcula proxies de equipo ESTRICTAMENTE pre-tratamiento (< t) y leave-one-out (!= i):
      - eq_tasa_elec: tasa histórica de electivas del equipo en meses 0..t-1 excluyendo al empleado i.
      - eq_eng_prom: engagement promedio histórico del equipo en meses 0..t-1 excluyendo al empleado i
        (en t=0 cae al promedio leave-one-out contemporáneo del inicio del mes t=0).
    Cero fuga futura (lookahead) y cero contaminación post-tratamiento.
    """
    f = f.sort_values(["equipo_id", "t", "emp_id"]).reset_index(drop=True)

    eq_m = f.groupby(["equipo_id", "t"], as_index=False).agg(
        eq_n=("emp_id", "size"),
        eq_sum_elec=("inicio_formacion_elec", "sum"),
        eq_sum_eng=("engagement", "sum"),
    ).sort_values(["equipo_id", "t"])

    g_eq = eq_m.groupby("equipo_id")
    eq_m["eq_cum_n_prev"] = g_eq["eq_n"].cumsum() - eq_m["eq_n"]
    eq_m["eq_cum_elec_prev"] = g_eq["eq_sum_elec"].cumsum() - eq_m["eq_sum_elec"]
    eq_m["eq_cum_eng_prev"] = g_eq["eq_sum_eng"].cumsum() - eq_m["eq_sum_eng"]

    f = f.merge(
        eq_m[["equipo_id", "t", "eq_n", "eq_sum_eng", "eq_cum_n_prev", "eq_cum_elec_prev", "eq_cum_eng_prev"]],
        on=["equipo_id", "t"], how="left"
    )

    f = f.sort_values(["emp_id", "equipo_id", "t"]).reset_index(drop=True)
    g_ie = f.groupby(["emp_id", "equipo_id"])
    emp_cum_n_prev = g_ie.cumcount()
    emp_cum_elec_prev = g_ie["inicio_formacion_elec"].cumsum() - f["inicio_formacion_elec"]
    emp_cum_eng_prev = g_ie["engagement"].cumsum() - f["engagement"]

    denom_prev = np.maximum(f["eq_cum_n_prev"].to_numpy() - emp_cum_n_prev.to_numpy(), 0)
    num_elec_prev = np.maximum(f["eq_cum_elec_prev"].to_numpy() - emp_cum_elec_prev.to_numpy(), 0.0)
    num_eng_prev = np.maximum(f["eq_cum_eng_prev"].to_numpy() - emp_cum_eng_prev.to_numpy(), 0.0)

    loo_eng_t0 = np.where(
        f["eq_n"].to_numpy() > 1,
        (f["eq_sum_eng"].to_numpy() - f["engagement"].to_numpy()) / np.maximum(f["eq_n"].to_numpy() - 1, 1),
        f["engagement"].to_numpy(),
    )

    f["eq_tasa_elec"] = np.where(denom_prev > 0, num_elec_prev / np.maximum(denom_prev, 1), 0.0)
    f["eq_eng_prom"] = np.where(denom_prev > 0, num_eng_prev / np.maximum(denom_prev, 1), loo_eng_t0)

    drop_cols = ["eq_n", "eq_sum_eng", "eq_cum_n_prev", "eq_cum_elec_prev", "eq_cum_eng_prev"]
    return f.drop(columns=drop_cols)


def preparar_cohorte_causal(fact, dim_emp, dim_eq, dim_cargo):
    """
    Construye el panel landmark persona-mes sobre todas las oportunidades elegibles de
    iniciar formación electiva (`antiguedad_meses >= 3`, `salida_mes == 0`, `t <= t_max - 12`),
    con covariables e historia formativa ESTRICTAMENTE pre-tratamiento (inicio de mes t)
    y resultado = renuncia voluntaria en los 12 meses siguientes (t+1 .. t+12).
    """
    f = fact.copy()
    f["mes"] = pd.to_datetime(f["mes"])
    f = f.sort_values(["emp_id", "mes"]).reset_index(drop=True)

    meses_ord = np.sort(f["mes"].unique())
    mes_a_t = {m: i for i, m in enumerate(meses_ord)}
    f["t"] = f["mes"].map(mes_a_t)

    # Stock formativo electivo estrictamente previo al mes t
    f["cum_elec_prev"] = (
        f.groupby("emp_id")["inicio_formacion_elec"].cumsum() - f["inicio_formacion_elec"]
    )
    f["horas_elec_acum_prev"] = (
        f.groupby("emp_id")["horas_formacion_elec"].cumsum() - f["horas_formacion_elec"]
    )

    ren_por_emp = f.loc[f["renuncia_mes"] == 1].set_index("emp_id")["t"].to_dict()
    f["t_renuncia"] = f["emp_id"].map(ren_por_emp)
    f["Y_ren_12m"] = (
        f["t_renuncia"].notna()
        & (f["t_renuncia"] >= f["t"] + 1)
        & (f["t_renuncia"] <= f["t"] + 12)
    ).astype(int)

    # Rezagos pre-tratamiento del empleado
    f["eng_lag1"] = f.groupby("emp_id")["engagement"].shift(1).fillna(f["engagement"])
    f["perf_lag1"] = f.groupby("emp_id")["desempeno"].shift(1).fillna(f["desempeno"])
    f["aus_lag1"] = f.groupby("emp_id")["ausentismo_dias"].shift(1).fillna(0)

    # Proxies de equipo estrictamente pre-tratamiento (< t) y leave-one-out (!= i)
    f = calcular_proxies_equipo_pretratamiento(f)

    # Dimensiones observables (NUNCA _oculto)
    f = f.merge(dim_emp[["emp_id", "fecha_nacimiento", "traslado_min", "genero"]], on="emp_id", how="left")
    f = f.merge(dim_eq[["equipo_id", "area", "politica_presencial_base_mes"]], on="equipo_id", how="left")
    f = f.merge(dim_cargo[["cargo_id", "nivel", "banda_media_clp"]], on="cargo_id", how="left")

    f["edad"] = (f["mes"] - pd.to_datetime(f["fecha_nacimiento"])).dt.days / 365.25
    f["salario_rel"] = calcular_salario_rel_contemporaneo(f)
    f["banda_antiguedad"] = asignar_banda(f["antiguedad_meses"].to_numpy())
    f["nombre_nivel"] = f["nivel"].map(NIVEL_MAP)
    f["mes_cal"] = f["mes"].dt.month

    t_max = int(f["t"].max())
    coh = f[
        (f["antiguedad_meses"] >= 3)
        & (f["salida_mes"] == 0)
        & (f["t"] <= t_max - 12)
    ].copy().reset_index(drop=True)
    return coh


def matriz_covariables(df):
    """
    Matriz de controles pre-tratamiento observables: incluye stock previo de formación
    (`cum_elec_prev`, `horas_elec_acum_prev`) y efectos fijos observables de `equipo_id`
    (que anida exactamente a `area` y absorbe 100 % los confusores invariantes de equipo
    `apoyo_jefatura` y `efecto_equipo_renuncia` sin colinealidad).
    """
    num_cols = [
        "antiguedad_meses", "desempeno", "engagement", "eng_lag1", "perf_lag1",
        "salario_rel", "edad", "traslado_min", "meses_desde_ult_promocion",
        "dias_politica_presencial", "aus_lag1", "eq_eng_prom", "eq_tasa_elec",
        "cum_elec_prev", "horas_elec_acum_prev", "t",
    ]
    X_num = df[num_cols].copy()
    X_num["exp_ant"] = np.exp(-df["antiguedad_meses"] / 12.0)
    X_cat = pd.get_dummies(
        df[["equipo_id", "nivel", "mes_cal"]].astype(str),
        drop_first=True, dtype=float
    )
    return pd.concat([X_num.reset_index(drop=True), X_cat.reset_index(drop=True)], axis=1)


def _ajustar_nuisance_dml(X, T, Y, emp_codes, seed=SEED, c_ps=0.5, c_m1=0.05, c_m0=0.5, tune_m1_cv=False):
    """
    Ajusta las funciones nuisance (`ps`, `mu1`, `mu0`) con cross-fitting 3-fold agrupado
    por empleado (`StratifiedGroupKFold`, 0 % fuga inter-fold).
    - `ps` y `m0` operan sobre ~47 mil filas con alto EPV (`c_ps=0.5`, `c_m0=0.5`) preservando
      la absorción completa de efectos fijos de `equipo_id`.
    - `m1` opera solo sobre tratados (~1.240 filas por fold con ~128 eventos para ~70 parámetros),
      por lo que aplica regularización L2 adaptativa (`LogisticRegressionCV` cuando `tune_m1_cv=True`,
      o `c_m1` calibrado) para evitar sobreajuste y explosión de varianza.
    """
    ps = np.zeros(len(T), dtype=float)
    mu1 = np.zeros(len(T), dtype=float)
    mu0 = np.zeros(len(T), dtype=float)
    c_m1_selected = []
    skf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    for tr, va in skf.split(X, T.astype(int), groups=emp_codes):
        if len(np.unique(T[tr])) > 1:
            p_mod = make_pipeline(StandardScaler(), LogisticRegression(C=c_ps, max_iter=500))
            p_mod.fit(X[tr], T[tr])
            ps[va] = np.clip(p_mod.predict_proba(X[va])[:, 1], 0.01, 0.99)
        else:
            ps[va] = np.clip(np.full(len(va), T[tr].mean()), 0.01, 0.99)

        tr1 = tr[T[tr] == 1]
        tr0 = tr[T[tr] == 0]
        if len(tr1) > 0 and len(np.unique(Y[tr1])) > 1:
            if tune_m1_cv and int(Y[tr1].sum()) >= 15:
                m1_mod = make_pipeline(
                    StandardScaler(),
                    LogisticRegressionCV(
                        Cs=[0.01, 0.03, 0.05, 0.1, 0.3, 1.0],
                        cv=3,
                        scoring="neg_log_loss",
                        max_iter=500,
                        random_state=seed,
                    ),
                )
                m1_mod.fit(X[tr1], Y[tr1])
                c_m1_selected.append(float(m1_mod.named_steps["logisticregressioncv"].C_[0]))
            else:
                m1_mod = make_pipeline(StandardScaler(), LogisticRegression(C=c_m1, max_iter=500))
                m1_mod.fit(X[tr1], Y[tr1])
            mu1[va] = m1_mod.predict_proba(X[va])[:, 1]
        else:
            mu1[va] = Y[tr1].mean() if len(tr1) > 0 else Y[tr].mean()

        if len(tr0) > 0 and len(np.unique(Y[tr0])) > 1:
            m0_mod = make_pipeline(StandardScaler(), LogisticRegression(C=c_m0, max_iter=500))
            m0_mod.fit(X[tr0], Y[tr0])
            mu0[va] = m0_mod.predict_proba(X[va])[:, 1]
        else:
            mu0[va] = Y[tr0].mean() if len(tr0) > 0 else Y[tr].mean()

    c_m1_eff = float(np.median(c_m1_selected)) if c_m1_selected else float(c_m1)
    return ps, mu1, mu0, c_m1_eff


def _resumen_metodos_en_mascara(T, Y, emp_codes, ps, mu1, mu0, m1_reg, m0_reg, se_reg_override=None, compute_se=True):
    """
    Calcula los 4 estimadores (Ingenuo, Regresión ajustada, IPW Hájek, AIPW Hájek) y sus IC 95 %
    clusterizados por empleado (`emp_id`) sobre una cohorte o subgrupo usando funciones nuisance
    pre-estimadas por cross-fitting (estándar DML/CATE: Chernozhukov et al. 2018; Kennedy 2023).
    """
    n_t = int(T.sum())
    n_c = int((1.0 - T).sum())
    if n_t < 25 or n_c < 50:
        return None
    ec_local, _ = pd.factorize(emp_codes)
    n_emp = int(ec_local.max() + 1)
    if n_emp < 6:
        return None

    est_ing = float(Y[T == 1].mean() - Y[T == 0].mean())
    est_reg = float((m1_reg - m0_reg).mean())

    w1 = T / ps
    w0 = (1.0 - T) / (1.0 - ps)
    est_ipw = float(np.sum(w1 * Y) / np.sum(w1) - np.sum(w0 * Y) / np.sum(w0))

    r1_bar = float(np.sum(w1 * (Y - mu1)) / np.sum(w1))
    r0_bar = float(np.sum(w0 * (Y - mu0)) / np.sum(w0))
    est_aipw = float((mu1.mean() + r1_bar) - (mu0.mean() + r0_bar))

    psi = (
        (mu1 - mu1.mean())
        - (mu0 - mu0.mean())
        + (w1 / np.mean(w1)) * (Y - mu1 - r1_bar)
        - (w0 / np.mean(w0)) * (Y - mu0 - r0_bar)
    )
    if abs(float(psi.mean())) >= 1e-8:
        raise RuntimeError(f"Función de influencia Hájek-AIPW no centrada: mean={psi.mean():.3e}")

    ests = {
        "Ingenuo": est_ing,
        "Regresión ajustada": est_reg,
        "IPW": est_ipw,
        "AIPW": est_aipw,
    }

    if not compute_se:
        return [
            dict(
                metodo=m,
                efecto_pp=round(v * 100, 3),
                ic95_inf_pp=np.nan,
                ic95_sup_pp=np.nan,
                n_tratados=n_t,
                n_controles=n_c,
            )
            for m, v in ests.items()
        ]

    def cluster_se(phi):
        phi_c = phi - phi.mean()
        s_g = np.bincount(ec_local, weights=phi_c, minlength=n_emp)
        return float(np.sqrt(np.sum(s_g ** 2)) / len(phi))

    p_t = float(T.mean())
    phi_ing = (T * (Y - Y[T == 1].mean()) / p_t) - ((1.0 - T) * (Y - Y[T == 0].mean()) / (1.0 - p_t))
    mu1_ipw = float(np.sum(w1 * Y) / np.sum(w1))
    mu0_ipw = float(np.sum(w0 * Y) / np.sum(w0))
    phi_ipw = (w1 / np.mean(w1)) * (Y - mu1_ipw) - (w0 / np.mean(w0)) * (Y - mu0_ipw)
    se_aipw = cluster_se(psi)
    se_reg = float(se_reg_override) if se_reg_override is not None else se_aipw

    ses = {
        "Ingenuo": cluster_se(phi_ing),
        "Regresión ajustada": se_reg,
        "IPW": cluster_se(phi_ipw),
        "AIPW": se_aipw,
    }

    return [
        dict(
            metodo=met,
            efecto_pp=round(val * 100, 3),
            ic95_inf_pp=round((val - 1.96 * ses[met]) * 100, 3),
            ic95_sup_pp=round((val + 1.96 * ses[met]) * 100, 3),
            n_tratados=n_t,
            n_controles=n_c,
        )
        for met, val in ests.items()
    ]


def estimar_metodos(df, n_boot=60, seed=SEED, compute_se=True, c_m1=0.05, tune_m1_cv=False):
    """
    Estima efecto causal a 12 meses por iniciación electiva (pp: negativo = reduce renuncia)
    con 4 métodos: Ingenuo, Regresión ajustada, IPW y AIPW auto-normalizado tipo Hájek.
    - Cross-fitting 3-fold con `StratifiedGroupKFold` agrupado por `emp_id` (0 % fuga inter-fold).
    - Recorte de propensiones en [0.01, 0.99] y regularización L2 calibrada en `m1_mod`.
    - IC 95 % mediante función de influencia centrada exacta clusterizada por empleado (`emp_id`).
    """
    T = df["inicio_formacion_elec"].to_numpy(dtype=float)
    Y = df["Y_ren_12m"].to_numpy(dtype=float)
    if int(T.sum()) < 25 or int((1.0 - T).sum()) < 50:
        return None

    emp_codes, _ = pd.factorize(df["emp_id"])
    if int(emp_codes.max() + 1) < 6:
        return None

    X = matriz_covariables(df).to_numpy(dtype=float)

    reg = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
    reg.fit(np.column_stack([X, T]), Y)
    m1_reg = reg.predict_proba(np.column_stack([X, np.ones(len(T))]))[:, 1]
    m0_reg = reg.predict_proba(np.column_stack([X, np.zeros(len(T))]))[:, 1]

    ps, mu1, mu0, _ = _ajustar_nuisance_dml(
        X, T, Y, emp_codes, seed=seed, c_ps=0.5, c_m1=c_m1, c_m0=0.5, tune_m1_cv=tune_m1_cv
    )

    se_reg = None
    if compute_se:
        rng = np.random.default_rng(seed)
        boot_reg = []
        emp_list = list(df.groupby("emp_id").indices.values())
        n_b = min(n_boot, 60)
        for _ in range(n_b):
            chosen = rng.integers(0, len(emp_list), size=len(emp_list))
            idx = np.concatenate([emp_list[i] for i in chosen])
            Tb, Yb = T[idx], Y[idx]
            if Tb.sum() < 15 or len(np.unique(Yb)) < 2:
                continue
            Xb = X[idx]
            reg_b = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=200))
            reg_b.fit(np.column_stack([Xb, Tb]), Yb)
            m1 = reg_b.predict_proba(np.column_stack([Xb, np.ones(len(Tb))]))[:, 1]
            m0 = reg_b.predict_proba(np.column_stack([Xb, np.zeros(len(Tb))]))[:, 1]
            boot_reg.append(float((m1 - m0).mean()))
        if len(boot_reg) >= 10:
            se_reg = float(np.std(boot_reg, ddof=1))

    return _resumen_metodos_en_mascara(
        T, Y, emp_codes, ps, mu1, mu0, m1_reg, m0_reg, se_reg_override=se_reg, compute_se=compute_se
    )


def estimar_dml_global_y_subgrupos(coh, n_boot=60, seed=SEED):
    """
    Estimación DML/CATE global y por subgrupos (Chernozhukov et al., 2018; Kennedy, 2023):
      - Ajusta `ps`, `mu1`, `mu0` una sola vez sobre la cohorte completa (`tune_m1_cv=True`
        con `StratifiedGroupKFold` por `emp_id`), evitando sobreajustar 67–70 parámetros
        en subgrupos pequeños (`Jefatura`, `Personas`, `0-1 año`).
      - Ajusta la regresión de resultado global una sola vez incluyendo interacciones
        `T × (nivel, área, banda_antigüedad)` para capturar heterogeneidad sin colapsar df.
      - Calcula efectos e IC 95 % clusterizados por `emp_id` para Total y todos los segmentos.
    Retorna `(ef_df, c_m1_opt)` para reutilizar `c_m1_opt` en Monte Carlo y Sensibilidad_U.
    """
    T = coh["inicio_formacion_elec"].to_numpy(dtype=float)
    Y = coh["Y_ren_12m"].to_numpy(dtype=float)
    emp_codes, _ = pd.factorize(coh["emp_id"])
    X = matriz_covariables(coh).to_numpy(dtype=float)

    ps, mu1, mu0, c_m1_opt = _ajustar_nuisance_dml(
        X, T, Y, emp_codes, seed=seed, c_ps=0.5, c_m1=0.05, c_m0=0.5, tune_m1_cv=True
    )

    # Regresión ajustada global con interacciones T × segmento para heterogeneidad regularizada
    Z_het = pd.get_dummies(
        coh[["area", "nombre_nivel", "banda_antiguedad"]].astype(str),
        drop_first=True,
        dtype=float,
    ).to_numpy(dtype=float)

    def _design_reg(X_arr, Z_arr, T_vec):
        return np.column_stack([X_arr, T_vec, Z_arr * T_vec[:, None]])

    reg = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
    reg.fit(_design_reg(X, Z_het, T), Y)
    m1_reg = reg.predict_proba(_design_reg(X, Z_het, np.ones(len(T))))[:, 1]
    m0_reg = reg.predict_proba(_design_reg(X, Z_het, np.zeros(len(T))))[:, 1]

    # Máscaras de segmentos (Total + Área + Nivel + Antigüedad)
    seg_specs = [("Total", "Total", np.ones(len(coh), dtype=bool))]
    for col, st in [("area", "Área"), ("nombre_nivel", "Nivel"), ("banda_antiguedad", "Antigüedad")]:
        for val in sorted(coh[col].dropna().unique()):
            seg_specs.append((st, str(val), (coh[col] == val).to_numpy()))

    # Bootstrap clusterizado por empleado compartido en una sola pasada para Regresión ajustada
    rng = np.random.default_rng(seed)
    emp_list = list(coh.groupby("emp_id").indices.values())
    boot_reg_seg = {(st, sv): [] for st, sv, _ in seg_specs}
    n_b = min(n_boot, 60)
    for _ in range(n_b):
        chosen = rng.integers(0, len(emp_list), size=len(emp_list))
        idx = np.concatenate([emp_list[i] for i in chosen])
        Tb, Yb = T[idx], Y[idx]
        if Tb.sum() < 25 or len(np.unique(Yb)) < 2:
            continue
        Xb, Zb = X[idx], Z_het[idx]
        reg_b = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=200))
        reg_b.fit(_design_reg(Xb, Zb, Tb), Yb)
        d_b = (
            reg_b.predict_proba(_design_reg(Xb, Zb, np.ones(len(Tb))))[:, 1]
            - reg_b.predict_proba(_design_reg(Xb, Zb, np.zeros(len(Tb))))[:, 1]
        )
        for st, sv, msk in seg_specs:
            mb = msk[idx]
            if mb.sum() > 0:
                boot_reg_seg[(st, sv)].append(float(d_b[mb].mean()))

    ef_rows = []
    for st, sv, msk in seg_specs:
        b_vals = boot_reg_seg[(st, sv)]
        se_reg_s = float(np.std(b_vals, ddof=1)) if len(b_vals) >= 10 else None
        res = _resumen_metodos_en_mascara(
            T[msk], Y[msk], emp_codes[msk], ps[msk], mu1[msk], mu0[msk],
            m1_reg[msk], m0_reg[msk], se_reg_override=se_reg_s, compute_se=True
        )
        if res:
            for r in res:
                ef_rows.append(dict(segmento_tipo=st, segmento=sv, **r))

    ef_df = pd.DataFrame(ef_rows)[[
        "metodo", "segmento_tipo", "segmento", "efecto_pp", "ic95_inf_pp", "ic95_sup_pp", "n_tratados", "n_controles"
    ]]
    return ef_df, c_m1_opt


def calcular_efecto_verdadero_12m(n_rep=10, seed0=1000):
    """
    Calcula el ATE verdadero exacto a 12 meses del mismo estimando observacional
    (`do(T_t = 1)` con `p_completar` vs `do(T_t = 0)` sobre toda la cohorte landmark
    elegible), evolucionando vectorizadamente el DGP completo en `h = 1..12` desde
    el estado latente verdadero de cada fila en `coh` (`sim.evolucionar_contrafactual_12m`).
    """
    records = []
    for rep in range(n_rep):
        t_sim = sim.simular(seed0 + rep, formacion=True, incluir_latentes=True)
        coh = preparar_cohorte_causal(
            t_sim["Fact_Empleado_Mes"], t_sim["Dim_Empleado"],
            t_sim["Dim_Equipo"], t_sim["Dim_Cargo"]
        )
        coh["ite_pp"] = sim.evolucionar_contrafactual_12m(
            t_sim["_dgp_ctx"], coh[["emp_id", "mes"]], seed_crn=90_000 + rep
        )

        records.append(("Total", "Total", rep, float(coh["ite_pp"].mean())))
        for seg_col, seg_tipo in [("area", "Área"), ("nombre_nivel", "Nivel"), ("banda_antiguedad", "Antigüedad")]:
            for seg_val, grp in coh.groupby(seg_col):
                records.append((seg_tipo, str(seg_val), rep, float(grp["ite_pp"].mean())))

    rdf = pd.DataFrame(records, columns=["segmento_tipo", "segmento", "rep", "efecto_pp"])
    out = rdf.groupby(["segmento_tipo", "segmento"], as_index=False).agg(
        efecto_verdadero_pp=("efecto_pp", "mean"),
        ee_pp=("efecto_pp", lambda s: float(s.std(ddof=1) / np.sqrt(len(s)))),
        n_replicas=("rep", "count"),
    )
    out["efecto_verdadero_pp"] = out["efecto_verdadero_pp"].round(3)
    out["ee_pp"] = out["ee_pp"].round(3)
    return out


def correr_monte_carlo(n_rep=30, seed0=2000, c_m1=0.05):
    rows = []
    for k in range(n_rep):
        sd = seed0 + k
        t_sim = sim.simular(sd, formacion=True)
        coh = preparar_cohorte_causal(
            t_sim["Fact_Empleado_Mes"], t_sim["Dim_Empleado"],
            t_sim["Dim_Equipo"], t_sim["Dim_Cargo"]
        )
        res = estimar_metodos(coh, seed=sd, compute_se=False, c_m1=c_m1)
        for r in res:
            rows.append(dict(replica=k + 1, semilla=sd, metodo=r["metodo"], efecto_pp=r["efecto_pp"]))
    return pd.DataFrame(rows)


def correr_sensibilidad_U(fuerzas=(0.0, 0.5, 1.0, 1.5, 2.0), n_rep=20, c_m1=0.05):
    """
    Varía el multiplicador de s_U y b_U usando Common Random Numbers (CRN: mismas
    20 semillas en cada nivel de fuerza_U) para minimizar varianza Monte Carlo.
    Con `equipo_id` controlado en `matriz_covariables`, cuando `fuerza_U = 0.0` no queda
    confusión no observada residual.
    """
    orig_sU, orig_bU = sim.P["s_U"], sim.P["b_U"]
    raw_rows = []
    try:
        for f_u in fuerzas:
            sim.P["s_U"] = orig_sU * f_u
            sim.P["b_U"] = orig_bU * f_u
            for r_i in range(n_rep):
                sd = 3000 + r_i
                t_sim = sim.simular(sd, formacion=True)
                coh = preparar_cohorte_causal(
                    t_sim["Fact_Empleado_Mes"], t_sim["Dim_Empleado"],
                    t_sim["Dim_Equipo"], t_sim["Dim_Cargo"]
                )
                res = estimar_metodos(coh, seed=SEED + r_i, compute_se=False, c_m1=c_m1)
                for r in res:
                    raw_rows.append(dict(fuerza_U=round(float(f_u), 2), metodo=r["metodo"], efecto_pp=r["efecto_pp"]))
    finally:
        sim.P["s_U"], sim.P["b_U"] = orig_sU, orig_bU

    df_s = pd.DataFrame(raw_rows).groupby(["fuerza_U", "metodo"], as_index=False).agg(
        efecto_pp=("efecto_pp", "mean"),
        ee_mc_pp=("efecto_pp", lambda s: float(s.std(ddof=1) / np.sqrt(len(s)))),
    )
    df_s["efecto_pp"] = df_s["efecto_pp"].round(3)
    df_s["ee_mc_pp"] = df_s["ee_mc_pp"].round(3)
    return df_s


def estimar_credito_sence(ff_elec, f12_empresa, dim_curso):
    """
    Estima crédito tributario bruto por franquicia SENCE Chile (Ley N° 19.518) y tope
    anual empresa del Art. 36:
    - Topes valor hora elegible (referencia SENCE 2025-2026 con +20 % Comité Bipartito):
        Presencial $10.800/h; Mixta $8.400/h; Online $6.720/h.
    - Tramos legales Art. 37 calculados sobre la REMUNERACIÓN BRUTA MENSUAL sin truncar
      en unidades tributarias mensuales (UTM = $69.000):
        <= 25 UTM ($1.725.000): 100 %;
        25 - 50 UTM ($1.725.001 - $3.450.000): 50 %;
        > 50 UTM (> $3.450.000): 15 %.
    - Excluye certificaciones internacionales sin código SENCE (EL12 PMP) e incompletos.
    - Tope Art. 36 a nivel empresa (RUT): 1 % de la planilla anual de remuneraciones
      imponibles (cada remuneración mensual topada a `TOPE_IMPONIBLE_CLP = $3.380.000`).
    Retorna `(cred_bruto, tope_1pct_empresa)`.
    """
    m = ff_elec.merge(dim_curso[["curso_id", "modalidad"]], on="curso_id", how="left")
    vh_map = {"Presencial": 10_800.0, "Mixta": 8_400.0, "Online": 6_720.0}
    vh = m["modalidad"].map(vh_map).fillna(6_720.0)
    tope_curso = np.minimum(m["costo_directo"], m["horas"] * vh)
    sal_bruto = m["salario_mensual"]
    tramo = np.select(
        [sal_bruto <= 25 * UTM_CLP, sal_bruto <= 50 * UTM_CLP],
        [1.00, 0.50],
        default=0.15,
    )
    elegible = (m["completo"] == 1) & (m["curso_id"] != "EL12")
    cred_bruto = float(np.where(elegible, tope_curso * tramo, 0.0).sum())
    planilla_imp_anual_empresa = float(
        np.minimum(f12_empresa["salario_mensual"], TOPE_IMPONIBLE_CLP).sum()
    )
    tope_1pct_empresa = 0.01 * planilla_imp_anual_empresa
    return cred_bruto, tope_1pct_empresa


def _demean_twfe(mat, g1, g2, tol=1e-9, max_iter=50):
    """Proyección alternada de Frisch-Waugh-Lovell para absorber efectos fijos bidireccionales (emp_id + mes)."""
    X = mat.astype(float).copy()
    s1 = pd.Series(g1)
    s2 = pd.Series(g2)
    for _ in range(max_iter):
        prev = X.copy()
        X -= pd.DataFrame(X).groupby(s1).transform("mean").to_numpy()
        X -= pd.DataFrame(X).groupby(s2).transform("mean").to_numpy()
        if np.max(np.abs(X - prev)) < tol:
            break
    return X


def estimar_productividad_fe(fact, form):
    """
    Estima de forma 100 % observable (sin usar `_oculto`) el efecto causal de completar un curso
    electivo sobre el desempeño laboral (`desempeno`) en horizontes h = -2, -1 (placebos de
    tendencias paralelas) y h = +1..+12 meses posteriores, mediante Proyecciones Locales TWFE
    (Jordà, 2005) con efectos fijos de individuo (`emp_id`) y mes (`mes`), controlando el estado
    basal (`desempeno_t`, `engagement_t`) y cursos intermedios en (t+1..t+h-1).
    Absorber `emp_id` elimina el 100 % de la confusión fija no observada `U`, resolviendo el sesgo
    de selección en la dimensión continua repetida de productividad.
    Retorna `(prod_df, ganancia_media_12m_de)`.
    """
    f = fact.sort_values(["emp_id", "mes"]).reset_index(drop=True).copy()
    meses_ord = np.sort(f["mes"].unique())
    f["t"] = f["mes"].map({m: i for i, m in enumerate(meses_ord)})

    fc = form[(form["tipo"] == "Electivo") & (form["completo"] == 1)].copy()
    fc["mes"] = fc["fecha_inicio"].values.astype("datetime64[M]")
    fc_cnt = fc.groupby(["emp_id", "mes"], as_index=False).size().rename(columns={"size": "comp_elec"})
    f = f.merge(fc_cnt, on=["emp_id", "mes"], how="left")
    f["comp_elec"] = f["comp_elec"].fillna(0.0).astype(float)

    sd_des = float(f["desempeno"].std(ddof=1))
    rows = []
    post_de = []
    for h in [-2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]:
        fh = f.copy()
        fh["y_h"] = fh.groupby("emp_id")["desempeno"].shift(-h)
        if h > 1:
            inter = np.zeros(len(fh), dtype=float)
            for j in range(1, h):
                inter += fh.groupby("emp_id")["comp_elec"].shift(-j).fillna(0.0).to_numpy()
            fh["inter"] = inter
            cols = ["comp_elec", "desempeno", "engagement", "inter"]
        else:
            cols = ["comp_elec", "desempeno", "engagement"]

        sub = fh.dropna(subset=["y_h", "desempeno", "engagement"]).copy().reset_index(drop=True)
        sub = sub[sub.groupby("emp_id")["t"].transform("size") >= 2].reset_index(drop=True)
        ec, _ = pd.factorize(sub["emp_id"])
        tc = sub["t"].to_numpy(dtype=int)

        M = _demean_twfe(np.column_stack([sub["y_h"].to_numpy(dtype=float), sub[cols].to_numpy(dtype=float)]), ec, tc)
        n_fe = int(ec.max() + 1) + int(len(np.unique(tc))) - 1
        mod = sm.OLS(M[:, 0], M[:, 1:]).fit(cov_type="cluster", cov_kwds={"groups": ec})
        dof_scale = float(np.sqrt((len(M) - 1) / max(len(M) - n_fe - len(cols), 1)))

        b = float(mod.params[0])
        se = float(mod.bse[0]) * dof_scale
        pv = float(mod.pvalues[0])
        b_de = b / sd_des
        if h >= 1:
            post_de.append(b_de)
        rows.append(dict(
            horizonte_mes=int(h),
            tipo_periodo="Pre-tratamiento (placebo)" if h < 0 else "Post-curso (efecto causal)",
            efecto_desempeno_pts=round(b, 4),
            efecto_desempeno_de=round(b_de, 4),
            ic95_inf_pts=round(b - 1.96 * se, 4),
            ic95_sup_pts=round(b + 1.96 * se, 4),
            p_valor=round(pv, 4),
            n_obs=int(len(sub)),
        ))

    prod_df = pd.DataFrame(rows)
    ganancia_media_12m_de = float(np.mean(post_de))
    return prod_df, ganancia_media_12m_de


def calcular_roi(
    fact,
    form,
    dim_eq,
    dim_cargo,
    dim_curso,
    efecto_causal_df,
    efecto_verdadero_df=None,
    ganancia_prod_12m_de=0.0,
):
    """
    Calcula ROI_Formacion y Sensibilidad_ROI sobre los últimos 12 meses bajo 2 escenarios
    explícitos (`escenario`):
      1) `ROI Integral (Retención + Productividad)`: suma el ahorro por retención (ATE real
         del DGP, reactivo al What-if de múltiplo) + el beneficio de productividad identificado
         observacionalmente vía Proyecciones Locales TWFE con FE de individuo (`ganancia_prod_12m_de`
         × `SD_Y_PRODUCTIVIDAD = 15 %` del salario anual sobre cursos completados; Schmidt & Hunter,
         1998; Cascio & Boudreau, 2011).
      2) `Solo Retención (sin productividad)`: cota inferior conservadora sin monetizar productividad.
         No se monetiza la estimación observacional AIPW sesgada por `U` (`significativo_95 = 0`),
         cuyo límite metodológico ya queda expuesto en `Efecto_Causal` y `Sensibilidad_U`.
    - Tope SENCE 1 % (Art. 36 Ley N° 19.518) a nivel empresa (RUT) con prorrateo aditivo exacto.
    """
    fact = fact.copy()
    form = form.copy()
    fact["mes"] = pd.to_datetime(fact["mes"])
    form["fecha_inicio"] = pd.to_datetime(form["fecha_inicio"])

    ini_12m = fact["mes"].max() - pd.DateOffset(months=11)
    f12 = fact[fact["mes"] >= ini_12m].copy()
    f12 = f12.merge(dim_eq[["equipo_id", "area"]], on="equipo_id", how="left")
    f12 = f12.merge(dim_cargo[["cargo_id", "nivel"]], on="cargo_id", how="left")
    f12["nombre_nivel"] = f12["nivel"].map(NIVEL_MAP)
    f12["banda_antiguedad"] = asignar_banda(f12["antiguedad_meses"].to_numpy())

    ff12 = form[(form["fecha_inicio"] >= ini_12m) & (form["tipo"] == "Electivo")].copy()
    ff12["mes"] = ff12["fecha_inicio"].values.astype("datetime64[M]")
    ff12 = ff12.merge(
        f12[["emp_id", "mes", "area", "nombre_nivel", "banda_antiguedad", "salario_mensual"]],
        on=["emp_id", "mes"], how="left"
    )
    ff12["horas_efectivas"] = np.where(ff12["completo"] == 1, ff12["horas"], np.round(0.4 * ff12["horas"]))
    ff12["costo_horas"] = ff12["horas_efectivas"] * (ff12["salario_mensual"] / 176.0)

    # Tope legal SENCE 1 % a nivel empresa (RUT) y factor de prorrateo aditivo
    cred_bruto_empresa, tope_1pct_empresa = estimar_credito_sence(ff12, f12, dim_curso)
    factor_tope = min(1.0, tope_1pct_empresa / max(cred_bruto_empresa, 1.0))

    aipw = efecto_causal_df[efecto_causal_df["metodo"] == "AIPW"].copy()
    escenarios = []
    if efecto_verdadero_df is not None:
        v_df = efecto_verdadero_df.copy()
        v_df["efecto_pp"] = v_df["efecto_verdadero_pp"]
        v_df["ic95_inf_pp"] = v_df["efecto_verdadero_pp"] - 1.96 * v_df["ee_pp"]
        v_df["ic95_sup_pp"] = v_df["efecto_verdadero_pp"] + 1.96 * v_df["ee_pp"]
        escenarios.append(("ROI Integral (Retención + Productividad)", v_df, True))
        escenarios.append(("Solo Retención (sin productividad)", v_df, False))
    else:
        escenarios.append(("Solo Retención (sin productividad)", aipw, False))

    multiplo_base = 0.75

    def _ben_prod_sub(sub_ff, incluir_prod):
        if not incluir_prod or ganancia_prod_12m_de <= 0.0:
            return 0.0
        comp_ff = sub_ff[sub_ff["completo"] == 1]
        if comp_ff.empty:
            return 0.0
        return float((comp_ff["salario_mensual"] * 12.0).sum() * ganancia_prod_12m_de * SD_Y_PRODUCTIVIDAD)

    def _roi_row(esc_nombre, ef_src, incluir_prod, seg_tipo, seg_val, sub_ff):
        row_ef = ef_src[(ef_src["segmento_tipo"] == seg_tipo) & (ef_src["segmento"] == seg_val)]
        if row_ef.empty or sub_ff.empty:
            return None
        ef_pp = float(row_ef["efecto_pp"].iloc[0])
        ic_inf_pp = float(row_ef["ic95_inf_pp"].iloc[0])
        ic_sup_pp = float(row_ef["ic95_sup_pp"].iloc[0])
        sig_95 = int((ic_sup_pp < 0.0) or (ic_inf_pp > 0.0))

        ef_c = -ef_pp / 100.0
        ef_lo = -ic_sup_pp / 100.0
        ef_hi = -ic_inf_pp / 100.0

        n_iniciaciones_anio = float(len(sub_ff))
        sal_anual_trat = float(sub_ff["salario_mensual"].mean() * 12.0)
        costo_dir = float(sub_ff["costo_directo"].sum())
        costo_hrs = float(sub_ff["costo_horas"].sum())
        cred_bruto_seg, _ = estimar_credito_sence(sub_ff, f12, dim_curso)
        cred_sence = cred_bruto_seg * factor_tope

        costo_tot = costo_dir + costo_hrs
        costo_neto_sence = max(costo_dir - cred_sence, 0.0) + costo_hrs

        ren_ev = ef_c * n_iniciaciones_anio
        ren_ev_lo = ef_lo * n_iniciaciones_anio
        ren_ev_hi = ef_hi * n_iniciaciones_anio

        ben_ret = ren_ev * sal_anual_trat * multiplo_base
        ben_ret_lo = ren_ev_lo * sal_anual_trat * multiplo_base
        ben_ret_hi = ren_ev_hi * sal_anual_trat * multiplo_base
        ben_prod = _ben_prod_sub(sub_ff, incluir_prod)

        ben_tot = ben_ret + ben_prod
        ben_tot_lo = ben_ret_lo + ben_prod
        ben_tot_hi = ben_ret_hi + ben_prod

        roi = (ben_tot - costo_tot) / costo_tot if costo_tot > 0 else np.nan
        roi_lo = (ben_tot_lo - costo_tot) / costo_tot if costo_tot > 0 else np.nan
        roi_hi = (ben_tot_hi - costo_tot) / costo_tot if costo_tot > 0 else np.nan
        roi_sence = (ben_tot - costo_neto_sence) / costo_neto_sence if costo_neto_sence > 0 else np.nan

        return dict(
            escenario=esc_nombre,
            segmento_tipo=seg_tipo,
            segmento=seg_val,
            costo_directo_clp=round(costo_dir),
            costo_horas_clp=round(costo_hrs),
            renuncias_evitadas=round(ren_ev, 2),
            beneficio_clp=round(ben_ret),
            beneficio_productividad_clp=round(ben_prod),
            roi=round(roi, 4),
            roi_ic_inf=round(roi_lo, 4),
            roi_ic_sup=round(roi_hi, 4),
            credito_sence_est_clp=round(cred_sence),
            roi_con_sence=round(roi_sence, 4),
            significativo_95=sig_95,
        )

    roi_rows = []
    sens_rows = []
    n_iniciaciones_tot = float(len(ff12))
    sal_anual_tot = float(ff12["salario_mensual"].mean() * 12.0)
    costo_dir_tot = float(ff12["costo_directo"].sum())
    costo_hrs_tot = float(ff12["costo_horas"].sum())
    cred_tot = cred_bruto_empresa * factor_tope
    costo_tot = costo_dir_tot + costo_hrs_tot
    costo_neto = max(costo_dir_tot - cred_tot, 0.0) + costo_hrs_tot

    for esc_nombre, ef_src, incluir_prod in escenarios:
        r_tot = _roi_row(esc_nombre, ef_src, incluir_prod, "Total", "Total", ff12)
        if r_tot:
            roi_rows.append(r_tot)
        for col, st in [("area", "Área"), ("nombre_nivel", "Nivel"), ("banda_antiguedad", "Antigüedad")]:
            for val in sorted(f12[col].dropna().unique()):
                r = _roi_row(esc_nombre, ef_src, incluir_prod, st, str(val), ff12[ff12[col] == val])
                if r:
                    roi_rows.append(r)

        row_tot = ef_src[(ef_src["segmento_tipo"] == "Total") & (ef_src["segmento"] == "Total")].iloc[0]
        ef_c = -float(row_tot["efecto_pp"]) / 100.0
        ef_lo = -float(row_tot["ic95_sup_pp"]) / 100.0
        ef_hi = -float(row_tot["ic95_inf_pp"]) / 100.0
        ben_prod_tot = _ben_prod_sub(ff12, incluir_prod)

        for mult in [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00]:
            ben = (ef_c * n_iniciaciones_tot) * sal_anual_tot * mult + ben_prod_tot
            ben_lo = (ef_lo * n_iniciaciones_tot) * sal_anual_tot * mult + ben_prod_tot
            ben_hi = (ef_hi * n_iniciaciones_tot) * sal_anual_tot * mult + ben_prod_tot
            sens_rows.append(dict(
                escenario=esc_nombre,
                multiplo_costo_reemplazo=mult,
                roi=round((ben - costo_tot) / costo_tot, 4),
                roi_ic_inf=round((ben_lo - costo_tot) / costo_tot, 4),
                roi_ic_sup=round((ben_hi - costo_tot) / costo_tot, 4),
                roi_con_sence=round((ben - costo_neto) / costo_neto, 4),
            ))

    return pd.DataFrame(roi_rows), pd.DataFrame(sens_rows)


def analizar_presencialidad_fe(fact, dim_emp, dim_eq):
    """
    Modelo TWFE sin contaminación transversal entre equipos, explotando exclusivamente
    la variación intra-equipo de `mes_critico`:
      1) Total: `renuncia_mes ~ dias_sem_eq + EF(equipo_id) + EF(mes)`.
      2) Por tramo de traslado (`≤ 30 min`, `31–60 min`, `> 60 min`): absorbe efectos fijos
         interactuados `EF(equipo_id × traslado_tramo)` y `EF(mes × traslado_tramo)`,
         eliminando 100 % la variación entre equipos (`D_bar_g × 1(tramo)`).
      3) Interacción continua: absorbe `EF(equipo_id)`, `EF(mes)`, pendientes por equipo
         `equipo_id × traslado_z` y pendientes por mes `mes × traslado_z`, eliminando 100 %
         la contaminación transversal `D_bar_g × Z_i`.
    Errores estándar clusterizados por `equipo_id` con ajuste exacto de grados de libertad.
    """
    f = fact.merge(dim_emp[["emp_id", "traslado_min"]], on="emp_id", how="left")
    f = f.merge(dim_eq[["equipo_id", "area"]], on="equipo_id", how="left")
    f["dias_sem_eq"] = 5.0 * f["dias_politica_presencial"] / f["dias_habiles_mes"]
    tramos = ["≤ 30 min", "31–60 min", "> 60 min"]
    f["traslado_tramo"] = pd.cut(f["traslado_min"], bins=[0, 30, 60, 200], labels=tramos)
    log_tr = np.log(f["traslado_min"].to_numpy(dtype=float))
    f["traslado_z"] = (log_tr - log_tr.mean()) / log_tr.std(ddof=1)
    f["mes_str"] = pd.to_datetime(f["mes"]).dt.strftime("%Y-%m")

    y = f["renuncia_mes"].to_numpy(dtype=float)
    grupos_eq = f["equipo_id"].to_numpy()
    d_sem = f["dias_sem_eq"].to_numpy(dtype=float)

    # 1) Efecto promedio total: TWFE (EF equipo + EF mes)
    fe_eq = pd.get_dummies(f["equipo_id"], drop_first=True, dtype=float)
    fe_mes = pd.get_dummies(f["mes_str"], drop_first=True, dtype=float)
    X_tot = pd.concat([
        pd.DataFrame({"const": 1.0, "dias_sem_eq": d_sem}, index=f.index),
        fe_eq, fe_mes,
    ], axis=1)
    mod_tot = sm.OLS(y, X_tot).fit(cov_type="cluster", cov_kwds={"groups": grupos_eq})
    b_tot = float(mod_tot.params["dias_sem_eq"]) * 12.0 * 100.0
    se_tot = float(mod_tot.bse["dias_sem_eq"]) * 12.0 * 100.0

    # 2) Modelo por tramos absorbiendo EF(equipo_id × tramo) + EF(mes × tramo)
    # Construir bloques por tramo garantiza colinealidad cero y absorción exacta de D_bar_g × 1(tramo) y D_bar_t × 1(tramo)
    slope_cols = {}
    fe_blocks = []
    for k, lbl in enumerate(tramos):
        ind_k = (f["traslado_tramo"].astype(str) == lbl).to_numpy(dtype=float)
        col_s = f"dias_tramo_{k}"
        slope_cols[lbl] = col_s
        fe_blocks.append(pd.Series(d_sem * ind_k, index=f.index, name=col_s))
        # Intercepto + (n_eq - 1) dummies de equipo + (n_mes - 1) dummies de mes dentro del tramo k
        fe_blocks.append(pd.Series(ind_k, index=f.index, name=f"int_tr_{k}"))
        fe_blocks.append(fe_eq.mul(ind_k, axis=0).add_prefix(f"eq_tr{k}_"))
        fe_blocks.append(fe_mes.mul(ind_k, axis=0).add_prefix(f"mes_tr{k}_"))
    X_int = pd.concat(fe_blocks, axis=1)
    mod_int = sm.OLS(y, X_int).fit(cov_type="cluster", cov_kwds={"groups": grupos_eq})

    # 3) Interacción continua absorbiendo EF(equipo), EF(mes), equipo × traslado_z y mes × traslado_z
    tz = f["traslado_z"].to_numpy(dtype=float)
    X_cont = pd.concat([
        pd.DataFrame({
            "const": 1.0,
            "dias_sem_eq": d_sem,
            "traslado_z": tz,
            "dias_x_tz": d_sem * tz,
        }, index=f.index),
        fe_eq,
        fe_mes,
        fe_eq.mul(tz, axis=0).add_prefix("eq_tz_"),
        fe_mes.mul(tz, axis=0).add_prefix("mes_tz_"),
    ], axis=1)
    mod_cont = sm.OLS(y, X_cont).fit(cov_type="cluster", cov_kwds={"groups": grupos_eq})
    p_inter_cont = float(mod_cont.pvalues["dias_x_tz"])
    b_inter_cont = float(mod_cont.params["dias_x_tz"]) * 12.0 * 100.0
    print(
        f"   TWFE intra-equipo interacción continua dias_sem_eq × log(traslado): "
        f"{b_inter_cont:+.3f} pp/año por +1 DE (p = {p_inter_cont:.4f})"
    )

    rows = [dict(
        grupo_traslado="Total",
        efecto_anual_pp_por_dia_sem=round(b_tot, 3),
        ic95_inf_pp=round(b_tot - 1.96 * se_tot, 3),
        ic95_sup_pp=round(b_tot + 1.96 * se_tot, 3),
        p_valor=round(float(mod_tot.pvalues["dias_sem_eq"]), 4),
        n_obs=int(len(f)),
    )]

    for lbl in tramos:
        col_s = slope_cols[lbl]
        b = float(mod_int.params[col_s]) * 12.0 * 100.0
        se = float(mod_int.bse[col_s]) * 12.0 * 100.0
        pv = float(mod_int.pvalues[col_s])
        rows.append(dict(
            grupo_traslado=lbl,
            efecto_anual_pp_por_dia_sem=round(b, 3),
            ic95_inf_pp=round(b - 1.96 * se, 3),
            ic95_sup_pp=round(b + 1.96 * se, 3),
            p_valor=round(pv, 4),
            n_obs=int((f["traslado_tramo"] == lbl).sum()),
        ))
    return pd.DataFrame(rows)


def main():
    print("Cargando tablas base desde:", DATA_DIR)
    fact = pd.read_csv(DATA_DIR / "Fact_Empleado_Mes.csv", parse_dates=["mes"])
    form = pd.read_csv(DATA_DIR / "Fact_Formacion.csv", parse_dates=["fecha_inicio"])
    dim_emp = pd.read_csv(DATA_DIR / "Dim_Empleado.csv", parse_dates=["fecha_nacimiento", "fecha_ingreso", "fecha_salida"])
    dim_eq = pd.read_csv(DATA_DIR / "Dim_Equipo.csv")
    dim_cargo = pd.read_csv(DATA_DIR / "Dim_Cargo.csv")
    dim_curso = pd.read_csv(DATA_DIR / "Dim_Curso.csv")

    print("1/7 Preparando cohorte causal landmark (DML/CATE global + subgrupos, EF equipo_id, StratifiedGroupKFold, L2 CV en m1)...")
    coh = preparar_cohorte_causal(fact, dim_emp, dim_eq, dim_cargo)
    ef_df, c_m1_opt = estimar_dml_global_y_subgrupos(coh, n_boot=60, seed=SEED)
    ef_df.to_csv(OUT_DIR / "Efecto_Causal.csv", index=False, encoding="utf-8")
    print(f"   Regularización L2 seleccionada por CV en m1_mod: C = {c_m1_opt:.4f}")
    print(ef_df[ef_df["segmento_tipo"] == "Total"].to_string(index=False))

    print("\n2/7 Calculando ATE verdadero exacto del DGP a 12 meses (10 réplicas)...")
    verd_df = calcular_efecto_verdadero_12m(n_rep=10, seed0=1000)
    verd_df.to_csv(OUT_DIR / "Efecto_Verdadero.csv", index=False, encoding="utf-8")
    print(verd_df[verd_df["segmento_tipo"].isin(["Total", "Nivel"])].to_string(index=False))

    print("\n3/7 Corriendo distribución Monte Carlo (30 semillas, C_m1 calibrado)...")
    mc_df = correr_monte_carlo(n_rep=30, seed0=2000, c_m1=c_m1_opt)
    mc_df.to_csv(OUT_DIR / "Monte_Carlo.csv", index=False, encoding="utf-8")
    mc_sum = mc_df.groupby("metodo")["efecto_pp"].agg(["mean", "std"])
    mc_sum["ee_mc"] = mc_sum["std"] / np.sqrt(30)
    print(mc_sum.round(3))

    print("\n4/7 Corriendo sensibilidad a confusión no observada U (20 réplicas CRN, C_m1 calibrado)...")
    sens_u_df = correr_sensibilidad_U(fuerzas=(0.0, 0.5, 1.0, 1.5, 2.0), n_rep=20, c_m1=c_m1_opt)
    sens_u_df.to_csv(OUT_DIR / "Sensibilidad_U.csv", index=False, encoding="utf-8")
    print(sens_u_df.pivot(index="fuerza_U", columns="metodo", values="efecto_pp").round(3))

    print("\n5/7 Estimando efecto causal sobre productividad/desempeño (Local Projections TWFE FE emp_id + mes, elimina U)...")
    prod_df, ganancia_prod_12m_de = estimar_productividad_fe(fact, form)
    prod_df.to_csv(OUT_DIR / "Efecto_Productividad.csv", index=False, encoding="utf-8")
    print(f"   Ganancia causal media 12m en desempeño: +{ganancia_prod_12m_de:.4f} DE (SD_y={SD_Y_PRODUCTIVIDAD:.0%})")
    print(prod_df[prod_df["horizonte_mes"].isin([-2, -1, 1, 6, 12])].to_string(index=False))

    print("\n6/7 Calculando ROI Integral + Solo Retención (sin productividad) + SENCE...")
    roi_df, sens_roi_df = calcular_roi(
        fact, form, dim_eq, dim_cargo, dim_curso, ef_df,
        efecto_verdadero_df=verd_df,
        ganancia_prod_12m_de=ganancia_prod_12m_de,
    )
    roi_df.to_csv(OUT_DIR / "ROI_Formacion.csv", index=False, encoding="utf-8")
    sens_roi_df.to_csv(OUT_DIR / "Sensibilidad_ROI.csv", index=False, encoding="utf-8")
    print(roi_df[roi_df["segmento_tipo"] == "Total"].to_string(index=False))

    print("\n7/7 Estimando efecto de presencialidad TWFE intra-equipo (equipo×tramo + mes×tramo)...")
    pres_df = analizar_presencialidad_fe(fact, dim_emp, dim_eq)
    pres_df.to_csv(OUT_DIR / "Efecto_Presencialidad.csv", index=False, encoding="utf-8")
    print(pres_df.to_string(index=False))

    print(f"\nListo! 8 tablas causales, productividad y ROI guardadas en {OUT_DIR}")


if __name__ == "__main__":
    main()
