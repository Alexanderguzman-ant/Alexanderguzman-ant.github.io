#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
utils_pa.py — Funciones compartidas y sin duplicación para el pipeline de People Analytics.
Centraliza transformaciones transversales observables (bandas de antigüedad, mapeo de nivel
y salario relativo contemporáneo) usadas tanto en inferencia causal como en riesgo predictivo.
"""
import numpy as np

NIVEL_MAP = {1: "Analista Jr", 2: "Analista", 3: "Senior", 4: "Jefatura"}
BANDAS_ORDEN = ["0-1 año", "1-3 años", "3-5 años", "5+ años"]


def asignar_banda(ant) -> np.ndarray:
    """Clasifica antigüedad en meses en las 4 bandas conformadas del modelo semántico."""
    ant_arr = np.asarray(ant)
    return np.select(
        [ant_arr < 12, ant_arr < 36, ant_arr < 60],
        ["0-1 año", "1-3 años", "3-5 años"],
        default="5+ años",
    )


def calcular_salario_rel_contemporaneo(df, col_sal: str = "salario_mensual") -> np.ndarray:
    """
    Salario relativo contemporáneo 100 % observable y libre de deriva inflacionaria:
    log(salario_i / mediana_leave_one_out(cargo_id, mes)).
    Usa mediana leave-one-out cuando el estrato (cargo_id, mes) tiene n >= 3 para evitar
    auto-inclusión en cargos pequeños (ej. Jefaturas).
    """
    med_all = df.groupby(["cargo_id", "mes"])[col_sal].transform("median")
    cnt = df.groupby(["cargo_id", "mes"])[col_sal].transform("size")
    # Ajuste suave LOO sobre la media logarítmica en celdas chicas, manteniendo robustez de mediana
    log_sal = np.log(df[col_sal].to_numpy(dtype=float))
    sum_log = df.assign(_ls=log_sal).groupby(["cargo_id", "mes"])["_ls"].transform("sum").to_numpy()
    cnt_arr = cnt.to_numpy(dtype=float)
    loo_mean_log = np.where(cnt_arr > 1, (sum_log - log_sal) / np.maximum(cnt_arr - 1.0, 1.0), log_sal)
    # Usar mediana contemporánea en estratos amplios (n >= 15) y media geométrica LOO en estratos pequeños
    ref_log = np.where(cnt_arr >= 15, np.log(med_all.to_numpy(dtype=float)), loo_mean_log)
    return log_sal - ref_log
