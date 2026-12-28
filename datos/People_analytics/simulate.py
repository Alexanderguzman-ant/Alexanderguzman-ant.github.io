#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
simulate.py - Generador de datos sinteticos de People Analytics
================================================================
Simula una organizacion de ~1.500 personas en el primer mes, 6 areas y 40 equipos durante
60 meses (5 años: dic-2021 a nov-2026). Cada flecha del DAG (confusores -> formacion/presencialidad ->
engagement -> renuncia) es una ecuacion de este archivo.

USO
    pip install numpy pandas
    python simulate.py                      # genera data/ con seed 42
    python simulate.py --seed 7             # otra realizacion del azar
    python simulate.py --verdad             # calcula el efecto verdadero

CONVENCION DE LAS FILAS (importante para evitar fugas de informacion)
    Cada fila = una persona activa en un mes. Las variables de estado
    (engagement, desempeno, salario) se miden AL INICIO del mes; los eventos
    (formacion, promocion, salida) ocurren DURANTE el mes. Asi, los
    covariables siempre son anteriores al tratamiento y al resultado.

SALIDAS (carpeta data/)
    Dim_Empleado, Dim_Equipo, Dim_Cargo, Dim_Curso, Dim_Fecha, Dim_Calendario_Mes,
    Fact_Empleado_Mes, Fact_Formacion, Param_Costos
    _oculto/  -> variables que NO existirian en la vida real (motivacion U,
                 latentes de equipo) y los parametros verdaderos.
                 Todas estas bases de datos fueron generadas por el proceso de simulación (seed = 42), y se incluyen para fines de reproducibilidad y verificación de los resultados.
                 Deberian cambiar en cada simulación, y NO deben usarse para entrenar modelos predictivos
                 ni tomarse como ejemplo para casos de la vida real.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:                                    # pip install holidays  (feriados legales de Chile)
    import holidays as _holidays
except ImportError:                     # sin la libreria solo se descuentan fines de semana
    _holidays = None

# =============================================================================
# 1. CONFIGURACION 
# =============================================================================
FECHA_INICIO = "2021-12-01"
N_MESES = 60

AREAS = {
    # cod, n_eq: equipos, dot: dotacion inicial, dias: dias presenciales base POR MES,
    # oferta: demanda externa del mercado (z), sal: salario nivel 1 (CLP),
    # pm: proporcion de mujeres
    "Tecnología":          dict(cod="TEC", n_eq=8,  dot=280, dias=2, oferta=1.0,  sal=1_300_000, pm=0.30),
    "Personas":            dict(cod="PER", n_eq=4,  dot=90,  dias=14, oferta=-0.2, sal=1_000_000, pm=0.70),
    "Finanzas":            dict(cod="FIN", n_eq=5,  dot=180, dias=4, oferta=0.3,  sal=1_100_000, pm=0.50),
    "Operaciones":         dict(cod="OPE", n_eq=10, dot=520, dias=12, oferta=-0.5, sal=800_000,   pm=0.35),
    "Comercial":           dict(cod="COM", n_eq=8,  dot=260, dias=7, oferta=0.3,  sal=950_000,   pm=0.45),
    "Atención al cliente": dict(cod="ATC", n_eq=5,  dot=170, dias=10, oferta=-0.6, sal=700_000,   pm=0.65),
}

# Meses criticos del negocio (cierres contables, lanzamientos, campanas de venta,
# cierre de anio...): dias presenciales EXTRA POR MES que se SUMAN a la base del
# equipo. No es un tope: el maximo lo fija el numero de dias habiles del mes.
DIAS_EXTRA_MESES_CRITICOS = {
    "Tecnología": {6: 8, 10: 8},
    "Personas": {1: 4, 7: 4},
    "Finanzas": {3: 8, 12: 8},
    "Operaciones": {12: 4},
    "Comercial": {11: 8},
    "Atención al cliente": {11: 4, 12: 4},
}

# Ley Karin (Ley 21.643): entra en vigencia el 1-ago-2024. Se capacita a TODA la
# dotacion activa entre agosto y septiembre de 2024 (mitad en cada mes, al azar);
# despues, solo a las nuevas incorporaciones. Antes de esa fecha el curso no existe.
LEY_KARIN_INICIO = pd.Timestamp("2024-08-01")

# Reparto estacional de las vacaciones (feriado legal: 15 dias habiles al anio).
# Indice 1..12; suma 1.0
VAC_PESOS = np.array([0, .18, .16, .04, .04, .03, .04, .10, .04, .08, .04, .05, .20])

NOMBRES_NIVEL = ["Analista Jr", "Analista", "Senior", "Jefatura"]
MULT = np.array([1.00, 1.45, 2.10, 3.20])          # multiplicador salarial por nivel
NIVEL_PROB_INI = [0.30, 0.35, 0.25, 0.10]
NIVEL_PROB_ALTA = [0.62, 0.25, 0.10, 0.03]
EDAD_MEDIA = np.array([25, 30, 35, 42])
EDAD_SD = np.array([3.0, 4.5, 5.5, 6.0])
EDAD_MIN_NIVEL = np.array([20, 22, 25, 28])

# Antiguedad inicial (meses) condicional al nivel: (shape, scale, min_m, max_m)
ANT_PARAMS_NIVEL = {
    1: (1.8, 5.0, 0, 22),     # Analista Jr: media ~9m, tope 22m
    2: (2.2, 10.5, 6, 66),    # Analista:    media ~23m, tope 5.5 años
    3: (2.5, 18.5, 18, 132),  # Senior:      media ~46m, tope 11 años
    4: (3.0, 22.0, 24, 192),  # Jefatura:    media ~66m, tope 16 años
}

# Feriados legales oficiales de Chile (dic-2021 a nov-2026) como respaldo sin libreria holidays
FERIADOS_CL_FALLBACK = {
    "2021-12-08": "La Inmaculada Concepción", "2021-12-25": "Navidad",
    "2022-01-01": "Año Nuevo", "2022-04-15": "Viernes Santo", "2022-04-16": "Sábado Santo",
    "2022-05-01": "Día Nacional del Trabajo", "2022-05-21": "Día de las Glorias Navales",
    "2022-06-21": "Día Nacional de los Pueblos Indígenas", "2022-06-27": "San Pedro y San Pablo",
    "2022-07-16": "Virgen del Carmen", "2022-08-15": "Asunción de la Virgen",
    "2022-09-16": "Fiestas Patrias", "2022-09-18": "Día de la Independencia",
    "2022-09-19": "Día de las Glorias del Ejército", "2022-10-10": "Día del Encuentro de dos Mundos",
    "2022-10-31": "Día Nacional de las Iglesias Evangélicas y Protestantes",
    "2022-11-01": "Día de Todos los Santos", "2022-12-08": "La Inmaculada Concepción",
    "2022-12-25": "Navidad",
    "2023-01-01": "Año Nuevo", "2023-01-02": "Feriado Año Nuevo",
    "2023-04-07": "Viernes Santo", "2023-04-08": "Sábado Santo",
    "2023-05-01": "Día Nacional del Trabajo", "2023-05-21": "Día de las Glorias Navales",
    "2023-06-21": "Día Nacional de los Pueblos Indígenas", "2023-06-26": "San Pedro y San Pablo",
    "2023-07-16": "Virgen del Carmen", "2023-08-15": "Asunción de la Virgen",
    "2023-09-18": "Día de la Independencia", "2023-09-19": "Día de las Glorias del Ejército",
    "2023-10-09": "Día del Encuentro de dos Mundos",
    "2023-10-27": "Día Nacional de las Iglesias Evangélicas y Protestantes",
    "2023-11-01": "Día de Todos los Santos", "2023-12-08": "La Inmaculada Concepción",
    "2023-12-25": "Navidad",
    "2024-01-01": "Año Nuevo", "2024-03-29": "Viernes Santo", "2024-03-30": "Sábado Santo",
    "2024-05-01": "Día Nacional del Trabajo", "2024-05-21": "Día de las Glorias Navales",
    "2024-06-20": "Día Nacional de los Pueblos Indígenas", "2024-06-29": "San Pedro y San Pablo",
    "2024-07-16": "Virgen del Carmen", "2024-08-15": "Asunción de la Virgen",
    "2024-09-18": "Día de la Independencia", "2024-09-19": "Día de las Glorias del Ejército",
    "2024-09-20": "Fiestas Patrias", "2024-10-12": "Día del Encuentro de dos Mundos",
    "2024-10-31": "Día Nacional de las Iglesias Evangélicas y Protestantes",
    "2024-11-01": "Día de Todos los Santos", "2024-12-08": "La Inmaculada Concepción",
    "2024-12-25": "Navidad",
    "2025-01-01": "Año Nuevo", "2025-04-18": "Viernes Santo", "2025-04-19": "Sábado Santo",
    "2025-05-01": "Día Nacional del Trabajo", "2025-05-21": "Día de las Glorias Navales",
    "2025-06-20": "Día Nacional de los Pueblos Indígenas", "2025-06-29": "San Pedro y San Pablo",
    "2025-07-16": "Virgen del Carmen", "2025-08-15": "Asunción de la Virgen",
    "2025-09-18": "Día de la Independencia", "2025-09-19": "Día de las Glorias del Ejército",
    "2025-10-12": "Día del Encuentro de dos Mundos",
    "2025-10-31": "Día Nacional de las Iglesias Evangélicas y Protestantes",
    "2025-11-01": "Día de Todos los Santos", "2025-12-08": "La Inmaculada Concepción",
    "2025-12-25": "Navidad",
    "2026-01-01": "Año Nuevo", "2026-04-03": "Viernes Santo", "2026-04-04": "Sábado Santo",
    "2026-05-01": "Día Nacional del Trabajo", "2026-05-21": "Día de las Glorias Navales",
    "2026-06-21": "Día Nacional de los Pueblos Indígenas", "2026-06-29": "San Pedro y San Pablo",
    "2026-07-16": "Virgen del Carmen", "2026-08-15": "Asunción de la Virgen",
    "2026-09-18": "Día de la Independencia", "2026-09-19": "Día de las Glorias del Ejército",
    "2026-10-12": "Día del Encuentro de dos Mundos",
    "2026-10-31": "Día Nacional de las Iglesias Evangélicas y Protestantes",
    "2026-11-01": "Día de Todos los Santos",
}

SEASON = np.zeros(13)                               # estacionalidad centrada a media 0 (logit)
SEASON[1], SEASON[3], SEASON[12] = 0.15, 0.25, -0.20
SEASON[1:] -= SEASON[1:].mean()

# (id, nombre, categoria, modalidad, horas_base, costo_base_clp, peso)
CURSOS_ELECTIVOS = [
    ("EL01", "Liderazgo para nuevas jefaturas", "Liderazgo", "Presencial", 32, 650_000, 1.0),
    ("EL02", "Gestión de proyectos ágiles", "Gestión", "Mixta", 24, 420_000, 2.0),
    ("EL03", "Excel y análisis de datos", "Datos y analítica", "Online", 20, 180_000, 3.0),
    ("EL04", "Power BI intermedio", "Datos y analítica", "Online", 24, 240_000, 2.0),
    ("EL05", "Python para análisis", "Datos y analítica", "Online", 40, 380_000, 2.0),
    ("EL06", "Comunicación efectiva", "Habilidades blandas", "Presencial", 16, 300_000, 2.0),
    ("EL07", "Negociación", "Habilidades blandas", "Presencial", 16, 420_000, 1.0),
    ("EL08", "Inglés de negocios", "Idiomas", "Online", 48, 520_000, 2.0),
    ("EL09", "Ciberseguridad avanzada", "Técnica", "Mixta", 30, 700_000, 1.0),
    ("EL10", "Servicio al cliente avanzado", "Habilidades blandas", "Mixta", 16, 220_000, 2.0),
    ("EL11", "Finanzas para no financieros", "Técnica", "Online", 20, 260_000, 1.0),
    ("EL12", "Certificación PMP", "Gestión", "Presencial", 35, 950_000, 0.5),
]
CURSOS_OBLIGATORIOS = [
    ("OBL01", "Seguridad de la información", "Cumplimiento", "Online", 4, 12_000),
    ("OBL02", "Ley Karin: Prevenir la violencia en el trabajo", "Cumplimiento", "Online", 8, 30_000),
]

# --- Parametros del proceso generador (los "efectos verdaderos") -------------
P = dict(
    # Calibracion global (tasas anuales objetivo)
    renuncia_anual=0.12, despido_anual=0.022, formacion_anual=0.26,
    promocion_anual_n1=0.34, promocion_anual_n2=0.10, promocion_anual_n3=0.045,
    crec_mensual=0.0025, p_cubrir_vacante=0.60, inflacion_salarial=0.045,
    # Riesgo mensual de renuncia (escala logit)
    b_novato=0.60, tau_novato=12.0,        # mayor riesgo el primer año
    b_oferta=0.35,                         # demanda externa del area
    b_U=0.50,                              # motivacion/ambicion (CONFUSOR OCULTO)
    b_eng=-0.45,                           # engagement previo
    b_apoyo=-0.30,                         # apoyo de la jefatura (confusor de equipo)
    b_comp=-0.40,                          # salario relativo a la banda
    b_edad=-0.015, b_promo=0.25,           # edad y tiempo sin promocion
    b_pres=0.05, b_pres_traslado=0.10,     # presencialidad, por dia/semana equivalente (heterogeneo por traslado)
    # EFECTO VERDADERO de la formacion electiva sobre el riesgo de renuncia
    b_form=-0.20, f_form_junior=1.4, f_form_senior=0.8, decay_form=0.92,
    # Seleccion hacia la formacion (genera confusion)
    s_U=0.8, s_perf=0.5, s_eng=0.3, s_apoyo=0.5, s_nivel=0.2, p_completar=0.90,
    # Dinamica de engagement y desempeno
    rho_eng=0.88, eng_por_curso=0.15, eng_pres_traslado=-0.03,
    rho_perf=0.93, perf_por_curso=0.20,
    # Despido y promocion
    b_des_perf=-0.7, p_perf=0.6,
)


# =============================================================================
# 2. FUNCIONES AUXILIARES
# =============================================================================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def mensual(p_anual):
    """Tasa anual -> probabilidad mensual equivalente."""
    return 1.0 - (1.0 - p_anual) ** (1.0 / 12.0)


def calibrar(lin, objetivo):
    """Busca el intercepto b0 tal que mean(sigmoid(b0 + lin)) == objetivo."""
    lo, hi = -30.0, 30.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if sigmoid(mid + lin).mean() < objetivo:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def construir_equipos(r):
    filas, k = [], 0
    for i, (area, a) in enumerate(AREAS.items()):
        tam = r.multinomial(a["dot"], r.dirichlet(np.full(a["n_eq"], 8.0)))
        exig = r.normal(size=a["n_eq"])                    # cuan exigente es la jefatura
        # Jefaturas mas exigentes tienden a dar menos apoyo (confusor de equipo)
        apoyo = -0.5 * exig + np.sqrt(0.75) * r.normal(size=a["n_eq"])
        efec = r.normal(0, 0.2, a["n_eq"])                 # efecto no observado del equipo
        sd_eq = 1.0 + 0.2 * a["dias"]                      # dispersion de la politica entre equipos (dias/mes)
        for j in range(a["n_eq"]):
            k += 1
            filas.append(dict(
                equipo_id=f"T{k:02d}", area=area, area_i=i, area_cod=a["cod"],
                jefatura_id=f"J{k:02d}", tam0=int(tam[j]), exigencia=exig[j],
                apoyo=apoyo[j], efecto_eq=efec[j],
                dias_base=int(np.clip(np.rint(a["dias"] + sd_eq * exig[j]), 0, 20)),
            ))
    return pd.DataFrame(filas)


def construir_cargos():
    filas = []
    for area, a in AREAS.items():
        for n, (nom, mult) in enumerate(zip(NOMBRES_NIVEL, MULT), start=1):
            filas.append(dict(
                cargo_id=f"{a['cod']}-N{n}", area=area, nivel=n,
                nombre_cargo=f"{nom} - {area}",
                banda_media_clp=int(round(a["sal"] * mult, -3)),
            ))
    return pd.DataFrame(filas)


def construir_cursos():
    filas = [dict(curso_id=c[0], nombre=c[1], categoria=c[2], modalidad=c[3],
                  horas_base=c[4], costo_base_clp=c[5], tipo="Electivo")
             for c in CURSOS_ELECTIVOS]
    filas += [dict(curso_id=c[0], nombre=c[1], categoria=c[2], modalidad=c[3],
                   horas_base=c[4], costo_base_clp=c[5], tipo="Obligatorio")
              for c in CURSOS_OBLIGATORIOS]
    return pd.DataFrame(filas)


def obtener_feriados(fechas):
    """Feriados legales de Chile dentro del periodo simulado: {Timestamp: nombre}."""
    ini = fechas[0]
    fin = fechas[-1] + pd.offsets.MonthEnd(0)
    if _holidays is None:
        return {pd.Timestamp(d): n for d, n in FERIADOS_CL_FALLBACK.items()
                if ini <= pd.Timestamp(d) <= fin}
    h = _holidays.country_holidays("CL", years=range(ini.year, fin.year + 1), language="es")
    return {pd.Timestamp(d): n for d, n in h.items() if ini <= pd.Timestamp(d) <= fin}


def construir_fechas(fechas, feriados):
    """Dim_Fecha: calendario diario con feriados y marca de dia habil (lun-vie sin feriado)."""
    meses = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
             "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
    dias = pd.date_range(fechas[0], fechas[-1] + pd.offsets.MonthEnd(0), freq="D")
    df = pd.DataFrame({"fecha": dias})
    df["anio"] = df.fecha.dt.year
    df["mes"] = df.fecha.dt.month
    df["nombre_mes"] = df.mes.map(lambda m: meses[m - 1])
    df["trimestre"] = df.fecha.dt.quarter
    df["anio_mes"] = df.fecha.dt.strftime("%Y-%m")
    df["inicio_mes"] = df.fecha.values.astype("datetime64[M]")
    df["es_fin_de_semana"] = (df.fecha.dt.dayofweek >= 5).astype(int)
    df["es_feriado"] = df.fecha.isin(list(feriados)).astype(int)
    df["nombre_feriado"] = df.fecha.map(feriados).fillna("")
    df["es_habil"] = ((df.es_fin_de_semana == 0) & (df.es_feriado == 0)).astype(int)
    return df


def construir_calendario_mes(dim_fecha):
    """Dim_Calendario_Mes: cuantos dias habiles tiene cada mes (base de las ausencias)."""
    g = dim_fecha.groupby(["anio_mes", "inicio_mes"], as_index=False).agg(
        dias_calendario=("fecha", "size"),
        dias_fin_de_semana=("es_fin_de_semana", "sum"),
        dias_habiles=("es_habil", "sum"))
    g["feriados_en_dia_de_semana"] = (g.dias_calendario - g.dias_fin_de_semana - g.dias_habiles)
    return g


def nuevos_empleados(r, eq_idx, equipos, hire, fecha, idx_sal):
    """Crea el estado inicial de n personas (poblacion inicial o altas)."""
    n = len(eq_idx)
    area_i = equipos["area_i"].to_numpy()[eq_idx]
    apoyo = equipos["apoyo"].to_numpy()[eq_idx]
    pm = np.array([a["pm"] for a in AREAS.values()])[area_i]
    sal0 = np.array([a["sal"] for a in AREAS.values()], float)[area_i]

    nivel = r.choice([1, 2, 3, 4], size=n, p=NIVEL_PROB_ALTA if hire else NIVEL_PROB_INI)
    edad_min = EDAD_MIN_NIVEL[nivel - 1]
    edad = np.clip(r.normal(EDAD_MEDIA[nivel - 1], EDAD_SD[nivel - 1]), edad_min, 64)
    u = r.random(n)
    genero = np.where(u < 0.98 * pm, "F", np.where(u < 0.98, "M", "Otro")).astype(object)
    z = r.normal(size=n)
    traslado = np.clip(np.round(40 * np.exp(0.5 * z)), 5, 180)      # minutos
    U = r.normal(size=n)                                             # motivacion (OCULTA)

    banda = sal0 * MULT[nivel - 1] * idx_sal
    if hire:
        salario = banda * np.exp(r.normal(-0.03, 0.10, n))
    else:
        salario = banda * np.exp(r.normal(0.0, 0.12, n))
    salario = np.round(salario, -3)

    eng = 0.3 * U + 0.3 * apoyo + r.normal(0.2 if hire else 0.0, 0.6, n)
    perf = 0.4 * U + r.normal(0.0, 0.5, n)

    f0 = fecha.to_datetime64().astype("datetime64[D]")
    if hire:
        ant = np.zeros(n, dtype=int)
        f_ing = f0 + r.integers(0, 28, n).astype("timedelta64[D]")
        mp = np.zeros(n, dtype=int)
        ma = np.zeros(n, dtype=int)
    else:
        # Antiguedad inicial condicional al nivel + tope legal edad_ingreso >= 19 años
        ant = np.zeros(n, dtype=int)
        for nv, (shp, scl, lo_m, hi_m) in ANT_PARAMS_NIVEL.items():
            mask_nv = (nivel == nv)
            k_nv = int(mask_nv.sum())
            if k_nv:
                ant[mask_nv] = np.clip(np.round(r.gamma(shp, scl, k_nv)), lo_m, hi_m).astype(int)
        max_ant_edad = np.maximum(0, np.floor((edad - 19.0) * 12).astype(int))
        ant = np.minimum(ant, max_ant_edad)
        f_ing = f0 - np.round(ant * 30.4375).astype(int).astype("timedelta64[D]")
        mp = np.floor(r.random(n) * np.minimum(ant, 36)).astype(int)
        ma = np.minimum(ant, (fecha.month - 4) % 12)
    f_nac = f0 - np.floor(edad * 365.25 + r.integers(0, 180, n)).astype(int).astype("timedelta64[D]")

    return dict(
        eq=eq_idx.astype(int), area_i=area_i, nivel=nivel, f_nac=f_nac,
        genero=genero, traslado_min=traslado, traslado_z=z, U=U,
        salario=salario, eng=eng, perf=perf, cap=np.zeros(n), ant=ant,
        mp=mp, ma=ma, activo=np.ones(n, dtype=bool), f_ing=f_ing,
        f_sal=np.full(n, np.datetime64("NaT", "D"), dtype="datetime64[D]"),
        tipo_sal=np.full(n, "", dtype=object),
        karin=np.zeros(n, dtype=bool),          # ya tomo el curso Ley Karin
    )


# =============================================================================
# 3. SIMULACION
# =============================================================================
def simular(seed=42, formacion=True, incluir_latentes=False):
    """
    formacion=False apaga la formacion electiva: sirve para calcular el
    efecto verdadero (mundo contrafactual) comparando ambas corridas.
    incluir_latentes=True adjunta `_dgp_ctx` en memoria para evaluar el ATE
    contrafactual exacto a 12 meses sobre la cohorte elegible sin ruido de medicion.
    """
    # Flujos de azar independientes: asi apagar la formacion no altera
    # los numeros aleatorios de las demas partes (comparacion mas limpia).
    ss = np.random.SeedSequence(seed)
    # (spawn(5) no altera los 4 primeros flujos: el resto de la simulacion no cambia)
    r_est, r_din, r_form, r_ev, r_kar = [np.random.default_rng(s) for s in ss.spawn(5)]

    equipos = construir_equipos(r_est)
    n_eq = len(equipos)
    cargos, cursos = construir_cargos(), construir_cursos()
    fechas = pd.date_range(FECHA_INICIO, periods=N_MESES, freq="MS")

    feriados = obtener_feriados(fechas)
    fer_np = np.array([k.to_datetime64() for k in feriados], dtype="datetime64[D]")

    nombres_area = list(AREAS)
    COD = np.array([AREAS[a]["cod"] for a in nombres_area])
    sal_base = np.array([AREAS[a]["sal"] for a in nombres_area], float)
    oferta = np.array([AREAS[a]["oferta"] for a in nombres_area], float)
    dias_extra = np.zeros((len(nombres_area), 13))   # [area, mes] -> dias extra
    for i, a in enumerate(nombres_area):
        for mes, d in DIAS_EXTRA_MESES_CRITICOS.get(a, {}).items():
            dias_extra[i, mes] = d

    EL_id = np.array([c[0] for c in CURSOS_ELECTIVOS])
    EL_horas = np.array([c[4] for c in CURSOS_ELECTIVOS], float)
    EL_costo = np.array([c[5] for c in CURSOS_ELECTIVOS], float)
    EL_peso = np.array([c[6] for c in CURSOS_ELECTIVOS], float)
    EL_peso = EL_peso / EL_peso.sum()

    eq_ini = np.repeat(np.arange(n_eq), equipos["tam0"].to_numpy())
    S = nuevos_empleados(r_est, eq_ini, equipos, False, fechas[0], 1.0)
    S["emp_num"] = np.arange(1, len(eq_ini) + 1)

    eq_id = equipos["equipo_id"].to_numpy()
    filas, form_rows, lat_rows, b0 = [], [], [], {}
    dd_eq_t = np.zeros((n_eq, len(fechas)), dtype=float)

    for t, fecha in enumerate(fechas):
        m = fecha.month
        idx_sal = (1 + P["inflacion_salarial"]) ** (t / 12)
        f0 = fecha.to_datetime64().astype("datetime64[D]")

        # ---- (a) Altas: se cubren vacantes con retraso ----------------------
        if t > 0:
            act_eq = np.bincount(S["eq"][S["activo"]], minlength=n_eq)
            meta = np.round(equipos["tam0"].to_numpy() * (1 + P["crec_mensual"]) ** t).astype(int)
            vac = np.clip(meta - act_eq, 0, None)
            n_alta = r_est.binomial(vac, P["p_cubrir_vacante"])
            if n_alta.sum() > 0:
                N = nuevos_empleados(r_est, np.repeat(np.arange(n_eq), n_alta),
                                     equipos, True, fecha, idx_sal)
                N["emp_num"] = S["emp_num"].max() + 1 + np.arange(int(n_alta.sum()))
                S = {k: np.concatenate([S[k], N[k]]) for k in S}

        # ---- (b) Estado al inicio del mes de las personas activas -----------
        ia = np.flatnonzero(S["activo"])
        n_a = len(ia)
        emp_id_ia = np.char.add("E", np.char.zfill(S["emp_num"][ia].astype(str), 5))
        eq, area_i, nivel = S["eq"][ia], S["area_i"][ia], S["nivel"][ia]
        U, eng, perf, cap = S["U"][ia], S["eng"][ia], S["perf"][ia], S["cap"][ia]
        ant, mp, ma = S["ant"][ia], S["mp"][ia], S["ma"][ia]
        salario, tz = S["salario"][ia], S["traslado_z"][ia]
        edad = (f0 - S["f_nac"][ia]).astype(int) / 365.25

        apoyo = equipos["apoyo"].to_numpy()[eq]
        efeq = equipos["efecto_eq"].to_numpy()[eq]
        # Calendario laboral del mes: habiles = lunes a viernes sin feriados legales
        f_next = (fecha + pd.offsets.MonthBegin(1)).to_datetime64().astype("datetime64[D]")
        habiles = int(np.busday_count(f0, f_next, holidays=fer_np))
        # Politica presencial del equipo (dias POR MES), con dias extra en meses criticos
        extra_eq = dias_extra[equipos["area_i"].to_numpy(), m]
        pol_eq = np.clip(equipos["dias_base"].to_numpy() + extra_eq, 0, habiles)
        pol, critico = pol_eq[eq], (extra_eq > 0)[eq]
        # Exposicion causal en "dias por semana equivalentes" (la escala de los coeficientes).
        # Se usa la POLITICA del equipo y no los dias efectivos, porque estos ultimos
        # dependen de ausencias, que a su vez dependen del engagement (contaminacion).
        dd_eq_t[:, t] = 5.0 * pol_eq / habiles - 3.0
        dd = dd_eq_t[eq, t]

        if incluir_latentes:
            lat_rows.append(pd.DataFrame(dict(
                emp_id=emp_id_ia,
                mes=fecha, t=t, eq=eq, area_i=area_i, nivel_lat=nivel,
                U_lat=U, eng_lat=eng, perf_lat=perf, cap_lat=cap,
                ant_lat=ant, mp_lat=mp, sal_lat=salario, tz_lat=tz,
                f_nac_lat=S["f_nac"][ia],
            )))

        banda = sal_base[area_i] * MULT[nivel - 1] * idx_sal
        comp_z = np.log(salario / banda) / 0.12

        # ---- (c) Riesgo de renuncia (ecuacion central del DAG) --------------
        b_form_i = P["b_form"] * np.where(nivel <= 2, P["f_form_junior"], P["f_form_senior"])
        lin_ren = (
            P["b_novato"] * np.exp(-ant / P["tau_novato"])
            + P["b_oferta"] * oferta[area_i]
            + P["b_U"] * U
            + P["b_eng"] * eng
            + P["b_apoyo"] * apoyo + efeq
            + P["b_comp"] * comp_z
            + P["b_edad"] * (edad - 35)
            + P["b_promo"] * np.clip(mp / 36, 0, 2)
            + b_form_i * cap                                   # <- efecto causal de la formacion
            + P["b_pres"] * dd + P["b_pres_traslado"] * dd * tz  # <- efecto de la presencialidad
        )
        lin_des = P["b_des_perf"] * perf
        if t == 0:                                            # calibracion unica en t=0
            b0["ren"] = calibrar(lin_ren, mensual(P["renuncia_anual"]))
            b0["des"] = calibrar(lin_des, mensual(P["despido_anual"]))
        renuncia = r_ev.random(n_a) < sigmoid(b0["ren"] + lin_ren + SEASON[m])
        despido = (~renuncia) & (r_ev.random(n_a) < sigmoid(b0["des"] + lin_des))
        sale = renuncia | despido

        # ---- (d) Formacion electiva: seleccion NO aleatoria -----------------
        inicia = np.zeros(n_a, dtype=bool)
        completa = np.zeros(n_a, dtype=bool)
        horas_elec = np.zeros(n_a)
        if formacion:
            elig = ant >= 3
            lin_f = (P["s_U"] * U + P["s_perf"] * perf + P["s_eng"] * eng
                     + P["s_apoyo"] * apoyo + P["s_nivel"] * (nivel - 2.5))
            if t == 0:
                b0["for"] = calibrar(lin_f[elig & (~sale)], mensual(P["formacion_anual"]))
            inicia = elig & (~sale) & (r_form.random(n_a) < sigmoid(b0["for"] + lin_f))
            completa = inicia & (r_form.random(n_a) < P["p_completar"])
            k = int(inicia.sum())
            if k:
                cj = r_form.choice(len(EL_id), size=k, p=EL_peso)
                horas = np.clip(np.round(r_form.normal(EL_horas[cj], 4)), 8, 60)
                costo = np.round(EL_costo[cj] * idx_sal * np.exp(r_form.normal(0, 0.10, k)), -3)
                comp_k = completa[inicia]
                horas_elec[inicia] = np.where(comp_k, horas, np.round(0.4 * horas))
                form_rows.append(pd.DataFrame(dict(
                    emp_id=emp_id_ia[inicia],
                    curso_id=EL_id[cj],
                    fecha_inicio=f0 + r_form.integers(0, 20, k).astype("timedelta64[D]"),
                    horas=horas, costo_directo=costo.astype(int),
                    completo=comp_k.astype(int), tipo="Electivo")))

        # ---- (e) Formacion obligatoria (no es tratamiento): OBL01 a todos,
        #          OBL02 (Ley Karin): toda la dotacion ago-sep 2024, luego altas ---
        horas_obl = np.zeros(n_a)
        if m in (3, 9):
            horas_obl += 4
            form_rows.append(pd.DataFrame(dict(
                emp_id=emp_id_ia,
                curso_id="OBL01", fecha_inicio=f0 + np.timedelta64(14, "D"),
                horas=4.0, costo_directo=12_000, completo=1, tipo="Obligatorio")))
        pendiente = ~S["karin"][ia]
        mes2 = LEY_KARIN_INICIO + pd.offsets.MonthBegin(1)
        if fecha < LEY_KARIN_INICIO:
            toma = np.zeros(n_a, dtype=bool)                          # la ley aun no rige
        elif fecha == LEY_KARIN_INICIO:
            toma = pendiente & (r_kar.random(n_a) < 0.5)              # mitad en agosto
        elif fecha == mes2:
            toma = pendiente                                          # el resto en septiembre
        else:
            toma = pendiente & (ant == 0)                             # solo nuevas incorporaciones
        if toma.any():
            horas_obl[toma] += 8
            S["karin"][ia[toma]] = True
            form_rows.append(pd.DataFrame(dict(
                emp_id=emp_id_ia[toma],
                curso_id="OBL02",
                fecha_inicio=np.where(ant[toma] == 0, S["f_ing"][ia[toma]], f0 + np.timedelta64(14, "D")),
                horas=8.0, costo_directo=30_000, completo=1, tipo="Obligatorio")))

        # ---- (f) Promociones (progresion realista por nivel de carrera) -----
        lin_p = P["p_perf"] * perf + 0.2 * U
        prom = np.zeros(n_a, dtype=bool)
        tasas_pro = {1: P["promocion_anual_n1"], 2: P["promocion_anual_n2"], 3: P["promocion_anual_n3"]}
        for nv, tasa_nv in tasas_pro.items():
            elig_nv = (nivel == nv) & (ant >= 12) & (mp >= 12)
            # Empuje adicional por permanencia en nivel Junior (evita estancamiento > 4-5 años)
            emp_nv = 1.15 * np.clip((ant - 20) / 12.0, 0.0, 3.0) if nv == 1 else 0.0
            lin_nv = lin_p + emp_nv
            if t == 0:
                b0[f"pro_{nv}"] = calibrar(lin_nv[elig_nv], mensual(tasa_nv))
            prom |= elig_nv & (r_ev.random(n_a) < sigmoid(b0[f"pro_{nv}"] + lin_nv)) & ~sale
        # Regla de techo de carrera Junior: al cumplir 54 meses activo en Nivel 1 se promueve a Nivel 2
        prom |= (nivel == 1) & (ant >= 54) & ~sale

        # ---- (g) Registro de la fila (estado al inicio + eventos del mes) ---
        desemp = np.clip(3.0 + 0.8 * perf + r_din.normal(0, 0.2, n_a), 1, 5)
        eng_obs = np.clip(65 + 12 * eng + r_din.normal(0, 3, n_a), 0, 100)
        # Dias habiles del mes = presenciales + teletrabajo + licencia + vacaciones + permiso
        lic = np.where(r_din.random(n_a) < sigmoid(-2.2 - 0.25 * eng),
                       np.minimum(r_din.geometric(0.2, n_a), 30), 0)   # ~6 dias/anio en promedio
        vac = 5 * r_din.poisson(15 * VAC_PESOS[m] / 5 * np.where(ant < 6, 0.3, 1.0))
        perm = r_din.poisson(0.25, n_a)                                 # dias libres / permisos
        lic = np.minimum(lic, habiles)
        vac = np.minimum(vac, habiles - lic)
        perm = np.minimum(perm, habiles - lic - vac)
        trabajables = habiles - lic - vac - perm
        pres = np.rint(pol * trabajables / habiles).astype(int)        # la ausencia resta presencial
        tele = trabajables - pres
        filas.append(pd.DataFrame(dict(
            emp_id=emp_id_ia,
            mes=fecha, equipo_id=eq_id[eq],
            cargo_id=np.char.add(np.char.add(COD[area_i], "-N"), nivel.astype(str)),
            antiguedad_meses=ant, salario_mensual=salario.astype(int),
            desempeno=np.round(desemp, 2), engagement=np.round(eng_obs, 1),
            dias_habiles_mes=habiles, dias_politica_presencial=pol.astype(int),
            dias_presenciales=pres, dias_teletrabajo=tele,
            dias_licencia=lic, dias_vacaciones=vac, dias_permiso=perm,
            ausentismo_dias=lic + perm,
            mes_critico=critico.astype(int),
            horas_formacion_obl=horas_obl, horas_formacion_elec=horas_elec,
            inicio_formacion_elec=inicia.astype(int), promocion_mes=prom.astype(int),
            meses_desde_ult_promocion=mp, meses_desde_ult_aumento=ma,
            renuncia_mes=renuncia.astype(int), despido_mes=despido.astype(int),
            salida_mes=sale.astype(int))))

        # ---- (h) Transicion de estado hacia el mes siguiente ----------------
        fin_mes = (fecha + pd.offsets.MonthEnd(0)).to_datetime64().astype("datetime64[D]")
        S["activo"][ia[sale]] = False
        S["f_sal"][ia[sale]] = fin_mes
        S["tipo_sal"][ia[renuncia]] = "renuncia"
        S["tipo_sal"][ia[despido]] = "despido"

        S["cap"][ia] = P["decay_form"] * cap + completa
        S["eng"][ia] = (P["rho_eng"] * eng
                        + (1 - P["rho_eng"]) * (0.3 * U + 0.3 * apoyo)
                        + P["eng_por_curso"] * completa
                        + P["eng_pres_traslado"] * dd * tz
                        + r_din.normal(0, 0.30, n_a))
        S["perf"][ia] = (P["rho_perf"] * perf
                         + (1 - P["rho_perf"]) * (0.4 * U + 0.25 * eng)
                         + P["perf_por_curso"] * completa
                         + r_din.normal(0, 0.15, n_a))
        S["ant"][ia] += 1
        S["mp"][ia] += 1
        S["ma"][ia] += 1
        if m == 4:                                            # reajuste anual en abril
            alza = 1 + r_din.normal(P["inflacion_salarial"], 0.015, n_a) + 0.01 * perf
            S["salario"][ia] = np.round(salario * alza, -3)
            S["ma"][ia] = 0
        if prom.any():
            ip = ia[prom]
            S["nivel"][ip] += 1
            # Alinear salario al piso/cuartil inferior de la nueva banda (evita penalizacion artificial comp_z -2.2 DE)
            nueva_banda = sal_base[S["area_i"][ip]] * MULT[S["nivel"][ip] - 1] * idx_sal
            alza_prom = S["salario"][ip] * (1 + r_ev.uniform(0.10, 0.18, len(ip)))
            piso_banda = nueva_banda * r_ev.uniform(0.88, 0.96, len(ip))
            S["salario"][ip] = np.round(np.maximum(alza_prom, piso_banda), -3)
            S["mp"][ip] = 0

    # ---- Tablas finales ------------------------------------------------------
    fact = pd.concat(filas, ignore_index=True)
    form = (pd.concat(form_rows, ignore_index=True) if form_rows else
            pd.DataFrame(columns=["emp_id", "curso_id", "fecha_inicio", "horas",
                                  "costo_directo", "completo", "tipo"]))
    emp_id = np.char.add("E", np.char.zfill(S["emp_num"].astype(str), 5))
    dim_emp = pd.DataFrame(dict(
        emp_id=emp_id, genero=S["genero"], fecha_nacimiento=S["f_nac"],
        fecha_ingreso=S["f_ing"], fecha_salida=S["f_sal"],
        tipo_salida=S["tipo_sal"], equipo_id=eq_id[S["eq"]],
        traslado_min=S["traslado_min"].astype(int)))
    dim_eq = equipos[["equipo_id", "area", "jefatura_id"]].copy()
    dim_eq["politica_presencial_base_mes"] = equipos["dias_base"]
    param = pd.DataFrame(dict(
        parametro=["multiplo_costo_reemplazo", "horas_laborales_mes", "moneda"],
        valor=[0.75, 176, "CLP"],
        descripcion=["Costo de reemplazo como múltiplo del salario anual (supuesto editable)",
                     "Horas laborales por mes para valorizar el tiempo de formación",
                     "Moneda de todos los montos"]))
    oculto_emp = pd.DataFrame(dict(emp_id=emp_id, motivacion_U=S["U"]))
    oculto_eq = equipos[["equipo_id", "exigencia", "apoyo", "efecto_eq"]].rename(
        columns={"apoyo": "apoyo_jefatura", "efecto_eq": "efecto_equipo_renuncia"})

    dim_fecha = construir_fechas(fechas, feriados)
    out = dict(Fact_Empleado_Mes=fact, Fact_Formacion=form, Dim_Empleado=dim_emp,
               Dim_Equipo=dim_eq, Dim_Cargo=cargos, Dim_Curso=cursos,
               Dim_Fecha=dim_fecha, Dim_Calendario_Mes=construir_calendario_mes(dim_fecha),
               Param_Costos=param,
               oculto_empleados=oculto_emp, oculto_equipos=oculto_eq)
    if incluir_latentes:
        out["_dgp_ctx"] = dict(
            latentes=pd.concat(lat_rows, ignore_index=True),
            b0=b0.copy(),
            equipos=equipos.copy(),
            fechas=fechas,
            dd_eq_t=dd_eq_t,
            sal_base=sal_base,
            oferta=oferta,
        )
    return out


def evolucionar_contrafactual_12m(dgp_ctx, coh_keys, seed_crn=12345):
    """
    Calcula el ITE verdadero exacto a 12 meses (en pp) para cada fila (emp_id, mes) de `coh_keys`:
    do(T_t = 1) vs do(T_t = 0), partiendo del estado latente verdadero al inicio del mes t
    (condicional a supervivencia en t, salida_mes == 0) y evolucionando fielmente el DGP
    durante h = 1..12 con numeros aleatorios comunes (CRN), incluyendo:
      - reversion a la media rho_eng y rho_perf + choques gaussianos,
      - regimen natural de electivas futuras T_{t+1..t+11} con b0['for'] calibrado en t=0,
      - riesgo competitivo de despido con b0['des'],
      - promociones por nivel (incluido empuje y techo de 54m en Nivel 1) y ajuste salarial,
      - reajuste salarial anual de abril y calendario exacto de dias habiles/mes_critico.
    """
    lat = coh_keys[["emp_id", "mes"]].merge(dgp_ctx["latentes"], on=["emp_id", "mes"], how="left")
    rng = np.random.default_rng(seed_crn)
    N = len(lat)

    b0 = dgp_ctx["b0"]
    equipos = dgp_ctx["equipos"]
    fechas = dgp_ctx["fechas"]
    dd_eq_t = dgp_ctx["dd_eq_t"]
    sal_base = dgp_ctx["sal_base"]
    oferta = dgp_ctx["oferta"]

    m_arr = fechas.month.to_numpy()
    f0_arr = fechas.to_numpy().astype("datetime64[D]")
    idx_sal_arr = (1.0 + P["inflacion_salarial"]) ** (np.arange(len(fechas)) / 12.0)

    t0 = lat["t"].to_numpy(dtype=int)
    eq = lat["eq"].to_numpy(dtype=int)
    area_i = lat["area_i"].to_numpy(dtype=int)
    nivel0 = lat["nivel_lat"].to_numpy(dtype=int)
    U = lat["U_lat"].to_numpy(dtype=float)
    eng0 = lat["eng_lat"].to_numpy(dtype=float)
    perf0 = lat["perf_lat"].to_numpy(dtype=float)
    cap0 = lat["cap_lat"].to_numpy(dtype=float)
    ant0 = lat["ant_lat"].to_numpy(dtype=int)
    mp0 = lat["mp_lat"].to_numpy(dtype=int)
    sal0 = lat["sal_lat"].to_numpy(dtype=float)
    tz = lat["tz_lat"].to_numpy(dtype=float)
    f_nac = lat["f_nac_lat"].to_numpy().astype("datetime64[D]")

    apoyo = equipos["apoyo"].to_numpy(dtype=float)[eq]
    efeq = equipos["efecto_eq"].to_numpy(dtype=float)[eq]

    def _avanzar_estado(niv, sal, eng, perf, cap, ant_cur, mp, tau_idx, comp_bool,
                        u_pro, u_alza, u_piso, eps_eng, eps_perf, eps_sal):
        m_cur = m_arr[tau_idx]
        idx_s = idx_sal_arr[tau_idx]
        dd_cur = dd_eq_t[eq, tau_idx]

        # (f) Promociones durante el mes tau_idx (sobre estado al inicio del mes)
        lin_p = P["p_perf"] * perf + 0.2 * U
        prom = np.zeros(N, dtype=bool)
        for nv in (1, 2, 3):
            elig_nv = (niv == nv) & (ant_cur >= 12) & (mp >= 12)
            emp_nv = 1.15 * np.clip((ant_cur - 20) / 12.0, 0.0, 3.0) if nv == 1 else 0.0
            prom |= elig_nv & (u_pro < sigmoid(b0[f"pro_{nv}"] + lin_p + emp_nv))
        prom |= (niv == 1) & (ant_cur >= 54)

        # (h) Transicion al inicio de tau_idx + 1
        comp_f = comp_bool.astype(float)
        cap_n = P["decay_form"] * cap + comp_f
        eng_n = (P["rho_eng"] * eng
                 + (1.0 - P["rho_eng"]) * (0.3 * U + 0.3 * apoyo)
                 + P["eng_por_curso"] * comp_f
                 + P["eng_pres_traslado"] * dd_cur * tz
                 + eps_eng)
        perf_n = (P["rho_perf"] * perf
                  + (1.0 - P["rho_perf"]) * (0.4 * U + 0.25 * eng)
                  + P["perf_por_curso"] * comp_f
                  + eps_perf)
        mp_n = mp + 1
        sal_n = sal.copy()
        apr = (m_cur == 4)
        if apr.any():
            alza = 1.0 + eps_sal[apr] + 0.01 * perf[apr]
            sal_n[apr] = np.round(sal_n[apr] * alza, -3)
        niv_n = niv.copy()
        if prom.any():
            niv_n[prom] += 1
            nueva_banda = sal_base[area_i[prom]] * MULT[niv_n[prom] - 1] * idx_s[prom]
            alza_prom = sal_n[prom] * (1.0 + u_alza[prom])
            piso_banda = nueva_banda * u_piso[prom]
            sal_n[prom] = np.round(np.maximum(alza_prom, piso_banda), -3)
            mp_n[prom] = 0
        return niv_n, sal_n, eng_n, perf_n, cap_n, mp_n

    # Transicion del mes t0 bajo completa_t0 = False (rama 0) vs completa_t0 = True (rama 1)
    u_pro0 = rng.random(N)
    u_alza0 = rng.uniform(0.10, 0.18, N)
    u_piso0 = rng.uniform(0.88, 0.96, N)
    eps_eng0 = rng.normal(0.0, 0.30, N)
    eps_perf0 = rng.normal(0.0, 0.15, N)
    eps_sal0 = rng.normal(P["inflacion_salarial"], 0.015, N)

    niv_0, sal_0, eng_0, perf_0, cap_0, mp_0 = _avanzar_estado(
        nivel0, sal0, eng0, perf0, cap0, ant0, mp0, t0, np.zeros(N, dtype=bool),
        u_pro0, u_alza0, u_piso0, eps_eng0, eps_perf0, eps_sal0
    )
    niv_1, sal_1, eng_1, perf_1, cap_1, mp_1 = _avanzar_estado(
        nivel0, sal0, eng0, perf0, cap0, ant0, mp0, t0, np.ones(N, dtype=bool),
        u_pro0, u_alza0, u_piso0, eps_eng0, eps_perf0, eps_sal0
    )
    ant_h = ant0 + 1

    surv_0 = np.ones(N, dtype=float)
    surv_1 = np.ones(N, dtype=float)
    ren_0 = np.zeros(N, dtype=float)
    ren_1 = np.zeros(N, dtype=float)

    for h in range(1, 13):
        tau = t0 + h
        m_h = m_arr[tau]
        idx_s = idx_sal_arr[tau]
        dd_h = dd_eq_t[eq, tau]
        edad_h = (f0_arr[tau] - f_nac).astype(int) / 365.25

        common_h = (
            P["b_novato"] * np.exp(-ant_h / P["tau_novato"])
            + P["b_oferta"] * oferta[area_i]
            + P["b_U"] * U
            + P["b_apoyo"] * apoyo + efeq
            + P["b_edad"] * (edad_h - 35.0)
            + P["b_pres"] * dd_h + P["b_pres_traslado"] * dd_h * tz
            + SEASON[m_h]
        )

        # Rama 0: do(T_t0 = 0)
        banda_0 = sal_base[area_i] * MULT[niv_0 - 1] * idx_s
        comp_z_0 = np.log(sal_0 / banda_0) / 0.12
        bf_0 = P["b_form"] * np.where(niv_0 <= 2, P["f_form_junior"], P["f_form_senior"])
        lin_ren_0 = (common_h + P["b_eng"] * eng_0 + P["b_comp"] * comp_z_0
                     + P["b_promo"] * np.clip(mp_0 / 36.0, 0.0, 2.0) + bf_0 * cap_0)
        p_ren_0 = sigmoid(b0["ren"] + lin_ren_0)
        p_des_0 = sigmoid(b0["des"] + P["b_des_perf"] * perf_0)
        ren_0 += surv_0 * p_ren_0
        surv_0 *= (1.0 - p_ren_0) * (1.0 - p_des_0)

        # Rama 1: do(T_t0 = 1, completa_t0 = 1)
        banda_1 = sal_base[area_i] * MULT[niv_1 - 1] * idx_s
        comp_z_1 = np.log(sal_1 / banda_1) / 0.12
        bf_1 = P["b_form"] * np.where(niv_1 <= 2, P["f_form_junior"], P["f_form_senior"])
        lin_ren_1 = (common_h + P["b_eng"] * eng_1 + P["b_comp"] * comp_z_1
                     + P["b_promo"] * np.clip(mp_1 / 36.0, 0.0, 2.0) + bf_1 * cap_1)
        p_ren_1 = sigmoid(b0["ren"] + lin_ren_1)
        p_des_1 = sigmoid(b0["des"] + P["b_des_perf"] * perf_1)
        ren_1 += surv_1 * p_ren_1
        surv_1 *= (1.0 - p_ren_1) * (1.0 - p_des_1)

        if h < 12:
            # Crossover natural de electivas futuras T_{t+h} (ant_h >= 4 >= 3) + transicion CRN
            u_for = rng.random(N)
            u_comp = rng.random(N)
            u_pro = rng.random(N)
            u_alza = rng.uniform(0.10, 0.18, N)
            u_piso = rng.uniform(0.88, 0.96, N)
            eps_eng = rng.normal(0.0, 0.30, N)
            eps_perf = rng.normal(0.0, 0.15, N)
            eps_sal = rng.normal(P["inflacion_salarial"], 0.015, N)

            lin_f_0 = (P["s_U"] * U + P["s_perf"] * perf_0 + P["s_eng"] * eng_0
                       + P["s_apoyo"] * apoyo + P["s_nivel"] * (niv_0 - 2.5))
            comp_h0 = (u_for < sigmoid(b0["for"] + lin_f_0)) & (u_comp < P["p_completar"])

            lin_f_1 = (P["s_U"] * U + P["s_perf"] * perf_1 + P["s_eng"] * eng_1
                       + P["s_apoyo"] * apoyo + P["s_nivel"] * (niv_1 - 2.5))
            comp_h1 = (u_for < sigmoid(b0["for"] + lin_f_1)) & (u_comp < P["p_completar"])

            niv_0, sal_0, eng_0, perf_0, cap_0, mp_0 = _avanzar_estado(
                niv_0, sal_0, eng_0, perf_0, cap_0, ant_h, mp_0, tau, comp_h0,
                u_pro, u_alza, u_piso, eps_eng, eps_perf, eps_sal
            )
            niv_1, sal_1, eng_1, perf_1, cap_1, mp_1 = _avanzar_estado(
                niv_1, sal_1, eng_1, perf_1, cap_1, ant_h, mp_1, tau, comp_h1,
                u_pro, u_alza, u_piso, eps_eng, eps_perf, eps_sal
            )
            ant_h = ant_h + 1

    # Si completa_t0 == 0 (prob 1 - p_completar), la transicion en t0 es identica a do(T_t0 = 0)
    return P["p_completar"] * (ren_1 - ren_0) * 100.0


# =============================================================================
# 4. VALIDACIONES DE CALIDAD
# =============================================================================
def validar(t):
    f, e = t["Fact_Empleado_Mes"], t["Dim_Empleado"]
    chk = []

    chk.append(("Clave única (emp_id, mes)", not f.duplicated(["emp_id", "mes"]).any()))

    din = f.groupby("mes").agg(dot=("emp_id", "size"), sal=("salida_mes", "sum"),
                               alt=("antiguedad_meses", lambda s: int((s == 0).sum())))
    esperado = din["dot"].shift(1) - din["sal"].shift(1) + din["alt"]
    chk.append(("Dotación cuadra (inicio - salidas + altas = fin)",
                bool((din["dot"].iloc[1:] == esperado.iloc[1:]).all())))

    ultimo = f.groupby("emp_id")["mes"].max()
    sal = f[f.salida_mes == 1].set_index("emp_id")["mes"]
    chk.append(("Nadie aparece después de salir", bool((ultimo.loc[sal.index] == sal).all())))
    chk.append(("Renuncia y despido excluyentes", not ((f.renuncia_mes + f.despido_mes) > 1).any()))
    chk.append(("Sin inicio de formación electiva en mes de salida",
                not ((f.salida_mes == 1) & (f.inicio_formacion_elec == 1)).any()))
    dias_cols = ["dias_presenciales", "dias_teletrabajo", "dias_licencia", "dias_vacaciones", "dias_permiso"]
    chk.append(("Presencial + teletrabajo + ausencias = días hábiles del mes",
                bool((f[dias_cols].sum(axis=1) == f.dias_habiles_mes).all())))
    chk.append(("Ningún componente de días es negativo", bool((f[dias_cols] >= 0).all().all())))
    fo = t["Fact_Formacion"]
    karin = fo[fo.curso_id == "OBL02"]
    chk.append(("Ley Karin: nadie la toma más de una vez", not karin.emp_id.duplicated().any()))
    chk.append(("Ley Karin: no hay cursos antes de agosto de 2024",
                bool((pd.to_datetime(karin.fecha_inicio) >= "2024-08-01").all())))
    activos_sep = set(f.loc[f.mes == "2024-09-01", "emp_id"])
    chk.append(("Ley Karin: toda la dotación de sep-2024 la completó", activos_sep <= set(karin.emp_id)))
    cal = t["Dim_Calendario_Mes"]
    mm = f[["mes", "dias_habiles_mes"]].drop_duplicates().merge(cal, left_on="mes", right_on="inicio_mes")
    chk.append(("Días hábiles del fact = Dim_Calendario_Mes", bool((mm.dias_habiles_mes == mm.dias_habiles).all())))
    chk.append(("Desempeño entre 1 y 5", f.desempeno.between(1, 5).all()))
    chk.append(("Engagement entre 0 y 100", f.engagement.between(0, 100).all()))
    chk.append(("Salarios positivos", (f.salario_mensual > 0).all()))
    chk.append(("Antigüedad no negativa", (f.antiguedad_meses >= 0).all()))
    con_salida = e.dropna(subset=["fecha_salida"])
    chk.append(("fecha_salida >= fecha_ingreso", bool((con_salida.fecha_salida >= con_salida.fecha_ingreso).all())))
    edad_ing = (pd.to_datetime(e.fecha_ingreso) - pd.to_datetime(e.fecha_nacimiento)).dt.days / 365.25
    chk.append((f"Edad al ingreso >= 18 años (mín {edad_ing.min():.1f} años)", bool((edad_ing >= 18.0).all())))
    jr_5p = f[(f.cargo_id.str.endswith("-N1")) & (f.antiguedad_meses >= 60)]
    chk.append((f"Sin Analistas Jr con 5+ años de antigüedad (casos: {len(jr_5p)})", len(jr_5p) == 0))
    tasa = f.renuncia_mes.sum() / len(f) * 12
    chk.append((f"Renuncia anualizada plausible ({tasa:.1%} en 8%-16%)", 0.08 <= tasa <= 0.16))

    print("\nVALIDACIONES")
    for nombre, ok in chk:
        print(f"  [{'OK' if ok else 'FALLA'}] {nombre}")
    return all(ok for _, ok in chk)


def resumen(t):
    f, fo = t["Fact_Empleado_Mes"], t["Fact_Formacion"]
    pm = len(f)
    el = fo[fo.tipo == "Electivo"]
    primer = f.mes.min(), f.mes.max()
    print("\nRESUMEN")
    print(f"  Dotación inicial / final : {int((f.mes == primer[0]).sum())} / {int((f.mes == primer[1]).sum())}")
    print(f"  Personas distintas       : {f.emp_id.nunique()}")
    print(f"  Renuncias / despidos     : {int(f.renuncia_mes.sum())} / {int(f.despido_mes.sum())}")
    print(f"  Renuncia anualizada      : {f.renuncia_mes.sum() / pm * 12:.1%}")
    print(f"  Inicios de formación elec.: {int(f.inicio_formacion_elec.sum())} "
          f"({f.inicio_formacion_elec.sum() / pm * 12:.1%} anual)")
    print(f"  Personas con >=1 electiva: {el.emp_id.nunique() / f.emp_id.nunique():.1%}")
    print(f"  Días hábiles/mes (prom.) : {f.dias_habiles_mes.mean():.1f}")
    print(f"  Presenciales / teletrab. : {f.dias_presenciales.mean():.1f} / {f.dias_teletrabajo.mean():.1f} días por persona-mes")
    print(f"  Licencia / vacac. / perm.: {f.dias_licencia.mean():.2f} / {f.dias_vacaciones.mean():.2f} / {f.dias_permiso.mean():.2f} días por persona-mes")
    print(f"  Costo directo electivas  : ${int(el.costo_directo.sum()):,} CLP".replace(",", "."))


def tasa_renuncia(fact):
    return fact.renuncia_mes.sum() / len(fact) * 12


def efecto_verdadero(n_rep=8, seed0=1000):
    """Efecto del programa = renuncia SIN formacion - renuncia CON formacion."""
    difs = []
    for k in range(n_rep):
        con = tasa_renuncia(simular(seed0 + k, True)["Fact_Empleado_Mes"])
        sin = tasa_renuncia(simular(seed0 + k, False)["Fact_Empleado_Mes"])
        difs.append(sin - con)
        print(f"  rep {k + 1}/{n_rep}: con={con:.2%}  sin={sin:.2%}  evitado={difs[-1] * 100:+.2f} pp")
    difs = np.array(difs)
    se = difs.std(ddof=1) / np.sqrt(n_rep)
    print(f"\nEFECTO VERDADERO DEL PROGRAMA: {difs.mean() * 100:.2f} pp de renuncia anual "
          f"evitados (EE = {se * 100:.2f} pp, {n_rep} réplicas)")


# =============================================================================
# 5. EJECUCION
# =============================================================================
def guardar(t, salida, seed):
    salida = Path(salida)
    base_dir = salida / "Tablas_people_analytics"
    base_dir.mkdir(parents=True, exist_ok=True)
    (salida / "_oculto").mkdir(parents=True, exist_ok=True)
    for nombre, df in t.items():
        ruta = salida / "_oculto" / f"{nombre}.csv" if nombre.startswith("oculto") \
            else base_dir / f"{nombre}.csv"
        df.to_csv(ruta, index=False, encoding="utf-8-sig")
    with open(salida / "_oculto" / "parametros_verdaderos.json", "w", encoding="utf-8") as fh:
        json.dump(dict(seed=seed, parametros=P), fh, indent=2, ensure_ascii=False)
    print(f"\nArchivos guardados en: {base_dir.resolve()} y {(salida / '_oculto').resolve()}")


def main():
    ap = argparse.ArgumentParser(description="Generador de datos sintéticos de People Analytics")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--salida", default="data")
    ap.add_argument("--verdad", action="store_true", help="calcula el efecto verdadero (Monte Carlo)")
    ap.add_argument("--reps", type=int, default=8)
    a, _ = ap.parse_known_args()   # ignora argumentos extra (p. ej. los de Jupyter/Colab)

    t = simular(a.seed)
    resumen(t)
    ok = validar(t)
    guardar(t, a.salida, a.seed)
    if not ok:
        print("\nATENCIÓN: alguna validación falló; revisa antes de usar los datos.")
    if a.verdad:
        print("\nCalculando efecto verdadero (unos segundos)...")
        efecto_verdadero(a.reps)


if __name__ == "__main__":
    main()
