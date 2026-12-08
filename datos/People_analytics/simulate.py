#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
simulate.py - Generador de datos sinteticos de People Analytics
================================================================
Simula una organizacion de ~1.500 personas en el primer mes, 6 areas y 40 equipos durante
36 meses. Cada flecha del DAG (confusores -> formacion/presencialidad ->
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
FECHA_INICIO = "2023-12-01"
N_MESES = 36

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
NIVEL_PROB_ALTA = [0.45, 0.35, 0.17, 0.03]
EDAD_MEDIA = np.array([27, 31, 36, 42])
EDAD_SD = np.array([4, 5, 6, 6])

SEASON = np.zeros(13)                               # estacionalidad de la renuncia (logit)
SEASON[1], SEASON[3], SEASON[12] = 0.15, 0.25, -0.20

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
    promocion_anual=0.07,
    crec_mensual=0.003, p_cubrir_vacante=0.60, inflacion_salarial=0.045,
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
    if _holidays is None:
        print("AVISO: falta la libreria 'holidays' (pip install holidays). "
              "Por ahora solo se descuentan fines de semana, sin feriados.")
        return {}
    ini = fechas[0]
    fin = fechas[-1] + pd.offsets.MonthEnd(0)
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
    edad = np.clip(r.normal(EDAD_MEDIA[nivel - 1], EDAD_SD[nivel - 1]), 20, 64)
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
        ant = np.clip(np.round(r.gamma(2.0, 20.0, n)), 0, 240).astype(int)
        f_ing = f0 - (ant * 30.4).astype(int).astype("timedelta64[D]")
        mp = np.floor(r.random(n) * np.minimum(ant, 60)).astype(int)
        ma = np.minimum(ant, (fecha.month - 4) % 12)
    f_nac = f0 - (edad * 365.25 + r.integers(0, 365, n)).astype(int).astype("timedelta64[D]")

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
def simular(seed=42, formacion=True):
    """
    formacion=False apaga la formacion electiva: sirve para calcular el
    efecto verdadero (mundo contrafactual) comparando ambas corridas.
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
    filas, form_rows, b0 = [], [], {}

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
        dd = 5.0 * pol / habiles - 3.0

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
                b0["for"] = calibrar(lin_f[elig], mensual(P["formacion_anual"]))
            inicia = elig & (r_form.random(n_a) < sigmoid(b0["for"] + lin_f))
            completa = inicia & (r_form.random(n_a) < P["p_completar"])
            k = int(inicia.sum())
            if k:
                cj = r_form.choice(len(EL_id), size=k, p=EL_peso)
                horas = np.clip(np.round(r_form.normal(EL_horas[cj], 4)), 8, 60)
                costo = np.round(EL_costo[cj] * np.exp(r_form.normal(0, 0.10, k)), -3)
                comp_k = completa[inicia]
                horas_elec[inicia] = np.where(comp_k, horas, np.round(0.4 * horas))
                form_rows.append(pd.DataFrame(dict(
                    emp_id=np.char.add("E", np.char.zfill(S["emp_num"][ia[inicia]].astype(str), 5)),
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
                emp_id=np.char.add("E", np.char.zfill(S["emp_num"][ia].astype(str), 5)),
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
                emp_id=np.char.add("E", np.char.zfill(S["emp_num"][ia[toma]].astype(str), 5)),
                curso_id="OBL02",
                fecha_inicio=np.where(ant[toma] == 0, S["f_ing"][ia[toma]], f0 + np.timedelta64(14, "D")),
                horas=8.0, costo_directo=30_000, completo=1, tipo="Obligatorio")))

        # ---- (f) Promociones ------------------------------------------------
        elig_p = (nivel < 4) & (ant >= 12)
        lin_p = P["p_perf"] * perf + 0.2 * U
        if t == 0:
            b0["pro"] = calibrar(lin_p[elig_p], mensual(P["promocion_anual"]))
        prom = elig_p & (r_ev.random(n_a) < sigmoid(b0["pro"] + lin_p)) & ~sale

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
            emp_id=np.char.add("E", np.char.zfill(S["emp_num"][ia].astype(str), 5)),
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
            S["salario"][ip] = np.round(S["salario"][ip] * (1 + r_ev.uniform(0.08, 0.15, len(ip))), -3)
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
    return dict(Fact_Empleado_Mes=fact, Fact_Formacion=form, Dim_Empleado=dim_emp,
                Dim_Equipo=dim_eq, Dim_Cargo=cargos, Dim_Curso=cursos,
                Dim_Fecha=dim_fecha, Dim_Calendario_Mes=construir_calendario_mes(dim_fecha),
                Param_Costos=param,
                oculto_empleados=oculto_emp, oculto_equipos=oculto_eq)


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
    (salida / "_oculto").mkdir(parents=True, exist_ok=True)
    for nombre, df in t.items():
        ruta = salida / "_oculto" / f"{nombre}.csv" if nombre.startswith("oculto") \
            else salida / f"{nombre}.csv"
        df.to_csv(ruta, index=False, encoding="utf-8-sig")
    with open(salida / "_oculto" / "parametros_verdaderos.json", "w", encoding="utf-8") as fh:
        json.dump(dict(seed=seed, parametros=P), fh, indent=2, ensure_ascii=False)
    print(f"\nArchivos guardados en: {salida.resolve()}")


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
