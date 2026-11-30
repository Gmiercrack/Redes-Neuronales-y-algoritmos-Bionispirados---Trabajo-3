"""Dimensionamiento de flota y conductores (fleet.py), preguntas de negocio 1–4.

Modelo (por ruta r y día d; parámetros en config.yaml, sección `operacion`):

    C_r   = sum_k  w_{r,k} * cap_k                    capacidad media por despacho (sillas)
            w_{r,k}: participación de la clase k en los despachos de la ruta en el último año observado
            cap_k  : capacidad efectiva de la clase k = percentil 99 de pasajeros por despacho (datos)
    N_rd  = ceil( D_rd / (o * C_r) )                   despachos necesarios (o = ocupación objetivo)
    T_r   = 2 * t_viaje_r + 2 * t_terminal            tiempo de ciclo (ida, regreso y alistamiento)
    v_r   = floor( H_op / T_r )                        vueltas posibles por vehículo y día
    V_rd  = ceil( max(N_ab, N_ba) / v_r )              vehículos: cada vuelta cubre un despacho en cada
                                                       sentido; el sentido con más demanda manda
    h_rd  = max(N_ab, N_ba) * T_r                      horas-conductor del día
    K_rd  = ceil( h_rd / J_dia )                       conductores en servicio ese día (J_dia = 10 h)
    K_sem = ceil( sum_semana h / J_sem / (1 - a) )     planta de conductores (J_sem = 42 h, a = ausentismo)

Normas (citadas en el config):
    Decreto 1393 de 1970, art. 56: jornada diaria de conductores <= 10 h.
    Ley 2101 de 2021, arts. 2 y 3: jornada máxima semanal de 42 h a partir de julio de 2026.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]


def capacidades_y_mezcla(cfg: dict):
    """Capacidad efectiva por clase y mezcla de clases por ruta, desde los registros."""
    op = cfg["operacion"]
    r = pd.read_parquet(RAIZ / Path(cfg["datos"]["archivo_procesado"]).with_name("registros_rutas.parquet"))
    uno = r[r.despachos == 1]
    cap = uno.groupby("clase_vehiculo").pasajeros.quantile(op["percentil_capacidad"]).round()
    ult = r[r.fecha >= r.fecha.max() - pd.Timedelta(days=365)]
    mezcla = ult.groupby(["ruta", "clase_vehiculo"]).despachos.sum().unstack(fill_value=0)
    mezcla = mezcla.div(mezcla.sum(1), axis=0)
    cap_ruta = (mezcla * cap.reindex(mezcla.columns)).sum(1)
    return cap, mezcla, cap_ruta


def _par(ruta: str) -> tuple[str, str]:
    o, d = ruta.split("-")
    return ruta, f"{d}-{o}"


def _corredor(ruta: str) -> str:
    a, b = ruta.split("-")
    return "-".join(sorted([a, b]))


def dimensionar(demanda: pd.DataFrame, cfg: dict, cap_ruta: pd.Series, ocupacion: float | None = None) -> pd.DataFrame:
    """demanda: columnas [ruta, fecha, D]. Devuelve despachos por sentido y vehículos/conductores por corredor."""
    op = cfg["operacion"]
    o = ocupacion if ocupacion is not None else op["ocupacion_objetivo"]
    tt = op["tiempo_terminal_h"]
    d = demanda.copy()
    d["capacidad"] = d.ruta.map(cap_ruta)
    d["despachos"] = np.ceil(d.D / (o * d.capacidad)).astype(int)
    d["corredor"] = d.ruta.map(_corredor)
    sentidos = d.pivot_table(index=["corredor", "fecha"], columns="ruta", values="despachos", aggfunc="sum")
    filas = []
    for (corr, fecha), fila in sentidos.iterrows():
        n = fila.dropna()
        viaje = op["tiempo_viaje_h"][corr]
        T = 2 * viaje + 2 * tt
        v = max(1, math.floor(op["horas_operacion_dia"] / T))
        # Si solo hay un sentido observado (p. ej. Rionegro -> Medellín no reporta), se supone simétrico.
        n_max = n.max()
        vehiculos = math.ceil(n_max / v)
        horas = n_max * T
        filas.append({"corredor": corr, "fecha": fecha, "despachos_max_sentido": int(n_max),
                      "sentidos_observados": len(n), "vueltas_por_vehiculo": v, "tiempo_ciclo_h": T,
                      "vehiculos": vehiculos, "horas_conductor": horas,
                      "conductores_dia": math.ceil(horas / op["conductores"]["jornada_max_h_dia"])})
    return d, pd.DataFrame(filas)


def planta_conductores(flota: pd.DataFrame, cfg: dict) -> pd.Series:
    """Conductores de nómina por corredor para cubrir las horas de la semana más cargada del periodo."""
    c = cfg["operacion"]["conductores"]
    f = flota.copy()
    f["semana"] = pd.to_datetime(f.fecha).dt.to_period("W")
    sem = f.groupby(["corredor", "semana"]).horas_conductor.sum()
    return (sem.groupby("corredor").max() / c["jornada_max_h_semana"] / (1 - c["ausentismo"])).apply(math.ceil)


def sensibilidad(demanda: pd.DataFrame, cfg: dict, cap_ruta: pd.Series,
                 variaciones=np.linspace(-0.2, 0.2, 9)) -> pd.DataFrame:
    """Vehículos totales (suma de días y corredores) ante cambios relativos en la demanda y en los
    parámetros operativos, uno a la vez. Sirve para ver cuál parámetro pesa más."""
    import copy
    base = dimensionar(demanda, cfg, cap_ruta)[1].vehiculos.sum()
    filas = []
    for dv in variaciones:
        fac = 1 + dv
        dem = demanda.assign(D=demanda.D * fac)
        filas.append({"parametro": "demanda", "cambio": dv, "vehiculos": dimensionar(dem, cfg, cap_ruta)[1].vehiculos.sum()})
        filas.append({"parametro": "ocupación objetivo", "cambio": dv,
                      "vehiculos": dimensionar(demanda, cfg, cap_ruta, cfg["operacion"]["ocupacion_objetivo"] * fac)[1].vehiculos.sum()})
        filas.append({"parametro": "capacidad por vehículo", "cambio": dv,
                      "vehiculos": dimensionar(demanda, cfg, cap_ruta * fac)[1].vehiculos.sum()})
        c2 = copy.deepcopy(cfg)
        c2["operacion"]["tiempo_viaje_h"] = {k: v * fac for k, v in cfg["operacion"]["tiempo_viaje_h"].items()}
        filas.append({"parametro": "tiempo de viaje", "cambio": dv, "vehiculos": dimensionar(demanda, c2, cap_ruta)[1].vehiculos.sum()})
        c3 = copy.deepcopy(cfg)
        c3["operacion"]["horas_operacion_dia"] = cfg["operacion"]["horas_operacion_dia"] * fac
        filas.append({"parametro": "horas de operación", "cambio": dv, "vehiculos": dimensionar(demanda, c3, cap_ruta)[1].vehiculos.sum()})
    out = pd.DataFrame(filas)
    out["cambio_vehiculos_pct"] = 100 * (out.vehiculos / base - 1)
    return out


def valor_pronostico(y_real: np.ndarray, pron: np.ndarray, capacidad: np.ndarray, cfg: dict) -> dict:
    """Pregunta 3: con la flota dimensionada con `pron`, cuántos pasajeros quedan sin atender y cuántos
    despachos (vehículo-viaje) sobran frente a lo que exigía la demanda real. Se compara por sentido."""
    o = cfg["operacion"]["ocupacion_objetivo"]
    m = np.isfinite(y_real) & np.isfinite(pron)
    y, p, c = y_real[m], pron[m], capacidad[m]
    desp_plan = np.ceil(p / (o * c))
    desp_nec = np.ceil(y / (o * c))
    sin_atender = np.maximum(0, y - desp_plan * c)          # se llena hasta la capacidad total
    sobrantes = np.maximum(0, desp_plan - desp_nec)
    return {"pasajeros_sin_atender": float(sin_atender.sum()),
            "pct_pasajeros_sin_atender": float(100 * sin_atender.sum() / y.sum()),
            "despachos_sobrantes": float(sobrantes.sum()),
            "despachos_planeados": float(desp_plan.sum()),
            "dias_con_deficit": int((sin_atender > 0).sum()), "dias": int(m.sum())}
