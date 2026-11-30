"""Preguntas de negocio del Módulo 1. Usa los artefactos guardados (no reentrena):

    python run_experiment.py --module 1 --set etapa=negocio --cuantil 0.9 --ocupacion 0.8
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.plotting import guardar_figura
from modulo_1_demanda.src import fleet
from modulo_1_demanda.src.descriptivo import NOMBRES
from modulo_1_demanda.src.ventanas import Preparador, cargar_series

RAIZ = Path(__file__).resolve().parents[2]
NOMBRE_CORR = {"05001-05615": "Medellín – Rionegro", "11001-50001": "Bogotá – Villavicencio",
               "63001-66001": "Armenia – Pereira"}


def _predicciones_cosidas(cfg, prep, prueba, d):
    """Pronósticos sin solaparse: orígenes cada 28 días, primeros 28 días de cada uno."""
    ref = np.load(d / "pred_referencia.npz", allow_pickle=True)
    red = np.load(d / "pred_redes.npz")
    sem = pd.read_csv(d / "semillas.csv")
    fam = sem.groupby("familia").val_loss.mean().idxmin()
    sem_f = sem[sem.familia == fam].reset_index(drop=True)
    idx_mejor = int(sem_f["val_loss"].idxmin())
    modelos = {
        "SARIMA": (ref["sarima"], ref["q_sarima"]),
        f"{fam.upper()} (mejor semilla)": (red[f"{fam}_mu"][idx_mejor], red[f"{fam}_q"][idx_mejor]),
        f"{fam.upper()} (ensamble 30 semillas)": (red[f"{fam}_mu"].mean(0), red[f"{fam}_q"].mean(0)),
    }
    usados = np.unique(prueba.origen)[::4]
    filas = []
    for i in np.where(np.isin(prueba.origen, usados))[0]:
        dias = pd.date_range(pd.Timestamp(prueba.origen[i]), periods=28)
        ruta = prep.rutas[prueba.ruta[i]]
        for nombre, (mu, q) in modelos.items():
            filas.append(pd.DataFrame({"modelo": nombre, "ruta": ruta, "fecha": dias, "real": prueba.y[i, :28],
                                       "media": mu[i, :28], "p90": q[i, :28]}))
    return pd.concat(filas, ignore_index=True), fam


def pregunta_3(cfg, cos, cap_ruta):
    """Dimensionar con la media o con el P90: pasajeros sin atender, despachos y vehículos-día sobrantes."""
    filas = []
    for modelo, g in cos.groupby("modelo"):
        for base in ("media", "p90"):
            r = fleet.valor_pronostico_corredor(g, base, cap_ruta, cfg)
            filas.append({"modelo": modelo, "dimensiona_con": base, **r})
    t = pd.DataFrame(filas)
    cm = float(np.mean(list(cap_ruta)))
    for k in cfg["operacion"]["costo_relativo_deficit"]:
        # costo en "unidades de despacho": un despacho sobrante = 1; un pasajero sin atender = k / capacidad media
        t[f"costo_k{k}"] = t.despachos_sobrantes + k * t.pasajeros_sin_atender / cm
    return t


def pregunta_4(cfg, cos, cap_ruta, fam):
    """Temporada alta en prueba (Semana Santa 2025, 13–20 abr) frente a una semana normal."""
    g = cos[cos.modelo == f"{fam.upper()} (ensamble 30 semillas)"][["ruta", "fecha", "p90"]].rename(columns={"p90": "D"})
    _, flota = fleet.dimensionar(g, cfg, cap_ruta)
    flota["fecha"] = pd.to_datetime(flota.fecha)
    ss = flota[(flota.fecha >= "2025-04-13") & (flota.fecha <= "2025-04-20")]
    normal = flota[(flota.fecha >= "2025-05-05") & (flota.fecha <= "2025-06-01")]  # sin festivos de ruta larga
    filas = []
    for corr in flota.corredor.unique():
        a, b = ss[ss.corredor == corr], normal[normal.corredor == corr]
        filas.append({"corredor": NOMBRE_CORR.get(corr, corr),
                      "vehiculos_pico_semana_santa": int(a.vehiculos.max()),
                      "vehiculos_pico_semana_normal": float(b.groupby(b.fecha.dt.isocalendar().week).vehiculos.max().median()),
                      "conductores_pico_semana_santa": int(a.conductores_dia.max()),
                      "conductores_pico_semana_normal": float(b.groupby(b.fecha.dt.isocalendar().week).conductores_dia.max().median())})
    t = pd.DataFrame(filas)
    t["vehiculos_adicionales"] = t.vehiculos_pico_semana_santa - t.vehiculos_pico_semana_normal
    t["conductores_adicionales"] = t.conductores_pico_semana_santa - t.conductores_pico_semana_normal
    return t


def fig_flota_30d(cfg, fig_dir):
    from modulo_1_demanda.src.predict import predict_demand, rutas_disponibles
    op = cfg["operacion"]
    filas = []
    for ruta in rutas_disponibles():
        r = predict_demand(ruta, op["ocupacion_objetivo"], op["cuantil"])
        filas.append(pd.DataFrame({"ruta": ruta, "fecha": pd.to_datetime(r["fechas"]),
                                   "D": r["demanda_dimensionamiento"], "media": r["pronostico"], "p90": r["cuantil_alto"]}))
    dem = pd.concat(filas)
    _, cap_ruta = fleet.capacidades_y_mezcla(cfg)[1:]
    _, flota = fleet.dimensionar(dem[["ruta", "fecha", "D"]], cfg, cap_ruta)
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for corr, g in flota.groupby("corredor"):
        axs[0].step(g.fecha, g.vehiculos, where="mid", label=NOMBRE_CORR.get(corr, corr))
        axs[1].step(g.fecha, g.conductores_dia, where="mid", label=NOMBRE_CORR.get(corr, corr))
    axs[0].set_ylabel("vehículos"); axs[1].set_ylabel("conductores en servicio")
    axs[0].legend(fontsize=8)
    axs[0].set_title(f"Flota requerida por día (P{int(op['cuantil'] * 100)}, ocupación {op['ocupacion_objetivo']:.0%})",
                     loc="left", fontsize=10)
    axs[1].set_title(f"Conductores en servicio por día (jornada máx. {op['conductores']['jornada_max_h_dia']} h)",
                     loc="left", fontsize=10)
    fig.suptitle("Próximos 30 días después del último dato disponible de cada ruta", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m1_10_flota_conductores_30d"), dem, flota


def fig_sensibilidad(cfg, dem, cap_ruta, fig_dir):
    s = fleet.sensibilidad(dem[["ruta", "fecha", "D"]], cfg, cap_ruta)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for p, g in s.groupby("parametro"):
        ax.plot(100 * g.cambio, g.cambio_vehiculos_pct, marker="o", label=p)
    ax.axvline(-10, color="#bbb", ls=":"); ax.axvline(10, color="#bbb", ls=":")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("cambio en el parámetro (%)"); ax.set_ylabel("cambio en vehículos-día (%)")
    ax.set_title("Sensibilidad de la flota requerida (30 días, suma de corredores)", loc="left", fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m1_11_sensibilidad_flota"), s


def main(cfg):
    d = RAIZ / cfg["artefactos"]["dir"]
    fig_dir = d / "figures"
    prep = Preparador(cargar_series(cfg), cfg["particion"]["horizonte"])
    mej_path = d / "mejores_configs.json"
    W = int(next(iter(json.loads(mej_path.read_text()).values()))["ventana"]) if mej_path.exists() else int(cfg["red"]["ventana"])
    _, _, prueba = prep.particiones(cfg, W)
    cap, mezcla, cap_ruta = fleet.capacidades_y_mezcla(cfg)
    cos, fam = _predicciones_cosidas(cfg, prep, prueba, d)

    p3 = pregunta_3(cfg, cos, cap_ruta)
    p4 = pregunta_4(cfg, cos, cap_ruta, fam)
    f1, dem, flota = fig_flota_30d(cfg, fig_dir)
    f2, sens = fig_sensibilidad(cfg, dem, cap_ruta, fig_dir)
    p3.to_csv(d / "negocio_p3_valor_pronostico.csv", index=False)
    p4.to_csv(d / "negocio_p4_temporada_alta.csv", index=False)
    flota.to_csv(d / "negocio_p1_flota_30d.csv", index=False)
    sens.to_csv(d / "negocio_p1_sensibilidad.csv", index=False)
    pd.DataFrame({"capacidad_efectiva": cap}).to_csv(d / "capacidad_por_clase.csv")
    mezcla.round(3).to_csv(d / "mezcla_clases_por_ruta.csv")
    planta = fleet.planta_conductores(flota, cfg)
    resumen = {"planta_conductores_30d": {NOMBRE_CORR.get(k, k): int(v) for k, v in planta.items()},
               "vehiculos_max_30d": {NOMBRE_CORR.get(k, k): int(v) for k, v in flota.groupby("corredor").vehiculos.max().items()},
               "sensibilidad_10pct": sens[sens.cambio.round(2).isin([-0.1, 0.1])]
               .pivot(index="parametro", columns="cambio", values="cambio_vehiculos_pct").round(1).to_dict()}
    (d / "negocio_resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str))
    print("Capacidad efectiva por clase:\n", cap.to_string())
    print("\nP3 – valor del pronóstico:\n", p3.round(1).to_string(index=False))
    print("\nP4 – temporada alta:\n", p4.to_string(index=False))
    print("\nP1 – resumen:\n", json.dumps(resumen, indent=2, ensure_ascii=False, default=str))
    print(f1, f2)
