"""Orquestación del Módulo 1. Se lanza desde la raíz:

    python run_experiment.py --module 1 --demo                   # < 2 min: referencia + 1 red
    python run_experiment.py --module 1 --set etapa=busqueda     # búsqueda de hiperparámetros
    python run_experiment.py --module 1 --set etapa=semillas     # 30 semillas de la mejor config
    python run_experiment.py --module 1 --set etapa=figuras      # regenera figuras desde artifacts/
    python run_experiment.py --module 1 --set etapa=negocio --cuantil 0.9 --ocupacion 0.85
    python run_experiment.py --module 1                          # todo lo anterior

Todo lo que se guarda va a modulo_1_demanda/artifacts/.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.utils import guardar_metrics, resumen_semillas
from modulo_1_demanda.src import evaluate as ev
from modulo_1_demanda.src import redes, referencia
from modulo_1_demanda.src.ventanas import Preparador, cargar_series

RAIZ = Path(__file__).resolve().parents[2]


def _dir(cfg) -> Path:
    d = RAIZ / cfg["artefactos"]["dir"]
    (d / "models").mkdir(parents=True, exist_ok=True)
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def _contexto(cfg):
    prep = Preparador(cargar_series(cfg), cfg["particion"]["horizonte"])
    cuantil_op = float(cfg["operacion"]["cuantil"])
    tau = cuantil_op if 0.5 < cuantil_op < 1.0 else float(cfg["perdida"]["cuantiles"][0])
    cfg["perdida"]["cuantiles"] = [tau]
    return prep, prep.escala_mase(cfg), tau


# --------------------------------------------------------------------------- referencia
def etapa_referencia(cfg, prep, esc, tau):
    """Ingenuo estacional y SARIMA sobre las ventanas de prueba (son las mismas para toda W <= 56)."""
    d = _dir(cfg)
    ent, _, prueba = prep.particiones(cfg, 28)
    t0 = time.time()
    naive = referencia.ingenuo_estacional(prueba)
    q_naive = naive * referencia.ajustar_cuantil_ingenuo(ent, tau, len(prep.rutas))[prueba.ruta]
    t_naive = time.time() - t0
    t0 = time.time()
    mu_s, q_s, info = referencia.sarima(prep, prueba, cfg["particion"]["fin_validacion"], tau)
    t_sarima = time.time() - t0
    np.savez_compressed(d / "pred_referencia.npz", naive=naive, q_naive=q_naive, sarima=mu_s, q_sarima=q_s,
                        y=prueba.y, ruta=prueba.ruta, origen=prueba.origen)
    tabla = pd.concat([ev.tabla_metricas("Ingenuo estacional", prueba, naive, q_naive, prep.rutas, esc, tau),
                       ev.tabla_metricas("SARIMA", prueba, mu_s, q_s, prep.rutas, esc, tau)])
    meta = {"ingenuo": {"configs_probadas": 1, "segundos": t_naive, "n_parametros": 0},
            "sarima": {"configs_probadas": 1, "segundos": t_sarima, "por_ruta": info,
                       "n_parametros": int(sum(v["n_parametros"] for v in info.values()))}}
    (d / "referencia_meta.json").write_text(json.dumps(meta, indent=2))
    return tabla


# --------------------------------------------------------------------------- búsqueda
def _muestrear(espacio: dict, rng) -> dict:
    return {k: v[rng.integers(len(v))] for k, v in espacio.items()}


def etapa_busqueda(cfg, prep, esc, tau):
    """Búsqueda aleatoria por familia; criterio = pérdida de validación (nunca la de prueba)."""
    d = _dir(cfg)
    b = cfg["busqueda"]
    rng = np.random.default_rng(b["semilla"])
    filas = []
    for familia in b["familias"]:
        for k in range(b["n_configuraciones"]):
            hp = _muestrear(b["espacio"], rng)
            cr = {**cfg["red"], **hp, "tipo": familia}
            ent, val, _ = prep.particiones(cfg, int(cr["ventana"]))
            modelo, hist = redes.entrenar(cr, cfg["perdida"], ent, val, prep.H, len(prep.rutas), cfg["semillas"]["base"])
            fila = {"familia": familia, "config": k, **hp, "val_loss": min(hist["val"]),
                    "mejor_epoca": hist["mejor_epoca"], "segundos": hist["segundos"],
                    "n_parametros": redes.n_parametros(modelo)}
            filas.append(fila)
            print(f"  {familia} #{k:2d} {hp} -> val {fila['val_loss']:.4f} ({fila['segundos']:.0f}s)", flush=True)
    df = pd.DataFrame(filas)
    df.to_csv(d / "busqueda.csv", index=False)
    mejores = {f: df[df.familia == f].sort_values("val_loss").iloc[0].to_dict() for f in b["familias"]}
    (d / "mejores_configs.json").write_text(json.dumps(mejores, indent=2, default=float))
    return df


# --------------------------------------------------------------------------- semillas
def _config_final(cfg, familia, mejores):
    m = mejores[familia]
    cr = {**cfg["red"], "tipo": familia}
    for k in cfg["busqueda"]["espacio"]:
        v = m[k]
        cr[k] = int(v) if k in ("ventana", "unidades", "capas") else float(v)
    return cr


def etapa_semillas(cfg, prep, esc, tau):
    d = _dir(cfg)
    mejores = json.loads((d / "mejores_configs.json").read_text())
    n = cfg["semillas"]["n_semillas"]
    filas, preds, curvas = [], {}, {}
    for familia in cfg["busqueda"]["familias"]:
        cr = _config_final(cfg, familia, mejores)
        ent, val, prueba = prep.particiones(cfg, cr["ventana"])
        mejor_val, mus, qs = np.inf, [], []
        for i in range(n):
            semilla = cfg["semillas"]["base"] + i
            modelo, hist = redes.entrenar(cr, cfg["perdida"], ent, val, prep.H, len(prep.rutas), semilla)
            mu, q = redes.predecir(modelo, prueba, prep.H)
            mus.append(mu); qs.append(q)
            agg = ev.tabla_metricas(familia, prueba, mu, q, prep.rutas, esc, tau).iloc[-1]
            filas.append({"familia": familia, "semilla": semilla, "val_loss": min(hist["val"]),
                          "mejor_epoca": hist["mejor_epoca"], "segundos": hist["segundos"],
                          **{k: agg[k] for k in ("MAE", "RMSE", "MASE", "cobertura", "pinball")}})
            print(f"  {familia} semilla {semilla}: MASE {agg['MASE']:.3f}  cob {agg['cobertura']:.3f}", flush=True)
            if filas[-1]["val_loss"] < mejor_val:
                mejor_val = filas[-1]["val_loss"]
                torch.save({"estado": modelo.state_dict(), "config": cr, "rutas": prep.rutas,
                            "semilla": semilla}, d / "models" / f"{familia}.pt")
                curvas[familia] = hist
        preds[familia] = np.stack(mus), np.stack(qs)
    df = pd.DataFrame(filas)
    df.to_csv(d / "semillas.csv", index=False)
    np.savez_compressed(d / "pred_redes.npz", **{f"{f}_mu": m for f, (m, _) in preds.items()},
                        **{f"{f}_q": q for f, (_, q) in preds.items()})
    (d / "curvas_aprendizaje.json").write_text(json.dumps(curvas, default=float))
    return df


# --------------------------------------------------------------------------- resumen
def etapa_resumen(cfg, prep, esc, tau):
    """Tabla comparativa, error por horizonte y metrics.json (contrato de artefactos)."""
    d = _dir(cfg)
    ref = np.load(d / "pred_referencia.npz", allow_pickle=True)
    red = np.load(d / "pred_redes.npz")
    sem = pd.read_csv(d / "semillas.csv")
    bus = pd.read_csv(d / "busqueda.csv")
    meta = json.loads((d / "referencia_meta.json").read_text())
    mejores = json.loads((d / "mejores_configs.json").read_text())
    W_ref = int(next(iter(mejores.values()))["ventana"])
    _, _, prueba = prep.particiones(cfg, W_ref)
    modelos = {"Ingenuo estacional": (ref["naive"], ref["q_naive"]), "SARIMA": (ref["sarima"], ref["q_sarima"])}
    tablas = [ev.tabla_metricas(n, prueba, m, q, prep.rutas, esc, tau) for n, (m, q) in modelos.items()]
    for f in cfg["busqueda"]["familias"]:
        # Media de métricas de las 30 redes individuales (comparación justa 1-a-1 con SARIMA)
        mus_f, qs_f = red[f"{f}_mu"], red[f"{f}_q"]
        t_ind = pd.concat([ev.tabla_metricas(f.upper() + " (media 30 semillas)", prueba, mus_f[i], qs_f[i],
                                             prep.rutas, esc, tau) for i in range(len(mus_f))])
        t_ind = t_ind.groupby(["modelo", "ruta"], sort=False, as_index=False).mean()
        tablas.append(t_ind)
        # Promedio de las predicciones de las 30 redes = ensamble
        nombre_ens = f.upper() + " (ensamble de 30 semillas)"
        modelos[nombre_ens] = (mus_f.mean(0), qs_f.mean(0))
        tablas.append(ev.tabla_metricas(nombre_ens, prueba, *modelos[nombre_ens], prep.rutas, esc, tau))
    tabla = pd.concat(tablas, ignore_index=True)
    tabla.to_csv(d / "metricas_prueba.csv", index=False)
    hor = pd.DataFrame({n: ev.error_por_horizonte(prueba, m, prep.rutas, esc) for n, (m, _) in modelos.items()},
                       index=pd.RangeIndex(1, prep.H + 1, name="horizonte"))
    hor.to_csv(d / "error_por_horizonte.csv")
    bloques = pd.DataFrame({n: ev.por_bloques(hor[n].to_numpy()) for n in hor}).T
    bloques.to_csv(d / "error_por_bloque.csv")

    mejor_fam = min(cfg["busqueda"]["familias"], key=lambda f: sem[sem.familia == f].val_loss.mean())
    s = sem[sem.familia == mejor_fam]
    guardar_metrics(d / "metrics.json", "modulo_1_demanda", f"{mejor_fam.upper()}_global_poisson_P90",
                    int(mejores[mejor_fam]["n_parametros"]),
                    int((bus.familia == mejor_fam).sum()), float(bus[bus.familia == mejor_fam].segundos.sum() / 60),
                    {k: s[k].tolist() for k in ("MAE", "RMSE", "MASE", "cobertura", "pinball")},
                    f"{cfg['artefactos']['dir']}/models/{mejor_fam}.pt", f"{cfg['artefactos']['dir']}/figures/")
    presupuesto = {f: {"configs_busqueda": int((bus.familia == f).sum()),
                       "minutos_busqueda": float(bus[bus.familia == f].segundos.sum() / 60),
                       "minutos_semillas": float(sem[sem.familia == f].segundos.sum() / 60),
                       "n_parametros": int(mejores[f]["n_parametros"]),
                       **{k: resumen_semillas(sem[sem.familia == f][k]) for k in ("MAE", "MASE", "cobertura")}}
                   for f in cfg["busqueda"]["familias"]}
    presupuesto |= {"sarima": {"configs_busqueda": 1, "minutos": meta["sarima"]["segundos"] / 60,
                               "n_parametros": meta["sarima"]["n_parametros"]},
                    "ingenuo": {"configs_busqueda": 1, "n_parametros": 0}}
    (d / "comparacion_justa.json").write_text(json.dumps(presupuesto, indent=2))
    print(tabla[tabla.ruta == "TODAS"].round(3).to_string(index=False))
    print("\nError (MASE) por bloque de horizonte:\n", bloques.round(3).to_string())
    return tabla


# --------------------------------------------------------------------------- demo
def _demo(cfg, prep, esc, tau):
    from modulo_1_demanda.src import fleet
    cr = copy.deepcopy(cfg["red"])
    cr["epocas"] = cfg["demo"]["epocas"]
    ent, val, prueba = prep.particiones(cfg, int(cr["ventana"]))
    t0 = time.time()
    modelo, hist = redes.entrenar(cr, cfg["perdida"], ent, val, prep.H, len(prep.rutas), cfg["semillas"]["base"],
                                  verbose=True)
    mu, q = redes.predecir(modelo, prueba, prep.H)
    naive = referencia.ingenuo_estacional(prueba)
    q_n = naive * referencia.ajustar_cuantil_ingenuo(ent, tau, len(prep.rutas))[prueba.ruta]
    tabla = pd.concat([ev.tabla_metricas("Ingenuo estacional", prueba, naive, q_n, prep.rutas, esc, tau),
                       ev.tabla_metricas(cr["tipo"].upper(), prueba, mu, q, prep.rutas, esc, tau)])

    # Dimensionamiento operativo en vivo (responde a --ocupacion y --cuantil)
    _, _, cap_ruta = fleet.capacidades_y_mezcla(cfg)
    ult_origen = prueba.origen.max()
    m_ult = prueba.origen == ult_origen
    usar_q = float(cfg["operacion"]["cuantil"]) > 0.5
    filas_dem = []
    for idx in np.where(m_ult)[0]:
        ruta = prep.rutas[prueba.ruta[idx]]
        fechas = pd.date_range(pd.Timestamp(ult_origen), periods=prep.H)
        D = q[idx] if usar_q else mu[idx]
        filas_dem.append(pd.DataFrame({"ruta": ruta, "fecha": fechas, "D": D}))
    _, flota = fleet.dimensionar(pd.concat(filas_dem, ignore_index=True), cfg, cap_ruta)
    planta = fleet.planta_conductores(flota, cfg)

    print(f"\nRed {cr['tipo']} | ventana {cr['ventana']} | {redes.n_parametros(modelo)} parámetros | "
          f"{len(hist['ent'])} épocas en {time.time() - t0:.1f}s | cuantil {cfg['operacion']['cuantil']} | "
          f"ocupación {cfg['operacion']['ocupacion_objetivo']:.0%}")
    print(tabla.round(3).to_string(index=False))
    print("\nFlota máxima y planta de conductores (último origen de prueba, 30 días):")
    res_op = pd.DataFrame({"vehiculos_max": flota.groupby("corredor").vehiculos.max(),
                           "conductores_dia_max": flota.groupby("corredor").conductores_dia.max(),
                           "planta_conductores": planta})
    print(res_op.to_string())


def main(cfg: dict, demo: bool = False) -> None:
    prep, esc, tau = _contexto(cfg)
    etapa = cfg.get("etapa", "todo")
    if demo:
        _demo(cfg, prep, esc, tau)
        return
    if etapa in ("todo", "referencia"):
        etapa_referencia(cfg, prep, esc, tau)
    if etapa in ("todo", "busqueda"):
        etapa_busqueda(cfg, prep, esc, tau)
    if etapa in ("todo", "semillas"):
        etapa_semillas(cfg, prep, esc, tau)
    if etapa in ("todo", "resumen", "semillas"):
        etapa_resumen(cfg, prep, esc, tau)
    if etapa in ("todo", "figuras", "semillas"):
        from modulo_1_demanda.src.figuras import generar_todas
        generar_todas(cfg)
    if etapa in ("todo", "negocio", "semillas"):
        from modulo_1_demanda.src import negocio
        negocio.main(cfg)
