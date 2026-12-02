"""Contrato de inferencia para la app: carga el modelo guardado en artifacts/ sin reentrenar.

    from modulo_1_demanda.src.predict import predict_demand
    r = predict_demand("05001-05615", ocupacion_obj=0.8, cuantil=0.9)
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.utils import cargar_config
from modulo_1_demanda.src import fleet, redes
from modulo_1_demanda.src.ventanas import Preparador, cargar_series, matriz_calendario

RAIZ = Path(__file__).resolve().parents[2]
CONFIG = RAIZ / "modulo_1_demanda" / "config.yaml"


@lru_cache(maxsize=1)
def _recursos(familia: str | None = None):
    cfg = cargar_config(CONFIG)
    d = RAIZ / cfg["artefactos"]["dir"]
    if familia is None:
        sem = pd.read_csv(d / "semillas.csv")
        familia = sem.groupby("familia").val_loss.mean().idxmin()
    ck = torch.load(d / "models" / f"{familia}.pt", map_location="cpu", weights_only=False)
    cr = ck["config"]
    prep = Preparador(cargar_series(cfg), cfg["particion"]["horizonte"])
    modelo = redes.construir(cr["tipo"], cr["ventana"], prep.H, len(prep.rutas), cr["unidades"], cr["capas"], cr["dropout"])
    modelo.load_state_dict(ck["estado"])
    modelo.eval()
    _, _, cap_ruta = fleet.capacidades_y_mezcla(cfg)
    return cfg, prep, modelo, cr, cap_ruta, familia


def rutas_disponibles() -> list[str]:
    return _recursos()[1].rutas


def pronosticar(ruta: str, origen=None):
    """Pronóstico a 30 días desde `origen` (por defecto: el día siguiente a la última ventana completa)."""
    cfg, prep, modelo, cr, _, familia = _recursos()
    W, H = cr["ventana"], prep.H
    d = prep.datos[ruta]
    f, y = d["fechas"], d["y_in"]
    if origen is None:
        validos = [i for i in range(W, len(f) + 1) if not np.isnan(y[i - W:i]).any()]
        i = validos[-1]
    else:
        i = f.searchsorted(pd.Timestamp(origen))
    entrada = y[i - W:i]
    if np.isnan(entrada).any():
        raise ValueError(f"No hay {W} días observados antes de {f[min(i, len(f) - 1)].date()} en {ruta}")
    o = f[i - 1] + pd.Timedelta(days=1)
    futuras = pd.date_range(o, periods=H)
    esc = entrada.mean() + 1
    x = torch.tensor(entrada / esc, dtype=torch.float32)[None]
    ci = torch.tensor(d["cal"][i - W:i])[None]
    co = torch.tensor(matriz_calendario(futuras))[None]
    r = torch.tensor([prep.idx_ruta[ruta]])
    with torch.no_grad():
        mu, q = redes._salidas(modelo, H, x, ci, co, r)
    real = pd.Series(d["y_obs"], index=f).reindex(futuras).to_numpy()
    return futuras, mu[0].numpy() * esc, q[0].numpy() * esc, real, familia


def _ultimo_origen_valido(prep: Preparador, ruta: str, W: int) -> pd.Timestamp:
    d = prep.datos[ruta]
    f, y = d["fechas"], d["y_in"]
    validos = [i for i in range(W, len(f) + 1) if not np.isnan(y[i - W:i]).any()]
    i = validos[-1]
    return f[i - 1] + pd.Timedelta(days=1)


def predict_demand(ruta: str, ocupacion_obj: float = 0.80, cuantil: float = 0.90, origen=None) -> dict:
    """Retorna pronóstico a 30 días, banda del cuantil alto, despachos de la ruta
    y flota/conductores del corredor (incorporando el sentido de regreso si existe).

    `cuantil`: 0.5 dimensiona con la media; 0.9 con el P90 del modelo. Valores intermedios se
    interpolan linealmente entre media y P90 (aproximación, documentada en el reporte).
    """
    cfg, prep, _, cr, cap_ruta, _ = _recursos()
    _, ruta_reg = fleet._par(ruta)
    tiene_regreso = ruta_reg in prep.rutas
    if origen is None and tiene_regreso:
        origen = min(_ultimo_origen_valido(prep, ruta, cr["ventana"]),
                     _ultimo_origen_valido(prep, ruta_reg, cr["ventana"]))

    fechas, mu, q90, real, familia = pronosticar(ruta, origen)
    tau_modelo = float(cfg["perdida"]["cuantiles"][0])
    peso = float(np.clip((cuantil - 0.5) / (tau_modelo - 0.5), 0.0, 1.0))
    nota_cuantil = None
    if cuantil > tau_modelo:
        nota_cuantil = f"cuantil {cuantil:.2f} acotado al cuantil entrenado ({tau_modelo:.2f})"
    D = mu + peso * (q90 - mu)
    dem_ida = pd.DataFrame({"ruta": ruta, "fecha": fechas, "D": D})

    desp_regreso = None
    if tiene_regreso:
        f_reg, mu_reg, q_reg, _, _ = pronosticar(ruta_reg, origen=fechas[0])
        D_reg = mu_reg + peso * (q_reg - mu_reg)
        dem_reg = pd.DataFrame({"ruta": ruta_reg, "fecha": f_reg, "D": D_reg})
        dem_corr = pd.concat([dem_ida, dem_reg], ignore_index=True)
    else:
        dem_corr = dem_ida

    desp_all, flota = fleet.dimensionar(dem_corr, cfg, cap_ruta, ocupacion_obj)
    desp_ida = desp_all[desp_all.ruta == ruta].sort_values("fecha")
    if tiene_regreso:
        desp_regreso = desp_all[desp_all.ruta == ruta_reg].sort_values("fecha").despachos.tolist()
    flota = flota.sort_values("fecha")

    return {"ruta": ruta, "corredor": fleet._corredor(ruta), "ruta_regreso": ruta_reg if tiene_regreso else None,
            "modelo": familia, "fechas": [x.date().isoformat() for x in fechas],
            "pronostico": mu.round(0).tolist(), "cuantil_alto": q90.round(0).tolist(),
            "demanda_dimensionamiento": D.round(0).tolist(), "real": [None if np.isnan(v) else float(v) for v in real],
            "despachos": desp_ida.despachos.tolist(), "despachos_regreso": desp_regreso,
            "vehiculos": flota.vehiculos.tolist(), "conductores": flota.conductores_dia.tolist(),
            "planta_conductores": int(fleet.planta_conductores(flota, cfg).iloc[0]),
            "capacidad_media": float(cap_ruta[ruta]), "ocupacion_objetivo": ocupacion_obj,
            "cuantil": cuantil, "nota_cuantil": nota_cuantil}
