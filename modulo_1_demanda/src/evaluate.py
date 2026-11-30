"""Métricas del Módulo 1 (Tarea 8), calculadas sobre los días observados de las ventanas de prueba.

    MAE   = mean |y - yhat|
    RMSE  = sqrt(mean (y - yhat)^2)
    MASE  = MAE / MAE del ingenuo estacional (lag 7) a un paso en entrenamiento+validación (por ruta)
    Cobertura(tau) = fracción de días con y <= q_tau   (ideal: tau)
    Pinball(tau)   = mean rho_tau(y - q_tau)
"""
import numpy as np
import pandas as pd

from modulo_1_demanda.src.perdidas import pinball

BLOQUES_HORIZONTE = {"1-7": (0, 7), "8-14": (7, 14), "15-30": (14, 30)}


def metricas(y, mu, q, tau: float, escala_mase: float | None = None) -> dict:
    m = np.isfinite(y) & np.isfinite(mu)
    e = y[m] - mu[m]
    out = {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2)))}
    if escala_mase:
        out["MASE"] = out["MAE"] / escala_mase
    if q is not None:
        out["cobertura"] = float(np.mean(y[m] <= q[m]))
        out["pinball"] = pinball(y[m], q[m], tau)
    return out


def tabla_metricas(nombre: str, v, mu, q, rutas: list, escala_mase: dict, tau: float) -> pd.DataFrame:
    """Métricas por ruta y agregadas. El MASE agregado es la media del MASE por ruta."""
    filas = []
    for r, ruta in enumerate(rutas):
        m = v.ruta == r
        filas.append({"modelo": nombre, "ruta": ruta,
                      **metricas(v.y[m], mu[m], None if q is None else q[m], tau, escala_mase[ruta])})
    df = pd.DataFrame(filas)
    agg = metricas(v.y, mu, q, tau)
    agg["MASE"] = df["MASE"].mean()
    return pd.concat([df, pd.DataFrame([{"modelo": nombre, "ruta": "TODAS", **agg}])], ignore_index=True)


def error_por_horizonte(v, mu, rutas, escala_mase) -> np.ndarray:
    """MASE medio (sobre rutas) para cada día del horizonte 1..H."""
    H = v.y.shape[1]
    out = np.zeros(H)
    for h in range(H):
        vals = []
        for r, ruta in enumerate(rutas):
            m = v.ruta == r
            e = np.abs(v.y[m, h] - mu[m, h])
            vals.append(np.nanmean(e) / escala_mase[ruta])
        out[h] = np.mean(vals)
    return out


def por_bloques(curva: np.ndarray) -> dict:
    return {b: float(curva[i:j].mean()) for b, (i, j) in BLOQUES_HORIZONTE.items()}
