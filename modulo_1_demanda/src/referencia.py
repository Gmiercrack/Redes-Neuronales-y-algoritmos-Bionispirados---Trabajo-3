"""Modelos de referencia (Tarea 5), evaluados sobre las mismas ventanas que las redes.

1. Ingenuo estacional: repite la última semana observada.
   Cuantil alto: pronóstico x (1 + cuantil tau de los errores relativos del ingenuo en
   entrenamiento, por ruta y horizonte).
2. SARIMA(1,0,1)(1,1,1)_7 sobre log(1 + y), con las variables de calendario como exógenas.
   Los parámetros se estiman con datos hasta `fin_validacion` (lo mismo que ven las redes). En
   cada origen de prueba se filtra la serie hasta t-1 con esos parámetros fijos (sin reestimar) y
   se pronostica a 30 días. El modelo de espacio de estados maneja los NaN de 2024.
   Cuantil alto: exp(m + z_tau * se) - 1 (cuantil de una normal en escala log).
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from modulo_1_demanda.src.ventanas import COLS_CAL, Preparador, Ventanas


def ingenuo_estacional(v: Ventanas, periodo: int = 7) -> np.ndarray:
    ult = v.x[:, -periodo:] * v.escala[:, None]
    reps = int(np.ceil(v.y.shape[1] / periodo))
    return np.tile(ult, (1, reps))[:, :v.y.shape[1]]


def ajustar_cuantil_ingenuo(ent: Ventanas, tau: float, n_rutas: int, periodo: int = 7) -> np.ndarray:
    """Factor (n_rutas, H) tal que q = ingenuo * factor."""
    pred = ingenuo_estacional(ent, periodo)
    rel = ent.y / np.maximum(pred, 1.0)
    fac = np.ones((n_rutas, ent.y.shape[1]))
    for r in range(n_rutas):
        m = ent.ruta == r
        if m.any():
            fac[r] = np.nanquantile(rel[m], tau, axis=0)
    return fac


def _exog(prep: Preparador, ruta: str) -> pd.DataFrame:
    cal = prep.datos[ruta]["cal"]
    # columnas 7..12 son las banderas de calendario (ver ventanas.matriz_calendario)
    return pd.DataFrame(cal[:, 7:7 + len(COLS_CAL)], index=prep.datos[ruta]["fechas"], columns=COLS_CAL)


def sarima(prep: Preparador, prueba: Ventanas, fin_ajuste, tau: float, orden=(1, 0, 1), estacional=(1, 1, 1, 7)):
    """Devuelve (mu, q, info) alineados con `prueba`."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    H = prueba.y.shape[1]
    mu = np.full(prueba.y.shape, np.nan)
    q = np.full(prueba.y.shape, np.nan)
    z = norm.ppf(tau)
    info = {}
    for r, ruta in enumerate(prep.rutas):
        d = prep.datos[ruta]
        y = pd.Series(np.log1p(d["y_in"]), index=d["fechas"])
        X = _exog(prep, ruta)
        hasta = pd.Timestamp(fin_ajuste)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = SARIMAX(y[:hasta], exog=X[:hasta], order=orden, seasonal_order=estacional)
            res = mod.fit(disp=False, maxiter=200)
        info[ruta] = {"aic": float(res.aic), "n_parametros": int(len(res.params))}
        for i in np.where(prueba.ruta == r)[0]:
            t = pd.Timestamp(prueba.origen[i])
            antes = t - pd.Timedelta(days=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res_t = res.apply(y[:antes], exog=X[:antes])
                fc = res_t.get_forecast(H, exog=X[t:t + pd.Timedelta(days=H - 1)])
            m = fc.predicted_mean.to_numpy()
            se = np.sqrt(fc.var_pred_mean.to_numpy())
            mu[i] = np.expm1(m)
            q[i] = np.expm1(m + z * se)
    return mu, q, info
