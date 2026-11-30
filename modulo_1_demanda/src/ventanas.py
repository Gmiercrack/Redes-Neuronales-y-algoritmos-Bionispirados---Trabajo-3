"""Preparación común para todos los modelos del Módulo 1 (mismos datos y particiones).

Esquema de pronóstico directo: en el origen t se conocen los pasajeros hasta t-1 y se
pronostican los días t, ..., t+H-1 (H = 30). Las únicas variables del futuro que entran son
de calendario, conocidas con años de anticipación.

Particiones (por fecha del último día objetivo, sin solaparse en los objetivos):
- entrenamiento: objetivos hasta `fin_entrenamiento`
- validación:    objetivos en (fin_entrenamiento, fin_validacion]  -> parada temprana y búsqueda
- prueba:        orígenes rodantes en 2025, cada `paso_origen` días (2024 no existe en la fuente)
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from modulo_1_demanda.src.calendario import variables_calendario

RAIZ = Path(__file__).resolve().parents[2]
COLS_CAL = ["festivo", "puente", "vispera_puente", "regreso_puente", "semana_santa", "fin_de_anio"]


def cargar_series(cfg: dict) -> pd.DataFrame:
    s = pd.read_parquet(RAIZ / cfg["datos"]["archivo_procesado"])
    return s.sort_values(["ruta", "fecha"]).reset_index(drop=True)


def matriz_calendario(fechas: pd.DatetimeIndex) -> np.ndarray:
    """Variables exógenas por día: día de la semana (one-hot), festivos/temporadas y ciclo anual."""
    cal = variables_calendario(fechas)
    dow = np.eye(7)[cal["dia_semana"].to_numpy()]
    banderas = cal[COLS_CAL].to_numpy(dtype=float)
    doy = 2 * np.pi * cal["dia_del_anio"].to_numpy() / 365.25
    return np.column_stack([dow, banderas, np.sin(doy), np.cos(doy)]).astype(np.float32)


N_CAL = 7 + len(COLS_CAL) + 2


@dataclass
class Ventanas:
    x: np.ndarray        # (n, W) pasajeros pasados / escala
    cal_in: np.ndarray   # (n, W, N_CAL) calendario de los días pasados
    cal_out: np.ndarray  # (n, H, N_CAL) calendario de los días a pronosticar
    ruta: np.ndarray     # (n,) índice de ruta
    y: np.ndarray        # (n, H) pasajeros observados (NaN si no se observó)
    escala: np.ndarray   # (n,) media de la ventana de entrada (+1)
    origen: np.ndarray   # (n,) fecha del primer día pronosticado

    def __len__(self):
        return len(self.x)


class Preparador:
    """Construye ventanas por ruta. Una sola instancia para todos los modelos del módulo."""

    def __init__(self, series: pd.DataFrame, horizonte: int = 30):
        self.H = horizonte
        self.rutas = sorted(series["ruta"].unique())
        self.idx_ruta = {r: i for i, r in enumerate(self.rutas)}
        self.datos = {}
        for r, g in series.groupby("ruta"):
            g = g.set_index("fecha").sort_index()
            fechas = pd.date_range(g.index.min(), g.index.max(), freq="D")
            g = g.reindex(fechas)
            self.datos[r] = {
                "fechas": fechas,
                "y_in": g["pasajeros"].to_numpy(float),       # entrada: con huecos cortos imputados
                "y_obs": g["pasajeros_obs"].to_numpy(float),  # objetivo: solo lo observado
                "cal": matriz_calendario(fechas),
            }

    def ventanas(self, W: int, desde_origen, hasta_origen, paso: int = 1, min_obs: float = 0.8) -> Ventanas:
        """Ventanas con origen en [desde_origen, hasta_origen]. Se descartan las que tienen huecos en
        la entrada o menos de `min_obs` de los días objetivo observados."""
        desde_origen, hasta_origen = pd.Timestamp(desde_origen), pd.Timestamp(hasta_origen)
        out = {k: [] for k in ("x", "cal_in", "cal_out", "ruta", "y", "escala", "origen")}
        for r in self.rutas:
            d = self.datos[r]
            f = d["fechas"]
            i0 = max(W, f.searchsorted(desde_origen))
            i1 = min(len(f) - self.H, f.searchsorted(hasta_origen, side="right") - 1)
            for i in range(i0, i1 + 1, paso):
                entrada = d["y_in"][i - W:i]
                objetivo = d["y_obs"][i:i + self.H]
                if np.isnan(entrada).any() or np.isfinite(objetivo).mean() < min_obs:
                    continue
                esc = entrada.mean() + 1.0
                out["x"].append(entrada / esc)
                out["cal_in"].append(d["cal"][i - W:i])
                out["cal_out"].append(d["cal"][i:i + self.H])
                out["ruta"].append(self.idx_ruta[r])
                out["y"].append(objetivo)
                out["escala"].append(esc)
                out["origen"].append(f[i])
        return Ventanas(
            x=np.asarray(out["x"], np.float32).reshape(-1, W),
            cal_in=np.asarray(out["cal_in"], np.float32).reshape(-1, W, N_CAL),
            cal_out=np.asarray(out["cal_out"], np.float32).reshape(-1, self.H, N_CAL),
            ruta=np.asarray(out["ruta"], np.int64),
            y=np.asarray(out["y"], np.float32).reshape(-1, self.H),
            escala=np.asarray(out["escala"], np.float32),
            origen=np.asarray(out["origen"], dtype="datetime64[ns]"),
        )

    def particiones(self, cfg: dict, W: int):
        p = cfg["particion"]
        H = self.H
        fin_ent = pd.Timestamp(p["fin_entrenamiento"])
        fin_val = pd.Timestamp(p["fin_validacion"])
        ent = self.ventanas(W, "2000-01-01", fin_ent - pd.Timedelta(days=H - 1), paso=1)
        val = self.ventanas(W, fin_ent + pd.Timedelta(days=1), fin_val - pd.Timedelta(days=H - 1), paso=1)
        prueba = self.ventanas(W, p["prueba_desde"], p["prueba_hasta"], paso=p["paso_origen"], min_obs=0.5)
        return ent, val, prueba

    def escala_mase(self, cfg: dict, periodo: int = 7) -> dict:
        """MAE del ingenuo estacional a 1 paso en el periodo de entrenamiento+validación, por ruta."""
        fin = pd.Timestamp(cfg["particion"]["fin_validacion"])
        esc = {}
        for r, d in self.datos.items():
            y = d["y_obs"][d["fechas"] <= fin]
            dif = np.abs(y[periodo:] - y[:-periodo])
            esc[r] = float(np.nanmean(dif))
        return esc
