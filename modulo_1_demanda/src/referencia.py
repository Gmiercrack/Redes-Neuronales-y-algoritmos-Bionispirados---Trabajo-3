"""Modelos de referencia (Tarea 5)."""
import numpy as np


def ingenuo_estacional(y: np.ndarray, horizonte: int, periodo: int = 7) -> np.ndarray:
    """Repite el último ciclo estacional observado (mismo día de la semana anterior)."""
    ultimo_ciclo = y[-periodo:]
    reps = int(np.ceil(horizonte / periodo))
    return np.tile(ultimo_ciclo, reps)[:horizonte]


def ajustar_estadistico(y, exog=None, tipo: str = "sarima"):
    """SARIMA, suavizamiento exponencial o regresión lineal con rezagos y calendario."""
    raise NotImplementedError
