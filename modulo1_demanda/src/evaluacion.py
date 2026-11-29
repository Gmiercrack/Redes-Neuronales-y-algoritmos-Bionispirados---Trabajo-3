"""Evaluación con origen rodante y métricas (Tarea 8)."""
import numpy as np

BLOQUES_HORIZONTE = {"1-7": (0, 7), "8-14": (7, 14), "15-30": (14, 30)}


def mae(y, yhat):
    return float(np.mean(np.abs(y - yhat)))


def rmse(y, yhat):
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mase(y, yhat, y_entrenamiento, periodo: int = 7):
    """MAE escalado por el MAE in-sample del ingenuo estacional de periodo `periodo`."""
    escala = np.mean(np.abs(y_entrenamiento[periodo:] - y_entrenamiento[:-periodo]))
    return float(mae(y, yhat) / escala)


def cobertura(y, q_alto):
    """Fracción de observaciones por debajo del cuantil alto (se espera cerca de tau)."""
    return float(np.mean(y <= q_alto))


def origenes_rodantes(n: int, horizonte: int, n_origenes: int, paso: int):
    """Índices (fin_entrenamiento, fin_prueba) de cada origen, del más antiguo al más reciente."""
    cortes = []
    for k in range(n_origenes, 0, -1):
        fin_prueba = n - (k - 1) * paso
        fin_entrenamiento = fin_prueba - horizonte
        cortes.append((fin_entrenamiento, fin_prueba))
    return cortes
