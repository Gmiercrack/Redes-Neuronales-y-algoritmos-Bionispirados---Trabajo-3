"""Pérdidas del Módulo 1 (Tarea 7). La derivación va en el reporte.

Pérdida puntual: log-verosimilitud negativa de Poisson (sin log y!), adecuada para conteos:
    l(mu; y) = mu - y log(mu)
Se aplica sobre la serie dividida por la escala de la ventana (cuasi-Poisson): el óptimo sigue
siendo la media condicional, y el gradiente no lo dominan las rutas con más pasajeros.

Pérdida cuantílica (pinball) para el cuantil tau:
    rho_tau(u) = u (tau - 1{u < 0}),  u = y - q
Su minimizador es el cuantil tau de la distribución condicional (equivale a máxima
verosimilitud con una distribución de Laplace asimétrica).
"""
import numpy as np

try:
    import torch
except ImportError:  # las funciones numpy no necesitan torch
    torch = None


def pinball(y, q, tau: float) -> float:
    """Pérdida cuantílica media en numpy (ignora NaN)."""
    u = np.asarray(y) - np.asarray(q)
    return float(np.nanmean(np.maximum(tau * u, (tau - 1) * u)))


def poisson_nll(y, mu, eps: float = 1e-8) -> float:
    mu = np.asarray(mu)
    return float(np.nanmean(mu - np.asarray(y) * np.log(mu + eps)))


def poisson_torch(y, mu, mask, eps: float = 1e-6):
    l = mu - y * torch.log(mu + eps)
    return (l * mask).sum() / mask.sum()


def pinball_torch(y, q, mask, tau: float):
    u = y - q
    l = torch.maximum(tau * u, (tau - 1) * u)
    return (l * mask).sum() / mask.sum()


def mse_torch(y, mu, mask):
    return (((y - mu) ** 2) * mask).sum() / mask.sum()
