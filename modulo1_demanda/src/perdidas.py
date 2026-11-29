"""Pérdidas para conteos y pérdida cuantílica (Tarea 7). La derivación va en el reporte."""
import numpy as np


def pinball(y: np.ndarray, q_pred: np.ndarray, tau: float) -> float:
    """Pérdida cuantílica media: rho_tau(u) = u * (tau - 1{u < 0}), con u = y - q."""
    u = y - q_pred
    return float(np.mean(np.maximum(tau * u, (tau - 1) * u)))


def poisson_nll(y: np.ndarray, mu: np.ndarray, eps: float = 1e-8) -> float:
    """Log-verosimilitud negativa de Poisson sin el término constante log(y!)."""
    return float(np.mean(mu - y * np.log(mu + eps)))
