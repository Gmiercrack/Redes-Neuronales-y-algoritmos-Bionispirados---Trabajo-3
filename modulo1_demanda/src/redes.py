"""Redes neuronales del Módulo 1 (Tarea 6): MLP con ventanas de rezagos y una arquitectura secuencial.

Salidas: el pronóstico puntual y al menos un cuantil alto (P90) para los 30 días del horizonte.
"""


def construir_mlp(ventana: int, horizonte: int, capas: int, unidades: int, dropout: float, n_cuantiles: int):
    raise NotImplementedError


def construir_secuencial(tipo: str, ventana: int, horizonte: int, capas: int, unidades: int,
                         dropout: float, n_cuantiles: int):
    """tipo in {"lstm", "gru", "conv1d"}."""
    raise NotImplementedError


def entrenar(modelo, datos_entrenamiento, datos_validacion, cfg: dict, semilla: int):
    """Entrena con parada temprana y devuelve el historial de pérdida (para las curvas de aprendizaje)."""
    raise NotImplementedError
