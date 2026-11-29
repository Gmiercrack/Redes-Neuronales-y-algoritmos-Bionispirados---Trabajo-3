"""Figuras del Módulo 1, regenerables desde los resultados guardados en results/ y models/."""
from pathlib import Path

DIR_FIGURAS = Path(__file__).resolve().parents[1] / "artifacts" / "figures"


def generar_todas():
    """Series, descomposición, pronóstico vs. real con banda P90, error por horizonte,
    flota y conductores, sensibilidad, arquitectura, curvas de aprendizaje,
    búsqueda de hiperparámetros y boxplots de 30 semillas."""
    raise NotImplementedError
