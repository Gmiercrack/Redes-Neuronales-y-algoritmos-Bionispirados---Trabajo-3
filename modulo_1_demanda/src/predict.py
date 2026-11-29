"""Contrato de inferencia para la app: carga modelos de artifacts/ sin reentrenar."""


def predict_demand(ruta: str, ocupacion_obj: float = 0.80, cuantil: float = 0.90) -> dict:
    """Retorna pronóstico a 30 días, banda del cuantil, flota y conductores diarios.

    Formato de salida (propuesto):
    {"ruta": str, "fechas": [...], "pronostico": [...], "cuantil_alto": [...],
     "despachos": [...], "vehiculos": [...], "conductores": [...]}
    """
    raise NotImplementedError
