"""Dimensionamiento de flota y conductores (fleet.py) — preguntas de negocio 1–4.

Todos los parámetros vienen de config.yaml (sección operacion). Falta escribir y justificar la
formulación en el reporte (capacidad, ocupación objetivo, vueltas por vehículo y día,
sentido de regreso, jornada, descansos y ausentismo).
"""


def despachos_requeridos(demanda, capacidad: int, ocupacion_objetivo: float):
    raise NotImplementedError


def vehiculos_requeridos(despachos, tiempo_ciclo_h: float, horas_operacion_dia: float):
    raise NotImplementedError


def conductores_requeridos(vehiculos, horas_operacion_dia: float, cfg_conductores: dict):
    raise NotImplementedError


def sensibilidad(demanda, cfg_operacion: dict, variaciones=(-0.10, 0.10)):
    """Cambio en la flota ante ±10 % de demanda y ante el parámetro operativo más influyente."""
    raise NotImplementedError
