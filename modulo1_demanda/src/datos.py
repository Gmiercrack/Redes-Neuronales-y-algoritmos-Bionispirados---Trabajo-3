"""Carga de datos y construcción de las series pasajeros por ruta y por día (Tarea 2)."""
from pathlib import Path

import pandas as pd


def cargar_crudos(ruta: Path) -> pd.DataFrame:
    """Lee el archivo descargado de datos.gov.co y normaliza los nombres de columna."""
    raise NotImplementedError


def construir_series(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega los registros a pasajeros por (ruta, fecha).

    Pendiente de decidir y documentar en el reporte:
    - definición de ruta (origen-destino con DIVIPOLA; el sentido de regreso es otra serie)
    - qué hacer con los días sin registros (¿0 real o dato faltante?)
    - detección y tratamiento de anómalos (p. ej. despachos con 0 pasajeros)
    """
    raise NotImplementedError


def guardar_procesado(series: pd.DataFrame, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    series.to_parquet(ruta, index=False)
