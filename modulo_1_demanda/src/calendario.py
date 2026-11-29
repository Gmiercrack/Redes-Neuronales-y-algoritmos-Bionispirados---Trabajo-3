"""Variables exógenas de calendario (Tarea 4).

Regla: solo variables conocidas con 30 días de anticipación (día de la semana, festivos,
puentes, Semana Santa, temporadas escolares, fin de año). Los archivos fuente van en
data/external/ y deben citar su fuente primaria.
"""
import pandas as pd


def variables_calendario(fechas: pd.DatetimeIndex) -> pd.DataFrame:
    raise NotImplementedError
