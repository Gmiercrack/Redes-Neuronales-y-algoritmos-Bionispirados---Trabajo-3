"""Variables exógenas de calendario (Tarea 4).

Todas son conocidas con años de anticipación, así que cumplen la regla de los 30 días.

Fuente primaria de los festivos: Ley 51 de 1983 ("Ley Emiliani"), art. 1, Congreso de Colombia.
- Fijos: 1 ene, 1 may, 20 jul, 7 ago, 8 dic, 25 dic, Jueves y Viernes Santo.
- Trasladables al lunes siguiente (también si caen en domingo): 6 ene, 19 mar, 29 jun, 15 ago,
  12 oct, 1 nov, 11 nov, Ascensión del Señor, Corpus Christi y Sagrado Corazón.
Las fechas móviles se calculan desde el Domingo de Pascua (computus gregoriano):
Ascensión = Pascua + 39 días, Corpus Christi = Pascua + 60, Sagrado Corazón = Pascua + 68,
y luego se trasladan al lunes según la ley.

Uso:
    python -m modulo_1_demanda.src.calendario 2020 2027    # escribe data/external/festivos_colombia.csv
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
ARCHIVO = RAIZ / "modulo_1_demanda" / "data" / "external" / "festivos_colombia.csv"


def pascua(anio: int) -> date:
    """Domingo de Pascua (algoritmo anónimo gregoriano / Meeus-Jones-Butcher)."""
    a = anio % 19
    b, c = divmod(anio, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes = (h + l - 7 * m + 114) // 31
    dia = ((h + l - 7 * m + 114) % 31) + 1
    return date(anio, mes, dia)


def _al_lunes(d: date) -> date:
    return d + timedelta(days=(7 - d.weekday()) % 7)


def festivos(anio: int) -> pd.DataFrame:
    p = pascua(anio)
    fijos = {date(anio, 1, 1): "Año Nuevo", date(anio, 5, 1): "Día del Trabajo",
             date(anio, 7, 20): "Independencia", date(anio, 8, 7): "Batalla de Boyacá",
             date(anio, 12, 8): "Inmaculada Concepción", date(anio, 12, 25): "Navidad",
             p - timedelta(days=3): "Jueves Santo", p - timedelta(days=2): "Viernes Santo"}
    trasladables = {date(anio, 1, 6): "Reyes Magos", date(anio, 3, 19): "San José",
                    date(anio, 6, 29): "San Pedro y San Pablo", date(anio, 8, 15): "Asunción",
                    date(anio, 10, 12): "Día de la Raza", date(anio, 11, 1): "Todos los Santos",
                    date(anio, 11, 11): "Independencia de Cartagena",
                    p + timedelta(days=39): "Ascensión del Señor",
                    p + timedelta(days=60): "Corpus Christi",
                    p + timedelta(days=68): "Sagrado Corazón"}
    filas = [(d, n, False) for d, n in fijos.items()]
    filas += [(_al_lunes(d), n, _al_lunes(d) != d) for d, n in trasladables.items()]
    df = pd.DataFrame(filas, columns=["fecha", "festivo", "trasladado"])
    df["fecha"] = pd.to_datetime(df["fecha"])
    return df.sort_values("fecha").reset_index(drop=True)


def tabla_festivos(desde: int, hasta: int) -> pd.DataFrame:
    return pd.concat([festivos(a) for a in range(desde, hasta + 1)], ignore_index=True)


def variables_calendario(fechas: pd.DatetimeIndex, fest: pd.DataFrame | None = None) -> pd.DataFrame:
    """Variables por día. Todas dependen solo de la fecha (conocidas con anticipación)."""
    fechas = pd.DatetimeIndex(fechas)
    if fest is None:
        fest = tabla_festivos(fechas.min().year - 1, fechas.max().year + 1)
    es_fest = fechas.isin(fest["fecha"])
    df = pd.DataFrame(index=fechas)
    df["dia_semana"] = fechas.dayofweek
    df["festivo"] = es_fest
    # Puente: festivo en lunes -> sábado, domingo y lunes. Víspera = viernes antes; regreso = el lunes festivo.
    lunes_fest = fechas[es_fest & (fechas.dayofweek == 0)]
    puente = set()
    for l in lunes_fest:
        puente.update([l - pd.Timedelta(days=2), l - pd.Timedelta(days=1), l])
    df["puente"] = fechas.isin(list(puente))
    df["vispera_puente"] = fechas.isin([l - pd.Timedelta(days=3) for l in lunes_fest])
    df["regreso_puente"] = fechas.isin(lunes_fest)
    # Semana Santa: Domingo de Ramos (Pascua - 7) a Domingo de Pascua.
    ss = set()
    for a in range(fechas.min().year, fechas.max().year + 1):
        p = pd.Timestamp(pascua(a))
        ss.update(pd.date_range(p - pd.Timedelta(days=7), p))
    df["semana_santa"] = fechas.isin(list(ss))
    # Fin de año: 15 dic - 10 ene (definición operativa; documentarla en el reporte).
    md = fechas.month * 100 + fechas.day
    df["fin_de_anio"] = (md >= 1215) | (md <= 110)
    df["dia_del_anio"] = fechas.dayofyear
    return df


if __name__ == "__main__":
    desde, hasta = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (2020, 2027)
    t = tabla_festivos(desde, hasta)
    ARCHIVO.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(ARCHIVO, index=False)
    print(f"{len(t)} festivos {desde}-{hasta} -> {ARCHIVO}")
