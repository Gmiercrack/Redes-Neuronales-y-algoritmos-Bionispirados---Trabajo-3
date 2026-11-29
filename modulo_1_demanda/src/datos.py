"""Datos del Módulo 1: descarga desde la API de datos.gov.co y construcción de las series
pasajeros por ruta y por día (Tarea 2).

Conjunto: Superintendencia de Transporte, "Operación de pasajeros y despacho de vehículos en la
modalidad de transporte de pasajeros por carretera", datos.gov.co, identificador eh75-8ah6.
El conjunto completo tiene ~49 millones de filas; aquí solo se descargan las rutas del config.

Uso (desde la raíz del repo):
    python -m modulo_1_demanda.src.datos --top 30          # ranking de rutas por pasajeros
    python -m modulo_1_demanda.src.datos --descargar       # baja rutas del config y arma las series

Decisiones (documentarlas en el reporte):
- Solo registros con tipo_despacho = ORIGEN. Los de TRANSITO son pasajeros que suben en terminales
  intermedias de la ruta y contarían de nuevo el mismo despacho.
- Ruta = par (municipio_origen_ruta, municipio_destino_ruta) en DIVIPOLA. El regreso es otra serie.
- Días sin registros: se marcan (dia_sin_registro) y se imputan según `datos.imputacion`.
- Anómalos: se marcan, no se borran (los picos de festivos son demanda real).
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://www.datos.gov.co/resource/eh75-8ah6.csv"
RAIZ = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- descarga
def _get_csv(params: dict, timeout: int = 300) -> pd.DataFrame:
    import requests
    r = requests.get(API, params=params, timeout=timeout)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), dtype=str)


def top_rutas(n: int = 30, tipo: str = "ORIGEN") -> pd.DataFrame:
    """Ranking de rutas por pasajeros totales (agregado en el servidor)."""
    df = _get_csv({
        "$select": "municipio_origen_ruta,municipio_destino_ruta,sum(pasajeros),sum(despachos),"
                   "min(fecha_despacho),max(fecha_despacho)",
        "$where": f"tipo_despacho='{tipo}'",
        "$group": "municipio_origen_ruta,municipio_destino_ruta",
        "$order": "sum(pasajeros) DESC",
        "$limit": n,
    })
    df.columns = ["origen", "destino", "pasajeros", "despachos", "desde", "hasta"]
    for c in ("pasajeros", "despachos"):
        df[c] = pd.to_numeric(df[c])
    return df


def descargar_ruta(origen: str, destino: str, tipo: str = "ORIGEN", lote: int = 50_000) -> pd.DataFrame:
    """Descarga todos los registros crudos de una ruta, paginando."""
    where = (f"municipio_origen_ruta='{origen}' AND municipio_destino_ruta='{destino}' "
             f"AND tipo_despacho='{tipo}'")
    partes, offset = [], 0
    while True:
        df = _get_csv({"$where": where, "$limit": lote, "$offset": offset, "$order": ":id"})
        if df.empty:
            break
        partes.append(df)
        offset += lote
        print(f"  {origen}->{destino}: {offset if len(df) == lote else offset - lote + len(df)} filas", flush=True)
        if len(df) < lote:
            break
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()


# --------------------------------------------------------------------------- limpieza
def normalizar(df: pd.DataFrame) -> pd.DataFrame:
    """Tipos correctos y nombres cortos. Mantiene terminal, clase, nivel y hora para el EDA."""
    df = df.rename(columns=str.lower).copy()
    out = pd.DataFrame({
        "origen": df["municipio_origen_ruta"].str.zfill(5),
        "destino": df["municipio_destino_ruta"].str.zfill(5),
        "fecha": pd.to_datetime(df["fecha_despacho"], errors="coerce", dayfirst=False).dt.normalize(),
        "hora": pd.to_numeric(df.get("hora_despacho"), errors="coerce"),
        "terminal": df.get("terminal"),
        "clase_vehiculo": df.get("clase_vehiculo"),
        "nivel_servicio": df.get("nivel_servicio"),
        "despachos": pd.to_numeric(df["despachos"], errors="coerce"),
        "pasajeros": pd.to_numeric(df["pasajeros"], errors="coerce"),
    })
    out["ruta"] = out["origen"] + "-" + out["destino"]
    return out


def marcar_anomalos_registro(df: pd.DataFrame, max_pas_por_despacho: float = 60) -> pd.DataFrame:
    """Marca registros sospechosos (no los borra).

    - despacho_vacio: despachos > 0 y pasajeros = 0
    - pasajeros_sin_despacho: pasajeros > 0 y despachos = 0
    - sobreocupacion: pasajeros / despachos > max_pas_por_despacho (umbral en el config; citar la
      capacidad real de las clases de vehículo antes de fijarlo)
    """
    df = df.copy()
    df["despacho_vacio"] = (df["despachos"] > 0) & (df["pasajeros"] == 0)
    df["pasajeros_sin_despacho"] = (df["pasajeros"] > 0) & (df["despachos"] == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = df["pasajeros"] / df["despachos"].replace(0, np.nan)
    df["sobreocupacion"] = ratio > max_pas_por_despacho
    return df


def construir_series(df: pd.DataFrame, imputacion: str = "estacional", z_umbral: float = 4.0) -> pd.DataFrame:
    """Agrega a (ruta, fecha), completa el calendario diario y marca días anómalos.

    imputacion: 'estacional' (mismo día de la semana anterior), 'cero' o 'ninguna'.
    Días anómalos: |z robusto| > z_umbral sobre el residuo frente a la mediana móvil semanal.
    """
    g = (df.groupby(["ruta", "origen", "destino", "fecha"], as_index=False)
           .agg(pasajeros=("pasajeros", "sum"), despachos=("despachos", "sum"),
                n_registros=("pasajeros", "size"),
                n_despachos_vacios=("despacho_vacio", "sum"),
                n_sobreocupacion=("sobreocupacion", "sum")))

    series = []
    for ruta, s in g.groupby("ruta"):
        s = s.set_index("fecha").sort_index()
        idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
        s = s.reindex(idx)
        s.index.name = "fecha"
        s[["ruta", "origen", "destino"]] = s[["ruta", "origen", "destino"]].ffill().bfill()
        s["dia_sin_registro"] = s["n_registros"].isna()
        s[["n_registros", "n_despachos_vacios", "n_sobreocupacion"]] = (
            s[["n_registros", "n_despachos_vacios", "n_sobreocupacion"]].fillna(0).astype(int))

        s["pasajeros_obs"] = s["pasajeros"]
        if imputacion == "cero":
            s["pasajeros"] = s["pasajeros"].fillna(0)
            s["despachos"] = s["despachos"].fillna(0)
        elif imputacion == "estacional":
            for _ in range(8):  # rellena huecos de hasta 8 semanas con el mismo día de la semana anterior
                s["pasajeros"] = s["pasajeros"].fillna(s["pasajeros"].shift(7))
                s["despachos"] = s["despachos"].fillna(s["despachos"].shift(7))

        med = s["pasajeros"].rolling(7, center=True, min_periods=4).median()
        resid = s["pasajeros"] - med
        mad = (resid - resid.median()).abs().rolling(56, center=True, min_periods=14).median()
        s["z_robusto"] = 0.6745 * resid / mad.replace(0, np.nan)
        s["dia_anomalo"] = s["z_robusto"].abs() > z_umbral
        series.append(s.reset_index())

    out = pd.concat(series, ignore_index=True)
    out["dia_semana"] = out["fecha"].dt.dayofweek
    return out


def resumen(crudos: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """Tabla por ruta para el reporte: periodo, registros, faltantes y anómalos."""
    r1 = crudos.groupby("ruta").agg(registros=("pasajeros", "size"),
                                    despachos_vacios=("despacho_vacio", "sum"),
                                    sobreocupacion=("sobreocupacion", "sum"))
    r2 = series.groupby("ruta").agg(desde=("fecha", "min"), hasta=("fecha", "max"), dias=("fecha", "size"),
                                    dias_sin_registro=("dia_sin_registro", "sum"),
                                    dias_anomalos=("dia_anomalo", "sum"),
                                    pasajeros_dia_media=("pasajeros_obs", "mean"))
    return r1.join(r2)


# --------------------------------------------------------------------------- CLI
def _rutas_config(cfg: dict) -> list[tuple[str, str]]:
    rutas = []
    for r in cfg["datos"]["rutas"]:
        o, d = str(r["origen"]).zfill(5), str(r["destino"]).zfill(5)
        rutas.append((o, d))
        if cfg["datos"].get("incluir_regreso", True) and (d, o) not in rutas:
            rutas.append((d, o))
    return rutas


def main(argv=None):
    sys.path.insert(0, str(RAIZ))
    from common.utils import cargar_config

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=RAIZ / "modulo_1_demanda" / "config.yaml")
    p.add_argument("--top", type=int, default=0, help="Muestra el ranking de las N rutas con más pasajeros")
    p.add_argument("--descargar", action="store_true", help="Descarga las rutas del config")
    a = p.parse_args(argv)
    cfg = cargar_config(a.config)
    dcfg = cfg["datos"]

    if a.top:
        t = top_rutas(a.top)
        print(t.to_string(index=False))
        destino = RAIZ / "modulo_1_demanda" / "data" / "processed" / "top_rutas.csv"
        t.to_csv(destino, index=False)
        print(f"\nGuardado en {destino}")

    if a.descargar:
        crudo_path = RAIZ / dcfg["archivo_crudo"]
        crudo_path.parent.mkdir(parents=True, exist_ok=True)
        partes = [descargar_ruta(o, d) for o, d in _rutas_config(cfg)]
        crudos = pd.concat([x for x in partes if not x.empty], ignore_index=True)
        crudos.to_csv(crudo_path, index=False)

        crudos = marcar_anomalos_registro(normalizar(crudos), dcfg.get("max_pasajeros_por_despacho", 60))
        series = construir_series(crudos, dcfg.get("imputacion", "estacional"), dcfg.get("z_anomalo", 4.0))
        proc = RAIZ / dcfg["archivo_procesado"]
        proc.parent.mkdir(parents=True, exist_ok=True)
        series.to_parquet(proc, index=False)
        crudos.to_parquet(proc.with_name("registros_rutas.parquet"), index=False)
        res = resumen(crudos, series)
        res.to_csv(proc.with_name("resumen_rutas.csv"))
        print(res.to_string())
        print(f"\nSeries: {proc}")


if __name__ == "__main__":
    main()
