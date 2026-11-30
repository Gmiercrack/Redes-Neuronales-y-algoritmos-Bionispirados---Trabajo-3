"""Análisis descriptivo del Módulo 1 (Tarea 3): efectos de calendario y descomposición.

    python -m modulo_1_demanda.src.descriptivo

Efecto de cada variable = mediana de (pasajeros del día / mediana móvil de 28 días centrada),
sobre días observados (sin huecos ni imputaciones). 1.00 = día normal; 1.30 = 30 % más demanda.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from common.plotting import guardar_figura  # noqa: E402
from modulo_1_demanda.src.calendario import variables_calendario  # noqa: E402

NOMBRES = {"05001-05615": "Medellín → Rionegro", "50001-11001": "Villavicencio → Bogotá",
           "11001-50001": "Bogotá → Villavicencio", "66001-63001": "Pereira → Armenia",
           "63001-66001": "Armenia → Pereira"}
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
PROC = RAIZ / "modulo_1_demanda" / "data" / "processed"
FIG = RAIZ / "modulo_1_demanda" / "artifacts" / "figures"
RES = RAIZ / "modulo_1_demanda" / "artifacts"


def preparar(series: pd.DataFrame) -> pd.DataFrame:
    out = []
    for ruta, g in series.groupby("ruta"):
        g = g.set_index("fecha").sort_index()
        cal = variables_calendario(g.index)
        g = g.join(cal.drop(columns="dia_semana"))
        g["nivel"] = g["pasajeros_obs"].rolling(28, center=True, min_periods=14).median()
        g["ratio"] = g["pasajeros_obs"] / g["nivel"]
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


def efectos(d: pd.DataFrame) -> pd.DataFrame:
    obs = d[d["pasajeros_obs"].notna() & d["ratio"].notna()]
    normal = ~(obs.festivo | obs.puente | obs.vispera_puente | obs.semana_santa | obs.fin_de_anio)
    grupos = {f"dow_{DIAS[i]}": normal & (obs.dia_semana == i) for i in range(7)}
    grupos |= {"vispera_puente (vie)": obs.vispera_puente,
               "puente sáb-dom": obs.puente & ~obs.regreso_puente,
               "regreso_puente (lun festivo)": obs.regreso_puente,
               "festivo no lunes": obs.festivo & (obs.dia_semana != 0),
               "semana_santa": obs.semana_santa,
               "fin_de_anio": obs.fin_de_anio}
    filas = []
    for nombre, m in grupos.items():
        for ruta, g in obs[m].groupby("ruta"):
            filas.append({"efecto": nombre, "ruta": ruta, "ratio_mediana": g["ratio"].median(), "n_dias": len(g)})
    return filas and pd.DataFrame(filas).pivot(index="efecto", columns="ruta", values="ratio_mediana")


def figura_efectos(d: pd.DataFrame):
    obs = d[d["pasajeros_obs"].notna() & d["ratio"].notna()]
    normal = ~(obs.festivo | obs.puente | obs.vispera_puente | obs.semana_santa | obs.fin_de_anio)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ruta, g in obs[normal].groupby("ruta"):
        m = g.groupby("dia_semana")["ratio"].median()
        axs[0].plot(DIAS, m.values, marker="o", label=NOMBRES[ruta])
    axs[0].axhline(1, color="k", lw=0.8)
    axs[0].set_title("a) Día de la semana (días sin festivos ni temporadas)", loc="left", fontsize=10)
    axs[0].set_ylabel("pasajeros / mediana móvil 28 d")
    axs[0].legend(fontsize=7)
    cats = [("vispera_puente", "Víspera\npuente"), ("puente", "Puente"), ("regreso_puente", "Lunes\nfestivo"),
            ("semana_santa", "Semana\nSanta"), ("fin_de_anio", "Fin de\naño")]
    rutas = sorted(obs.ruta.unique())
    w = 0.8 / len(rutas)
    for j, ruta in enumerate(rutas):
        g = obs[obs.ruta == ruta]
        vals = [g[g[c]]["ratio"].median() for c, _ in cats]
        axs[1].bar(np.arange(len(cats)) + j * w - 0.4 + w / 2, vals, w, label=NOMBRES[ruta])
    axs[1].set_xticks(range(len(cats)), [l for _, l in cats])
    axs[1].axhline(1, color="k", lw=0.8)
    axs[1].set_title("b) Festivos y temporadas", loc="left", fontsize=10)
    fig.suptitle("Efectos de calendario sobre la demanda (mediana del cociente frente al nivel de 28 días)",
                 fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, FIG, "fig_m1_02_efectos_calendario")


def figura_descomposicion(d: pd.DataFrame, ruta: str = "66001-63001"):
    """STL semanal sobre 2021-2023 (tramo continuo) y perfil anual medio."""
    from statsmodels.tsa.seasonal import STL
    g = d[(d.ruta == ruta)].set_index("fecha")["pasajeros"]
    tramo = g["2021-01-01":"2023-12-31"].interpolate(limit=7)
    stl = STL(np.log1p(tramo), period=7, robust=True).fit()
    anual = (np.expm1(stl.trend) / np.expm1(stl.trend).rolling(365, center=True, min_periods=180).mean())
    fig, axs = plt.subplots(4, 1, figsize=(11, 8.5), sharex=False)
    axs[0].plot(tramo.index, tramo, lw=0.5); axs[0].set_title("Serie observada (pasajeros/día)", loc="left", fontsize=9)
    axs[1].plot(tramo.index, np.expm1(stl.trend)); axs[1].set_title("Tendencia (STL, escala original)", loc="left", fontsize=9)
    axs[2].plot(tramo.index[-70:], np.exp(stl.seasonal[-70:]), marker=".")
    axs[2].set_title("Estacionalidad semanal (factor multiplicativo, últimas 10 semanas)", loc="left", fontsize=9)
    perfil = anual.groupby(anual.index.dayofyear).mean().rolling(7, center=True, min_periods=1).mean()
    axs[3].plot(perfil.index, perfil.values); axs[3].axhline(1, color="k", lw=0.8)
    axs[3].set_title("Estacionalidad anual (tendencia / media móvil de 365 d, promedio por día del año)", loc="left", fontsize=9)
    axs[3].set_xlabel("día del año")
    fig.suptitle(f"Descomposición de {NOMBRES[ruta]} ({ruta}), 2021–2023", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, FIG, "fig_m1_03_descomposicion")


def main():
    s = pd.read_parquet(PROC / "series_ruta_dia.parquet")
    d = preparar(s)
    ef = efectos(d)
    ef.columns = [NOMBRES.get(c, c) for c in ef.columns]
    ef.round(2).to_csv(RES / "efectos_calendario.csv")
    print(ef.round(2).to_string())
    anual = (d[d.pasajeros_obs.notna()].assign(anio=lambda x: x.fecha.dt.year)
               .groupby(["ruta", "anio"])["pasajeros_obs"].mean().unstack().round(0))
    anual.to_csv(RES / "media_diaria_por_anio.csv")
    print("\nMedia diaria por año:\n", anual.to_string())
    print(figura_efectos(d)); print(figura_descomposicion(d))


if __name__ == "__main__":
    main()
