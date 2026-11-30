"""Figuras del Módulo 1, regenerables desde artifacts/ sin reentrenar:

    python run_experiment.py --module 1 --set etapa=figuras
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.plotting import guardar_figura
from modulo_1_demanda.src.descriptivo import NOMBRES
from modulo_1_demanda.src.ventanas import Preparador, cargar_series

RAIZ = Path(__file__).resolve().parents[2]
COLORES = {"Ingenuo estacional": "#9e9e9e", "SARIMA": "#e07b39", "MLP": "#2e86c1", "GRU": "#8e44ad"}


def _color(nombre):
    return next((c for k, c in COLORES.items() if nombre.startswith(k)), "k")


def fig_busqueda(d, fig_dir):
    b = pd.read_csv(d / "busqueda.csv")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for f, g in b.groupby("familia"):
        g = g.sort_values("val_loss").reset_index(drop=True)
        axs[0].plot(range(1, len(g) + 1), g.val_loss, marker="o", color=_color(f.upper()), label=f.upper())
    axs[0].set_xlabel("configuración (ordenada por pérdida de validación)")
    axs[0].set_ylabel("pérdida de validación (Poisson + pinball P90)")
    axs[0].set_title("a) Resultado de la búsqueda aleatoria", loc="left", fontsize=10)
    axs[0].legend()
    for f, g in b.groupby("familia"):
        axs[1].scatter(g.ventana + (3 if f == "gru" else -3), g.val_loss, s=20 + g.unidades / 2,
                       color=_color(f.upper()), alpha=0.7, label=f.upper())
    axs[1].set_xlabel("longitud de ventana W (días); tamaño del punto = unidades")
    axs[1].set_title("b) Pérdida de validación según la ventana", loc="left", fontsize=10)
    fig.suptitle(f"Búsqueda de hiperparámetros: {len(b)} configuraciones, "
                 f"{b.segundos.sum() / 60:.1f} min de cómputo", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m1_04_busqueda_hiperparametros")


def fig_curvas(d, fig_dir):
    curvas = json.loads((d / "curvas_aprendizaje.json").read_text())
    fig, axs = plt.subplots(1, len(curvas), figsize=(6 * len(curvas), 3.8), squeeze=False)
    for ax, (f, h) in zip(axs[0], curvas.items()):
        ep = np.arange(1, len(h["ent"]) + 1)
        ax.plot(ep, h["ent"], label="entrenamiento")
        ax.plot(ep, h["val"], label="validación")
        ax.axvline(h["mejor_epoca"] + 1, color="k", ls="--", lw=0.8)
        ax.annotate("parada temprana\n(mejores pesos)", (h["mejor_epoca"] + 1, max(h["val"])), fontsize=8,
                    xytext=(5, -5), textcoords="offset points", va="top")
        ax.set_title(f"{f.upper()} (semilla con menor pérdida de validación)", loc="left", fontsize=10)
        ax.set_xlabel("época"); ax.set_ylabel("pérdida")
        ax.legend(fontsize=8)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m1_05_curvas_aprendizaje")


def _mejor_familia(d):
    sem = pd.read_csv(d / "semillas.csv")
    return sem.groupby("familia").val_loss.mean().idxmin()


def fig_pronostico(cfg, d, fig_dir, prep, prueba):
    ref = np.load(d / "pred_referencia.npz", allow_pickle=True)
    red = np.load(d / "pred_redes.npz")
    fam = _mejor_familia(d)
    mu_red, q_red = red[f"{fam}_mu"].mean(0), red[f"{fam}_q"].mean(0)
    origenes = np.unique(prueba.origen)
    usados = origenes[::4]  # cada 28 días: se usan los primeros 28 días de cada pronóstico
    fig, axs = plt.subplots(len(prep.rutas), 1, figsize=(12, 2.6 * len(prep.rutas)), sharex=True)
    for ax, (r, ruta) in zip(axs, enumerate(prep.rutas)):
        dd = prep.datos[ruta]
        f = dd["fechas"]
        m = (f >= pd.Timestamp(usados[0])) & (f <= pd.Timestamp(usados[-1]) + pd.Timedelta(days=29))
        ax.plot(f[m], dd["y_obs"][m], color="k", lw=0.9, label="real")
        for j, o in enumerate(usados):
            i = np.where((prueba.ruta == r) & (prueba.origen == o))[0]
            if not len(i):
                continue
            i = i[0]
            dias = pd.date_range(pd.Timestamp(o), periods=28)
            ax.fill_between(dias, mu_red[i, :28], q_red[i, :28], color=_color(fam.upper()), alpha=0.2, lw=0,
                            label=f"{fam.upper()}: media a P90" if j == 0 else None)
            ax.plot(dias, mu_red[i, :28], color=_color(fam.upper()), lw=1.2, label=f"{fam.upper()} (ensamble de 30 semillas)" if j == 0 else None)
            ax.plot(dias, ref["sarima"][i, :28], color=_color("SARIMA"), lw=1, ls="--", label="SARIMA" if j == 0 else None)
            ax.axvline(pd.Timestamp(o), color="#cccccc", lw=0.6, zorder=0)
        ax.set_title(f"{NOMBRES[ruta]} ({ruta})", loc="left", fontsize=10)
        ax.set_ylabel("pasajeros/día")
    axs[0].legend(fontsize=8, ncol=4, loc="upper left")
    fig.suptitle("Pronóstico a 30 días frente a la demanda real, prueba 2025 (orígenes cada 28 días; "
                 "incluye Semana Santa 13–20 abr y vacaciones de mitad de año)", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m1_06_pronostico_vs_real")


def fig_horizonte(d, fig_dir):
    h = pd.read_csv(d / "error_por_horizonte.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(9, 4))
    for c in h.columns:
        ax.plot(h.index, h[c], marker=".", label=c, color=_color(c))
    for x in (7.5, 14.5):
        ax.axvline(x, color="#bbbbbb", ls=":")
    ax.set_xlabel("horizonte (días después del origen)"); ax.set_ylabel("MASE (media de rutas)")
    ax.set_title("Error según el horizonte de pronóstico (prueba 2025)", loc="left", fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m1_07_error_por_horizonte")


def fig_semillas(d, fig_dir):
    sem = pd.read_csv(d / "semillas.csv")
    met = pd.read_csv(d / "metricas_prueba.csv")
    met = met[met.ruta == "TODAS"].set_index("modelo")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k in zip(axs, ("MASE", "cobertura")):
        fams = sorted(sem.familia.unique())
        ax.boxplot([sem[sem.familia == f][k] for f in fams], tick_labels=[f.upper() for f in fams], widths=0.5)
        for j, f in enumerate(fams):
            ax.scatter(np.full((sem.familia == f).sum(), j + 1) + np.random.default_rng(0).normal(0, 0.04, (sem.familia == f).sum()),
                       sem[sem.familia == f][k], s=8, color=_color(f.upper()), alpha=0.6)
        for nombre in ("SARIMA", "Ingenuo estacional"):
            ax.axhline(met.loc[nombre, k], color=_color(nombre), ls="--", label=nombre)
        if k == "cobertura":
            ax.axhline(0.9, color="k", lw=0.8, label="nominal 0,90")
        ax.set_title(f"{k} en prueba, 30 semillas", loc="left", fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle("Variabilidad entre semillas frente a los modelos de referencia (deterministas)", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m1_08_semillas")


def fig_arquitectura(d, fig_dir, H=30):
    from modulo_1_demanda.src.ventanas import N_CAL
    mej = json.loads((d / "mejores_configs.json").read_text())
    fig, axs = plt.subplots(1, len(mej), figsize=(6.5 * len(mej), 5.2), squeeze=False)
    for ax, (f, m) in zip(axs[0], mej.items()):
        W, U, L = int(m["ventana"]), int(m["unidades"]), int(m["capas"])
        if f == "mlp":
            capas = [f"Entrada: rezagos ({W}) + calendario futuro ({H}x{N_CAL}) + ruta (5)\n= {W + H * N_CAL + 5}"]
            capas += [f"Densa {U} + ReLU + Dropout {m['dropout']}" for _ in range(L)]
        else:
            capas = [f"Secuencia: {W} pasos x (pasajeros + {N_CAL} calendario + 5 ruta)",
                     f"GRU {L} capa(s), {U} unidades (tanh / sigmoide)",
                     f"Concat: estado final ({U}) + calendario futuro ({H}x{N_CAL})",
                     f"Densa {U} + ReLU + Dropout {m['dropout']}"]
        capas += [f"Densa lineal -> {2 * H}",
                  f"mu = s·softplus(a) ({H})   |   P90 = mu + s·softplus(b) ({H})"]
        ax.axis("off")
        y = 0.95
        for i, c in enumerate(capas):
            ax.text(0.5, y, c, ha="center", va="center", fontsize=9,
                    bbox=dict(boxstyle="round", fc="#eaf2f8" if i else "#fdebd0", ec="#5d6d7e"))
            if i < len(capas) - 1:
                ax.annotate("", (0.5, y - 0.11), (0.5, y - 0.045), arrowprops=dict(arrowstyle="->"))
            y -= 0.16
        ax.set_title(f"{f.upper()}: {int(m['n_parametros']):,} parámetros entrenables".replace(",", "."), fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m1_09_arquitecturas")


def generar_todas(cfg):
    d = RAIZ / cfg["artefactos"]["dir"]
    fig_dir = d / "figures"
    prep = Preparador(cargar_series(cfg), cfg["particion"]["horizonte"])
    _, _, prueba = prep.particiones(cfg, 28)
    rutas = [fig_busqueda(d, fig_dir), fig_curvas(d, fig_dir), fig_pronostico(cfg, d, fig_dir, prep, prueba),
             fig_horizonte(d, fig_dir), fig_semillas(d, fig_dir), fig_arquitectura(d, fig_dir)]
    for r in rutas:
        print(r)
