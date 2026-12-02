"""Figuras del Módulo 3 (regenerables: python run_experiment.py --module 3 --set etapa=figuras)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common.plotting import guardar_figura
from modulo_3_recomendacion.src import evaluate as ev, modelos

COL = {"Aleatorio": "#9e9e9e", "Popularidad": "#e07b39", "Contenido": "#27ae60", "MF-BPR": "#2e86c1", "NCF": "#c0392b", "Dos torres": "#8e44ad"}


def fig_cola_larga(ctx, d):
    inter = pd.concat([ctx.hist[["UserID", "DestinationID"]], ctx.rev[["UserID", "DestinationID"]]])
    pu = inter.UserID.value_counts()
    pi = inter.DestinationID.value_counts().sort_values(ascending=False)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    pu.value_counts().sort_index().plot.bar(ax=axs[0], color="#2e86c1")
    axs[0].set_xlabel("interacciones por usuario"); axs[0].set_ylabel("usuarios")
    axs[0].set_title(f"a) Por usuario ({(ctx.n_u - pu.size)} usuarios sin interacciones)", loc="left", fontsize=10)
    axs[1].plot(np.arange(1, len(pi) + 1), pi.to_numpy(), color="#8e44ad")
    axs[1].set_xlabel("destinos (ordenados por interacciones)"); axs[1].set_ylabel("interacciones")
    axs[1].set_title(f"b) Por destino ({ctx.n_i - pi.size} destinos sin interacciones)", loc="left", fontsize=10)
    lugar = inter.merge(ctx.dest[["DestinationID", "Name"]], on="DestinationID").Name.value_counts()
    lugar.plot.barh(ax=axs[2], color="#27ae60")
    axs[2].set_xlabel("interacciones")
    axs[2].set_title("c) Por lugar real (cada uno tiene 200 IDs)", loc="left", fontsize=10)
    fig.suptitle("Distribución de interacciones (visitas + reseñas): cola corta y plana, sin destinos dominantes", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, d / "figures", "fig_m3_01_distribucion_interacciones")


def fig_metricas_k(ctx, d):
    m = pd.read_csv(d / "metricas_por_k.csv")
    m = m[m.grupo == "todos"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, k in zip(axs, ("precision", "recall", "ndcg")):
        for mod, g in m.groupby("modelo"):
            ax.plot(g.K, g[k], marker="o", label=mod, color=COL.get(mod))
        ax.set_xlabel("K"); ax.set_title(f"{k.capitalize()}@K", loc="left", fontsize=10)
    K = np.array(sorted(m.K.unique()))
    axs[1].plot(K, K / (ctx.n_i - 2), "k:", label="esperado al azar ≈ K/|catálogo|")
    axs[0].legend(fontsize=8)
    axs[1].legend(fontsize=8)
    fig.suptitle(f"Métricas de ranking en prueba ({len(ctx.te_u)} usuarios, 1 relevante cada uno). "
                 "Aleatorio, MF-BPR y Dos torres: media de 30 semillas", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, d / "figures", "fig_m3_02_metricas_vs_k")


def fig_semillas(ctx, d):
    s = pd.concat([pd.read_csv(d / "referencia_semillas.csv"), pd.read_csv(d / "semillas.csv"), pd.read_csv(d / "semillas_ncf.csv")])
    orden = ["Aleatorio", "MF-BPR", "NCF", "Dos torres"]
    s = s[s.modelo.isin(orden)]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot([s[s.modelo == m].ndcg for m in orden], tick_labels=orden)
    for j, m in enumerate(orden):
        v = s[s.modelo == m].ndcg
        ax.scatter(np.full(len(v), j + 1) + np.random.default_rng(0).normal(0, 0.04, len(v)), v, s=10, color=COL[m], alpha=0.6)
    ax.set_ylabel(f"NDCG@{ctx.K} en prueba")
    ax.set_title("30 semillas: las redes no se separan del recomendador aleatorio", loc="left", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, d / "figures", "fig_m3_03_semillas")


def fig_concentracion(ctx, d):
    ref = np.load(d / "scores_referencia.npz")
    red = np.load(d / "scores_red.npz")
    sc = {"Aleatorio": ref["Aleatorio"], "Popularidad": ref["Popularidad"], "Contenido": ref["Contenido"],
          "MF-BPR": ref["MF-BPR"], "NCF": np.load(d / "scores_ncf.npz")["ncf"], "Dos torres": red["dos_torres"]}
    todos = np.arange(ctx.n_u)
    pop_ent = np.bincount(ctx.ent_i, minlength=ctx.n_i)
    orden = np.argsort(-pop_ent - 1e-6 * ctx.popularity)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    filas = []
    for mod, s in sc.items():
        top = ev.ranking(s, ctx.excl_test, todos, ctx.K)
        expo = ev.exposicion(top, ctx.n_i)
        acum = np.cumsum(np.sort(expo)[::-1]) / expo.sum()
        axs[0].plot(np.arange(1, ctx.n_i + 1) / ctx.n_i * 100, acum * 100, label=f"{mod} (Gini {ev.gini(expo):.2f})", color=COL[mod])
        decil = (np.argsort(orden) // (ctx.n_i // 10))
        axs[1].plot(range(1, 11), [expo[decil == k].sum() / expo.sum() * 100 for k in range(10)], marker="o", color=COL[mod], label=mod)
        lugar = pd.Series(ctx.dest.Name.to_numpy()[top.ravel()]).value_counts(normalize=True)
        filas.append(lugar.rename(mod))
    axs[0].plot([0, 100], [0, 100], "k:", lw=0.8)
    axs[0].set_xlabel("% de destinos (de más a menos recomendado)"); axs[0].set_ylabel("% acumulado de recomendaciones")
    axs[0].set_title(f"a) Concentración de los top-{ctx.K}", loc="left", fontsize=10); axs[0].legend(fontsize=7)
    axs[1].set_xlabel("decil de popularidad en entrenamiento (1 = más popular)"); axs[1].set_ylabel("% de recomendaciones")
    axs[1].set_title("b) Recomendaciones según popularidad del destino", loc="left", fontsize=10)
    lug = pd.concat(filas, axis=1).fillna(0) * 100
    lug.T.plot.bar(stacked=True, ax=axs[2], colormap="tab10", width=0.7)
    axs[2].set_ylabel("% de recomendaciones"); axs[2].set_title("c) Reparto entre los 5 lugares reales", loc="left", fontsize=10)
    axs[2].legend(fontsize=7, loc="lower right"); axs[2].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    lug.round(1).to_csv(d / "reparto_lugares.csv")
    return guardar_figura(fig, d / "figures", "fig_m3_04_cobertura_concentracion")


def fig_embeddings(ctx, d):
    from sklearn.manifold import TSNE
    ck = torch.load(d / "models" / "dos_torres.pt", map_location="cpu", weights_only=False)
    cr = ck["config"]
    m = modelos.DosTorres(ctx.n_u, ctx.n_i, ctx.Xu, ctx.Xd, cr["embedding_dim"], cr["ocultas"], cr["dropout"], cr["usar_id"])
    m.load_state_dict(ck["estado"]); m.eval()
    mf = modelos.MF(ctx.n_u, ctx.n_i, ctx.cfg["mf"]["embedding_dim"])
    mf.load_state_dict(torch.load(d / "models" / "mf_bpr.pt", map_location="cpu", weights_only=True))
    with torch.no_grad():
        embs = {f"Dos torres ({'ID + contenido' if cr['usar_id'] else 'solo contenido'})": m.emb_items().numpy(), "MF-BPR (solo ID)": mf.emb_items().numpy()}
    tipos = ctx.dest.Type.to_numpy()
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (n, e) in zip(axs, embs.items()):
        z = TSNE(2, random_state=0, init="pca", perplexity=30).fit_transform(e)
        for t in np.unique(tipos):
            k = tipos == t
            ax.scatter(z[k, 0], z[k, 1], s=6, label=f"{t} ({ctx.dest.Name[k].iloc[0]})")
        ax.set_title(n, loc="left", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    axs[0].legend(fontsize=8, markerscale=2)
    fig.suptitle("t-SNE de los embeddings de destinos (color = tipo / lugar real)", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, d / "figures", "fig_m3_05_embeddings_tsne")


def fig_busqueda_curvas(ctx, d):
    b = pd.read_csv(d / "busqueda.csv").sort_values("val_ndcg", ascending=False)
    c = json.loads((d / "curvas_aprendizaje.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    axs[0].bar(range(len(b)), b.val_ndcg, color=["#8e44ad" if u else "#bb8fce" for u in b.usar_id])
    axs[0].set_xlabel("configuración (ordenada)"); axs[0].set_ylabel(f"NDCG@{ctx.K} validación")
    axs[0].set_title(f"a) Búsqueda aleatoria: {len(b)} configs, {b.segundos.sum() / 60:.1f} min "
                     f"(oscuro = con ID)", loc="left", fontsize=10)
    ep = np.arange(1, len(c["perdida"]) + 1)
    axs[1].plot(ep, c["perdida"], label="pérdida de entrenamiento")
    ax2 = axs[1].twinx(); ax2.plot(ep, c["val_ndcg"], color="#e07b39", label="NDCG validación")
    axs[1].axvline(c["mejor_epoca"] + 1, color="k", ls="--", lw=0.8)
    axs[1].set_xlabel("época"); axs[1].set_title("b) Curva de aprendizaje (mejor semilla)", loc="left", fontsize=10)
    axs[1].legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return guardar_figura(fig, d / "figures", "fig_m3_06_busqueda_curvas")


def fig_arquitectura(ctx, d):
    m = json.loads((d / "mejor_config.json").read_text())
    dim, h, drop, usar_id = int(m["embedding_dim"]), int(m["ocultas"]), float(m["dropout"]), bool(m["usar_id"])
    du_c, di_c = int(ctx.Xu.shape[1]), int(ctx.Xd.shape[1])
    du = du_c + (dim if usar_id else 0)
    di = di_c + (dim if usar_id else 0)
    p_eu = ctx.n_u * dim if usar_id else 0
    p_ei = ctx.n_i * dim if usar_id else 0
    p_tu = du * h + h + h * dim + dim
    p_ti = di * h + h + h * dim + dim
    total = int(m["n_parametros"])

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    def caja(x, y, txt, fc="#eaf2f8"):
        ax.text(x, y, txt, ha="center", va="center", fontsize=8.8,
                bbox=dict(boxstyle="round,pad=0.45", fc=fc, ec="#5d6d7e", lw=1.0))

    def flecha(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color="#424949", lw=1.1))

    # Torre Usuario (izquierda, x = 0.25)
    caja(0.25, 0.87, f"Entrada Usuario\nID u (1..{ctx.n_u}) -> Embedding ({dim})\n+ Contenido x_u ({du_c}: pref., género, familia)\nConcat -> {du} dims", "#fdebd0")
    caja(0.25, 0.65, f"Torre Usuario — Capa 1\nLinear({du} -> {h}) + ReLU + Dropout({drop})")
    caja(0.25, 0.45, f"Torre Usuario — Proyección\nLinear({h} -> {dim})  [sin activación]\nVector e_u ∈ R^{dim}  ({p_eu + p_tu:,} params)".replace(",", "."))

    # Torre Destino (derecha, x = 0.75)
    caja(0.75, 0.87, f"Entrada Destino\nID i (1..{ctx.n_i}) -> Embedding ({dim})\n+ Contenido x_i ({di_c}: tipo, estado, temp., pop.)\nConcat -> {di} dims", "#fdebd0")
    caja(0.75, 0.65, f"Torre Destino — Capa 1\nLinear({di} -> {h}) + ReLU + Dropout({drop})")
    caja(0.75, 0.45, f"Torre Destino — Proyección\nLinear({h} -> {dim})  [sin activación]\nVector e_i ∈ R^{dim}  ({p_ei + p_ti:,} params)".replace(",", "."))

    # Convergencia (centro, x = 0.50)
    caja(0.50, 0.24, f"Producto punto:  s(u, i) = e_u · e_i  (escalar)\nPérdida: {m['perdida'].upper()} con k={int(m['negativos'])} negativo(s) aleatorio(s)  |  Optimizador: AdamW (lr={m['lr']})", "#e8f8f5")
    caja(0.50, 0.08, f"Total parámetros entrenables: {total:,}  (Embeddings ID: {p_eu + p_ei:,} | MLPs: {p_tu + p_ti:,})".replace(",", "."), "#f4ecf7")

    for x in (0.25, 0.75):
        flecha(x, 0.77, x, 0.71)
        flecha(x, 0.59, x, 0.52)
    flecha(0.25, 0.37, 0.43, 0.29)
    flecha(0.75, 0.37, 0.57, 0.29)

    ax.set_title("Arquitectura Dos Torres con contenido (Módulo 3 — configuración ganadora)", fontsize=11.5, pad=8)
    fig.tight_layout()
    return guardar_figura(fig, d / "figures", "fig_m3_07_arquitectura")


def generar_todas(ctx):
    d = ctx.dir
    for f in (fig_cola_larga, fig_metricas_k, fig_semillas, fig_concentracion,
              fig_embeddings, fig_busqueda_curvas, fig_arquitectura):
        print(f(ctx, d))
