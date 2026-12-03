"""Figuras regenerables del Módulo 2 (sin reentrenar), a partir de `artifacts/` y `data/processed/`:

    python run_experiment.py --module 2 --set etapa=figuras
"""
import io
import json
import zipfile
from pathlib import Path

import torch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common.plotting import guardar_figura
from modulo_2_imagenes.src import evaluate as ev
from modulo_2_imagenes.src import redes
from modulo_2_imagenes.src.dataset import cargar_metadata, construir_transforms
from modulo_2_imagenes.src.gradcam import GradCAM, concentracion_central, superponer_mapa

RAIZ = Path(__file__).resolve().parents[2]
COLORES = {"referencia": "#7f8c8d", "cnn_propia": "#2e86c1", "mobilenet_v2": "#8e44ad"}


def _mejor_familia(d: Path) -> str:
    sem = pd.read_csv(d / "semillas.csv")
    return str(sem.groupby("familia")["val_f1_macro"].mean().idxmax())


def _leer_imagen_zip(zf: zipfile.ZipFile, img_id: str) -> Image.Image:
    return Image.open(io.BytesIO(zf.read(img_id))).convert("RGB")


def fig_busqueda(d: Path, fig_dir: Path) -> Path:
    b = pd.read_csv(d / "busqueda.csv")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for f, g in b.groupby("familia"):
        g = g.sort_values("val_f1_macro", ascending=False).reset_index(drop=True)
        etq = "CNN propia" if f == "cnn_propia" else "MobileNetV2 (ajuste fino)"
        axs[0].plot(range(1, len(g) + 1), g["val_f1_macro"], marker="o", color=COLORES[f], label=etq)
    axs[0].set_xlabel("Configuración (ordenada por F1 macro en validación)")
    axs[0].set_ylabel("F1 macro (validación)")
    axs[0].set_title("a) Desempeño de configuraciones probadas", loc="left", fontsize=10)
    axs[0].legend(frameon=False)

    for f, g in b.groupby("familia"):
        etq = "CNN propia" if f == "cnn_propia" else "MobileNetV2 (ajuste fino)"
        axs[1].scatter(g["segundos"], g["val_f1_macro"], s=55, alpha=0.8, color=COLORES[f], label=etq)
    axs[1].set_xlabel("Tiempo de entrenamiento por configuración (s)")
    axs[1].set_ylabel("F1 macro (validación)")
    axs[1].set_title("b) F1 macro frente a costo de cómputo", loc="left", fontsize=10)
    axs[1].legend(frameon=False)

    fig.suptitle(f"Búsqueda aleatoria de hiperparámetros: {len(b)} configuraciones ({b['segundos'].sum() / 60:.1f} min en GPU)",
                 fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m2_03_busqueda_hiperparametros")


def fig_curvas(d: Path, fig_dir: Path) -> Path:
    curvas = json.loads((d / "curvas_aprendizaje.json").read_text(encoding="utf-8"))
    fig, axs = plt.subplots(1, len(curvas), figsize=(6.0 * len(curvas), 4.0), squeeze=False)
    for ax, (f, h) in zip(axs[0], curvas.items()):
        ep = np.arange(1, len(h["ent"]) + 1)
        ax.plot(ep, h["ent"], label="Entrenamiento (entropía cruzada)", color="#2e86c1")
        ax.plot(ep, h["val"], label="Validación (entropía cruzada)", color="#e67e22")
        mejor_ep = int(h["mejor_epoca"]) + 1
        ax.axvline(mejor_ep, color="k", ls="--", lw=0.9)
        y_min, y_max = float(min(min(h["ent"]), min(h["val"]))), float(max(max(h["ent"]), max(h["val"])))
        y_span = max(y_max - y_min, 1e-6)
        ax.set_ylim(y_min - 0.05 * y_span, y_max + 0.16 * y_span)
        en_mitad_der = mejor_ep > len(ep) * 0.55
        ax.legend(fontsize=8, frameon=False, loc="upper left" if en_mitad_der else "upper right")
        y_ann = y_min + y_span * 0.52
        ax.annotate(
            f"Parada temprana\n(mejor época = {mejor_ep})",
            xy=(mejor_ep, y_ann),
            fontsize=8,
            xytext=(-8 if en_mitad_der else 8, 0),
            textcoords="offset points",
            ha="right" if en_mitad_der else "left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FBFAF7", ec="#D6D2C8", alpha=0.92),
        )
        titulo = "CNN propia (mejor semilla en val)" if f == "cnn_propia" else "MobileNetV2 ajuste fino (mejor semilla en val)"
        ax.set_title(titulo, loc="left", fontsize=10)
        ax.set_xlabel("Época")
        ax.set_ylabel("Pérdida (Cross-Entropy)")
    fig.suptitle("Curvas de aprendizaje y parada temprana (Módulo 2)", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m2_04_curvas_aprendizaje")


def fig_arquitecturas(d: Path, fig_dir: Path) -> Path:
    mej = json.loads((d / "mejores_configs.json").read_text(encoding="utf-8"))
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))

    # CNN propia
    m_cnn = mej["cnn_propia"]
    cb, bl, dr = int(m_cnn["canales_base"]), int(m_cnn["bloques"]), float(m_cnn["dropout"])
    capas_cnn = ["Entrada RGB: 3 × 128 × 128"]
    c_in, c_out, sz = 3, cb, 128
    for i in range(bl):
        capas_cnn.append(f"Bloque {i + 1}: Conv3×3 ({c_in}→{c_out}) + BN + ReLU + MaxPool2 → {c_out}×{sz // 2}×{sz // 2}")
        c_in, c_out, sz = c_out, min(c_out * 2, 256), sz // 2
    capas_cnn += [f"AdaptiveAvgPool2d(1×1) → Flatten ({c_in})", f"Dropout({dr}) → Lineal ({c_in}→5) → Softmax"]

    # MobileNetV2 transfer
    m_tl = mej["mobilenet_v2"]
    cd, dr_tl = int(m_tl["capas_descongeladas"]), float(m_tl["dropout"])
    capas_tl = [
        "Entrada RGB: 3 × 128 × 128 (normalizada ImageNet)",
        f"MobileNetV2 features[0:{19 - cd}] (congeladas, ImageNet)",
        f"MobileNetV2 features[{19 - cd}:19] ({cd} bloques descongelados, ReLU6 + BN)\nSalida espacial Grad-CAM: 1280 × 4 × 4",
        "AdaptiveAvgPool2d(1×1) → Flatten (1280)",
        f"Dropout({dr_tl}) → Lineal (1280→5) → Softmax",
    ]

    for ax, titulo, lista in [
        (axs[0], f"CNN propia: {int(m_cnn['n_parametros_entrenables']):,} params entrenables".replace(",", "."), capas_cnn),
        (axs[1], f"MobileNetV2 ajuste fino: {int(m_tl['n_parametros_entrenables']):,} entrenables / {int(m_tl['n_parametros_totales']):,} totales".replace(",", "."), capas_tl),
    ]:
        ax.axis("off")
        n = len(lista)
        ys = np.linspace(0.90, 0.10, n)
        for i, txt in enumerate(lista):
            fc = "#fdebd0" if i == 0 else ("#d5f5e3" if i == n - 1 else "#eaf2f8")
            ax.text(0.5, ys[i], txt, ha="center", va="center", fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.45", fc=fc, ec="#5d6d7e"))
            if i < n - 1:
                ax.annotate("", (0.5, ys[i + 1] + 0.055), (0.5, ys[i] - 0.055), arrowprops=dict(arrowstyle="->"))
        ax.set_title(titulo, fontsize=10, fontweight="bold")
    fig.suptitle("Diagrama de arquitecturas neuronales finales del Módulo 2", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m2_05_arquitecturas")


def fig_semillas(d: Path, fig_dir: Path) -> Path:
    sem = pd.read_csv(d / "semillas.csv")
    ref = json.loads((d / "referencia_meta.json").read_text(encoding="utf-8"))
    cmp = json.loads((d / "comparacion_justa.json").read_text(encoding="utf-8"))

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, col, titulo in [(axs[0], "test_f1_macro", "F1 macro en prueba (test)"),
                            (axs[1], "test_accuracy", "Exactitud en prueba (test)")]:
        datos = [sem[sem["familia"] == f][col].to_numpy() for f in ("cnn_propia", "mobilenet_v2")]
        bp = ax.boxplot(datos, tick_labels=["CNN propia\n(30 semillas)", "MobileNetV2\n(30 semillas)"],
                        patch_artist=True, widths=0.45)
        for patch, f in zip(bp["boxes"], ("cnn_propia", "mobilenet_v2")):
            patch.set_facecolor(COLORES[f]); patch.set_alpha(0.35)
        for i, (vals, f) in enumerate(zip(datos, ("cnn_propia", "mobilenet_v2")), start=1):
            jitter = np.linspace(-0.10, 0.10, len(vals))
            ax.scatter(i + jitter, vals, s=18, color=COLORES[f], alpha=0.75, zorder=3)
            ens_k = "ensamble_test_f1_macro" if col == "test_f1_macro" else "ensamble_test_accuracy"
            ax.scatter([i], [cmp[f][ens_k]], marker="D", s=55, color="#c0392b", zorder=4,
                       label="Ensamble 30 semillas" if i == 1 else None)
        ref_v = ref["test_f1_macro"] if col == "test_f1_macro" else ref["test_accuracy"]
        ax.axhline(ref_v, color="#7f8c8d", ls="--", lw=1.3, label=f"Referencia LogReg ({ref_v:.3f})")
        ax.set_ylabel(titulo)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(titulo, loc="left", fontsize=10)
        ax.legend(fontsize=8, loc="lower right", frameon=False)
    fig.suptitle("Comparación justa entre modelos: variabilidad en 30 semillas aleatorias (partición anti-fuga)", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m2_06_semillas")


def fig_matriz_confusion(cfg: dict, d: Path, fig_dir: Path) -> Path:
    clases = cfg["datos"]["clases"]
    nombres = [cfg["datos"]["nombres_es"][c].replace("comportamientos ", "comportamientos\n").replace(" ", "\n", 1)
               for c in clases]
    fam = _mejor_familia(d)
    sem = pd.read_csv(d / "semillas.csv")
    sf = sem[sem["familia"] == fam].reset_index(drop=True)
    idx_mejor = int(sf["val_f1_macro"].idxmax())
    red = np.load(d / "pred_redes.npz")
    y_te = red["y_test"]
    prob = red[f"{fam}_test"][idx_mejor]
    m = ev.metricas_multiclase(y_te, prob, clases)
    cm_abs = m["matriz_confusion"]
    cm_pct = 100.0 * cm_abs / np.maximum(cm_abs.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(clases)):
        for j in range(len(clases)):
            txt_color = "white" if cm_pct[i, j] > 55 else "black"
            ax.text(j, i, f"{cm_abs[i, j]}\n({cm_pct[i, j]:.1f}%)", ha="center", va="center",
                    fontsize=8.5, color=txt_color, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(clases)), nombres, fontsize=8.5)
    ax.set_yticks(range(len(clases)), nombres, fontsize=8.5)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_title(f"Matriz de confusión — MobileNetV2 ajuste fino (mejor semilla)\n"
                 f"Exactitud = {m['accuracy']:.3f} | F1 macro = {m['f1_macro']:.3f} (N = {len(y_te):,})",
                 loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% por clase real")
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m2_07_matriz_confusion")


def fig_alerta_umbrales(cfg: dict, d: Path, fig_dir: Path) -> Path:
    df = pd.read_csv(d / "alerta_umbrales.csv")
    fam = _mejor_familia(d)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))

    g_win = df[df["modelo"] == f"{fam} (mejor semilla)"]
    g_ens = df[df["modelo"] == f"{fam} (ensamble 30 semillas)"]
    g_ref = df[df["modelo"] == "Referencia (LogReg)"]

    axs[0].plot(g_win["umbral"], g_win["falsas_alarmas_por_1000"], marker="o", color="#e67e22",
                label="Falsas alarmas / 1,000 imgs (MobileNetV2)")
    axs[0].plot(g_win["umbral"], g_win["distracciones_omitidas_por_1000"], marker="s", color="#c0392b",
                label="Distracciones omitidas / 1,000 imgs (MobileNetV2)")
    axs[0].plot(g_ref["umbral"], g_ref["falsas_alarmas_por_1000"], ls="--", color="#e67e22", alpha=0.55,
                label="Falsas alarmas (Referencia LogReg)")
    axs[0].plot(g_ref["umbral"], g_ref["distracciones_omitidas_por_1000"], ls="--", color="#c0392b", alpha=0.55,
                label="Distracciones omitidas (Referencia LogReg)")
    axs[0].axvline(float(cfg["alerta"]["umbral"]), color="k", ls=":", lw=1.0,
                   label=f"Umbral config ({cfg['alerta']['umbral']:.2f})")
    axs[0].set_xlabel("Umbral de decisión P(alerta)")
    axs[0].set_ylabel("Errores por cada 1,000 imágenes")
    axs[0].set_title("a) Falsas alarmas vs. distracciones no detectadas", loc="left", fontsize=10)
    axs[0].legend(fontsize=7.5, frameon=False)

    # Panel b: costo esperado por 1,000 imgs para k=1, 2, 5, 10
    for k, col in [(1, "#2e86c1"), (2, "#27ae60"), (5, "#8e44ad"), (10, "#c0392b")]:
        axs[1].plot(g_win["umbral"], g_win[f"costo_k{k}"], marker="o", color=col, label=f"k = {k} (C_FN / C_FP)")
    axs[1].set_xlabel("Umbral de decisión P(alerta)")
    axs[1].set_ylabel("Costo relativo por 1,000 imágenes")
    axs[1].set_title("b) Sensibilidad del umbral óptimo al costo asimétrico (MobileNetV2)", loc="left", fontsize=10)
    axs[1].legend(fontsize=8, frameon=False)
    fig.suptitle("Política de alertas de seguridad vial: «con alerta» = teléfono + otros riesgosos", fontsize=11)
    fig.tight_layout()
    return guardar_figura(fig, fig_dir, "fig_m2_08_alerta_umbrales")


def fig_aciertos_errores_y_gradcam(cfg: dict, d: Path, fig_dir: Path) -> tuple[Path, Path]:
    clases = cfg["datos"]["clases"]
    nombres = cfg["datos"]["nombres_es"]
    fam = _mejor_familia(d)
    sem = pd.read_csv(d / "semillas.csv")
    sf = sem[sem["familia"] == fam].reset_index(drop=True)
    idx_mejor = int(sf["val_f1_macro"].idxmax())
    red = np.load(d / "pred_redes.npz")
    y_te = red["y_test"]
    prob = red[f"{fam}_test"][idx_mejor]
    y_pred = prob.argmax(axis=1)
    conf = prob.max(axis=1)

    df_meta = cargar_metadata(cfg)
    df_te = df_meta[df_meta["split"] == "test"].reset_index(drop=True).copy()
    df_te["y_true"] = y_te
    df_te["y_pred"] = y_pred
    df_te["pred_clase"] = [clases[i] for i in y_pred]
    df_te["confianza"] = conf
    df_te["acierto"] = y_te == y_pred

    # Seleccionar 10 aciertos (2 por clase, alta confianza y distintos clústeres) y 10 errores (2 por clase real)
    aciertos_idx, errores_idx = [], []
    for c_idx in range(len(clases)):
        sub_ok = df_te[(df_te["y_true"] == c_idx) & (df_te["acierto"])].sort_values("confianza", ascending=False)
        sub_ok = sub_ok.drop_duplicates(subset=["group_id"])
        aciertos_idx.extend(sub_ok.index[:2].tolist())

        sub_err = df_te[(df_te["y_true"] == c_idx) & (~df_te["acierto"])].sort_values("confianza", ascending=False)
        sub_err = sub_err.drop_duplicates(subset=["group_id"])
        errores_idx.extend(sub_err.index[:2].tolist())

    # Completar a 10 si alguna clase tuvo menos de 2 errores en distintos clústeres
    if len(errores_idx) < 10:
        falt = 10 - len(errores_idx)
        extras = df_te[(~df_te["acierto"]) & (~df_te.index.isin(errores_idx))].sort_values("confianza", ascending=False)
        errores_idx.extend(extras.index[:falt].tolist())
    aciertos_idx, errores_idx = aciertos_idx[:10], errores_idx[:10]

    detalle = pd.concat([
        df_te.loc[aciertos_idx].assign(grupo_muestra="acierto"),
        df_te.loc[errores_idx].assign(grupo_muestra="error"),
    ])
    detalle[["grupo_muestra", "img_id", "clase", "pred_clase", "confianza", "fuente_visual", "group_id"]].to_csv(
        d / "aciertos_errores_detalle.csv", index=False
    )

    zip_path = RAIZ / cfg["datos"]["archivo_zip_procesado"]
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Fig 09: 10 aciertos (2 filas x 5) + 10 errores (2 filas x 5)
        fig, axs = plt.subplots(4, 5, figsize=(12.5, 10.2))
        for k, idx in enumerate(aciertos_idx):
            row = df_te.loc[idx]
            ax = axs[k // 5, k % 5]
            ax.imshow(_leer_imagen_zip(zf, row["img_id"]))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"OK: {nombres[row['clase']]}\n(p={row['confianza']:.2f})", fontsize=7.5, color="#1e8449")
        for k, idx in enumerate(errores_idx):
            row = df_te.loc[idx]
            ax = axs[2 + k // 5, k % 5]
            ax.imshow(_leer_imagen_zip(zf, row["img_id"]))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"Real: {row['clase']}\nPred: {row['pred_clase']} ({row['confianza']:.2f})",
                         fontsize=7.2, color="#922b21")
        axs[0, 0].set_ylabel("Aciertos\n(fila 1)", fontsize=8.5, fontweight="bold", color="#1e8449")
        axs[1, 0].set_ylabel("Aciertos\n(fila 2)", fontsize=8.5, fontweight="bold", color="#1e8449")
        axs[2, 0].set_ylabel("Errores\n(fila 1)", fontsize=8.5, fontweight="bold", color="#922b21")
        axs[3, 0].set_ylabel("Errores\n(fila 2)", fontsize=8.5, fontweight="bold", color="#922b21")
        fig.suptitle("Ejemplos de prueba (test): 10 aciertos y 10 errores del mejor modelo (MobileNetV2 ajuste fino)",
                     fontsize=11)
        fig.tight_layout()
        f9 = guardar_figura(fig, fig_dir, "fig_m2_09_aciertos_errores")

        # Fig 10: Grad-CAM sobre 5 aciertos (1 por clase) y 5 errores (1 por clase real)
        ck = torch.load(d / "models" / f"{fam}.pt", map_location="cpu", weights_only=False)
        modelo = redes.construir_modelo(ck["config"], n_clases=len(clases))
        modelo.load_state_dict(ck["estado"])
        modelo.eval()
        tfm = construir_transforms(int(ck["img_size"]), modo="eval")
        gcam = GradCAM(modelo)

        sel_ok = [aciertos_idx[2 * i] for i in range(5)]
        sel_err = [errores_idx[2 * i] for i in range(5)]
        concs_ok, concs_err = [], []

        fig, axs = plt.subplots(4, 5, figsize=(12.5, 10.2))
        try:
            for col_i, idx in enumerate(sel_ok):
                row = df_te.loc[idx]
                im = _leer_imagen_zip(zf, row["img_id"])
                mapa, _, _ = gcam.calcular(tfm(im).unsqueeze(0), clase_idx=int(row["y_pred"]))
                concs_ok.append(concentracion_central(mapa))
                axs[0, col_i].imshow(im); axs[0, col_i].set_xticks([]); axs[0, col_i].set_yticks([])
                axs[0, col_i].set_title(f"Acierto: {row['clase']}\n(p={row['confianza']:.2f})", fontsize=7.8, color="#1e8449")
                axs[1, col_i].imshow(superponer_mapa(im, mapa)); axs[1, col_i].set_xticks([]); axs[1, col_i].set_yticks([])
                axs[1, col_i].set_title(f"Grad-CAM (centro={concs_ok[-1]:.0%})", fontsize=7.5)

            for col_i, idx in enumerate(sel_err):
                row = df_te.loc[idx]
                im = _leer_imagen_zip(zf, row["img_id"])
                mapa, _, _ = gcam.calcular(tfm(im).unsqueeze(0), clase_idx=int(row["y_pred"]))
                concs_err.append(concentracion_central(mapa))
                axs[2, col_i].imshow(im); axs[2, col_i].set_xticks([]); axs[2, col_i].set_yticks([])
                axs[2, col_i].set_title(f"Real: {row['clase']}\nPred: {row['pred_clase']} ({row['confianza']:.2f})",
                                        fontsize=7.3, color="#922b21")
                axs[3, col_i].imshow(superponer_mapa(im, mapa)); axs[3, col_i].set_xticks([]); axs[3, col_i].set_yticks([])
                axs[3, col_i].set_title(f"Grad-CAM (centro={concs_err[-1]:.0%})", fontsize=7.5)
        finally:
            gcam.cerrar()

        axs[0, 0].set_ylabel("Original\n(aciertos)", fontsize=8.5, fontweight="bold")
        axs[1, 0].set_ylabel("Grad-CAM\n(aciertos)", fontsize=8.5, fontweight="bold")
        axs[2, 0].set_ylabel("Original\n(errores)", fontsize=8.5, fontweight="bold")
        axs[3, 0].set_ylabel("Grad-CAM\n(errores)", fontsize=8.5, fontweight="bold")
        fig.suptitle("Interpretabilidad Grad-CAM (MobileNetV2 ajuste fino): 5 aciertos y 5 errores en prueba", fontsize=11)
        fig.tight_layout()
        f10 = guardar_figura(fig, fig_dir, "fig_m2_10_gradcam")

        diag = {
            "concentracion_central_media_aciertos": round(float(np.mean(concs_ok)), 4),
            "concentracion_central_media_errores": round(float(np.mean(concs_err)), 4),
            "detalle_aciertos_centro": [round(x, 4) for x in concs_ok],
            "detalle_errores_centro": [round(x, 4) for x in concs_err],
        }
        (d / "gradcam_diagnostico.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    return f9, f10


def generar_todas(cfg: dict) -> list[Path]:
    d = RAIZ / cfg["artefactos"]["dir"]
    fig_dir = d / "figures"
    f9, f10 = fig_aciertos_errores_y_gradcam(cfg, d, fig_dir)
    rutas = [
        fig_busqueda(d, fig_dir),
        fig_curvas(d, fig_dir),
        fig_arquitecturas(d, fig_dir),
        fig_semillas(d, fig_dir),
        fig_matriz_confusion(cfg, d, fig_dir),
        fig_alerta_umbrales(cfg, d, fig_dir),
        f9,
        f10,
    ]
    for r in rutas:
        print(r, flush=True)
    return rutas
