"""Modelo de referencia del Módulo 2 (Tarea 4): Regresión logística multinomial sobre
características extraídas por MobileNetV2 preentrenada congelada.

Usa exactamente los mismos splits y preprocesamiento que las redes neuronales.
Selecciona la regularización C usando únicamente el conjunto de validación (criterio: F1 macro).

Uso:
    python -m modulo_2_imagenes.src.referencia
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import models

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from common.utils import cargar_config, fijar_semilla  # noqa: E402
from modulo_2_imagenes.src.dataset import (  # noqa: E402
    DatasetImagenesMemoria,
    construir_transforms,
    obtener_dispositivo,
    preparar_particiones,
)


def cargar_mobilenet_base(device: torch.device) -> torch.nn.Module:
    """Carga MobileNetV2 preentrenada desde caché local offline (sin internet)."""
    local_w = RAIZ / "modulo_2_imagenes" / "artifacts" / "models" / "mobilenet_v2_imagenet.pth"
    net = models.mobilenet_v2(weights=None)
    if local_w.exists():
        net.load_state_dict(torch.load(local_w, map_location="cpu", weights_only=True))
    else:
        net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
        local_w.parent.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), local_w)
    net.classifier = torch.nn.Identity()
    for p in net.parameters():
        p.requires_grad = False
    net.eval().to(device)
    return net


@torch.no_grad()
def extraer_caracteristicas(particiones: dict, cfg: dict, batch_size: int = 128) -> dict:
    device = obtener_dispositivo()
    net = cargar_mobilenet_base(device)
    tfm = construir_transforms(cfg["datos"]["img_size"], modo="eval")
    feats = {}
    for sp in ("train", "val", "test"):
        ds = DatasetImagenesMemoria(particiones[sp]["imagenes"], particiones[sp]["y"], tfm)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        partes = [net(xb.to(device)).cpu().numpy() for xb, _ in dl]
        feats[sp] = np.concatenate(partes, axis=0).astype(np.float32)
    return feats


def entrenar_referencia(cfg: dict, particiones: dict | None = None, guardar: bool = True) -> dict:
    t0 = time.time()
    fijar_semilla(cfg["semillas"]["base"])
    clases = cfg["datos"]["clases"]
    if particiones is None:
        particiones = preparar_particiones(cfg, incluir_pil=True)
    elif "imagenes" not in particiones["train"]:
        particiones = preparar_particiones(cfg, incluir_pil=True)

    print("Extrayendo características con MobileNetV2 congelada...", flush=True)
    feats = extraer_caracteristicas(particiones, cfg)
    X_tr, y_tr = feats["train"], particiones["train"]["y"]
    X_va, y_va = feats["val"], particiones["val"]["y"]
    X_te, y_te = feats["test"], particiones["test"]["y"]

    c_grid = cfg["referencia"]["c_grid"]
    busqueda = []
    mejor_f1, mejor_pipe, mejor_c = -1.0, None, None
    for C in c_grid:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=float(C), max_iter=1000, random_state=cfg["semillas"]["base"])),
        ])
        pipe.fit(X_tr, y_tr)
        pred_va = pipe.predict(X_va)
        acc_va = float(accuracy_score(y_va, pred_va))
        f1_va = float(f1_score(y_va, pred_va, average="macro"))
        busqueda.append({"C": float(C), "val_accuracy": acc_va, "val_f1_macro": f1_va})
        print(f"  C={C:<5} -> val_acc={acc_va:.4f} | val_f1_macro={f1_va:.4f}", flush=True)
        if f1_va > mejor_f1:
            mejor_f1, mejor_pipe, mejor_c = f1_va, pipe, float(C)

    # Reevaluar mejor modelo en val y test
    prob_va = mejor_pipe.predict_proba(X_va).astype(np.float32)
    prob_te = mejor_pipe.predict_proba(X_te).astype(np.float32)
    pred_te = prob_te.argmax(axis=1)

    acc_te = float(accuracy_score(y_te, pred_te))
    f1_te = float(f1_score(y_te, pred_te, average="macro"))
    rep = classification_report(y_te, pred_te, target_names=clases, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te, pred_te).tolist()
    clf = mejor_pipe.named_steps["clf"]
    n_params = int(clf.coef_.size + clf.intercept_.size)
    segundos = round(time.time() - t0, 2)

    meta = {
        "modelo": "Regresión logística multinomial (MobileNetV2 congelada)",
        "backbone": cfg["referencia"]["backbone"],
        "dim_caracteristicas": int(X_tr.shape[1]),
        "n_parametros_entrenables": n_params,
        "configs_probadas": len(c_grid),
        "mejor_C": mejor_c,
        "busqueda_C": busqueda,
        "val_f1_macro": round(mejor_f1, 5),
        "test_accuracy": round(acc_te, 5),
        "test_f1_macro": round(f1_te, 5),
        "por_clase_test": {c: {k: round(float(rep[c][k]), 4) for k in ("precision", "recall", "f1-score", "support")}
                           for c in clases},
        "matriz_confusion_test": cm,
        "segundos": segundos,
    }

    if guardar:
        d = RAIZ / cfg["artefactos"]["dir"]
        (d / "models").mkdir(parents=True, exist_ok=True)
        joblib.dump(mejor_pipe, d / "models" / "referencia_logreg.joblib")
        np.savez_compressed(d / "pred_referencia.npz", prob_val=prob_va, y_val=y_va, prob_test=prob_te, y_test=y_te)
        (d / "referencia_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nReferencia (C={mejor_c}, {n_params} params, {segundos}s) -> "
          f"Test Accuracy: {acc_te:.4f} | Test F1 macro: {f1_te:.4f}", flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description="Modelo de referencia del Módulo 2")
    p.add_argument("--config", type=Path, default=RAIZ / "modulo_2_imagenes" / "config.yaml")
    args = p.parse_args()
    entrenar_referencia(cargar_config(args.config))


if __name__ == "__main__":
    main()
