"""Evaluación multiclase y política de alertas de seguridad vial (Módulo 2, Tarea 6 y Negocio P1)."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def metricas_multiclase(y_true: np.ndarray, prob: np.ndarray, clases: list[str]) -> dict:
    y_pred = prob.argmax(axis=1)
    rep = classification_report(y_true, y_pred, target_names=clases, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(clases))))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "por_clase": {c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score", "support")}
                      for c in clases},
        "matriz_confusion": cm,
    }


def probabilidad_alerta(prob: np.ndarray, clases: list[str], clases_con_alerta: list[str]) -> np.ndarray:
    """Suma de probabilidades de las clases de conducción distractiva (con alerta)."""
    idx = [clases.index(c) for c in clases_con_alerta]
    return prob[:, idx].sum(axis=1)


def etiqueta_binaria_alerta(y_true: np.ndarray, clases: list[str], clases_con_alerta: list[str]) -> np.ndarray:
    idx = {clases.index(c) for c in clases_con_alerta}
    return np.array([1 if int(y) in idx else 0 for y in y_true], dtype=np.int64)


def barrido_umbrales_alerta(y_true: np.ndarray, prob: np.ndarray, cfg: dict, modelo: str = "") -> pd.DataFrame:
    """Calcula falsas alarmas y distracciones no detectadas por cada 1,000 imágenes para varios umbrales."""
    clases = cfg["datos"]["clases"]
    acfg = cfg["alerta"]
    y_bin = etiqueta_binaria_alerta(y_true, clases, acfg["clases_con_alerta"])
    p_alerta = probabilidad_alerta(prob, clases, acfg["clases_con_alerta"])
    n = len(y_bin)

    filas = []
    for u in acfg["umbrales_barrido"]:
        pred = (p_alerta >= float(u)).astype(np.int64)
        tp = int(((pred == 1) & (y_bin == 1)).sum())
        fp = int(((pred == 1) & (y_bin == 0)).sum())
        fn = int(((pred == 0) & (y_bin == 1)).sum())
        tn = int(((pred == 0) & (y_bin == 0)).sum())
        fa_1000 = 1000.0 * fp / n
        fn_1000 = 1000.0 * fn / n
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        fila = {
            "modelo": modelo,
            "umbral": float(u),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "falsas_alarmas_por_1000": round(fa_1000, 2),
            "distracciones_omitidas_por_1000": round(fn_1000, 2),
            "precision_alerta": round(prec, 4),
            "sensibilidad_alerta": round(rec, 4),
            "f1_alerta": round(f1, 4),
        }
        for k in acfg["costo_relativo_fn"]:
            fila[f"costo_k{k}"] = round(fa_1000 + float(k) * fn_1000, 2)
        filas.append(fila)
    return pd.DataFrame(filas)
