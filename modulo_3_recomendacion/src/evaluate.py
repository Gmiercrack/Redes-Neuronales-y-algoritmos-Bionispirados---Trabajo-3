"""Métricas de ranking del Módulo 3 (cada usuario de prueba tiene un destino relevante: su última visita).

    Precision@K = |top-K ∩ relevantes| / K
    Recall@K    = |top-K ∩ relevantes| / |relevantes|
    NDCG@K      = DCG@K / IDCG@K,  DCG = Σ_k rel_k / log2(k + 1)  (con un relevante: 1/log2(rank+1))
    Cobertura@K = |∪_u top-K(u)| / |catálogo|
    Gini de exposición: desigualdad en cuántas veces aparece cada destino en los top-K.
Se excluyen del ranking los destinos que el usuario ya tiene en entrenamiento (y en validación,
al evaluar prueba).
"""
import numpy as np


def ranking(scores, excluir: dict, usuarios, K):
    s = scores[usuarios].astype(float).copy()
    for f, u in enumerate(usuarios):
        if u in excluir:
            s[f, list(excluir[u])] = -np.inf
    return np.argsort(-s, axis=1)[:, :K]


def metricas(scores, usuarios, relevantes, excluir, K, n_items):
    top = ranking(scores, excluir, usuarios, K)
    hits = top == np.asarray(relevantes)[:, None]
    pos = np.argmax(hits, axis=1)
    hit = hits.any(1)
    ndcg = np.where(hit, 1 / np.log2(pos + 2), 0.0)
    return {"precision": float(hit.mean() / K), "recall": float(hit.mean()), "ndcg": float(ndcg.mean()),
            "cobertura": float(len(np.unique(top)) / n_items)}, top, hit, ndcg


def gini(conteos):
    x = np.sort(np.asarray(conteos, float))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def exposicion(top, n_items):
    return np.bincount(top.ravel(), minlength=n_items)
