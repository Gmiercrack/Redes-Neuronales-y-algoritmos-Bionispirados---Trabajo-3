"""Contrato de inferencia para la app (no reentrena).

    from modulo_3_recomendacion.src.predict import recommend_destinations
    recommend_destinations(user_id=2, preferencias=[], k=5)               # usuario existente
    recommend_destinations(None, ["Beaches", "Historical"], k=5)          # usuario nuevo
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from common.utils import cargar_config
from modulo_3_recomendacion.src import datos, modelos

RAIZ = Path(__file__).resolve().parents[2]
PREFERENCIAS = list(datos.PREF_A_TIPO)  # Beaches, Historical, City, Nature, Adventure


@lru_cache(maxsize=1)
def _recursos():
    cfg = cargar_config(RAIZ / "modulo_3_recomendacion" / "config.yaml")
    dest, users, hist, rev = datos.cargar(cfg)
    Xu, Xd = datos.contenido(dest, users)
    d = RAIZ / cfg["artefactos"]["dir"] / "models"
    cargados = {}
    for nombre in ("dos_torres", "dos_torres_contenido"):
        ck = torch.load(d / f"{nombre}.pt", map_location="cpu", weights_only=False)
        c = ck["config"]
        m = modelos.DosTorres(len(users), len(dest), Xu, Xd, c["embedding_dim"], c["ocultas"], c["dropout"], c["usar_id"])
        m.load_state_dict(ck["estado"]); m.eval()
        cargados[nombre] = m
    return cfg, dest, users, hist, rev, Xu, cargados


def _vector_usuario_nuevo(preferencias, Xu):
    tipos = {datos.PREF_A_TIPO[p] for p in preferencias if p in datos.PREF_A_TIPO}
    x = np.zeros(Xu.shape[1], np.float32)
    x[:5] = [t in tipos for t in datos.TIPOS]
    x[5] = 0.5  # género desconocido; adultos y niños quedan en la media (0 estandarizado)
    return x


def recommend_destinations(user_id: int | None, preferencias: list[str], k: int = 5) -> dict:
    """Top-K destinos recomendados y el historial del usuario (si existe)."""
    cfg, dest, users, hist, rev, Xu, mods = _recursos()
    historial, excluir = [], set()
    with torch.no_grad():
        if user_id is not None and 1 <= user_id <= len(users):
            m = mods["dos_torres"]
            u = torch.tensor([user_id - 1])
            s = (m.torre_u(u) @ m.torre_i(torch.arange(len(dest))).T)[0].numpy()
            h = hist[hist.UserID == user_id].merge(dest, on="DestinationID")
            r = rev[rev.UserID == user_id].merge(dest, on="DestinationID")
            historial = ([{"destino": f"{x.Name} (ID {x.DestinationID})", "tipo": x.Type, "fecha": str(x.VisitDate.date()),
                           "calificacion": int(x.ExperienceRating), "fuente": "visita"} for x in h.itertuples()] +
                         [{"destino": f"{x.Name} (ID {x.DestinationID})", "tipo": x.Type, "fecha": None,
                           "calificacion": int(x.Rating), "fuente": "reseña"} for x in r.itertuples()])
            excluir = set(h.DestinationID - 1) | set(r.DestinationID - 1)
            perfil = users.iloc[user_id - 1][["Name", "Preferences", "Gender", "NumberOfAdults", "NumberOfChildren"]].to_dict()
        else:
            m = mods["dos_torres_contenido"]
            m.Xu[0] = torch.tensor(_vector_usuario_nuevo(preferencias, Xu))  # fila temporal para el usuario nuevo
            s = (m.torre_u(torch.tensor([0])) @ m.torre_i(torch.arange(len(dest))).T)[0].numpy()
            m.Xu[0] = torch.tensor(Xu[0])
            perfil = {"Preferences": ", ".join(preferencias) or "(sin preferencias)"}
    s = s.astype(float)
    s[list(excluir)] = -np.inf
    top = np.argsort(-s)[:k]
    recs = [{"DestinationID": int(i + 1), "nombre": dest.Name[i], "tipo": dest.Type[i], "estado": dest.State[i],
             "mejor_epoca": dest.BestTimeToVisit[i], "popularidad": round(float(dest.Popularity[i]), 2),
             "puntaje": round(float(s[i]), 4)} for i in top]
    return {"user_id": user_id, "perfil": perfil, "historial": historial, "recomendaciones": recs,
            "advertencia": "Datos sintéticos: las recomendaciones no superan al azar de forma significativa (ver reporte)."}
