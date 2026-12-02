"""Datos del Módulo 3: carga, variables de contenido, partición y diagnóstico de la fuente.

Fuente: Mehra, A. (2024). Travel Recommendation Dataset [Conjunto de datos]. Kaggle.
https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset

Partición (Tarea 3): por usuario y por tiempo. La visita más reciente (VisitDate) de cada usuario
con al menos 2 visitas va a prueba; la siguiente más reciente va a validación si al usuario le
queda al menos una en entrenamiento. Las reseñas no tienen fecha y solo se usan en entrenamiento,
excepto si repiten el par (usuario, destino) de una visita de validación o prueba (se descartan).
Ninguna interacción de validación o prueba entra al entrenamiento.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
TIPOS = ["Historical", "Beach", "City", "Nature", "Adventure"]
PREF_A_TIPO = {"Beaches": "Beach", "Historical": "Historical", "City": "City", "Nature": "Nature",
               "Adventure": "Adventure"}


def cargar(cfg):
    d = RAIZ / cfg["datos"]["dir"]
    dest = pd.read_csv(d / "Expanded_Destinations.csv")
    users = pd.read_csv(d / "Final_Updated_Expanded_Users.csv")
    hist = pd.read_csv(d / "Final_Updated_Expanded_UserHistory.csv", parse_dates=["VisitDate"])
    rev = pd.read_csv(d / "Final_Updated_Expanded_Reviews.csv")
    users["tipos_pref"] = users.Preferences.str.split(",\\s*").apply(lambda l: [PREF_A_TIPO[x.strip()] for x in l])
    return dest, users, hist, rev


def diagnostico(dest, users, hist, rev) -> dict:
    """Números que pide el enunciado y evidencia de que los datos son sintéticos."""
    inter = pd.concat([hist[["UserID", "DestinationID"]], rev[["UserID", "DestinationID"]]])
    n_u, n_d = users.UserID.nunique(), dest.DestinationID.nunique()
    pares = inter.drop_duplicates()
    h = hist.merge(users[["UserID", "tipos_pref"]], on="UserID").merge(dest[["DestinationID", "Type"]], on="DestinationID")
    coincide = np.mean([t in p for t, p in zip(h.Type, h.tipos_pref)])
    return {
        "usuarios": int(n_u), "destinos_id": int(n_d), "destinos_nombre_unico": int(dest.Name.nunique()),
        "visitas": int(len(hist)), "resenas": int(len(rev)), "interacciones_totales": int(len(inter)),
        "pares_usuario_destino_unicos": int(len(pares)),
        "densidad": float(len(pares) / (n_u * n_d)),
        "usuarios_con_interaccion": int(inter.UserID.nunique()),
        "escala_experience_rating": [int(hist.ExperienceRating.min()), int(hist.ExperienceRating.max())],
        "escala_rating_resena": [int(rev.Rating.min()), int(rev.Rating.max())],
        "distribucion_experience_rating": hist.ExperienceRating.value_counts().sort_index().to_dict(),
        "fechas_distintas": hist.VisitDate.dt.date.astype(str).value_counts().to_dict(),
        "textos_resena_distintos": rev.ReviewText.value_counts().to_dict(),
        "combinaciones_preferencias": users.Preferences.value_counts().to_dict(),
        "copias_por_nombre_destino": dest.Name.value_counts().to_dict(),
        "visitas_tipo_coincide_preferencia": float(coincide),
        "esperado_al_azar": 2 / 5,
        "rating_medio_si_coincide": float(h[[t in p for t, p in zip(h.Type, h.tipos_pref)]].ExperienceRating.mean()),
        "rating_medio_si_no_coincide": float(h[[t not in p for t, p in zip(h.Type, h.tipos_pref)]].ExperienceRating.mean()),
        "variables_usuario": list(users.columns.drop("tipos_pref")),
        "variables_destino": list(dest.columns),
    }


@dataclass
class Particion:
    ent: pd.DataFrame     # UserID, DestinationID (implícitas)
    val: pd.DataFrame
    prueba: pd.DataFrame


def particionar(cfg, hist, rev) -> Particion:
    rng = np.random.default_rng(cfg["particion"]["semilla"])
    h = hist.assign(_r=rng.random(len(hist))).sort_values(["UserID", "VisitDate", "_r"])
    h["orden_desc"] = h.groupby("UserID").cumcount(ascending=False)  # 0 = más reciente
    h["n"] = h.groupby("UserID").UserID.transform("size")
    prueba = h[(h.n >= 2) & (h.orden_desc == 0)]
    val = h[(h.n >= 3) & (h.orden_desc == 1)]
    ent_h = h.drop(prueba.index).drop(val.index)
    fuera = set(zip(prueba.UserID, prueba.DestinationID)) | set(zip(val.UserID, val.DestinationID))
    ent = ent_h[["UserID", "DestinationID", "ExperienceRating"]].rename(columns={"ExperienceRating": "rating"})
    if cfg["datos"]["usar_resenas"]:
        r = rev[[(u, d) not in fuera for u, d in zip(rev.UserID, rev.DestinationID)]]
        ent = pd.concat([ent, r[["UserID", "DestinationID", "Rating"]].rename(columns={"Rating": "rating"})])
    # un par (usuario, destino) repetido se queda con la calificación media
    ent = ent.groupby(["UserID", "DestinationID"], as_index=False).rating.mean()
    cols = ["UserID", "DestinationID", "ExperienceRating"]
    ren = {"ExperienceRating": "rating"}
    return Particion(ent, val[cols].rename(columns=ren).reset_index(drop=True),
                     prueba[cols].rename(columns=ren).reset_index(drop=True))


def contenido(dest, users):
    """Matrices de contenido. Usuario: preferencias (multi-hot de 5 tipos), género, adultos, niños.
    Destino: tipo (one-hot), estado (one-hot), popularidad (z), temporada (one-hot)."""
    pref = np.array([[t in p for t in TIPOS] for p in users.tipos_pref], dtype=np.float32)
    gen = (users.Gender == "Female").to_numpy(np.float32)[:, None]
    fam = users[["NumberOfAdults", "NumberOfChildren"]].to_numpy(np.float32)
    fam = (fam - fam.mean(0)) / (fam.std(0) + 1e-6)
    Xu = np.hstack([pref, gen, fam])
    tipo = pd.get_dummies(dest.Type).reindex(columns=TIPOS, fill_value=0).to_numpy(np.float32)
    estado = pd.get_dummies(dest.State).to_numpy(np.float32)
    temp = pd.get_dummies(dest.BestTimeToVisit).to_numpy(np.float32)
    pop = ((dest.Popularity - dest.Popularity.mean()) / dest.Popularity.std()).to_numpy(np.float32)[:, None]
    Xd = np.hstack([tipo, estado, temp, pop])
    return Xu, Xd
