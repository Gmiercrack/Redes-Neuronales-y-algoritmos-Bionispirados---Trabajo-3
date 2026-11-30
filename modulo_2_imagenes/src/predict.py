"""Contrato de inferencia para la app web (Contrato 3): carga el modelo guardado sin reentrenar.

    from modulo_2_imagenes.src.predict import predict_driver
    res = predict_driver(image_bytes, umbral_alerta=0.50)
"""
import io
from functools import lru_cache
from pathlib import Path

import torch

import pandas as pd
from PIL import Image, ImageOps

from common.utils import cargar_config
from modulo_2_imagenes.src import redes
from modulo_2_imagenes.src.dataset import construir_transforms
from modulo_2_imagenes.src.gradcam import GradCAM, concentracion_central, imagen_a_png_bytes, superponer_mapa

RAIZ = Path(__file__).resolve().parents[2]
CONFIG = RAIZ / "modulo_2_imagenes" / "config.yaml"


@lru_cache(maxsize=1)
def _recursos(familia: str | None = None):
    cfg = cargar_config(CONFIG)
    d = RAIZ / cfg["artefactos"]["dir"]
    if familia is None:
        sem_path = d / "semillas.csv"
        if sem_path.exists():
            sem = pd.read_csv(sem_path)
            familia = str(sem.groupby("familia")["val_f1_macro"].mean().idxmax())
        else:
            familia = "mobilenet_v2"
    ck = torch.load(d / "models" / f"{familia}.pt", map_location="cpu", weights_only=False)
    clases = ck["clases"]
    modelo = redes.construir_modelo(ck["config"], n_clases=len(clases))
    modelo.load_state_dict(ck["estado"])
    modelo.eval()
    tfm = construir_transforms(int(ck["img_size"]), modo="eval")
    return cfg, modelo, clases, tfm, familia


def predict_driver(image_bytes: bytes, umbral_alerta: float = 0.50) -> dict:
    """Clasifica una imagen de conductor y calcula alerta de distracción + mapa Grad-CAM.

    Retorna:
        {
          "clase": str,
          "clase_es": str,
          "modelo": str,
          "probabilidades": {clase: float, ...},
          "probabilidades_es": {nombre_es: float, ...},
          "probabilidad_alerta": float,
          "umbral_alerta": float,
          "alerta": bool,
          "gradcam_png_bytes": bytes,
          "concentracion_central": float,
        }
    """
    cfg, modelo, clases, tfm, familia = _recursos()
    nombres_es = cfg["datos"]["nombres_es"]
    clases_alerta = cfg["alerta"]["clases_con_alerta"]

    with Image.open(io.BytesIO(image_bytes)) as im_raw:
        im = ImageOps.exif_transpose(im_raw).convert("RGB")

    x = tfm(im).unsqueeze(0)
    gcam = GradCAM(modelo)
    try:
        mapa, probs, idx_pred = gcam.calcular(x)
    finally:
        gcam.cerrar()

    clase_pred = clases[idx_pred]
    probs_dict = {c: float(probs[i]) for i, c in enumerate(clases)}
    probs_es = {nombres_es[c]: float(probs[i]) for i, c in enumerate(clases)}
    p_alerta = float(sum(probs_dict[c] for c in clases_alerta))
    superpuesta = superponer_mapa(im.resize((256, 256), Image.Resampling.BILINEAR), mapa)

    return {
        "clase": clase_pred,
        "clase_es": nombres_es[clase_pred],
        "modelo": familia,
        "probabilidades": probs_dict,
        "probabilidades_es": probs_es,
        "probabilidad_alerta": p_alerta,
        "umbral_alerta": float(umbral_alerta),
        "alerta": bool(p_alerta >= float(umbral_alerta)),
        "gradcam_png_bytes": imagen_a_png_bytes(superpuesta),
        "concentracion_central": round(concentracion_central(mapa), 4),
    }
