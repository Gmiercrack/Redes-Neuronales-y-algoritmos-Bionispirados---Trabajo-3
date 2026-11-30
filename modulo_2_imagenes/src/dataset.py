"""Cargador offline común del Módulo 2 (mismos datos, preprocesamiento y splits para todos los modelos).

Lee las imágenes RGB preprocesadas desde `data/processed/imagenes_128.zip` y los metadatos desde
`data/processed/metadata_splits.csv` (sin depender de internet ni de `data/raw/`).
Devuelve tensores contiguos `uint8` (N, 3, H, W) para eliminar cuellos de botella de CPU/PIL
durante la búsqueda de hiperparámetros y las 30 semillas.
"""
import io
import zipfile
from pathlib import Path

import torch
from torchvision import transforms
from torchvision.transforms import v2 as T2

import numpy as np
import pandas as pd
from PIL import Image

RAIZ = Path(__file__).resolve().parents[2]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def obtener_dispositivo() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cargar_metadata(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(RAIZ / cfg["datos"]["archivo_metadata"])


def construir_transforms(img_size: int = 128, modo: str = "eval", augmentacion: str = "moderada"):
    """Transformaciones PIL -> tensor normalizado (usado por referencia.py y predict.py)."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class _AumentoRapidoBatch:
    """Aumento de datos fusionado (afín + brillo/contraste vectorizado, sin flip horizontal)."""

    def __init__(self, grados: float, traslacion: float, escala: tuple[float, float],
                 brillo: float, contraste: float):
        self.afin = T2.RandomAffine(degrees=grados, translate=(traslacion, traslacion), scale=escala)
        self.brillo = brillo
        self.contraste = contraste

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self.afin(x)
        n = x.shape[0]
        if self.contraste > 0:
            c = 1.0 + (torch.rand((n, 1, 1, 1), device=x.device) * 2.0 - 1.0) * self.contraste
            m = x.mean(dim=(2, 3), keepdim=True)
            x = (x - m) * c + m
        if self.brillo > 0:
            b = 1.0 + (torch.rand((n, 1, 1, 1), device=x.device) * 2.0 - 1.0) * self.brillo
            x = x * b
        return x.clamp_(0.0, 1.0)


def construir_aug_batch(img_size: int = 128, augmentacion: str = "moderada"):
    """Aumento de datos vectorizado por lote sobre tensores float [0, 1] (sin flip horizontal)."""
    if augmentacion == "leve":
        return _AumentoRapidoBatch(grados=8, traslacion=0.04, escala=(0.94, 1.04), brillo=0.15, contraste=0.15)
    if augmentacion == "fuerte":
        return _AumentoRapidoBatch(grados=15, traslacion=0.10, escala=(0.82, 1.12), brillo=0.30, contraste=0.30)
    return _AumentoRapidoBatch(grados=10, traslacion=0.06, escala=(0.90, 1.08), brillo=0.20, contraste=0.20)


class DatasetImagenesMemoria(torch.utils.data.Dataset):
    """Compatibilidad con referencia.py (PIL images -> tensor normalizado)."""

    def __init__(self, imagenes: list[Image.Image], etiquetas: np.ndarray, tfm):
        self.imagenes = imagenes
        self.etiquetas = etiquetas.astype(np.int64)
        self.tfm = tfm

    def __len__(self):
        return len(self.imagenes)

    def __getitem__(self, idx: int):
        return self.tfm(self.imagenes[idx]), int(self.etiquetas[idx])


def preparar_particiones(cfg: dict, max_train_por_clase: int | None = None,
                         max_eval_por_clase: int | None = None, semilla_sub: int = 42,
                         incluir_pil: bool = False) -> dict:
    """Devuelve dict con keys 'train', 'val', 'test'; cada una contiene:
    - df: DataFrame filtrado
    - x_u8: tensor uint8 (N, 3, H, W) en RAM (~250 MB total)
    - y: array int64 (N,)
    - imagenes: lista PIL (solo si incluir_pil=True)
    """
    df = cargar_metadata(cfg)
    clases = cfg["datos"]["clases"]
    clase_a_idx = {c: i for i, c in enumerate(clases)}
    img_size = int(cfg["datos"]["img_size"])
    zip_path = RAIZ / cfg["datos"]["archivo_zip_procesado"]

    out = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for sp in ("train", "val", "test"):
            sub = df[df["split"] == sp].copy()
            limite = max_train_por_clase if sp == "train" else max_eval_por_clase
            if limite is not None:
                partes = []
                for c in clases:
                    sc = sub[sub["clase"] == c]
                    if len(sc) > limite:
                        sc = sc.sample(n=limite, random_state=semilla_sub)
                    partes.append(sc)
                sub = pd.concat(partes, ignore_index=True)
            else:
                sub = sub.reset_index(drop=True)

            n = len(sub)
            arr = np.empty((n, img_size, img_size, 3), dtype=np.uint8)
            imgs = [] if incluir_pil else None
            for i, img_id in enumerate(sub["img_id"].tolist()):
                im = Image.open(io.BytesIO(zf.read(img_id))).convert("RGB")
                if im.size != (img_size, img_size):
                    im = im.resize((img_size, img_size), Image.Resampling.BILINEAR)
                arr[i] = np.asarray(im, dtype=np.uint8)
                if incluir_pil:
                    imgs.append(im)
            x_u8 = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
            y = sub["clase"].map(clase_a_idx).to_numpy(dtype=np.int64)
            out[sp] = {"df": sub, "x_u8": x_u8, "y": y}
            if incluir_pil:
                out[sp]["imagenes"] = imgs
    return out
