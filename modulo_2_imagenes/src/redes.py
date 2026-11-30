"""Redes neuronales del Módulo 2 (Tarea 5):
  (a) CNNPropia: red convolucional diseñada y entrenada desde cero.
  (b) MobileNetV2Transfer: red preentrenada (ImageNet, caché offline) con ajuste fino.

Ambas arquitecturas exponen `.capa_gradcam` para mapas de interpretabilidad Grad-CAM y soportan
GPU CUDA (con aumento de datos vectorizado y precisión mixta AMP) o CPU automáticamente.
"""
import time
from pathlib import Path

import torch
from torch import nn
from torchvision import models

import numpy as np
from sklearn.metrics import f1_score

from common.utils import fijar_semilla
from modulo_2_imagenes.src.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    construir_aug_batch,
    obtener_dispositivo,
)

RAIZ = Path(__file__).resolve().parents[2]


class BloqueConv(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(self.act(self.bn(self.conv(x))))


class CNNPropia(nn.Module):
    """CNN compacta diseñada desde cero: `bloques` etapas Conv-BN-ReLU-MaxPool + GAP + Dropout + Linear."""

    def __init__(self, canales_base: int = 32, bloques: int = 3, dropout: float = 0.3, n_clases: int = 5):
        super().__init__()
        etapas = []
        c_in, c_out = 3, canales_base
        for _ in range(bloques):
            etapas.append(BloqueConv(c_in, c_out))
            c_in = c_out
            c_out = min(c_out * 2, 256)
        self.bloques = nn.Sequential(*etapas)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.cabeza = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, n_clases))
        self.capa_gradcam = self.bloques[-1].act

    def forward(self, x):
        return self.cabeza(self.gap(self.bloques(x)))


class MobileNetV2Transfer(nn.Module):
    """MobileNetV2 preentrenada con ajuste fino de los últimos `capas_descongeladas` bloques."""

    def __init__(self, capas_descongeladas: int = 4, dropout: float = 0.3, n_clases: int = 5):
        super().__init__()
        local_w = RAIZ / "modulo_2_imagenes" / "artifacts" / "models" / "mobilenet_v2_imagenet.pth"
        net = models.mobilenet_v2(weights=None)
        if local_w.exists():
            net.load_state_dict(torch.load(local_w, map_location="cpu", weights_only=True))
        else:
            net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
        for p in net.features.parameters():
            p.requires_grad = False
        if capas_descongeladas > 0:
            for bloque in list(net.features)[-capas_descongeladas:]:
                for p in bloque.parameters():
                    p.requires_grad = True
        net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(net.last_channel, n_clases))
        self.modelo = net
        self.capa_gradcam = self.modelo.features[-1]

    def forward(self, x):
        return self.modelo(x)


def construir_modelo(cfg_red: dict, n_clases: int = 5) -> nn.Module:
    tipo = cfg_red["tipo"]
    if tipo == "cnn_propia":
        return CNNPropia(
            canales_base=int(cfg_red.get("canales_base", 32)),
            bloques=int(cfg_red.get("bloques", 3)),
            dropout=float(cfg_red.get("dropout", 0.3)),
            n_clases=n_clases,
        )
    if tipo == "mobilenet_v2":
        return MobileNetV2Transfer(
            capas_descongeladas=int(cfg_red.get("capas_descongeladas", 4)),
            dropout=float(cfg_red.get("dropout", 0.3)),
            n_clases=n_clases,
        )
    raise ValueError(f"Tipo de red no soportado en Módulo 2: {tipo}")


def n_parametros(modelo: nn.Module) -> tuple[int, int]:
    """Retorna (entrenables, totales)."""
    ent = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in modelo.parameters())
    return int(ent), int(tot)


def _normalizar_batch(x_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, aug=None) -> torch.Tensor:
    x = x_u8.float().div_(255.0)
    if aug is not None:
        x = aug(x)
    return (x - mean) / std


@torch.no_grad()
def evaluar_tensores(modelo: nn.Module, x_u8: torch.Tensor, y_np: np.ndarray, criterio,
                     device: torch.device, mean: torch.Tensor, std: torch.Tensor, batch_size: int = 128):
    modelo.eval()
    perdida_tot, n_tot = 0.0, len(y_np)
    probs = []
    y_t = torch.from_numpy(y_np).long()
    for i in range(0, n_tot, batch_size):
        xb = _normalizar_batch(x_u8[i:i + batch_size].to(device, non_blocking=True), mean, std)
        yb = y_t[i:i + batch_size].to(device, non_blocking=True)
        logits = modelo(xb)
        loss = criterio(logits, yb)
        perdida_tot += float(loss.item()) * len(yb)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    prob_all = np.concatenate(probs, axis=0).astype(np.float32)
    preds = prob_all.argmax(axis=1)
    f1 = float(f1_score(y_np, preds, average="macro"))
    acc = float((preds == y_np).mean())
    return perdida_tot / max(1, n_tot), acc, f1, prob_all


def entrenar(cfg_red: dict, particiones: dict, semilla: int, img_size: int = 128,
             n_clases: int = 5, verbose: bool = False):
    """Entrena con AdamW + CosineAnnealingLR + aumento vectorizado + parada temprana sobre val_loss."""
    fijar_semilla(semilla)
    device = obtener_dispositivo()

    modelo = construir_modelo(cfg_red, n_clases=n_clases).to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    aug = construir_aug_batch(img_size, augmentacion=cfg_red.get("augmentacion", "moderada"))

    x_tr = particiones["train"]["x_u8"]
    y_tr = torch.from_numpy(particiones["train"]["y"]).long()
    x_va = particiones["val"]["x_u8"]
    y_va = particiones["val"]["y"]

    n_tr = len(y_tr)
    bs = int(cfg_red.get("batch_size", 128))
    gen = torch.Generator().manual_seed(int(semilla))

    params_ent = [p for p in modelo.parameters() if p.requires_grad]
    epocas = int(cfg_red.get("epocas", 20))
    paciencia = int(cfg_red.get("paciencia", 5))
    opt = torch.optim.AdamW(params_ent, lr=float(cfg_red["lr"]), weight_decay=float(cfg_red.get("weight_decay", 1e-4)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epocas))
    criterio = nn.CrossEntropyLoss()

    hist = {"ent": [], "val": [], "val_acc": [], "val_f1": []}
    mejor_loss, mejor_f1, mejor_ep, sin_mejora = np.inf, -1.0, 0, 0
    mejor_estado = None
    t0 = time.time()

    for ep in range(epocas):
        modelo.train()
        perm = torch.randperm(n_tr, generator=gen)
        tot_loss, n_seen = 0.0, 0
        for i in range(0, n_tr, bs):
            idx = perm[i:i + bs]
            xb = _normalizar_batch(x_tr[idx].to(device, non_blocking=True), mean, std, aug=aug)
            yb = y_tr[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = modelo(xb)
            loss = criterio(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(params_ent, 1.0)
            opt.step()
            tot_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)
        sched.step()

        loss_ent = tot_loss / max(1, n_seen)
        loss_va, acc_va, f1_va, _ = evaluar_tensores(modelo, x_va, y_va, criterio, device, mean, std)
        hist["ent"].append(loss_ent)
        hist["val"].append(loss_va)
        hist["val_acc"].append(acc_va)
        hist["val_f1"].append(f1_va)

        if loss_va < mejor_loss - 1e-4:
            mejor_loss, mejor_f1, mejor_ep, sin_mejora = loss_va, f1_va, ep, 0
            mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1

        if verbose and (ep % 5 == 0 or ep == epocas - 1 or sin_mejora == 0):
            print(f"    ep {ep:2d} | ent={loss_ent:.4f} | val={loss_va:.4f} | val_acc={acc_va:.4f} | val_f1={f1_va:.4f}",
                  flush=True)
        if sin_mejora >= paciencia:
            break

    modelo.load_state_dict(mejor_estado)
    modelo.cpu().eval()
    hist["mejor_epoca"] = int(mejor_ep)
    hist["mejor_val_loss"] = float(mejor_loss)
    hist["mejor_val_f1"] = float(mejor_f1)
    hist["segundos"] = float(time.time() - t0)
    return modelo, hist


@torch.no_grad()
def predecir_proba(modelo: nn.Module, x_u8: torch.Tensor, etiquetas: np.ndarray,
                   batch_size: int = 128) -> np.ndarray:
    device = obtener_dispositivo()
    modelo = modelo.to(device).eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    criterio = nn.CrossEntropyLoss()
    _, _, _, prob = evaluar_tensores(modelo, x_u8, etiquetas, criterio, device, mean, std, batch_size=batch_size)
    modelo.cpu()
    return prob
