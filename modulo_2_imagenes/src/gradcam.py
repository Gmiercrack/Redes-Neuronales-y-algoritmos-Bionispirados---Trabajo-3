"""Interpretabilidad mediante Grad-CAM (Selvaraju et al., 2017) para el Módulo 2 (Tarea 7).

Calcula el mapa de saliencia de clase sobre `.capa_gradcam`:
    alpha_k^c = (1 / Z) * sum_{i,j} (d y^c / d A_{i,j}^k)
    L_GradCAM^c = ReLU( sum_k alpha_k^c * A^k )

Funciona tanto en CPU como en GPU y genera la imagen superpuesta lista para figuras y Streamlit.
"""
import io

import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image


class GradCAM:
    def __init__(self, modelo: torch.nn.Module, capa_objetivo: torch.nn.Module | None = None):
        self.modelo = modelo
        self.capa = capa_objetivo if capa_objetivo is not None else modelo.capa_gradcam
        self.activaciones = None
        self.gradientes = None
        self._h_fwd = self.capa.register_forward_hook(self._hook_fwd)
        self._h_bwd = self.capa.register_full_backward_hook(self._hook_bwd)

    def _hook_fwd(self, _mod, _inp, out):
        self.activaciones = out.detach()

    def _hook_bwd(self, _mod, _grad_in, grad_out):
        self.gradientes = grad_out[0].detach()

    def cerrar(self):
        self._h_fwd.remove()
        self._h_bwd.remove()

    def calcular(self, x_tensor: torch.Tensor, clase_idx: int | None = None) -> tuple[np.ndarray, np.ndarray, int]:
        """x_tensor: (1, 3, H, W) normalizado. Retorna (mapa [H, W] en [0, 1], probs (C,), clase_usada)."""
        self.modelo.eval()
        # Habilitar gradientes temporalmente incluso si los pesos estaban congelados
        req_prev = [p.requires_grad for p in self.modelo.parameters()]
        for p in self.modelo.parameters():
            p.requires_grad_(True)
        try:
            self.modelo.zero_grad(set_to_none=True)
            logits = self.modelo(x_tensor)
            probs = torch.softmax(logits.detach(), dim=1)[0].cpu().numpy()
            c = int(logits.argmax(dim=1).item()) if clase_idx is None else int(clase_idx)
            score = logits[0, c]
            score.backward()

            # Pesos alpha_k por promedio espacial de gradientes
            pesos = self.gradientes.mean(dim=(2, 3), keepdim=True)
            cam = (pesos * self.activaciones).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(cam, size=x_tensor.shape[-2:], mode="bilinear", align_corners=False)
            cam_np = cam[0, 0].cpu().numpy()
            if cam_np.max() > 1e-8:
                cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
            else:
                cam_np = np.zeros_like(cam_np)
            return cam_np.astype(np.float32), probs.astype(np.float32), c
        finally:
            for p, r in zip(self.modelo.parameters(), req_prev):
                p.requires_grad_(r)
            self.modelo.zero_grad(set_to_none=True)


def superponer_mapa(imagen_rgb: Image.Image, mapa: np.ndarray, alpha: float = 0.45,
                    colormap: str = "jet") -> Image.Image:
    """Superpone el mapa de calor Grad-CAM [0, 1] sobre una imagen PIL RGB."""
    base = np.asarray(imagen_rgb.convert("RGB"), dtype=np.float32) / 255.0
    h, w = base.shape[:2]
    if mapa.shape != (h, w):
        mapa_im = Image.fromarray((np.clip(mapa, 0.0, 1.0) * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
        mapa = np.asarray(mapa_im, dtype=np.float32) / 255.0
    calor = cm.get_cmap(colormap)(mapa)[..., :3].astype(np.float32)
    mezcla = np.clip((1.0 - alpha) * base + alpha * calor, 0.0, 1.0)
    return Image.fromarray((mezcla * 255).astype(np.uint8))


def imagen_a_png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def concentracion_central(mapa: np.ndarray, margen: float = 0.15) -> float:
    """Fracción de masa de saliencia dentro del recuadro central (diagnóstico conductor vs. borde/fondo)."""
    h, w = mapa.shape
    y0, y1 = int(h * margen), int(h * (1.0 - margen))
    x0, x1 = int(w * margen), int(w * (1.0 - margen))
    total = float(mapa.sum())
    if total <= 1e-8:
        return 0.0
    return float(mapa[y0:y1, x0:x1].sum() / total)
