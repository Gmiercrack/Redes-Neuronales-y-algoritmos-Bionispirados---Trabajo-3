"""Redes del Módulo 1 (Tarea 6): MLP con ventana de rezagos y GRU.

Modelo global (uno para todas las rutas) con la ruta como entrada one-hot: hay solo 5 series,
cada una con ~900 ventanas de entrenamiento; un modelo global comparte los patrones de
calendario entre rutas y quintuplica los datos de entrenamiento.

Salida directa a H = 30 días con dos cabezas:
    mu_h = s * softplus(a_h)            pronóstico puntual (media)
    q_h  = mu_h + s * softplus(b_h)     cuantil alto (P90), nunca por debajo de mu_h
donde s es la escala de la ventana de entrada.
"""
import copy
import time

import numpy as np
import torch
from torch import nn

from modulo_1_demanda.src.perdidas import mse_torch, pinball_torch, poisson_torch
from modulo_1_demanda.src.ventanas import N_CAL, Ventanas

F = nn.functional


class MLP(nn.Module):
    def __init__(self, W: int, H: int, n_rutas: int, unidades: int = 64, capas: int = 2, dropout: float = 0.1):
        super().__init__()
        self.H, self.n_rutas = H, n_rutas
        d_in = W + H * N_CAL + n_rutas
        bloques, d = [], d_in
        for _ in range(capas):
            bloques += [nn.Linear(d, unidades), nn.ReLU(), nn.Dropout(dropout)]
            d = unidades
        self.cuerpo = nn.Sequential(*bloques)
        self.salida = nn.Linear(d, 2 * H)

    def forward(self, x, cal_in, cal_out, ruta):
        r = F.one_hot(ruta, self.n_rutas).float()
        z = torch.cat([x, cal_out.flatten(1), r], dim=1)
        return self.salida(self.cuerpo(z))


class GRUNet(nn.Module):
    def __init__(self, W: int, H: int, n_rutas: int, unidades: int = 64, capas: int = 1, dropout: float = 0.1):
        super().__init__()
        self.H, self.n_rutas = H, n_rutas
        self.gru = nn.GRU(1 + N_CAL + n_rutas, unidades, num_layers=capas, batch_first=True,
                          dropout=dropout if capas > 1 else 0.0)
        self.cabeza = nn.Sequential(nn.Linear(unidades + H * N_CAL, unidades), nn.ReLU(),
                                    nn.Dropout(dropout), nn.Linear(unidades, 2 * H))

    def forward(self, x, cal_in, cal_out, ruta):
        r = F.one_hot(ruta, self.n_rutas).float()
        W = x.shape[1]
        seq = torch.cat([x.unsqueeze(-1), cal_in, r.unsqueeze(1).expand(-1, W, -1)], dim=-1)
        _, h = self.gru(seq)
        return self.cabeza(torch.cat([h[-1], cal_out.flatten(1)], dim=1))


def construir(tipo: str, W: int, H: int, n_rutas: int, unidades: int, capas: int, dropout: float) -> nn.Module:
    if tipo == "mlp":
        return MLP(W, H, n_rutas, unidades, capas, dropout)
    if tipo == "gru":
        return GRUNet(W, H, n_rutas, unidades, capas, dropout)
    raise ValueError(f"tipo de red no soportado: {tipo}")


def n_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def _tensores(v: Ventanas):
    y = np.nan_to_num(v.y / v.escala[:, None], nan=0.0)
    mask = np.isfinite(v.y).astype(np.float32)
    return [torch.from_numpy(a) for a in (v.x, v.cal_in, v.cal_out)] + [
        torch.from_numpy(v.ruta), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(mask)]


def _salidas(modelo, H, x, ci, co, r):
    o = modelo(x, ci, co, r)
    mu = F.softplus(o[:, :H]) + 1e-4
    q = mu + F.softplus(o[:, H:])
    return mu, q


def _perdida(cfg_perdida, y, mu, q, mask):
    tipo = cfg_perdida["puntual"]
    tau = cfg_perdida["cuantiles"][0]
    puntual = poisson_torch(y, mu, mask) if tipo == "poisson" else mse_torch(y, mu, mask)
    return puntual + pinball_torch(y, q, mask, tau)


def entrenar(cfg_red: dict, cfg_perdida: dict, ent: Ventanas, val: Ventanas, H: int, n_rutas: int,
             semilla: int, verbose: bool = False):
    """Entrena con Adam (o AdamW si weight_decay > 0) y parada temprana sobre la pérdida de validación.
    Devuelve (modelo con los mejores pesos, historial, época de parada)."""
    from common.utils import fijar_semilla
    fijar_semilla(semilla)
    W = ent.x.shape[1]
    modelo = construir(cfg_red["tipo"], W, H, n_rutas, cfg_red["unidades"], cfg_red["capas"], cfg_red["dropout"])
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg_red["lr"], weight_decay=cfg_red["weight_decay"])
    t_ent, t_val = _tensores(ent), _tensores(val)
    n = len(ent)
    gen = torch.Generator().manual_seed(semilla)
    hist = {"ent": [], "val": []}
    mejor, mejor_estado, mejor_ep, sin_mejora = np.inf, None, 0, 0
    t0 = time.time()
    for ep in range(cfg_red["epocas"]):
        modelo.train()
        perm = torch.randperm(n, generator=gen)
        tot = 0.0
        for i in range(0, n, cfg_red["batch_size"]):
            b = perm[i:i + cfg_red["batch_size"]]
            x, ci, co, r, y, m = (t[b] for t in t_ent)
            mu, q = _salidas(modelo, H, x, ci, co, r)
            loss = _perdida(cfg_perdida, y, mu, q, m)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        modelo.eval()
        with torch.no_grad():
            mu, q = _salidas(modelo, H, *t_val[:4])
            lv = _perdida(cfg_perdida, t_val[4], mu, q, t_val[5]).item()
        hist["ent"].append(tot / n)
        hist["val"].append(lv)
        if lv < mejor - 1e-5:
            mejor, mejor_estado, mejor_ep, sin_mejora = lv, copy.deepcopy(modelo.state_dict()), ep, 0
        else:
            sin_mejora += 1
        if verbose and ep % 10 == 0:
            print(f"    época {ep:3d}  ent {hist['ent'][-1]:.4f}  val {lv:.4f}")
        if sin_mejora >= cfg_red["paciencia"]:
            break
    modelo.load_state_dict(mejor_estado)
    hist["mejor_epoca"] = mejor_ep
    hist["segundos"] = time.time() - t0
    return modelo, hist


def predecir(modelo, v: Ventanas, H: int):
    """Devuelve (mu, q) en pasajeros (escala original), forma (n, H)."""
    modelo.eval()
    t = _tensores(v)
    with torch.no_grad():
        mu, q = _salidas(modelo, H, *t[:4])
    s = v.escala[:, None]
    return mu.numpy() * s, q.numpy() * s
