"""Recomendadores del Módulo 3 y su entrenamiento.

Referencias (Tarea 4):
- Aleatorio: puntajes al azar. Sirve de piso: con datos sin señal, nadie debería superarlo.
- Popularidad: número de interacciones de entrenamiento del destino (desempate: Popularity).
- Contenido: +1 si el tipo del destino está entre las preferencias declaradas del usuario
  (desempate: Popularity). No usa interacciones; sirve para usuarios nuevos.
- MF-BPR: factorización de matrices, s(u,i) = p_u · q_i + b_i, entrenada con BPR.

Red neuronal (Tarea 5), dos torres con contenido:
    e_u = MLP_u([emb(u), x_u]),  e_i = MLP_i([emb(i), x_i]),  s(u,i) = e_u · e_i
  x_u: preferencias, género, adultos, niños;  x_i: tipo, estado, temporada, popularidad.
Pérdidas:
- BCE con muestreo de negativos: y=1 para (u,i) observado, y=0 para i' ~ Uniforme(catálogo);
  -[log σ(s_ui) + Σ_j log(1 - σ(s_uj))]  (máxima verosimilitud de un modelo Bernoulli).
- BPR: -log σ(s_ui - s_uj)  (máxima verosimilitud de que el usuario prefiere i sobre j).
"""
import copy
import time

import numpy as np
import torch
from torch import nn

F = nn.functional


# --------------------------------------------------------------------------- referencias
def puntaje_aleatorio(n_u, n_i, semilla):
    return np.random.default_rng(semilla).random((n_u, n_i))


def puntaje_popularidad(ent_u, ent_i, n_u, n_i, popularity):
    cnt = np.bincount(ent_i, minlength=n_i).astype(float)
    s = cnt + 1e-3 * (popularity - popularity.min()) / np.ptp(popularity)
    return np.tile(s, (n_u, 1))


def puntaje_contenido(Xu, Xd, popularity):
    pref, tipo = Xu[:, :5], Xd[:, :5]
    match = pref @ tipo.T
    return match + 1e-3 * (popularity - popularity.min()) / np.ptp(popularity)


# --------------------------------------------------------------------------- redes
class MF(nn.Module):
    def __init__(self, n_u, n_i, d):
        super().__init__()
        self.P = nn.Embedding(n_u, d)
        self.Q = nn.Embedding(n_i, d)
        self.b = nn.Embedding(n_i, 1)
        for e in (self.P, self.Q):
            nn.init.normal_(e.weight, std=0.1)
        nn.init.zeros_(self.b.weight)

    def forward(self, u, i):
        return (self.P(u) * self.Q(i)).sum(-1) + self.b(i).squeeze(-1)

    def todos(self):
        return self.P.weight @ self.Q.weight.T + self.b.weight.T

    def emb_items(self):
        return self.Q.weight


class DosTorres(nn.Module):
    def __init__(self, n_u, n_i, Xu, Xd, d=16, ocultas=32, dropout=0.1, usar_id=True):
        super().__init__()
        self.usar_id = usar_id
        self.register_buffer("Xu", torch.tensor(Xu))
        self.register_buffer("Xd", torch.tensor(Xd))
        du, di = Xu.shape[1], Xd.shape[1]
        if usar_id:
            self.Eu = nn.Embedding(n_u, d)
            self.Ei = nn.Embedding(n_i, d)
            nn.init.normal_(self.Eu.weight, std=0.1)
            nn.init.normal_(self.Ei.weight, std=0.1)
            du, di = du + d, di + d
        self.tu = nn.Sequential(nn.Linear(du, ocultas), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ocultas, d))
        self.ti = nn.Sequential(nn.Linear(di, ocultas), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ocultas, d))

    def torre_u(self, u):
        x = self.Xu[u]
        return self.tu(torch.cat([self.Eu(u), x], -1) if self.usar_id else x)

    def torre_i(self, i):
        x = self.Xd[i]
        return self.ti(torch.cat([self.Ei(i), x], -1) if self.usar_id else x)

    def forward(self, u, i):
        return (self.torre_u(u) * self.torre_i(i)).sum(-1)

    def todos(self):
        n_u, n_i = self.Xu.shape[0], self.Xd.shape[0]
        return self.torre_u(torch.arange(n_u)) @ self.torre_i(torch.arange(n_i)).T

    def emb_items(self):
        return self.torre_i(torch.arange(self.Xd.shape[0]))


def _perdida(modelo, u, i, n_i, k_neg, tipo, gen):
    j = torch.randint(0, n_i, (len(u), k_neg), generator=gen)
    s_pos = modelo(u, i)
    s_neg = modelo(u.unsqueeze(1).expand(-1, k_neg).reshape(-1), j.reshape(-1)).view(-1, k_neg)
    if tipo == "bpr":
        return -F.logsigmoid(s_pos.unsqueeze(1) - s_neg).mean()
    return -(F.logsigmoid(s_pos) + F.logsigmoid(-s_neg).sum(1)).mean()


def entrenar(modelo, ent_u, ent_i, val_u, val_i, excluir_val, cfg_r, semilla, evaluador):
    """Entrena con parada temprana sobre NDCG@K de validación. `evaluador(scores) -> ndcg`."""
    from common.utils import fijar_semilla
    fijar_semilla(semilla)
    gen = torch.Generator().manual_seed(semilla)
    n_i = modelo.Xd.shape[0] if hasattr(modelo, "Xd") else modelo.Q.num_embeddings
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg_r["lr"], weight_decay=cfg_r.get("weight_decay", 0.0))
    U, I = torch.tensor(ent_u), torch.tensor(ent_i)
    hist = {"perdida": [], "val_ndcg": []}
    mejor, estado, mejor_ep, sin = -1, None, 0, 0
    t0 = time.time()
    for ep in range(cfg_r["epocas"]):
        modelo.train()
        perm = torch.randperm(len(U), generator=gen)
        tot = 0.0
        for a in range(0, len(U), cfg_r.get("batch_size", 128)):
            b = perm[a:a + cfg_r.get("batch_size", 128)]
            loss = _perdida(modelo, U[b], I[b], n_i, cfg_r.get("negativos", 1), cfg_r.get("perdida", "bpr"), gen)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        modelo.eval()
        with torch.no_grad():
            nd = evaluador(modelo.todos().numpy())
        hist["perdida"].append(tot / len(U)); hist["val_ndcg"].append(nd)
        if nd > mejor + 1e-6:
            mejor, estado, mejor_ep, sin = nd, copy.deepcopy(modelo.state_dict()), ep, 0
        else:
            sin += 1
        if sin >= cfg_r.get("paciencia", 10):
            break
    modelo.load_state_dict(estado)
    hist.update(mejor_epoca=mejor_ep, segundos=time.time() - t0, mejor_val_ndcg=mejor)
    return modelo, hist


def n_parametros(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
