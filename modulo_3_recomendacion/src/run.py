"""Orquestación del Módulo 3. Desde la raíz:

    python run_experiment.py --module 3 --demo          # < 1 min
    python run_experiment.py --module 3                 # todo: referencia, búsqueda, 30 semillas, figuras, negocio
    python run_experiment.py --module 3 --set etapa=figuras
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.utils import resumen_semillas, guardar_metrics
from modulo_3_recomendacion.src import datos, evaluate as ev, modelos

RAIZ = Path(__file__).resolve().parents[2]


class Contexto:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dest, self.users, self.hist, self.rev = datos.cargar(cfg)
        assert (self.users.UserID.to_numpy() == np.arange(1, len(self.users) + 1)).all()
        assert (self.dest.DestinationID.to_numpy() == np.arange(1, len(self.dest) + 1)).all()
        self.n_u, self.n_i = len(self.users), len(self.dest)
        self.part = datos.particionar(cfg, self.hist, self.rev)
        p = self.part
        self.ent_u, self.ent_i = p.ent.UserID.to_numpy() - 1, p.ent.DestinationID.to_numpy() - 1
        self.ent_r = p.ent.rating.to_numpy(float)
        self.val_r, self.te_r = p.val.rating.to_numpy(float), p.prueba.rating.to_numpy(float)
        self.excl_val, self.excl_test = {}, {}
        for u, i in zip(self.ent_u, self.ent_i):
            self.excl_val.setdefault(u, set()).add(i)
            self.excl_test.setdefault(u, set()).add(i)
        for u, i in zip(p.val.UserID - 1, p.val.DestinationID - 1):
            self.excl_test.setdefault(u, set()).add(i)
        self.val_u, self.val_i = p.val.UserID.to_numpy() - 1, p.val.DestinationID.to_numpy() - 1
        self.te_u, self.te_i = p.prueba.UserID.to_numpy() - 1, p.prueba.DestinationID.to_numpy() - 1
        self.n_ent_usuario = np.bincount(self.ent_u, minlength=self.n_u)
        self.popularity = self.dest.Popularity.to_numpy()
        self.Xu, self.Xd = datos.contenido(self.dest, self.users)
        self.K = cfg["evaluacion"]["k"]
        self.dir = RAIZ / cfg["artefactos"]["dir"]
        (self.dir / "figures").mkdir(parents=True, exist_ok=True)
        (self.dir / "models").mkdir(parents=True, exist_ok=True)

    def ndcg_val(self, scores):
        return ev.metricas(scores, self.val_u, self.val_i, self.excl_val, self.K, self.n_i)[0]["ndcg"]

    def prueba(self, scores, K=None, mask=None):
        u, i = self.te_u, self.te_i
        if mask is not None:
            u, i = u[mask], i[mask]
        return ev.metricas(scores, u, i, self.excl_test, K or self.K, self.n_i)


def _por_k(ctx, scores, modelo, semilla):
    filas = []
    for K in ctx.cfg["evaluacion"]["ks"]:
        filas.append({"modelo": modelo, "semilla": semilla, "K": K, **ctx.prueba(scores, K)[0]})
    return filas


def _mf(ctx, semilla, cfg_mf=None):
    c = cfg_mf or ctx.cfg["mf"]
    m = modelos.MF(ctx.n_u, ctx.n_i, c["embedding_dim"])
    cr = {**c, "negativos": 1, "perdida": "bpr", "paciencia": ctx.cfg["red"]["paciencia"], "batch_size": 128}
    return modelos.entrenar(m, ctx.ent_u, ctx.ent_i, ctx.val_u, ctx.val_i, ctx.excl_val, cr, semilla, ctx.ndcg_val)


def _dos_torres(ctx, cr, semilla):
    m = modelos.DosTorres(ctx.n_u, ctx.n_i, ctx.Xu, ctx.Xd, cr["embedding_dim"], cr["ocultas"], cr["dropout"], cr["usar_id"])
    return modelos.entrenar(m, ctx.ent_u, ctx.ent_i, ctx.val_u, ctx.val_i, ctx.excl_val, cr, semilla, ctx.ndcg_val)


def _scores(m):
    m.eval()
    with torch.no_grad():
        return m.todos().numpy()


# --------------------------------------------------------------------------- etapas
def etapa_descriptivo(ctx):
    diag = datos.diagnostico(ctx.dest, ctx.users, ctx.hist, ctx.rev)
    p = ctx.part
    diag["particion"] = {"entrenamiento": len(p.ent), "validacion": len(p.val), "prueba": len(p.prueba),
                         "usuarios_prueba_pocas": int((ctx.n_ent_usuario[ctx.te_u] <= ctx.cfg["evaluacion"]["umbral_pocas"]).sum()),
                         "usuarios_prueba_muchas": int((ctx.n_ent_usuario[ctx.te_u] > ctx.cfg["evaluacion"]["umbral_pocas"]).sum())}
    inter = pd.concat([ctx.hist[["UserID", "DestinationID"]], ctx.rev[["UserID", "DestinationID"]]])
    pu, pi = inter.UserID.value_counts(), inter.DestinationID.value_counts()
    diag["interacciones_por_usuario"] = pu.value_counts().sort_index().to_dict()
    diag["prop_usuarios_1_interaccion"] = float((pu == 1).mean())
    top10 = pi.sort_values(ascending=False).head(int(0.1 * ctx.n_i)).sum() / pi.sum()
    diag["participacion_top10pct_destinos"] = float(top10)
    (ctx.dir / "descriptivo.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False, default=str))
    return diag


def etapa_referencia(ctx):
    n = ctx.cfg["semillas"]["n_semillas"]
    base = ctx.cfg["semillas"]["base"]
    filas, guardar, por_k = [], {}, []
    pop = modelos.puntaje_popularidad(ctx.ent_u, ctx.ent_i, ctx.n_u, ctx.n_i, ctx.popularity)
    cont = modelos.puntaje_contenido(ctx.Xu, ctx.Xd, ctx.popularity)
    for nombre, s in (("Popularidad", pop), ("Contenido (preferencias)", cont)):
        filas.append({"modelo": nombre, "semilla": None, **ctx.prueba(s)[0]})
        guardar[nombre] = s
    mejor_mf, t0 = (-1, None), time.time()
    for k in range(n):
        s_al = modelos.puntaje_aleatorio(ctx.n_u, ctx.n_i, base + k)
        filas.append({"modelo": "Aleatorio", "semilla": base + k, **ctx.prueba(s_al)[0]})
        por_k += _por_k(ctx, s_al, "Aleatorio", base + k)
        m, h = _mf(ctx, base + k)
        s = _scores(m)
        por_k += _por_k(ctx, s, "MF-BPR", base + k)
        filas.append({"modelo": "MF-BPR", "semilla": base + k, "val_ndcg": h["mejor_val_ndcg"], **ctx.prueba(s)[0]})
        if h["mejor_val_ndcg"] > mejor_mf[0]:
            mejor_mf = (h["mejor_val_ndcg"], m)
            guardar["MF-BPR"] = s
            torch.save(m.state_dict(), ctx.dir / "models" / "mf_bpr.pt")
    guardar["Aleatorio"] = modelos.puntaje_aleatorio(ctx.n_u, ctx.n_i, base)
    df = pd.DataFrame(filas)
    df.to_csv(ctx.dir / "referencia_semillas.csv", index=False)
    pd.DataFrame(por_k).to_csv(ctx.dir / "por_k_semillas_referencia.csv", index=False)
    np.savez_compressed(ctx.dir / "scores_referencia.npz", **{k.split()[0]: v.astype(np.float32) for k, v in guardar.items()})
    meta = {"mf_minutos_30_semillas": (time.time() - t0) / 60,
            "mf_parametros": modelos.n_parametros(mejor_mf[1])}
    (ctx.dir / "referencia_meta.json").write_text(json.dumps(meta, indent=2))
    return df


def etapa_busqueda(ctx):
    b = ctx.cfg["busqueda"]
    rng = np.random.default_rng(b["semilla"])
    filas = []
    for k in range(b["n_configuraciones"]):
        hp = {kk: v[rng.integers(len(v))] for kk, v in b["espacio"].items()}
        cr = {**ctx.cfg["red"], **hp}
        m, h = _dos_torres(ctx, cr, ctx.cfg["semillas"]["base"])
        filas.append({"config": k, **hp, "val_ndcg": h["mejor_val_ndcg"], "mejor_epoca": h["mejor_epoca"],
                      "segundos": h["segundos"], "n_parametros": modelos.n_parametros(m)})
        print(f"  dos torres #{k:2d} {hp} -> NDCG@{ctx.K} val {h['mejor_val_ndcg']:.4f} ({h['segundos']:.0f}s)", flush=True)
    df = pd.DataFrame(filas)
    df.to_csv(ctx.dir / "busqueda.csv", index=False)
    mejor = df.sort_values("val_ndcg", ascending=False).iloc[0].to_dict()
    (ctx.dir / "mejor_config.json").write_text(json.dumps(mejor, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    return df


def etapa_ncf(ctx):
    """NCF de clase: búsqueda pequeña (criterio: RMSE de validación) y 30 semillas."""
    c = ctx.cfg["ncf"]
    rng = np.random.default_rng(ctx.cfg["busqueda"]["semilla"])
    base, n = ctx.cfg["semillas"]["base"], ctx.cfg["semillas"]["n_semillas"]

    def entrenar(hp, semilla):
        m = modelos.NCF(ctx.n_u, ctx.n_i, ctx.Xu, ctx.Xd, int(hp["embedding_dim"]), int(hp["ocultas"]), hp["dropout"],
                        centro=float(ctx.ent_r.mean()))
        return modelos.entrenar_ncf(m, ctx.ent_u, ctx.ent_i, ctx.ent_r, ctx.val_u, ctx.val_i, ctx.val_r, {**c, **hp}, semilla)

    bus = []
    for k in range(c["n_configuraciones"]):
        hp = {kk: v[rng.integers(len(v))] for kk, v in c["espacio"].items()}
        m, h = entrenar(hp, base)
        bus.append({"config": k, **hp, "val_rmse": h["mejor_val_rmse"], "segundos": h["segundos"],
                    "n_parametros": modelos.n_parametros(m)})
        print(f"  NCF #{k} {hp} -> RMSE val {h['mejor_val_rmse']:.3f}", flush=True)
    bus = pd.DataFrame(bus)
    bus.to_csv(ctx.dir / "busqueda_ncf.csv", index=False)
    hp = bus.sort_values("val_rmse").iloc[0][list(c["espacio"])].to_dict()
    filas, por_k, mejor = [], [], np.inf
    rmse_media = float(np.sqrt(np.mean((ctx.te_r - ctx.ent_r.mean()) ** 2)))
    for k in range(n):
        m, h = entrenar(hp, base + k)
        m.eval()
        with torch.no_grad():
            s = m.todos().numpy()
            pred_te = m(torch.tensor(ctx.te_u), torch.tensor(ctx.te_i)).numpy()
        rmse = float(np.sqrt(np.mean((ctx.te_r - pred_te) ** 2)))
        filas.append({"modelo": "NCF", "semilla": base + k, "val_rmse": h["mejor_val_rmse"], "rmse_prueba": rmse,
                      "rmse_prueba_media_global": rmse_media, "segundos": h["segundos"], **ctx.prueba(s)[0]})
        por_k += _por_k(ctx, s, "NCF", base + k)
        print(f"  NCF semilla {base + k}: RMSE {rmse:.3f} (media global {rmse_media:.3f})  NDCG@{ctx.K} {filas[-1]['ndcg']:.4f}", flush=True)
        if h["mejor_val_rmse"] < mejor:
            mejor = h["mejor_val_rmse"]
            torch.save({"estado": m.state_dict(), "config": hp, "centro": float(ctx.ent_r.mean())}, ctx.dir / "models" / "ncf.pt")
            np.savez_compressed(ctx.dir / "scores_ncf.npz", ncf=s.astype(np.float32))
            (ctx.dir / "curvas_ncf.json").write_text(json.dumps(h, default=float))
    pd.DataFrame(filas).to_csv(ctx.dir / "semillas_ncf.csv", index=False)
    pd.DataFrame(por_k).to_csv(ctx.dir / "por_k_semillas_ncf.csv", index=False)
    (ctx.dir / "mejor_config_ncf.json").write_text(json.dumps(hp, indent=2, default=float))


def _config_final(ctx):
    m = json.loads((ctx.dir / "mejor_config.json").read_text())
    cr = copy.deepcopy(ctx.cfg["red"])
    for k in ctx.cfg["busqueda"]["espacio"]:
        cr[k] = m[k]
    cr["usar_id"] = str(cr["usar_id"]).lower() == "true"
    for k in ("embedding_dim", "ocultas", "negativos"):
        cr[k] = int(cr[k])
    return cr


def etapa_semillas(ctx):
    cr = _config_final(ctx)
    base, n = ctx.cfg["semillas"]["base"], ctx.cfg["semillas"]["n_semillas"]
    filas, mejor, curvas, por_k = [], -1, None, []
    for k in range(n):
        m, h = _dos_torres(ctx, cr, base + k)
        s = _scores(m)
        por_k += _por_k(ctx, s, "Dos torres", base + k)
        filas.append({"modelo": "Dos torres", "semilla": base + k, "val_ndcg": h["mejor_val_ndcg"],
                      "segundos": h["segundos"], **ctx.prueba(s)[0]})
        print(f"  dos torres semilla {base + k}: NDCG@{ctx.K} prueba {filas[-1]['ndcg']:.4f}", flush=True)
        if h["mejor_val_ndcg"] > mejor:
            mejor, curvas = h["mejor_val_ndcg"], h
            torch.save({"estado": m.state_dict(), "config": cr}, ctx.dir / "models" / "dos_torres.pt")
            np.savez_compressed(ctx.dir / "scores_red.npz", dos_torres=s.astype(np.float32))
    # versión solo contenido para usuarios nuevos (no puede usar el embedding de ID)
    cr_c = {**cr, "usar_id": False}
    m, _ = _dos_torres(ctx, cr_c, base)
    torch.save({"estado": m.state_dict(), "config": cr_c}, ctx.dir / "models" / "dos_torres_contenido.pt")
    np.savez_compressed(ctx.dir / "scores_red_contenido.npz", s=_scores(m).astype(np.float32))
    df = pd.DataFrame(filas)
    df.to_csv(ctx.dir / "semillas.csv", index=False)
    pd.DataFrame(por_k).to_csv(ctx.dir / "por_k_semillas_red.csv", index=False)
    (ctx.dir / "curvas_aprendizaje.json").write_text(json.dumps(curvas, default=float))
    return df


def etapa_resumen(ctx):
    ref = np.load(ctx.dir / "scores_referencia.npz")
    red = np.load(ctx.dir / "scores_red.npz")
    modelos_s = {"Aleatorio": ref["Aleatorio"], "Popularidad": ref["Popularidad"], "Contenido": ref["Contenido"],
                 "MF-BPR": ref["MF-BPR"], "NCF": np.load(ctx.dir / "scores_ncf.npz")["ncf"], "Dos torres": red["dos_torres"]}
    filas = []
    pocas = ctx.n_ent_usuario[ctx.te_u] <= ctx.cfg["evaluacion"]["umbral_pocas"]
    for nombre, s in modelos_s.items():
        for K in ctx.cfg["evaluacion"]["ks"]:
            met, top, _, _ = ctx.prueba(s, K)
            expo = ev.exposicion(top, ctx.n_i)
            filas.append({"modelo": nombre, "K": K, "grupo": "todos", **met, "gini_exposicion": ev.gini(expo)})
            for g, mk in (("pocas", pocas), ("muchas", ~pocas)):
                filas.append({"modelo": nombre, "K": K, "grupo": g, **ctx.prueba(s, K, mk)[0]})
    df = pd.DataFrame(filas)
    # Aleatorio, MF-BPR y Dos torres dependen de la semilla: se reporta la MEDIA de 30 semillas en cada K
    # (no una semilla suelta ni la mejor en validación, que sesgan la comparación).
    sk = pd.concat([pd.read_csv(ctx.dir / f) for f in ("por_k_semillas_referencia.csv", "por_k_semillas_red.csv", "por_k_semillas_ncf.csv")])
    media = sk.groupby(["modelo", "K"])[["precision", "recall", "ndcg", "cobertura"]].mean().reset_index()
    sd = sk.groupby(["modelo", "K"])[["ndcg"]].std().rename(columns={"ndcg": "ndcg_sd"}).reset_index()
    media = media.merge(sd, on=["modelo", "K"]).assign(grupo="todos", fuente="media de 30 semillas")
    gini_ = df[df.grupo == "todos"][["modelo", "K", "gini_exposicion"]]
    media = media.merge(gini_, on=["modelo", "K"], how="left")
    df = pd.concat([df[~((df.grupo == "todos") & df.modelo.isin(media.modelo.unique()))].assign(fuente="semilla elegida por validación"),
                    media], ignore_index=True)
    df.loc[df.modelo.isin(["Popularidad", "Contenido"]), "fuente"] = "determinista"
    df.to_csv(ctx.dir / "metricas_por_k.csv", index=False)
    # Nivel de lugar: los 1000 IDs son copias de 5 lugares. ¿El lugar del primer recomendado es el visitado?
    nombre = ctx.dest.Name.to_numpy()
    lugar = {}
    for n_, s_ in modelos_s.items():
        top1 = ctx.prueba(s_, 1)[1][:, 0]
        lugar[n_] = float((nombre[top1] == nombre[ctx.te_i]).mean())
    lugar["esperado_al_azar"] = float((pd.Series(nombre[ctx.te_i]).value_counts(normalize=True) ** 2).sum())
    (ctx.dir / "acierto_lugar_top1.json").write_text(json.dumps(lugar, indent=2))
    print("Acierto de lugar (top-1):", json.dumps(lugar))

    sem = pd.read_csv(ctx.dir / "semillas.csv")
    rs = pd.read_csv(ctx.dir / "referencia_semillas.csv")
    sn = pd.read_csv(ctx.dir / "semillas_ncf.csv")
    allr = pd.concat([rs, sem, sn])
    resumen = {m: {k: resumen_semillas(g[k]) for k in ("precision", "recall", "ndcg", "cobertura")}
               for m, g in allr.groupby("modelo")}
    # prueba de permutación: ¿la red supera al azar? fracción de semillas aleatorias con NDCG >= media de la red
    al = rs[rs.modelo == "Aleatorio"].ndcg
    resumen["p_valor_red_vs_aleatorio"] = float((al >= sem.ndcg.mean()).mean())
    resumen["p_valor_mf_vs_aleatorio"] = float((al >= rs[rs.modelo == "MF-BPR"].ndcg.mean()).mean())
    resumen["p_valor_ncf_vs_aleatorio"] = float((al >= sn.ndcg.mean()).mean())
    resumen["ncf_rmse_prueba"] = resumen_semillas(sn.rmse_prueba)
    resumen["rmse_prueba_media_global"] = float(sn.rmse_prueba_media_global.iloc[0])
    (ctx.dir / "resumen_semillas.json").write_text(json.dumps(resumen, indent=2))
    bus = pd.read_csv(ctx.dir / "busqueda.csv")
    cr = _config_final(ctx)
    m = modelos.DosTorres(ctx.n_u, ctx.n_i, ctx.Xu, ctx.Xd, cr["embedding_dim"], cr["ocultas"], cr["dropout"], cr["usar_id"])
    guardar_metrics(ctx.dir / "metrics.json", "modulo_3_recomendacion", "DosTorres_contenido",
                    modelos.n_parametros(m), len(bus), float(bus.segundos.sum() / 60),
                    {k: sem[k].tolist() for k in ("precision", "recall", "ndcg", "cobertura")},
                    f"{ctx.cfg['artefactos']['dir']}/models/dos_torres.pt", f"{ctx.cfg['artefactos']['dir']}/figures/")
    t = df[(df.K == ctx.K) & (df.grupo == "todos")].set_index("modelo")
    print(t[["precision", "recall", "ndcg", "cobertura", "gini_exposicion", "fuente"]].round(4).to_string())
    print(json.dumps({k: v for k, v in resumen.items() if k.startswith("p_")}, indent=2))
    return df


def _demo(ctx):
    cr = {**ctx.cfg["red"], "epocas": ctx.cfg["demo"]["epocas"]}
    m, h = _dos_torres(ctx, cr, ctx.cfg["semillas"]["base"])
    filas = [{"modelo": "Aleatorio", **ctx.prueba(modelos.puntaje_aleatorio(ctx.n_u, ctx.n_i, 0))[0]},
             {"modelo": "Popularidad", **ctx.prueba(modelos.puntaje_popularidad(ctx.ent_u, ctx.ent_i, ctx.n_u, ctx.n_i, ctx.popularity))[0]},
             {"modelo": "Dos torres", **ctx.prueba(_scores(m))[0]}]
    print(f"Dos torres: d={cr['embedding_dim']}, pérdida={cr['perdida']}, negativos={cr['negativos']}, "
          f"{modelos.n_parametros(m)} parámetros, {h['segundos']:.1f}s. Métricas en prueba con K={ctx.K}:")
    print(pd.DataFrame(filas).round(4).to_string(index=False))


def main(cfg: dict, demo: bool = False) -> None:
    ctx = Contexto(cfg)
    etapa = cfg.get("etapa", "todo")
    if demo:
        _demo(ctx)
        return
    if etapa in ("todo", "descriptivo"):
        etapa_descriptivo(ctx)
    if etapa in ("todo", "referencia"):
        etapa_referencia(ctx)
    if etapa in ("todo", "busqueda"):
        etapa_busqueda(ctx)
    if etapa in ("todo", "semillas"):
        etapa_semillas(ctx)
    if etapa in ("todo", "ncf"):
        etapa_ncf(ctx)
    if etapa in ("todo", "semillas", "ncf", "resumen"):
        etapa_resumen(ctx)
    if etapa in ("todo", "semillas", "ncf", "figuras"):
        from modulo_3_recomendacion.src import figuras
        figuras.generar_todas(ctx)
    if etapa in ("todo", "semillas", "ncf", "negocio"):
        from modulo_3_recomendacion.src import negocio
        negocio.main(ctx)
