"""Orquestación del Módulo 2. Se lanza desde la raíz del repositorio:

    python run_experiment.py --module 2 --demo
    python run_experiment.py --module 2 --umbral 0.65 --epochs 3 --demo
    python run_experiment.py --module 2 --set etapa=busqueda
    python run_experiment.py --module 2 --set etapa=semillas
    python run_experiment.py --module 2 --set etapa=resumen
    python run_experiment.py --module 2 --set etapa=figuras
"""
import copy
import json
import secrets
import time
from pathlib import Path

import torch

import numpy as np
import pandas as pd

from common.utils import guardar_metrics, resumen_semillas
from modulo_2_imagenes.src import evaluate as ev
from modulo_2_imagenes.src import redes, referencia
from modulo_2_imagenes.src.dataset import obtener_dispositivo, preparar_particiones

RAIZ = Path(__file__).resolve().parents[2]


def _dir(cfg: dict) -> Path:
    d = RAIZ / cfg["artefactos"]["dir"]
    (d / "models").mkdir(parents=True, exist_ok=True)
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def _obtener_semillas(cfg: dict) -> list[int]:
    n = int(cfg["semillas"]["n_semillas"])
    lista = list(cfg["semillas"].get("lista") or [])
    if len(lista) >= n:
        return [int(s) for s in lista[:n]]
    extras = secrets.SystemRandom().sample(range(1000, 999999), n - len(lista))
    return [int(s) for s in lista] + extras


def _muestrear(espacio: dict, rng: np.random.Generator) -> dict:
    return {k: v[int(rng.integers(len(v)))] for k, v in espacio.items()}


def etapa_busqueda(cfg: dict, particiones: dict) -> pd.DataFrame:
    """Búsqueda aleatoria por familia (criterio de selección: F1 macro en validación)."""
    d = _dir(cfg)
    b = cfg["busqueda"]
    rng = np.random.default_rng(int(b["semilla"]))
    img_size = int(cfg["datos"]["img_size"])
    n_clases = len(cfg["datos"]["clases"])
    semilla_busq = _obtener_semillas(cfg)[0]
    filas = []

    for familia in b["familias"]:
        espacio = b["espacio_cnn"] if familia == "cnn_propia" else b["espacio_transfer"]
        print(f"\n=== Búsqueda aleatoria: {familia} ({b['n_configuraciones']} configs, dispositivo={obtener_dispositivo()}) ===",
              flush=True)
        for k in range(int(b["n_configuraciones"])):
            hp = _muestrear(espacio, rng)
            cr = {**cfg["red"], **hp, "tipo": familia}
            modelo, hist = redes.entrenar(cr, particiones, semilla_busq, img_size=img_size, n_clases=n_clases)
            n_ent, n_tot = redes.n_parametros(modelo)
            fila = {
                "familia": familia,
                "config": k,
                **hp,
                "val_loss": hist["mejor_val_loss"],
                "val_f1_macro": hist["mejor_val_f1"],
                "val_acc": hist["val_acc"][hist["mejor_epoca"]],
                "mejor_epoca": hist["mejor_epoca"],
                "segundos": round(hist["segundos"], 2),
                "n_parametros_entrenables": n_ent,
                "n_parametros_totales": n_tot,
            }
            filas.append(fila)
            print(f"  {familia} #{k:2d} {hp} -> val_f1={fila['val_f1_macro']:.4f} | val_loss={fila['val_loss']:.4f} ({fila['segundos']:.1f}s)",
                  flush=True)

    df = pd.DataFrame(filas)
    df.to_csv(d / "busqueda.csv", index=False)
    mejores = {}
    for f in b["familias"]:
        sub = df[df["familia"] == f].sort_values(["val_f1_macro", "val_loss"], ascending=[False, True]).iloc[0]
        mejores[f] = {k: (None if pd.isna(v) else (int(v) if isinstance(v, (np.integer, int)) else (float(v) if isinstance(v, (np.floating, float)) else v)))
                      for k, v in sub.to_dict().items()}
    (d / "mejores_configs.json").write_text(json.dumps(mejores, indent=2, ensure_ascii=False), encoding="utf-8")
    return df


def _config_final(cfg: dict, familia: str, mejores: dict) -> dict:
    m = mejores[familia]
    cr = {**cfg["red"], "tipo": familia}
    espacio = cfg["busqueda"]["espacio_cnn"] if familia == "cnn_propia" else cfg["busqueda"]["espacio_transfer"]
    for k in espacio:
        v = m[k]
        if k in ("canales_base", "bloques", "capas_descongeladas"):
            cr[k] = int(v)
        elif k == "augmentacion":
            cr[k] = str(v)
        else:
            cr[k] = float(v)
    return cr


def etapa_semillas(cfg: dict, particiones: dict) -> pd.DataFrame:
    """Evalúa la configuración ganadora de cada familia con 30 semillas aleatorias independientes."""
    d = _dir(cfg)
    mejores = json.loads((d / "mejores_configs.json").read_text(encoding="utf-8"))
    semillas = _obtener_semillas(cfg)
    img_size = int(cfg["datos"]["img_size"])
    clases = cfg["datos"]["clases"]
    n_clases = len(clases)
    y_va = particiones["val"]["y"]
    y_te = particiones["test"]["y"]

    filas, preds, curvas = [], {}, {}
    for familia in cfg["busqueda"]["familias"]:
        cr = _config_final(cfg, familia, mejores)
        print(f"\n=== 30 semillas aleatorias: {familia} ({cr}) ===", flush=True)
        mejor_val_f1 = -1.0
        probs_va_all, probs_te_all = [], []
        for idx, sem in enumerate(semillas):
            modelo, hist = redes.entrenar(cr, particiones, sem, img_size=img_size, n_clases=n_clases)
            p_va = redes.predecir_proba(modelo, particiones["val"]["x_u8"], y_va)
            p_te = redes.predecir_proba(modelo, particiones["test"]["x_u8"], y_te)
            m_te = ev.metricas_multiclase(y_te, p_te, clases)
            probs_va_all.append(p_va)
            probs_te_all.append(p_te)
            filas.append({
                "familia": familia,
                "corrida": idx + 1,
                "semilla": sem,
                "val_loss": hist["mejor_val_loss"],
                "val_f1_macro": hist["mejor_val_f1"],
                "test_accuracy": m_te["accuracy"],
                "test_f1_macro": m_te["f1_macro"],
                "mejor_epoca": hist["mejor_epoca"],
                "segundos": round(hist["segundos"], 2),
            })
            print(f"  {familia} [{idx + 1:2d}/{len(semillas)}] sem={sem:6d} -> val_f1={hist['mejor_val_f1']:.4f} | "
                  f"test_acc={m_te['accuracy']:.4f} | test_f1={m_te['f1_macro']:.4f} ({hist['segundos']:.1f}s)",
                  flush=True)
            if hist["mejor_val_f1"] > mejor_val_f1:
                mejor_val_f1 = hist["mejor_val_f1"]
                n_ent, n_tot = redes.n_parametros(modelo)
                torch.save({
                    "estado": modelo.state_dict(),
                    "config": cr,
                    "clases": clases,
                    "img_size": img_size,
                    "semilla": sem,
                    "n_parametros_entrenables": n_ent,
                    "n_parametros_totales": n_tot,
                }, d / "models" / f"{familia}.pt")
                curvas[familia] = hist

        preds[f"{familia}_val"] = np.stack(probs_va_all, axis=0)
        preds[f"{familia}_test"] = np.stack(probs_te_all, axis=0)

    df = pd.DataFrame(filas)
    df.to_csv(d / "semillas.csv", index=False)
    np.savez_compressed(d / "pred_redes.npz", y_val=y_va, y_test=y_te, **preds)
    (d / "curvas_aprendizaje.json").write_text(json.dumps(curvas, indent=2), encoding="utf-8")
    return df


def etapa_resumen(cfg: dict) -> pd.DataFrame:
    """Consolida métricas de comparación justa, metrics.json (Contrato 2) y política de alertas."""
    d = _dir(cfg)
    clases = cfg["datos"]["clases"]
    ref_npz = np.load(d / "pred_referencia.npz")
    ref_meta = json.loads((d / "referencia_meta.json").read_text(encoding="utf-8"))
    red_npz = np.load(d / "pred_redes.npz")
    sem = pd.read_csv(d / "semillas.csv")
    bus = pd.read_csv(d / "busqueda.csv")
    mejores = json.loads((d / "mejores_configs.json").read_text(encoding="utf-8"))
    y_te = red_npz["y_test"]

    filas_cmp = []
    # Baseline
    m_ref = ev.metricas_multiclase(y_te, ref_npz["prob_test"], clases)
    filas_cmp.append({"modelo": "Regresión logística (MobileNetV2 congelada)", "accuracy": m_ref["accuracy"],
                      "f1_macro": m_ref["f1_macro"],
                      **{f"f1_{c}": m_ref["por_clase"][c]["f1-score"] for c in clases}})

    tablas_alerta = [ev.barrido_umbrales_alerta(y_te, ref_npz["prob_test"], cfg, modelo="Referencia (LogReg)")]
    presupuesto = {
        "referencia": {
            "configs_busqueda": int(ref_meta["configs_probadas"]),
            "minutos": round(float(ref_meta["segundos"]) / 60.0, 3),
            "n_parametros_entrenables": int(ref_meta["n_parametros_entrenables"]),
            "test_accuracy": float(m_ref["accuracy"]),
            "test_f1_macro": float(m_ref["f1_macro"]),
        }
    }

    for f in cfg["busqueda"]["familias"]:
        sf = sem[sem["familia"] == f].reset_index(drop=True)
        probs_f = red_npz[f"{f}_test"]
        # Media de métricas de las 30 redes individuales
        ms_ind = [ev.metricas_multiclase(y_te, probs_f[i], clases) for i in range(len(probs_f))]
        filas_cmp.append({
            "modelo": f"{f} (media 30 semillas)",
            "accuracy": float(np.mean([m["accuracy"] for m in ms_ind])),
            "f1_macro": float(np.mean([m["f1_macro"] for m in ms_ind])),
            **{f"f1_{c}": float(np.mean([m["por_clase"][c]["f1-score"] for m in ms_ind])) for c in clases},
        })
        # Mejor semilla (checkpoint guardado)
        idx_mejor = int(sf["val_f1_macro"].idxmax())
        m_best = ms_ind[idx_mejor]
        filas_cmp.append({
            "modelo": f"{f} (mejor semilla)",
            "accuracy": m_best["accuracy"],
            "f1_macro": m_best["f1_macro"],
            **{f"f1_{c}": m_best["por_clase"][c]["f1-score"] for c in clases},
        })
        # Ensamble de 30 semillas
        p_ens = probs_f.mean(axis=0)
        m_ens = ev.metricas_multiclase(y_te, p_ens, clases)
        filas_cmp.append({
            "modelo": f"{f} (ensamble 30 semillas)",
            "accuracy": m_ens["accuracy"],
            "f1_macro": m_ens["f1_macro"],
            **{f"f1_{c}": m_ens["por_clase"][c]["f1-score"] for c in clases},
        })
        tablas_alerta.append(ev.barrido_umbrales_alerta(y_te, probs_f[idx_mejor], cfg, modelo=f"{f} (mejor semilla)"))
        tablas_alerta.append(ev.barrido_umbrales_alerta(y_te, p_ens, cfg, modelo=f"{f} (ensamble 30 semillas)"))

        presupuesto[f] = {
            "configs_busqueda": int((bus["familia"] == f).sum()),
            "minutos_busqueda": round(float(bus[bus["familia"] == f]["segundos"].sum()) / 60.0, 2),
            "minutos_semillas": round(float(sf["segundos"].sum()) / 60.0, 2),
            "n_parametros_entrenables": int(mejores[f]["n_parametros_entrenables"]),
            "n_parametros_totales": int(mejores[f]["n_parametros_totales"]),
            "test_accuracy": resumen_semillas(sf["test_accuracy"]),
            "test_f1_macro": resumen_semillas(sf["test_f1_macro"]),
            "ensamble_test_accuracy": float(m_ens["accuracy"]),
            "ensamble_test_f1_macro": float(m_ens["f1_macro"]),
        }

    df_cmp = pd.DataFrame(filas_cmp)
    df_cmp.to_csv(d / "metricas_prueba.csv", index=False)
    df_alerta = pd.concat(tablas_alerta, ignore_index=True)
    df_alerta.to_csv(d / "alerta_umbrales.csv", index=False)
    (d / "comparacion_justa.json").write_text(json.dumps(presupuesto, indent=2, ensure_ascii=False), encoding="utf-8")

    # Selección de la mejor familia por F1 macro medio en validación (sin tocar test para elegir)
    mejor_fam = max(cfg["busqueda"]["familias"], key=lambda f: float(sem[sem["familia"] == f]["val_f1_macro"].mean()))
    sf_win = sem[sem["familia"] == mejor_fam]
    guardar_metrics(
        d / "metrics.json",
        module="modulo_2_imagenes",
        model_name=f"{mejor_fam}_antifuga",
        trainable_params=int(mejores[mejor_fam]["n_parametros_entrenables"]),
        configs_tested=int((bus["familia"] == mejor_fam).sum()),
        total_compute_min=float(bus[bus["familia"] == mejor_fam]["segundos"].sum()) / 60.0,
        metricas_por_semilla={
            "accuracy": sf_win["test_accuracy"].tolist(),
            "f1_macro": sf_win["test_f1_macro"].tolist(),
            "val_f1_macro": sf_win["val_f1_macro"].tolist(),
        },
        best_checkpoint=f"{cfg['artefactos']['dir']}/models/{mejor_fam}.pt",
        figures_dir=f"{cfg['artefactos']['dir']}/figures/",
    )

    print("\n=== Resumen comparativo en prueba (test) ===")
    print(df_cmp.round(4).to_string(index=False))
    print(f"\nMejor familia (criterio validación): {mejor_fam} -> metrics.json actualizado.")
    return df_cmp


def _demo(cfg: dict) -> None:
    """Corrida de demostración (< 2 minutos) respetando --lr, --epochs, --umbral y --set."""
    t0 = time.time()
    dcfg = cfg["demo"]
    cr = copy.deepcopy(cfg["red"])
    # Si el usuario no pasó --epochs, usa demo.epocas; si sí cambió red.epocas respecto al default (20), respeta el override
    if int(cr["epocas"]) == 20:
        cr["epocas"] = int(dcfg["epocas"])

    particiones = preparar_particiones(
        cfg,
        max_train_por_clase=int(dcfg["max_por_clase_train"]),
        max_eval_por_clase=int(dcfg["max_por_clase_eval"]),
        semilla_sub=int(cfg["semillas"]["base"]),
    )
    clases = cfg["datos"]["clases"]
    img_size = int(cfg["datos"]["img_size"])

    print(f"DEMO Módulo 2 | red={cr['tipo']} | epocas={cr['epocas']} | lr={cr['lr']} | "
          f"umbral={cfg['alerta']['umbral']} | dispositivo={obtener_dispositivo()}", flush=True)
    modelo, hist = redes.entrenar(cr, particiones, int(cfg["semillas"]["base"]),
                                  img_size=img_size, n_clases=len(clases), verbose=True)
    prob_te = redes.predecir_proba(modelo, particiones["test"]["x_u8"], particiones["test"]["y"])
    m_te = ev.metricas_multiclase(particiones["test"]["y"], prob_te, clases)
    n_ent, n_tot = redes.n_parametros(modelo)

    cfg_al = copy.deepcopy(cfg)
    cfg_al["alerta"]["umbrales_barrido"] = [float(cfg["alerta"]["umbral"])]
    alerta_df = ev.barrido_umbrales_alerta(particiones["test"]["y"], prob_te, cfg_al, modelo=cr["tipo"])

    print(f"\nResultado DEMO ({n_ent:,} params entrenables / {n_tot:,} totales | {time.time() - t0:.1f}s):")
    print(f"  Test Accuracy: {m_te['accuracy']:.4f} | Test F1 macro: {m_te['f1_macro']:.4f}")
    print("\nPolítica de alertas en el umbral elegido:")
    cols = ["modelo", "umbral", "falsas_alarmas_por_1000", "distracciones_omitidas_por_1000",
            "precision_alerta", "sensibilidad_alerta"]
    print(alerta_df[cols].to_string(index=False))


def main(cfg: dict, demo: bool = False) -> None:
    if demo:
        _demo(cfg)
        return
    etapa = cfg.get("etapa", "todo")
    if etapa in ("todo", "preprocess"):
        from modulo_2_imagenes.src.preprocess import ejecutar_preprocess
        ejecutar_preprocess(cfg)
    particiones = None
    if etapa in ("todo", "referencia", "busqueda", "semillas"):
        particiones = preparar_particiones(cfg)
    if etapa in ("todo", "referencia"):
        referencia.entrenar_referencia(cfg, particiones=particiones, guardar=True)
    if etapa in ("todo", "busqueda"):
        etapa_busqueda(cfg, particiones)
    if etapa in ("todo", "semillas"):
        etapa_semillas(cfg, particiones)
    if etapa in ("todo", "resumen", "semillas"):
        etapa_resumen(cfg)
    if etapa in ("todo", "figuras", "semillas"):
        try:
            from modulo_2_imagenes.src.figuras import generar_todas
            generar_todas(cfg)
        except ModuleNotFoundError:
            print("Nota: figuras.py aún no implementado (se completará en Etapa 4).", flush=True)
