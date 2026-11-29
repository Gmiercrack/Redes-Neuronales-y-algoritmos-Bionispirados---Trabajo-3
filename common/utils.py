"""Utilidades compartidas por los tres módulos: configuración, semillas y metrics.json."""
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml


def cargar_config(ruta: Path) -> dict:
    return yaml.safe_load(Path(ruta).read_text(encoding="utf-8"))


def aplicar_set(cfg: dict, overrides: list[str]) -> dict:
    """Aplica overrides 'a.b.c=valor' (el valor se interpreta como YAML)."""
    for item in overrides:
        clave, valor = item.split("=", 1)
        nodo = cfg
        *ruta, hoja = clave.split(".")
        for parte in ruta:
            nodo = nodo.setdefault(parte, {})
        nodo[hoja] = yaml.safe_load(valor)
    return cfg


def fijar_semilla(semilla: int) -> None:
    """Fija las semillas de random, numpy y (si está instalado) torch."""
    random.seed(semilla)
    np.random.seed(semilla)
    os.environ["PYTHONHASHSEED"] = str(semilla)
    try:
        import torch
        torch.manual_seed(semilla)
        torch.cuda.manual_seed_all(semilla)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def resumen_semillas(valores) -> dict:
    v = np.asarray(valores, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max())}


def guardar_metrics(ruta: Path, module: str, model_name: str, trainable_params: int,
                    configs_tested: int, total_compute_min: float, metricas_por_semilla: dict,
                    best_checkpoint: str, figures_dir: str) -> None:
    """Escribe el metrics.json con el formato del Contrato de Artefactos."""
    n = len(next(iter(metricas_por_semilla.values()))) if metricas_por_semilla else 0
    data = {
        "module": module,
        "model_name": model_name,
        "trainable_params": int(trainable_params),
        "search_budget": {"configs_tested": int(configs_tested), "total_compute_min": float(total_compute_min)},
        "seeds_evaluated": n,
        "metrics": {k: resumen_semillas(v) for k, v in metricas_por_semilla.items()},
        "best_checkpoint": best_checkpoint,
        "figures_dir": figures_dir,
    }
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    Path(ruta).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
