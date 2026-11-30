"""Punto de entrada único (Contrato CLI).

    python run_experiment.py --module 1 --demo
    python run_experiment.py --module 1 --lr 0.001 --cuantil 0.90 --ocupacion 0.85
    python run_experiment.py --module 2 --umbral 0.65 --epochs 5 --demo
    python run_experiment.py --module 3 --k 10 --embedding_dim 32 --demo
    python run_experiment.py --module 1 --set red.unidades=128     # cualquier clave del config
"""
import argparse
import importlib
from pathlib import Path

try:
    import torch  # noqa: F401  # En Windows evita WinError 1114 si numpy se importa antes que torch+CUDA
except ImportError:
    pass

from common.utils import aplicar_set, cargar_config

MODULOS = {1: "modulo_1_demanda", 2: "modulo_2_imagenes", 3: "modulo_3_recomendacion"}

# Atajos de línea de comandos -> clave del config.yaml de cada módulo
ATAJOS = {
    1: {"lr": "red.lr", "epochs": "red.epocas", "cuantil": "operacion.cuantil",
        "ocupacion": "operacion.ocupacion_objetivo", "ventana": "red.ventana", "tipo": "red.tipo"},
    2: {"lr": "red.lr", "epochs": "red.epocas", "umbral": "alerta.umbral"},
    3: {"lr": "red.lr", "epochs": "red.epocas", "k": "evaluacion.k", "embedding_dim": "red.embedding_dim"},
}


def main():
    p = argparse.ArgumentParser(description="Trabajo 3 — Redes neuronales")
    p.add_argument("--module", type=int, required=True, choices=MODULOS)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--demo", action="store_true", help="Corrida corta (< 2 min)")
    p.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR")
    for nombre in sorted({a for d in ATAJOS.values() for a in d}):
        p.add_argument(f"--{nombre}", default=None)
    args = p.parse_args()

    paquete = MODULOS[args.module]
    cfg = cargar_config(args.config or Path(paquete) / "config.yaml")
    overrides = [f"{clave}={getattr(args, atajo)}" for atajo, clave in ATAJOS[args.module].items()
                 if getattr(args, atajo, None) is not None]
    cfg = aplicar_set(cfg, overrides + args.set)

    importlib.import_module(f"{paquete}.src.run").main(cfg, demo=args.demo)


if __name__ == "__main__":
    main()
