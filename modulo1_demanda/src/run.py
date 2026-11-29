"""Punto de entrada del Módulo 1: un solo comando para cada experimento.

    python -m modulo1_demanda.src.run --config modulo1_demanda/configs/experimento.yaml [--demo] [--set k=v ...]
"""
import argparse
from pathlib import Path

import yaml


def _aplicar_overrides(cfg: dict, overrides: list[str]) -> dict:
    for item in overrides:
        clave, valor = item.split("=", 1)
        nodo = cfg
        *ruta, hoja = clave.split(".")
        for parte in ruta:
            nodo = nodo.setdefault(parte, {})
        nodo[hoja] = yaml.safe_load(valor)
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Módulo 1: pronóstico de demanda y planeación de la operación")
    parser.add_argument("--config", type=Path, default=Path("modulo1_demanda/configs/experimento.yaml"))
    parser.add_argument("--operacion", type=Path, default=Path("modulo1_demanda/configs/operacion.yaml"))
    parser.add_argument("--demo", action="store_true", help="Corrida corta (< 2 min)")
    parser.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR")
    args = parser.parse_args()

    cfg = _aplicar_overrides(yaml.safe_load(args.config.read_text(encoding="utf-8")), args.set)
    if args.demo:
        cfg["red"]["epocas"] = cfg["demo"]["epocas"]
        cfg["busqueda"]["n_configuraciones"] = cfg["demo"]["n_configuraciones"]
        cfg["semillas"]["n_semillas"] = cfg["demo"]["n_semillas"]

    print(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    # TODO: datos -> particiones -> referencia -> redes -> evaluación -> operación -> figuras


if __name__ == "__main__":
    main()
