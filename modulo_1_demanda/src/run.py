"""Orquestación del Módulo 1. Se lanza desde la raíz: python run_experiment.py --module 1 [--demo]"""
import yaml


def main(cfg: dict, demo: bool = False) -> None:
    if demo:
        cfg["red"]["epocas"] = cfg["demo"]["epocas"]
        cfg["busqueda"]["n_configuraciones"] = cfg["demo"]["n_configuraciones"]
        cfg["semillas"]["n_semillas"] = cfg["demo"]["n_semillas"]

    print(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    # TODO: datos -> particiones -> referencia -> redes (30 semillas) -> evaluate -> fleet -> figuras
    #       -> common.utils.guardar_metrics(artifacts/metrics.json)
