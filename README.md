# Trabajo 3 — Redes neuronales para series de tiempo, imágenes y recomendación

Redes Neuronales y Algoritmos Bioinspirados — UNAL Medellín, 2026-02.

| Módulo | Carpeta |
|---|---|
| 1. Pronóstico de demanda y planeación de la operación | [`modulo_1_demanda/`](modulo_1_demanda/) |
| 2. Clasificación de conducción distractiva | [`modulo_2_imagenes/`](modulo_2_imagenes/) |
| 3. Recomendación de destinos de viaje | [`modulo_3_recomendacion/`](modulo_3_recomendacion/) |

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## Ejecución (un solo comando por experimento)

```bash
python run_experiment.py --module 1 --demo                                  # demo < 2 min
python run_experiment.py --module 1 --lr 0.001 --cuantil 0.90 --ocupacion 0.85
python run_experiment.py --module 1 --set red.unidades=128                   # cualquier clave del config
```

Cada módulo tiene su `config.yaml`, guarda pesos, figuras y `metrics.json` en `artifacts/`, y expone `src/predict.py` para la app.

## Semillas

Semilla base 42; las 30 corridas usan `base + i` (i = 0…29), fijadas con `common.utils.fijar_semilla`.
