# Módulo 2 — Clasificación de conducción distractiva

Clasificación de imágenes de conductores en cinco comportamientos (`safe_driving`, `turning`, `texting_phone`, `talking_phone`, `other_activities`), interpretabilidad con Grad-CAM y política de alertas para seguridad vial.

## Datos

- **Fuente:** Afridi et al. (2024), *Multi-Class Driver Behavior Image Dataset* (Version 1), Mendeley Data (`DOI: 10.17632/mzb4b6dff3.1`), descrito en *Data in Brief* (`DOI: 10.1016/j.dib.2025.111529`).
- **Offline reproducible:** Los datos crudos (`2.56 GB`) se descargan en `data/raw/` (excluido en `.gitignore`). El entrenamiento y la app consumen únicamente `data/processed/imagenes_128.zip` y `data/processed/metadata_splits.csv` (partición verificada sin fuga de información).

## Estructura

```text
modulo_2_imagenes/
├── config.yaml            # hiperparámetros, anti-fuga, política de alertas y demo
├── data/{raw,processed}/  # raw (ignorado) y processed (comprimido offline + splits)
├── src/
│   ├── datos.py           # descarga Mendeley Data (SHA-256) e inventario crudo
│   ├── preprocess.py      # anti-fuga (MD5 + pHash/dHash + embeddings), split y EDA
│   ├── referencia.py      # regresión logística multinomial sobre MobileNetV2 congelada
│   ├── redes.py           # CNN propia desde cero + MobileNetV2 con ajuste fino
│   ├── evaluate.py        # métricas multiclase, política de alertas y 10 aciertos/errores
│   ├── gradcam.py         # mapas de interpretabilidad Grad-CAM
│   ├── figuras.py         # figuras regenerables desde artifacts/
│   ├── predict.py         # contrato para la app: predict_driver(image_bytes, umbral_alerta)
│   └── run.py             # orquestación desde run_experiment.py
└── artifacts/             # pesos, metrics.json, tablas y figures/
```

## Uso

```bash
python run_experiment.py --module 2 --demo
python run_experiment.py --module 2 --umbral 0.65 --epochs 3 --demo
python run_experiment.py --module 2 --set etapa=figuras
```
