# Reglas del proyecto para agentes de código (AGENTS.md)

## 1. Control de Git (OBLIGATORIO)
- **El usuario es el único encargado de ejecutar `git commit`, `git merge`, `git push`, `git pull`, `git checkout`, `git rebase` o cualquier comando de Git**, salvo que lo especifique explícitamente en su instrucción.
- Nunca hagas commits, merges, cambios de rama ni pushes por iniciativa propia.

## 2. Modo Plan
- Presentar siempre el plan o el código propuesto por el chat antes de editar archivos o ejecutar experimentos.
- Proceder a la ejecución únicamente cuando el usuario dé su visto bueno.

## 3. Contratos técnicos del Trabajo 3
- **Punto de entrada único:** Todo experimento se ejecuta desde `run_experiment.py` con soporte para `--module {1,2,3}`, `--config`, `--demo` (< 2 minutos) y overrides por CLI sin editar código fuente.
- **Artefactos estandarizados:** Cada módulo guarda pesos, figuras regenerables en `artifacts/figures/` y métricas de 30 semillas en `artifacts/metrics.json` mediante `common.utils.guardar_metrics`.
- **Inferencia desacoplada:** `app/app.py` solo importa las funciones de inferencia en `modulo_*/src/predict.py` y nunca reentrena modelos.
- **Sin dependencia de internet en ejecución:** Los datos procesados (o comprimidos) deben residir en `data/processed/` y los modelos entrenados en `artifacts/`.
- **Reproducibilidad:** Fijar semillas con `common.utils.fijar_semilla` y mantener versiones fijas (`==`) en `requirements.txt`.
