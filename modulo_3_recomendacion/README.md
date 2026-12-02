# Módulo 3 — Recomendación de destinos de viaje

```bash
python run_experiment.py --module 3 --demo                       # < 1 min
python run_experiment.py --module 3                              # todo (≈ 7 min en CPU)
python run_experiment.py --module 3 --k 5 --set etapa=resumen    # métricas con otro K sin reentrenar
```

Datos: Mehra, A. (2024). *Travel Recommendation Dataset* [Conjunto de datos]. Kaggle. Copia en `data/kaggle/`.

## Hallazgo principal: los datos son sintéticos y sin señal
- 1.000 IDs de destino, pero **solo 5 lugares** (200 copias de cada uno con el mismo tipo, estado y temporada).
- 999 usuarios, 999 visitas, 999 reseñas; densidad 0,2 %. 3 fechas de visita, 3 textos de reseña y 3 combinaciones
  de preferencias, cada uno exactamente en tercios.
- Las calificaciones son casi uniformes (1–5) y no dependen de si el destino coincide con las preferencias.
  El tipo visitado coincide con las preferencias en 41,7 % de las visitas (al azar: 40 %).
- Consecuencia: ningún modelo supera al aleatorio de forma significativa (`resumen_semillas.json`).

## Modelos
Aleatorio, popularidad, contenido (reglas de preferencias), MF-BPR (factorización), **NCF como el visto en
clase** (embeddings concatenados + MLP, MSE sobre calificaciones, más variables de contenido) y **dos torres**
con contenido (BCE con negativos). El NCF predice la calificación con RMSE 1,382 en prueba, igual que predecir
la media global (1,380): no hay señal que aprender.

## Archivos de resultados (`artifacts/`)
`descriptivo.json`, `metricas_por_k.csv`, `referencia_semillas.csv`, `semillas.csv`, `resumen_semillas.json`,
`acierto_lugar_top1.json`, `busqueda.csv`, `negocio_p1_usuarios_nuevos.csv`, `negocio_p2_concentracion_lugares.csv`,
`negocio_p3_campana.csv`, `ejemplos_usuarios.json`, `metrics.json`, `figures/fig_m3_01..06`.
