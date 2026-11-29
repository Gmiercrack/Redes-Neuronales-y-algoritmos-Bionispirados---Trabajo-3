# Módulo 1 — Pronóstico de demanda y planeación de la operación

Pronóstico de pasajeros por ruta y por día a 30 días, y dimensionamiento de flota y conductores a partir de ese pronóstico.

## Datos

- **Fuente:** "Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera", Superintendencia de Transporte, datos.gov.co.
- **Municipios:** codificación DIVIPOLA del DANE (fuente oficial).
- **Por reportar:** número de registros y de variables, periodo cubierto, rutas analizadas, significado de las variables según el diccionario e inconsistencias entre diccionario y datos.

| Carpeta | Contenido |
|---|---|
| `data/raw/` | Datos originales descargados (no se versionan si son muy grandes; documentar cómo se obtuvieron) |
| `data/processed/` | Series procesadas que usan los modelos (**sí** se versionan, comprimidas si hace falta) |
| `data/external/` | Festivos, temporadas escolares, DIVIPOLA, etc., con su fuente primaria |

## Estructura

```
modulo1_demanda/
├── configs/
│   ├── experimento.yaml   # rutas, ventanas, hiperparámetros, cuantil, semillas
│   └── operacion.yaml     # capacidad, ocupación, tiempos de ciclo, jornada, costos
├── data/{raw,processed,external}/
├── notebooks/             # exploración y análisis descriptivo
├── src/
│   ├── datos.py           # carga, agregación ruta-día, faltantes y anómalos
│   ├── calendario.py      # variables exógenas conocidas con 30 días de anticipación
│   ├── referencia.py      # ingenuo estacional + SARIMA / ETS / regresión lineal
│   ├── redes.py           # MLP con rezagos + LSTM/GRU/Conv1D
│   ├── perdidas.py        # Poisson / binomial negativa y pérdida cuantílica
│   ├── evaluacion.py      # origen rodante, MAE, RMSE, MASE, cobertura, error por horizonte
│   ├── operacion.py       # flota y conductores a partir del pronóstico
│   ├── figuras.py         # todas las figuras del módulo, regenerables
│   └── run.py             # punto de entrada (un solo comando)
├── models/                # modelos entrenados (la app no reentrena)
├── figures/
└── results/               # métricas en CSV/JSON
```

## Uso (previsto)

```bash
# Experimento completo
python -m modulo1_demanda.src.run --config modulo1_demanda/configs/experimento.yaml

# Demostración (< 2 min)
python -m modulo1_demanda.src.run --config modulo1_demanda/configs/experimento.yaml --demo

# Cambiar parámetros sin editar código
python -m modulo1_demanda.src.run --set modelo.lr=0.0005 operacion.cuantil=0.9
```

## Checklist del enunciado

**Tareas**
- [ ] 1. Caso de uso: quién usa el pronóstico, para qué decisión, con qué anticipación (ninguna variable puede depender de información que no se conozca 30 días antes)
- [ ] 2. Construcción de series: agregación, días sin registros, anómalos (p. ej. despachos con 0 pasajeros)
- [ ] 3. Análisis descriptivo con hipótesis: día de la semana, festivos y puentes, temporadas escolares, Semana Santa, fin de año, pospandemia; tendencia y estacionalidad por ruta
- [ ] 4. Variables exógenas guardadas en el repo y con fuente primaria
- [ ] 5. Referencia: ingenuo estacional + modelo estadístico/lineal
- [ ] 6. Redes: MLP con rezagos + al menos una secuencial (LSTM/GRU/Conv1D); justificar la búsqueda y si es modelo global o por ruta
- [ ] 7. Pérdida para conteos + al menos un cuantil alto (P90)
- [ ] 8. Evaluación: origen rodante a 30 días; MAE, RMSE, MASE por ruta y agregado; error por horizonte (1–7, 8–14, 15–30); cobertura y pérdida cuantílica; al menos una temporada alta en prueba

**Preguntas de negocio** (los parámetros van en `configs/operacion.yaml`, y los que vengan de normas se citan desde la fuente primaria)
- [ ] 1. Flota: fórmula, despachos y vehículos por ruta/día; sensibilidad a ±10 % de demanda
- [ ] 2. Conductores: jornada máxima, descansos, ausentismo; normativa colombiana vigente
- [ ] 3. Valor del pronóstico: puntual vs. cuantil alto; pasajeros sin atender y vehículos-día sobrantes; costo asimétrico
- [ ] 4. Temporada alta: vehículos y conductores adicionales; flota propia, arrendada o convenios

**Limitaciones a discutir**
- [ ] Solo se registran pasajeros que abordan en la terminal de origen
- [ ] El sentido de regreso es otra serie: cómo entra en vueltas y flota
- [ ] Demanda censurada por la oferta

**Fundamentación matemática**
- [ ] Ecuaciones de la arquitectura secuencial
- [ ] Derivación de la pérdida para conteos y de la cuantílica a partir de un modelo probabilístico
- [ ] Definición de MASE, cobertura y pérdida cuantílica
- [ ] Modelo de dimensionamiento de flota y conductores

**Figuras mínimas**
- [ ] Series de demanda por ruta
- [ ] Descomposición tendencia/estacionalidad (semanal y anual) de al menos una ruta
- [ ] Pronóstico vs. real por ruta con banda del cuantil alto
- [ ] Error por horizonte (1–30) por modelo
- [ ] Flota y conductores por día en los 30 días
- [ ] Sensibilidad de la flota a la demanda y al parámetro más influyente
- [ ] Comunes: diagrama de arquitectura, curvas de aprendizaje con parada temprana, búsqueda de hiperparámetros, boxplots de 30 semillas

**Comparación justa**
- [ ] Mismo preprocesamiento y mismas particiones para todos los modelos
- [ ] Presupuesto de búsqueda: número de configuraciones y tiempo de cómputo por familia
- [ ] 30 semillas por red final: media, desviación estándar, mejor y peor
- [ ] Parámetros entrenables de cada modelo
