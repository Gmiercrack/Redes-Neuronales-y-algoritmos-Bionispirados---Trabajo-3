# Cacería de la alucinación

Durante el trabajo usamos un asistente de IA. Revisamos lo que nos daba contra los datos, contra las
fuentes oficiales y contra los mismos archivos de resultados. Aquí están los errores que encontramos. Todos pasaron de verdad
y se pueden verificar en el historial del repositorio y en los archivos que citamos. Las respuestas de la IA sí se citan textualmente.

| # | Módulo | Categoría | En una línea |
|---|---|---|---|
| 1 | M1 | Código | El preprocesamiento rellenó con datos inventados casi dos meses de 2024, un año que no existe en la fuente |
| 2 | M1 | Datos del mundo real | La IA aseguró que iba a bajar el regreso Rionegro → Medellín, pero esa serie no existe |
| 3 | M1 | Conceptos | Un ensamble de 30 redes se presentó como si fuera "la red", y parecía ganarle al SARIMA cuando una red sola no le gana |
| 4 | M3 | Código | La tabla de resultados comparaba la mejor semilla de la red contra una sola semilla del aleatorio |
| 5 | M2 | Bibliografía | La IA inventó coautores (Hossain y Rahman), iniciales y título del artículo de Data in Brief de Afridi et al. (2025) |
| 6 | M2 | Código | Umbrales perceptuales laxos (`pHash <= 8`, `dHash <= 8`) con `Union-Find` encadenaron el 89,2 % del dataset en solo 2 mega-clústeres |
| 7 | M2 | Datos del mundo real | El reporte aseguraba que todo el conjunto era de Dhaka con volante a la derecha, pero el 91,1 % son capturas laterales `640×480` con volante a la izquierda y 10 `.jpg` corruptos |

---

## Hallazgo 1 — 2024 relleno con datos que no existen (M1, Código)

**Prompt.** Le pedimos que, mientras terminaba la descarga, escribiera el código para cargar
los datos del Módulo 1 y construir las series de pasajeros por ruta y por día.

**Lo que respondió la IA.** Escribió `datos.py` con esta regla para los días sin registros:

```python
elif imputacion == "estacional":
    for _ in range(8):  # rellena huecos de hasta 8 semanas con el mismo día de la semana anterior
        s["pasajeros"] = s["pasajeros"].fillna(s["pasajeros"].shift(7))
```

**Cómo sospechamos.** La tabla de resumen decía que cada ruta tenía unos 400 días sin registros, y que
eran casi los mismos en las cinco rutas. Eso no parece un hueco al azar; parece que faltaba un bloque grande.

**Evidencia.**
- Al agrupar los días faltantes en bloques seguidos, el más largo es prácticamente todo 2024, en
  todas las rutas. También falta diciembre de 2025.
- Contamos los registros de 2024 en la API de datos.gov.co, para todo el país: 106.498, cuando el
  conjunto completo tiene unos 49 millones de filas. En nuestras rutas había entre 0 y 7 filas en todo 2024.
- Con la regla de arriba, la serie procesada tenía **57 días de enero y febrero de 2024 con valores**,
  copiados de diciembre de 2023. Es demanda que nunca se observó.

**Corrección.** Ahora solo se imputan huecos de hasta 7 días (`max_hueco_imputable` en `config.yaml`).
Los huecos más largos quedan vacíos, marcados con `hueco_largo`, y no se usan para entrenar ni para
evaluar. Los días con muy pocos registros (los sueltos de 2024) se tratan como faltantes
(`min_frac_registros`). Por eso la prueba se hizo en 2025.

**Lección.** Antes de imputar hay que mirar *cuánto* falta y *dónde*. Una gráfica de la serie con los
huecos sombreados (`fig_m1_01_series_demanda.png`) lo habría mostrado de inmediato.

---

## Hallazgo 2 — El regreso Rionegro → Medellín no existe (M1, Datos del mundo real)

**Prompt** Le preguntamos si estaba seguro de qué datos iba a descargar con ese código.

**Lo que respondió la IA.**
> **Lo que bajará:** todos los registros de esas 3 rutas y de sus 3 regresos (`05615→05001`, etc.), solo
> tipo `ORIGEN`. Con eso arma una serie de pasajeros por día para cada una.

**Cómo sospechamos.** En el registro de la descarga aparecieron cinco rutas, no seis. No hubo ni una línea
para `05615->05001`, y la tabla final también tiene cinco filas.

**Evidencia.** La API no devolvió registros de origen para Rionegro → Medellín
(`modulo_1_demanda/data/processed/resumen_rutas.csv`). El conjunto solo incluye despachos que reportan
las terminales habilitadas, así que es probable que en Rionegro no haya una terminal que reporte. Esa
última parte es una explicación posible; no la confirmamos.

**Corrección.** Seguimos con las cinco series que sí existen. Para dimensionar la flota de
Medellín–Rionegro suponemos que el regreso es simétrico a la ida, y así está escrito en `fleet.py` y en
el reporte, como limitación.

**Lección.** Que la IA diga que "sí está seguro" no reemplaza consultar los datos. Una consulta de conteo
a la API para cada ruta, antes de descargar, habría bastado.

---

## Hallazgo 3 — El "promedio de semillas" era un ensamble (M1, Conceptos)

**Prompt.** *"no pero mejor correlo tu, si no gasta tantos tokens. el problema es que quede colgado, solo eso"*
(con eso le pedimos que corriera la búsqueda y las 30 semillas).

**Lo que respondió la IA.** La tabla final de comparación decía:

```
                 modelo  ruta     MAE    RMSE  MASE  cobertura  pinball
                 SARIMA TODAS 320.832 523.925 0.875      0.969  191.542
MLP (media de semillas) TODAS 301.934 497.643 0.806      0.946   70.619
GRU (media de semillas) TODAS 321.506 532.258 0.852      0.940   79.282
```

Leída así, parecía que el MLP le ganaba claramente al SARIMA (0,806 contra 0,875).

**Cómo sospechamos.** El mismo experimento guarda el resultado de cada semilla por separado
(`semillas.csv`), y ahí el MASE del MLP nunca baja de 0,843.

**Evidencia.** El código promediaba las *predicciones* de las 30 redes y después calculaba el error. Eso
es un ensamble de 30 modelos, no el desempeño típico de una red. El desempeño de una red sola, con 30
semillas, es este:

| Modelo | MASE medio ± desv. | mínimo | máximo |
|---|---|---|---|
| MLP, una red | 0,906 ± 0,029 | 0,843 | 0,957 |
| GRU, una red | 0,897 ± 0,030 | 0,852 | 0,994 |
| SARIMA | 0,875 | — | — |

En promedio, **una red sola no le gana al SARIMA**. Solo el ensamble lo supera, y cuesta 30 veces más
entrenamiento.

**Corrección.** La tabla y las figuras ahora dicen "ensamble de 30 semillas", y en el reporte el
desempeño de cada red se toma de `semillas.csv`.

**Lección.** "Promedio de semillas" puede significar promediar *métricas* o promediar *predicciones*, y
dan resultados distintos. Siempre hay que mirar qué hace el código, no solo el nombre de la columna.

---

## Hallazgo 4 — La comparación del recomendador estaba inflada (M3, Código)

**Prompt.** Le enviamos el archivo del conjunto de Kaggle (el mensaje solo tenía el archivo adjunto),
después de pedirle *"Revisa"* el estado del proyecto. Con eso armó el Módulo 3.

**Lo que respondió la IA.** El resumen que nos dio decía:

| Modelo | Recall@10 | NDCG@10 |
|---|---|---|
| Aleatorio | ~0,01 | ~0,004 |
| **Dos torres** (red) | **0,023** | **0,008** |

Y el archivo `metricas_por_k.csv` tenía al aleatorio en **0,0000** para K = 10.

**Cómo sospechamos.** Al armar este documento comparamos esa tabla con `resumen_semillas.json`, que
tiene las 30 semillas, y los números no cuadraban.

**Evidencia.** La tabla usaba **una sola semilla** del aleatorio (que justo no acertó a nadie) contra la
**mejor semilla** de la red, elegida con un conjunto de validación de solo 78 usuarios. Con el promedio
de 30 semillas, para K = 10:

| Modelo | Recall@10 | NDCG@10 |
|---|---|---|
| Aleatorio | 0,0070 | 0,0032 ± 0,0026 |
| MF-BPR | 0,0088 | 0,0037 |
| Dos torres | 0,0102 | 0,0049 |

La red sigue sin separarse del azar: en 8 de las 30 semillas del aleatorio, el NDCG fue igual o mayor
que el promedio de la red.

**Corrección.** Para los modelos que dependen de la semilla, `metricas_por_k.csv` y la figura
`fig_m3_02_metricas_vs_k.png` ahora muestran la media de las 30 semillas en cada K.

**Lección.** Hay que comparar en igualdad de condiciones: o todos con su mejor semilla, o todos con su
promedio. Con un conjunto de prueba tan pequeño (258 usuarios, un acierto vale 0,4 puntos de recall),
una sola semilla no dice nada.

---

## Hallazgo 5 — Autores y título inventados en las referencias del Módulo 2 (M2, Bibliografía)

**Prompt.** Al solicitar a la IA redactar el reporte técnico en `docs/index.html` con bibliografía en formato APA 7.ª edición citando el conjunto de datos y el artículo de *Data in Brief* indicados en el enunciado (`DOI: 10.17632/mzb4b6dff3.1` y `DOI: 10.1016/j.dib.2025.111529`).

**Lo que respondió la IA.** En la sección `#referencias` de `docs/index.html` (líneas 3081–3088 antes de la corrección) escribió textualmente:

```text
Afridi, S., Hossain, M. M., & Rahman, M. M. (2024). Multi-Class Driver Behavior Image Dataset (Version 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1
Afridi, S., Hossain, M. M., & Rahman, M. M. (2025). Multi-class driver behavior image dataset for distracted driving detection. Data in Brief, 60, 111529. https://doi.org/10.1016/j.dib.2025.111529
```

**Cómo sospechamos.** Al auditar la bibliografía del Módulo 2 antes de la entrega final y contrastar cada entrada contra su DOI oficial, llamaron la atención los apellidos genéricos (*Hossain*, *Rahman*) y un título que parecía parafraseado a partir del nombre del repositorio de Mendeley Data.

**Evidencia.** Consulta directa a la API oficial de Crossref (`https://api.crossref.org/works/10.1016/j.dib.2025.111529`, HTTP 200) y al registro público del dataset en Mendeley Data (`10.17632/mzb4b6dff3.1`):
- **Autores reales:** Arafat Sahin Afridi, Arafath Kafy, Nazmun Nessa Moon y Md. Shahriar Shakil (ninguno se apellida *Hossain* ni *Rahman*, y el primer autor firma con dos nombres de pila: `A. S.`).
- **Título real del artículo:** *"A multi-class driver behavior dataset for real-time detection and road safety enhancement"*.
- **Revista, volumen y artículo confirmados:** *Data in Brief*, 60, 111529 (junio de 2025).

**Corrección.** Se actualizaron las entradas `ref-afridi2024` y `ref-afridi2025` en `#referencias` de `docs/index.html` con los autores y el título reales en formato APA 7.ª edición.

**Lección.** Que una IA acierte el DOI y el número de artículo no garantiza que los autores ni el título sean reales; toda referencia bibliográfica debe verificarse directamente contra Crossref, DataCite o el editor primario.

---

## Hallazgo 6 — Encadenamiento transitivo en la partición anti-fuga por umbrales perceptuales laxos (M2, Código)

**Prompt.** Se solicitó implementar `modulo_2_imagenes/src/preprocess.py` con una partición anti-fuga combinando `MD5`, `pHash`, `dHash` y *embeddings* de `MobileNetV2` mediante `Union-Find` para separar `train/val/test` en proporciones `70 / 15 / 15 %`.

**Lo que respondió la IA.** Propuso inicialmente umbrales habituales de deduplicación perceptual en `config.yaml` (`phash_hamming_max: 8`, `dhash_hamming_max: 8`, `emb_cos_min: 0.92`) agrupados por componentes conexas con `Union-Find`.

**Cómo sospechamos.** Aunque la verificación post-partición reportó `0` fugas en todas las métricas, al revisar los conteos por partición `train` concentraba el **89,2 %** del conjunto de datos mientras `val` (`389` imágenes, `5,3 %`) y `test` (`398` imágenes, `5,5 %`) quedaron muy por debajo del 15 % esperado y compuestos casi exclusivamente por fotos de celular y capturas PNG.

**Evidencia.** Auditoría de sensibilidad sobre las `7 276` imágenes válidas (documentada en `Planificacion/resumen_modulo_2.md`, Etapa 1B): `pHash <= 8` detectó `254 579` pares (`255 033` en la primera corrida) y `dHash <= 8` detectó `195 796` pares debido al fondo fijo de cabina en las capturas `640×480`. La transitividad de `Union-Find` fusionó **6 489 imágenes (89,2 %)** en apenas **2 mega-clústeres** (`3 765` y `2 724` imágenes), introduciendo un *domain shift* artificial entre entrenamiento y validación/prueba.

**Corrección.** Se realizó un barrido de sensibilidad (`pHash <= 8, 6, 4, 2`, `dHash <= 2`, `cos >= 0.90, 0.92, 0.94`) y se recalibró `modulo_2_imagenes/config.yaml` a `phash_hamming_max: 2`, `dhash_hamming_max: 2` y `emb_cos_min: 0.92`. Con ello resultaron `1 095` clústeres (el mayor de `437` imágenes, `6,0 %`) y particiones equilibradas (`69,4 % / 15,0 % / 15,6 %`).

**Lección.** En imágenes de cámara fija dentro de una cabina, el cierre transitivo de `Union-Find` amplifica cualquier umbral laxo en mega-clústeres; siempre debe auditarse la distribución de tamaños de clúster y de fuentes visuales por partición, no solo el indicador de «0 fugas».

---

## Hallazgo 7 — Descripción errónea del origen visual y lado del volante del conjunto de imágenes (M2, Datos del mundo real)

**Prompt.** Al solicitar redactar el análisis de datos y la respuesta de generalización a flotas colombianas en `docs/index.html` tomando como referencia la descripción general del conjunto de Afridi et al.

**Lo que respondió la IA.** En la subsección de generalización a flota colombiana de `docs/index.html` (línea 2091 antes de la corrección) escribió textualmente:

> «El conjunto proviene de Dhaka (volante a la derecha, fotos de celular y tráfico urbano diurno), por lo que en buses colombianos (volante izquierdo, cámara fija alta y carretera nocturna) habrá caída por cambio de dominio.»

**Cómo sospechamos.** Al inspeccionar visualmente los mosaicos generados (`fig_m2_02_ejemplos_clases.png` y `fig_m2_09_aciertos_errores.png`) y cruzar `inventario_raw.json` con `metadata_splits.csv`, se observó que la gran mayoría de conductores aparecían sentados con el volante a la izquierda frente a una cámara lateral fija, en marcado contraste con las fotos de celular y PNG de Dhaka con volante a la derecha.

**Evidencia.** Auditoría directa de `modulo_2_imagenes/artifacts/inventario_raw.json`, `modulo_2_imagenes/data/processed/metadata_splits.csv` y `modulo_2_imagenes/artifacts/pred_redes.npz`:
- De los `7 286` archivos crudos, **10 `.jpg` están corruptos** (`PIL.Image.open` falla en 6 de `other_activities` y 4 de `turning`), dejando `7 276` válidos.
- De esas `7 276` imágenes, **6 629 (91,1 %)** son fotogramas `640×480 .jpg` (`img_XXXXX.jpg`) de cámara lateral fija con **volante a la izquierda** (patrón visual coincidente con *State Farm Distracted Driver*, incluyendo posturas de alcanzar atrás en la clase `turning`).
- Solo **647 imágenes (8,9 %)** corresponden a capturas con volante a la derecha en Dhaka: `436` `celular_alta_res` (`6,0 %`), `183` `png_timestamp_rgba` (`2,5 %`) y `28` `otra_resolucion` (`0,4 %`, buses).
- Al desglosar la exactitud en prueba de `MobileNetV2` (mejor semilla) por `fuente_visual`, alcanza **78,2 %** en `640x480_jpg` (`n = 1 072`), pero cae a **50,0 %** en `png_timestamp_rgba` (`n = 58`) y **20,0 %** en `celular_alta_res` (`n = 5`).

**Corrección.** Se actualizaron las subsecciones de datos, evaluación y generalización en `docs/index.html` para reflejar la composición real del repositorio (`91,1 %` lateral con volante a la izquierda vs. `8,9 %` capturas de Dhaka con volante a la derecha) y documentar explícitamente la caída de desempeño por fuente visual.

**Lección.** Nunca asumir que la descripción resumida de un conjunto de datos aplica de manera uniforme a todas las carpetas publicadas; siempre debe inspeccionarse una muestra visual por resolución/formato y desglosar las métricas por subdominio.