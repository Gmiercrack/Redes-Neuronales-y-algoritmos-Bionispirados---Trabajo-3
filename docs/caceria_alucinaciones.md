# Cacería de la alucinación

Durante el trabajo usamos un asistente de IA (Claude) para escribir buena parte del código, sugerir
métodos y resumir resultados. Revisamos lo que nos daba contra los datos, contra las fuentes oficiales y
contra los mismos archivos de resultados. Aquí están los errores que encontramos. Todos pasaron de verdad
y se pueden verificar en el historial del repositorio y en los archivos que citamos.

| # | Módulo | Categoría | En una línea |
|---|---|---|---|
| 1 | M1 | Código | El preprocesamiento rellenó con datos inventados casi dos meses de 2024, un año que no existe en la fuente |
| 2 | M1 | Datos del mundo real | La IA aseguró que iba a bajar el regreso Rionegro → Medellín, pero esa serie no existe |
| 3 | M1 | Conceptos | Un ensamble de 30 redes se presentó como si fuera "la red", y parecía ganarle al SARIMA cuando una red sola no le gana |
| 4 | M3 | Código | La tabla de resultados comparaba la mejor semilla de la red contra una sola semilla del aleatorio |
| 5 | M2 | _(lo documenta Gian)_ | |

---

## Hallazgo 1 — 2024 relleno con datos que no existen (M1, Código)

**Prompt.** Mientras se descargaban los datos le escribimos, literalmente: *"se está descargando"*.
Antes le habíamos pedido que armara la carga de datos del Módulo 1, y con ese mensaje siguió con eso.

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

**Prompt.** *"y estas seguro de que datos vas a bajar"*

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

## Hallazgo 5 — Módulo 2

_Pendiente: lo documenta Gian con un error real del Módulo 2._

---

## Verificaciones que no encontraron errores

Las dejamos anotadas porque también son parte del trabajo:
- **Festivos:** el calendario que generó la IA a partir de la Ley 51 de 1983 coincide con los festivos
  oficiales de 2025.
- **Normativa de conductores:** revisamos en las fuentes oficiales la jornada máxima de 10 horas diarias
  (Decreto 1393 de 1970, art. 56) y la de 42 horas semanales desde julio de 2026 (Ley 2101 de 2021).
- **Figura t-SNE del M3:** pensamos que el título "ID + contenido" estaba mal, pero `mejor_config.json`
  confirma `usar_id: true`. El título era correcto.
