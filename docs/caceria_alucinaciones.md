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
| 5 | M2 | _(lo documenta Gian)_ | |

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



