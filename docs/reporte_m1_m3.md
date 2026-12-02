# Reporte técnico — Módulos 1 y 3

> Secciones del reporte técnico correspondientes al Módulo 1 (pronóstico de demanda y planeación de la
> operación) y al Módulo 3 (recomendación de destinos), con su fundamentación matemática.
> Todas las cifras salen de los archivos de `modulo_1_demanda/artifacts/` y `modulo_3_recomendacion/artifacts/`.
> Antes de entregar: verificar que los DOI de las referencias resuelvan.

---

# Módulo 1 — Pronóstico de demanda y planeación de la operación

## 1.1 Caso de uso

El pronóstico lo usa el **área de operaciones** de la empresa para **programar la flota y los turnos de
conductores del mes siguiente**. La decisión se toma con **30 días de anticipación**: con ese plazo se
pueden arrendar vehículos, negociar convenios y publicar turnos. Por eso el modelo pronostica los días
$t, \dots, t+29$ usando solo información disponible hasta $t-1$. Las únicas variables del futuro que
entran son de calendario (día de la semana, festivos, puentes, Semana Santa, fin de año), que se conocen
con años de anticipación.

## 1.2 Datos

**Fuente.** Superintendencia de Transporte, *Operación de pasajeros y despacho de vehículos en la modalidad
de transporte de pasajeros por carretera* (datos.gov.co, identificador `eh75-8ah6`). Registra los despachos
desde terminales habilitadas, desde el 1 de enero de 2021. El conjunto completo tiene unos 49 millones de
filas y 10 variables; por eso se descargaron por la API solo las rutas analizadas
(`modulo_1_demanda/src/datos.py`).

**Rutas.** Se eligieron entre las de mayor volumen de pasajeros (despachos tipo ORIGEN), con códigos
DIVIPOLA del DANE (`data/external/divipola.csv`):

| Ruta | Código | Registros | Pasajeros/día (media) |
|---|---|---|---|
| Medellín → Rionegro | 05001-05615 | 524.469 | 2.966 |
| Villavicencio → Bogotá | 50001-11001 | 241.881 | 2.410 |
| Bogotá → Villavicencio | 11001-50001 | 164.250 | 1.031 |
| Pereira → Armenia | 66001-63001 | 261.498 | 2.161 |
| Armenia → Pereira | 63001-66001 | 156.449 | 1.136 |

En total, 1.348.547 registros entre el 30 de diciembre de 2020 y abril de 2026. El regreso
Rionegro → Medellín **no tiene registros** de origen en la fuente.

**Variables usadas:** terminal, clase de vehículo, nivel de servicio, municipio de origen y de destino de la
ruta, fecha y hora del despacho, tipo de despacho, número de despachos y número de pasajeros.

**Inconsistencias entre el diccionario y los datos:**
- `TIPO_DESPACHO`: el diccionario dice 1 = origen y 2 = tránsito; en los datos los valores son `ORIGEN`
  (39,1 M filas) y `TRANSITO` (10,1 M filas).
- `CLASE_VEHICULO`: descrita como identificador numérico del RUNT; en los datos es texto (BUS, BUSETA,
  MICROBUS, CAMIONETA, AUTOMOVIL).
- `NIVEL_SERVICIO`: descrito como 1/2/3; en los datos es texto (BASICO, LUJO).
- `MUNICIPIO_DESTINO_RUTA` aparece descrito como departamento, pero contiene códigos de municipio.
- El portal dice "datos desde el 1 de enero de 2021", pero dos rutas empiezan el 30 de diciembre de 2020.
- **2024 casi no existe en la fuente**: en todo el país hay 106.498 registros con fecha de 2024. También
  falta diciembre de 2025.
- El 26 % de las filas son idénticas a otra. Sin un identificador de despacho no se puede saber si son
  despachos distintos o registros duplicados; no se borraron.

## 1.3 Construcción de las series

Las series son de **pasajeros por ruta y por día**, solo con despachos tipo ORIGEN (los de TRÁNSITO volverían
a contar el mismo despacho en terminales intermedias). Decisiones:

- **Días con muy pocos registros** (menos del 10 % de la mediana diaria de la ruta, como los pocos registros
  sueltos de 2024) se tratan como faltantes.
- **Huecos de hasta 7 días** se imputan con el mismo día de la semana anterior. **Huecos más largos** (todo
  2024 y diciembre de 2025) **no se imputan**: quedan marcados y no se usan ni para entrenar ni para evaluar.
- **Anómalos:** se marcan los despachos con 0 pasajeros (5.000 a 24.000 por ruta, con más peso en el
  corredor Bogotá–Villavicencio) y los días con un z robusto mayor a 4 frente a la mediana semanal. Se
  marcan, pero no se borran, porque los picos de puentes son demanda real.

Figura 1: `fig_m1_01_series_demanda.png` (series por ruta con los huecos sombreados).

## 1.4 Análisis descriptivo

Se midió cada efecto como la mediana del cociente entre la demanda del día y la mediana móvil de 28 días
(1,00 = día normal). Resultados (`artifacts/efectos_calendario.csv`, Figura 2):

| Hipótesis | Resultado |
|---|---|
| Día de la semana | Se confirma, con patrón distinto por ruta. En el Eje Cafetero, martes a jueves bajan (0,85–0,90) y sábado y domingo suben (1,14–1,18). En Medellín → Rionegro el domingo es el día más bajo (0,84). |
| Festivos y puentes | Se confirma y es **asimétrico**: el viernes antes del puente, Bogotá → Villavicencio sube a 1,74; el lunes festivo, el regreso Villavicencio → Bogotá sube a 1,56. Los festivos entre semana bajan la demanda. |
| Semana Santa | Fuerte en el corredor del Llano (1,59 de ida, 1,29 de regreso); débil en el Eje Cafetero (1,10); en Medellín → Rionegro baja (0,93). |
| Fin de año | Débil (1,00–1,13) y estimado solo con 2021–2023, porque diciembre de 2025 no está en los datos. |
| Pospandemia | Se confirma: 2021 está muy por debajo y 2022–2023 se estabiliza (Bogotá → Villavicencio pasa de 612 a 1.259 pasajeros/día). 2025 muestra una leve caída. |
| Temporadas escolares | Hay un pico a mitad de año (días 170–190) en la estacionalidad anual, que coincide con vacaciones; no se incluyó como variable por falta de un calendario escolar oficial unificado. |

La descomposición STL de Pereira → Armenia (Figura 3, `fig_m1_03_descomposicion.png`) muestra la tendencia
de recuperación y la estacionalidad semanal. El perfil anual sale de solo tres años, y 2021 trae una caída
fuerte en abril y mayo, así que no debe leerse como un patrón típico.

## 1.5 Variables exógenas

Todas son de calendario y están guardadas en el repositorio:
- **Festivos 2020–2027** (`data/external/festivos_colombia.csv`), generados con la Ley 51 de 1983: los fijos,
  Jueves y Viernes Santo, y los trasladables al lunes siguiente. Las fechas móviles se calculan desde el
  Domingo de Pascua. Se verificó contra el calendario oficial de 2025.
- Puente (sábado a lunes festivo), víspera de puente, lunes festivo de regreso, Semana Santa (Domingo de Ramos
  a Domingo de Pascua), fin de año (15 dic – 10 ene), día de la semana (one-hot) y ciclo anual (seno y coseno).

## 1.6 Modelos de referencia

- **Ingenuo estacional:** repite la última semana observada. Su cuantil alto es el pronóstico multiplicado
  por el percentil 90 de su error relativo en entrenamiento.
- **SARIMA$(1,0,1)(1,1,1)_7$** sobre $\log(1+y)$, con las banderas de calendario como exógenas. Los parámetros
  se estiman hasta el 31 de diciembre de 2023; en cada origen de prueba se filtra la serie con esos
  parámetros fijos y se pronostica a 30 días. El modelo de espacio de estados maneja los faltantes de 2024.

## 1.7 Redes neuronales

Se usó un **modelo global** (uno para las cinco rutas, con la ruta como entrada one-hot): cada ruta tiene
unas 900 ventanas de entrenamiento, y un modelo global comparte los patrones de calendario y quintuplica
los datos. El pronóstico es **directo a 30 días**, con dos salidas: la media y el percentil 90.

- **MLP:** entrada = 28 rezagos normalizados + calendario de los 30 días futuros (30 × 15) + ruta (5);
  2 capas densas de 128 con ReLU; salida de 60 valores. **86.204 parámetros.**
- **GRU:** secuencia de 28 pasos (pasajeros normalizados + 15 de calendario + 5 de ruta); GRU de 2 capas y
  64 unidades; el estado final se concatena con el calendario futuro y pasa por una capa densa. **78.524
  parámetros.**

Las salidas son $\mu_h = s\cdot\mathrm{softplus}(a_h)$ y $q_h = \mu_h + s\cdot\mathrm{softplus}(b_h)$, donde
$s$ es la media de la ventana de entrada; así el P90 nunca queda por debajo de la media.

**Búsqueda de hiperparámetros:** aleatoria (Bergstra y Bengio, 2012), 12 configuraciones por familia sobre
ventana {14, 28, 56}, unidades {32, 64, 128}, capas {1, 2}, dropout {0; 0,1; 0,3}, tasa de aprendizaje
{3·10⁻⁴, 10⁻³, 3·10⁻³} y weight decay {0, 10⁻⁴, 10⁻³}, con AdamW y parada temprana (paciencia 20) sobre la
pérdida de validación. Figuras 4 y 5.

## 1.8 Evaluación

- **Particiones:** entrenamiento con objetivos hasta el 31-ago-2023; validación hasta el 31-dic-2023;
  prueba con **origen rodante** en 2025, un origen cada 7 días entre el 1 de marzo y el 25 de octubre
  (35 orígenes × 5 rutas). La prueba incluye **Semana Santa 2025** y las vacaciones de mitad de año.
- Todos los modelos usan exactamente las mismas ventanas de prueba.
- **30 semillas** por red final (semilla base 42).

**Resultados agregados en prueba** (`artifacts/metricas_prueba.csv`):

| Modelo | MAE | RMSE | MASE | Cobertura P90 | Pinball P90 |
|---|---|---|---|---|---|
| Ingenuo estacional | 414,1 | 678,7 | 1,178 | 0,899 | 128,3 |
| SARIMA | 320,8 | 523,9 | **0,875** | 0,969 | 191,5 |
| MLP, una red (media de 30 semillas) | 331,6 | 527,8 | 0,906 ± 0,029 | 0,914 | 77,1 |
| GRU, una red (media de 30 semillas) | 334,8 | 546,4 | 0,897 ± 0,030 | 0,929 | 81,7 |
| MLP, ensamble de 30 semillas | 301,9 | 497,6 | 0,806 | 0,946 | 70,6 |

**Error por horizonte** (MASE, Figura 7):

| Modelo | 1–7 días | 8–14 días | 15–30 días |
|---|---|---|---|
| Ingenuo estacional | 1,061 | 1,190 | 1,225 |
| SARIMA | 0,785 | 0,872 | 0,917 |
| MLP (ensamble) | 0,700 | 0,783 | 0,864 |

**Lectura.** Una red sola **no** le gana al SARIMA en el pronóstico puntual; solo el ensamble de 30 redes
lo supera, a cambio de 30 veces más entrenamiento. Donde la red sí aporta es en el **cuantil alto**: su
banda P90 tiene una pérdida cuantílica de ~77 frente a 192 del SARIMA, cuya banda es demasiado ancha
(cubre el 97 % en lugar del 90 %). El error crece con el horizonte en todos los modelos. La mayor falla
común es Villavicencio → Bogotá, que cayó a la mitad entre septiembre y octubre de 2025 sin que ningún
modelo lo anticipara (Figura 6).

## 1.9 Preguntas de negocio

Los parámetros están en `config.yaml` (sección `operacion`). Los de norma llevan su fuente; los marcados
como SUPUESTO son decisiones del equipo y su efecto se mide en la sensibilidad.

| Parámetro | Valor | Fuente |
|---|---|---|
| Capacidad por clase | Bus 41, buseta 25, microbús 19, camioneta 9 | Percentil 99 de pasajeros por despacho en los datos |
| Ocupación objetivo | 80 % | Supuesto |
| Horas de operación | 18 h/día | Supuesto (los datos muestran despachos de 0 a 23 h) |
| Tiempo de viaje (ida) | 1 h (Medellín–Rionegro, Armenia–Pereira), 3 h (Bogotá–Villavicencio) | Supuesto |
| Alistamiento por extremo | 0,5 h | Supuesto |
| Jornada máxima diaria | 10 h | Decreto 1393 de 1970, art. 56 |
| Jornada máxima semanal | 42 h (desde julio de 2026) | Ley 2101 de 2021 |
| Ausentismo | 5 % | Supuesto |

**P1. Flota.** Con el P90, en los próximos 30 días después del último dato se necesitan como máximo
29 vehículos en Medellín–Rionegro, 113 en Bogotá–Villavicencio y 30 en Armenia–Pereira (Figura 10). Con
±10 % de demanda, la flota cambia alrededor de ±10 %. La ocupación objetivo y la capacidad pesan lo mismo,
pero en sentido contrario. Las horas de operación y el tiempo de viaje mueven la flota a saltos, porque
cambian cuántas vueltas completas caben en el día (Figura 11).

**P2. Conductores.** La planta para cubrir la semana más cargada, con jornada de 42 h y 5 % de
ausentismo, es de 73 conductores en Medellín–Rionegro, 195 en Bogotá–Villavicencio y 73 en
Armenia–Pereira.

**P3. Valor del pronóstico.** Sobre la prueba de 2025 (`negocio_p3_valor_pronostico.csv`):

| Se dimensiona con | Pasajeros sin atender | Despachos sobrantes |
|---|---|---|
| Media (ensamble MLP) | 20.985 (0,84 %) | 11.511 |
| P90 (ensamble MLP) | 4.507 (0,18 %) | 36.221 |
| Media (SARIMA) | 49.508 (1,99 %) | 10.256 |
| P90 (SARIMA) | 2.009 (0,08 %) | 112.294 |

Con el P90 de la red se atienden ~16.500 pasajeros más, a cambio de ~24.700 despachos adicionales. Conviene
usar el P90 solo si dejar sin servicio una carga completa de vehículo cuesta más de unas 35 veces lo que
cuesta un despacho de más. El P90 del SARIMA es tan conservador que casi duplica los despachos.

**P4. Temporada alta.** En Semana Santa 2025, frente a una semana normal de mayo:

| Corredor | Vehículos adicionales | Conductores adicionales |
|---|---|---|
| Bogotá – Villavicencio | ~65 | ~92 |
| Armenia – Pereira | ~12 | ~21 |
| Medellín – Rionegro | ~4 | ~5 |

**Recomendación.** Para picos cortos y previsibles, como Semana Santa, conviene **arrendar o hacer
convenios** en vez de comprar flota propia: los ~65 vehículos extra del corredor del Llano solo se
necesitan unos pocos días al año. La flota propia debe cubrir la demanda de una semana normal.

## 1.10 Limitaciones

- **Solo se registran los pasajeros que abordan en la terminal de origen.** Los que suben en la vía o en
  terminales intermedias (TRÁNSITO) no están en la serie.
- **El sentido de regreso es otra serie.** En el cálculo de flota, cada vuelta cubre un despacho en cada
  sentido y manda el sentido con más demanda. Para Medellín–Rionegro, sin datos de regreso, se supuso
  simetría.
- **La demanda está censurada por la oferta:** si un día no había más sillas, la serie muestra lo vendido,
  no lo que se quería viajar. Esto subestima los picos.
- Los tiempos de viaje, la ocupación objetivo y el ausentismo son supuestos.
- Sin 2024, el modelo no vio la transición entre 2023 y 2025.

---

# Módulo 3 — Recomendación de destinos

## 3.0 Caso de uso

- **Canal:** la página web y la app de la empresa, en la sección "Inspírate" de la línea de turismo
  internacional en India.
- **Momento:** cuando el cliente inicia sesión y entra a esa sección, y otra vez en el correo de
  confirmación después de comprar un pasaje (para sugerir el siguiente viaje).
- **Cuántos destinos se muestran:** **K = 10**, en un carrusel; en el correo se muestran los primeros 3.
  K se puede cambiar desde la línea de comandos (`--k`).
- **Información disponible en ese momento:**
  - *Cliente registrado:* su perfil (preferencias declaradas al registrarse, género, número de adultos y
    de niños) y su historial de visitas y reseñas.
  - *Cliente nuevo:* solo las preferencias que marca al registrarse; no hay historial, por eso se
    evaluó por separado (pregunta de negocio 1).
  - No se usa información de la sesión actual (búsquedas o clics), porque el conjunto de datos no la tiene.

## 3.1 Datos y diagnóstico

**Fuente:** Mehra (2024), *Travel Recommendation Dataset*, Kaggle. Copia en `data/kaggle/`.

| Medida | Valor |
|---|---|
| Usuarios | 999 |
| Destinos (IDs) | 1.000 |
| Visitas (historial) | 999 |
| Reseñas | 999 |
| Densidad de la matriz usuario–destino | 0,2 % |
| Escala de calificación | 1 a 5 (visitas y reseñas) |

**Los datos son sintéticos y no tienen señal.** Evidencia (`artifacts/descriptivo.json`):
- Los 1.000 IDs son **5 lugares** (Taj Mahal, Goa Beaches, Jaipur City, Kerala Backwaters, Leh Ladakh),
  repetidos 200 veces cada uno con el mismo tipo, estado y temporada.
- Hay solo 3 fechas de visita, 3 textos de reseña y 3 combinaciones de preferencias, cada uno exactamente
  en tercios (333 + 333 + 333).
- Las calificaciones son casi uniformes y no dependen de las preferencias: 2,91 si el destino coincide con
  las preferencias del usuario y 2,90 si no.
- El tipo visitado coincide con las preferencias en el 41,7 % de las visitas; al azar, el 40 %.

**Implicación:** ningún modelo puede aprender gustos reales. Cualquier resultado muy bueno indicaría una
fuga de información, no un buen modelo.

## 3.2 Partición

Por usuario y por tiempo: la visita más reciente de cada usuario con al menos 2 visitas va a prueba
(258 usuarios), y la siguiente a validación si al usuario le queda al menos una en entrenamiento
(78 usuarios). Las reseñas, que no tienen fecha, solo se usan en entrenamiento, y se descartan las que
repiten un par de validación o prueba. Ninguna interacción de validación o prueba entra al entrenamiento.

## 3.3 Modelos

| Modelo | Qué hace | Señal |
|---|---|---|
| Aleatorio | Puntajes al azar | Ninguna (piso) |
| Popularidad | Destinos con más interacciones en entrenamiento | Implícita |
| Contenido | +1 si el tipo del destino está en las preferencias del usuario | Contenido |
| MF-BPR | Factorización de matrices $p_u^\top q_i + b_i$ con pérdida BPR | Implícita |
| **NCF** (como en clase) | Embeddings concatenados + MLP → calificación, con MSE; más variables de contenido | Explícita |
| **Dos torres** | Torre de usuario y torre de destino con ID + contenido; producto punto; BCE con negativos | Implícita + contenido |

Variables de contenido: del usuario, las preferencias (multi-hot de 5 tipos), el género, los adultos y los
niños; del destino, el tipo, el estado, la temporada y la popularidad.

Búsqueda aleatoria de 12 configuraciones para las dos torres (criterio: NDCG@10 en validación) y 6 para el
NCF (criterio: RMSE en validación). Mejor dos torres: dimensión 32, capa oculta de 64, dropout 0,3, BCE con
1 negativo, con embeddings de ID (73.888 parámetros). 30 semillas por modelo.

## 3.4 Resultados

Media de 30 semillas para los modelos que dependen de la semilla, K = 10 (`artifacts/metricas_por_k.csv`):

| Modelo | Precision@10 | Recall@10 | NDCG@10 | Cobertura | Gini de exposición |
|---|---|---|---|---|---|
| Aleatorio | 0,0007 | 0,0070 | 0,0032 | 0,92 | 0,35 |
| Popularidad | 0,0008 | 0,0078 | 0,0026 | 0,01 | 0,99 |
| Contenido | 0,0012 | 0,0116 | 0,0067 | 0,03 | 0,98 |
| MF-BPR | 0,0009 | 0,0088 | 0,0037 | 0,35 | 0,88 |
| NCF | 0,0010 | 0,0105 | 0,0046 | 0,06 | 0,98 |
| Dos torres | 0,0010 | 0,0102 | 0,0049 | 0,25 | 0,81 |

- **Ninguno se separa del azar.** En 8 de 30 semillas, el aleatorio igualó o superó el NDCG medio de las dos
  torres y del NCF (Figura `fig_m3_03_semillas.png`).
- **El NCF predice la calificación con RMSE 1,382**, igual que predecir la media global (1,380): no aprende
  nada más allá del promedio.
- A nivel de lugar (cuál de los 5 lugares visita el usuario), todos aciertan el ~19–21 % en el primer puesto,
  igual que el azar (20 %).
- No hay diferencia útil entre usuarios con pocas y con muchas interacciones: todos tienen 1 a 3.

## 3.5 Preguntas de negocio

**P1. Usuarios nuevos.** Se simuló que los usuarios de prueba no tienen historial. Con K = 10: popularidad
global (Recall 0,008), reglas de preferencias (0,012), dos torres solo con contenido (0,023, un solo
modelo) y aleatorio (0,007, media de 30 semillas). Las diferencias son de 1 a 4 aciertos sobre 258
usuarios, así que no hay una estrategia claramente mejor. Con datos reales, la recomendación sería empezar
por las preferencias declaradas e ir pasando al modelo colaborativo a medida que el usuario interactúa.

**P2. Concentración.** Popularidad, contenido y NCF concentran casi todo en pocos destinos (Gini 0,98–0,99).
Con popularidad, un solo lugar recibe la mayoría de las recomendaciones (`reparto_lugares.csv`, Figura
`fig_m3_04`). Si la empresa siguiera esas recomendaciones, saturaría las rutas hacia ese lugar y dejaría
otros sin demanda. Las dos torres y MF reparten más.

**P3. Campaña.** El mejor candidato fue Kerala Backwaters, con un lift de 1,2 frente a la tasa base en el
grupo de 100 usuarios con mayor puntaje. Con grupos tan pequeños esa diferencia es ruido, así que no se
recomienda lanzar una campaña segmentada con este modelo; con estos datos, una campaña general rinde lo
mismo.

## 3.6 Limitaciones

Datos sintéticos sin señal; validación de solo 78 usuarios (la parada temprana es ruidosa); 258 usuarios de
prueba con un relevante cada uno (un acierto vale 0,4 puntos de recall); los 1.000 IDs repetidos hacen que
acertar el ID exacto sea casi imposible aunque se acierte el lugar.

---

# Fundamentación matemática

## GRU (Cho et al., 2014)

Para cada paso $t$, con entrada $x_t$ y estado anterior $h_{t-1}$:

$$
\begin{aligned}
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z) &&\text{(puerta de actualización)}\\
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r) &&\text{(puerta de reinicio)}\\
\tilde h_t &= \tanh\!\big(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h\big) &&\text{(candidato)}\\
h_t &= (1 - z_t)\odot h_{t-1} + z_t \odot \tilde h_t
\end{aligned}
$$

## Pérdida para conteos: Poisson

Si $y \mid x \sim \mathrm{Poisson}(\mu(x))$, la verosimilitud es $p(y) = \mu^y e^{-\mu} / y!$, y la
log-verosimilitud negativa, sin el término que no depende de $\mu$, es

$$
\ell(\mu; y) = \mu - y \log \mu .
$$

Derivando, $\partial \ell / \partial \mu = 1 - y/\mu$, que se anula en $\mu = y$; en esperanza, el óptimo
es $\mu = \mathbb{E}[y \mid x]$. Se aplicó sobre la serie dividida por la escala de la ventana
(cuasi-Poisson): el óptimo sigue siendo la media condicional, y las rutas grandes no dominan el gradiente.

## Pérdida cuantílica (Koenker y Bassett, 1978)

Con $u = y - q$:

$$
\rho_\tau(u) = u\,\big(\tau - \mathbb{1}\{u < 0\}\big).
$$

Si $F$ es la distribución de $y$, la derivada del riesgo es
$\frac{d}{dq}\,\mathbb{E}[\rho_\tau(y-q)] = F(q) - \tau$, que se anula en $q = F^{-1}(\tau)$: el
minimizador es el cuantil $\tau$. Equivale a máxima verosimilitud con una distribución de Laplace
asimétrica, $p(y) \propto \exp(-\rho_\tau(y-q)/\sigma)$. Con $\tau = 0{,}9$, quedarse corto cuesta 9 veces
más que pasarse.

## Métricas del Módulo 1

$$
\mathrm{MASE} = \frac{\frac{1}{n}\sum_t |y_t - \hat y_t|}{\frac{1}{T-7}\sum_{t=8}^{T} |y_t - y_{t-7}|}
\qquad\text{(Hyndman y Koehler, 2006)}
$$

El denominador es el error del ingenuo estacional a un paso en entrenamiento y validación, por ruta.

$$
\mathrm{Cobertura}_\tau = \frac{1}{n}\sum_t \mathbb{1}\{y_t \le \hat q_{\tau,t}\} \quad (\text{ideal } \tau),
\qquad
\mathrm{Pinball}_\tau = \frac{1}{n}\sum_t \rho_\tau(y_t - \hat q_{\tau,t}).
$$

## Dimensionamiento de flota y conductores

Para el corredor $r$ y el día $d$, con demanda $D$ (media o P90), capacidad media $C_r$ (ponderada por la
mezcla de clases del último año) y ocupación objetivo $o$:

$$
N_{r,d} = \left\lceil \frac{D_{r,d}}{o\,C_r} \right\rceil,\qquad
T_r = 2\,t^{\text{viaje}}_r + 2\,t^{\text{terminal}},\qquad
v_r = \left\lfloor \frac{H_{\text{op}}}{T_r} \right\rfloor,
$$

$$
V_{r,d} = \left\lceil \frac{\max(N^{\to}_{r,d},\,N^{\leftarrow}_{r,d})}{v_r} \right\rceil,\qquad
K_{r,d} = \left\lceil \frac{\max(N^{\to},N^{\leftarrow})\,T_r}{J_{\text{día}}} \right\rceil,\qquad
K^{\text{planta}}_r = \left\lceil \frac{\max_{\text{semana}} \sum_d h_{r,d}}{J_{\text{sem}}\,(1-a)} \right\rceil,
$$

con $J_{\text{día}} = 10$ h, $J_{\text{sem}} = 42$ h y ausentismo $a$.

## Pérdidas del Módulo 3

**BPR** (Rendle et al., 2009): si el usuario $u$ interactuó con $i$ y no con $j$, se modela
$P(i \succ_u j) = \sigma(s_{ui} - s_{uj})$, y la log-verosimilitud negativa es

$$
\mathcal{L}_{\text{BPR}} = -\sum_{(u,i,j)} \log \sigma(s_{ui} - s_{uj}).
$$

**BCE con muestreo de negativos:** con $y = 1$ para pares observados y $y = 0$ para $k$ destinos
muestreados al azar, bajo un modelo Bernoulli $P(y=1) = \sigma(s_{ui})$:

$$
\mathcal{L}_{\text{BCE}} = -\sum_{(u,i)} \Big[\log \sigma(s_{ui}) + \sum_{j=1}^{k} \log\big(1 - \sigma(s_{uj})\big)\Big].
$$

**NCF** (He et al., 2017, como en clase): $\hat r_{ui} = c + \mathrm{MLP}([p_u, q_i, x_u, x_i])$ con
$\mathcal{L} = \frac{1}{n}\sum (r_{ui} - \hat r_{ui})^2$, que es máxima verosimilitud con error gaussiano.

**Dos torres** (Covington et al., 2016): $s_{ui} = f_u(u, x_u)^\top g_i(i, x_i)$.

## Métricas del Módulo 3

Con un solo destino relevante por usuario:

$$
\mathrm{Precision@K} = \frac{\mathbb{1}\{\text{acierto en top-}K\}}{K},\qquad
\mathrm{Recall@K} = \mathbb{1}\{\text{acierto en top-}K\},\qquad
\mathrm{NDCG@K} = \frac{1}{\log_2(\text{rango}+1)}\ \text{si el rango} \le K,
$$

promediadas sobre usuarios (Järvelin y Kekäläinen, 2002). Cobertura = fracción del catálogo que aparece en
algún top-K. Gini de exposición sobre el número de veces que aparece cada destino.

---

# Referencias (APA 7)

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine
Learning Research, 13*, 281–305.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014).
Learning phrase representations using RNN encoder–decoder for statistical machine translation. En
*Proceedings of EMNLP 2014* (pp. 1724–1734). https://doi.org/10.3115/v1/D14-1179

Congreso de Colombia. (1983). *Ley 51 de 1983, por la cual se traslada el descanso remunerado de algunos
días festivos*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954

Congreso de Colombia. (2021). *Ley 2101 de 2021, por medio de la cual se reduce la jornada laboral semanal
de manera gradual*.

Covington, P., Adams, J., & Sargin, E. (2016). Deep neural networks for YouTube recommendations. En
*Proceedings of the 10th ACM Conference on Recommender Systems* (pp. 191–198).
https://doi.org/10.1145/2959100.2959190

Departamento Administrativo Nacional de Estadística. (s. f.). *División Político-Administrativa de Colombia
(DIVIPOLA)*.

He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). Neural collaborative filtering. En
*Proceedings of the 26th International Conference on World Wide Web* (pp. 173–182).
https://doi.org/10.1145/3038912.3052569

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International
Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions
on Information Systems, 20*(4), 422–446. https://doi.org/10.1145/582415.582418

Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50.
https://doi.org/10.2307/1913643

Mehra, A. (2024). *Travel Recommendation Dataset* [Conjunto de datos]. Kaggle.
https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset

Presidencia de la República de Colombia. (1970). *Decreto 1393 de 1970* (art. 56).

Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). BPR: Bayesian personalized ranking
from implicit feedback. En *Proceedings of the 25th Conference on Uncertainty in Artificial Intelligence*
(pp. 452–461).

Superintendencia de Transporte. (2026). *Operación de pasajeros y despacho de vehículos en la modalidad de
transporte de pasajeros por carretera* [Conjunto de datos]. Datos Abiertos Colombia.
https://www.datos.gov.co/Transporte/Operaci-n-de-pasajeros-y-despacho-de-veh-culos-en-/eh75-8ah6
