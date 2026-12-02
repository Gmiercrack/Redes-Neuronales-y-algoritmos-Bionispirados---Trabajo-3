# Guía de diseño, arquitectura y pautas para informes técnicos en HTML

> **Propósito:** Manual de referencia e instrucciones reutilizables para construir informes técnicos académicos en HTML/CSS/JS estático con identidad editorial (*paper académico + wiki lateral*), listo para publicarse en GitHub Pages o imprimirse a PDF. Puede compartirse directamente con otro equipo o entregarse como documento de contexto/instrucciones a un agente de código en un nuevo trabajo de la asignatura.

---

## 1. Filosofía editorial y principios de arquitectura

1. **Sitio 100 % estático y sin dependencias de compilación:**
   - HTML5 semántico, CSS modular en cascada y JavaScript *vanilla* (`defer`, sin frameworks ni *bundlers*).
   - Únicas dependencias externas por CDN (con degradación elegante si no hay conexión): **Google Fonts** y **KaTeX `0.16.11`** para ecuaciones matemáticas.
   - Publicable directamente en **GitHub Pages** desde la carpeta `docs/` (incluyendo un archivo vacío `docs/.nojekyll` para evitar que Jekyll procese archivos) y ejecutable en local con:
     ```bash
     python -m http.server 8000 --directory docs
     ```
2. **Estética de publicación científica (*Lino y grafito*):**
   - Fondo cálido tipo papel (`#F1EEE8`) con lámina blanca marfil (`#FBFAF7`) para el cuerpo principal del reporte y textura de papel SVG muy sutil (`body::before`).
   - Alta legibilidad: serif editorial para lectura prolongada (`Source Serif 4`), serif de alto contraste para títulos (`Fraunces`), sans-serif técnica para tablas/interfaz (`IBM Plex Sans`) y monoespaciada para código y métricas (`IBM Plex Mono`).
3. **Automatización documental ligera:**
   - El HTML **no** requiere mantener manualmente los números de figuras, tablas, ecuaciones, referencias cruzadas ni el índice lateral: cuatro scripts pequeños en `docs/assets/js/` los generan, enlazan y auditan automáticamente al cargar la página.
4. **Rigor y trazabilidad:**
   - Citas bibliográficas vinculadas bidireccionalmente con la lista APA al final del informe y advertencias en la consola del navegador ante cualquier referencia rota o sin citar.
   - Soporte nativo para impresión limpia a PDF (`print.css`) y diseño responsivo para pantallas menores a `940px`.

---

## 2. Estructura de carpetas y responsabilidades

```text
docs/
├── .nojekyll                        # Desactiva Jekyll en GitHub Pages
├── index.html                       # Documento principal del informe técnico
├── GUIA_DOCUMENTACION_HTML.md       # Esta guía (opcional en entrega final)
├── assets/
│   ├── css/
│   │   ├── paletas.css              # Variables de color del tema y por sección/parte
│   │   ├── tokens.css               # Tipografías, escalas fluidas, anchos y espaciado
│   │   ├── base.css                 # Reset, tipografía base, foco visible, textura de papel
│   │   ├── layout.css               # Progreso, cabecera, portada, grid wiki, panel móvil, pie
│   │   ├── components.css           # Ficha, figuras, tablas APA, ecuaciones, callouts, tarjetas
│   │   └── print.css                # Reglas de exportación limpia a PDF (@media print)
│   ├── js/
│   │   ├── numeracion.js            # Autonumera Figura/Tabla/Ecuación y resuelve a.xref
│   │   ├── indice.js                # Construye #indice desde h2/h3 y gestiona scrollspy
│   │   ├── citas.js                 # Vincula a.cita <-> .referencias li[id] con retorno ↩
│   │   └── main.js                  # Botón Copiar en <pre>, <dialog> móvil y KaTeX
│   └── img/
│       └── figuras/
│           ├── particion/           # Figuras agrupadas por bloque temático
│           ├── analisis_descriptivo/
│           ├── parte_1/
│           ├── parte_2/
│           └── alucinaciones/       # Capturas de evidencia de cacería de alucinaciones
└── app/                             # (Opcional) Aplicativo web interactivo enlazado desde el menú
    ├── index.html
    ├── app.css
    ├── app.js
    └── data/
```

### Orden obligatorio de carga en `<head>`

```html
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light">
  <meta name="description" content="Descripción concisa del informe técnico.">
  <title>Título del trabajo</title>

  <!-- Fuentes editoriales y KaTeX -->
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link rel="stylesheet"
    href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,600;1,9..144,500&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap">
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">

  <!-- CSS modular en orden estricto de cascada -->
  <link rel="stylesheet" href="assets/css/paletas.css">
  <link rel="stylesheet" href="assets/css/tokens.css">
  <link rel="stylesheet" href="assets/css/base.css">
  <link rel="stylesheet" href="assets/css/layout.css">
  <link rel="stylesheet" href="assets/css/components.css">
  <link rel="stylesheet" href="assets/css/print.css" media="print">

  <!-- Scripts diferidos (el orden respeta dependencias entre índice y panel móvil) -->
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
  <script defer src="assets/js/numeracion.js"></script>
  <script defer src="assets/js/indice.js"></script>
  <script defer src="assets/js/citas.js"></script>
  <script defer src="assets/js/main.js"></script>
</head>
```

---

## 3. Sistema de diseño visual

### 3.1. Paleta de colores (`assets/css/paletas.css`)

Paleta base **Lino y grafito** (tema claro de alto contraste):

| Token CSS | Valor Hex | Uso principal |
| :--- | :--- | :--- |
| `--papel` | `#F1EEE8` | Fondo general de página, barras secundarias, fondos suaves |
| `--lamina` | `#FBFAF7` | Superficie de lectura principal (`.wiki-caja`, `#indice`, tarjetas) |
| `--tinta` | `#2A2A2A` | Texto principal, reglas superiores/inferiores de tablas (`1.5px`) |
| `--tenue` | `#65635E` | Metadatos, notas al pie, etiquetas secundarias, enlaces del menú |
| `--filete` | `#D6D2C8` | Bordes sutiles, separadores de secciones y filas |
| `--acento` | `#2F5D50` | Enlaces, foco visible (`:focus-visible`), progreso de lectura, capitular |
| `--pd` | `#3A5A80` | Color identificador de la **Parte 1** (`data-parte="pd"`) |
| `--lgd` | `#A24C24` | Color identificador de la **Parte 2** (`data-parte="lgd"`) |
| `--el` | `#6A4C7A` | Color identificador del bloque integrador (`data-parte="el"`) |
| `--ok` | `#2E6B3F` | Callouts de decisión, etiquetas de estado positivo (`.estado-uso.si`) |
| `--aviso` | `#8A5A00` | Callouts de limitación y advertencias metodológicas |

> **Cómo adaptar los colores por parte en otro trabajo:** Mantén los 6 tokens base (`--papel` a `--acento`) y `--ok`/`--aviso`. Renombra o reutiliza `--pd`, `--lgd`, `--el` según las partes del nuevo trabajo y actualiza las reglas `section[data-parte="..."]` en `layout.css` más el diccionario `nombres` en `indice.js`.

### 3.2. Tipografía y tokens geométricos (`assets/css/tokens.css`)

- **Familias:**
  - `--f-titulo`: `"Fraunces", "Iowan Old Style", Georgia, serif` (en `h1`, se usa `font-variation-settings: "SOFT" 50, "WONK" 1`).
  - `--f-cuerpo`: `"Source Serif 4", "Iowan Old Style", Georgia, serif`.
  - `--f-ui`: `"IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif` (tablas, índice, callouts, fichas, leyendas).
  - `--f-mono`: `"IBM Plex Mono", ui-monospace, Consolas, monospace` (código, identificadores de variables, rutas).
- **Tamaños fluidos:**
  - `--fs-cuerpo: clamp(1.0625rem, 1.01rem + 0.22vw, 1.16rem)` con interlineado `1.7`.
  - `--fs-h1: clamp(2.1rem, 1.5rem + 2.6vw, 3.1rem)`.
  - `--fs-h2: clamp(1.5rem, 1.25rem + 1vw, 1.95rem)`.
  - `--fs-h3: clamp(1.18rem, 1.08rem + 0.45vw, 1.38rem)`.
- **Dimensiones y ritmo espacial:**
  - `--ancho-pagina: 76rem`, `--ancho-indice: 15.5rem`, `--alto-cabecera: 3.25rem`, `--radio: 6px`.
  - Escala de espaciado: `--e1: .25rem`, `--e2: .5rem`, `--e3: 1rem`, `--e4: 1.5rem`, `--e5: 2.5rem`, `--e6: 4rem`.

### 3.3. Coherencia visual para figuras generadas en Python (`matplotlib`)

Para que las gráficas exportadas en PNG se integren sin saltos visuales dentro de las láminas de `docs/index.html`:

- **Paleta daltónico-segura para series:** Azul `#2a78d6` (referencia / clase buena / serie principal) y Naranja `#eb6834` (clase mala / contraste / modelo alternativo).
- **Fondo y ejes:** Fondo `#fcfcfb` (`facecolor`), texto principal `#0b0b0b`, texto secundario `#52514e`, cuadrícula discreta `#d9d8d4` (`linestyle="--"`, `linewidth=0.6`, `alpha=0.8`).
- **Limpieza visual:** Ocultar `spines["top"]` y `spines["right"]`, exportar a `150–160 dpi` y declarar siempre los atributos reales `width` y `height` en el `<img>` junto con `loading="lazy"` para evitar saltos de layout (CLS).

---

## 4. Esqueleto estructural de la página (`layout.css`)

```html
<body>
  <!-- 1. Enlace de accesibilidad para teclado -->
  <a class="saltar" href="#contenido">Saltar al contenido</a>

  <!-- 2. Barra superior de progreso de lectura (CSS Scroll-Driven Animation) -->
  <div class="progreso" aria-hidden="true"></div>

  <!-- 3. Cabecera fija con marca, enlaces y botón móvil de índice -->
  <header class="cabecera">
    <div class="cabecera__inner">
      <a class="marca" href="#inicio">Trabajo N · Tema Corto</a>
      <nav aria-label="Principal">
        <a class="secundario" href="#referencias">Referencias</a>
        <a class="secundario" href="app/index.html">Aplicación</a>
        <a class="secundario" href="URL_VIDEO" target="_blank" rel="noopener noreferrer">Video</a>
        <a class="secundario" href="URL_REPO" target="_blank" rel="noopener noreferrer">Repositorio</a>
        <button class="btn-indice" id="abrir-indice" type="button">Índice</button>
      </nav>
    </div>
  </header>

  <!-- 4. Cajón lateral modal para índice en móvil (< 940px) -->
  <dialog class="panel-indice" id="panel-indice" aria-label="Índice del reporte">
    <button class="cerrar" type="button">Cerrar</button>
    <div class="contenido"></div>
  </dialog>

  <!-- 5. Portada académica en 2 columnas -->
  <header class="portada" id="inicio">
    <div class="portada__grid">
      <div class="portada__principal">
        <p class="antetitulo">Asignatura · Semestre</p>
        <h1>Título completo del trabajo</h1>
        <p class="bajada">Subtítulo descriptivo en una o dos líneas explicando el problema y el aporte.</p>
      </div>
      <aside class="portada__meta" aria-label="Autores e información académica">
        <p class="autores">Autor 1<br>Autor 2</p>
        <p class="meta">Universidad Nacional de Colombia · Sede Medellín<br>Facultad de Minas · Mes y Año<br>Docente: Nombre del docente</p>
      </aside>
    </div>
  </header>

  <!-- 6. Grilla principal estilo wiki: índice fijo (izq.) + tarjeta editorial (der.) -->
  <div class="pagina">
    <nav class="indice" id="indice" aria-label="Índice del reporte">
      <h2>Contenido</h2>
      <!-- indice.js inyecta aquí el <ol> numerado -->
    </nav>

    <main id="contenido" class="wiki-caja">
      <div class="wiki-barra">
        <span><strong>Documentación técnica</strong> · Trabajo N · Dataset</span>
        <span>Edición · Mes Año</span>
      </div>
      <article class="reporte">
        <!-- Secciones <section id="...">...</section> -->
      </article>
    </main>
  </div>

  <!-- 7. Pie de página institucional -->
  <footer class="pie">
    <p><strong>Título del trabajo</strong> · Asignatura · Universidad Nacional de Colombia, Sede Medellín</p>
    <p>Autor 1 · Autor 2</p>
    <p><a href="#inicio">Volver arriba ↑</a></p>
  </footer>
</body>
```

### Comportamiento responsivo (`< 940px`)
- `.portada__grid` pasa a 1 columna y `.portada__meta` cambia su borde izquierdo por un borde superior.
- `.pagina` colapsa a 1 columna; `#indice` se oculta y aparece `.btn-indice` (`Índice`) en la cabecera para abrir `<dialog id="panel-indice">`.
- Los enlaces `.secundario` del `<nav>` se ocultan en móvil para mantener la cabecera despejada (pueden mantenerse accesibles dentro del cuerpo o pie del documento).

---

## 5. Catálogo de componentes HTML (`components.css`)

Todos los componentes siguientes deben vivir dentro de `<article class="reporte">`.

### 5.1. Secciones, antetítulos, capitular y partes con color
- Usa `<h2 class="sin-num">` en secciones sin numeración (como **Resumen** y **Referencias**).
- Usa `data-parte="pd" | "lgd" | "el"` en `<section>` para activar automáticamente el borde superior de `3px` del color de esa parte y agruparla en el índice lateral.

```html
<section id="resumen">
  <h2 class="sin-num">Resumen</h2>
  <p class="capitular">Primer párrafo del resumen con letra capitular decorativa...</p>
</section>

<section id="parte-1" data-parte="pd">
  <h2>Título de sección numerada</h2>
  <p class="antetitulo">Subtítulo breve de contexto en versalitas</p>
  <h3>Subsección numerada automáticamente (ej. 5.1)</h3>
</section>
```

### 5.2. Ficha técnica (`.ficha`)
Ideal para resumir la fuente de datos, hardware o especificaciones experimentales:

```html
<div class="ficha">
  <header>Ficha técnica de los datos</header>
  <dl>
    <dt>Fuente</dt>
    <dd>Nombre del repositorio / plataforma</dd>
    <dt>Registros</dt>
    <dd>887 379 observaciones</dd>
    <dt>Fecha de descarga</dt>
    <dd>27 de octubre de 2026</dd>
  </dl>
</div>
```

### 5.3. Tablas académicas estilo APA / *booktabs* (`.tabla-paper`)
- **Reglas obligatorias:**
  - `id="tab-..."` único en `.tabla-paper` (requerido por `numeracion.js` para `a.xref`).
  - Contenedor desplazable accesible: `<div class="contenedor" role="region" tabindex="0" aria-label="...">`.
  - Encabezados con `scope="col"` en `<thead>` y `scope="row"` en la primera columna de `<tbody>`.
  - Celdas numéricas alineadas a la derecha con `tabular-nums` (automático); columnas con prosa usan `class="txt"` (alineación izquierda + salto de línea).
  - Sub-encabezados internos con `<tr class="grupo-fila"><th scope="colgroup" colspan="N">...</th></tr>`.
  - Fila ganadora resaltada con `<tr class="mejor">`.
  - Insignias de estado con `<span class="estado-uso si">Sí entra</span>` o `<span class="estado-uso no">Excluida</span>`.
  - En nombres largos con guiones bajos, inserta `<wbr>` (ej. `<code>initial_<wbr>list_<wbr>status</code>`) para evitar desbordamiento horizontal.

```html
<div class="tabla-paper" id="tab-metricas" style="--color-parte: var(--pd)">
  <div class="titulo-tabla">
    <span class="num"></span>
    <span class="titulo">Comparación de métricas en validación y prueba</span>
  </div>
  <div class="contenedor" role="region" tabindex="0" aria-label="Comparación de métricas">
    <table>
      <thead>
        <tr>
          <th scope="col">Modelo</th>
          <th scope="col" class="txt">Observación</th>
          <th scope="col">Métrica A</th>
          <th scope="col">Estado</th>
        </tr>
      </thead>
      <tbody>
        <tr class="grupo-fila">
          <th scope="colgroup" colspan="4">Conjunto de prueba</th>
        </tr>
        <tr>
          <th scope="row">Modelo base</th>
          <td class="txt">Referencia lineal regularizada.</td>
          <td>0,6820</td>
          <td><span class="estado-uso si">Incluido</span></td>
        </tr>
        <tr class="mejor">
          <th scope="row">MLP final</th>
          <td class="txt">Mejor desempeño en validación.</td>
          <td>0,6902</td>
          <td><span class="estado-uso si">Seleccionado</span></td>
        </tr>
      </tbody>
    </table>
  </div>
  <p class="nota"><em>Nota.</em> Valores calculados fuera de tiempo con semilla fija.</p>
</div>
```

### 5.4. Figuras APA en lámina (`figure.lamina` y `.fig-fila`)
- Asigna siempre `id="fig-..."`, deja `<span class="num"></span>` vacío (o con texto provisional; `numeracion.js` lo sobrescribe), incluye `width`, `height`, `loading="lazy"` y un `alt` descriptivo con los hallazgos visibles.
- Para colocar dos figuras lado a lado, envuélvelas en `<div class="fig-fila">...</div>`.

```html
<figure class="lamina" id="fig-ejemplo">
  <figcaption>
    <span class="num"></span>
    <span class="titulo">Curva de aprendizaje con parada temprana en validación</span>
  </figcaption>
  <img src="assets/img/figuras/parte_1/historial_perdida.png" width="1125" height="660" loading="lazy"
    alt="Descripción precisa de ejes, series, tendencias y punto destacado en la figura.">
  <p class="nota"><em>Nota.</em> La línea punteada marca la época con menor pérdida en validación.</p>
</figure>
```

### 5.5. Ecuaciones numeradas con KaTeX (`.eq`)
- Usa `\[ ... \]` para ecuaciones en bloque dentro de `.formula` y `\( ... \)` para matemáticas en línea dentro de párrafos.
- Deja `<span class="eq-num"></span>` para que `numeracion.js` asigne el número secuencial y permita citarla con `<a class="xref" href="#eq-general"></a>`.

```html
<div class="eq" id="eq-general">
  <div class="formula">\[ E[L]_i = PD_i \cdot LGD_i \cdot EAD_i \]</div>
  <span class="eq-num"></span>
</div>
```

### 5.6. Callouts o bloques destacados (`.callout`)
Tipos disponibles en `data-tipo`:
- `nota` (color `--pd`)
- `supuesto` (color `--el`)
- `limitacion` (color `--aviso`)
- `decision` (color `--ok`)
- `alerta` (color `--acento`)

```html
<aside class="callout" data-tipo="limitacion">
  <strong class="etq">Limitación asumida</strong>
  Texto breve y concreto explicando la restricción metodológica y su impacto.
</aside>
```

### 5.7. Notas aclaratorias desplegables sin JS (`.nota-ref` + `.nota-toggle` + `.nota-margen`)
Permiten incluir definiciones técnicas sin romper el flujo de lectura (en impresión PDF se expanden automáticamente):

```html
...el conjunto de créditos castigados<label class="nota-ref" for="nota-1" title="Ver nota 1">1</label><input
  class="nota-toggle" type="checkbox" id="nota-1" aria-label="Mostrar nota 1"><span class="nota-margen"><span
  class="n">1</span><em>Charged Off</em>: crédito declarado incobrable y enviado a cobranza.</span>...
```

### 5.8. Tarjetas comparativas (`.versus`) y flujos numerados (`.pipeline`)

```html
<!-- Comparación en columnas (modelos, partes o contribuciones individuales) -->
<div class="versus">
  <article style="--color-parte: var(--pd)">
    <h4>Opción A</h4>
    <p>Descripción corta de arquitectura o rol.</p>
    <dl>
      <dt>Parámetros</dt><dd>55</dd>
      <dt>AUC prueba</dt><dd>0,6820</dd>
    </dl>
  </article>
  <article style="--color-parte: var(--lgd)">
    <h4>Opción B</h4>
    <p>Descripción corta de arquitectura o rol.</p>
    <dl>
      <dt>Parámetros</dt><dd>3 585</dd>
      <dt>AUC prueba</dt><dd>0,6902</dd>
    </dl>
  </article>
</div>

<!-- Flujo horizontal con numeración automática 01, 02, 03... -->
<ol class="pipeline">
  <li><strong>Paso inicial</strong>Breve descripción de la primera etapa.</li>
  <li><strong>Validación</strong>Breve descripción de la segunda etapa.</li>
  <li><strong>Evaluación</strong>Breve descripción de la tercera etapa.</li>
</ol>
```

### 5.9. Tarjetas de Cacería de la alucinación (`<details class="alucinacion">`)
Usan el atributo `open` (o cerrado por defecto) y un `<dl>` con 6 campos fijos más un bloque `.evidencia-medios` para capturas de pantalla:

```html
<details class="alucinacion" open>
  <summary>Hallazgo 1 · Título descriptivo del error <span class="cat">Matemáticas</span></summary>
  <dl>
    <dt>Prompt / idea</dt>
    <dd>Qué se solicitó originalmente a la IA.</dd>
    <dt>Respuesta de la IA</dt>
    <dd>Qué afirmó o generó de manera errónea.</dd>
    <dt>Cómo se sospechó</dt>
    <dd>Qué señal disparó la verificación.</dd>
    <dt>Evidencia</dt>
    <dd>Descripción de la fuente primaria o captura de prueba.</dd>
    <dd class="evidencia-medios">
      <img class="evidencia-img" src="assets/img/figuras/alucinaciones/hallazgo_1.png"
        width="1200" height="500" loading="lazy" alt="Descripción textual de la captura de evidencia.">
    </dd>
    <dt>Corrección</dt>
    <dd>Cómo se corrigió en código, datos o redacción.</dd>
    <dt>Lección aprendida</dt>
    <dd>Regla práctica para evitar que se repita.</dd>
  </dl>
</details>
```

### 5.10. Bloques de código y Referencias APA
- Todo `<pre><code>...</code></pre>` recibe automáticamente un botón **Copiar** inyectado por `main.js`.
- Las citas en texto y la lista APA se enlazan así:

```html
<!-- En el texto -->
...según la metodología estándar de scorecards (<a class="cita" href="#ref-siddiqi2017">Siddiqi, 2017</a>)...

<!-- Al final del documento -->
<section id="referencias">
  <h2 class="sin-num">Referencias</h2>
  <ol class="referencias">
    <li id="ref-siddiqi2017">Siddiqi, N. (2017). <em>Intelligent credit scoring</em> (2.ª ed.). John Wiley &amp; Sons.</li>
  </ol>
</section>
```

---

## 6. Contratos de los scripts JavaScript (`assets/js/`)

Los cuatro scripts son independientes y se ejecutan en orden con `defer`:

| Archivo | Qué hace automáticamente | Contrato que exige el HTML |
| :--- | :--- | :--- |
| `numeracion.js` | Numera secuencialmente `.reporte figure.lamina` (`Figura N`), `.reporte .tabla-paper` (`Tabla N`) y `.reporte .eq` (`N`), y rellena todo `<a class="xref" href="#id">` con esa etiqueta. | Cada figura, tabla y ecuación debe tener un `id` único y su contenedor de número (`.num` o `.eq-num`). Si falta destino, muestra `⚠ referencia rota` y registra `console.warn`. |
| `indice.js` | Recorre `section > h2, section > h3` dentro de `.reporte`, genera `id` por *slug* si falta, numera secciones (salvo `.sin-num`), agrupa encabezados según `data-parte` y activa *scrollspy* (`scroll-target-group` nativo con respaldo `IntersectionObserver`). | **Personalizar en nuevos trabajos:** editar la línea `const nombres = { ... };` (línea 13) para que las claves coincidan con los `data-parte` del nuevo informe. |
| `citas.js` | Empareja cada `<a class="cita" href="#ref-...">` con `.referencias li[id]`, agrega *tooltip* con la referencia completa e inyecta el enlace de retorno `↩` en la primera aparición. | Toda cita debe apuntar a un `<li id="ref-...">` existente y toda referencia debe citarse al menos una vez; de lo contrario, emite `console.warn`. |
| `main.js` | Inyecta el botón `.copiar` en cada `<pre>`, clona `#indice` dentro del `<dialog id="panel-indice">` móvil e invoca `renderMathInElement` de KaTeX sobre `.reporte`. | Mantener los IDs `#indice`, `#panel-indice`, `#abrir-indice` y el botón `.cerrar` dentro del diálogo. |

---

## 7. Impresión a PDF (`print.css`) y accesibilidad

- **Impresión limpia (`@media print`):**
  - Configura `@page { margin: 2cm; }`, fondo blanco puro y fuente `11pt`.
  - Oculta elementos interactivos (`.progreso`, `.cabecera`, `#indice`, `.btn-indice`, `.panel-indice`, `.copiar`, `.saltar`, `.pendiente`, `.fig-pendiente`).
  - Expande automáticamente todas las notas `.nota-margen` y bloques `<details>` (incluyendo tarjetas `.alucinacion`).
  - Evita cortes en medio de figuras, tablas, ecuaciones, callouts y tarjetas (`break-inside: avoid`) y títulos huérfanos (`h2, h3 { break-after: avoid; }`).
  - Imprime las URLs de enlaces externos `http(s)` entre paréntesis sin afectar citas ni referencias cruzadas internas.
- **Accesibilidad:**
  - Enlace `.saltar` al `#contenido`, único `<h1>` por página y jerarquía secuencial `h1 → h2 → h3 → h4`.
  - Respeta `@media (prefers-reduced-motion: reduce)` eliminando transiciones y *smooth scroll*.
  - Indicador visible de foco (`:focus-visible { outline: 2px solid var(--acento); outline-offset: 3px; }`).
  - Regiones desplazables de tablas accesibles por teclado (`role="region" tabindex="0" aria-label="..."`) y textos alternativos informativos (`alt`) en todas las imágenes.

---

## 8. Pautas editoriales y de rigor académico

1. **Separar marco teórico de datos del problema:** En el marco teórico se presentan definiciones matemáticas generales; los conteos, hiperparámetros específicos y resultados pertenecen a las secciones de datos y modelado.
2. **Coherencia de notación y escalas en español:**
   - Usar coma decimal (`0,6902`, `26,22 %`) y espacio fino o espacio simple para miles (`74 154` o `74\,154` en LaTeX).
   - Expresar siempre las diferencias ($\Delta$) en la **misma escala** que las métricas originales (evitar mezclar escala `[0, 1]` con puntos porcentuales).
3. **Referenciar toda figura, tabla y ecuación desde el texto:** Usar `<a class="xref" href="#..."></a>` para garantizar que la numeración jamás quede desfasada al insertar o mover bloques.
4. **Cero contenido huérfano:** Cada figura incrustada debe comentarse en el texto circundante; cada referencia en `#referencias` debe tener al menos una cita `<a class="cita">` en el cuerpo.
5. **Sección obligatoria de Reproducibilidad:** Incluir comandos exactos en un bloque `<pre><code>` que permitan recrear los experimentos y levantar el servidor local.

---

## 9. Cómo reutilizar esta plantilla en otro trabajo (Checklist)

### Qué copiar sin modificar
- `docs/.nojekyll`
- `docs/assets/css/tokens.css`, `base.css`, `components.css`, `print.css`
- `docs/assets/js/numeracion.js`, `citas.js`, `main.js`

### Los 4 puntos que debes personalizar
1. **`docs/assets/css/paletas.css` y `layout.css`:** Ajustar los tokens de color por parte (ej. `--parte1`, `--parte2`) y las reglas `section[data-parte="..."]`.
2. **`docs/assets/js/indice.js` (línea 13):** Actualizar el objeto `const nombres = { ... };` con las etiquetas de los bloques del nuevo trabajo.
3. **`docs/index.html` (cabecera, portada y pie):** Actualizar `<title>`, `<meta name="description">`, enlaces de cabecera (`Aplicación`, `Video`, `Repositorio`), autores, fecha y asignatura.
4. **`docs/assets/img/figuras/` y secciones de `<article class="reporte">`:** Reemplazar figuras, tablas, ecuaciones, hallazgos y referencias APA con el contenido del nuevo proyecto.

### Checklist de auditoría antes de entregar
- [ ] Levantar localmente con `python -m http.server 8000 --directory docs` y abrir la consola del navegador (`F12`): **0 errores** y **0 advertencias** de `[numeracion]` o `[citas]`.
- [ ] Confirmar que todas las ecuaciones KaTeX renderizan sin texto rojo ni errores de sintaxis.
- [ ] Revisar que ninguna tabla se desborde ni rompa el ancho en escritorio y en vista móvil (`< 940px`).
- [ ] Probar el botón `Índice` en móvil y los botones `Copiar` de los bloques de código.
- [ ] Probar `Ctrl+P` (vista previa de impresión a PDF) y verificar que notas, `<details>`, figuras y tablas se ven limpios sin cortes bruscos.
- [ ] Si hay enlace a aplicativo web (`app/index.html`), videos o repositorio, comprobar que todos los hipervínculos abren el destino correcto.

---

## 10. Prompt sugerido para reutilizar estas instrucciones con una IA

> *«Construye el informe técnico del nuevo proyecto en `docs/index.html` siguiendo estrictamente todas las pautas, estructura de carpetas, tokens CSS, componentes HTML, contratos JavaScript y reglas editoriales descritas en `GUIA_DOCUMENTACION_HTML.md`. Reutiliza sin alterar la arquitectura modular de `assets/css/` y `assets/js/`, personaliza únicamente `paletas.css`, las etiquetas `data-parte` en `layout.css` e `indice.js`, y verifica al final que no existan advertencias de `numeracion.js` ni `citas.js` en la consola.»*
