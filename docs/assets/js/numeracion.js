/* ==========================================================================
   numeracion.js — Autonumera figuras, tablas y ecuaciones y resuelve a.xref
   ========================================================================== */
(() => {
  const reporte = document.querySelector(".reporte");
  if (!reporte) return;

  const etiquetas = new Map();

  // 1. Figuras (.lamina)
  let nFig = 0;
  for (const fig of reporte.querySelectorAll("figure.lamina")) {
    nFig += 1;
    const etq = `Figura ${nFig}`;
    const numEl = fig.querySelector("figcaption .num");
    if (numEl) numEl.textContent = etq;
    if (fig.id) {
      etiquetas.set(fig.id, etq);
    } else {
      console.warn("[numeracion] Figura sin atributo id:", fig);
    }
  }

  // 2. Tablas (.tabla-paper)
  let nTab = 0;
  for (const tab of reporte.querySelectorAll(".tabla-paper")) {
    nTab += 1;
    const etq = `Tabla ${nTab}`;
    const numEl = tab.querySelector(".titulo-tabla .num");
    if (numEl) numEl.textContent = etq;
    if (tab.id) {
      etiquetas.set(tab.id, etq);
    } else {
      console.warn("[numeracion] Tabla sin atributo id:", tab);
    }
  }

  // 3. Ecuaciones (.eq)
  let nEq = 0;
  for (const eq of reporte.querySelectorAll(".eq")) {
    nEq += 1;
    const numEl = eq.querySelector(".eq-num");
    if (numEl) numEl.textContent = `(${nEq})`;
    if (eq.id) {
      etiquetas.set(eq.id, `Ecuación (${nEq})`);
    } else {
      console.warn("[numeracion] Ecuación sin atributo id:", eq);
    }
  }

  // 4. Resolver referencias cruzadas <a class="xref" href="#id">
  const citados = new Set();
  for (const a of reporte.querySelectorAll("a.xref")) {
    const href = a.getAttribute("href") || "";
    const id = href.startsWith("#") ? href.slice(1) : "";
    if (id && etiquetas.has(id)) {
      a.textContent = etiquetas.get(id);
      citados.add(id);
    } else {
      a.textContent = "⚠ referencia rota";
      a.classList.add("rota");
      console.warn(`[numeracion] Referencia cruzada rota: "${href}"`, a);
    }
  }

  // 5. Auditar figuras o tablas huérfanas (nunca referenciadas en el texto)
  for (const [id, etq] of etiquetas.entries()) {
    if (!id.startsWith("eq-") && !citados.has(id)) {
      console.warn(`[numeracion] ${etq} (#${id}) no está citada mediante <a class="xref"> en el texto.`);
    }
  }
})();
