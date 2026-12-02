/* ==========================================================================
   citas.js — Enlaza a.cita <-> .referencias li[id] con retorno ↩ y auditoría
   ========================================================================== */
(() => {
  const reporte = document.querySelector(".reporte");
  if (!reporte) return;

  const refs = new Map();
  for (const li of reporte.querySelectorAll(".referencias li[id]")) {
    refs.set(li.id, li);
  }

  const citadas = new Set();
  let contador = 0;

  for (const a of reporte.querySelectorAll("a.cita")) {
    const href = a.getAttribute("href") || "";
    const id = href.startsWith("#") ? href.slice(1) : "";
    if (!id || !refs.has(id)) {
      a.classList.add("rota");
      console.warn(`[citas] Cita sin referencia correspondiente: "${href}"`, a);
      continue;
    }

    const refLi = refs.get(id);
    if (!citadas.has(id)) {
      citadas.add(id);
      contador += 1;
      const cid = a.id || `cita-${id}-${contador}`;
      a.id = cid;
      const ret = document.createElement("a");
      ret.className = "retorno";
      ret.href = `#${cid}`;
      ret.setAttribute("aria-label", "Volver a la primera cita en el texto");
      ret.textContent = "↩";
      refLi.appendChild(ret);
    }
  }

  for (const id of refs.keys()) {
    if (!citadas.has(id)) {
      console.warn(`[citas] Referencia sin citar en el cuerpo del texto: #${id}`);
    }
  }
})();
