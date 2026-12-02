/* ==========================================================================
   indice.js — Construye #indice desde h2/h3, numera secciones y activa scrollspy
   ========================================================================== */
(() => {
  const reporte = document.querySelector(".reporte");
  const nav = document.getElementById("indice");
  if (!reporte || !nav) return;

  // Etiquetas de bloques temáticos (data-parte) personalizadas para Trabajo 3
  const nombres = {
    m1: "Módulo 1 · Demanda y flota",
    m2: "Módulo 2 · Seguridad vial",
    m3: "Módulo 3 · Recomendación",
    cierre: "Síntesis, ética y cierre",
  };

  const colores = {
    m1: "var(--m1)",
    m2: "var(--m2)",
    m3: "var(--m3)",
    cierre: "var(--cierre)",
  };

  const slug = (txt) =>
    txt
      .toLowerCase()
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "");

  const ol = document.createElement("ol");
  const links = [];
  const headings = [];
  let secNum = 0;
  let parteActual = null;

  for (const section of reporte.querySelectorAll(":scope > section")) {
    const h2 = section.querySelector(":scope > h2");
    if (!h2) continue;

    const parte = section.dataset.parte || null;
    if (parte && parte !== parteActual) {
      parteActual = parte;
      const g = document.createElement("li");
      g.className = "grupo-indice";
      g.textContent = nombres[parte] || parte;
      if (colores[parte]) g.style.setProperty("--color-parte", colores[parte]);
      ol.appendChild(g);
    }

    const sinNum = h2.classList.contains("sin-num");
    let prefijo = "";
    if (!sinNum) {
      secNum += 1;
      prefijo = `${secNum}.`;
      const span = document.createElement("span");
      span.className = "num-sec";
      span.textContent = prefijo;
      h2.prepend(span);
    }

    const id2 = section.id || h2.id || slug(h2.textContent);
    if (!section.id && !h2.id) h2.id = id2;
    const destino2 = section.id || h2.id;

    const li = document.createElement("li");
    const a2 = document.createElement("a");
    a2.href = `#${destino2}`;
    a2.textContent = sinNum ? h2.textContent.trim() : `${prefijo} ${h2.textContent.replace(prefijo, "").trim()}`;
    if (parte && colores[parte]) a2.style.setProperty("--color-parte", colores[parte]);
    li.appendChild(a2);
    links.push({ id: destino2, a: a2 });
    headings.push({ id: destino2, el: section });

    const h3s = section.querySelectorAll(":scope > h3");
    if (h3s.length) {
      const subOl = document.createElement("ol");
      let subNum = 0;
      for (const h3 of h3s) {
        let subPref = "";
        if (!sinNum && !h3.classList.contains("sin-num")) {
          subNum += 1;
          subPref = `${secNum}.${subNum}`;
          const sp = document.createElement("span");
          sp.className = "num-sec";
          sp.textContent = subPref;
          h3.prepend(sp);
        }
        if (!h3.id) h3.id = `${destino2}-${slug(h3.textContent)}`;
        const subLi = document.createElement("li");
        const a3 = document.createElement("a");
        a3.href = `#${h3.id}`;
        const textoLimpio = subPref ? h3.textContent.replace(subPref, "").trim() : h3.textContent.trim();
        a3.textContent = subPref ? `${subPref} ${textoLimpio}` : textoLimpio;
        if (parte && colores[parte]) a3.style.setProperty("--color-parte", colores[parte]);
        subLi.appendChild(a3);
        subOl.appendChild(subLi);
        links.push({ id: h3.id, a: a3 });
        headings.push({ id: h3.id, el: h3 });
      }
      li.appendChild(subOl);
    }
    ol.appendChild(li);
  }

  nav.appendChild(ol);

  // Scrollspy ligero con IntersectionObserver
  const mapa = new Map(links.map((x) => [x.id, x.a]));
  const marcar = (id) => {
    for (const { a } of links) a.classList.remove("activo");
    const activo = mapa.get(id);
    if (activo) activo.classList.add("activo");
  };

  if ("IntersectionObserver" in window && headings.length) {
    const visibles = new Set();
    const obs = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          const id = e.target.id;
          if (e.isIntersecting) visibles.add(id);
          else visibles.delete(id);
        }
        for (const { id } of headings) {
          if (visibles.has(id)) {
            marcar(id);
            break;
          }
        }
      },
      { rootMargin: "-12% 0px -72% 0px", threshold: 0 }
    );
    for (const { el } of headings) obs.observe(el);
  }
})();
