/* ==========================================================================
   main.js — Botón Copiar en <pre>, <dialog> móvil, progreso fallback y KaTeX
   ========================================================================== */
(() => {
  // 1. Inyectar botón Copiar en cada bloque <pre><code>
  for (const pre of document.querySelectorAll(".reporte pre")) {
    const code = pre.querySelector("code");
    if (!code) continue;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "copiar";
    btn.textContent = "Copiar";
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        btn.textContent = "Copiado";
        setTimeout(() => { btn.textContent = "Copiar"; }, 1600);
      } catch {
        btn.textContent = "Error";
        setTimeout(() => { btn.textContent = "Copiar"; }, 1600);
      }
    });
    pre.appendChild(btn);
  }

  // 2. Panel modal móvil (<dialog id="panel-indice">) con clon del #indice
  const dialog = document.getElementById("panel-indice");
  const abrirBtn = document.getElementById("abrir-indice");
  const indice = document.getElementById("indice");
  if (dialog && abrirBtn && indice) {
    const cont = dialog.querySelector(".contenido");
    if (cont) {
      const clon = indice.cloneNode(true);
      clon.removeAttribute("id");
      cont.appendChild(clon);
      clon.addEventListener("click", (e) => {
        if (e.target.closest("a")) dialog.close();
      });
    }

    abrirBtn.addEventListener("click", () => {
      if (!dialog.open) dialog.showModal();
    });

    // Respaldo de light-dismiss para navegadores sin closedby="any" (Safari)
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const fuera = (e) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let presionadoFuera = false;
      dialog.addEventListener("pointerdown", (e) => { presionadoFuera = fuera(e); });
      dialog.addEventListener("pointerup", (e) => {
        if (presionadoFuera && fuera(e)) dialog.close();
      });
    }
  }

  // 3. Respaldo JS para barra de progreso si el navegador no soporta animation-timeline: scroll()
  const progreso = document.querySelector(".progreso");
  const prefiereMenosMovimiento = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (progreso && !prefiereMenosMovimiento && !(window.CSS && CSS.supports("animation-timeline", "scroll()"))) {
    let raf = 0;
    const actualizar = () => {
      raf = 0;
      const total = document.documentElement.scrollHeight - window.innerHeight;
      const pct = total > 0 ? Math.min(1, Math.max(0, window.scrollY / total)) : 0;
      progreso.style.transform = `scaleX(${pct})`;
    };
    window.addEventListener("scroll", () => {
      if (!raf) raf = requestAnimationFrame(actualizar);
    }, { passive: true });
    actualizar();
  }

  // 4. Renderizar ecuaciones matemáticas con KaTeX (si el CDN cargó)
  const reporte = document.querySelector(".reporte");
  if (reporte && typeof window.renderMathInElement === "function") {
    window.renderMathInElement(reporte, {
      delimiters: [
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });
  }
})();
