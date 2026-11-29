"""Estilo común de figuras: mismas fuentes, tamaños y guardado en artifacts/figures/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})


def guardar_figura(fig, directorio: Path, nombre: str) -> Path:
    """Guarda en PNG; `nombre` debe incluir el número de figura del reporte (p. ej. 'fig_m1_03_pronostico')."""
    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    ruta = directorio / f"{nombre}.png"
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    return ruta
