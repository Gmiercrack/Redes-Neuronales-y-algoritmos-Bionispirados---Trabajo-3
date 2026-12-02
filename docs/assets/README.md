# Identidad de la app: Rumbo

**Nombre:** Rumbo
**Lema:** Planea la ruta. Cuida la vía. Inspira el viaje.

El logo es una carretera con dos paradas y un destino: las tres partes de la app
(demanda y flota, conducción segura y recomendación de viajes).

| Archivo | Uso |
|---|---|
| `rumbo_logo.svg` / `rumbo_logo.png` | Ícono cuadrado (512 px) |
| `rumbo_logo_horizontal.svg` / `.png` | Encabezado de la app, del reporte y del video |
| `favicon.png` | Ícono de la pestaña del navegador (64 px) |

Colores: azul petróleo `#0E4D64`, verde azulado `#137C8B`, naranja `#F2A541`, crema `#F4F1E8`.

En Streamlit:
```python
st.set_page_config(page_title="Rumbo", page_icon="docs/assets/favicon.png", layout="wide")
st.image("docs/assets/rumbo_logo_horizontal.png", width=420)
```
