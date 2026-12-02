"""Aplicación web integrada — Trabajo 3: Redes Neuronales y Algoritmos Bioinspirados.

Ejecución local (un solo comando desde la raíz del repositorio):
    streamlit run app/app.py

Arquitectura desacoplada (Contrato 3):
    Esta aplicación nunca importa código de entrenamiento ni reentrena modelos.
    Consume exclusivamente los contratos de inferencia en `modulo_*/src/predict.py`.
"""
from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from pathlib import Path

# 1) Garantiza resolución de módulos desde la raíz sin importar el directorio actual.
RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

# 2) En Windows, importar torch antes que numpy/pandas evita WinError 1114 (conflicto OpenMP).
import torch  # noqa: F401, E402

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

# 3) Contrato 3: cada función de inferencia (`modulo_*/src/predict.py`) se importa bajo demanda
# dentro de su pestaña para evitar cargar los 3 modelos simultáneamente en el arranque inicial.

# --------------------------------------------------------------------------- Configuración y enlaces
# Completar con las URLs definitivas al publicar el blog, el repositorio y los videos.
ENLACES = {
    "reporte_tecnico": "https://gmiercrack.github.io/Redes-Neuronales-y-algoritmos-Bionispirados---Trabajo-3/",
    "repositorio_git": "https://github.com/Gmiercrack/Redes-Neuronales-y-algoritmos-Bionispirados---Trabajo-3",
    "video_promocional": "https://drive.google.com/file/d/17bbdTCtNyMupeJzLYhN4oFPyPNre4mEu/view?usp=drive_link",
    "videos_individuales": [      # Lista de (etiqueta, url) para videos de contribución individual
        ("Video individual — Gian Carlo Mier Estrada", ""),
        (
            "Video individual — Nestor Enrique Mendoza Rueda",
            "https://drive.google.com/file/d/1g0J74QJa49zxE9bJZifeJUOBUZn4merD/view?usp=drive_link",
        ),
    ],
}

# Paleta editorial "Lino y grafito" coherente con docs/GUIA_DOCUMENTACION_HTML.md
PALETA = {
    "papel": "#F1EEE8",
    "lamina": "#FBFAF7",
    "tinta": "#2A2A2A",
    "tenue": "#65635E",
    "filete": "#D6D2C8",
    "acento": "#2F5D50",
    "m1": "#3A5A80",
    "m2": "#A24C24",
    "m3": "#6A4C7A",
    "ok": "#2E6B3F",
    "aviso": "#8A5A00",
}

NOMBRES_RUTAS = {
    "05001-05615": "Medellín → Rionegro (05001-05615)",
    "11001-50001": "Bogotá → Villavicencio (11001-50001)",
    "50001-11001": "Villavicencio → Bogotá (50001-11001)",
    "63001-66001": "Armenia → Pereira (63001-66001)",
    "66001-63001": "Pereira → Armenia (66001-63001)",
}

NOMBRES_CORREDORES = {
    "05001-05615": "Medellín – Rionegro",
    "11001-50001": "Bogotá – Villavicencio",
    "63001-66001": "Armenia – Pereira",
}

EJEMPLOS_M2 = {
    "Conducción segura · prueba (acierto)": ("safe_driving/00433.jpg", "safe_driving"),
    "Giro · prueba (acierto)": ("turning/02133.jpg", "turning"),
    "Escribir en teléfono · prueba (acierto)": ("texting_phone/03238.jpg", "texting_phone"),
    "Hablar por teléfono · prueba (acierto)": ("talking_phone/06033.jpg", "talking_phone"),
    "Otros comportamientos riesgosos · prueba (acierto)": ("other_activities/06419.jpg", "other_activities"),
    "Caso difícil: mano al rostro vs. llamada (error real)": ("other_activities/06361.jpg", "other_activities"),
    "Caso difícil: cámara frontal en Dhaka — giro (error real)": ("turning/01724.jpg", "turning"),
}

CLASES_SIN_ALERTA_ES = {"Conducción segura", "Giro"}

PREFERENCIAS_ES = {
    "Beaches": "Playas (Beaches)",
    "Historical": "Histórico (Historical)",
    "City": "Ciudad (City)",
    "Nature": "Naturaleza (Nature)",
    "Adventure": "Aventura (Adventure)",
}

TIPOS_ES = {
    "Beach": "Playa",
    "Historical": "Histórico",
    "City": "Ciudad",
    "Nature": "Naturaleza",
    "Adventure": "Aventura",
}


# --------------------------------------------------------------------------- Utilidades y caché
def _inyectar_estilos() -> None:
    st.markdown(
        f"""
        <style>
          .stApp {{
            background-color: {PALETA["papel"]};
            color: {PALETA["tinta"]};
          }}
          .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
          }}
          .encabezado-app {{
            background: {PALETA["lamina"]};
            border: 1px solid {PALETA["filete"]};
            border-top: 4px solid {PALETA["acento"]};
            border-radius: 8px;
            padding: 1.25rem 1.5rem 1.1rem 1.5rem;
            margin-bottom: 1.1rem;
          }}
          .encabezado-app .antetitulo {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {PALETA["acento"]};
            font-weight: 700;
            margin: 0 0 0.25rem 0;
          }}
          .encabezado-app h1 {{
            font-size: 1.75rem;
            margin: 0 0 0.35rem 0;
            color: {PALETA["tinta"]};
            line-height: 1.2;
          }}
          .encabezado-app p.subtitulo {{
            margin: 0;
            color: {PALETA["tenue"]};
            font-size: 0.96rem;
          }}
          .tarjeta-alerta {{
            border-radius: 8px;
            padding: 1rem 1.2rem;
            border: 1px solid {PALETA["filete"]};
            margin-bottom: 0.9rem;
          }}
          .tarjeta-alerta.peligro {{
            background: #FDF3EF;
            border-left: 5px solid {PALETA["m2"]};
          }}
          .tarjeta-alerta.segura {{
            background: #F1F8F3;
            border-left: 5px solid {PALETA["ok"]};
          }}
          .tarjeta-alerta .etiqueta {{
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            margin-bottom: 0.2rem;
          }}
          .tarjeta-alerta.peligro .etiqueta {{ color: {PALETA["m2"]}; }}
          .tarjeta-alerta.segura .etiqueta {{ color: {PALETA["ok"]}; }}
          .tarjeta-alerta .titulo {{
            font-size: 1.2rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            color: {PALETA["tinta"]};
          }}
          .tarjeta-alerta .detalle {{
            font-size: 0.9rem;
            color: {PALETA["tenue"]};
            margin: 0;
          }}
          .pill-pendiente {{
            display: inline-block;
            font-size: 0.78rem;
            color: {PALETA["tenue"]};
            background: {PALETA["papel"]};
            border: 1px dashed {PALETA["filete"]};
            border-radius: 6px;
            padding: 0.28rem 0.6rem;
            margin: 0.18rem 0;
            width: 100%;
          }}
          div[data-testid="stMetric"] {{
            background: {PALETA["lamina"]};
            border: 1px solid {PALETA["filete"]};
            border-radius: 8px;
            padding: 0.75rem 0.95rem;
          }}
          button[data-baseweb="tab"] {{
            font-weight: 600;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _estilo_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(stroke=None, fill=PALETA["lamina"])
        .configure(background=PALETA["lamina"])
        .configure_axis(
            gridColor="#E3DFD6",
            gridDash=[3, 3],
            domainColor=PALETA["filete"],
            tickColor=PALETA["filete"],
            labelColor=PALETA["tenue"],
            titleColor=PALETA["tinta"],
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor=PALETA["tinta"],
            titleColor=PALETA["tinta"],
            orient="top",
        )
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _inferir_demanda(ruta: str, ocupacion_obj: float, cuantil: float, origen: str | None) -> dict:
    from modulo_1_demanda.src.predict import predict_demand

    return predict_demand(ruta=ruta, ocupacion_obj=ocupacion_obj, cuantil=cuantil, origen=origen)


@st.cache_data(show_spinner=False, max_entries=16)
def _leer_imagen_ejemplo_m2(img_id: str) -> bytes:
    zip_path = RAIZ / "modulo_2_imagenes" / "data" / "processed" / "imagenes_128.zip"
    with zipfile.ZipFile(zip_path, "r") as zf:
        return zf.read(img_id)


@st.cache_data(show_spinner=False, max_entries=48)
def _inferir_conductor(image_bytes: bytes, image_hash: str, umbral_alerta: float) -> dict:
    from modulo_2_imagenes.src.predict import predict_driver

    del image_hash  # clave explícita para invalidación limpia del caché
    return predict_driver(image_bytes=image_bytes, umbral_alerta=umbral_alerta)


@st.cache_data(show_spinner=False)
def _catalogo_usuarios_m3() -> pd.DataFrame:
    ruta_csv = RAIZ / "modulo_3_recomendacion" / "data" / "kaggle" / "Final_Updated_Expanded_Users.csv"
    df = pd.read_csv(ruta_csv)
    df["etiqueta"] = df.apply(
        lambda r: f"Usuario #{int(r['UserID']):03d} · {r['Name']} ({r['Preferences']})",
        axis=1,
    )
    return df


@st.cache_data(show_spinner=False, max_entries=64)
def _inferir_recomendaciones(user_id: int | None, preferencias: tuple[str, ...], k: int) -> dict:
    from modulo_3_recomendacion.src.predict import recommend_destinations

    return recommend_destinations(user_id=user_id, preferencias=list(preferencias), k=k)


def _render_enlace(etiqueta: str, url: str) -> None:
    if url and url.strip():
        st.link_button(etiqueta, url.strip(), width="stretch")
    else:
        st.markdown(f'<div class="pill-pendiente">{etiqueta} · <em>enlace pendiente</em></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- Barra lateral y cabecera
def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### Navegación y entregables")
        st.caption(
            "Trabajo 3 · Redes Neuronales y Algoritmos Bioinspirados · "
            "Universidad Nacional de Colombia, Sede Medellín (2026-02)."
        )
        _render_enlace("Reporte técnico (blog)", ENLACES["reporte_tecnico"])
        _render_enlace("Repositorio Git", ENLACES["repositorio_git"])
        _render_enlace("Video promocional", ENLACES["video_promocional"])

        st.markdown("#### Videos de contribución individual")
        for etiqueta, url in ENLACES["videos_individuales"]:
            _render_enlace(etiqueta, url)

        st.divider()
        st.markdown("#### Arquitectura de inferencia")
        st.markdown(
            "- **Sin reentrenamiento:** todos los modelos se cargan desde `artifacts/models/`.\n"
            "- **100 % offline:** sin llamadas a APIs externas ni internet.\n"
            "- **M1:** MLP global (cuasi-Poisson + P90) + modelo de flota.\n"
            "- **M2:** MobileNetV2 fine-tuned + Grad-CAM en vivo.\n"
            "- **M3:** Dos Torres (ID + contenido / solo contenido)."
        )


def _render_cabecera() -> None:
    st.markdown(
        """
        <div class="encabezado-app">
          <p class="antetitulo">Trabajo 3 · Redes Neuronales y Algoritmos Bioinspirados · UNAL Medellín</p>
          <h1>Sistema Inteligente Integrado para Transporte Intermunicipal</h1>
          <p class="subtitulo">
            Explora los tres módulos productivos entrenados offline: pronóstico de demanda y planeación de flota a 30 días,
            detección de conducción distractiva con mapas Grad-CAM, y recomendación personalizada de destinos turísticos.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- Pestaña 1: Demanda y Flota
def _render_tab_m1() -> None:
    from modulo_1_demanda.src.predict import rutas_disponibles

    st.subheader("Pronóstico de demanda a 30 días y dimensionamiento de flota")
    st.caption(
        "Selecciona una ruta intermunicipal y ajusta la ocupación objetivo y el cuantil de cobertura para observar "
        "en tiempo real el impacto sobre los despachos, los vehículos diarios y la planta total de conductores."
    )

    rutas = rutas_disponibles()
    c1, c2, c3, c4 = st.columns([1.45, 1.0, 1.0, 1.25])
    with c1:
        ruta = st.selectbox(
            "Ruta (origen → destino)",
            options=rutas,
            format_func=lambda r: NOMBRES_RUTAS.get(r, r),
        )
    with c2:
        ocupacion = st.slider(
            "Ocupación objetivo",
            min_value=0.50,
            max_value=1.00,
            value=0.80,
            step=0.05,
            format="%.2f",
            help="Fracción objetivo de sillas ocupadas por despacho (política base: 0.80).",
        )
    with c3:
        cuantil = st.slider(
            "Cuantil de dimensionamiento",
            min_value=0.50,
            max_value=0.90,
            value=0.90,
            step=0.05,
            format="%.2f",
            help="0.50 dimensiona con la media puntual; 0.90 dimensiona con el cuantil P90.",
        )
    with c4:
        escenario = st.selectbox(
            "Horizonte a visualizar",
            options=["futuro", "semana_santa_2025"],
            format_func=lambda x: (
                "Próximos 30 días (último origen)"
                if x == "futuro"
                else "Histórico: Semana Santa 2025 (con real)"
            ),
        )

    origen = None if escenario == "futuro" else "2025-04-05"

    with st.spinner("Calculando pronóstico y dimensionamiento operativo..."):
        res = _inferir_demanda(ruta, ocupacion, cuantil, origen)
        base = _inferir_demanda(ruta, 0.80, 0.90, origen)

    if res.get("nota_cuantil"):
        st.info(res["nota_cuantil"])

    corredor_lbl = NOMBRES_CORREDORES.get(res["corredor"], res["corredor"])
    tiene_regreso = res["ruta_regreso"] is not None

    dem_total = int(round(sum(res["demanda_dimensionamiento"])))
    dem_total_base = int(round(sum(base["demanda_dimensionamiento"])))
    veh_max = int(max(res["vehiculos"]))
    veh_max_base = int(max(base["vehiculos"]))
    cond_dia_max = int(max(res["conductores"]))
    cond_dia_max_base = int(max(base["conductores"]))
    planta = int(res["planta_conductores"])
    planta_base = int(base["planta_conductores"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Demanda 30 días (dim.)",
        f"{dem_total:,}".replace(",", " "),
        delta=f"{dem_total - dem_total_base:+,}".replace(",", " ") if dem_total != dem_total_base else "Política base",
        delta_color="off",
        help="Suma de pasajeros proyectados en 30 días usados para dimensionar despachos.",
    )
    k2.metric(
        "Pico de vehículos / día",
        f"{veh_max}",
        delta=f"{veh_max - veh_max_base:+d} vs. base" if veh_max != veh_max_base else "Igual a base (0.80 / P90)",
        delta_color="inverse" if veh_max != veh_max_base else "off",
        help=f"Vehículos máximos diarios requeridos en el corredor {corredor_lbl}.",
    )
    k3.metric(
        "Pico conductores en turno",
        f"{cond_dia_max}",
        delta=f"{cond_dia_max - cond_dia_max_base:+d} vs. base" if cond_dia_max != cond_dia_max_base else "Igual a base",
        delta_color="inverse" if cond_dia_max != cond_dia_max_base else "off",
        help="Conductores en operación el día pico (tope legal de 10 h/día).",
    )
    k4.metric(
        "Planta de conductores",
        f"{planta}",
        delta=f"{planta - planta_base:+d} vs. base" if planta != planta_base else "Igual a base",
        delta_color="inverse" if planta != planta_base else "off",
        help="Nómina requerida considerando 42 h/semana (Ley 2101/2021), descanso semanal (CST art. 172) y 5 % de ausentismo.",
    )

    df = pd.DataFrame(
        {
            "fecha": pd.to_datetime(res["fechas"]),
            "media": res["pronostico"],
            "p90": res["cuantil_alto"],
            "dimensionamiento": res["demanda_dimensionamiento"],
            "real": res["real"],
            "despachos": res["despachos"],
            "vehiculos": res["vehiculos"],
            "conductores": res["conductores"],
        }
    )
    if res["despachos_regreso"] is not None:
        df["despachos_regreso"] = res["despachos_regreso"]

    # Gráfico 1: Pronóstico con banda de incertidumbre (media a P90)
    st.markdown(f"#### Pronóstico de demanda diaria · {NOMBRES_RUTAS.get(ruta, ruta)}")
    banda = (
        alt.Chart(df)
        .mark_area(color=PALETA["m1"], opacity=0.18)
        .encode(
            x=alt.X("fecha:T", title="Fecha"),
            y=alt.Y("media:Q", title="Pasajeros / día"),
            y2="p90:Q",
            tooltip=[
                alt.Tooltip("fecha:T", title="Fecha", format="%Y-%m-%d"),
                alt.Tooltip("media:Q", title="Pronóstico puntual (media)", format=",.0f"),
                alt.Tooltip("p90:Q", title="Banda alta (P90)", format=",.0f"),
                alt.Tooltip("dimensionamiento:Q", title=f"Demanda dim. (q={cuantil:.2f})", format=",.0f"),
            ],
        )
    )

    series_cols = ["media", "p90", "dimensionamiento"]
    nombres_series = {
        "media": "Pronóstico puntual (media)",
        "p90": "Cuantil P90",
        "dimensionamiento": f"Demanda usada (q={cuantil:.2f})",
        "real": "Demanda real observada",
    }
    colores_dom = [nombres_series["media"], nombres_series["p90"], nombres_series["dimensionamiento"]]
    colores_ran = [PALETA["m1"], "#7D9AB8", PALETA["acento"]]

    if df["real"].notna().any():
        series_cols.append("real")
        colores_dom.append(nombres_series["real"])
        colores_ran.append(PALETA["tinta"])

    df_long = df.melt(id_vars=["fecha"], value_vars=series_cols, var_name="serie", value_name="pasajeros")
    df_long["serie_lbl"] = df_long["serie"].map(nombres_series)

    lineas = (
        alt.Chart(df_long.dropna(subset=["pasajeros"]))
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X("fecha:T", title="Fecha"),
            y=alt.Y("pasajeros:Q", title="Pasajeros / día"),
            color=alt.Color(
                "serie_lbl:N",
                title="Serie",
                scale=alt.Scale(domain=colores_dom, range=colores_ran),
            ),
            strokeDash=alt.condition(
                alt.datum.serie == "p90",
                alt.value([5, 4]),
                alt.value([1, 0]),
            ),
            tooltip=[
                alt.Tooltip("fecha:T", title="Fecha", format="%Y-%m-%d"),
                alt.Tooltip("serie_lbl:N", title="Serie"),
                alt.Tooltip("pasajeros:Q", title="Pasajeros", format=",.0f"),
            ],
        )
    )

    chart_dem = _estilo_chart((banda + lineas).properties(height=320).interactive())
    st.altair_chart(chart_dem, width="stretch")

    # Gráfico 2: Vehículos y conductores diarios
    st.markdown(f"#### Flota y conductores diarios requeridos · Corredor {corredor_lbl}")
    df_flota = df.melt(
        id_vars=["fecha", "despachos"],
        value_vars=["vehiculos", "conductores"],
        var_name="recurso",
        value_name="cantidad",
    )
    df_flota["recurso_lbl"] = df_flota["recurso"].map(
        {"vehiculos": "Vehículos requeridos / día", "conductores": "Conductores en servicio / día"}
    )
    chart_flota = _estilo_chart(
        alt.Chart(df_flota)
        .mark_line(point=True, strokeWidth=2.2)
        .encode(
            x=alt.X("fecha:T", title="Fecha"),
            y=alt.Y("cantidad:Q", title="Unidades por día"),
            color=alt.Color(
                "recurso_lbl:N",
                title="Recurso operativo",
                scale=alt.Scale(
                    domain=["Vehículos requeridos / día", "Conductores en servicio / día"],
                    range=[PALETA["m1"], PALETA["m2"]],
                ),
            ),
            tooltip=[
                alt.Tooltip("fecha:T", title="Fecha", format="%Y-%m-%d"),
                alt.Tooltip("recurso_lbl:N", title="Recurso"),
                alt.Tooltip("cantidad:Q", title="Cantidad", format=",.0f"),
                alt.Tooltip("despachos:Q", title="Despachos (sentido elegido)", format=",.0f"),
            ],
        )
        .properties(height=270)
        .interactive()
    )
    st.altair_chart(chart_flota, width="stretch")

    nota_regreso = (
        f"Incluye el sentido de regreso **{NOMBRES_RUTAS.get(res['ruta_regreso'], res['ruta_regreso'])}** en el cálculo de vueltas y flota del corredor."
        if tiene_regreso
        else "La serie de regreso (Rionegro → Medellín) no existe en SuperTransporte; la flota del corredor asume demanda de regreso simétrica."
    )
    st.caption(
        f"**Modelo activo:** `{res['modelo'].upper()}` global · **Capacidad efectiva media:** "
        f"`{res['capacidad_media']:.1f}` sillas/despacho · {nota_regreso}"
    )

    with st.expander("Ver tabla diaria de pronóstico, despachos y flota"):
        df_tabla = df.copy()
        df_tabla["fecha"] = df_tabla["fecha"].dt.strftime("%Y-%m-%d")
        st.dataframe(df_tabla, width="stretch", hide_index=True)
        st.download_button(
            "Descargar pronóstico y flota (CSV)",
            data=df_tabla.to_csv(index=False).encode("utf-8"),
            file_name=f"pronostico_flota_{ruta}.csv",
            mime="text/csv",
        )


# --------------------------------------------------------------------------- Pestaña 2: Seguridad Vial
def _render_tab_m2() -> None:
    st.subheader("Clasificación de conducción distractiva e interpretabilidad (Grad-CAM)")
    st.caption(
        "Sube una fotografía del conductor o elige una imagen real del conjunto de prueba offline. "
        "Ajusta el umbral de decisión para evaluar el equilibrio entre falsas alarmas y distracciones omitidas."
    )

    c_src, c_thr = st.columns([1.4, 1.0])
    with c_src:
        modo_img = st.radio(
            "Fuente de la imagen",
            options=["ejemplo", "subir"],
            format_func=lambda x: (
                "Probar imagen de ejemplo (conjunto de prueba offline)"
                if x == "ejemplo"
                else "Subir imagen propia (.jpg / .png)"
            ),
            horizontal=True,
        )
    with c_thr:
        umbral = st.slider(
            "Umbral de alerta (P de distracción)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            format="%.2f",
            help=(
                "Umbrales de referencia en prueba (MobileNetV2): "
                "0.20 alta seguridad (20.3 FN / 79.3 FA por 1 000 imgs); "
                "0.40 costo simétrico (40.5 FN / 42.3 FA); "
                "0.50 equilibrado (54.6 FN / 30.8 FA)."
            ),
        )

    image_bytes: bytes | None = None
    etiqueta_real: str | None = None
    nombre_archivo: str = ""

    if modo_img == "subir":
        archivo = st.file_uploader(
            "Carga una fotografía del conductor",
            type=["jpg", "jpeg", "png"],
            help="La imagen se procesa localmente en CPU con MobileNetV2 fine-tuned (sin salir de la máquina).",
        )
        if archivo is not None:
            image_bytes = archivo.getvalue()
            nombre_archivo = archivo.name
    else:
        ejemplo = st.selectbox("Selecciona una imagen del conjunto de prueba", options=list(EJEMPLOS_M2.keys()))
        img_id, clase_real = EJEMPLOS_M2[ejemplo]
        image_bytes = _leer_imagen_ejemplo_m2(img_id)
        etiqueta_real = clase_real
        nombre_archivo = img_id

    if not image_bytes:
        st.info("Sube una imagen en formato JPG o PNG para obtener la clasificación, probabilidades y mapa Grad-CAM.")
        return

    img_hash = hashlib.sha256(image_bytes).hexdigest()
    with st.spinner("Ejecutando MobileNetV2 y calculando mapa Grad-CAM..."):
        res = _inferir_conductor(image_bytes, img_hash, round(umbral, 2))

    alerta = res["alerta"]
    p_alerta = res["probabilidad_alerta"]
    clase_es = res["clase_es"]
    conc = res["concentracion_central"]

    clase_css = "peligro" if alerta else "segura"
    etiqueta_alerta = "CON ALERTA · DISTRACCIÓN DETECTADA" if alerta else "SIN ALERTA · CONDUCCIÓN NORMAL"
    accion_sugerida = (
        "Disparar aviso sonoro/visual en cabina y registrar evento de telemetría."
        if alerta
        else "No activar alerta en cabina (se mantiene monitoreo pasivo)."
    )
    info_real = f" · Etiqueta real en prueba: <code>{etiqueta_real}</code>" if etiqueta_real else ""

    st.markdown(
        f"""
        <div class="tarjeta-alerta {clase_css}">
          <div class="etiqueta">{etiqueta_alerta}</div>
          <p class="titulo">Clase predicha: {clase_es} ({res['probabilidades_es'][clase_es] * 100:.1f} %)</p>
          <p class="detalle">
            Probabilidad agregada de alerta: <strong>{p_alerta * 100:.1f} %</strong> (umbral configurado: {umbral * 100:.0f} %)
            · Atención Grad-CAM en zona central: <strong>{conc * 100:.1f} %</strong>{info_real}<br>
            <em>Acción operativa:</em> {accion_sugerida}
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_orig, col_gcam = st.columns(2)
    with col_orig:
        with Image.open(io.BytesIO(image_bytes)) as im_raw:
            im_vis = ImageOps.exif_transpose(im_raw).convert("RGB")
        st.image(im_vis, caption=f"Imagen analizada ({nombre_archivo})", width="stretch")
    with col_gcam:
        st.image(
            res["gradcam_png_bytes"],
            caption=f"Mapa de interpretabilidad Grad-CAM · {res['modelo']} (zona central: {conc * 100:.1f} %)",
            width="stretch",
        )

    st.markdown("#### Distribución de probabilidades por clase")
    filas_p = []
    for nombre_es, prob in res["probabilidades_es"].items():
        grupo = "Sin alerta" if nombre_es in CLASES_SIN_ALERTA_ES else "Con alerta"
        filas_p.append({"clase": nombre_es, "probabilidad": prob * 100.0, "grupo": grupo})
    df_prob = pd.DataFrame(filas_p).sort_values("probabilidad", ascending=False)

    barras = (
        alt.Chart(df_prob)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("clase:N", sort="-x", title=None),
            x=alt.X("probabilidad:Q", title="Probabilidad (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "grupo:N",
                title="Política de alertas",
                scale=alt.Scale(domain=["Sin alerta", "Con alerta"], range=[PALETA["ok"], PALETA["m2"]]),
            ),
            tooltip=[
                alt.Tooltip("clase:N", title="Clase"),
                alt.Tooltip("grupo:N", title="Agrupación"),
                alt.Tooltip("probabilidad:Q", title="Probabilidad (%)", format=".2f"),
            ],
        )
        .properties(height=210)
    )
    etiquetas = barras.mark_text(align="left", dx=6, color=PALETA["tinta"], fontSize=11).encode(
        text=alt.Text("probabilidad:Q", format=".1f")
    )
    st.altair_chart(_estilo_chart(barras + etiquetas), width="stretch")

    st.caption(
        "**Agrupación de política:** *Sin alerta* = Conducción segura + Giro · "
        "*Con alerta* = Escribir en teléfono + Hablar por teléfono + Otros comportamientos riesgosos."
    )


# --------------------------------------------------------------------------- Pestaña 3: Recomendación
def _render_tab_m3() -> None:
    from modulo_3_recomendacion.src.predict import PREFERENCIAS

    st.subheader("Recomendación personalizada de destinos turísticos (India)")
    st.caption(
        "Selecciona un cliente existente para consultar su historial y sus Top-K recomendaciones con Dos Torres "
        "(ID + contenido), o crea un perfil nuevo seleccionando preferencias para evaluar la estrategia cold-start."
    )

    c_modo, c_k = st.columns([1.6, 1.0])
    with c_modo:
        modo = st.radio(
            "Tipo de usuario",
            options=["existente", "nuevo"],
            format_func=lambda x: (
                "Usuario existente (con historial)"
                if x == "existente"
                else "Crear perfil nuevo (sin historial / cold-start)"
            ),
            horizontal=True,
        )
    with c_k:
        k = st.slider("Número de destinos recomendados (K)", min_value=1, max_value=20, value=5, step=1)

    user_id: int | None = None
    prefs_elegidas: list[str] = []

    if modo == "existente":
        df_users = _catalogo_usuarios_m3()
        etiquetas = df_users["etiqueta"].tolist()
        ids = df_users["UserID"].tolist()
        # Por defecto: Usuario #002 (Rohan), que tiene visitas en historial.
        idx_default = ids.index(2) if 2 in ids else 0
        sel_idx = st.selectbox(
            "Selecciona un cliente del catálogo (999 usuarios)",
            options=range(len(ids)),
            index=idx_default,
            format_func=lambda i: etiquetas[i],
        )
        user_id = int(ids[sel_idx])
    else:
        prefs_elegidas = st.multiselect(
            "Selecciona tus preferencias de viaje",
            options=PREFERENCIAS,
            default=["Beaches", "Historical"],
            format_func=lambda p: PREFERENCIAS_ES.get(p, p),
            help="Las preferencias alimentan la torre de contenido del modelo Dos Torres (sin embedding de ID).",
        )

    with st.spinner("Generando recomendaciones Top-K..."):
        res = _inferir_recomendaciones(user_id, tuple(prefs_elegidas), k)

    st.warning(
        f"**Nota metodológica del conjunto de datos:** {res['advertencia']} "
        "El catálogo contiene 1 000 IDs que corresponden a 5 lugares reales repetidos 200 veces cada uno."
    )

    perfil = res["perfil"]
    if user_id is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cliente", f"{perfil.get('Name', '—')} (#{user_id})")
        m2.metric("Preferencias", str(perfil.get("Preferences", "—")))
        m3.metric("Grupo de viaje", f"{perfil.get('NumberOfAdults', 0)} adultos · {perfil.get('NumberOfChildren', 0)} niños")
        m4.metric("Interacciones previas", str(len(res["historial"])))
    else:
        st.info(
            f"**Perfil nuevo (cold-start)** · Preferencias declaradas: **{perfil.get('Preferences', '—')}** · "
            "Modelo empleado: `DosTorres (solo contenido)`."
        )

    col_hist, col_recs = st.columns([1.0, 1.45])
    with col_hist:
        st.markdown("#### Historial del cliente")
        if user_id is None:
            st.caption("Usuario nuevo sin visitas ni reseñas previas.")
        elif not res["historial"]:
            st.caption("Este usuario existe en el registro pero no tiene interacciones históricas (cold-start puro).")
        else:
            df_h = pd.DataFrame(res["historial"]).rename(
                columns={
                    "destino": "Destino",
                    "tipo": "Tipo",
                    "fecha": "Fecha",
                    "calificacion": "Calificación",
                    "fuente": "Fuente",
                }
            )
            df_h["Tipo"] = df_h["Tipo"].map(lambda t: TIPOS_ES.get(t, t))
            df_h["Fecha"] = df_h["Fecha"].fillna("—")
            st.dataframe(df_h, width="stretch", hide_index=True)

    with col_recs:
        st.markdown(f"#### Top-{k} destinos recomendados")
        df_r = pd.DataFrame(res["recomendaciones"])
        df_r.insert(0, "Rank", range(1, len(df_r) + 1))
        df_r["tipo_es"] = df_r["tipo"].map(lambda t: TIPOS_ES.get(t, t))
        df_vista = df_r[
            ["Rank", "nombre", "DestinationID", "tipo_es", "estado", "mejor_epoca", "popularidad", "puntaje"]
        ].rename(
            columns={
                "nombre": "Destino",
                "DestinationID": "ID",
                "tipo_es": "Tipo",
                "estado": "Estado",
                "mejor_epoca": "Mejor época",
                "popularidad": "Popularidad",
                "puntaje": "Puntaje",
            }
        )
        st.dataframe(df_vista, width="stretch", hide_index=True)

    # Distribución de los Top-K recomendados por lugar / tipo
    if not df_r.empty:
        st.markdown("#### Composición de los destinos recomendados")
        conteo = (
            df_r.groupby(["nombre", "tipo_es"], as_index=False)
            .size()
            .rename(columns={"size": "cantidad", "nombre": "Destino", "tipo_es": "Tipo"})
        )
        chart_m3 = _estilo_chart(
            alt.Chart(conteo)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("Destino:N", sort="-x", title=None),
                x=alt.X("cantidad:Q", title="Apariciones en el Top-K", axis=alt.Axis(tickMinStep=1)),
                color=alt.Color("Tipo:N", title="Tipo de destino", scale=alt.Scale(scheme="tableau10")),
                tooltip=["Destino:N", "Tipo:N", "cantidad:Q"],
            )
            .properties(height=max(140, 38 * len(conteo)))
        )
        st.altair_chart(chart_m3, width="stretch")


# --------------------------------------------------------------------------- Punto de entrada
def main() -> None:
    st.set_page_config(
        page_title="Sistema Inteligente de Transporte · Trabajo 3",
        page_icon="🚌",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inyectar_estilos()
    _render_sidebar()
    _render_cabecera()

    modulo = st.segmented_control(
        "Módulo activo",
        options=["m1", "m2", "m3"],
        default="m1",
        required=True,
        format_func=lambda m: {
            "m1": "1 · Demanda y Operación de Flota",
            "m2": "2 · Seguridad Vial (Conducción Distractiva)",
            "m3": "3 · Recomendación de Destinos",
        }[m],
        width="stretch",
        label_visibility="collapsed",
        key="modulo_activo",
    )
    if modulo == "m2":
        _render_tab_m2()
    elif modulo == "m3":
        _render_tab_m3()
    else:
        _render_tab_m1()


if __name__ == "__main__":
    main()
