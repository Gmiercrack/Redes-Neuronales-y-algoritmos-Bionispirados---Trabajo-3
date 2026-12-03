"""Rumbo — Aplicación web integrada (Trabajo 3: Redes Neuronales y Algoritmos Bioinspirados).

Ejecución local (un solo comando desde la raíz del repositorio):
    streamlit run app/app.py

Arquitectura desacoplada (Contrato 3):
    Esta aplicación nunca importa código de entrenamiento ni reentrena modelos.
    Consume exclusivamente los contratos de inferencia en `modulo_*/src/predict.py`.
"""
from __future__ import annotations

import hashlib
import html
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

# 3) Contrato 3: cada función de inferencia (`modulo_*/src/predict.py`) se importa bajo demanda
# dentro de su módulo para evitar cargar los 3 modelos simultáneamente en el arranque inicial.

# --------------------------------------------------------------------------- Identidad y enlaces
LOGO_HORIZONTAL = RAIZ / "docs" / "assets" / "rumbo_logo_horizontal.png"
FAVICON_RUTA = RAIZ / "docs" / "assets" / "favicon.png"

ENLACES = {
    "reporte_tecnico": "https://gmiercrack.github.io/Redes-Neuronales-y-algoritmos-Bionispirados---Trabajo-3/",
    "repositorio_git": "https://github.com/Gmiercrack/Redes-Neuronales-y-algoritmos-Bionispirados---Trabajo-3",
    "video_promocional": "https://drive.google.com/file/d/1DKrFIJH4qE70ACWe6Ys9pjpTw7Voukdy/view?usp=drive_link",
    "videos_individuales": [
        (
            "Video · Gian Carlo Mier",
            "https://drive.google.com/file/d/1G-pHaTkE2RonA2b6juyTmQFOJOdDUAhI/view?usp=drive_link",
        ),
        (
            "Video · Nestor E. Mendoza",
            "https://drive.google.com/file/d/1g0J74QJa49zxE9bJZifeJUOBUZn4merD/view?usp=drive_link",
        ),
    ],
}

# Paleta analítica minimalista alineada con la marca Rumbo (WCAG AA >= 4.5:1)
PALETA = {
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "sidebar": "#F1F5F9",
    "border": "#CBD5E1",
    "border_soft": "#E2E8F0",
    "ink": "#0F172A",
    "muted": "#475569",
    "primary": "#0E4D64",
    "primary_soft": "#E6F1F4",
    "teal": "#137C8B",
    "orange": "#F2A541",
    "ok": "#059669",
    "ok_soft": "#ECFDF5",
    "danger": "#DC2626",
    "danger_soft": "#FEF2F2",
    "m3": "#7C3AED",
    "m3_soft": "#F5F3FF",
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
    "Caso límite (P≈44 %): escribir en teléfono — sensible al umbral": ("texting_phone/03958.jpg", "texting_phone"),
    "Caso límite (P≈42 %): cámara frontal en Dhaka — sensible al umbral": ("turning/01698.jpg", "turning"),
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

PREFERENCIAS_DESC = {
    "Beaches": "Sol, costa y descanso",
    "Historical": "Patrimonio y arquitectura",
    "City": "Turismo urbano y cultura",
    "Nature": "Montaña y ecoturismo",
    "Adventure": "Rutas activas y aire libre",
}

TIPOS_ES = {
    "Beach": "Playa",
    "Historical": "Histórico",
    "City": "Ciudad",
    "Nature": "Naturaleza",
    "Adventure": "Aventura",
}


# --------------------------------------------------------------------------- Estilos y componentes UI
def _inyectar_estilos() -> None:
    st.markdown(
        f"""
        <style>
          .stApp {{
            background-color: {PALETA["bg"]};
            color: {PALETA["ink"]};
          }}
          .block-container {{
            padding-block: 1.15rem 2.4rem;
            max-inline-size: 1320px;
          }}
          section[data-testid="stSidebar"] {{
            background-color: {PALETA["sidebar"]};
            border-inline-end: 1px solid {PALETA["border_soft"]};
          }}
          section[data-testid="stSidebar"] .block-container {{
            padding-block-start: 1rem;
          }}
          /* Sidebar minimalista uniforme: solo texto seleccionable, sin bolas ni cajas */
          .sb-kicker {{
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {PALETA["muted"]};
            margin: 0.35rem 0 0.35rem 0.6rem;
          }}
          .sb-sep {{
            border: 0;
            border-top: 1px solid {PALETA["border_soft"]};
            margin: 0.75rem 0;
          }}
          section[data-testid="stSidebar"] button[kind="tertiary"] {{
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.36rem 0.6rem !important;
            border: none !important;
            background: transparent !important;
            border-radius: 6px !important;
            color: {PALETA["muted"]} !important;
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            min-height: 2rem !important;
            margin: 0 !important;
            box-shadow: none !important;
          }}
          section[data-testid="stSidebar"] button[kind="tertiary"]:hover {{
            background: rgba(14, 77, 100, 0.07) !important;
            color: {PALETA["ink"]} !important;
          }}
          section[data-testid="stSidebar"] button[kind="tertiary"]:has(strong) {{
            color: {PALETA["primary"]} !important;
            background: rgba(14, 77, 100, 0.09) !important;
            border-left: 3px solid {PALETA["primary"]} !important;
            border-radius: 0 6px 6px 0 !important;
          }}
          .sb-links {{
            display: flex;
            flex-direction: column;
            gap: 0.12rem;
          }}
          .sb-link {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.36rem 0.6rem;
            border-radius: 6px;
            font-size: 0.88rem;
            font-weight: 500;
            color: {PALETA["muted"]} !important;
            text-decoration: none !important;
            line-height: 1.35;
          }}
          .sb-link:hover {{
            background: rgba(14, 77, 100, 0.07);
            color: {PALETA["ink"]} !important;
            text-decoration: none !important;
          }}
          .sb-link.disabled {{
            opacity: 0.58;
            cursor: default;
          }}
          .sb-link.disabled:hover {{
            background: transparent;
            color: {PALETA["muted"]} !important;
          }}
          /* Encabezado compacto del módulo activo */
          .dash-header {{
            background: {PALETA["surface"]};
            border: 1px solid {PALETA["border"]};
            border-radius: 10px;
            padding: 0.9rem 1.2rem;
            margin-block-end: 0.85rem;
          }}
          .dash-header .eyebrow {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            margin-block-end: 0.35rem;
          }}
          .dash-header .eyebrow.m1 {{ background: {PALETA["primary_soft"]}; color: {PALETA["primary"]}; }}
          .dash-header .eyebrow.m2 {{ background: {PALETA["danger_soft"]}; color: {PALETA["danger"]}; }}
          .dash-header .eyebrow.m3 {{ background: {PALETA["m3_soft"]}; color: {PALETA["m3"]}; }}
          .dash-header h1 {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {PALETA["ink"]};
            line-height: 1.25;
            text-wrap: balance;
            margin: 0 0 0.18rem 0;
          }}
          .dash-header p {{
            font-size: 0.9rem;
            color: {PALETA["muted"]};
            line-height: 1.45;
            margin: 0;
          }}
          .section-kicker {{
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: {PALETA["muted"]};
            margin: 0 0 0.55rem 0;
          }}
          .ctrl-hint {{
            font-size: 0.76rem;
            color: {PALETA["muted"]};
            line-height: 1.4;
            margin-block: -0.25rem 0.45rem;
            overflow-wrap: break-word;
          }}
          /* Tarjetas KPI */
          .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.85rem;
            margin-block: 0.75rem 1rem;
          }}
          .kpi-card {{
            background: {PALETA["surface"]};
            border: 1px solid {PALETA["border"]};
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            min-block-size: 6.4rem;
            min-inline-size: 0;
            display: flex;
            flex-direction: column;
            gap: 0.28rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
          }}
          .kpi-card.accent-blue {{ border-top: 3px solid {PALETA["primary"]}; }}
          .kpi-card.accent-ok {{ border-top: 3px solid {PALETA["ok"]}; background: #FAFFFC; }}
          .kpi-card.accent-danger {{ border-top: 3px solid {PALETA["danger"]}; background: #FFFAFA; }}
          .kpi-card.accent-violet {{ border-top: 3px solid {PALETA["m3"]}; }}
          .kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            color: {PALETA["muted"]};
            line-height: 1.3;
          }}
          .kpi-value {{
            font-size: 1.42rem;
            font-weight: 700;
            color: {PALETA["ink"]};
            line-height: 1.25;
            overflow-wrap: break-word;
          }}
          .kpi-value.compact {{
            font-size: 1.06rem;
            line-height: 1.35;
          }}
          .kpi-delta {{
            display: inline-block;
            width: fit-content;
            max-inline-size: 100%;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.14rem 0.52rem;
            border-radius: 999px;
            line-height: 1.35;
            overflow-wrap: break-word;
          }}
          .kpi-delta.pos {{ background: {PALETA["ok_soft"]}; color: #065F46; }}
          .kpi-delta.neg {{ background: {PALETA["danger_soft"]}; color: #991B1B; }}
          .kpi-delta.neu {{ background: {PALETA["sidebar"]}; color: {PALETA["muted"]}; }}
          .kpi-delta.info {{ background: {PALETA["primary_soft"]}; color: {PALETA["primary"]}; }}
          .kpi-delta.violet {{ background: {PALETA["m3_soft"]}; color: #5B21B6; }}
          .kpi-note {{
            font-size: 0.76rem;
            color: {PALETA["muted"]};
            line-height: 1.4;
            margin-block-start: auto;
            overflow-wrap: break-word;
          }}
          /* Módulo 2: medidor umbral y franja técnica */
          .gauge-box {{
            background: {PALETA["bg"]};
            border: 1px solid {PALETA["border_soft"]};
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            margin-block-end: 0.8rem;
          }}
          .gauge-head {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            font-size: 0.82rem;
            font-weight: 600;
            color: {PALETA["ink"]};
            margin-block-end: 0.45rem;
            flex-wrap: wrap;
          }}
          .gauge-track {{
            position: relative;
            block-size: 0.82rem;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: visible;
          }}
          .gauge-fill {{
            block-size: 100%;
            border-radius: 999px;
          }}
          .gauge-threshold {{
            position: absolute;
            inset-block: -0.25rem;
            inline-size: 2px;
            background: {PALETA["ink"]};
          }}
          .gauge-scale {{
            display: flex;
            justify-content: space-between;
            font-size: 0.72rem;
            color: {PALETA["muted"]};
            margin-block-start: 0.3rem;
          }}
          .meta-strip {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.55rem;
            background: {PALETA["bg"]};
            border: 1px solid {PALETA["border_soft"]};
            border-radius: 8px;
            padding: 0.6rem 0.75rem;
            margin-block: 0.65rem 0.45rem;
          }}
          .meta-strip .m-lbl {{
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {PALETA["muted"]};
          }}
          .meta-strip .m-val {{
            font-size: 0.82rem;
            font-weight: 600;
            color: {PALETA["ink"]};
            overflow-wrap: break-word;
          }}
          /* Módulo 3: perfil sin recortes */
          .profile-summary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 0.6rem;
            margin-block-end: 0.75rem;
          }}
          .profile-item {{
            background: {PALETA["bg"]};
            border: 1px solid {PALETA["border_soft"]};
            border-radius: 8px;
            padding: 0.6rem 0.75rem;
            min-inline-size: 0;
          }}
          .profile-item .p-lbl {{
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {PALETA["muted"]};
            margin-block-end: 0.18rem;
          }}
          .profile-item .p-val {{
            font-size: 0.92rem;
            font-weight: 600;
            color: {PALETA["ink"]};
            line-height: 1.35;
            overflow-wrap: break-word;
          }}
          .pill-chip {{
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.14rem 0.5rem;
            border-radius: 999px;
            background: {PALETA["m3_soft"]};
            color: #5B21B6;
            border: 1px solid #DDD6FE;
            margin: 0.1rem 0.22rem 0.1rem 0;
          }}
          div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: {PALETA["surface"]};
            border-color: {PALETA["border"]} !important;
            border-radius: 10px !important;
          }}
          div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] {{
            height: 100%;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _estilo_chart(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    return (
        chart.configure_view(stroke=None, fill=PALETA["surface"])
        .configure(background=PALETA["surface"])
        .configure_axis(
            gridColor="#E2E8F0",
            gridDash=[3, 3],
            domainColor=PALETA["border"],
            tickColor=PALETA["border"],
            labelColor=PALETA["muted"],
            titleColor=PALETA["ink"],
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor=PALETA["ink"],
            titleColor=PALETA["ink"],
            orient="top",
            symbolType="stroke",
        )
    )


def _render_kpi_grid(tarjetas: list[dict]) -> None:
    partes = ['<div class="kpi-grid">']
    for t in tarjetas:
        accent = f" {t['accent']}" if t.get("accent") else ""
        val_cls = " compact" if t.get("compact") else ""
        delta_html = ""
        if t.get("delta"):
            d_cls = t.get("delta_cls", "neu")
            delta_html = f'<span class="kpi-delta {d_cls}">{html.escape(str(t["delta"]))}</span>'
        valor_html = t["value_html"] if "value_html" in t else html.escape(str(t["value"]))
        note_html = f'<div class="kpi-note">{html.escape(str(t["note"]))}</div>' if t.get("note") else ""
        partes.append(
            f'<div class="kpi-card{accent}">'
            f'<div class="kpi-label">{html.escape(str(t["label"]))}</div>'
            f'<div class="kpi-value{val_cls}">{valor_html}</div>'
            f"{delta_html}{note_html}"
            f"</div>"
        )
    partes.append("</div>")
    st.markdown("".join(partes), unsafe_allow_html=True)


def _render_dash_header(badge_cls: str, badge_txt: str, titulo: str, subtitulo: str) -> None:
    st.markdown(
        f"""
        <div class="dash-header">
          <span class="eyebrow {badge_cls}">{html.escape(badge_txt)}</span>
          <h1>{html.escape(titulo)}</h1>
          <p>{html.escape(subtitulo)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- Caché e inferencia offline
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
def _curva_umbrales_m2() -> pd.DataFrame:
    ruta_csv = RAIZ / "modulo_2_imagenes" / "artifacts" / "alerta_umbrales.csv"
    df = pd.read_csv(ruta_csv)
    return df[df["modelo"] == "mobilenet_v2 (mejor semilla)"].sort_values("umbral").reset_index(drop=True)


def _metricas_umbral_m2(umbral: float) -> dict[str, float]:
    df = _curva_umbrales_m2()
    xs = df["umbral"].to_numpy(dtype=float)
    u = float(np.clip(umbral, xs.min(), xs.max()))
    return {
        "fa_1000": float(np.interp(u, xs, df["falsas_alarmas_por_1000"].to_numpy(dtype=float))),
        "do_1000": float(np.interp(u, xs, df["distracciones_omitidas_por_1000"].to_numpy(dtype=float))),
        "precision": float(np.interp(u, xs, df["precision_alerta"].to_numpy(dtype=float))),
        "sensibilidad": float(np.interp(u, xs, df["sensibilidad_alerta"].to_numpy(dtype=float))),
        "f1": float(np.interp(u, xs, df["f1_alerta"].to_numpy(dtype=float))),
    }


@st.cache_data(show_spinner=False)
def _datos_m3_lectura() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = RAIZ / "modulo_3_recomendacion" / "data" / "kaggle"
    dest = pd.read_csv(d / "Expanded_Destinations.csv")
    users = pd.read_csv(d / "Final_Updated_Expanded_Users.csv")
    users["etiqueta"] = users.apply(
        lambda r: f"Usuario #{int(r['UserID']):03d} · {r['Name']} ({r['Preferences']})",
        axis=1,
    )
    hist = pd.read_csv(d / "Final_Updated_Expanded_UserHistory.csv", parse_dates=["VisitDate"])
    rev = pd.read_csv(d / "Final_Updated_Expanded_Reviews.csv")
    return dest, users, hist, rev


@st.cache_data(show_spinner=False, max_entries=128)
def _perfil_e_historial_m3(user_id: int) -> tuple[dict, list[dict]]:
    dest, users, hist, rev = _datos_m3_lectura()
    fila = users[users["UserID"] == int(user_id)].iloc[0]
    perfil = fila[["Name", "Preferences", "Gender", "NumberOfAdults", "NumberOfChildren"]].to_dict()
    h = hist[hist["UserID"] == int(user_id)].merge(dest, on="DestinationID")
    r = rev[rev["UserID"] == int(user_id)].merge(dest, on="DestinationID")
    historial = [
        {
            "destino": f"{x.Name} (ID {x.DestinationID})",
            "tipo": x.Type,
            "fecha": str(x.VisitDate.date()),
            "calificacion": int(x.ExperienceRating),
            "fuente": "visita",
        }
        for x in h.itertuples()
    ] + [
        {
            "destino": f"{x.Name} (ID {x.DestinationID})",
            "tipo": x.Type,
            "fecha": None,
            "calificacion": int(x.Rating),
            "fuente": "reseña",
        }
        for x in r.itertuples()
    ]
    return perfil, historial


@st.cache_data(show_spinner=False, max_entries=64)
def _inferir_recomendaciones(user_id: int | None, preferencias: tuple[str, ...], k: int) -> dict:
    from modulo_3_recomendacion.src.predict import recommend_destinations

    return recommend_destinations(user_id=user_id, preferencias=list(preferencias), k=k)


# --------------------------------------------------------------------------- Barra lateral (Rumbo)
def _render_sidebar() -> str:
    if "modulo_activo" not in st.session_state:
        st.session_state["modulo_activo"] = "m1"

    with st.sidebar:
        if LOGO_HORIZONTAL.exists():
            st.image(str(LOGO_HORIZONTAL), width="stretch")

        st.markdown('<p class="sb-kicker">Módulos</p>', unsafe_allow_html=True)
        modulos = [
            ("m1", "1 · Demanda y Flota"),
            ("m2", "2 · Seguridad Vial"),
            ("m3", "3 · Recomendación de Destinos"),
        ]
        activo = st.session_state["modulo_activo"]
        for cod, nombre in modulos:
            etq = f"**{nombre}**" if activo == cod else nombre
            if st.button(etq, key=f"nav_{cod}", type="tertiary", width="stretch"):
                if st.session_state["modulo_activo"] != cod:
                    st.session_state["modulo_activo"] = cod
                    st.rerun()

        st.markdown('<hr class="sb-sep">', unsafe_allow_html=True)
        st.markdown('<p class="sb-kicker">Entregables</p>', unsafe_allow_html=True)

        items_links = [
            ("Reporte técnico (blog)", ENLACES["reporte_tecnico"]),
            ("Repositorio Git", ENLACES["repositorio_git"]),
            ("Video promocional", ENLACES["video_promocional"]),
            *ENLACES["videos_individuales"],
        ]
        links_html = ['<div class="sb-links">']
        for etiqueta, url in items_links:
            if url and url.strip():
                links_html.append(
                    f'<a class="sb-link" href="{html.escape(url.strip())}" target="_blank" '
                    f'rel="noopener noreferrer"><span>{html.escape(etiqueta)}</span><span>↗</span></a>'
                )
            else:
                links_html.append(
                    f'<span class="sb-link disabled"><span>{html.escape(etiqueta)}</span><span>pendiente</span></span>'
                )
        links_html.append("</div>")
        st.markdown("".join(links_html), unsafe_allow_html=True)

    return st.session_state["modulo_activo"]


# --------------------------------------------------------------------------- Módulo 1: Demanda y Flota
def _render_mod_m1() -> None:
    from modulo_1_demanda.src.predict import rutas_disponibles

    _render_dash_header(
        "m1",
        "Módulo 1 · Series de tiempo y operación",
        "Pronóstico de demanda a 30 días y dimensionamiento de flota",
        "Simula el impacto de la ocupación objetivo y el cuantil de cobertura sobre despachos, vehículos y nómina.",
    )

    rutas = rutas_disponibles()
    with st.container(border=True):
        st.markdown('<p class="section-kicker">Configuración operativa</p>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns([1.35, 1.15, 1.0, 1.0], gap="medium")
        with c1:
            ruta = st.selectbox(
                "Ruta (origen → destino)",
                options=rutas,
                format_func=lambda r: NOMBRES_RUTAS.get(r, r),
            )
            st.markdown('<p class="ctrl-hint">Corredor intermunicipal y sentido analizado.</p>', unsafe_allow_html=True)
        with c2:
            escenario = st.selectbox(
                "Horizonte a visualizar",
                options=["futuro", "semana_santa_2025"],
                format_func=lambda x: (
                    "Próximos 30 días (último origen)"
                    if x == "futuro"
                    else "Histórico: Semana Santa 2025 (con real)"
                ),
            )
            st.markdown('<p class="ctrl-hint">Ventana fija de 30 días (futura o con demanda real observada).</p>',
                        unsafe_allow_html=True)
        with c3:
            ocupacion = st.slider(
                "Ocupación objetivo",
                min_value=0.50,
                max_value=1.00,
                value=0.80,
                step=0.05,
                format="%.2f",
            )
            st.markdown('<p class="ctrl-hint">Fracción objetivo de sillas por despacho (base: 0.80; menor exige más buses).</p>',
                        unsafe_allow_html=True)
        with c4:
            cuantil = st.slider(
                "Cuantil de dimensionamiento",
                min_value=0.50,
                max_value=0.90,
                value=0.90,
                step=0.05,
                format="%.2f",
            )
            st.markdown('<p class="ctrl-hint">0.50 usa la media puntual; 0.90 protege picos con el percentil P90.</p>',
                        unsafe_allow_html=True)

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

    def _delta_badge(diff: int, sufijo: str = " vs. base (0.80 / P90)") -> tuple[str, str]:
        if diff == 0:
            return "Igual a política base (0.80 / P90)", "neu"
        return f"{diff:+,d}".replace(",", " ") + sufijo, ("neg" if diff > 0 else "pos")

    d_dem_txt, d_dem_cls = (
        ("Política base (0.80 / P90)", "neu")
        if dem_total == dem_total_base
        else (f"{dem_total - dem_total_base:+,d}".replace(",", " ") + " pax vs. base", "info")
    )
    d_veh_txt, d_veh_cls = _delta_badge(veh_max - veh_max_base, " veh. vs. base")
    d_con_txt, d_con_cls = _delta_badge(cond_dia_max - cond_dia_max_base, " cond. vs. base")
    d_pla_txt, d_pla_cls = _delta_badge(planta - planta_base, " en nómina vs. base")

    _render_kpi_grid(
        [
            {
                "label": "Demanda total en 30 días (dim.)",
                "value": f"{dem_total:,}".replace(",", " "),
                "delta": d_dem_txt,
                "delta_cls": d_dem_cls,
                "note": f"Suma proyectada usada para despachos (q={cuantil:.2f}).",
                "accent": "accent-blue",
            },
            {
                "label": "Pico diario de vehículos",
                "value": f"{veh_max} vehículos",
                "delta": d_veh_txt,
                "delta_cls": d_veh_cls,
                "note": f"Máximo diario requerido en el corredor {corredor_lbl}.",
                "accent": "accent-blue",
            },
            {
                "label": "Pico de conductores en turno",
                "value": f"{cond_dia_max} conductores",
                "delta": d_con_txt,
                "delta_cls": d_con_cls,
                "note": "Operación del día pico bajo tope legal de 10 h/día (Decreto 1393/1970).",
                "accent": "accent-blue",
            },
            {
                "label": "Planta total de conductores",
                "value": f"{planta} en nómina",
                "delta": d_pla_txt,
                "delta_cls": d_pla_cls,
                "note": "Incluye 42 h/sem (Ley 2101/2021), descanso CST art. 172 y 5 % ausentismo.",
                "accent": "accent-blue",
            },
        ]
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

    with st.container(border=True):
        c_tit_g, c_win_g = st.columns([1.8, 1.0], gap="medium")
        with c_tit_g:
            st.markdown(f"#### Serie unificada: demanda, vehículos y conductores · {NOMBRES_RUTAS.get(ruta, ruta)}")
        with c_win_g:
            d_ini, d_fin = st.slider(
                "Días visibles dentro del horizonte (1–30)",
                min_value=1,
                max_value=len(df),
                value=(1, len(df)),
                step=1,
            )
            st.markdown(
                '<p class="ctrl-hint">Acota los días dentro de los 30 disponibles sin perder la serie.</p>',
                unsafe_allow_html=True,
            )

        df_vis = df.iloc[d_ini - 1 : d_fin].copy()
        fecha_min = df_vis["fecha"].min()
        fecha_max = df_vis["fecha"].max()
        x_scale = alt.Scale(domain=[fecha_min, fecha_max], nice=False)

        series_dem = ["media", "dimensionamiento"]
        nombres_dem = {
            "media": "Pronóstico puntual (media)",
            "dimensionamiento": f"Demanda usada (q={cuantil:.2f})",
            "real": "Demanda real observada",
        }
        dom_all = [nombres_dem["media"], nombres_dem["dimensionamiento"]]
        ran_all = [PALETA["primary"], PALETA["teal"]]
        dash_all = [[1, 0], [6, 3]]

        if df_vis["real"].notna().any():
            series_dem.append("real")
            dom_all.append(nombres_dem["real"])
            ran_all.append(PALETA["ink"])
            dash_all.append([1, 0])

        lbl_veh = "Vehículos requeridos / día (eje der.)"
        lbl_cond = "Conductores en servicio / día (eje der.)"
        dom_all.extend([lbl_veh, lbl_cond])
        ran_all.extend([PALETA["orange"], PALETA["danger"]])
        dash_all.extend([[1, 0], [4, 3]])

        df_dem_long = df_vis.melt(id_vars=["fecha"], value_vars=series_dem, var_name="serie", value_name="pasajeros").dropna(
            subset=["pasajeros"]
        )
        df_dem_long["serie_lbl"] = df_dem_long["serie"].map(nombres_dem)

        df_rec_long = df_vis.melt(
            id_vars=["fecha"],
            value_vars=["vehiculos", "conductores"],
            var_name="recurso",
            value_name="unidades",
        )
        df_rec_long["serie_lbl"] = df_rec_long["recurso"].map({"vehiculos": lbl_veh, "conductores": lbl_cond})

        color_enc = alt.Color(
            "serie_lbl:N",
            title=None,
            scale=alt.Scale(domain=dom_all, range=ran_all),
            legend=alt.Legend(orient="top", columns=3, labelLimit=260),
        )
        dash_enc = alt.StrokeDash(
            "serie_lbl:N",
            scale=alt.Scale(domain=dom_all, range=dash_all),
            legend=None,
        )

        banda = (
            alt.Chart(df_vis)
            .mark_area(color=PALETA["teal"], opacity=0.14)
            .encode(
                x=alt.X("fecha:T", title="Fecha", scale=x_scale, axis=alt.Axis(format="%d %b")),
                y=alt.Y("media:Q", title="Pasajeros / día (eje izq.)"),
                y2="p90:Q",
            )
        )
        lineas_dem = (
            alt.Chart(df_dem_long)
            .mark_line(strokeWidth=2.3)
            .encode(
                x=alt.X("fecha:T", scale=x_scale),
                y=alt.Y("pasajeros:Q", title="Pasajeros / día (eje izq.)"),
                color=color_enc,
                strokeDash=dash_enc,
            )
        )
        lineas_rec = (
            alt.Chart(df_rec_long)
            .mark_line(interpolate="step-after", strokeWidth=2.2)
            .encode(
                x=alt.X("fecha:T", scale=x_scale),
                y=alt.Y(
                    "unidades:Q",
                    axis=alt.Axis(title="Vehículos / conductores por día (eje der.)", orient="right", grid=False),
                ),
                color=color_enc,
                strokeDash=dash_enc,
            )
        )

        hover_m1 = alt.selection_point(name="hover_m1", fields=["fecha"], nearest=True, on="pointerover", empty=False)
        tips_m1 = [
            alt.Tooltip("fecha:T", title="Fecha", format="%Y-%m-%d"),
            alt.Tooltip("media:Q", title="Media puntual (pax)", format=",.0f"),
            alt.Tooltip("p90:Q", title="Cuantil P90 (pax)", format=",.0f"),
            alt.Tooltip("dimensionamiento:Q", title=f"Demanda dim. q={cuantil:.2f}", format=",.0f"),
        ]
        if df_vis["real"].notna().any():
            tips_m1.append(alt.Tooltip("real:Q", title="Demanda real (pax)", format=",.0f"))
        tips_m1.extend(
            [
                alt.Tooltip("despachos:Q", title="Despachos sentido", format=",.0f"),
                alt.Tooltip("vehiculos:Q", title="Vehículos requeridos", format=",.0f"),
                alt.Tooltip("conductores:Q", title="Conductores en servicio", format=",.0f"),
            ]
        )
        regla_m1 = (
            alt.Chart(df_vis)
            .mark_rule(color=PALETA["muted"], strokeDash=[3, 3])
            .encode(
                x=alt.X("fecha:T", scale=x_scale),
                opacity=alt.condition(hover_m1, alt.value(0.8), alt.value(0.0)),
                tooltip=tips_m1,
            )
            .add_params(hover_m1)
        )

        capa_izq = banda + lineas_dem + regla_m1
        chart_m1 = _estilo_chart(
            alt.layer(capa_izq, lineas_rec)
            .resolve_scale(y="independent")
            .properties(height=420, width="container")
        )
        st.altair_chart(chart_m1, width="stretch")

        nota_regreso = (
            f"Incluye el sentido de regreso {NOMBRES_RUTAS.get(res['ruta_regreso'], res['ruta_regreso'])} en el cálculo de vueltas y flota."
            if tiene_regreso
            else "La serie de regreso (Rionegro → Medellín) no existe en SuperTransporte; la flota asume regreso simétrico."
        )
        st.caption(
            f"**Banda sombreada:** intervalo entre media puntual y cuantil P90 · **Modelo:** `{res['modelo'].upper()}` global · "
            f"**Capacidad efectiva media:** `{res['capacidad_media']:.1f}` sillas/despacho · {nota_regreso}"
        )

    with st.container(border=True):
        df_tabla = df.copy()
        df_tabla["fecha"] = df_tabla["fecha"].dt.strftime("%Y-%m-%d")
        c_tit, c_dl = st.columns([3.0, 1.0])
        with c_tit:
            st.markdown("#### Detalle diario de pronóstico, despachos y flota (30 días)")
        with c_dl:
            st.download_button(
                "Descargar tabla (CSV)",
                data=df_tabla.to_csv(index=False).encode("utf-8"),
                file_name=f"pronostico_flota_{ruta}.csv",
                mime="text/csv",
                width="stretch",
            )
        st.dataframe(df_tabla, width="stretch", hide_index=True, height=340)


# --------------------------------------------------------------------------- Módulo 2: Seguridad Vial
def _render_mod_m2() -> None:
    _render_dash_header(
        "m2",
        "Módulo 2 · Visión por computador",
        "Detección de conducción distractiva e interpretabilidad Grad-CAM",
        "Evalúa la decisión del clasificador, el impacto operativo del umbral de alerta y las zonas de atención visual.",
    )

    with st.container(border=True):
        st.markdown('<p class="section-kicker">Configuración de inspección y política de alerta</p>',
                    unsafe_allow_html=True)
        c_src, c_img, c_thr = st.columns([1.05, 1.45, 1.2], gap="medium")
        with c_src:
            modo_img = st.radio(
                "Fuente de imagen",
                options=["ejemplo", "subir"],
                format_func=lambda x: "Prueba offline" if x == "ejemplo" else "Subir archivo",
                horizontal=True,
            )
            st.markdown('<p class="ctrl-hint">Inferencia local en CPU con MobileNetV2 fine-tuned (sin salir de la máquina).</p>',
                        unsafe_allow_html=True)

        image_bytes: bytes | None = None
        etiqueta_real: str | None = None
        nombre_archivo = ""

        with c_img:
            if modo_img == "subir":
                archivo = st.file_uploader("Carga una fotografía del conductor", type=["jpg", "jpeg", "png"])
                st.markdown('<p class="ctrl-hint">El fotograma se normaliza a 128×128 RGB para clasificación y Grad-CAM.</p>',
                            unsafe_allow_html=True)
                if archivo is not None:
                    image_bytes = archivo.getvalue()
                    nombre_archivo = archivo.name
            else:
                ejemplo = st.selectbox("Selecciona una imagen del conjunto de prueba", options=list(EJEMPLOS_M2.keys()))
                st.markdown('<p class="ctrl-hint">Incluye aciertos, errores reales y 2 casos límite sensibles al umbral.</p>',
                            unsafe_allow_html=True)
                img_id, clase_real = EJEMPLOS_M2[ejemplo]
                image_bytes = _leer_imagen_ejemplo_m2(img_id)
                etiqueta_real = clase_real
                nombre_archivo = img_id

        with c_thr:
            umbral = st.slider(
                "Umbral de alerta (P de distracción)",
                min_value=0.10,
                max_value=0.90,
                value=0.40,
                step=0.05,
                format="%.2f",
            )
            st.markdown(
                '<p class="ctrl-hint">0.40 equilibra falsas alarmas y omisiones (recomendado); 0.20 prioriza seguridad vial.</p>',
                unsafe_allow_html=True,
            )

    if not image_bytes:
        st.info("Sube una imagen JPG o PNG para calcular la clasificación, la alerta y el mapa Grad-CAM.")
        return

    img_hash = hashlib.sha256(image_bytes).hexdigest()
    with st.spinner("Ejecutando MobileNetV2 y calculando mapa Grad-CAM..."):
        res = _inferir_conductor(image_bytes, img_hash, round(umbral, 2))

    alerta = res["alerta"]
    p_alerta = float(res["probabilidad_alerta"])
    clase_es = res["clase_es"]
    clase_pred = res["clase"]
    conc = float(res["concentracion_central"])
    m_umbral = _metricas_umbral_m2(umbral)

    margen_pts = (p_alerta - umbral) * 100.0
    estado_txt = "⚠ CON ALERTA" if alerta else "✓ SIN ALERTA"
    accion_txt = (
        "Disparar aviso en cabina y registrar evento de telemetría."
        if alerta
        else "Mantener monitoreo pasivo sin aviso al conductor."
    )
    if etiqueta_real is not None:
        acierto = clase_pred == etiqueta_real
        real_badge = f"{'✓ Acierto' if acierto else '✕ Error'} · Real: {etiqueta_real}"
    else:
        real_badge = "Imagen cargada por el usuario"

    _render_kpi_grid(
        [
            {
                "label": "Decisión en cabina",
                "value": estado_txt,
                "delta": f"{clase_es} ({res['probabilidades_es'][clase_es] * 100:.1f} %)",
                "delta_cls": "neg" if alerta else "pos",
                "note": accion_txt,
                "accent": "accent-danger" if alerta else "accent-ok",
            },
            {
                "label": "Probabilidad de alerta vs. umbral",
                "value": f"{p_alerta * 100:.1f} %",
                "delta": f"{margen_pts:+.1f} pts frente a u = {umbral * 100:.0f} %",
                "delta_cls": "neg" if alerta else "pos",
                "note": "Suma de escribir + hablar + otros comportamientos riesgosos.",
                "accent": "accent-danger" if alerta else "accent-ok",
            },
            {
                "label": f"Impacto en flota al umbral {umbral:.2f}",
                "value": f"{m_umbral['fa_1000']:.1f} FA · {m_umbral['do_1000']:.1f} DO",
                "delta": f"Sensibilidad {m_umbral['sensibilidad'] * 100:.1f} % · Precisión {m_umbral['precision'] * 100:.1f} %",
                "delta_cls": "info",
                "note": "Falsas alarmas (FA) y distracciones omitidas (DO) cada 1 000 cuadros en prueba.",
                "accent": "accent-blue",
            },
            {
                "label": "Atención Grad-CAM (zona central)",
                "value": f"{conc * 100:.1f} %",
                "delta": real_badge,
                "delta_cls": "neu" if etiqueta_real is None else ("pos" if clase_pred == etiqueta_real else "neg"),
                "note": "Fracción de saliencia dentro del recuadro central 70 % × 70 % (mapa 4×4).",
                "accent": "accent-blue",
            },
        ]
    )

    col_vis, col_prob = st.columns([1.0, 1.0], gap="medium")
    with col_vis:
        with st.container(border=True):
            st.markdown("#### Evidencia visual e interpretabilidad Grad-CAM")
            with Image.open(io.BytesIO(image_bytes)) as im_raw:
                im_vis = ImageOps.exif_transpose(im_raw).convert("RGB")
                orig_w, orig_h = im_vis.size
            c_o, c_g = st.columns(2, gap="small")
            with c_o:
                st.image(im_vis, caption="Fotografía analizada", width="stretch")
            with c_g:
                st.image(res["gradcam_png_bytes"], caption=f"Grad-CAM · centro {conc * 100:.1f} %", width="stretch")

            st.markdown(
                f"""
                <div class="meta-strip">
                  <div><div class="m-lbl">Archivo</div><div class="m-val">{html.escape(nombre_archivo)}</div></div>
                  <div><div class="m-lbl">Entrada modelo</div><div class="m-val">{orig_w}×{orig_h} → 128×128 RGB</div></div>
                  <div><div class="m-lbl">Mapa Grad-CAM</div><div class="m-val">{html.escape(str(res['modelo']))} · 4×4</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                "Las zonas en rojo/amarillo muestran las regiones de mayor peso para la predicción "
                "(manos, rostro, volante y teléfono frente a bordes o ventanas)."
            )

    with col_prob:
        with st.container(border=True):
            st.markdown("#### Decisión de alerta y probabilidades por clase")
            fill_pct = min(max(p_alerta * 100.0, 0.0), 100.0)
            thr_pct = min(max(umbral * 100.0, 0.0), 100.0)
            fill_color = PALETA["danger"] if alerta else PALETA["ok"]
            st.markdown(
                f"""
                <div class="gauge-box">
                  <div class="gauge-head">
                    <span>Riesgo agregado P(alerta): <strong>{fill_pct:.1f} %</strong></span>
                    <span>Umbral u = <strong>{thr_pct:.0f} %</strong> ({'superado' if alerta else 'no superado'})</span>
                  </div>
                  <div class="gauge-track">
                    <div class="gauge-fill" style="width:{fill_pct:.2f}%; background:{fill_color};"></div>
                    <div class="gauge-threshold" style="left:{thr_pct:.2f}%;" title="Umbral u"></div>
                  </div>
                  <div class="gauge-scale">
                    <span>0 % (Sin alerta)</span>
                    <span>Umbral u = {thr_pct:.0f} %</span>
                    <span>100 % (Alerta segura)</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            filas_p = []
            for nombre_es, prob in res["probabilidades_es"].items():
                grupo = "Sin alerta" if nombre_es in CLASES_SIN_ALERTA_ES else "Con alerta"
                filas_p.append(
                    {
                        "clase": nombre_es,
                        "probabilidad": prob * 100.0,
                        "etiqueta": f"{prob * 100.0:.1f} %",
                        "grupo": grupo,
                    }
                )
            df_prob = pd.DataFrame(filas_p).sort_values("probabilidad", ascending=False)

            barras = (
                alt.Chart(df_prob)
                .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, height=26)
                .encode(
                    y=alt.Y("clase:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
                    x=alt.X("probabilidad:Q", title="Probabilidad (%)", scale=alt.Scale(domain=[0, 118])),
                    color=alt.Color(
                        "grupo:N",
                        title="Política de alertas",
                        scale=alt.Scale(domain=["Sin alerta", "Con alerta"], range=[PALETA["ok"], PALETA["danger"]]),
                    ),
                    tooltip=[
                        alt.Tooltip("clase:N", title="Clase"),
                        alt.Tooltip("grupo:N", title="Agrupación"),
                        alt.Tooltip("probabilidad:Q", title="Probabilidad (%)", format=".2f"),
                    ],
                )
                .properties(height=265, width="container")
            )
            etiquetas = (
                alt.Chart(df_prob)
                .mark_text(align="left", dx=7, color=PALETA["ink"], fontSize=12, fontWeight="bold")
                .encode(
                    y=alt.Y("clase:N", sort="-x"),
                    x=alt.X("probabilidad:Q"),
                    text="etiqueta:N",
                )
            )
            st.altair_chart(_estilo_chart(barras + etiquetas), width="stretch")
            st.caption(
                "**Política:** *Sin alerta* = Conducción segura + Giro · "
                "*Con alerta* = Escribir en teléfono + Hablar por teléfono + Otros riesgosos."
            )


# --------------------------------------------------------------------------- Módulo 3: Recomendación
def _traducir_preferencias(prefs_raw: str) -> list[str]:
    if not prefs_raw or prefs_raw == "(sin preferencias)":
        return []
    partes = [p.strip() for p in str(prefs_raw).split(",") if p.strip()]
    return [PREFERENCIAS_ES.get(p, p) for p in partes]


def _render_mod_m3() -> None:
    from modulo_3_recomendacion.src.predict import PREFERENCIAS

    _render_dash_header(
        "m3",
        "Módulo 3 · Sistema de recomendación",
        "Recomendación personalizada de destinos turísticos (India)",
        "Consulta el perfil e historial del cliente al instante y valida con Dos Torres para obtener el ranking Top-K.",
    )

    _, df_users, _, _ = _datos_m3_lectura()
    user_id: int | None = None
    prefs_elegidas: list[str] = []

    col_cfg, col_hist = st.columns([1.05, 1.0], gap="medium")

    with col_cfg:
        with st.container(border=True):
            st.markdown('<p class="section-kicker">1 · Configuración del perfil</p>', unsafe_allow_html=True)
            modo = st.radio(
                "Tipo de usuario",
                options=["existente", "nuevo"],
                format_func=lambda x: (
                    "Usuario existente (con historial)"
                    if x == "existente"
                    else "Perfil nuevo (sin historial / cold-start)"
                ),
                horizontal=True,
            )
            st.markdown(
                '<p class="ctrl-hint">Existente usa Dos Torres (ID + contenido); perfil nuevo usa la torre de solo contenido.</p>',
                unsafe_allow_html=True,
            )

            if modo == "existente":
                etiquetas = df_users["etiqueta"].tolist()
                ids = df_users["UserID"].tolist()
                idx_default = ids.index(2) if 2 in ids else 0
                sel_idx = st.selectbox(
                    "Selecciona un cliente del catálogo (999 usuarios)",
                    options=range(len(ids)),
                    index=idx_default,
                    format_func=lambda i: etiquetas[i],
                )
                st.markdown(
                    '<p class="ctrl-hint">Su perfil e historial se cargan de inmediato al lado derecho.</p>',
                    unsafe_allow_html=True,
                )
                user_id = int(ids[sel_idx])
            else:
                st.markdown("**Selecciona tus preferencias de viaje**")
                c_cb1, c_cb2 = st.columns(2, gap="small")
                for idx_p, pref in enumerate(PREFERENCIAS):
                    destino_col = c_cb1 if idx_p < 3 else c_cb2
                    with destino_col:
                        marcado = st.checkbox(
                            PREFERENCIAS_ES.get(pref, pref),
                            value=(pref in ("Beaches", "Historical")),
                            key=f"m3_pref_{pref}",
                        )
                        st.markdown(
                            f'<p class="ctrl-hint">{html.escape(PREFERENCIAS_DESC.get(pref, ""))}</p>',
                            unsafe_allow_html=True,
                        )
                        if marcado:
                            prefs_elegidas.append(pref)

            k = st.slider("Cantidad de destinos recomendados (K)", min_value=1, max_value=20, value=5, step=1)
            st.markdown(
                '<p class="ctrl-hint">Número de destinos ordenados por puntaje en la tabla Top-K.</p>',
                unsafe_allow_html=True,
            )
            buscar_clic = st.button(
                "Buscar destinos recomendados",
                type="primary",
                width="stretch",
                key="m3_btn_buscar",
            )

    with col_hist:
        with st.container(border=True):
            st.markdown('<p class="section-kicker">2 · Perfil e historial del cliente</p>', unsafe_allow_html=True)
            if user_id is not None:
                perfil, historial = _perfil_e_historial_m3(user_id)
                prefs_lista = _traducir_preferencias(str(perfil.get("Preferences", "")))
                chips_html = (
                    "".join(f'<span class="pill-chip">{html.escape(p)}</span>' for p in prefs_lista)
                    if prefs_lista
                    else '<span class="ctrl-hint">Sin preferencias declaradas</span>'
                )
                nombre = str(perfil.get("Name", "—"))
                genero = str(perfil.get("Gender", "—"))
                n_ad = int(perfil.get("NumberOfAdults", 0))
                n_ni = int(perfil.get("NumberOfChildren", 0))

                st.markdown(
                    f"""
                    <div class="profile-summary">
                      <div class="profile-item">
                        <div class="p-lbl">Cliente</div>
                        <div class="p-val">{html.escape(nombre)} (#{user_id:03d}) · {html.escape(genero)}</div>
                      </div>
                      <div class="profile-item">
                        <div class="p-lbl">Grupo de viaje</div>
                        <div class="p-val">{n_ad} adultos · {n_ni} niños ({n_ad + n_ni} en total)</div>
                      </div>
                      <div class="profile-item">
                        <div class="p-lbl">Preferencias declaradas</div>
                        <div class="p-val">{chips_html}</div>
                      </div>
                      <div class="profile-item">
                        <div class="p-lbl">Interacciones y modelo</div>
                        <div class="p-val">{len(historial)} previas · DosTorres (ID + contenido)</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if historial:
                    df_h = pd.DataFrame(historial).rename(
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
                    st.dataframe(df_h, width="stretch", hide_index=True, height=220)
                else:
                    st.info("Este cliente no registra visitas ni reseñas previas (cold-start puro).")
            else:
                prefs_es = [PREFERENCIAS_ES.get(p, p) for p in prefs_elegidas]
                chips_html = (
                    "".join(f'<span class="pill-chip">{html.escape(p)}</span>' for p in prefs_es)
                    if prefs_es
                    else '<span class="ctrl-hint">Sin preferencias seleccionadas</span>'
                )
                st.markdown(
                    f"""
                    <div class="profile-summary">
                      <div class="profile-item">
                        <div class="p-lbl">Tipo de perfil</div>
                        <div class="p-val">Perfil nuevo (cold-start · 0 interacciones)</div>
                      </div>
                      <div class="profile-item">
                        <div class="p-lbl">Modelo a validar</div>
                        <div class="p-val">DosTorres · solo contenido</div>
                      </div>
                      <div class="profile-item" style="grid-column: 1 / -1;">
                        <div class="p-lbl">Preferencias seleccionadas ({len(prefs_es)}/{len(PREFERENCIAS)})</div>
                        <div class="p-val">{chips_html}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.info("Perfil nuevo sin historial previo. Pulsa «Buscar destinos recomendados» para evaluar la torre de contenido.")

    firma_actual = (modo, user_id, tuple(prefs_elegidas), int(k))
    if buscar_clic:
        with st.spinner("Validando perfil y calculando ranking Top-K con Dos Torres..."):
            res = _inferir_recomendaciones(user_id, tuple(prefs_elegidas), int(k))
        st.session_state["m3_resultado"] = res
        st.session_state["m3_firma"] = firma_actual

    with st.container(border=True):
        st.markdown('<p class="section-kicker">3 · Resultados de recomendación</p>', unsafe_allow_html=True)
        if "m3_resultado" not in st.session_state:
            st.info(
                "Configura el perfil o selecciona un cliente arriba y pulsa **Buscar destinos recomendados** "
                "para validar el modelo y mostrar el ranking Top-K a ancho completo."
            )
            return

        if st.session_state.get("m3_firma") != firma_actual:
            st.warning(
                "Modificaste la configuración del perfil o K. Pulsa **Buscar destinos recomendados** "
                "para actualizar estos resultados."
            )

        res = st.session_state["m3_resultado"]
        firma_res = st.session_state["m3_firma"]
        k_res = int(firma_res[3])
        estrategia_res = "DosTorres (ID + contenido)" if firma_res[1] is not None else "DosTorres (solo contenido)"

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

        st.markdown(f"#### Top-{k_res} destinos recomendados · Validado con `{estrategia_res}`")
        st.dataframe(df_vista, width="stretch", hide_index=True)
        st.caption(
            f"**Nota metodológica del conjunto de datos:** {res['advertencia']} "
            "El catálogo contiene 1 000 IDs que corresponden a 5 lugares reales repetidos 200 veces cada uno."
        )


# --------------------------------------------------------------------------- Punto de entrada
def main() -> None:
    st.set_page_config(
        page_title="Rumbo · Analítica de Transporte",
        page_icon=str(FAVICON_RUTA) if FAVICON_RUTA.exists() else "🚌",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inyectar_estilos()
    modulo = _render_sidebar()

    if modulo == "m2":
        _render_mod_m2()
    elif modulo == "m3":
        _render_mod_m3()
    else:
        _render_mod_m1()


if __name__ == "__main__":
    main()
