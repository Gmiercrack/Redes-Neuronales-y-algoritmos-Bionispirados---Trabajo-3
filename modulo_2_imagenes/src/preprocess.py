"""Preprocesamiento anti-fuga, empaquetado offline y análisis descriptivo (Módulo 2, Tareas 2 y 3).

Detecta duplicados exactos (MD5), casi idénticos (pHash y dHash con distancia de Hamming) y
ráfagas/escenas casi iguales (similitud coseno de embeddings MobileNetV2 congelada), agrupa por
componentes conexas (Union-Find) y realiza una partición estratificada por grupo (train/val/test)
garantizando 0 fugas entre particiones.

Uso:
    python -m modulo_2_imagenes.src.preprocess
"""
import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from common.plotting import guardar_figura  # noqa: E402
from common.utils import cargar_config, fijar_semilla  # noqa: E402

EXTS_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class _UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1


def _fuente_visual(nombre: str, w: int, h: int, ext: str) -> str:
    if w == 640 and h == 480 and ext == ".jpg":
        return "640x480_jpg"
    if ext == ".png" and ("2019-" in nombre or (w == 683 and h == 384)):
        return "png_timestamp_rgba"
    if max(w, h) >= 2000:
        return "celular_alta_res"
    return "otra_resolucion"


def _hash_a_bytes(h: imagehash.ImageHash) -> np.ndarray:
    bits = h.hash.astype(np.uint8).reshape(-1)
    return np.packbits(bits)


def _recolectar_imagenes(dir_raw: Path, clases: list[str]):
    """Lee todas las imágenes válidas, filtra corruptas, deduplica MD5 y calcula pHash/dHash."""
    registros = []
    corruptas = []
    md5_vistos: dict[str, dict] = {}
    duplicados_exactos = []
    conflictos_md5 = set()

    for clase in clases:
        carpetas = [p for p in dir_raw.rglob(clase) if p.is_dir()]
        if not carpetas:
            raise FileNotFoundError(f"No se encontró carpeta para la clase '{clase}' en {dir_raw}")
        carpeta = carpetas[0]
        for ruta in sorted(carpeta.iterdir()):
            if not ruta.is_file() or ruta.suffix.lower() not in EXTS_IMG:
                continue
            raw_bytes = ruta.read_bytes()
            md5 = hashlib.md5(raw_bytes).hexdigest()
            try:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.load()
                    w, h = im.size
                    modo = im.mode
                    im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                    ph = _hash_a_bytes(imagehash.phash(im_rgb))
                    dh = _hash_a_bytes(imagehash.dhash(im_rgb))
                    brillo = float(np.asarray(im_rgb.convert("L"), dtype=np.float32).mean())
            except Exception as exc:
                corruptas.append({"clase": clase, "archivo": ruta.name, "error": str(exc)})
                continue

            if md5 in md5_vistos:
                prev = md5_vistos[md5]
                duplicados_exactos.append({"md5": md5, "clase_prev": prev["clase"], "archivo_prev": prev["archivo"],
                                           "clase_dup": clase, "archivo_dup": ruta.name})
                if prev["clase"] != clase:
                    conflictos_md5.add(md5)
                continue

            rec = {
                "ruta_abs": str(ruta),
                "archivo": ruta.name,
                "clase": clase,
                "md5": md5,
                "ancho": w,
                "alto": h,
                "ext": ruta.suffix.lower(),
                "modo_orig": modo,
                "fuente_visual": _fuente_visual(ruta.name, w, h, ruta.suffix.lower()),
                "brillo_medio": brillo,
                "phash": ph,
                "dhash": dh,
            }
            md5_vistos[md5] = rec
            registros.append(rec)

    # Si un mismo archivo exacto (MD5) aparece en dos clases distintas, se descarta para evitar ruido de etiqueta.
    if conflictos_md5:
        registros = [r for r in registros if r["md5"] not in conflictos_md5]

    return registros, corruptas, duplicados_exactos, sorted(conflictos_md5)


class _ImgDataset(Dataset):
    def __init__(self, rutas: list[str], tfm):
        self.rutas = rutas
        self.tfm = tfm

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        with Image.open(self.rutas[i]) as im:
            im_rgb = ImageOps.exif_transpose(im).convert("RGB")
            return self.tfm(im_rgb)


def _cargar_mobilenet_congelada(device: torch.device) -> torch.nn.Module:
    """Carga MobileNetV2 preentrenada desde caché local (o descarga con reintentos una sola vez)."""
    local_w = RAIZ / "modulo_2_imagenes" / "artifacts" / "models" / "mobilenet_v2_imagenet.pth"
    if not local_w.exists():
        import requests
        url = models.MobileNet_V2_Weights.IMAGENET1K_V2.url
        local_w.parent.mkdir(parents=True, exist_ok=True)
        for i in range(8):
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                local_w.write_bytes(r.content)
                break
            except Exception as exc:
                print(f"  Reintento {i + 1}/8 descargando pesos MobileNetV2 ({type(exc).__name__})...", flush=True)
                time.sleep(2 * (i + 1))
        if not local_w.exists():
            raise RuntimeError("No se pudieron descargar los pesos preentrenados de MobileNetV2.")
    net = models.mobilenet_v2(weights=None)
    net.load_state_dict(torch.load(local_w, map_location="cpu", weights_only=True))
    net.classifier = torch.nn.Identity()
    net.eval().to(device)
    return net


@torch.no_grad()
def _extraer_embeddings(rutas: list[str], batch_size: int = 128) -> np.ndarray:
    """Extrae embeddings L2-normalizados con MobileNetV2 congelada (GPU si disponible)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _cargar_mobilenet_congelada(device)

    tfm = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dl = DataLoader(_ImgDataset(rutas, tfm), batch_size=batch_size, shuffle=False, num_workers=0)
    partes = []
    for xb in dl:
        feat = net(xb.to(device))
        feat = torch.nn.functional.normalize(feat, p=2, dim=1)
        partes.append(feat.cpu().numpy())
    return np.concatenate(partes, axis=0).astype(np.float32)


def _pares_hamming(hash_bytes: np.ndarray, max_dist: int, bloque: int = 512) -> list[tuple[int, int]]:
    """Todos los pares (i < j) con distancia de Hamming <= max_dist (exacto)."""
    n = len(hash_bytes)
    pares = []
    for i0 in range(0, n, bloque):
        i1 = min(n, i0 + bloque)
        xor = np.bitwise_xor(hash_bytes[i0:i1, None, :], hash_bytes[None, i0:, :])
        dist = POPCOUNT_LUT[xor].sum(axis=-1)
        ii, jj = np.where(dist <= max_dist)
        for a, b in zip(ii, jj):
            gi, gj = i0 + int(a), i0 + int(b)
            if gi < gj:
                pares.append((gi, gj))
    return pares


def _pares_coseno(emb: np.ndarray, min_cos: float, bloque: int = 1024) -> list[tuple[int, int]]:
    """Todos los pares (i < j) con similitud coseno >= min_cos (acelerado en GPU si disponible)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e = torch.from_numpy(emb).to(device)
    n = len(emb)
    pares = []
    for i0 in range(0, n, bloque):
        i1 = min(n, i0 + bloque)
        sim = e[i0:i1] @ e[i0:].T
        ii, jj = torch.where(sim >= min_cos)
        ii_np, jj_np = ii.cpu().numpy(), jj.cpu().numpy()
        for a, b in zip(ii_np, jj_np):
            gi, gj = i0 + int(a), i0 + int(b)
            if gi < gj:
                pares.append((gi, gj))
    return pares


def _asignar_splits_estratificados(df: pd.DataFrame, clases: list[str], props: dict, semilla: int) -> np.ndarray:
    """Asigna clústeres completos a train/val/test minimizando el desbalance por clase."""
    rng = np.random.default_rng(semilla)
    splits_ord = ["train", "val", "test"]
    p_vec = np.array([props[s] for s in splits_ord], dtype=float)
    clase_idx = {c: i for i, c in enumerate(clases)}
    tot_clase = np.array([(df["clase"] == c).sum() for c in clases], dtype=float)
    objetivo = np.outer(p_vec, tot_clase)  # (3, n_clases)
    actual = np.zeros_like(objetivo)

    # Construir tabla de clústeres ordenados de mayor a menor tamaño (desempate determinista)
    grupos = []
    for gid, g in df.groupby("group_id"):
        vec = np.zeros(len(clases), dtype=float)
        for c, cnt in g["clase"].value_counts().items():
            vec[clase_idx[c]] = cnt
        grupos.append((len(g), rng.random(), gid, vec))
    grupos.sort(key=lambda x: (-x[0], x[1]))

    mapa_split = {}
    for _, _, gid, vec in grupos:
        # Escoge el split que minimiza el error relativo cuadrático respecto a las cuotas objetivo
        mejor_s, mejor_err = 0, np.inf
        for s in range(3):
            cand = actual.copy()
            cand[s] += vec
            err = np.sum(((cand - objetivo) / np.maximum(objetivo, 1.0)) ** 2)
            if err < mejor_err:
                mejor_err, mejor_s = err, s
        actual[mejor_s] += vec
        mapa_split[gid] = splits_ord[mejor_s]

    return df["group_id"].map(mapa_split).to_numpy()


def _verificar_cero_fugas(df: pd.DataFrame, phash: np.ndarray, dhash: np.ndarray, emb: np.ndarray,
                          max_ph: int, max_dh: int, min_cos: float) -> dict:
    """Verificación exhaustiva entre particiones (train/val, train/test, val/test)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e_all = torch.from_numpy(emb).to(device)
    resultados = {}
    pares_splits = [("train", "val"), ("train", "test"), ("val", "test")]

    for s1, s2 in pares_splits:
        idx1 = np.where(df["split"].to_numpy() == s1)[0]
        idx2 = np.where(df["split"].to_numpy() == s2)[0]
        md5_inter = len(set(df.iloc[idx1]["md5"]) & set(df.iloc[idx2]["md5"]))

        # Exact min Hamming & leak count en bloques
        min_ph, fugas_ph = 64, 0
        min_dh, fugas_dh = 64, 0
        for a0 in range(0, len(idx1), 256):
            sl = idx1[a0:a0 + 256]
            d_ph = POPCOUNT_LUT[np.bitwise_xor(phash[sl, None, :], phash[None, idx2, :])].sum(-1)
            d_dh = POPCOUNT_LUT[np.bitwise_xor(dhash[sl, None, :], dhash[None, idx2, :])].sum(-1)
            min_ph = min(min_ph, int(d_ph.min()))
            min_dh = min(min_dh, int(d_dh.min()))
            fugas_ph += int((d_ph <= max_ph).sum())
            fugas_dh += int((d_dh <= max_dh).sum())

        # Exact max cosine similarity & leak count en GPU
        max_cos, fugas_cos = -1.0, 0
        e2 = e_all[idx2]
        for a0 in range(0, len(idx1), 512):
            sl = idx1[a0:a0 + 512]
            sim = e_all[sl] @ e2.T
            max_cos = max(max_cos, float(sim.max().item()))
            fugas_cos += int((sim >= min_cos).sum().item())

        resultados[f"{s1}_vs_{s2}"] = {
            "fugas_md5": md5_inter,
            "fugas_phash": fugas_ph,
            "min_hamming_phash": min_ph,
            "fugas_dhash": fugas_dh,
            "min_hamming_dhash": min_dh,
            "fugas_coseno": fugas_cos,
            "max_similitud_coseno": round(max_cos, 5),
        }
    return resultados


def _empaquetar_zip(df: pd.DataFrame, zip_out: Path, img_size: int, calidad: int) -> None:
    """Guarda todas las imágenes RGB redimensionadas en un ZIP offline compacto."""
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_STORED) as zf:
        for row in df.itertuples(index=False):
            with Image.open(row.ruta_abs) as im:
                im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                im_res = im_rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
                buf = io.BytesIO()
                im_res.save(buf, format="JPEG", quality=calidad, optimize=True)
                zf.writestr(row.img_id, buf.getvalue())


def _figuras_eda(df: pd.DataFrame, zip_path: Path, cfg: dict, fig_dir: Path):
    clases = cfg["datos"]["clases"]
    nombres = cfg["datos"]["nombres_es"]

    # Fig 01: distribución por clase y partición
    tabla = pd.crosstab(df["clase"], df["split"]).reindex(index=clases, columns=["train", "val", "test"], fill_value=0)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(clases))
    w = 0.26
    colores = {"train": "#2e86c1", "val": "#f39c12", "test": "#27ae60"}
    for j, sp in enumerate(["train", "val", "test"]):
        vals = tabla[sp].to_numpy()
        bars = ax.bar(x + (j - 1) * w, vals, w, label=f"{sp} ({vals.sum():,})", color=colores[sp])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 12, str(v), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, [nombres[c].replace(" ", "\n", 1) for c in clases], fontsize=9)
    ax.set_ylabel("Número de imágenes")
    ax.set_title(f"Distribución de imágenes por clase y partición anti-fuga (N = {len(df):,})", loc="left", fontsize=11)
    ax.legend(frameon=False)
    fig.tight_layout()
    f1 = guardar_figura(fig, fig_dir, "fig_m2_01_distribucion_clases")

    # Fig 02: 4 ejemplos representativos por clase (de distintos clústeres)
    fig, axs = plt.subplots(len(clases), 4, figsize=(9.5, 10.5))
    with zipfile.ZipFile(zip_path, "r") as zf:
        for i, c in enumerate(clases):
            sub = df[df["clase"] == c].drop_duplicates(subset=["group_id"])
            # Priorizar diversidad de fuentes visuales si existen
            muestras = []
            for fv in ["640x480_jpg", "celular_alta_res", "png_timestamp_rgba", "otra_resolucion"]:
                cand = sub[sub["fuente_visual"] == fv]
                if not cand.empty:
                    muestras.append(cand.iloc[0])
            if len(muestras) < 4:
                ya = {m["img_id"] for m in muestras}
                resto = sub[~sub["img_id"].isin(ya)].head(4 - len(muestras))
                muestras.extend([r for _, r in resto.iterrows()])
            muestras = muestras[:4]
            for j, m in enumerate(muestras):
                im = Image.open(io.BytesIO(zf.read(m["img_id"])))
                axs[i, j].imshow(im)
                axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
                axs[i, j].set_title(f"{m['fuente_visual']} ({m['ancho']}x{m['alto']})", fontsize=7.5)
                if j == 0:
                    etq = nombres[c].replace("comportamientos ", "comportamientos\n")
                    axs[i, j].set_ylabel(etq, fontsize=8.5, fontweight="bold")
    fig.suptitle("Ejemplos representativos por clase (imágenes de clústeres y fuentes distintas)", fontsize=11)
    fig.tight_layout()
    f2 = guardar_figura(fig, fig_dir, "fig_m2_02_ejemplos_clases")
    return f1, f2


def ejecutar_preprocess(cfg: dict) -> dict:
    t0 = time.time()
    fijar_semilla(cfg["semillas"]["base"])
    dir_raw = RAIZ / cfg["datos"]["dir_raw"]
    dir_art = RAIZ / cfg["artefactos"]["dir"]
    fig_dir = dir_art / "figures"
    dir_art.mkdir(parents=True, exist_ok=True)
    clases = cfg["datos"]["clases"]

    print("1/6 Leyendo imágenes válidas, filtrando corruptas y calculando MD5/pHash/dHash...", flush=True)
    registros, corruptas, dup_exactos, conflictos_md5 = _recolectar_imagenes(dir_raw, clases)
    n = len(registros)
    print(f"    Válidas únicas por MD5: {n} | Corruptas: {len(corruptas)} | Duplicados MD5: {len(dup_exactos)} | Conflictos clase MD5: {len(conflictos_md5)}", flush=True)

    phash = np.stack([r["phash"] for r in registros])
    dhash = np.stack([r["dhash"] for r in registros])
    rutas_abs = [r["ruta_abs"] for r in registros]

    print("2/6 Extrayendo embeddings MobileNetV2 (GPU si disponible)...", flush=True)
    emb = _extraer_embeddings(rutas_abs)

    af = cfg["antifuga"]
    print(f"3/6 Buscando pares similares (pHash<={af['phash_hamming_max']}, dHash<={af['dhash_hamming_max']}, cos>={af['emb_cos_min']})...", flush=True)
    p_ph = _pares_hamming(phash, af["phash_hamming_max"])
    p_dh = _pares_hamming(dhash, af["dhash_hamming_max"])
    p_cos = _pares_coseno(emb, af["emb_cos_min"])
    print(f"    Pares detectados -> pHash: {len(p_ph):,} | dHash: {len(p_dh):,} | Coseno: {len(p_cos):,}", flush=True)

    uf = _UnionFind(n)
    for a, b in p_ph:
        uf.union(a, b)
    for a, b in p_dh:
        uf.union(a, b)
    for a, b in p_cos:
        uf.union(a, b)

    raices = [uf.find(i) for i in range(n)]
    mapa_gid = {r: idx for idx, r in enumerate(sorted(set(raices)))}
    gids = [mapa_gid[r] for r in raices]
    tam_cluster = Counter(gids)
    top_clusters = tam_cluster.most_common(10)
    print(f"    Clústeres conexos totales: {len(tam_cluster):,} | Clúster mayor: {top_clusters[0][1]} imgs ({100 * top_clusters[0][1] / n:.1f}%)", flush=True)

    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("phash", "dhash")} for r in registros])
    df["group_id"] = gids
    df["img_id"] = [f"{r.clase}/{i:05d}.jpg" for i, r in enumerate(df.itertuples(index=False))]

    print("4/6 Partición estratificada por clúster (train/val/test) y verificación anti-fuga...", flush=True)
    df["split"] = _asignar_splits_estratificados(df, clases, af["splits"], cfg["semillas"]["base"])
    verif = _verificar_cero_fugas(df, phash, dhash, emb, af["phash_hamming_max"], af["dhash_hamming_max"], af["emb_cos_min"])

    zip_out = RAIZ / cfg["datos"]["archivo_zip_procesado"]
    meta_out = RAIZ / cfg["datos"]["archivo_metadata"]
    print(f"5/6 Empaquetando imágenes RGB {cfg['datos']['img_size']}x{cfg['datos']['img_size']} en {zip_out.name}...", flush=True)
    _empaquetar_zip(df, zip_out, cfg["datos"]["img_size"], cfg["datos"]["jpeg_calidad"])
    cols_meta = ["img_id", "clase", "split", "group_id", "archivo", "md5", "ancho", "alto",
                 "ext", "modo_orig", "fuente_visual", "brillo_medio"]
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    df[cols_meta].to_csv(meta_out, index=False)

    print("6/6 Generando figuras de EDA (fig_m2_01 y fig_m2_02)...", flush=True)
    f1, f2 = _figuras_eda(df, zip_out, cfg, fig_dir)

    dist_split = pd.crosstab(df["clase"], df["split"]).reindex(index=clases, columns=["train", "val", "test"], fill_value=0)
    dist_fuente = pd.crosstab(df["clase"], df["fuente_visual"]).reindex(index=clases, fill_value=0)
    brillo_clase = df.groupby("clase")["brillo_medio"].agg(["mean", "std"]).reindex(clases).round(2).to_dict(orient="index")

    reporte = {
        "n_imagenes_validas_dedup": n,
        "n_corruptas_descartadas": len(corruptas),
        "n_duplicados_md5_removidos": len(dup_exactos),
        "n_conflictos_clase_md5_descartados": len(conflictos_md5),
        "umbrales": af,
        "pares_similares": {"phash": len(p_ph), "dhash": len(p_dh), "coseno": len(p_cos)},
        "n_clusters": len(tam_cluster),
        "n_clusters_multimagen": sum(1 for v in tam_cluster.values() if v > 1),
        "top_10_clusters_tamano": [v for _, v in top_clusters],
        "distribucion_splits": dist_split.to_dict(),
        "distribucion_fuente_visual": dist_fuente.to_dict(),
        "brillo_por_clase": brillo_clase,
        "verificacion_antifuga": verif,
        "zip_procesado_mb": round(zip_out.stat().st_size / (1024 * 1024), 2),
        "figuras": [str(f1.name), str(f2.name)],
        "segundos": round(time.time() - t0, 1),
    }
    (dir_art / "antifuga_reporte.json").write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(reporte, indent=2, ensure_ascii=False))
    return reporte


def main():
    p = argparse.ArgumentParser(description="Preprocesamiento anti-fuga del Módulo 2")
    p.add_argument("--config", type=Path, default=RAIZ / "modulo_2_imagenes" / "config.yaml")
    args = p.parse_args()
    ejecutar_preprocess(cargar_config(args.config))


if __name__ == "__main__":
    main()
