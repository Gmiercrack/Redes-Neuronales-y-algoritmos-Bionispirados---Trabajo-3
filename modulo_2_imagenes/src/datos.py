"""Descarga e inspección del conjunto Multi-Class Driver Behavior Image Dataset (Módulo 2).

Fuente oficial:
    Afridi, A. S., et al. (2024). Multi-Class Driver Behavior Image Dataset (Version 1)
    [Data set]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1
    Artículo de datos: Data in Brief, DOI 10.1016/j.dib.2025.111529.

Los datos crudos (~2.38 GB) se descargan y extraen en `modulo_2_imagenes/data/raw/`
(carpeta excluida en `.gitignore`). El entrenamiento y la app usan la versión procesada
en `modulo_2_imagenes/data/processed/` sin depender de internet.

Uso:
    python -m modulo_2_imagenes.src.datos --descargar --inspeccionar
"""
import argparse
import hashlib
import json
import time
import zipfile
from collections import Counter
from pathlib import Path

import requests
from PIL import Image

RAIZ = Path(__file__).resolve().parents[2]
DIR_RAW = RAIZ / "modulo_2_imagenes" / "data" / "raw"
DIR_ART = RAIZ / "modulo_2_imagenes" / "artifacts"
API_FILES = "https://data.mendeley.com/public-api/datasets/mzb4b6dff3/files?folder_id=root&version=1"
EXTS_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _get_con_reintentos(url: str, intentos: int = 8, **kwargs):
    ultimo_err = None
    for i in range(intentos):
        try:
            r = requests.get(url, **kwargs)
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            ultimo_err = exc
            espera = min(15, 2 * (i + 1))
            print(f"  Reintento {i + 1}/{intentos} tras error ({type(exc).__name__}): esperando {espera}s...", flush=True)
            time.sleep(espera)
    raise ultimo_err


def obtener_metadata_mendeley() -> dict:
    r = _get_con_reintentos(API_FILES, timeout=30)
    archivos = r.json()
    if not archivos:
        raise RuntimeError("La API de Mendeley Data no devolvió archivos para mzb4b6dff3 v1.")
    return archivos[0]


def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloque)
    return h.hexdigest()


def descargar_y_extraer(dir_raw: Path = DIR_RAW, verificar_hash: bool = True) -> Path:
    """Descarga el ZIP desde Mendeley Data (con reanudación HTTP Range) y extrae en data/raw/extracted."""
    dir_raw.mkdir(parents=True, exist_ok=True)
    meta = obtener_metadata_mendeley()
    nombre = meta["filename"]
    esperado_bytes = int(meta["content_details"]["size"])
    esperado_sha = meta["content_details"]["sha256_hash"]
    url = meta["content_details"]["download_url"]
    zip_path = dir_raw / nombre

    if zip_path.exists() and zip_path.stat().st_size == esperado_bytes:
        print(f"ZIP ya presente ({zip_path.name}, {esperado_bytes / 1e9:.2f} GB).", flush=True)
    else:
        print(f"Descargando {nombre} ({esperado_bytes / 1e9:.2f} GB) desde Mendeley Data...", flush=True)
        ultimo_pct = -1
        for intento in range(10):
            descargado = zip_path.stat().st_size if zip_path.exists() else 0
            if descargado >= esperado_bytes:
                break
            headers = {"Range": f"bytes={descargado}-"} if descargado > 0 else {}
            try:
                with requests.get(url, stream=True, timeout=60, headers=headers) as r:
                    if descargado > 0 and r.status_code == 200:
                        descargado = 0
                    r.raise_for_status()
                    modo = "ab" if descargado > 0 and r.status_code == 206 else "wb"
                    with zip_path.open(modo) as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            f.write(chunk)
                            descargado += len(chunk)
                            pct = int(100 * descargado / esperado_bytes)
                            if pct >= ultimo_pct + 5:
                                ultimo_pct = pct
                                print(f"  {pct:3d}% ({descargado / 1e9:.2f} / {esperado_bytes / 1e9:.2f} GB)", flush=True)
                if descargado >= esperado_bytes:
                    break
            except requests.RequestException as exc:
                espera = min(20, 3 * (intento + 1))
                print(f"  Conexión interrumpida en {descargado / 1e9:.2f} GB ({type(exc).__name__}); reanudando en {espera}s...", flush=True)
                time.sleep(espera)
        if not zip_path.exists() or zip_path.stat().st_size != esperado_bytes:
            raise RuntimeError(f"Descarga incompleta: {zip_path.stat().st_size if zip_path.exists() else 0} / {esperado_bytes} bytes")

    if verificar_hash:
        print("Verificando integridad SHA-256...", flush=True)
        actual_sha = sha256_archivo(zip_path)
        if actual_sha.lower() != esperado_sha.lower():
            raise ValueError(f"SHA-256 distinto: esperado {esperado_sha}, obtenido {actual_sha}")
        print(f"SHA-256 verificado: {actual_sha[:16]}...", flush=True)

    extract_dir = dir_raw / "extracted"
    if extract_dir.exists() and any(extract_dir.rglob("*.jpg")) or any(extract_dir.rglob("*.png")):
        print(f"Directorio ya extraído: {extract_dir}", flush=True)
    else:
        print(f"Extrayendo ZIP en {extract_dir}...", flush=True)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        print("Extracción completada.", flush=True)
    return extract_dir


def inspeccionar_raw(extract_dir: Path) -> dict:
    """Genera inventario real de subcarpetas, conteo de imágenes por carpeta, extensiones y resoluciones."""
    carpetas = Counter()
    extensiones = Counter()
    resoluciones = Counter()
    modos = Counter()
    corruptas = []
    ejemplos_ruta = {}

    for p in sorted(extract_dir.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in EXTS_IMG:
            continue
        rel_dir = str(p.parent.relative_to(extract_dir))
        carpetas[rel_dir] += 1
        extensiones[ext] += 1
        ejemplos_ruta.setdefault(rel_dir, p.name)
        try:
            with Image.open(p) as im:
                resoluciones[f"{im.width}x{im.height}"] += 1
                modos[im.mode] += 1
        except Exception as exc:
            corruptas.append({"ruta": str(p.relative_to(extract_dir)), "error": str(exc)})

    resumen = {
        "total_imagenes": sum(carpetas.values()),
        "carpetas": dict(sorted(carpetas.items())),
        "ejemplos_nombre_archivo": dict(sorted(ejemplos_ruta.items())),
        "extensiones": dict(extensiones.most_common()),
        "modos_color": dict(modos.most_common()),
        "top_15_resoluciones": dict(resoluciones.most_common(15)),
        "n_resoluciones_distintas": len(resoluciones),
        "n_corruptas": len(corruptas),
        "corruptas": corruptas[:20],
    }
    DIR_ART.mkdir(parents=True, exist_ok=True)
    (DIR_ART / "inventario_raw.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumen


def main():
    p = argparse.ArgumentParser(description="Descarga e inspección del dataset del Módulo 2")
    p.add_argument("--descargar", action="store_true", help="Descarga y extrae desde Mendeley Data en data/raw/")
    p.add_argument("--inspeccionar", action="store_true", help="Inspecciona carpetas, conteos y resoluciones")
    p.add_argument("--sin-hash", action="store_true", help="Omite verificación SHA-256")
    args = p.parse_args()

    extract_dir = DIR_RAW / "extracted"
    if args.descargar:
        extract_dir = descargar_y_extraer(DIR_RAW, verificar_hash=not args.sin_hash)
    if args.inspeccionar:
        res = inspeccionar_raw(extract_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
