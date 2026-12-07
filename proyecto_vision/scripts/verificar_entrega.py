#!/usr/bin/env python3
"""Verifica end-to-end que correr.py cumple el contrato de entrega en DexYCB y MP4."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
RUTA_CORRER = RAIZ / "correr.py"
ENCABEZADO_PUNTOS = ["cuadro"] + [
    f"{eje}{idx}" for idx in range(21) for eje in ("x", "y")
]
EVENTOS_VALIDOS = {"agarrar", "soltar"}


def _encontrar_secuencia_dexycb() -> Optional[Path]:
    base = RAIZ / "datos" / "dexycb" / "20200709-subject-01"
    if not base.is_dir():
        return None
    for seq in sorted(base.iterdir()):
        if not seq.is_dir():
            continue
        for cam in sorted(seq.iterdir()):
            if cam.is_dir() and any(cam.glob("color_*.jpg")):
                return cam
    return None


def _encontrar_video_mp4() -> Optional[Path]:
    carpeta = RAIZ / "datos" / "videos_propios"
    for nombre in ("3_rapido.mp4", "1_normal.mp4", "2_poca_luz.mp4"):
        ruta = carpeta / nombre
        if ruta.is_file():
            return ruta
    return None


def _validar_csvs(carpeta_salida: Path) -> tuple[int, int, int]:
    ruta_puntos = carpeta_salida / "puntos.csv"
    ruta_eventos = carpeta_salida / "eventos.csv"
    if not ruta_puntos.is_file():
        raise AssertionError(f"Falta puntos.csv en {carpeta_salida}")
    if not ruta_eventos.is_file():
        raise AssertionError(f"Falta eventos.csv en {carpeta_salida}")

    with ruta_puntos.open("r", newline="", encoding="utf-8") as fh:
        filas = list(csv.reader(fh))
    if not filas or filas[0] != ENCABEZADO_PUNTOS:
        raise AssertionError(
            f"Encabezado inválido en puntos.csv (se esperaban 43 columnas exactas)."
        )

    total_cuadros = len(filas) - 1
    detectados = 0
    for idx_esperado, fila in enumerate(filas[1:]):
        if len(fila) != 43:
            raise AssertionError(
                f"Fila {idx_esperado} tiene {len(fila)} columnas en lugar de 43."
            )
        if int(fila[0]) != idx_esperado:
            raise AssertionError(
                f"Índice de cuadro fuera de secuencia base 0: esperado {idx_esperado}, hallado {fila[0]}."
            )
        vals = fila[1:]
        if all(v == "" for v in vals):
            continue
        if any(v == "" for v in vals):
            raise AssertionError(
                f"Fila {idx_esperado} mezcla celdas vacías y numéricas."
            )
        for v in vals:
            float(v)
        detectados += 1

    with ruta_eventos.open("r", newline="", encoding="utf-8") as fh:
        ev_filas = list(csv.reader(fh))
    if not ev_filas or ev_filas[0] != ["cuadro", "evento"]:
        raise AssertionError("Encabezado inválido en eventos.csv.")

    cuadro_prev = -1
    for fila in ev_filas[1:]:
        if len(fila) != 2:
            raise AssertionError(f"Fila inválida en eventos.csv: {fila}")
        c = int(fila[0])
        ev = fila[1].strip()
        if ev not in EVENTOS_VALIDOS:
            raise AssertionError(f"Evento inválido en eventos.csv: {ev}")
        if c < cuadro_prev:
            raise AssertionError("eventos.csv no está ordenado cronológicamente.")
        cuadro_prev = c

    return total_cuadros, detectados, len(ev_filas) - 1


def _ejecutar_prueba(etiqueta: str, entrada: Path, salida: Path) -> None:
    env = os.environ.copy()
    mpl_dir = Path("/tmp/mplconfig")
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env.setdefault("MPLCONFIGDIR", str(mpl_dir))

    cmd = [
        sys.executable,
        str(RUTA_CORRER),
        "--entrada",
        str(entrada),
        "--salida",
        str(salida),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"correr.py falló en {etiqueta} (código {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    total, det, n_ev = _validar_csvs(salida)
    fps_cpu = total / dt if dt > 0 else 0.0
    ms_cuadro = (dt * 1000.0 / total) if total > 0 else 0.0
    print(
        f"[OK] {etiqueta}: {total} cuadros ({det} con mano, {n_ev} eventos) | "
        f"43 cols válidas | {fps_cpu:.2f} cuadros/seg ({ms_cuadro:.1f} ms/cuadro)"
    )


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="verificar_entrega_"))
    try:
        # 1. Prueba en carpeta de imágenes DexYCB (o carpeta sintética si no está DexYCB)
        carpeta_dex = _encontrar_secuencia_dexycb()
        if carpeta_dex is None:
            carpeta_dex = tmp_dir / "seq_imagenes"
            carpeta_dex.mkdir(parents=True)
            for i in range(15):
                img = np.full((240, 320, 3), 120, dtype=np.uint8)
                cv2.imwrite(str(carpeta_dex / f"color_{i:06d}.jpg"), img)
            etiqueta_img = "Carpeta de imágenes (sintética)"
        else:
            etiqueta_img = f"Carpeta DexYCB ({carpeta_dex.parent.name}/{carpeta_dex.name})"

        _ejecutar_prueba(etiqueta_img, carpeta_dex, tmp_dir / "out_img")

        # 2. Prueba en archivo MP4 (video propio o clip sintético)
        video_mp4 = _encontrar_video_mp4()
        if video_mp4 is None:
            video_mp4 = tmp_dir / "clip.mp4"
            wr = cv2.VideoWriter(
                str(video_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240)
            )
            for _ in range(15):
                wr.write(np.full((240, 320, 3), 120, dtype=np.uint8))
            wr.release()
            etiqueta_mp4 = "Video MP4 (sintético)"
        else:
            # Recortar muestra rápida de 90 cuadros si es largo para verificar ágilmente
            etiqueta_mp4 = f"Video MP4 ({video_mp4.name})"

        _ejecutar_prueba(etiqueta_mp4, video_mp4, tmp_dir / "out_mp4")
        print("\nVERIFICACIÓN DE ENTREGA COMPLETADA SIN ERRORES (código 0).")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
