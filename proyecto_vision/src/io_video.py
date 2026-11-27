"""Lectura transparente de archivos de video y carpetas de imágenes DexYCB."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

EXTENSIONES_VIDEO = {".mp4", ".mov", ".avi"}
EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png"}


def _clave_orden_numerico(ruta: Path) -> list[int | str]:
    """Genera una clave de ordenamiento natural numérico a partir del nombre base."""
    partes = re.split(r"(\d+)", ruta.stem)
    return [int(parte) if parte.isdigit() else parte.lower() for parte in partes]


def _listar_imagenes_carpeta(carpeta: Path) -> list[Path]:
    """Lista y ordena numéricamente las imágenes de color de una carpeta."""
    archivos = [
        ruta
        for ruta in carpeta.iterdir()
        if ruta.is_file() and ruta.suffix.lower() in EXTENSIONES_IMAGEN
    ]

    imagenes_color = [
        ruta for ruta in archivos if ruta.name.lower().startswith("color_")
    ]
    if imagenes_color:
        return sorted(imagenes_color, key=_clave_orden_numerico)

    imagenes_filtradas = [
        ruta
        for ruta in archivos
        if not ruta.name.lower().startswith(("aligned_depth_", "depth_"))
    ]
    if not imagenes_filtradas:
        raise FileNotFoundError(
            f"No se encontraron imágenes válidas (.jpg/.png o color_*) en {carpeta}"
        )

    return sorted(imagenes_filtradas, key=_clave_orden_numerico)


class LectorEntrada:
    """Itera cuadro a cuadro sobre un video o una secuencia de imágenes."""

    def __init__(self, ruta_entrada: str | Path, fps_imagenes: float = 30.0) -> None:
        self.ruta = Path(ruta_entrada)
        if not self.ruta.exists():
            raise FileNotFoundError(f"No existe la ruta de entrada: {self.ruta}")

        self.es_carpeta = self.ruta.is_dir()
        self._imagenes: list[Path] | None = None
        self._cap: cv2.VideoCapture | None = None
        self.total_cuadros: int | None = None

        if self.es_carpeta:
            self._imagenes = _listar_imagenes_carpeta(self.ruta)
            self.fps = float(fps_imagenes)
            self.total_cuadros = len(self._imagenes)
            return

        extension = self.ruta.suffix.lower()
        if extension in EXTENSIONES_IMAGEN:
            self._imagenes = [self.ruta]
            self.fps = float(fps_imagenes)
            self.total_cuadros = 1
            return

        if extension in EXTENSIONES_VIDEO:
            cap = cv2.VideoCapture(str(self.ruta))
            if not cap.isOpened():
                cap.release()
                raise IOError(f"No se pudo abrir el archivo de video: {self.ruta}")
            self._cap = cap
            fps_video = float(cap.get(cv2.CAP_PROP_FPS))
            self.fps = (
                fps_video
                if not math.isnan(fps_video) and fps_video > 0.0
                else float(fps_imagenes)
            )
            conteo = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.total_cuadros = conteo if conteo > 0 else None
            return

        raise ValueError(
            f"Formato de entrada no soportado: {self.ruta}. "
            f"Use una carpeta de imágenes o un video {sorted(EXTENSIONES_VIDEO)}."
        )

    def __enter__(self) -> LectorEntrada:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cerrar()

    def cerrar(self) -> None:
        """Libera recursos abiertos de captura de video."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        if self._imagenes is not None:
            for idx, ruta_img in enumerate(self._imagenes):
                frame_bgr = cv2.imread(str(ruta_img), cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    raise IOError(f"No se pudo leer la imagen: {ruta_img}")
                yield idx, frame_bgr
            return

        if self._cap is None:
            raise RuntimeError("El lector de video ya fue cerrado.")

        idx = 0
        while True:
            ok, frame_bgr = self._cap.read()
            if not ok or frame_bgr is None:
                break
            yield idx, frame_bgr
            idx += 1
