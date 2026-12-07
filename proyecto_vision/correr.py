"""Punto de entrada principal para seguimiento de manos y detección de eventos."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Optional

import numpy as np

from src.eventos import MODOS_EVENTOS, DetectorEventos, guardar_eventos_csv
from src.io_video import LectorEntrada
from src.preprocesamiento import MODOS_PREPROC, preprocesar_cuadro
from src.seguimiento import (
    MODOS_SUAVIZADO,
    NUM_LANDMARKS,
    SeguimientoManos,
    suavizar_trayectoria,
)

RUTA_MODELO = Path(__file__).resolve().parent / "modelos" / "hand_landmarker.task"


def construir_encabezado_puntos() -> list[str]:
    """Construye el encabezado exacto de 43 columnas para puntos.csv."""
    columnas = ["cuadro"]
    for idx in range(NUM_LANDMARKS):
        columnas.extend((f"x{idx}", f"y{idx}"))
    return columnas


def construir_parser() -> argparse.ArgumentParser:
    """Define los argumentos de línea de comandos para correr.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Seguimiento de manos en CPU con MediaPipe HandLandmarker "
            "y detección de eventos de agarre/suelta."
        )
    )
    parser.add_argument(
        "--entrada",
        required=True,
        type=Path,
        help="Ruta a archivo de video (.mp4, .mov, .avi) o carpeta de imágenes.",
    )
    parser.add_argument(
        "--salida",
        required=True,
        type=Path,
        help="Carpeta de salida donde se guardarán puntos.csv y eventos.csv.",
    )
    parser.add_argument(
        "--modo-base",
        action="store_true",
        help="Ejecuta MediaPipe estándar sin preprocesamiento, ROI, rescate, tracking LK ni suavizado.",
    )
    parser.add_argument(
        "--preproc",
        choices=MODOS_PREPROC,
        default="condicional",
        help="Modo de preprocesamiento fotométrico (default: condicional).",
    )
    parser.add_argument(
        "--sin-roi",
        action="store_true",
        help="Desactiva el recorte adaptativo por ROI y el rescate por piel.",
    )
    parser.add_argument(
        "--sin-tracking",
        action="store_true",
        help="Desactiva el seguimiento temporal LK+Kalman (o usa IMAGE en modo base).",
    )
    parser.add_argument(
        "--suavizado",
        choices=MODOS_SUAVIZADO,
        default="savgol",
        help="Método de suavizado temporal de trayectoria (default: savgol).",
    )
    parser.add_argument(
        "--eventos",
        choices=MODOS_EVENTOS,
        default="difuso",
        help="Detector de eventos de agarre/suelta (default: difuso).",
    )
    return parser


def resolver_configuracion(args: argparse.Namespace) -> dict[str, object]:
    """Resuelve la configuración efectiva considerando --modo-base."""
    if args.modo_base:
        return {
            "modo_base": True,
            "preproc": "ninguno",
            "usar_roi": False,
            "usar_tracking": False,
            "suavizado": "ninguno",
            "eventos": "simple",
            "base_video_mode": not args.sin_tracking,
        }
    return {
        "modo_base": False,
        "preproc": args.preproc,
        "usar_roi": not args.sin_roi,
        "usar_tracking": not args.sin_tracking,
        "suavizado": args.suavizado,
        "eventos": args.eventos,
        "base_video_mode": False,
    }


def ejecutar(args: argparse.Namespace) -> None:
    """Ejecuta el flujo completo de lectura, detección, suavizado y exportación de CSVs."""
    cfg = resolver_configuracion(args)
    args.salida.mkdir(parents=True, exist_ok=True)

    ruta_puntos = args.salida / "puntos.csv"
    ruta_eventos = args.salida / "eventos.csv"
    encabezado = construir_encabezado_puntos()

    cuadros_ids: list[int] = []
    trayectoria: list[Optional[np.ndarray]] = []
    t_inicio = time.perf_counter()

    with (
        LectorEntrada(args.entrada) as lector,
        SeguimientoManos(
            modelo_path=RUTA_MODELO,
            modo_base=bool(cfg["modo_base"]),
            usar_tracking=bool(cfg["usar_tracking"]),
            usar_roi=bool(cfg["usar_roi"]),
            usar_preproc_rescate=(str(cfg["preproc"]) == "condicional"),
            suavizado=str(cfg["suavizado"]),
            base_video_mode=bool(cfg["base_video_mode"]),
        ) as seguimiento,
    ):
        for cuadro, frame_bgr in lector:
            frame_proc = preprocesar_cuadro(frame_bgr, modo=str(cfg["preproc"]))
            puntos = seguimiento.detectar(frame_proc, cuadro=cuadro, fps=lector.fps)
            cuadros_ids.append(cuadro)
            trayectoria.append(puntos)

        fps_efectivo = lector.fps
        estadisticas = dict(seguimiento.estadisticas)

    trayectoria_final = suavizar_trayectoria(
        trayectoria, modo=str(cfg["suavizado"])
    )
    duracion_seg = time.perf_counter() - t_inicio

    cuadros_detectados = sum(1 for pts in trayectoria_final if pts is not None)
    total_cuadros = len(cuadros_ids)

    with ruta_puntos.open("w", newline="", encoding="utf-8") as f_puntos:
        escritor = csv.writer(f_puntos, lineterminator="\n")
        escritor.writerow(encabezado)
        for cuadro, puntos in zip(cuadros_ids, trayectoria_final):
            if puntos is None:
                fila: list[object] = [cuadro] + [""] * (NUM_LANDMARKS * 2)
            else:
                fila = [cuadro] + [
                    f"{val:.4f}" for x, y in puntos for val in (x, y)
                ]
            escritor.writerow(fila)

    eventos = DetectorEventos(modo=str(cfg["eventos"])).detectar(
        trayectoria_final, fps=fps_efectivo
    )
    guardar_eventos_csv(eventos, ruta_eventos)

    ms_por_cuadro = (duracion_seg * 1000.0 / total_cuadros) if total_cuadros else 0.0
    fps_cpu = (total_cuadros / duracion_seg) if duracion_seg > 0 else 0.0

    print(
        f"Procesamiento completado: {total_cuadros} cuadros leídos, "
        f"{cuadros_detectados} con mano válida "
        f"({ms_por_cuadro:.2f} ms/cuadro, {fps_cpu:.2f} FPS en CPU)."
    )
    print(f"Estadísticas seguimiento: {estadisticas}")
    print(f"Archivos guardados en: {args.salida}")
    print(f"  - {ruta_puntos}")
    print(f"  - {ruta_eventos} ({len(eventos)} eventos)")


def main() -> None:
    parser = construir_parser()
    args = parser.parse_args()
    ejecutar(args)


if __name__ == "__main__":
    main()
