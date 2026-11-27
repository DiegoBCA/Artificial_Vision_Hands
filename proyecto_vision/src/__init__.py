"""Paquete principal para el seguimiento de manos en CPU y detección de eventos."""

from src.eventos import MODOS_EVENTOS, DetectorEventos, EventoMano, guardar_eventos_csv
from src.io_video import LectorEntrada
from src.preprocesamiento import MODOS_PREPROC, preprocesar_cuadro
from src.seguimiento import (
    MODOS_SUAVIZADO,
    SeguimientoManos,
    calcular_caja_roi,
    proyectar_landmarks_desde_roi,
    suavizar_trayectoria,
)

__all__ = [
    "LectorEntrada",
    "MODOS_PREPROC",
    "MODOS_SUAVIZADO",
    "preprocesar_cuadro",
    "SeguimientoManos",
    "calcular_caja_roi",
    "proyectar_landmarks_desde_roi",
    "suavizar_trayectoria",
    "DetectorEventos",
    "EventoMano",
    "MODOS_EVENTOS",
    "guardar_eventos_csv",
]
