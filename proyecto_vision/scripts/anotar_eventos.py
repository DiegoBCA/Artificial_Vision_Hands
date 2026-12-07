#!/usr/bin/env python3
"""Herramienta interactiva con OpenCV para anotar eventos de agarre y suelta."""

from __future__ import annotations

import argparse
import csv
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

EVENTOS_VALIDOS = ("agarrar", "soltar")
NOMBRE_VENTANA = "Anotador de Eventos (agarrar / soltar)"


def construir_parser() -> argparse.ArgumentParser:
    """Define los argumentos de línea de comandos para anotar_eventos.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Anotador interactivo de eventos agarrar/soltar cuadro a cuadro "
            "compatible con evaluar.py propio."
        )
    )
    parser.add_argument(
        "--video",
        required=True,
        type=Path,
        help="Ruta al archivo de video (.mp4).",
    )
    parser.add_argument(
        "--salida",
        required=True,
        type=Path,
        help="Ruta del archivo CSV de salida (cuadro,evento).",
    )
    return parser


def cargar_eventos_existentes(ruta_csv: Path) -> list[tuple[int, str]]:
    """Carga eventos previos si el archivo CSV ya existe para continuar editando."""
    if not ruta_csv.is_file():
        return []

    eventos: list[tuple[int, str]] = []
    with ruta_csv.open("r", newline="", encoding="utf-8") as archivo:
        lector = csv.reader(archivo)
        for fila in lector:
            if len(fila) < 2:
                continue
            cuadro_str = fila[0].strip()
            ev_str = fila[1].strip().lower()
            if cuadro_str.lstrip("-").isdigit() and ev_str in EVENTOS_VALIDOS:
                eventos.append((int(cuadro_str), ev_str))

    print(
        f"Aviso: Ya existe {ruta_csv}. Se cargaron {len(eventos)} eventos previos para continuar."
    )
    return eventos


def guardar_eventos_anotados(
    eventos: list[tuple[int, str]], ruta_csv: Path
) -> tuple[int, int]:
    """Guarda los eventos ordenados cronológicamente (base 0) y retorna conteos."""
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    eventos_ordenados = sorted(eventos, key=lambda item: item[0])

    with ruta_csv.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo, lineterminator="\n")
        escritor.writerow(["cuadro", "evento"])
        for cuadro, evento in eventos_ordenados:
            if evento not in EVENTOS_VALIDOS:
                raise ValueError(f"Evento inválido: {evento}")
            escritor.writerow([int(cuadro), evento])

    n_agarrar = sum(1 for _, ev in eventos_ordenados if ev == "agarrar")
    n_soltar = sum(1 for _, ev in eventos_ordenados if ev == "soltar")
    return n_agarrar, n_soltar


class VisorVideo:
    """Lector de video con caché LRU para navegación exacta adelante y atrás."""

    def __init__(self, ruta_video: Path, max_cache: int = 80) -> None:
        if not ruta_video.is_file():
            raise FileNotFoundError(f"No se encontró el video: {ruta_video}")

        self.cap = cv2.VideoCapture(str(ruta_video))
        if not self.cap.isOpened():
            self.cap.release()
            raise IOError(f"No se pudo abrir el video: {ruta_video}")

        fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.fps = fps if np.isfinite(fps) and fps > 0.0 else 30.0
        conteo = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.total_cuadros = conteo if conteo > 0 else self._contar_manual()
        self._max_cache = max(16, int(max_cache))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._pos_siguiente = 0

    def _contar_manual(self) -> int:
        total = 0
        while True:
            ok, _ = self.cap.read()
            if not ok:
                break
            total += 1
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return total

    def _guardar_en_cache(self, idx: int, frame: np.ndarray) -> None:
        self._cache[idx] = frame
        self._cache.move_to_end(idx)
        while len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)

    def obtener_cuadro(self, idx: int) -> Optional[np.ndarray]:
        """Devuelve el cuadro exacto `idx` (base 0) en formato BGR."""
        if self.total_cuadros <= 0:
            return None
        objetivo = int(np.clip(idx, 0, self.total_cuadros - 1))
        if objetivo in self._cache:
            self._cache.move_to_end(objetivo)
            return self._cache[objetivo]

        if objetivo != self._pos_siguiente:
            inicio_seek = max(0, objetivo - 8)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, inicio_seek)
            self._pos_siguiente = inicio_seek

        frame_objetivo: Optional[np.ndarray] = None
        while self._pos_siguiente <= objetivo:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break
            pos_actual = self._pos_siguiente
            self._pos_siguiente += 1
            self._guardar_en_cache(pos_actual, frame)
            if pos_actual == objetivo:
                frame_objetivo = frame

        return frame_objetivo

    def cerrar(self) -> None:
        self.cap.release()


def renderizar_lienzo_anotador(
    frame_bgr: np.ndarray,
    cuadro_idx: int,
    total_cuadros: int,
    fps: float,
    en_reproduccion: bool,
    eventos: list[tuple[int, str]],
) -> np.ndarray:
    """Construye la vista con barra superior de estado, línea de tiempo y barra de teclas."""
    alto_v, ancho_v = frame_bgr.shape[:2]
    ancho = max(ancho_v, 820)

    # Centrar cuadro si fuera más angosto que la barra mínima
    if ancho_v < ancho:
        pad_izq = (ancho - ancho_v) // 2
        pad_der = ancho - ancho_v - pad_izq
        frame_mostrado = cv2.copyMakeBorder(
            frame_bgr, 0, 0, pad_izq, pad_der, cv2.BORDER_CONSTANT, value=(20, 20, 20)
        )
    else:
        frame_mostrado = frame_bgr

    barra_sup = np.full((64, ancho, 3), (28, 30, 36), dtype=np.uint8)
    barra_tiempo = np.full((14, ancho, 3), (45, 48, 56), dtype=np.uint8)
    barra_inf = np.full((58, ancho, 3), (24, 26, 32), dtype=np.uint8)

    n_agarrar = sum(1 for _, ev in eventos if ev == "agarrar")
    n_soltar = sum(1 for _, ev in eventos if ev == "soltar")
    estado_txt = "PLAY" if en_reproduccion else "PAUSA"
    seg = cuadro_idx / max(fps, 1e-6)
    ultimo_cuadro = max(0, total_cuadros - 1)

    cv2.putText(
        barra_sup,
        f"Cuadro: {cuadro_idx} / {ultimo_cuadro}  (total: {total_cuadros}) | {seg:.2f}s | [{estado_txt}]",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        barra_sup,
        f"agarrar: {n_agarrar}   |   soltar: {n_soltar}   |   Total marcados: {len(eventos)}",
        (14, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (130, 230, 170),
        1,
        cv2.LINE_AA,
    )

    evento_actual = next((ev for c, ev in eventos if c == cuadro_idx), None)
    if evento_actual is not None:
        color_badge = (60, 180, 75) if evento_actual == "agarrar" else (40, 145, 245)
        cv2.rectangle(barra_sup, (ancho - 280, 10), (ancho - 14, 52), color_badge, -1)
        cv2.putText(
            barra_sup,
            f"MARCADO: {evento_actual.upper()}",
            (ancho - 266, 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    elif eventos:
        ult_c, ult_e = eventos[-1]
        cv2.putText(
            barra_sup,
            f"Ultimo: #{ult_c} {ult_e}",
            (ancho - 245, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (190, 200, 215),
            1,
            cv2.LINE_AA,
        )

    # Barra de progreso con marcas de eventos (verde=agarrar, naranja=soltar)
    if total_cuadros > 1:
        for c_ev, tipo_ev in eventos:
            x_ev = int(round((c_ev / float(total_cuadros - 1)) * (ancho - 1)))
            color_ev = (70, 220, 90) if tipo_ev == "agarrar" else (40, 165, 255)
            cv2.line(barra_tiempo, (x_ev, 0), (x_ev, 13), color_ev, 2)
        x_cur = int(round((cuadro_idx / float(total_cuadros - 1)) * (ancho - 1)))
        cv2.line(barra_tiempo, (x_cur, 0), (x_cur, 13), (255, 255, 255), 2)

    # Barra inferior fija con atajos de teclado
    cv2.putText(
        barra_inf,
        "ESPACIO: Pausa/Play | D: +1 cuadro | F: +10 cuadros | A: -1 cuadro | S: -10 cuadros",
        (14, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (225, 230, 238),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        barra_inf,
        "1: Marcar AGARRAR   | 2: Marcar SOLTAR | Z: Borrar ultimo | Q: Guardar CSV y salir",
        (14, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (165, 215, 255),
        1,
        cv2.LINE_AA,
    )

    return np.vstack([barra_sup, frame_mostrado, barra_tiempo, barra_inf])


def ejecutar_anotador(ruta_video: Path, ruta_salida: Path) -> None:
    """Abre la ventana interactiva de anotación y guarda el CSV al terminar."""
    eventos = cargar_eventos_existentes(ruta_salida)
    visor = VisorVideo(ruta_video)
    if visor.total_cuadros <= 0:
        visor.cerrar()
        raise RuntimeError(f"El video no contiene cuadros legibles: {ruta_video}")

    cuadro_idx = 0
    en_reproduccion = False
    espera_ms = max(1, int(round(1000.0 / visor.fps)))

    cv2.namedWindow(NOMBRE_VENTANA, cv2.WINDOW_NORMAL)
    try:
        while True:
            frame = visor.obtener_cuadro(cuadro_idx)
            if frame is None:
                en_reproduccion = False
                cuadro_idx = max(0, cuadro_idx - 1)
                frame = visor.obtener_cuadro(cuadro_idx)
                if frame is None:
                    break

            lienzo = renderizar_lienzo_anotador(
                frame,
                cuadro_idx=cuadro_idx,
                total_cuadros=visor.total_cuadros,
                fps=visor.fps,
                en_reproduccion=en_reproduccion,
                eventos=eventos,
            )
            cv2.imshow(NOMBRE_VENTANA, lienzo)

            tecla = cv2.waitKey(espera_ms if en_reproduccion else 25) & 0xFF
            if cv2.getWindowProperty(NOMBRE_VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break

            if tecla == 255:
                if en_reproduccion:
                    if cuadro_idx + 1 < visor.total_cuadros:
                        cuadro_idx += 1
                    else:
                        en_reproduccion = False
                continue

            if tecla in (ord("q"), ord("Q")):
                break
            elif tecla == 32:  # ESPACIO
                en_reproduccion = not en_reproduccion
            elif tecla in (ord("d"), ord("D")):
                en_reproduccion = False
                cuadro_idx = min(visor.total_cuadros - 1, cuadro_idx + 1)
            elif tecla in (ord("f"), ord("F")):
                en_reproduccion = False
                cuadro_idx = min(visor.total_cuadros - 1, cuadro_idx + 10)
            elif tecla in (ord("a"), ord("A")):
                en_reproduccion = False
                cuadro_idx = max(0, cuadro_idx - 1)
            elif tecla in (ord("s"), ord("S")):
                en_reproduccion = False
                cuadro_idx = max(0, cuadro_idx - 10)
            elif tecla == ord("1"):
                eventos = [(c, e) for c, e in eventos if c != cuadro_idx]
                eventos.append((cuadro_idx, "agarrar"))
                print(f"[+{len(eventos)}] Cuadro {cuadro_idx}: agarrar")
            elif tecla == ord("2"):
                eventos = [(c, e) for c, e in eventos if c != cuadro_idx]
                eventos.append((cuadro_idx, "soltar"))
                print(f"[+{len(eventos)}] Cuadro {cuadro_idx}: soltar")
            elif tecla in (ord("z"), ord("Z")):
                if eventos:
                    c_borrado, e_borrado = eventos.pop()
                    print(f"[-] Borrado último evento: cuadro {c_borrado} ({e_borrado})")
                else:
                    print("[!] No hay eventos para borrar.")
    finally:
        visor.cerrar()
        cv2.destroyAllWindows()

    n_agarrar, n_soltar = guardar_eventos_anotados(eventos, ruta_salida)
    print(f"\nCSV guardado en: {ruta_salida}")
    print(
        f"Resumen: {n_agarrar} 'agarrar', {n_soltar} 'soltar' "
        f"(total: {n_agarrar + n_soltar} eventos)."
    )


def main() -> None:
    parser = construir_parser()
    args = parser.parse_args()
    ejecutar_anotador(args.video, args.salida)


if __name__ == "__main__":
    main()
