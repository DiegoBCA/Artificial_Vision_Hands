#!/usr/bin/env python3
"""Genera video comparativo lado a lado (Base vs Sistema) y capturas de rescates/fallas."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Conexiones estándar de los 21 landmarks de MediaPipe Hands
CONEXIONES_MANO: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

DURACION_BANNER_CUADROS = 15
MAX_CAPTURAS_POR_TIPO = 4


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Genera un video MP4 comparativo lado a lado (MediaPipe Base vs Sistema Propuesto) "
            "y exporta capturas PNG de rescates exitosos y fallas del sistema."
        )
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Ruta al archivo de video original (.mp4/.mov/.avi).",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        required=True,
        help="Carpeta con puntos.csv y eventos.csv del baseline (MediaPipe Base).",
    )
    parser.add_argument(
        "--sistema-dir",
        type=Path,
        required=True,
        help="Carpeta con puntos.csv y eventos.csv del Sistema Propuesto.",
    )
    parser.add_argument(
        "--gt-eventos",
        type=Path,
        default=None,
        help="CSV opcional de verdad de terreno (cuadro,evento) para marcar aciertos.",
    )
    parser.add_argument(
        "--salida-video",
        type=Path,
        required=True,
        help="Ruta del archivo MP4 comparativo de salida.",
    )
    parser.add_argument(
        "--salida-fallas",
        type=Path,
        required=True,
        help="Carpeta donde se guardarán las capturas PNG de rescates y fallas.",
    )
    parser.add_argument(
        "--tol",
        type=int,
        default=10,
        help="Tolerancia en cuadros para considerar un evento como acierto contra GT (default: 10).",
    )
    return parser


def cargar_puntos_csv(carpeta: Path) -> dict[int, np.ndarray]:
    """Carga puntos.csv en un diccionario {cuadro: ndarray(21, 2)}."""
    ruta = carpeta / "puntos.csv"
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró puntos.csv en: {carpeta}")
    puntos: dict[int, np.ndarray] = {}
    with ruta.open("r", newline="", encoding="utf-8") as fh:
        for fila in csv.reader(fh):
            if not fila or fila[0].strip() == "cuadro":
                continue
            vals = fila[1:43]
            if len(vals) == 42 and all(v.strip() != "" for v in vals):
                puntos[int(fila[0])] = np.array(vals, dtype=np.float64).reshape(21, 2)
    return puntos


def cargar_eventos_csv(ruta_o_carpeta: Path) -> list[tuple[int, str]]:
    """Carga eventos desde eventos.csv o desde un archivo CSV directo."""
    ruta = (
        ruta_o_carpeta / "eventos.csv"
        if ruta_o_carpeta.is_dir()
        else ruta_o_carpeta
    )
    eventos: list[tuple[int, str]] = []
    if not ruta.is_file():
        return eventos
    with ruta.open("r", newline="", encoding="utf-8") as fh:
        for fila in csv.reader(fh):
            if len(fila) >= 2 and fila[0].strip().lstrip("-").isdigit():
                eventos.append((int(fila[0]), fila[1].strip().lower()))
    eventos.sort(key=lambda item: item[0])
    return eventos


def evaluar_aciertos_eventos(
    pred: list[tuple[int, str]],
    gt: Optional[list[tuple[int, str]]],
    tol: int,
) -> tuple[dict[tuple[int, str], bool], list[tuple[int, str]]]:
    """Empareja eventos 1-a-1 con GT; retorna mapa de aciertos y lista de FN en GT."""
    if gt is None:
        return {}, []
    aciertos: dict[tuple[int, str], bool] = {ev: False for ev in pred}
    fn_gt: list[tuple[int, str]] = []

    for tipo in ("agarrar", "soltar"):
        g_list = sorted(c for c, e in gt if e == tipo)
        p_list = sorted(c for c, e in pred if e == tipo)
        usados: set[int] = set()
        for c_gt in g_list:
            cand = [
                (abs(c_gt - c_pr), idx)
                for idx, c_pr in enumerate(p_list)
                if idx not in usados and abs(c_gt - c_pr) <= tol
            ]
            if cand:
                _, mejor_idx = min(cand)
                usados.add(mejor_idx)
                aciertos[(p_list[mejor_idx], tipo)] = True
            else:
                fn_gt.append((c_gt, tipo))
    return aciertos, fn_gt


def dibujar_esqueleto(
    imagen: np.ndarray,
    puntos: np.ndarray,
    escala_x: float,
    escala_y: float,
    color_hueso: tuple[int, int, int],
    color_punto: tuple[int, int, int],
) -> None:
    """Dibuja los 21 landmarks y sus conexiones escalados sobre el panel."""
    h, w = imagen.shape[:2]
    pts_px = np.empty((21, 2), dtype=np.int32)
    pts_px[:, 0] = np.clip(np.round(puntos[:, 0] * escala_x), 0, w - 1).astype(np.int32)
    pts_px[:, 1] = np.clip(np.round(puntos[:, 1] * escala_y), 0, h - 1).astype(np.int32)

    for a, b in CONEXIONES_MANO:
        cv2.line(
            imagen,
            (int(pts_px[a, 0]), int(pts_px[a, 1])),
            (int(pts_px[b, 0]), int(pts_px[b, 1])),
            color_hueso,
            2,
            cv2.LINE_AA,
        )
    for idx in range(21):
        cv2.circle(
            imagen,
            (int(pts_px[idx, 0]), int(pts_px[idx, 1])),
            3,
            color_punto,
            -1,
            cv2.LINE_AA,
        )


def evento_activo_en_cuadro(
    cuadro: int, eventos: list[tuple[int, str]]
) -> Optional[tuple[int, str]]:
    """Retorna el evento más reciente dentro de la ventana de banner de 15 cuadros."""
    activos = [
        (c, ev)
        for c, ev in eventos
        if 0 <= (cuadro - c) < DURACION_BANNER_CUADROS
    ]
    return activos[-1] if activos else None


def renderizar_panel(
    frame_panel: np.ndarray,
    titulo: str,
    cuadro: int,
    total_cuadros: int,
    puntos: Optional[np.ndarray],
    escala_x: float,
    escala_y: float,
    color_hueso: tuple[int, int, int],
    color_punto: tuple[int, int, int],
    ev_activo: Optional[tuple[int, str]],
    aciertos_gt: dict[tuple[int, str], bool],
    tiene_gt: bool,
) -> np.ndarray:
    """Construye un panel individual con barra superior limpia y banner de evento."""
    lienzo_vid = frame_panel.copy()
    if puntos is not None:
        dibujar_esqueleto(
            lienzo_vid, puntos, escala_x, escala_y, color_hueso, color_punto
        )

    h, w = lienzo_vid.shape[:2]
    barra = np.full((56, w, 3), (26, 28, 34), dtype=np.uint8)

    # Título y número de cuadro
    cv2.putText(
        barra,
        f"{titulo}  |  Cuadro: {cuadro}/{max(0, total_cuadros - 1)}",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )

    # Estado de detección
    estado_txt = "MANO OK" if puntos is not None else "SIN MANO"
    estado_col = (70, 220, 100) if puntos is not None else (65, 75, 240)
    cv2.putText(
        barra,
        f"Estado: {estado_txt}",
        (12, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        estado_col,
        1,
        cv2.LINE_AA,
    )

    # Banner temporal de evento (15 cuadros)
    if ev_activo is not None:
        c_ev, tipo_ev = ev_activo
        etiqueta_ev = tipo_ev.upper()
        if tiene_gt:
            es_ok = aciertos_gt.get(ev_activo, False)
            sufijo = " [ACIERTO GT]" if es_ok else " [FP]"
            color_ban = (45, 175, 75) if es_ok else (45, 65, 220)
        else:
            sufijo = ""
            color_ban = (50, 165, 75) if tipo_ev == "agarrar" else (35, 140, 240)

        texto_ban = f"{etiqueta_ev} (#{c_ev}){sufijo}"
        cv2.rectangle(barra, (w - 295, 10), (w - 10, 48), color_ban, -1)
        cv2.putText(
            barra,
            texto_ban,
            (w - 285, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return np.vstack([barra, lienzo_vid])


def seleccionar_indices_distribuidos(
    candidatos: list[int], maximo: int
) -> list[int]:
    """Elige hasta `maximo` índices bien espaciados a lo largo de la lista ordenada."""
    unicos = sorted(set(candidatos))
    if len(unicos) <= maximo:
        return unicos
    pos = np.linspace(0, len(unicos) - 1, maximo).round().astype(int)
    return [unicos[int(i)] for i in pos]


def guardar_captura_con_titulo(
    imagen_lado: np.ndarray, titulo: str, ruta_png: Path, color_titulo: tuple[int, int, int]
) -> None:
    """Agrega un encabezado limpio y guarda la captura PNG para el reporte IEEE."""
    w = imagen_lado.shape[1]
    enc = np.full((42, w, 3), (18, 20, 26), dtype=np.uint8)
    cv2.putText(
        enc,
        titulo,
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color_titulo,
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(ruta_png), np.vstack([enc, imagen_lado]))


def generar_comparacion(args: argparse.Namespace) -> None:
    if not args.video.is_file():
        raise FileNotFoundError(f"No se encontró el video: {args.video}")

    pts_base = cargar_puntos_csv(args.base_dir)
    pts_sis = cargar_puntos_csv(args.sistema_dir)
    ev_base = cargar_eventos_csv(args.base_dir)
    ev_sis = cargar_eventos_csv(args.sistema_dir)
    gt_ev = cargar_eventos_csv(args.gt_eventos) if args.gt_eventos else None

    aciertos_base, _ = evaluar_aciertos_eventos(ev_base, gt_ev, args.tol)
    aciertos_sis, fn_sis_gt = evaluar_aciertos_eventos(ev_sis, gt_ev, args.tol)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise IOError(f"No se pudo abrir el video: {args.video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0.0:
        fps = 30.0
    total_cuadros = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Escalar cada panel a máx 640 px de ancho para MP4 lado a lado ágil y legible
    if w_orig > 640:
        w_pan = 640
        h_pan = int(round(h_orig * (640.0 / float(w_orig))))
        h_pan -= h_pan % 2
    else:
        w_pan = w_orig - (w_orig % 2)
        h_pan = h_orig - (h_orig % 2)

    escala_x = w_pan / float(max(w_orig, 1))
    escala_y = h_pan / float(max(h_orig, 1))

    # Pre-seleccionar cuadros de rescate exitoso y fallas del sistema
    n_ref = max(
        total_cuadros,
        (max(pts_base) + 1) if pts_base else 0,
        (max(pts_sis) + 1) if pts_sis else 0,
    )
    cand_rescates = [
        c for c in range(n_ref) if (c not in pts_base) and (c in pts_sis)
    ]
    motivos_falla: dict[int, str] = {}
    for c in range(n_ref):
        if c not in pts_sis:
            motivos_falla[c] = "Sistema: SIN MANO"
    for c_fn, tipo_fn in fn_sis_gt:
        motivos_falla[c_fn] = f"Evento omitido ({tipo_fn})"
    for ev_fp, ok_fp in aciertos_sis.items():
        if not ok_fp:
            motivos_falla[ev_fp[0]] = f"Falso positivo ({ev_fp[1]})"

    rescates_sel = set(seleccionar_indices_distribuidos(cand_rescates, MAX_CAPTURAS_POR_TIPO))
    fallas_sel = set(
        seleccionar_indices_distribuidos(list(motivos_falla.keys()), MAX_CAPTURAS_POR_TIPO)
    )

    args.salida_video.parent.mkdir(parents=True, exist_ok=True)
    args.salida_fallas.mkdir(parents=True, exist_ok=True)

    w_out = w_pan * 2 + 4
    h_out = h_pan + 56
    writer = cv2.VideoWriter(
        str(args.salida_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w_out, h_out),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"No se pudo crear el video de salida: {args.salida_video}")

    separador = np.full((h_out, 4, 3), (85, 90, 100), dtype=np.uint8)
    guardados_rescate = 0
    guardados_falla = 0
    cuadro = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            panel_base_img = (
                cv2.resize(frame, (w_pan, h_pan), interpolation=cv2.INTER_AREA)
                if (w_pan != w_orig or h_pan != h_orig)
                else frame
            )

            pan_izq = renderizar_panel(
                panel_base_img,
                titulo="MediaPipe Base",
                cuadro=cuadro,
                total_cuadros=n_ref,
                puntos=pts_base.get(cuadro),
                escala_x=escala_x,
                escala_y=escala_y,
                color_hueso=(0, 130, 255),
                color_punto=(40, 40, 245),
                ev_activo=evento_activo_en_cuadro(cuadro, ev_base),
                aciertos_gt=aciertos_base,
                tiene_gt=gt_ev is not None,
            )
            pan_der = renderizar_panel(
                panel_base_img,
                titulo="Sistema Propuesto",
                cuadro=cuadro,
                total_cuadros=n_ref,
                puntos=pts_sis.get(cuadro),
                escala_x=escala_x,
                escala_y=escala_y,
                color_hueso=(80, 225, 90),
                color_punto=(240, 220, 60),
                ev_activo=evento_activo_en_cuadro(cuadro, ev_sis),
                aciertos_gt=aciertos_sis,
                tiene_gt=gt_ev is not None,
            )

            combinado = np.hstack([pan_izq, separador, pan_der])
            writer.write(combinado)

            if cuadro in rescates_sel:
                guardados_rescate += 1
                guardar_captura_con_titulo(
                    combinado,
                    f"Rescate exitoso #{guardados_rescate} - Cuadro {cuadro} (Base: SIN MANO | Sistema: MANO OK)",
                    args.salida_fallas / f"rescate_{guardados_rescate:02d}_cuadro_{cuadro:04d}.png",
                    color_titulo=(110, 235, 130),
                )
            if cuadro in fallas_sel:
                guardados_falla += 1
                motivo = motivos_falla.get(cuadro, "Falla")
                guardar_captura_con_titulo(
                    combinado,
                    f"Falla del sistema #{guardados_falla} - Cuadro {cuadro} ({motivo})",
                    args.salida_fallas / f"falla_{guardados_falla:02d}_cuadro_{cuadro:04d}.png",
                    color_titulo=(90, 120, 255),
                )

            cuadro += 1
    finally:
        cap.release()
        writer.release()

    print(f"Video comparativo generado: {args.salida_video} ({cuadro} cuadros, {fps:.2f} fps)")
    print(
        f"Capturas exportadas en {args.salida_fallas}: "
        f"{guardados_rescate} rescates exitosos, {guardados_falla} fallas del sistema."
    )


def main() -> None:
    parser = construir_parser()
    args = parser.parse_args()
    generar_comparacion(args)


if __name__ == "__main__":
    main()
