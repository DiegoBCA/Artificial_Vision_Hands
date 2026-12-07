#!/usr/bin/env python3
"""Ejecuta ablaciones en DexYCB y evaluación en videos propios con el evaluador oficial."""

from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_CORRER = RAIZ_PROYECTO / "correr.py"
EVALUADOR_DEFAULT = Path("/Users/diegobedol/Downloads/evaluador_proyecto/evaluar.py")

CONFIGS_ABLACION: list[tuple[str, str, list[str]]] = [
    (
        "0_base_mediapipe",
        "MediaPipe Base",
        ["--modo-base"],
    ),
    (
        "1_neg_preproc_global",
        "Neg. 1: Preproc. global",
        [
            "--preproc",
            "global",
            "--sin-roi",
            "--sin-tracking",
            "--suavizado",
            "ninguno",
            "--eventos",
            "simple",
        ],
    ),
    (
        "2_preproc_condicional",
        "+ Preproc. condicional",
        [
            "--preproc",
            "condicional",
            "--sin-roi",
            "--sin-tracking",
            "--suavizado",
            "ninguno",
            "--eventos",
            "simple",
        ],
    ),
    (
        "3_mas_roi_piel",
        "+ ROI 1:1 y rescate piel",
        [
            "--preproc",
            "condicional",
            "--sin-tracking",
            "--suavizado",
            "ninguno",
            "--eventos",
            "simple",
        ],
    ),
    (
        "4_neg_suavizado_causal",
        "Neg. 2: Suavizado causal",
        [
            "--preproc",
            "condicional",
            "--suavizado",
            "causal",
            "--eventos",
            "simple",
        ],
    ),
    (
        "5_mas_tracking_savgol",
        "+ LK/Kalman y SavGol",
        [
            "--preproc",
            "condicional",
            "--suavizado",
            "savgol",
            "--eventos",
            "simple",
        ],
    ),
    (
        "6_sistema_completo",
        "Sistema completo (+ Difuso)",
        [],
    ),
]

VIDEOS_PROPIOS: list[tuple[str, str]] = [
    ("1_normal", "Normal"),
    ("2_poca_luz", "Poca luz"),
    ("3_rapido", "Movimiento rápido"),
]


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta la matriz de ablaciones sobre DexYCB o la evaluación sobre "
            "videos propios usando el evaluador oficial y genera CSV, LaTeX IEEE y gráficas."
        )
    )
    parser.add_argument(
        "--modo",
        required=True,
        choices=("dexycb", "propios"),
        help="Modo de evaluación: 'dexycb' (7 configuraciones) o 'propios' (3 videos).",
    )
    parser.add_argument(
        "--evaluador",
        type=Path,
        default=EVALUADOR_DEFAULT,
        help=f"Ruta a evaluar.py oficial (default: {EVALUADOR_DEFAULT}).",
    )
    parser.add_argument(
        "--datos",
        type=Path,
        default=None,
        help="Carpeta raíz de datos (default: datos/dexycb o datos/videos_propios).",
    )
    parser.add_argument(
        "--sujeto",
        type=str,
        default="20200709-subject-01",
        help="Sujeto de DexYCB a evaluar (default: 20200709-subject-01).",
    )
    parser.add_argument(
        "--secuencias",
        type=int,
        default=20,
        help="Número de secuencias de DexYCB (0 = todas; default: 20).",
    )
    parser.add_argument(
        "--camaras",
        type=str,
        default="0,1,2,3,4,5,6,7",
        help="Índices de cámaras de DexYCB separados por coma (default: 0,1,2,3,4,5,6,7).",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=None,
        help="Carpeta de salida (default: salidas/ablacion o salidas/propios).",
    )
    parser.add_argument(
        "--omitir-existentes",
        action="store_true",
        help="Omite la inferencia si ya existen predicciones guardadas para esa configuración.",
    )
    return parser


def _env_limpio() -> dict[str, str]:
    env = os.environ.copy()
    mpl_dir = Path("/tmp/mplconfig")
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env.setdefault("MPLCONFIGDIR", str(mpl_dir))
    return env


def _ejecutar_cmd(cmd: list[str], descripcion: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=_env_limpio(),
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Falló {descripcion} (código {proc.returncode}).\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout, dt


def _tiene_predicciones_dexycb(carpeta_pred: Path, sujeto: str) -> bool:
    raiz = carpeta_pred / sujeto
    if not raiz.is_dir():
        return False
    return any(raiz.rglob("puntos.csv"))


def _parsear_fila_dos_cols(texto: str, etiqueta: str) -> tuple[float, float]:
    patron = re.compile(
        rf"^{re.escape(etiqueta)}\s+([-\d.nanNaN]+)\s+([-\d.nanNaN]+)\s*$",
        re.MULTILINE,
    )
    m = patron.search(texto)
    if not m:
        raise ValueError(
            f"No se pudo parsear '{etiqueta}' en la salida del evaluador:\n{texto}"
        )
    return float(m.group(1)), float(m.group(2))


def _parsear_tp_fp_fn(texto: str) -> tuple[str, str]:
    patron = re.compile(
        r"^Agarres TP / FP / FN\s+(\S+)\s+(\S+)\s*$",
        re.MULTILINE,
    )
    m = patron.search(texto)
    if not m:
        return ("-", "-")
    return m.group(1), m.group(2)


def parsear_salida_dexycb(texto: str) -> dict[str, object]:
    """Extrae las métricas de MediaPipe (base) y Equipo de `evaluar.py dexycb`."""
    det_b, det_e = _parsear_fila_dos_cols(texto, "Tasa de deteccion (%)")
    pck_b, pck_e = _parsear_fila_dos_cols(texto, "PCK@10px (%)")
    acel_b, acel_e = _parsear_fila_dos_cols(texto, "Error de aceleracion (px/c2)")
    f1_b, f1_e = _parsear_fila_dos_cols(texto, "F1 de agarres (%)")
    est_b, est_e = _parsear_fila_dos_cols(texto, "Estabilidad (0-1)")
    o1_b, o1_e = _parsear_fila_dos_cols(texto, "Objetivo 1 (0-1)")
    pt_b, pt_e = _parsear_fila_dos_cols(texto, "PUNTAJE (0-100)")
    tpfp_b, tpfp_e = _parsear_tp_fp_fn(texto)

    return {
        "base": {
            "det": det_b,
            "pck": pck_b,
            "acel": acel_b,
            "f1": f1_b,
            "tp_fp_fn": tpfp_b,
            "estabilidad": est_b,
            "objetivo1": o1_b,
            "puntaje": pt_b,
        },
        "equipo": {
            "det": det_e,
            "pck": pck_e,
            "acel": acel_e,
            "f1": f1_e,
            "tp_fp_fn": tpfp_e,
            "estabilidad": est_e,
            "objetivo1": o1_e,
            "puntaje": pt_e,
        },
    }


def parsear_salida_propio(texto: str) -> dict[str, dict[str, float]]:
    """Extrae las métricas de `evaluar.py propio` para MediaPipe y Equipo."""
    det_b, det_e = _parsear_fila_dos_cols(texto, "Cuadros con mano (%)")
    acel_b, acel_e = _parsear_fila_dos_cols(texto, "Aceleracion media (px/c2)")
    f1_b, f1_e = _parsear_fila_dos_cols(texto, "F1 agarrar+soltar (%)")
    return {
        "base": {"det": det_b, "acel": acel_b, "f1": f1_b},
        "equipo": {"det": det_e, "acel": acel_e, "f1": f1_e},
    }


def exportar_tabla_ablacion_ieee(
    filas: list[dict[str, object]], ruta_tex: Path
) -> None:
    """Genera tabla IEEE con booktabs lista para compilar en LaTeX."""
    mejor_det = max(float(f["det"]) for f in filas)
    mejor_pck = max(float(f["pck"]) for f in filas)
    mejor_acel = min(float(f["acel"]) for f in filas)
    mejor_f1 = max(float(f["f1"]) for f in filas)
    mejor_pt = max(float(f["puntaje"]) for f in filas)

    def fmt(val: float, best: float, dec: int = 2) -> str:
        txt = f"{val:.{dec}f}"
        return f"\\textbf{{{txt}}}" if abs(val - best) < 1e-6 else txt

    lineas = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Estudio de ablación en DexYCB (\texttt{20200709-subject-01}).}",
        r"\label{tab:ablacion_dexycb}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Configuración & Det. (\%) $\uparrow$ & PCK@10px (\%) $\uparrow$ & Err. Acel. (px/c$^2$) $\downarrow$ & F1 Agarres (\%) $\uparrow$ & Obj. 1 $\uparrow$ & Puntaje $\uparrow$ \\",
        r"\midrule",
    ]
    for f in filas:
        etiqueta = str(f["etiqueta"]).replace("_", r"\_").replace("%", r"\%")
        lineas.append(
            f"{etiqueta} & "
            f"{fmt(float(f['det']), mejor_det)} & "
            f"{fmt(float(f['pck']), mejor_pck)} & "
            f"{fmt(float(f['acel']), mejor_acel)} & "
            f"{fmt(float(f['f1']), mejor_f1)} & "
            f"{float(f['objetivo1']):.3f} & "
            f"{fmt(float(f['puntaje']), mejor_pt)} \\\\"
        )
    lineas.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    ruta_tex.write_text("\n".join(lineas), encoding="utf-8")


def exportar_grafica_ablacion(
    filas: list[dict[str, object]], ruta_png: Path
) -> None:
    """Genera gráfica limpia a 300 dpi resumiendo las métricas de ablación."""
    etiquetas = [str(f["etiqueta"]) for f in filas]
    x = np.arange(len(etiquetas))
    det = [float(f["det"]) for f in filas]
    pck = [float(f["pck"]) for f in filas]
    acel = [float(f["acel"]) for f in filas]
    f1 = [float(f["f1"]) for f in filas]
    puntaje = [float(f["puntaje"]) for f in filas]

    colores_bar = [
        "#6c757d"
        if "Base" in et
        else ("#d9534f" if "Neg." in et else ("#2a9d8f" if "completo" in et else "#457b9d"))
        for et in etiquetas
    ]

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=300)

    # Panel 1: Detección y PCK@10px
    ax = axes[0, 0]
    w = 0.36
    ax.bar(x - w / 2, det, width=w, label="Detección (%)", color="#457b9d")
    ax.bar(x + w / 2, pck, width=w, label="PCK@10px (%)", color="#2a9d8f")
    ax.set_title("Objetivo 1: Detección y Precisión 2D")
    ax.set_ylabel("Porcentaje (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas, rotation=24, ha="right")
    ax.legend(frameon=False)

    # Panel 2: Error de aceleración (temblor)
    ax = axes[0, 1]
    ax.bar(x, acel, color=colores_bar)
    ax.set_title("Objetivo 1: Error de Aceleración (menor es mejor)")
    ax.set_ylabel("px / cuadro²")
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas, rotation=24, ha="right")

    # Panel 3: F1 de agarres
    ax = axes[1, 0]
    ax.bar(x, f1, color=colores_bar)
    ax.set_title("Objetivo 2: F1 de Eventos de Agarre")
    ax.set_ylabel("F1 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas, rotation=24, ha="right")

    # Panel 4: Puntaje total (0-100)
    ax = axes[1, 1]
    barras = ax.bar(x, puntaje, color=colores_bar)
    ax.set_title("Puntaje Total Oficial (0-100)")
    ax.set_ylabel("Puntaje")
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas, rotation=24, ha="right")
    for b, val in zip(barras, puntaje):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            val + 0.8,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(ruta_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def correr_modo_dexycb(args: argparse.Namespace) -> None:
    datos = args.datos or (RAIZ_PROYECTO / "datos" / "dexycb")
    salida = args.salida or (RAIZ_PROYECTO / "salidas" / "ablacion")
    carpeta_pred_raiz = salida / "pred"
    salida.mkdir(parents=True, exist_ok=True)
    carpeta_pred_raiz.mkdir(parents=True, exist_ok=True)

    tiempos: dict[str, float] = {}
    for nombre, etiqueta, flags in CONFIGS_ABLACION:
        pred_dir = carpeta_pred_raiz / nombre
        if args.omitir_existentes and _tiene_predicciones_dexycb(pred_dir, args.sujeto):
            print(f"[OMITIDO] {nombre} ({etiqueta}) ya tiene predicciones en {pred_dir}")
            tiempos[nombre] = 0.0
            continue

        programa_tokens = [sys.executable, str(RUTA_CORRER), *flags]
        programa_str = " ".join(shlex.quote(tok) for tok in programa_tokens)
        cmd = [
            sys.executable,
            str(args.evaluador),
            "correr",
            "--datos",
            str(datos),
            "--sujeto",
            args.sujeto,
            "--secuencias",
            str(args.secuencias),
            "--camaras",
            str(args.camaras),
            "--programa",
            programa_str,
            "--pred",
            str(pred_dir),
        ]
        print(f"[CORRIENDO] {nombre} ({etiqueta})...")
        _, dt = _ejecutar_cmd(cmd, f"correr {nombre}")
        tiempos[nombre] = dt
        print(f"  -> completado en {dt:.1f} s")

    base_pred = carpeta_pred_raiz / "0_base_mediapipe"
    filas_res: list[dict[str, object]] = []

    for nombre, etiqueta, _ in CONFIGS_ABLACION:
        eq_pred = carpeta_pred_raiz / nombre
        cmd_eval = [
            sys.executable,
            str(args.evaluador),
            "dexycb",
            "--datos",
            str(datos),
            "--sujeto",
            args.sujeto,
            "--secuencias",
            str(args.secuencias),
            "--camaras",
            str(args.camaras),
            "--equipo",
            str(eq_pred),
            "--base",
            str(base_pred),
        ]
        out, _ = _ejecutar_cmd(cmd_eval, f"evaluar {nombre}")
        parsed = parsear_salida_dexycb(out)
        met = parsed["equipo"]
        assert isinstance(met, dict)
        filas_res.append(
            {
                "config": nombre,
                "etiqueta": etiqueta,
                "det": met["det"],
                "pck": met["pck"],
                "acel": met["acel"],
                "f1": met["f1"],
                "tp_fp_fn": met["tp_fp_fn"],
                "estabilidad": met["estabilidad"],
                "objetivo1": met["objetivo1"],
                "puntaje": met["puntaje"],
                "tiempo_seg": round(tiempos.get(nombre, 0.0), 2),
            }
        )

    ruta_csv = salida / "resultados_ablacion.csv"
    campos = [
        "config",
        "etiqueta",
        "det",
        "pck",
        "acel",
        "f1",
        "tp_fp_fn",
        "estabilidad",
        "objetivo1",
        "puntaje",
        "tiempo_seg",
    ]
    with ruta_csv.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=campos, lineterminator="\n")
        wr.writeheader()
        wr.writerows(filas_res)

    ruta_tex = salida / "tabla_ablacion_ieee.tex"
    ruta_png = salida / "grafica_ablacion.png"
    exportar_tabla_ablacion_ieee(filas_res, ruta_tex)
    exportar_grafica_ablacion(filas_res, ruta_png)

    print(f"\nAblación DexYCB completada. Archivos generados:")
    print(f"  - {ruta_csv}")
    print(f"  - {ruta_tex}")
    print(f"  - {ruta_png}")


def exportar_tabla_propios_ieee(
    filas: list[dict[str, object]], ruta_tex: Path
) -> None:
    """Genera tabla IEEE booktabs comparando MediaPipe Base vs Sistema en videos propios."""
    lineas = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Comparación en videos propios grabados con celular (30~fps, 5 agarres y 5 sueltas por video).}",
        r"\label{tab:resultados_propios}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{MediaPipe Base} & \multicolumn{3}{c}{Sistema Propuesto} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Video & Det. (\%) & Acel. (px/c$^2$) & F1 (\%) & Det. (\%) & Acel. (px/c$^2$) & F1 (\%) \\",
        r"\midrule",
    ]
    for f in filas:
        lineas.append(
            f"{f['etiqueta']} & "
            f"{float(f['base_det']):.2f} & {float(f['base_acel']):.2f} & {float(f['base_f1']):.2f} & "
            f"{float(f['sistema_det']):.2f} & {float(f['sistema_acel']):.2f} & {float(f['sistema_f1']):.2f} \\\\"
        )

    if len(filas) > 1:
        lineas.append(r"\midrule")
        lineas.append(
            f"\\textbf{{Promedio}} & "
            f"{np.mean([float(f['base_det']) for f in filas]):.2f} & "
            f"{np.mean([float(f['base_acel']) for f in filas]):.2f} & "
            f"{np.mean([float(f['base_f1']) for f in filas]):.2f} & "
            f"\\textbf{{{np.mean([float(f['sistema_det']) for f in filas]):.2f}}} & "
            f"\\textbf{{{np.mean([float(f['sistema_acel']) for f in filas]):.2f}}} & "
            f"\\textbf{{{np.mean([float(f['sistema_f1']) for f in filas]):.2f}}} \\\\"
        )

    lineas.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    ruta_tex.write_text("\n".join(lineas), encoding="utf-8")


def correr_modo_propios(args: argparse.Namespace) -> None:
    datos = args.datos or (RAIZ_PROYECTO / "datos" / "videos_propios")
    salida = args.salida or (RAIZ_PROYECTO / "salidas" / "propios")
    salida.mkdir(parents=True, exist_ok=True)

    filas: list[dict[str, object]] = []
    for nombre, etiqueta in VIDEOS_PROPIOS:
        ruta_video = datos / f"{nombre}.mp4"
        ruta_gt = datos / f"{nombre}_gt.csv"
        if not ruta_video.is_file():
            raise FileNotFoundError(f"No se encontró el video propio: {ruta_video}")
        if not ruta_gt.is_file():
            raise FileNotFoundError(
                f"No se encontró el GT de eventos para {nombre}: {ruta_gt}. "
                "Anótalo primero con scripts/anotar_eventos.py."
            )

        dir_base = salida / nombre / "base"
        dir_sistema = salida / nombre / "sistema"

        for sub_nombre, dir_out, extra_flags in [
            ("base", dir_base, ["--modo-base"]),
            ("sistema", dir_sistema, []),
        ]:
            if args.omitir_existentes and (dir_out / "puntos.csv").is_file():
                print(f"[OMITIDO] {nombre}/{sub_nombre} ya existe en {dir_out}")
                continue
            cmd = [
                sys.executable,
                str(RUTA_CORRER),
                "--entrada",
                str(ruta_video),
                "--salida",
                str(dir_out),
                *extra_flags,
            ]
            print(f"[CORRIENDO] {nombre} ({sub_nombre})...")
            _, dt = _ejecutar_cmd(cmd, f"{nombre}/{sub_nombre}")
            print(f"  -> completado en {dt:.1f} s")

        cmd_eval = [
            sys.executable,
            str(args.evaluador),
            "propio",
            "--gt",
            str(ruta_gt),
            "--equipo",
            str(dir_sistema),
            "--base",
            str(dir_base),
        ]
        out, _ = _ejecutar_cmd(cmd_eval, f"evaluar propio {nombre}")
        print(out.strip())
        m = parsear_salida_propio(out)
        filas.append(
            {
                "video": nombre,
                "etiqueta": etiqueta,
                "base_det": m["base"]["det"],
                "base_acel": m["base"]["acel"],
                "base_f1": m["base"]["f1"],
                "sistema_det": m["equipo"]["det"],
                "sistema_acel": m["equipo"]["acel"],
                "sistema_f1": m["equipo"]["f1"],
            }
        )

    ruta_csv = salida / "resultados_propios.csv"
    campos = [
        "video",
        "etiqueta",
        "base_det",
        "base_acel",
        "base_f1",
        "sistema_det",
        "sistema_acel",
        "sistema_f1",
    ]
    with ruta_csv.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=campos, lineterminator="\n")
        wr.writeheader()
        wr.writerows(filas)

    ruta_tex = salida / "tabla_propios_ieee.tex"
    exportar_tabla_propios_ieee(filas, ruta_tex)

    print(f"\nEvaluación en videos propios completada. Archivos generados:")
    print(f"  - {ruta_csv}")
    print(f"  - {ruta_tex}")


def main() -> None:
    parser = construir_parser()
    args = parser.parse_args()
    if not args.evaluador.is_file():
        raise FileNotFoundError(
            f"No se encontró el evaluador oficial en: {args.evaluador}"
        )

    if args.modo == "dexycb":
        correr_modo_dexycb(args)
    else:
        correr_modo_propios(args)


if __name__ == "__main__":
    main()
