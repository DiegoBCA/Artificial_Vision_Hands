#!/usr/bin/env python3
"""Empaqueta entrega_final_vision.zip excluyendo DexYCB, .venv y archivos temporales."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
NOMBRES_PROPIOS = ("1_normal", "2_poca_luz", "3_rapido")
DIRECTORIOS_EXCLUIDOS = {
    ".venv",
    "__pycache__",
    ".git",
    "dexycb",
    "prueba_rapida",
    "pred",
    "respaldo_gt_raw",
}


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Genera entrega_final_vision.zip con código, modelo, videos propios, "
            "GT, CSVs de salida, video lado a lado y documentos finales (PDF/PPTX)."
        )
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=RAIZ / "entrega_final_vision.zip",
        help="Ruta del archivo .zip de salida (default: entrega_final_vision.zip).",
    )
    return parser


def _es_excluido(ruta: Path) -> bool:
    for parte in ruta.parts:
        if parte in DIRECTORIOS_EXCLUIDOS or parte.startswith("_tmp_"):
            return True
    if ruta.name in {".DS_Store", ".gitkeep"} or ruta.suffix == ".pyc":
        return True
    return False


def _agregar_si_existe(
    zf: zipfile.ZipFile,
    ruta_abs: Path,
    agregados: list[str],
    faltantes: list[str],
    obligatorio: bool = True,
) -> None:
    if not ruta_abs.is_file():
        if obligatorio:
            faltantes.append(str(ruta_abs.relative_to(RAIZ)))
        return
    if _es_excluido(ruta_abs):
        return
    arcname = str(ruta_abs.relative_to(RAIZ))
    zf.write(ruta_abs, arcname=arcname)
    agregados.append(arcname)


def _agregar_carpeta_codigo(
    zf: zipfile.ZipFile, carpeta: Path, agregados: list[str]
) -> None:
    if not carpeta.is_dir():
        return
    for ruta in sorted(carpeta.rglob("*")):
        if ruta.is_file() and not _es_excluido(ruta):
            arcname = str(ruta.relative_to(RAIZ))
            zf.write(ruta, arcname=arcname)
            agregados.append(arcname)


def empaquetar(ruta_zip: Path) -> None:
    agregados: list[str] = []
    faltantes: list[str] = []
    documentos_pendientes: list[str] = []

    ruta_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        ruta_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        # 1. Código principal, modelo y documentación
        for rel in (
            "correr.py",
            "requirements.txt",
            "LEEME.md",
            "modelos/hand_landmarker.task",
        ):
            _agregar_si_existe(zf, RAIZ / rel, agregados, faltantes, obligatorio=True)

        _agregar_carpeta_codigo(zf, RAIZ / "src", agregados)
        _agregar_carpeta_codigo(zf, RAIZ / "scripts", agregados)

        # 2. Videos propios, GT y sus CSVs de salida (puntos.csv, eventos.csv)
        for nombre in NOMBRES_PROPIOS:
            _agregar_si_existe(
                zf,
                RAIZ / "datos" / "videos_propios" / f"{nombre}.mp4",
                agregados,
                faltantes,
                obligatorio=True,
            )
            _agregar_si_existe(
                zf,
                RAIZ / "datos" / "videos_propios" / f"{nombre}_gt.csv",
                agregados,
                faltantes,
                obligatorio=True,
            )
            for variante in ("base", "sistema"):
                for csv_nom in ("puntos.csv", "eventos.csv"):
                    _agregar_si_existe(
                        zf,
                        RAIZ / "salidas" / "propios" / nombre / variante / csv_nom,
                        agregados,
                        faltantes,
                        obligatorio=True,
                    )

        # Tablas resumen de propios y ablación (si existen)
        for rel_opt in (
            "salidas/propios/resultados_propios.csv",
            "salidas/propios/tabla_propios_ieee.tex",
            "salidas/ablacion/resultados_ablacion.csv",
            "salidas/ablacion/tabla_ablacion_ieee.tex",
            "salidas/ablacion/grafica_ablacion.png",
        ):
            _agregar_si_existe(zf, RAIZ / rel_opt, agregados, faltantes, obligatorio=False)

        # 3. Video lado a lado entregable
        _agregar_si_existe(
            zf,
            RAIZ / "salidas" / "video_lado_a_lado.mp4",
            agregados,
            faltantes,
            obligatorio=True,
        )

        # 4. Documentos finales en la raíz (reporte IEEE y presentación)
        reporte = RAIZ / "reporte_ieee.pdf"
        if reporte.is_file():
            _agregar_si_existe(zf, reporte, agregados, faltantes, obligatorio=False)
        else:
            documentos_pendientes.append("reporte_ieee.pdf")

        pres_encontrada = False
        for pres_nom in ("presentacion.pdf", "presentacion.pptx"):
            ruta_pres = RAIZ / pres_nom
            if ruta_pres.is_file():
                _agregar_si_existe(zf, ruta_pres, agregados, faltantes, obligatorio=False)
                pres_encontrada = True
        if not pres_encontrada:
            documentos_pendientes.append("presentacion.pdf (o presentacion.pptx)")

    tam_mb = ruta_zip.stat().st_size / (1024.0 * 1024.0)
    print(f"Paquete generado: {ruta_zip} ({tam_mb:.2f} MB, {len(agregados)} archivos)")
    if faltantes:
        print("\n[AVISO] Archivos esperados no encontrados (no se incluyeron):")
        for f in faltantes:
            print(f"  - {f}")
    if documentos_pendientes:
        print("\n[PENDIENTE] Coloca estos documentos en la raíz y vuelve a correr empaquetar_zip.py:")
        for d in documentos_pendientes:
            print(f"  - {d}")


def main() -> None:
    parser = construir_parser()
    args = parser.parse_args()
    empaquetar(args.salida)


if __name__ == "__main__":
    main()
