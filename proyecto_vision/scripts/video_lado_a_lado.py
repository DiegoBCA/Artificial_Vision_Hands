"""Esqueleto de script para generar comparaciones visuales lado a lado."""

from __future__ import annotations

import argparse
from pathlib import Path


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Genera un video comparativo lado a lado entre configuración base y mejorada "
            "(pendiente de implementación en fase de visualización)."
        )
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        required=True,
        help="Video o carpeta de imágenes original.",
    )
    parser.add_argument(
        "--csv-base",
        type=Path,
        required=True,
        help="Archivo puntos.csv de la ejecución base.",
    )
    parser.add_argument(
        "--csv-mejorado",
        type=Path,
        required=True,
        help="Archivo puntos.csv de la ejecución mejorada.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("salidas/comparacion.mp4"),
        help="Ruta del video de salida.",
    )
    return parser


def main() -> None:
    parser = construir_parser()
    args = parser.parse_args()
    print(
        f"Esqueleto de video lado a lado listo: entrada={args.entrada}, "
        f"salida={args.salida}."
    )


if __name__ == "__main__":
    main()
