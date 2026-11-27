"""Esqueleto de script para ejecutar estudios de ablación sobre secuencias."""

from __future__ import annotations

import argparse
from pathlib import Path


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Ejecuta la matriz de ablaciones de correr.py "
            "(pendiente de implementación en fase de evaluación)."
        )
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        required=True,
        help="Carpeta de secuencia o video de evaluación.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("salidas/ablaciones"),
        help="Carpeta raíz donde almacenar resultados por configuración.",
    )
    return parser


def main() -> None:
    parser = construir_parser()
    args = parser.parse_args()
    print(
        f"Esqueleto de ablaciones listo para entrada={args.entrada} "
        f"y salida={args.salida}."
    )


if __name__ == "__main__":
    main()
