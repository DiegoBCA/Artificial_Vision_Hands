"""Lector ligero de anotaciones DexYCB usando exclusivamente numpy.load()."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional

import numpy as np
import yaml


def _clave_orden_numerico(ruta: Path) -> list[int | str]:
    """Ordena numéricamente archivos tipo labels_000000.npz."""
    partes = re.split(r"(\d+)", ruta.stem)
    return [int(parte) if parte.isdigit() else parte.lower() for parte in partes]


def listar_archivos_labels(carpeta_camara: str | Path) -> list[Path]:
    """Lista y ordena numéricamente los archivos labels_*.npz de una cámara."""
    carpeta = Path(carpeta_camara)
    if not carpeta.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de cámara: {carpeta}")

    archivos = sorted(
        (
            ruta
            for ruta in carpeta.iterdir()
            if ruta.is_file()
            and ruta.name.startswith("labels_")
            and ruta.suffix == ".npz"
        ),
        key=_clave_orden_numerico,
    )
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos labels_*.npz en: {carpeta}"
        )
    return archivos


def leer_objeto_objetivo_meta(carpeta_camara: str | Path) -> Optional[int]:
    """Lee ycb_grasp_ind desde meta.yml en la carpeta padre si existe."""
    ruta_meta = Path(carpeta_camara).resolve().parent / "meta.yml"
    if not ruta_meta.is_file():
        return None
    with ruta_meta.open("r", encoding="utf-8") as archivo:
        meta = yaml.safe_load(archivo) or {}
    grasp_ind = meta.get("ycb_grasp_ind")
    return int(grasp_ind) if grasp_ind is not None else None


def detectar_inicio_movimiento(
    pose_y_secuencia: np.ndarray,
    objeto_idx: Optional[int] = None,
    umbral_metros: float = 0.015,
    cuadros_consecutivos: int = 2,
) -> tuple[int, Optional[int], np.ndarray]:
    """Detecta el objeto objetivo y el primer cuadro donde empieza a moverse.

    Parametros:
        pose_y_secuencia: Arreglo de forma (N, num_obj, 3, 4) con poses YCB.
        objeto_idx: Índice opcional del objeto objetivo; si es None se elige el
            objeto con mayor desplazamiento máximo en la secuencia.
        umbral_metros: Desplazamiento euclidiano mínimo (en metros) respecto a
            la posición inicial válida para considerar inicio de movimiento.
        cuadros_consecutivos: Cantidad de cuadros seguidos sobre el umbral.

    Retorna:
        (objeto_idx, cuadro_inicio, desplazamientos_objetivo)
    """
    if pose_y_secuencia.ndim != 4 or pose_y_secuencia.shape[2:] != (3, 4):
        raise ValueError(
            f"Forma inesperada de pose_y_secuencia: {pose_y_secuencia.shape}. "
            "Se esperaba (N, num_obj, 3, 4)."
        )

    num_cuadros, num_obj = pose_y_secuencia.shape[:2]
    if num_obj == 0:
        raise ValueError("La secuencia no contiene objetos en pose_y.")

    traslaciones = pose_y_secuencia[:, :, :, 3]
    desplazamientos = np.zeros((num_cuadros, num_obj), dtype=np.float64)

    for j in range(num_obj):
        normas = np.linalg.norm(traslaciones[:, j, :], axis=1)
        validos = np.flatnonzero(normas > 1e-6)
        if validos.size == 0:
            continue
        pos_ref = traslaciones[validos[0], j, :]
        distancias = np.linalg.norm(traslaciones[:, j, :] - pos_ref, axis=1)
        desplazamientos[validos, j] = distancias[validos]

    if objeto_idx is None:
        max_por_objeto = np.max(desplazamientos, axis=0)
        objeto_idx = int(np.argmax(max_por_objeto))
    elif not (0 <= objeto_idx < num_obj):
        raise IndexError(
            f"objeto_idx={objeto_idx} fuera de rango para {num_obj} objetos."
        )

    desp_obj = desplazamientos[:, objeto_idx]
    sobre_umbral = desp_obj > float(umbral_metros)

    cuadro_inicio: Optional[int] = None
    ventana = max(1, int(cuadros_consecutivos))
    for f in range(num_cuadros):
        fin = min(num_cuadros, f + ventana)
        if sobre_umbral[f] and np.all(sobre_umbral[f:fin]):
            if fin - f == ventana or num_cuadros - f < ventana:
                cuadro_inicio = int(f)
                break

    return objeto_idx, cuadro_inicio, desp_obj


def cargar_secuencia_dexycb(
    carpeta_camara: str | Path,
    objeto_idx: Optional[int] = None,
    umbral_metros: float = 0.015,
) -> dict[str, object]:
    """Carga joint_2d y pose_y de todos los labels_*.npz de una secuencia DexYCB."""
    archivos = listar_archivos_labels(carpeta_camara)

    lista_joint_2d: list[np.ndarray] = []
    lista_pose_y: list[np.ndarray] = []
    tiene_mano: list[bool] = []

    for ruta in archivos:
        with np.load(ruta) as datos:
            j2d = np.asarray(datos["joint_2d"], dtype=np.float64)
            pose_y = np.asarray(datos["pose_y"], dtype=np.float64)

        if j2d.shape != (1, 21, 2):
            raise ValueError(
                f"Forma inválida de joint_2d en {ruta}: {j2d.shape}; se esperaba (1, 21, 2)."
            )
        if pose_y.ndim != 3 or pose_y.shape[1:] != (3, 4):
            raise ValueError(
                f"Forma inválida de pose_y en {ruta}: {pose_y.shape}; se esperaba (num_obj, 3, 4)."
            )

        lista_joint_2d.append(j2d)
        lista_pose_y.append(pose_y)
        tiene_mano.append(bool(np.any(j2d >= 0)))

    joint_2d_seq = np.stack(lista_joint_2d, axis=0)
    pose_y_seq = np.stack(lista_pose_y, axis=0)
    tiene_mano_arr = np.asarray(tiene_mano, dtype=bool)

    if objeto_idx is None:
        objeto_idx = leer_objeto_objetivo_meta(carpeta_camara)

    obj_idx_resuelto, cuadro_inicio, desp_obj = detectar_inicio_movimiento(
        pose_y_seq,
        objeto_idx=objeto_idx,
        umbral_metros=umbral_metros,
    )

    return {
        "archivos": archivos,
        "num_cuadros": len(archivos),
        "joint_2d": joint_2d_seq,
        "pose_y": pose_y_seq,
        "tiene_mano": tiene_mano_arr,
        "objeto_objetivo_idx": obj_idx_resuelto,
        "cuadro_inicio_movimiento": cuadro_inicio,
        "desplazamiento_objeto": desp_obj,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspecciona anotaciones DexYCB (joint_2d y pose_y) sin dex-ycb-toolkit."
    )
    parser.add_argument(
        "--carpeta",
        required=True,
        type=Path,
        help="Ruta a datos/dexycb/<sujeto>/<secuencia>/<camara>",
    )
    parser.add_argument(
        "--objeto-idx",
        type=int,
        default=None,
        help="Índice explícito del objeto objetivo en pose_y (opcional).",
    )
    parser.add_argument(
        "--umbral-movimiento",
        type=float,
        default=0.015,
        help="Umbral de desplazamiento en metros para detectar movimiento (default: 0.015).",
    )
    args = parser.parse_args()

    res = cargar_secuencia_dexycb(
        args.carpeta,
        objeto_idx=args.objeto_idx,
        umbral_metros=args.umbral_movimiento,
    )
    joint_2d: np.ndarray = res["joint_2d"]  # type: ignore[assignment]
    pose_y: np.ndarray = res["pose_y"]  # type: ignore[assignment]
    tiene_mano: np.ndarray = res["tiene_mano"]  # type: ignore[assignment]
    desp: np.ndarray = res["desplazamiento_objeto"]  # type: ignore[assignment]

    print(f"Secuencia DexYCB: {args.carpeta}")
    print(f"Total de cuadros: {res['num_cuadros']}")
    print(f"Cuadros con mano en GT: {int(np.sum(tiene_mano))} / {res['num_cuadros']}")
    print(f"Forma joint_2d por cuadro: {joint_2d.shape[1:]}")
    print(f"Forma pose_y por cuadro:   {pose_y.shape[1:]}")
    print(f"Objeto objetivo (índice):  {res['objeto_objetivo_idx']}")
    print(f"Desplazamiento máximo (m): {float(np.max(desp)):.4f}")
    print(f"Cuadro inicio movimiento:  {res['cuadro_inicio_movimiento']}")


if __name__ == "__main__":
    main()
