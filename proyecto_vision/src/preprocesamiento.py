"""Preprocesamiento fotométrico y de nitidez previo a la detección de manos."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

MODOS_PREPROC = ("ninguno", "global", "condicional")
UMBRAL_BRILLO_L = 85.0
UMBRAL_NITIDEZ_LAPLACIANO = 60.0
GAMMA_MIN = 0.45
GAMMA_MAX = 0.85

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def medir_brillo_lab(frame_bgr: np.ndarray) -> tuple[float, np.ndarray]:
    """Convierte a CIELAB y devuelve el brillo medio del canal L (0-255) y la matriz LAB."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    brillo_medio = float(np.mean(lab[:, :, 0]))
    return brillo_medio, lab


def medir_nitidez_laplaciano(frame_bgr: np.ndarray) -> float:
    """Mide la nitidez mediante la varianza del Laplaciano en escala de grises."""
    gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gris, cv2.CV_64F).var())


def calcular_gamma_adaptativo(brillo_medio: float) -> float:
    """Calcula un exponente gamma acotado en [0.45, 0.85] según la oscuridad del cuadro."""
    gamma = GAMMA_MIN + (brillo_medio / UMBRAL_BRILLO_L) * (GAMMA_MAX - GAMMA_MIN)
    return float(np.clip(gamma, GAMMA_MIN, GAMMA_MAX))


def aplicar_realce_canal_l(
    lab: np.ndarray, gamma: Optional[float] = None
) -> np.ndarray:
    """Aplica corrección gamma opcional y CLAHE únicamente sobre el canal L de CIELAB."""
    l_chan, a_chan, b_chan = cv2.split(lab)
    if gamma is not None:
        lut = np.clip(
            np.round(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0),
            0,
            255,
        ).astype(np.uint8)
        l_chan = cv2.LUT(l_chan, lut)

    l_ecualizado = _CLAHE.apply(l_chan)
    lab_mejorado = cv2.merge((l_ecualizado, a_chan, b_chan))
    return cv2.cvtColor(lab_mejorado, cv2.COLOR_LAB2BGR)


def aplicar_unsharp_mask(
    frame_bgr: np.ndarray, sigma: float = 1.5, peso: float = 0.35
) -> np.ndarray:
    """Aplica unsharp masking suave para mitigar desenfoque de movimiento sin amplificar ruido."""
    suave = cv2.GaussianBlur(frame_bgr, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(frame_bgr, 1.0 + peso, suave, -peso, 0)


def preprocesar_cuadro(
    frame_bgr: np.ndarray,
    modo: str = "condicional",
    umbral_brillo: float = UMBRAL_BRILLO_L,
    umbral_nitidez: float = UMBRAL_NITIDEZ_LAPLACIANO,
) -> np.ndarray:
    """Aplica preprocesamiento fotométrico y de nitidez a un cuadro BGR.

    - ``ninguno``: devuelve el cuadro sin cambios.
    - ``global``: aplica CLAHE en canal L y unsharp masking a todos los cuadros.
    - ``condicional``: aplica gamma adaptativo + CLAHE en canal L solo si el brillo
      medio L < 85, y unsharp masking solo si la varianza del Laplaciano < 60.
    """
    if modo not in MODOS_PREPROC:
        raise ValueError(
            f"Modo de preprocesamiento inválido: '{modo}'. "
            f"Opciones válidas: {MODOS_PREPROC}."
        )

    if modo == "ninguno":
        return frame_bgr

    if modo == "global":
        _, lab = medir_brillo_lab(frame_bgr)
        realzado = aplicar_realce_canal_l(lab, gamma=None)
        return aplicar_unsharp_mask(realzado)

    brillo, lab = medir_brillo_lab(frame_bgr)
    resultado = frame_bgr
    if brillo < umbral_brillo:
        gamma = calcular_gamma_adaptativo(brillo)
        resultado = aplicar_realce_canal_l(lab, gamma=gamma)

    nitidez = medir_nitidez_laplaciano(resultado)
    if nitidez < umbral_nitidez:
        resultado = aplicar_unsharp_mask(resultado)

    return resultado
