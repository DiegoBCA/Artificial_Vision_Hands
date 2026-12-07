"""Seguimiento de manos en CPU con ROI adaptativo, rescate por piel, LK+Kalman y suavizado."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from scipy.signal import savgol_filter

from src.preprocesamiento import mejorar_para_rescate

NUM_LANDMARKS = 21
MODOS_SUAVIZADO = ("ninguno", "causal", "savgol")
TAM_ROI_ENTRADA = 320
MAX_HUECOS_CONSECUTIVOS = 5
MIN_PUNTOS_LK_VALIDOS = 12
UMBRAL_ERROR_FB_PX = 3.0


def calcular_caja_cuadrada_desde_bbox(
    x: float,
    y: float,
    w: float,
    h: float,
    ancho_img: int,
    alto_img: int,
    factor_expansion: float,
    tam_min: int = 128,
) -> tuple[int, int, int, int]:
    """Calcula una caja cuadrada centrada en el bbox, expandida y acotada a la imagen."""
    cx = x + w / 2.0
    cy = y + h / 2.0
    lado = max(int(round(max(w, h) * factor_expansion)), int(tam_min))
    lado = max(1, min(lado, int(ancho_img), int(alto_img)))

    x0 = int(round(cx - lado / 2.0))
    y0 = int(round(cy - lado / 2.0))
    x0 = max(0, min(x0, ancho_img - lado))
    y0 = max(0, min(y0, alto_img - lado))

    x1 = min(ancho_img, x0 + lado)
    y1 = min(alto_img, y0 + lado)
    return (x0, y0, x1, y1)


def calcular_caja_roi(
    puntos: np.ndarray,
    ancho_img: int,
    alto_img: int,
    factor_expansion: float = 2.2,
    tam_min: int = 128,
) -> tuple[int, int, int, int]:
    """Calcula la ROI cuadrada centrada en los 21 puntos previos de la mano."""
    x_min, y_min = np.min(puntos, axis=0)
    x_max, y_max = np.max(puntos, axis=0)
    return calcular_caja_cuadrada_desde_bbox(
        x=float(x_min),
        y=float(y_min),
        w=float(x_max - x_min),
        h=float(y_max - y_min),
        ancho_img=ancho_img,
        alto_img=alto_img,
        factor_expansion=factor_expansion,
        tam_min=tam_min,
    )


def proyectar_landmarks_desde_roi(
    landmarks_norm: np.ndarray, caja_roi: tuple[int, int, int, int]
) -> np.ndarray:
    """Proyecta coordenadas normalizadas [0, 1] de una ROI a píxeles de la imagen original."""
    x0, y0, x1, y1 = caja_roi
    ancho_roi = float(x1 - x0)
    alto_roi = float(y1 - y0)
    salida = np.empty((landmarks_norm.shape[0], 2), dtype=np.float64)
    salida[:, 0] = x0 + landmarks_norm[:, 0] * ancho_roi
    salida[:, 1] = y0 + landmarks_norm[:, 1] * alto_roi
    return salida


def validar_geometria_mano(
    puntos: np.ndarray,
    ancho_img: int,
    alto_img: int,
    min_tam_palma: float = 10.0,
    min_area: float = 10.0,
) -> bool:
    """Valida que los 21 landmarks formen una geometría de mano coherente en píxeles."""
    if puntos.shape != (NUM_LANDMARKS, 2) or not np.all(np.isfinite(puntos)):
        return False

    ancho_bb = float(np.max(puntos[:, 0]) - np.min(puntos[:, 0]))
    alto_bb = float(np.max(puntos[:, 1]) - np.min(puntos[:, 1]))
    area_bb = ancho_bb * alto_bb
    tam_palma = float(np.linalg.norm(puntos[9] - puntos[0]))

    cx = float(np.mean(puntos[:, 0]))
    cy = float(np.mean(puntos[:, 1]))
    en_rango = (-0.1 * ancho_img <= cx <= 1.1 * ancho_img) and (
        -0.1 * alto_img <= cy <= 1.1 * alto_img
    )
    return bool(en_rango and area_bb > min_area and tam_palma > min_tam_palma)


def detectar_region_piel_ycrcb(
    frame_bgr: np.ndarray, pos_predicha: Optional[np.ndarray] = None
) -> Optional[tuple[int, int, int, int]]:
    """Segmenta piel en YCrCb con limpieza morfológica y selecciona el mejor candidato."""
    alto, ancho = frame_bgr.shape[:2]
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    limite_inf = np.array([41, 133, 77], dtype=np.uint8)
    limite_sup = np.array([255, 173, 127], dtype=np.uint8)
    mascara = cv2.inRange(ycrcb, limite_inf, limite_sup)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)

    contornos, _ = cv2.findContours(
        mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    area_min = max(400.0, 0.001 * ancho * alto)
    area_max = 0.65 * ancho * alto

    candidatos: list[tuple[float, tuple[int, int, int, int], np.ndarray]] = []
    for contorno in contornos:
        area = float(cv2.contourArea(contorno))
        if not (area_min <= area <= area_max):
            continue
        bx, by, bw, bh = cv2.boundingRect(contorno)
        momentos = cv2.moments(contorno)
        if momentos["m00"] > 0:
            cx = momentos["m10"] / momentos["m00"]
            cy = momentos["m01"] / momentos["m00"]
        else:
            cx = bx + bw / 2.0
            cy = by + bh / 2.0
        candidatos.append((area, (bx, by, bw, bh), np.array([cx, cy], dtype=np.float64)))

    if not candidatos:
        return None

    if pos_predicha is not None:
        _, bbox, _ = min(
            candidatos,
            key=lambda item: float(np.linalg.norm(item[2] - pos_predicha)),
        )
        return bbox

    _, bbox, _ = max(candidatos, key=lambda item: item[0])
    return bbox


class KalmanCentroide:
    """Filtro de Kalman 2D de velocidad constante para el centroide de la mano."""

    def __init__(self) -> None:
        self._F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self._Q = np.diag([1.0, 1.0, 4.0, 4.0])
        self._R_base = np.diag([4.0, 4.0])
        self._I = np.eye(4, dtype=np.float64)
        self._x: Optional[np.ndarray] = None
        self._P: Optional[np.ndarray] = None

    @property
    def inicializado(self) -> bool:
        return self._x is not None and self._P is not None

    def reiniciar(self) -> None:
        self._x = None
        self._P = None

    def inicializar(self, centroide: np.ndarray) -> None:
        self._x = np.array(
            [float(centroide[0]), float(centroide[1]), 0.0, 0.0], dtype=np.float64
        )
        self._P = np.diag([10.0, 10.0, 25.0, 25.0])

    def predecir(self) -> Optional[np.ndarray]:
        if not self.inicializado:
            return None
        assert self._x is not None and self._P is not None
        self._x = self._F @ self._x
        self._P = self._F @ self._P @ self._F.T + self._Q
        return self._x[:2].copy()

    def actualizar(self, centroide: np.ndarray, factor_r: float = 1.0) -> np.ndarray:
        if not self.inicializado:
            self.inicializar(centroide)
            assert self._x is not None
            return self._x[:2].copy()

        assert self._x is not None and self._P is not None
        z = np.asarray(centroide, dtype=np.float64).reshape(2)
        y = z - (self._H @ self._x)
        r_mat = self._R_base * float(factor_r)
        s_mat = self._H @ self._P @ self._H.T + r_mat
        k_gain = self._P @ self._H.T @ np.linalg.inv(s_mat)
        self._x = self._x + (k_gain @ y)
        self._P = (self._I - (k_gain @ self._H)) @ self._P
        return self._x[:2].copy()


def suavizar_trayectoria(
    trayectoria: list[Optional[np.ndarray]],
    modo: str = "savgol",
    alpha_causal: float = 0.45,
) -> list[Optional[np.ndarray]]:
    """Suaviza segmentos continuos válidos de una trayectoria sin interpolar huecos."""
    if modo not in MODOS_SUAVIZADO:
        raise ValueError(
            f"Modo de suavizado inválido: '{modo}'. Opciones válidas: {MODOS_SUAVIZADO}."
        )

    salida: list[Optional[np.ndarray]] = [
        None if pts is None else np.array(pts, dtype=np.float64, copy=True)
        for pts in trayectoria
    ]
    if modo == "ninguno":
        return salida

    n = len(salida)
    idx = 0
    while idx < n:
        if salida[idx] is None:
            idx += 1
            continue

        fin = idx
        while fin < n and salida[fin] is not None:
            fin += 1

        longitud = fin - idx
        segmento = np.stack([salida[k] for k in range(idx, fin)], axis=0)

        if modo == "savgol":
            if longitud >= 5:
                suavizado = savgol_filter(
                    segmento, window_length=5, polyorder=2, axis=0
                )
                for offset in range(longitud):
                    salida[idx + offset] = suavizado[offset]
        elif modo == "causal":
            filtrado = np.empty_like(segmento)
            filtrado[0] = segmento[0]
            for t in range(1, longitud):
                filtrado[t] = (
                    alpha_causal * segmento[t]
                    + (1.0 - alpha_causal) * filtrado[t - 1]
                )
            for offset in range(longitud):
                salida[idx + offset] = filtrado[offset]

        idx = fin

    return salida


class SeguimientoManos:
    """Detector y seguidor de 21 puntos de mano usando HandLandmarker en CPU."""

    def __init__(
        self,
        modelo_path: str | Path,
        modo_base: bool = False,
        usar_tracking: bool = True,
        usar_roi: bool = True,
        usar_preproc_rescate: bool = False,
        suavizado: str = "savgol",
        base_video_mode: bool = True,
        num_manos: int = 2,
        conf_deteccion: float = 0.5,
        conf_presencia: float = 0.5,
        conf_tracking: float = 0.5,
        conf_rescate: float = 0.25,
    ) -> None:
        self.modelo_path = Path(modelo_path)
        if not self.modelo_path.is_file():
            raise FileNotFoundError(
                f"No se encontró el modelo HandLandmarker en: {self.modelo_path}"
            )
        if suavizado not in MODOS_SUAVIZADO:
            raise ValueError(
                f"Modo de suavizado inválido: '{suavizado}'. "
                f"Opciones válidas: {MODOS_SUAVIZADO}."
            )

        self.modo_base = bool(modo_base)
        self.usar_tracking = bool(usar_tracking) and not self.modo_base
        self.usar_roi = bool(usar_roi) and not self.modo_base
        self.usar_preproc_rescate = bool(usar_preproc_rescate) and not self.modo_base
        self.suavizado = str(suavizado)
        self.base_video_mode = bool(base_video_mode)
        self._num_manos = int(num_manos)
        self._ultimo_timestamp_ms: int = -1

        self._ultimos_puntos: Optional[np.ndarray] = None
        self._gris_prev: Optional[np.ndarray] = None
        self._huecos_consecutivos: int = 0
        self._kalman = KalmanCentroide()
        self.estadisticas: dict[str, int] = {
            "base": 0,
            "completo": 0,
            "roi_refinado": 0,
            "rescate_preproc": 0,
            "roi": 0,
            "rescate": 0,
            "tracking_lk": 0,
            "perdidos": 0,
        }

        self._landmarker_base: Optional[vision.HandLandmarker] = None
        self._landmarker_video: Optional[vision.HandLandmarker] = None
        self._landmarker_normal: Optional[vision.HandLandmarker] = None
        self._landmarker_rescate: Optional[vision.HandLandmarker] = None

        if self.modo_base:
            modo_base_mp = (
                vision.RunningMode.VIDEO
                if self.base_video_mode
                else vision.RunningMode.IMAGE
            )
            self._landmarker_base = self._crear_landmarker(
                running_mode=modo_base_mp,
                conf_det=conf_deteccion,
                conf_pres=conf_presencia,
                conf_track=conf_tracking,
            )
        else:
            self._landmarker_video = self._crear_landmarker(
                running_mode=vision.RunningMode.VIDEO,
                conf_det=conf_deteccion,
                conf_pres=conf_presencia,
                conf_track=conf_tracking,
            )
            if self.usar_roi or self.usar_preproc_rescate:
                self._landmarker_normal = self._crear_landmarker(
                    running_mode=vision.RunningMode.IMAGE,
                    conf_det=conf_deteccion,
                    conf_pres=conf_presencia,
                    conf_track=conf_tracking,
                )
            if self.usar_roi:
                self._landmarker_rescate = self._crear_landmarker(
                    running_mode=vision.RunningMode.IMAGE,
                    conf_det=conf_rescate,
                    conf_pres=conf_rescate,
                    conf_track=conf_rescate,
                )

    def _crear_landmarker(
        self,
        running_mode: vision.RunningMode,
        conf_det: float,
        conf_pres: float,
        conf_track: float,
    ) -> vision.HandLandmarker:
        """Crea una instancia de HandLandmarker forzada en CPU."""
        try:
            base_options = mp_python.BaseOptions(
                model_asset_path=str(self.modelo_path),
                delegate=mp_python.BaseOptions.Delegate.CPU,
            )
        except AttributeError:
            base_options = mp_python.BaseOptions(
                model_asset_path=str(self.modelo_path)
            )

        opciones = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode,
            num_hands=self._num_manos,
            min_hand_detection_confidence=conf_det,
            min_hand_presence_confidence=conf_pres,
            min_tracking_confidence=conf_track,
        )
        return vision.HandLandmarker.create_from_options(opciones)

    def __enter__(self) -> SeguimientoManos:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cerrar()

    def cerrar(self) -> None:
        """Libera todas las instancias nativas de HandLandmarker."""
        for attr in (
            "_landmarker_base",
            "_landmarker_video",
            "_landmarker_normal",
            "_landmarker_rescate",
        ):
            instancia = getattr(self, attr, None)
            if instancia is not None:
                instancia.close()
                setattr(self, attr, None)

    @staticmethod
    def _seleccionar_mano_principal(resultado) -> int:
        """Devuelve el índice de la mano con mayor puntaje de handedness."""
        num_detectadas = len(resultado.hand_landmarks)
        if not resultado.handedness:
            return 0
        return max(
            range(num_detectadas),
            key=lambda idx: (
                resultado.handedness[idx][0].score
                if idx < len(resultado.handedness) and resultado.handedness[idx]
                else 0.0
            ),
        )

    @classmethod
    def _extraer_landmarks_norm_y_score(
        cls, resultado
    ) -> tuple[Optional[np.ndarray], float]:
        """Extrae los 21 landmarks normalizados [0, 1] y el score de la mano principal."""
        if not resultado.hand_landmarks:
            return None, 0.0
        indice_mano = cls._seleccionar_mano_principal(resultado)
        mano = resultado.hand_landmarks[indice_mano]
        score = 0.0
        if (
            resultado.handedness
            and indice_mano < len(resultado.handedness)
            and resultado.handedness[indice_mano]
        ):
            score = float(resultado.handedness[indice_mano][0].score)
        return np.array([[lm.x, lm.y] for lm in mano], dtype=np.float64), score

    @classmethod
    def _extraer_landmarks_norm(cls, resultado) -> Optional[np.ndarray]:
        """Extrae los 21 landmarks normalizados [0, 1] de la mano principal."""
        lm_norm, _ = cls._extraer_landmarks_norm_y_score(resultado)
        return lm_norm

    @classmethod
    def _inferir_imagen_con_score(
        cls, landmarker: vision.HandLandmarker, imagen_bgr: np.ndarray
    ) -> tuple[Optional[np.ndarray], float]:
        """Ejecuta detección en RunningMode.IMAGE y devuelve landmarks normalizados y score."""
        frame_rgb = np.ascontiguousarray(cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        resultado = landmarker.detect(mp_image)
        return cls._extraer_landmarks_norm_y_score(resultado)

    @classmethod
    def _inferir_imagen(
        cls, landmarker: vision.HandLandmarker, imagen_bgr: np.ndarray
    ) -> Optional[np.ndarray]:
        """Ejecuta detección en RunningMode.IMAGE y devuelve landmarks normalizados."""
        lm_norm, _ = cls._inferir_imagen_con_score(landmarker, imagen_bgr)
        return lm_norm

    @classmethod
    def _inferir_en_roi(
        cls,
        landmarker: vision.HandLandmarker,
        frame_bgr: np.ndarray,
        caja_roi: tuple[int, int, int, int],
    ) -> tuple[Optional[np.ndarray], float]:
        """Recorta la ROI con padding 1:1, reescala a 320x320, infiere y proyecta a píxeles."""
        x0, y0, x1, y1 = caja_roi
        ancho_roi = x1 - x0
        alto_roi = y1 - y0
        if ancho_roi <= 0 or alto_roi <= 0:
            return None, 0.0

        recorte = frame_bgr[y0:y1, x0:x1]
        lado = max(ancho_roi, alto_roi)
        pad_izq = (lado - ancho_roi) // 2
        pad_der = lado - ancho_roi - pad_izq
        pad_arr = (lado - alto_roi) // 2
        pad_aba = lado - alto_roi - pad_arr

        if pad_izq > 0 or pad_der > 0 or pad_arr > 0 or pad_aba > 0:
            recorte_cuadrado = cv2.copyMakeBorder(
                recorte,
                pad_arr,
                pad_aba,
                pad_izq,
                pad_der,
                borderType=cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )
        else:
            recorte_cuadrado = recorte

        interpolacion = (
            cv2.INTER_CUBIC if lado < TAM_ROI_ENTRADA else cv2.INTER_AREA
        )
        recorte_320 = cv2.resize(
            recorte_cuadrado,
            (TAM_ROI_ENTRADA, TAM_ROI_ENTRADA),
            interpolation=interpolacion,
        )
        lm_norm, score = cls._inferir_imagen_con_score(landmarker, recorte_320)
        if lm_norm is None:
            return None, 0.0

        puntos = np.empty((lm_norm.shape[0], 2), dtype=np.float64)
        puntos[:, 0] = float(x0) + lm_norm[:, 0] * float(lado) - float(pad_izq)
        puntos[:, 1] = float(y0) + lm_norm[:, 1] * float(lado) - float(pad_arr)
        return puntos, score

    def _seguir_por_flujo_optico(
        self,
        gris_actual: np.ndarray,
        pos_predicha: Optional[np.ndarray],
        ancho: int,
        alto: int,
    ) -> Optional[np.ndarray]:
        """Rellena un hueco corto con PyrLK bidireccional + predicción de Kalman."""
        if (
            self._gris_prev is None
            or self._gris_prev.shape != gris_actual.shape
            or self._ultimos_puntos is None
            or self._huecos_consecutivos >= MAX_HUECOS_CONSECUTIVOS
        ):
            return None

        if pos_predicha is not None:
            centroide_prev = np.mean(self._ultimos_puntos, axis=0)
            delta_kalman = pos_predicha - centroide_prev
        else:
            delta_kalman = np.zeros(2, dtype=np.float64)

        p0 = self._ultimos_puntos.astype(np.float32).reshape(-1, 1, 2)
        p1_init = (
            (self._ultimos_puntos + delta_kalman)
            .astype(np.float32)
            .reshape(-1, 1, 2)
        )

        p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self._gris_prev,
            gris_actual,
            p0,
            p1_init,
            winSize=(21, 21),
            maxLevel=3,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
        if p1 is None or st_fwd is None:
            return None

        p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            gris_actual,
            self._gris_prev,
            p1,
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if p0_back is None or st_bwd is None:
            return None

        p0_2d = p0.reshape(-1, 2)
        p1_2d = p1.reshape(-1, 2)
        fb_err = np.linalg.norm(p0_2d - p0_back.reshape(-1, 2), axis=1)

        en_imagen = (
            np.all(np.isfinite(p1_2d), axis=1)
            & (p1_2d[:, 0] >= 0.0)
            & (p1_2d[:, 0] < float(ancho))
            & (p1_2d[:, 1] >= 0.0)
            & (p1_2d[:, 1] < float(alto))
        )
        validos = (
            (st_fwd.reshape(-1) == 1)
            & (st_bwd.reshape(-1) == 1)
            & (fb_err < UMBRAL_ERROR_FB_PX)
            & en_imagen
        )

        if int(np.sum(validos)) < MIN_PUNTOS_LK_VALIDOS:
            return None

        desp_mediano = np.median(
            (p1_2d - p0_2d)[validos].astype(np.float64), axis=0
        )
        puntos_nuevos = np.empty_like(self._ultimos_puntos, dtype=np.float64)
        puntos_nuevos[validos] = p1_2d[validos].astype(np.float64)
        if not np.all(validos):
            puntos_nuevos[~validos] = self._ultimos_puntos[~validos] + desp_mediano

        return puntos_nuevos

    def _detectar_modo_base(
        self, frame_bgr: np.ndarray, cuadro: int, fps: float
    ) -> Optional[np.ndarray]:
        """Ejecuta MediaPipe HandLandmarker estándar sin ROI, rescate ni tracking LK."""
        if self._landmarker_base is None:
            raise RuntimeError("SeguimientoManos (modo base) ya fue cerrado.")

        alto, ancho = frame_bgr.shape[:2]
        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self.base_video_mode:
            ts_calculado = int(round(cuadro * 1000.0 / max(fps, 1e-6)))
            ts_ms = max(ts_calculado, self._ultimo_timestamp_ms + 1)
            self._ultimo_timestamp_ms = ts_ms
            resultado = self._landmarker_base.detect_for_video(mp_image, ts_ms)
        else:
            resultado = self._landmarker_base.detect(mp_image)

        lm_norm = self._extraer_landmarks_norm(resultado)
        if lm_norm is None:
            self.estadisticas["perdidos"] += 1
            return None

        self.estadisticas["base"] += 1
        puntos = np.empty_like(lm_norm, dtype=np.float64)
        puntos[:, 0] = lm_norm[:, 0] * float(ancho)
        puntos[:, 1] = lm_norm[:, 1] * float(alto)
        return puntos

    def detectar(
        self, frame_bgr: np.ndarray, cuadro: int = 0, fps: float = 30.0
    ) -> Optional[np.ndarray]:
        """Detecta o sigue los 21 landmarks en píxeles de la mano principal, o None."""
        if self.modo_base:
            return self._detectar_modo_base(frame_bgr, cuadro=cuadro, fps=fps)

        if self._landmarker_video is None:
            raise RuntimeError("SeguimientoManos ya fue cerrado.")

        alto, ancho = frame_bgr.shape[:2]
        gris_actual = (
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            if self.usar_tracking
            else None
        )
        pos_pred = self._kalman.predecir()

        puntos: Optional[np.ndarray] = None
        fuente: Optional[str] = None

        # 1. Detector principal: RunningMode.VIDEO sobre cuadro completo preprocesado
        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        ts_calculado = int(round(cuadro * 1000.0 / max(fps, 1e-6)))
        ts_ms = max(ts_calculado, self._ultimo_timestamp_ms + 1)
        self._ultimo_timestamp_ms = ts_ms

        res_video = self._landmarker_video.detect_for_video(mp_image, ts_ms)
        lm_video, score_video = self._extraer_landmarks_norm_y_score(res_video)
        if lm_video is not None:
            pts_video = np.empty_like(lm_video, dtype=np.float64)
            pts_video[:, 0] = lm_video[:, 0] * float(ancho)
            pts_video[:, 1] = lm_video[:, 1] * float(alto)
            puntos = pts_video
            fuente = "completo"

            # 2. Refinamiento por ROI 1:1 únicamente cuando la mano detectada es pequeña (< 95 px)
            if self.usar_roi and self._landmarker_normal is not None:
                lado_bb = max(
                    float(np.max(pts_video[:, 0]) - np.min(pts_video[:, 0])),
                    float(np.max(pts_video[:, 1]) - np.min(pts_video[:, 1])),
                )
                if lado_bb < 95.0:
                    caja_ref = calcular_caja_roi(
                        pts_video,
                        ancho_img=ancho,
                        alto_img=alto,
                        factor_expansion=2.2,
                        tam_min=128,
                    )
                    pts_ref, score_ref = self._inferir_en_roi(
                        self._landmarker_normal, frame_bgr, caja_ref
                    )
                    if pts_ref is not None and score_ref > score_video:
                        dist_centro = float(
                            np.linalg.norm(
                                np.mean(pts_ref, axis=0) - np.mean(pts_video, axis=0)
                            )
                        )
                        if dist_centro < 20.0:
                            puntos = pts_ref
                            fuente = "roi_refinado"

        # 3. Si RunningMode.VIDEO falló y --preproc es condicional, rescatar con imagen mejorada
        frame_rescate = frame_bgr
        if (
            puntos is None
            and self.usar_preproc_rescate
            and self._landmarker_normal is not None
        ):
            frame_rescate = mejorar_para_rescate(frame_bgr, es_rgb=False)
            lm_rescate, _ = self._inferir_imagen_con_score(
                self._landmarker_normal, frame_rescate
            )
            if lm_rescate is not None:
                pts_res = np.empty_like(lm_rescate, dtype=np.float64)
                pts_res[:, 0] = lm_rescate[:, 0] * float(ancho)
                pts_res[:, 1] = lm_rescate[:, 1] * float(alto)
                puntos = pts_res
                fuente = "rescate_preproc"

        # 4. Rescate por ROI previa (1:1 en IMAGE) sobre imagen de rescate
        if (
            puntos is None
            and self.usar_roi
            and self._landmarker_normal is not None
            and self._ultimos_puntos is not None
        ):
            caja_roi = calcular_caja_roi(
                self._ultimos_puntos,
                ancho_img=ancho,
                alto_img=alto,
                factor_expansion=2.2,
                tam_min=128,
            )
            pts_roi, _ = self._inferir_en_roi(
                self._landmarker_normal, frame_rescate, caja_roi
            )
            if pts_roi is not None:
                puntos = pts_roi
                fuente = "roi"

        # 5. Rescate por segmentación de piel YCrCb + morfología + padding 1:1 + menor confianza
        if (
            puntos is None
            and self.usar_roi
            and self._landmarker_rescate is not None
        ):
            bbox_piel = detectar_region_piel_ycrcb(frame_rescate, pos_predicha=pos_pred)
            if bbox_piel is not None:
                caja_rescate = calcular_caja_cuadrada_desde_bbox(
                    *bbox_piel,
                    ancho_img=ancho,
                    alto_img=alto,
                    factor_expansion=1.8,
                    tam_min=128,
                )
                candidato, _ = self._inferir_en_roi(
                    self._landmarker_rescate, frame_rescate, caja_rescate
                )
                if candidato is not None and validar_geometria_mano(
                    candidato,
                    ancho_img=ancho,
                    alto_img=alto,
                    min_tam_palma=10.0,
                    min_area=10.0,
                ):
                    puntos = candidato
                    fuente = "rescate"

        if puntos is not None and fuente is not None:
            self.estadisticas[fuente] += 1
            self._huecos_consecutivos = 0
            self._ultimos_puntos = puntos
            self._kalman.actualizar(np.mean(puntos, axis=0), factor_r=1.0)
            if gris_actual is not None:
                self._gris_prev = gris_actual
            return puntos

        # 5. Seguimiento temporal por flujo óptico piramidal + Kalman (máx 5 cuadros)
        if self.usar_tracking and gris_actual is not None:
            puntos_lk = self._seguir_por_flujo_optico(
                gris_actual, pos_predicha=pos_pred, ancho=ancho, alto=alto
            )
            if puntos_lk is not None:
                self.estadisticas["tracking_lk"] += 1
                self._huecos_consecutivos += 1
                self._ultimos_puntos = puntos_lk
                self._kalman.actualizar(np.mean(puntos_lk, axis=0), factor_r=2.5)
                self._gris_prev = gris_actual
                return puntos_lk

        # Sin detección ni tracking posible: reiniciar estado
        self.estadisticas["perdidos"] += 1
        self._ultimos_puntos = None
        self._huecos_consecutivos = 0
        self._kalman.reiniciar()
        if gris_actual is not None:
            self._gris_prev = gris_actual
        return None
