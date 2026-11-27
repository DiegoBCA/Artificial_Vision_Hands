"""Detección de eventos de agarre y suelta por lógica difusa y geometría normalizada."""

from __future__ import annotations

import csv
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import savgol_filter

EVENTOS_VALIDOS = ("agarrar", "soltar")
MODOS_EVENTOS = ("difuso", "simple")

# Índices MediaPipe HandLandmarker utilizados en descriptores normalizados
_IDX_MUNECA = 0
_IDX_PULGAR_PUNTA = 4
_IDX_INDICE_MCP = 5
_IDX_INDICE_PUNTA = 8
_IDX_MEDIO_MCP = 9
_IDX_MEDIO_PUNTA = 12
_IDX_ANULAR_MCP = 13
_IDX_ANULAR_PUNTA = 16
_IDX_MENIQUE_MCP = 17
_IDX_MENIQUE_PUNTA = 20

_INDICES_PALMA = (
    _IDX_MUNECA,
    _IDX_INDICE_MCP,
    _IDX_MEDIO_MCP,
    _IDX_ANULAR_MCP,
    _IDX_MENIQUE_MCP,
)
_PUNTAS_DEDOS = (
    _IDX_INDICE_PUNTA,
    _IDX_MEDIO_PUNTA,
    _IDX_ANULAR_PUNTA,
    _IDX_MENIQUE_PUNTA,
)

# Constantes del detector sencillo (compatibilidad con baseline oficial)
_SIMPLE_V_QUIETA = 3.0
_SIMPLE_QUIETA_MIN = 4
_SIMPLE_RECORRIDO_MIN = 40.0


@dataclass(frozen=True)
class EventoMano:
    """Representa un evento discreto de agarre o suelta en un cuadro."""

    cuadro: int
    evento: str

    def __post_init__(self) -> None:
        if self.evento not in EVENTOS_VALIDOS:
            raise ValueError(
                f"Evento inválido: '{self.evento}'. Valores válidos: {EVENTOS_VALIDOS}."
            )


def membresia_trapezoidal(
    x: np.ndarray | float, a: float, b: float, c: float, d: float
) -> np.ndarray:
    """Función de pertenencia trapezoidal [a, b, c, d] en [0, 1].

    Soporta hombros abiertos con ``-np.inf`` en (a, b) o ``np.inf`` en (c, d).
    Valores no finitos (NaN) devuelven 0.0 para evitar propagación en inferencia.
    """
    arr = np.asarray(x, dtype=np.float64)
    es_escalar = arr.ndim == 0
    vals = np.atleast_1d(arr)
    mu = np.zeros_like(vals, dtype=np.float64)
    finito = np.isfinite(vals)

    # Meseta central [b, c] -> pertenencia 1.0
    en_meseta = finito & (vals >= b) & (vals <= c)
    mu[en_meseta] = 1.0

    # Rampa ascendente (a, b)
    if np.isfinite(a) and np.isfinite(b) and b > a:
        en_subida = finito & (vals > a) & (vals < b)
        mu[en_subida] = (vals[en_subida] - a) / (b - a)

    # Rampa descendente (c, d)
    if np.isfinite(c) and np.isfinite(d) and d > c:
        en_bajada = finito & (vals > c) & (vals < d)
        mu[en_bajada] = (d - vals[en_bajada]) / (d - c)

    mu = np.clip(mu, 0.0, 1.0)
    return mu[0] if es_escalar else mu


def membresia_triangular(
    x: np.ndarray | float, a: float, b: float, c: float
) -> np.ndarray:
    """Función de pertenencia triangular [a, b, c] en [0, 1]."""
    return membresia_trapezoidal(x, a, b, b, c)


def mu_mano_quieta(rapidez: np.ndarray | float) -> np.ndarray:
    """Pertenencia difusa de mano quieta en unidades invariantes (S/cuadro).

    Alta (1.0) cuando ``rapidez <= 0.04 S/cuadro`` y cae linealmente a 0.0 en
    ``0.12 S/cuadro``.
    """
    return membresia_trapezoidal(rapidez, -np.inf, -np.inf, 0.04, 0.12)


def mu_cerrando(d_cierre: np.ndarray | float) -> np.ndarray:
    """Pertenencia difusa de cierre activo de dedos (``d_cierre < 0``).

    0.0 para ``d_cierre >= -0.008`` y sube linealmente hasta 1.0 en ``-0.035``.
    """
    return membresia_trapezoidal(d_cierre, -np.inf, -np.inf, -0.035, -0.008)


def mu_abriendo(d_cierre: np.ndarray | float) -> np.ndarray:
    """Pertenencia difusa de apertura activa de dedos (``d_cierre > 0``).

    0.0 para ``d_cierre <= 0.008`` y sube linealmente hasta 1.0 en ``0.035``.
    """
    return membresia_trapezoidal(d_cierre, 0.008, 0.035, np.inf, np.inf)


def calcular_umbrales_cierre(cierre_compuesto: np.ndarray) -> tuple[float, float]:
    """Calcula umbrales adaptativos (p15, p85) con respaldos fisiológicos."""
    validos = cierre_compuesto[np.isfinite(cierre_compuesto)]
    if validos.size == 0:
        return (0.85, 1.25)

    p15 = float(np.percentile(validos, 15))
    p85 = float(np.percentile(validos, 85))

    c_cerrada = float(np.clip(p15, 0.45, 0.95))
    c_abierta = float(np.clip(p85, 1.10, 1.75))

    # Garantizar separación mínima si el video no cubre apertura completa
    if c_abierta - c_cerrada < 0.25:
        c_cerrada = min(c_cerrada, 0.85)
        c_abierta = max(c_abierta, 1.15)
    return (c_cerrada, c_abierta)


def mu_mano_cerrada(
    cierre: np.ndarray | float, c_cerrada: float, c_abierta: float
) -> np.ndarray:
    """Pertenencia difusa de mano cerrada según percentiles relativos observados."""
    span = max(c_abierta - c_cerrada, 0.25)
    return membresia_trapezoidal(
        cierre,
        -np.inf,
        -np.inf,
        c_cerrada + 0.15 * span,
        c_cerrada + 0.55 * span,
    )


def mu_mano_abierta(
    cierre: np.ndarray | float, c_cerrada: float, c_abierta: float
) -> np.ndarray:
    """Pertenencia difusa de mano abierta según percentiles relativos observados."""
    span = max(c_abierta - c_cerrada, 0.25)
    return membresia_trapezoidal(
        cierre,
        c_abierta - 0.55 * span,
        c_abierta - 0.15 * span,
        np.inf,
        np.inf,
    )


def _interpolar_huecos_cortos(serie: np.ndarray, max_hueco: int = 8) -> np.ndarray:
    """Interpola linealmente huecos NaN internos de longitud <= max_hueco."""
    out = np.array(serie, dtype=np.float64, copy=True)
    n = out.shape[0]
    if n < 3:
        return out

    def _interp_1d(vec: np.ndarray) -> np.ndarray:
        res = vec.copy()
        validos = np.flatnonzero(np.isfinite(res))
        if validos.size < 2:
            return res
        for idx in range(validos.size - 1):
            i0 = int(validos[idx])
            i1 = int(validos[idx + 1])
            hueco = i1 - i0 - 1
            if 1 <= hueco <= max_hueco:
                res[i0 + 1 : i1] = np.linspace(res[i0], res[i1], hueco + 2)[1:-1]
        return res

    if out.ndim == 1:
        return _interp_1d(out)
    for col in range(out.shape[1]):
        out[:, col] = _interp_1d(out[:, col])
    return out


def _mediana_movil(serie: np.ndarray, ventana: int = 9) -> np.ndarray:
    """Calcula mediana móvil centrada ignorando NaN."""
    n = serie.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    radio = max(0, ventana // 2)
    for t in range(n):
        if not np.isfinite(serie[t]):
            continue
        ini = max(0, t - radio)
        fin = min(n, t + radio + 1)
        tramo = serie[ini:fin]
        finitos = tramo[np.isfinite(tramo)]
        if finitos.size > 0:
            out[t] = float(np.median(finitos))
    return out


def _suavizar_savgol(
    serie: np.ndarray, ventana: int = 7, orden: int = 2
) -> np.ndarray:
    """Aplica Savitzky-Golay por segmentos finitos contiguos sin interpolar huecos."""
    out = np.array(serie, dtype=np.float64, copy=True)
    n = out.shape[0]
    es_1d = out.ndim == 1
    finitos = np.isfinite(out) if es_1d else np.all(np.isfinite(out), axis=1)

    idx = 0
    while idx < n:
        if not finitos[idx]:
            idx += 1
            continue
        fin = idx
        while fin < n and finitos[fin]:
            fin += 1
        longitud = fin - idx
        if longitud >= orden + 2:
            win = min(ventana, longitud if longitud % 2 == 1 else longitud - 1)
            if win >= orden + 2:
                out[idx:fin] = savgol_filter(
                    out[idx:fin], window_length=win, polyorder=orden, axis=0
                )
        idx = fin
    return out


def _derivada_temporal_5(serie: np.ndarray, dt_factor: float) -> np.ndarray:
    """Derivada centrada en ventana de 5 cuadros (t+2 vs t-2) por segmento finito."""
    n = serie.shape[0]
    deriv = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        if not np.isfinite(serie[t]):
            continue
        t_izq = max(0, t - 2)
        t_der = min(n - 1, t + 2)
        if np.isfinite(serie[t_izq]) and np.isfinite(serie[t_der]) and t_der > t_izq:
            deriv[t] = ((serie[t_der] - serie[t_izq]) / float(t_der - t_izq)) * dt_factor
        elif t + 1 < n and np.isfinite(serie[t + 1]):
            deriv[t] = (serie[t + 1] - serie[t]) * dt_factor
        elif t - 1 >= 0 and np.isfinite(serie[t - 1]):
            deriv[t] = (serie[t] - serie[t - 1]) * dt_factor
    return deriv


def _max_ventana(serie: np.ndarray, ini_offset: int, fin_offset: int) -> np.ndarray:
    """Máximo local sobre [t + ini_offset, t + fin_offset], 0.0 si no hay finitos."""
    n = serie.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for t in range(n):
        a = max(0, t + ini_offset)
        b = min(n, t + fin_offset + 1)
        if a < b:
            tramo = serie[a:b]
            finitos = tramo[np.isfinite(tramo)]
            if finitos.size > 0:
                out[t] = float(np.max(finitos))
    return out


def detectar_eventos_simple(
    trayectoria: list[Optional[np.ndarray]],
) -> list[EventoMano]:
    """Detector sencillo de referencia (equivalente a detector_agarre_simple.py)."""
    n = len(trayectoria)
    if n < 3:
        return []

    pts = np.full((n, 21, 2), np.nan, dtype=np.float64)
    for idx, cuadro_pts in enumerate(trayectoria):
        if cuadro_pts is not None:
            arr = np.asarray(cuadro_pts, dtype=np.float64)
            if arr.shape == (21, 2) and np.all(np.isfinite(arr)):
                pts[idx] = arr

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        centro = np.nanmean(pts, axis=1)

    for i in range(1, n):
        if np.isnan(centro[i, 0]) and not np.isnan(centro[i - 1, 0]):
            centro[i] = centro[i - 1]

    vel = np.full(n, np.nan, dtype=np.float64)
    vel[1:] = np.linalg.norm(np.diff(centro, axis=0), axis=1)
    kernel = np.ones(5, dtype=np.float64) / 5.0
    v = np.convolve(np.nan_to_num(vel, nan=0.0), kernel, mode="same")
    v[np.isnan(vel)] = np.nan

    eventos: list[EventoMano] = []
    tipo = "agarrar"
    recorrido = 0.0
    quieta = 0
    for i in range(1, n):
        if np.isnan(v[i]):
            quieta = 0
            continue
        if v[i] < _SIMPLE_V_QUIETA:
            quieta += 1
            if quieta == _SIMPLE_QUIETA_MIN and recorrido >= _SIMPLE_RECORRIDO_MIN:
                eventos.append(EventoMano(cuadro=int(i - _SIMPLE_QUIETA_MIN + 1), evento=tipo))
                tipo = "soltar" if tipo == "agarrar" else "agarrar"
                recorrido = 0.0
        else:
            quieta = 0
            recorrido += float(vel[i]) if not np.isnan(vel[i]) else 0.0

    return eventos


class DetectorEventos:
    """Detector de eventos de agarre y suelta por lógica difusa invariante a escala."""

    def __init__(
        self,
        modo: str = "difuso",
        umbral_alto: float = 0.45,
        umbral_bajo: float = 0.30,
        distancia_min_cuadros: int = 15,
        recorrido_min_s: float = 0.6,
    ) -> None:
        if modo not in MODOS_EVENTOS:
            raise ValueError(
                f"Modo de eventos inválido: '{modo}'. Opciones válidas: {MODOS_EVENTOS}."
            )
        self.modo = str(modo)
        self.umbral_alto = float(umbral_alto)
        self.umbral_bajo = float(umbral_bajo)
        self.distancia_min_cuadros = int(distancia_min_cuadros)
        self.recorrido_min_s = float(recorrido_min_s)
        self.ultimas_senales: dict[str, np.ndarray | tuple[float, float]] = {}

    def _calcular_senales(
        self, pts: np.ndarray, fps: float
    ) -> dict[str, np.ndarray | tuple[float, float]]:
        """Calcula señales geométricas normalizadas y grados difusos por cuadro."""
        n = pts.shape[0]
        dt_factor = 30.0 / max(float(fps), 1.0)
        valido = np.all(np.isfinite(pts), axis=(1, 2))

        # 1. Escala de palma S = dist(0, 9), estabilizada con mediana móvil (ventana 9)
        escala_bruta = np.full(n, np.nan, dtype=np.float64)
        escala_bruta[valido] = np.linalg.norm(
            pts[valido, _IDX_MEDIO_MCP] - pts[valido, _IDX_MUNECA], axis=1
        )
        escala_bruta[escala_bruta < 1e-3] = np.nan
        escala_s = _mediana_movil(_interpolar_huecos_cortos(escala_bruta, max_hueco=8), ventana=9)
        ok_s = valido & np.isfinite(escala_s) & (escala_s > 1e-3)

        # 2a. Apertura de pinza: min(dist(4, 8), dist(4, 12)) / S
        pinza_bruta = np.full(n, np.nan, dtype=np.float64)
        d4_8 = np.linalg.norm(pts[ok_s, _IDX_PULGAR_PUNTA] - pts[ok_s, _IDX_INDICE_PUNTA], axis=1)
        d4_12 = np.linalg.norm(pts[ok_s, _IDX_PULGAR_PUNTA] - pts[ok_s, _IDX_MEDIO_PUNTA], axis=1)
        pinza_bruta[ok_s] = np.minimum(d4_8, d4_12) / escala_s[ok_s]
        apertura_pinza = _suavizar_savgol(
            _interpolar_huecos_cortos(pinza_bruta, max_hueco=5), ventana=7, orden=2
        )

        # 2b. Flexión global de dedos: promedio dist(0, tip) / S para [8, 12, 16, 20]
        flex_bruta = np.full(n, np.nan, dtype=np.float64)
        dists_puntas = [
            np.linalg.norm(pts[ok_s, tip] - pts[ok_s, _IDX_MUNECA], axis=1)
            for tip in _PUNTAS_DEDOS
        ]
        flex_bruta[ok_s] = np.mean(np.stack(dists_puntas, axis=1), axis=1) / escala_s[ok_s]
        flexion_dedos = _suavizar_savgol(
            _interpolar_huecos_cortos(flex_bruta, max_hueco=5), ventana=7, orden=2
        )

        # 2c. Cierre compuesto y derivada temporal en ventana de 5 cuadros
        cierre_compuesto = 0.55 * apertura_pinza + 0.45 * flexion_dedos
        d_cierre = _derivada_temporal_5(cierre_compuesto, dt_factor=dt_factor)

        # 2d. Centro de palma, rapidez normalizada y recorrido acumulado (en múltiplos de S)
        centro_bruto = np.full((n, 2), np.nan, dtype=np.float64)
        centro_bruto[ok_s] = np.mean(pts[ok_s][:, _INDICES_PALMA, :], axis=1)
        centro_palma = _suavizar_savgol(
            _interpolar_huecos_cortos(centro_bruto, max_hueco=5), ventana=5, orden=2
        )

        paso_norm = np.zeros(n, dtype=np.float64)
        rapidez_bruta = np.full(n, np.nan, dtype=np.float64)
        for t in range(1, n):
            if (
                np.all(np.isfinite(centro_palma[t]))
                and np.all(np.isfinite(centro_palma[t - 1]))
                and np.isfinite(escala_s[t])
                and escala_s[t] > 1e-3
            ):
                paso = float(np.linalg.norm(centro_palma[t] - centro_palma[t - 1]) / escala_s[t])
                paso_norm[t] = paso
                rapidez_bruta[t] = paso * dt_factor
        if n > 1 and np.isfinite(rapidez_bruta[1]):
            rapidez_bruta[0] = rapidez_bruta[1]

        rapidez_palma = np.clip(
            _suavizar_savgol(rapidez_bruta, ventana=5, orden=2), 0.0, None
        )
        recorrido_acumulado = np.cumsum(paso_norm)

        # 3. Inferencia difusa
        c_cerrada, c_abierta = calcular_umbrales_cierre(cierre_compuesto)
        p_quieta = mu_mano_quieta(rapidez_palma)
        p_cerrando = mu_cerrando(d_cierre)
        p_abriendo = mu_abriendo(d_cierre)
        p_cerrada = mu_mano_cerrada(cierre_compuesto, c_cerrada, c_abierta)
        p_abierta = mu_mano_abierta(cierre_compuesto, c_cerrada, c_abierta)

        frenada = _max_ventana(p_quieta, -4, 4)
        cerrando_local = _max_ventana(p_cerrando, -6, 2)
        cerrada_local = _max_ventana(p_cerrada, -1, 4)
        abriendo_local = _max_ventana(p_abriendo, -4, 5)
        abierta_local = _max_ventana(p_abierta, 0, 7)

        delta_cierre_prev = np.zeros(n, dtype=np.float64)
        delta_apertura = np.zeros(n, dtype=np.float64)
        desp_post = np.zeros(n, dtype=np.float64)

        for t in range(n):
            # Contraste relativo previo->actual de cierre para distinguir cierre real de pausa rígida
            a_prev = max(0, t - 14)
            b_prev = max(0, t - 1)
            a_act = max(0, t - 1)
            b_act = min(n, t + 5)
            prev_vals = cierre_compuesto[a_prev:b_prev]
            act_vals = cierre_compuesto[a_act:b_act]
            prev_fin = prev_vals[np.isfinite(prev_vals)]
            act_fin = act_vals[np.isfinite(act_vals)]
            if prev_fin.size > 0 and act_fin.size > 0:
                delta_cierre_prev[t] = max(0.0, float(np.max(prev_fin) - np.min(act_fin)))

            # Contraste relativo previo->posterior de apertura
            a_pre_ap = max(0, t - 8)
            b_pre_ap = min(n, t + 2)
            a_post_ap = t
            b_post_ap = min(n, t + 12)
            pre_ap = cierre_compuesto[a_pre_ap:b_pre_ap]
            post_ap = cierre_compuesto[a_post_ap:b_post_ap]
            pre_ap_fin = pre_ap[np.isfinite(pre_ap)]
            post_ap_fin = post_ap[np.isfinite(post_ap)]
            if pre_ap_fin.size > 0 and post_ap_fin.size > 0:
                delta_apertura[t] = max(0.0, float(np.max(post_ap_fin) - np.min(pre_ap_fin)))

            # Desplazamiento posterior indicando levantamiento/traslado del objeto
            if np.all(np.isfinite(centro_palma[t])) and np.isfinite(escala_s[t]) and escala_s[t] > 1e-3:
                k_fin = min(n, t + 19)
                if t + 1 < k_fin:
                    fut = centro_palma[t + 1 : k_fin]
                    fut_ok = np.all(np.isfinite(fut), axis=1)
                    if np.any(fut_ok):
                        dists = np.linalg.norm(fut[fut_ok] - centro_palma[t], axis=1) / escala_s[t]
                        desp_post[t] = float(np.max(dists))

        mu_cierre_rel = membresia_trapezoidal(delta_cierre_prev, 0.08, 0.22, np.inf, np.inf)
        mu_apertura_rel = membresia_trapezoidal(delta_apertura, 0.08, 0.22, np.inf, np.inf)
        mu_levantamiento = membresia_trapezoidal(desp_post, 0.18, 0.45, np.inf, np.inf)

        evidencia_cierre = np.minimum(np.maximum(cerrando_local, cerrada_local), mu_cierre_rel)
        evidencia_apertura = np.minimum(np.maximum(abriendo_local, abierta_local), mu_apertura_rel)

        grado_agarrar = np.minimum(np.minimum(frenada, evidencia_cierre), mu_levantamiento)
        grado_soltar_base = np.minimum(frenada, evidencia_apertura)

        return {
            "escala_s": escala_s,
            "apertura_pinza": apertura_pinza,
            "flexion_dedos": flexion_dedos,
            "cierre_compuesto": cierre_compuesto,
            "d_cierre": d_cierre,
            "rapidez_palma": rapidez_palma,
            "recorrido_acumulado": recorrido_acumulado,
            "umbrales_cierre": (c_cerrada, c_abierta),
            "grado_agarrar": grado_agarrar,
            "grado_soltar_base": grado_soltar_base,
        }

    @staticmethod
    def _expandir_ventana(
        grados: np.ndarray, inicio: int, umbral_bajo: float, max_ancho: int = 25
    ) -> tuple[int, int]:
        """Expande la ventana activa contigua mientras grado >= umbral_bajo."""
        n = grados.shape[0]
        w_ini = inicio
        while w_ini > 0 and grados[w_ini - 1] >= umbral_bajo and (inicio - w_ini) < max_ancho // 2:
            w_ini -= 1
        w_fin = inicio
        while (
            w_fin + 1 < n
            and grados[w_fin + 1] >= umbral_bajo
            and (w_fin - w_ini + 1) < max_ancho
        ):
            w_fin += 1
        return w_ini, w_fin

    @staticmethod
    def _alinear_agarrar(
        w_ini: int,
        w_fin: int,
        rapidez_palma: np.ndarray,
        cierre_compuesto: np.ndarray,
        d_cierre: np.ndarray,
        n_total: int,
    ) -> int:
        """Alinea el evento agarrar al fin del valle de velocidad / inicio de levantamiento."""
        tramo_vel = rapidez_palma[w_ini : w_fin + 1]
        if np.any(np.isfinite(tramo_vel)):
            vel_seg = np.where(np.isfinite(tramo_vel), tramo_vel, np.inf)
            rel_min = int(np.argmin(vel_seg))
            t_min_vel = w_ini + rel_min
            vel_min = float(vel_seg[rel_min])

            t_fin_valle = t_min_vel
            limite_valle = min(w_fin, t_min_vel + 6)
            for k in range(t_min_vel, limite_valle + 1):
                if np.isfinite(rapidez_palma[k]) and rapidez_palma[k] <= vel_min + 0.015:
                    t_fin_valle = k

            t_evento = t_fin_valle + (2 if (t_fin_valle - t_min_vel) <= 2 else 1)
        else:
            tramo_c = cierre_compuesto[w_ini : w_fin + 1]
            if np.any(np.isfinite(tramo_c)):
                c_seg = np.where(np.isfinite(tramo_c), tramo_c, np.inf)
                t_evento = w_ini + int(np.argmin(c_seg)) + 2
            else:
                _ = d_cierre
                t_evento = (w_ini + w_fin) // 2

        return int(np.clip(t_evento, 0, n_total - 1))

    @staticmethod
    def _alinear_soltar(
        w_ini: int,
        w_fin: int,
        d_cierre: np.ndarray,
        grado_soltar: np.ndarray,
        n_total: int,
    ) -> int:
        """Alinea el evento soltar al pico de tasa de apertura (o pico difuso)."""
        tramo_dc = d_cierre[w_ini : w_fin + 1]
        if np.any(np.isfinite(tramo_dc)) and float(np.nanmax(tramo_dc)) > 0.0:
            dc_seg = np.where(np.isfinite(tramo_dc), tramo_dc, -np.inf)
            t_evento = w_ini + int(np.argmax(dc_seg))
        else:
            tramo_g = grado_soltar[w_ini : w_fin + 1]
            t_evento = w_ini + int(np.argmax(tramo_g))
        return int(np.clip(t_evento, 0, n_total - 1))

    def detectar(
        self, trayectoria: list[Optional[np.ndarray]], fps: float = 30.0
    ) -> list[EventoMano]:
        """Detecta eventos cronológicos de agarre y suelta sobre trayectorias 2D."""
        self.ultimas_senales = {}
        if self.modo == "simple":
            return detectar_eventos_simple(trayectoria)

        n = len(trayectoria)
        if n < 5:
            return []

        pts = np.full((n, 21, 2), np.nan, dtype=np.float64)
        for idx, cuadro_pts in enumerate(trayectoria):
            if cuadro_pts is not None:
                arr = np.asarray(cuadro_pts, dtype=np.float64)
                if arr.shape == (21, 2) and np.all(np.isfinite(arr)):
                    pts[idx] = arr

        num_validos = int(np.sum(np.all(np.isfinite(pts), axis=(1, 2))))
        if num_validos < 5:
            return []

        senales = self._calcular_senales(pts, fps=fps)
        grado_agarrar = senales["grado_agarrar"]
        grado_soltar_base = senales["grado_soltar_base"]
        rapidez_palma = senales["rapidez_palma"]
        cierre_compuesto = senales["cierre_compuesto"]
        d_cierre = senales["d_cierre"]
        recorrido = senales["recorrido_acumulado"]

        assert isinstance(grado_agarrar, np.ndarray)
        assert isinstance(grado_soltar_base, np.ndarray)
        assert isinstance(rapidez_palma, np.ndarray)
        assert isinstance(cierre_compuesto, np.ndarray)
        assert isinstance(d_cierre, np.ndarray)
        assert isinstance(recorrido, np.ndarray)

        grado_soltar_eval = np.zeros(n, dtype=np.float64)
        eventos: list[EventoMano] = []
        estado = "libre"
        t_ultimo: Optional[int] = None

        t = 0
        while t < n:
            distancia_ok = (
                t_ultimo is None or (t - t_ultimo) >= self.distancia_min_cuadros
            )
            recorrido_desde = (
                float(recorrido[t])
                if t_ultimo is None
                else float(recorrido[t] - recorrido[t_ultimo])
            )
            recorrido_ok = t_ultimo is None or recorrido_desde >= self.recorrido_min_s

            if estado == "libre":
                if (
                    distancia_ok
                    and recorrido_ok
                    and grado_agarrar[t] >= self.umbral_alto
                ):
                    w_ini, w_fin = self._expandir_ventana(
                        grado_agarrar, t, self.umbral_bajo
                    )
                    t_ev = self._alinear_agarrar(
                        w_ini, w_fin, rapidez_palma, cierre_compuesto, d_cierre, n
                    )
                    if t_ultimo is not None and t_ev <= t_ultimo:
                        t_ev = min(n - 1, t_ultimo + self.distancia_min_cuadros)
                    eventos.append(EventoMano(cuadro=t_ev, evento="agarrar"))
                    estado = "sosteniendo"
                    t_ultimo = t_ev
                    t = max(w_fin + 1, t_ev + self.distancia_min_cuadros)
                    continue
            else:
                mu_rec = float(
                    membresia_trapezoidal(recorrido_desde, 0.55, 0.85, np.inf, np.inf)
                )
                g_soltar = min(float(grado_soltar_base[t]), mu_rec)
                grado_soltar_eval[t] = g_soltar
                if distancia_ok and recorrido_ok and g_soltar >= self.umbral_alto:
                    assert t_ultimo is not None
                    serie_soltar = np.minimum(
                        grado_soltar_base,
                        membresia_trapezoidal(
                            recorrido - recorrido[t_ultimo], 0.55, 0.85, np.inf, np.inf
                        ),
                    )
                    w_ini, w_fin = self._expandir_ventana(
                        serie_soltar, t, self.umbral_bajo
                    )
                    t_ev = self._alinear_soltar(
                        w_ini, w_fin, d_cierre, serie_soltar, n
                    )
                    if t_ev <= t_ultimo:
                        t_ev = min(n - 1, t_ultimo + self.distancia_min_cuadros)
                    eventos.append(EventoMano(cuadro=t_ev, evento="soltar"))
                    estado = "libre"
                    t_ultimo = t_ev
                    t = max(w_fin + 1, t_ev + self.distancia_min_cuadros)
                    continue

            t += 1

        senales["grado_soltar"] = grado_soltar_eval
        self.ultimas_senales = senales
        eventos.sort(key=lambda ev: ev.cuadro)
        return eventos


def guardar_eventos_csv(eventos: list[EventoMano], ruta_csv: str | Path) -> None:
    """Guarda los eventos detectados en CSV con encabezado ``cuadro,evento``."""
    destino = Path(ruta_csv)
    destino.parent.mkdir(parents=True, exist_ok=True)
    eventos_ordenados = sorted(eventos, key=lambda ev: ev.cuadro)

    with destino.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo, lineterminator="\n")
        escritor.writerow(["cuadro", "evento"])
        for ev in eventos_ordenados:
            if ev.evento not in EVENTOS_VALIDOS:
                raise ValueError(
                    f"Evento inválido al guardar CSV: '{ev.evento}'."
                )
            escritor.writerow([ev.cuadro, ev.evento])
