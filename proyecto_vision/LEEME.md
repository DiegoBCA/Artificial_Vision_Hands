# Proyecto Final de Visión Artificial: Seguimiento de Manos y Detección de Eventos en CPU

Sistema reproducible en Python diseñado para ejecutarse **100% en CPU** con **MediaPipe Tasks** (`HandLandmarker`), orientado a mejorar el seguimiento 2D de 21 puntos de la mano (**Objetivo 1**: tasa de detección, PCK@10 px y estabilidad temporal) y detectar eventos de agarre (`agarrar`) y suelta (`soltar`) mediante descriptores geométricos invariantes a escala y lógica difusa (**Objetivo 2**).

## Requisitos

- **Python 3.11** (CPU; no requiere GPU ni compilación nativa).
- Dependencias declaradas en `requirements.txt` (`opencv-python`, `mediapipe`, `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `pyyaml`).
- Modelo local incluido en `modelos/hand_landmarker.task` (sin descargas de internet durante la ejecución).

## Instalación en entorno virtual

Desde la carpeta `proyecto_vision/`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución principal (`correr.py`)

El programa acepta indistintamente un archivo de video (`.mp4`, `.mov`, `.avi`) o una carpeta con secuencia de imágenes (por ejemplo, una cámara de DexYCB con `color_000000.jpg, ...`):

```bash
python correr.py --entrada <video o carpeta> --salida <carpeta>
```

Ejemplos:

```bash
# Sobre un video propio
python correr.py --entrada datos/videos_propios/1_normal.mp4 --salida salidas/ejemplo_video

# Sobre una secuencia-cámara de DexYCB
python correr.py --entrada datos/dexycb/20200709-subject-01/20200709_141754/836212060125 --salida salidas/ejemplo_dexycb
```

### Banderas opcionales para ablaciones

- `--modo-base`: ejecuta MediaPipe estándar sin preprocesamiento, ROI, rescate, tracking LK ni suavizado, usando el detector sencillo de eventos.
- `--preproc {ninguno,global,condicional}` (por defecto: `condicional`).
- `--sin-roi`: desactiva el recorte ROI 1:1 y el rescate por segmentación de piel YCrCb + morfología.
- `--sin-tracking`: desactiva el relleno de huecos cortos por flujo óptico Lucas-Kanade + Kalman.
- `--suavizado {ninguno,causal,savgol}` (por defecto: `savgol`, ventana 5, orden 2).
- `--eventos {difuso,simple}` (por defecto: `difuso`).

## Formato de archivos de salida

En la carpeta indicada por `--salida` se generan dos archivos CSV (índices de cuadro en **base 0**):

- **`puntos.csv`**: encabezado exacto `cuadro,x0,y0,x1,y1,...,x20,y20` (**43 columnas**, coordenadas en píxeles de los 21 landmarks). En cuadros sin detección de mano se escriben 42 celdas vacías después de `cuadro,`.
- **`eventos.csv`**: encabezado exacto `cuadro,evento`, ordenado cronológicamente, donde `evento` toma los valores `agarrar` o `soltar`.

## Cómo reproducir la evaluación y ablaciones

1. **Ablación de 7 configuraciones en DexYCB** (genera `resultados_ablacion.csv`, `tabla_ablacion_ieee.tex` y `grafica_ablacion.png` en `salidas/ablacion/`):

```bash
python scripts/correr_ablaciones.py \
    --modo dexycb \
    --evaluador /ruta/a/evaluador_proyecto/evaluar.py \
    --datos datos/dexycb \
    --sujeto 20200709-subject-01 \
    --secuencias 10 \
    --omitir-existentes
```

2. **Evaluación en los 3 videos propios** (genera `resultados_propios.csv` y `tabla_propios_ieee.tex` en `salidas/propios/`):

```bash
python scripts/correr_ablaciones.py \
    --modo propios \
    --evaluador /ruta/a/evaluador_proyecto/evaluar.py \
    --datos datos/videos_propios
```

3. **Video comparativo lado a lado y capturas de rescates/fallas**:

```bash
python scripts/video_lado_a_lado.py \
    --video datos/videos_propios/2_poca_luz.mp4 \
    --base-dir salidas/propios/2_poca_luz/base \
    --sistema-dir salidas/propios/2_poca_luz/sistema \
    --gt-eventos datos/videos_propios/2_poca_luz_gt.csv \
    --salida-video salidas/video_comparativo/2_poca_luz_lado_a_lado.mp4 \
    --salida-fallas salidas/video_comparativo/capturas_2_poca_luz
```

4. **Verificación automática de entrega y empaquetado `.zip`**:

```bash
python scripts/verificar_entrega.py
python scripts/empaquetar_zip.py
```
