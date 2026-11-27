# Proyecto de Visión Artificial: Seguimiento de Manos y Eventos en CPU

Proyecto limpio en Python diseñado para ejecutarse **100% en CPU** utilizando la API moderna de **MediaPipe Tasks** (`HandLandmarker`), orientado a mejorar el seguimiento 2D de manos y detectar eventos de agarre (`agarrar`) y suelta (`soltar`).

## Estructura del proyecto

```text
proyecto_vision/
├── correr.py
├── src/
│   ├── __init__.py
│   ├── io_video.py
│   ├── preprocesamiento.py
│   ├── seguimiento.py
│   └── eventos.py
├── modelos/
│   └── hand_landmarker.task
├── scripts/
│   ├── leer_dexycb.py
│   ├── correr_ablaciones.py
│   └── video_lado_a_lado.py
├── datos/
│   └── dexycb/
├── requirements.txt
├── .gitignore
└── LEEME.md
```

## Instalación (CPU, Python 3.11)

1. Crear y activar el entorno virtual:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

2. Instalar las dependencias de CPU:

```bash
pip install -r requirements.txt
```

3. Verificar el modelo oficial en `modelos/hand_landmarker.task`:

```bash
curl -fSL "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -o modelos/hand_landmarker.task
```

## Uso principal (`correr.py`)

Ejecutar sobre un archivo de video (`.mp4`, `.mov`, `.avi`):

```bash
python correr.py --entrada ruta/al/video.mp4 --salida salidas/mi_prueba
```

Ejecutar sobre una carpeta de imágenes de DexYCB (filtra automáticamente `color_*.jpg` / `.png` en orden numérico):

```bash
python correr.py --entrada datos/dexycb/20200709-subject-01/<secuencia>/<camara> --salida salidas/dexycb_base
```

### Banderas opcionales para ablaciones

- `--modo-base`: desactiva preprocesamiento, ROI y suavizado.
- `--preproc {ninguno,global,condicional}` (por defecto: `condicional`).
- `--sin-roi`: desactiva el uso de ROI adaptativo.
- `--sin-tracking`: cambia de `RunningMode.VIDEO` a `RunningMode.IMAGE`.
- `--suavizado {ninguno,causal,savgol}` (por defecto: `savgol`).

## Formato de salidas

En la carpeta indicada por `--salida` se generan:

- `puntos.csv`: encabezado exacto `cuadro,x0,y0,x1,y1,...,x20,y20` (43 columnas, coordenadas en píxeles). Si no se detecta mano en un cuadro, se escriben 42 celdas vacías después de `cuadro,`.
- `eventos.csv`: encabezado exacto `cuadro,evento`, donde `evento` toma valores `agarrar` o `soltar`.

## Lectura de secuencias DexYCB (`scripts/leer_dexycb.py`)

Permite inspeccionar los archivos `labels_*.npz` únicamente con `numpy.load()` (sin `dex-ycb-toolkit` ni `manopth`), extrayendo `joint_2d` `(1, 21, 2)` y `pose_y` `(num_obj, 3, 4)` para detectar el cuadro donde el objeto objetivo comienza a moverse:

```bash
python scripts/leer_dexycb.py --carpeta datos/dexycb/20200709-subject-01/<secuencia>/<camara>
```
