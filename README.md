# Artificial Vision Hands

CPU-only 2D hand landmark tracking (21 keypoints) and grasp/release event detection built on **MediaPipe Tasks** (`HandLandmarker`), evaluated on DexYCB sequences and custom videos.

## Tech Stack

- **Core**: Python 3.11 (100% CPU), MediaPipe Tasks (`HandLandmarker`), OpenCV (`cv2`)
- **Signal & Math**: NumPy, SciPy (`savgol_filter`), scikit-learn
- **Evaluation & Utilities**: pandas, Matplotlib, PyYAML

## Pipeline Overview

- **Conditional Preprocessing (`src/preprocesamiento.py`)**: CIELAB adaptive gamma (`[0.45, 0.85]`) + CLAHE on channel `L` when mean luminance `< 85`, and Laplacian-gated unsharp masking when sharpness `< 60`.
- **Adaptive ROI & Skin Rescue (`src/seguimiento.py`)**: 1:1 square ROI cropping around the previous hand (`2.2x` expansion, resized to `320x320` in `RunningMode.IMAGE` on CPU), falling back to full-frame inference and YCrCb skin segmentation + morphology rescue (`0.25` confidence).
- **Short-Gap Tracking & Zero-Phase Smoothing (`src/seguimiento.py`)**: Bidirectional Lucas-Kanade optical flow (`fb_err < 3.0 px`, min 12 points, up to 5 consecutive frames) guided by a constant-velocity centroid Kalman filter, followed by Savitzky-Golay smoothing (`savgol`).
- **Fuzzy Event Detection (`src/eventos.py`)**: Scale-invariant palm-normalized geometric descriptors (pinch aperture, finger flexion, palm speed, and displacement) with fuzzy-logic inference and hysteresis to detect `agarrar` (grasp) and `soltar` (release) events.

## DexYCB Ablation Results

Evaluated on 10 DexYCB sequences (`20200709-subject-01`, 100% CPU):

| Configuration | Det. (%) | PCK@10px (%) | Jitter (px/f²) | Event F1 (%) | Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MediaPipe Base | 88.09 | 60.66 | 3.82 | 72.96 | 69.60 |
| Neg. 1: Global Preproc. | 86.80 | 59.66 | 4.08 | 77.99 | 71.16 |
| + Conditional Preproc. | 88.85 | 60.89 | 3.89 | 73.89 | 70.06 |
| + 1:1 ROI & Skin Rescue | 89.99 | 60.93 | 4.68 | 69.68 | 66.43 |
| Neg. 2: Causal Smoothing | 92.29 | 42.97 | 2.92 | 86.25 | 75.95 |
| + LK/Kalman & SavGol | 92.18 | 61.54 | 2.71 | 67.92 | 70.33 |
| **Full System (+ Fuzzy)** | **92.18** | **61.54** | **2.71** | **88.31** | **80.52** |

## Repository Structure

```text
Artificial_Vision_Hands/
├── README.md
├── .gitignore
└── proyecto_vision/
    ├── correr.py                     # Main CLI entrypoint
    ├── requirements.txt              # CPU-only dependencies
    ├── LEEME.md                      # Spanish documentation
    ├── reporte_ieee.pdf              # Technical report (IEEE format)
    ├── src/
    │   ├── io_video.py               # Video (.mp4/.mov/.avi) & DexYCB image reader
    │   ├── preprocesamiento.py       # Conditional / global CIELAB & unsharp filters
    │   ├── seguimiento.py            # HandLandmarker CPU, ROI, YCrCb rescue, LK+Kalman, SavGol
    │   └── eventos.py                # Fuzzy-logic & baseline grasp/release detectors
    ├── scripts/
    │   ├── leer_dexycb.py            # Pure NumPy DexYCB label reader
    │   ├── correr_ablaciones.py      # Ablation & custom video benchmark runner
    │   ├── video_lado_a_lado.py      # Side-by-side comparison video generator
    │   ├── anotar_eventos.py         # Manual event annotation helper
    │   ├── verificar_entrega.py      # Automated submission checks
    │   └── empaquetar_zip.py         # Clean packaging script
    ├── datos/
    │   ├── dexycb/.gitkeep           # Place DexYCB sequences here
    │   └── videos_propios/*_gt.csv   # Ground-truth event annotations for custom videos
    └── modelos/.gitkeep              # Place hand_landmarker.task here
```

## Quickstart (CPU, Python 3.11)

1. **Create a virtual environment and install dependencies** (from `proyecto_vision/`):

```bash
cd proyecto_vision
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. **Download the MediaPipe `HandLandmarker` model** (ignored by git):

```bash
curl -fSL "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" \
  -o modelos/hand_landmarker.task
```

3. **Run inference on a video or DexYCB image folder**:

```bash
python correr.py --entrada <video_or_folder> --salida <output_dir>
```

Optional ablation flags:
- `--modo-base`: standard MediaPipe baseline + simple event detector.
- `--preproc {ninguno,global,condicional}` (default: `condicional`).
- `--sin-roi`: disable 1:1 ROI cropping and YCrCb skin rescue.
- `--sin-tracking`: disable LK+Kalman short-gap tracking.
- `--suavizado {ninguno,causal,savgol}` (default: `savgol`).
- `--eventos {difuso,simple}` (default: `difuso`).

## Outputs & Evaluation

- `puntos.csv`: 43 columns (`cuadro,x0,y0,...,x20,y20`) in pixel coordinates (42 empty cells when no hand is detected).
- `eventos.csv`: 2 columns (`cuadro,evento`), chronologically sorted with values `agarrar` or `soltar`.
- See [proyecto_vision/reporte_ieee.pdf](proyecto_vision/reporte_ieee.pdf) for full methodology and error analysis, and [proyecto_vision/LEEME.md](proyecto_vision/LEEME.md) for reproduction commands in Spanish.
