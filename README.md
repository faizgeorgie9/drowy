# Real-Time Driver Drowsiness Detection (`drowy`)

A low-latency, real-time computer vision and machine learning pipeline for multiclass driver drowsiness classification (**Alert**, **Low Vigilant**, **Drowsy**) using eye-blink temporal dynamics, Eye/Mouth Aspect Ratios (EAR/MAR), PERCLOS, and microsleep detection.

Supports **Webcam**, **Local Video Files**, and **RTSP CCTV Streams** with auto-reconnect, headless Docker execution, and structured JSON event output.

![Real-Time HUD Preview](docs/demo_preview.jpg)

---

## Key Features

- **Real-Time Facial & Eye Tracking:** Uses MediaPipe FaceMesh 8-point Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) with sub-5 ms CPU frame latency (`~3.8 ms` avg on `1280x720` video).
- **Personal Baseline Calibration:** Automatically calibrates per-driver blink features (`Frequency`, `Amplitude`, `Duration`, `Eye Velocity`) during the first 5 blinks so detection adapts to different face shapes and lighting.
- **Hybrid Safety Decisioning:** Combines a trained **MLP Neural Network** (`90.95%` test accuracy, `63 KB`, `0.41 ms/sample`) with real-time safety overrides for **prolonged eye closure / microsleep** (`>= 1.5s`), **high PERCLOS** (`>= 40%`), and **yawning** (`MAR > 0.60`), plus majority-vote smoothing.
- **Production Stream Architecture:** Non-blocking threaded frame reader (`src/stream_reader.py`) with `BUFFERSIZE=1` and automatic RTSP reconnection to prevent frame queue lag in 24/7 monitoring.
- **Ready for Downstream Integrations:** `--json-events` mode emits structured JSON events on every blink or state change for easy piping into RabbitMQ, Kafka, MQTT, or WebSocket dashboards.
- **Dockerized & Reproducible:** Pre-trained compact model (`model/drowsiness_model.joblib`) bundled directly in the repository, plus reproducible `train.py` and `Dockerfile`.

---

## Architecture

```text
Webcam / Video / RTSP Stream
          │
          ▼  (Non-blocking threaded reader + auto-reconnect)
  MediaPipe FaceMesh (468 landmarks)
          │
          ▼  (8-point EAR, MAR, rolling 13-frame blink valley extractor)
  Baseline Normalizer + Feature Extractor (Freq, Amp, Duration, Velocity)
          │
          ▼  (MLP Classifier ~0.41 ms + Microsleep/PERCLOS safety guards)
  HUD Video Overlay / Headless JSON Events (Ready for Broker / WebSocket)
```

---

## Model Benchmark & Evaluation

Trained and evaluated on the **UTA-RLDD** eye-blink temporal dataset (`27,635` samples, 3 classes: `Alert`, `Low Vigilant`, `Drowsy`, stratified 80/20 train/test split):

| Model | Test Accuracy | Macro F1 | Latency / Sample | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **MLP Neural Network (Deployed)** | **90.95%** | **90.15%** | **0.41 ms** | Compact (`63 KB`), smooth generalization, 5-fold CV `89.95% +/- 0.73%` |
| SVM (RBF) | 74.65% | 74.79% | 1.93 ms | Baseline kernel classifier |
| HistGradientBoosting | 98.62% | 98.44% | 28.39 ms | High score on sliding-window splits; heavier inference |
| Random Forest | 99.53% | 99.44% | 50.80 ms | High score on sliding-window splits; larger memory footprint |

> **Engineering Note on Deployment Model Choice:** Because the UTA-RLDD `Blinks_30_All.npy` benchmark uses overlapping 30-blink sliding windows, tree ensembles can memorize window overlaps and achieve >98% on random splits while being slower (`28-50 ms`) and more brittle on unseen cameras. The regularized **MLP (`RobustScaler` + 64x32 ReLU)** was selected for production deployment because it provides smooth decision boundaries, `0.41 ms` inference latency, and a `63 KB` footprint.

![Confusion Matrix](docs/confusion_matrix.png)

---

## Quick Start

> **Prerequisite:** **Python 3.11 (64-bit)** is required for prebuilt `mediapipe` and `numpy` wheels (Python 3.13/3.14 is not yet supported by `mediapipe==0.10.x`).

### 1. Setup & Run on Windows (PowerShell)
```powershell
cd C:\
git clone https://github.com/faizgeorgie9/drowy.git test_drowy
cd test_drowy
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py --source 0
```
*(Make sure `(.venv)` appears at the start of your prompt before running `pip install`.)*

### Troubleshooting: Using Windows Command Prompt (CMD) or Hit a `numpy` Build Error?
If you are using **Command Prompt (`cmd.exe`)** instead of PowerShell, `.ps1` will not activate `.venv` and `pip` may fall back to your global Python version (causing a `numpy` / Meson compiler error). Run these commands instead inside `test_drowy`:

```cmd
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py --source 0
```

> **Tip (No-Activation Alternative):** You can also bypass activation completely in either CMD or PowerShell:
> ```cmd
> .venv\Scripts\python.exe -m pip install --upgrade pip
> .venv\Scripts\python.exe -m pip install -r requirements.txt
> .venv\Scripts\python.exe app.py --source 0
> ```

### Setup & Run on Linux / macOS
```bash
git clone https://github.com/faizgeorgie9/drowy.git test_drowy
cd test_drowy
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py --source 0
```

### 2. Other Run Modes (Video File, RTSP CCTV, Headless)

**From Webcam (press `q` to quit):**
```bash
python app.py --source 0
```

**From Sample Video (included in repo):**
```bash
python app.py --source "dataset/Sampel_img/fast blink.mp4"
```

**From RTSP CCTV Stream (Headless + JSON Events):**
```bash
python app.py --source "rtsp://user:password@camera-ip:554/stream1" --no-display --json-events
```

**Save Annotated Output Video:**
```bash
python app.py --source "dataset/Sampel_img/fast blink.mp4" --no-display --output output/demo.mp4
```

**Optional Sensitivity Tuning (depending on lighting/camera angle):**
```bash
python app.py --source 0 --ear-threshold 0.21 --microsleep-sec 1.5
```

### 3. Retrain & Re-evaluate Model
```bash
python train.py --deploy-model mlp
```
Outputs:
- `model/drowsiness_model.joblib`
- `model/metrics.json`
- `docs/confusion_matrix.png`

### 4. Run with Docker (Headless)
```bash
docker build -t drowy-detector .
docker run --rm drowy-detector --source "dataset/Sampel_img/fast blink.mp4"
```

---

## Project Structure

```text
drowy/
├── app.py                     # Real-time inference CLI (Webcam / Video / RTSP + HUD + JSON events)
├── train.py                   # Reproducible training, 5-fold CV, latency benchmark & confusion matrix
├── src/
│   ├── blink_extractor.py     # EAR/MAR calculation, blink valley detector, baseline norm & hybrid guards
│   └── stream_reader.py       # Threaded non-blocking stream reader with RTSP auto-reconnect
├── model/
│   ├── drowsiness_model.joblib # Pre-trained MLP model bundle (63 KB)
│   └── metrics.json           # Full evaluation report
├── docs/
│   ├── demo_preview.jpg       # Verified real-time HUD screenshot
│   └── confusion_matrix.png   # Test confusion matrix plot
├── dataset/                   # UTA-RLDD extracted blink features & sample test media
├── Full_Process.ipynb         # Original exploratory research notebook
├── requirements.txt
└── Dockerfile
```
