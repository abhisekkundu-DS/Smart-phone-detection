# PhoneDetect AI — Real-Time Smart Phone Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![YOLO](https://img.shields.io/badge/Model-YOLOv8n-1B54F8)
![Tests](https://img.shields.io/badge/Tests-14%20Passing-10B981)

A lightweight, modular **Python Flask** web application for real-time mobile phone detection powered by a custom-trained **YOLOv8n** model (`model/best_100-epoches.pt`). Designed for **8 GB RAM** environments with small-frame inference, server-rendered **pure HTML + CSS** analytics dashboards, human-in-the-loop review workflows, and a live 2×2 confusion matrix.

---

## Table of Contents

- [Key Features](#key-features)
- [Web Interface Screenshots](#web-interface-screenshots)
- [System Architecture](#system-architecture)
- [Model & Training Results](#model--training-results)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Routes & REST API](#routes--rest-api)
- [Data Storage & Low-RAM Design](#data-storage--low-ram-design)
- [Testing](#testing)
- [Production Deployment Notes](#production-deployment-notes)

---

## Key Features

- **Real-Time Webcam Detection (`/`)** — Captures browser webcam frames (`getUserMedia`), downscales to max `480px` width before inference, draws live bounding boxes with confidence percentages, and displays FPS, frame counts, model inference latency, and end-to-end latency.
- **Adjustable Accuracy Threshold** — Runtime dropdown selector (`25%`–`90%`, default **`70%`**) configurable via both HTML form submission (`POST /threshold`) and live API update (`POST /api/threshold`) without stopping the camera.
- **Shift & Monthly Analytics Dashboard (`/dashboard`)** — Pure HTML + CSS visualizations (zero JavaScript) displaying monthly detection totals, daily averages, peak shift, 24-hour shift distributions (`1h`, `2h`, `4h`, `8h`), daily calendar trends, 6-hour period donut chart, and horizontal share comparisons.
- **Human-in-the-Loop Review Queue (`/review`)** — Horizontal row-by-row review table showing Detection ID, zoomable snapshot preview (pure CSS `:target` lightbox), model prediction & confidence, verdict selector (`Pending`, `Mobile Phone`, `Not a Phone`), false-positive category selector, and custom reviewer notes.
- **Model Review Analytics & Confusion Matrix (`/review/dashboard`)** — Automatically generated from review verdicts with KPI summary cards, **2×2 Confusion Matrix** (`TP`, `FP`, `FN`, `TN` with **Precision**, **Recall**, and **F1-Score**), verdict distribution donut chart, confidence-bucket accuracy comparison, wrong-object breakdown, and false-positive audit log.
- **Persistent Snapshot Gallery** — Auto-captures and manually saves downscaled JPEG crops with JSON export and one-click clear actions.

---

## Web Interface Screenshots

> *Screenshots below were rendered locally using sample demo data (`DETECTOR_MODE=mock`).*

### 1. Live Detection Workspace (`/`)
Real-time camera stage, controls bar with adjustable **Accuracy Threshold (70% default)**, bounding-box toggle, live shift detection series, statistics, latency metrics, snapshot gallery, and event log.

![Live Detection Workspace](docs/screenshots/01-live-detection.png)

### 2. Shift & Monthly Analytics Dashboard (`/dashboard`)
Pure HTML + CSS monthly analytics with month/shift filters, KPI cards, shift distribution, daily detection bars, 6-hour period donut chart, and shift share comparison.

![Shift and Monthly Analytics Dashboard](docs/screenshots/02-shift-dashboard.png)

### 3. Model Detection Review Queue (`/review`)
Line-by-line horizontal review table for confirming detections, flagging false positives, selecting wrongly detected object categories, and recording reviewer notes.

![Model Detection Review Queue](docs/screenshots/03-detection-review.png)

### 4. Model Review Analytics Dashboard (`/review/dashboard`)
Live evaluation dashboard featuring KPI cards, **2×2 Confusion Matrix** (`TP`, `FP`, `FN`, `TN`), Precision/Recall/F1 metrics, verdict donut chart, accuracy by confidence bucket, wrong-object breakdown, and audit log.

![Model Review Analytics Dashboard](docs/screenshots/04-review-analytics.png)

---

## System Architecture

```mermaid
flowchart LR
    Browser["Browser Client\n(Pure HTML/CSS + minimal webcam.js)"] -->|GET / /dashboard /review /review/dashboard| Pages["Flask Pages Blueprint\n(app/routes/pages.py)"]
    Browser -->|POST /api/detect\nPOST /api/threshold\nPOST /api/snapshots| API["Flask API Blueprint\n(app/routes/api.py)"]
    API --> Detector["PhoneDetector\n(app/services/detector.py)"]
    API --> Stats["StatsTracker\n(app/services/stats_tracker.py)"]
    API --> SnapStore["SnapshotStore\n(instance/snapshots.json)"]
    API --> ShiftStore["ShiftStore\n(instance/shift_stats.json)"]
    Pages --> SnapStore
    Pages --> ShiftStore
    Pages --> Stats
    Detector --> Weights["YOLOv8n Weights\n(model/best_100-epoches.pt)"]
```

---

## Model & Training Results

The active model is **`model/best_100-epoches.pt`** (`task: detect`, `names: {0: 'Smart Phone'}`, `6.3 MB`), trained from **`yolov8n.pt`** for **100 epochs** (`imgsz=640`, `batch=8`).

| Metric (Epoch 100 Validation) | Score |
| :--- | :---: |
| **Precision** | `99.73%` (`0.99732`) |
| **Recall** | `98.36%` (`0.98361`) |
| **mAP@50** | `98.02%` (`0.98020`) |
| **mAP@50–95** | `87.65%` (`0.87647`) |

Source logs & artifacts are stored under [`tranning/runs_results/runs/detect/train/`](tranning/runs_results/runs/detect/train/) (`results.csv`, `args.yaml`, `confusion_matrix.svg`, `results.svg`, PR/F1 curves) and the training notebook [`tranning/models_tranning.ipynb`](tranning/models_tranning.ipynb).

---

## Project Structure

```text
mobile-phone/
├── run.py                          # Application entry point
├── config.py                       # Environment-driven configuration classes
├── requirements.txt                # Core Python dependencies
├── requirements.txt                # Production deps (Flask, gunicorn, onnxruntime, headless OpenCV)
├── requirements-dev.txt            # Dev/testing deps (pytest + optional ONNX export tools)
├── Procfile                        # Single-worker threaded Gunicorn start command
├── railway.json                    # Railway deploy startCommand & /api/health check
├── .python-version                 # Pinned Python 3.12 for predictable builds
├── model/
│   ├── best_100-epoches.onnx       # Exported ONNX model used in production (12.1 MB, imgsz=320)
│   ├── best_100-epoches.pt         # Source custom YOLOv8n weights (6.3 MB)
│   └── ...                         # Previous training checkpoints
├── docs/
│   └── screenshots/                # Web UI screenshots used in documentation
├── tranning/
│   ├── models_tranning.ipynb       # Model training notebook
│   └── runs_results/               # Training metrics, curves & confusion matrices
├── app/
│   ├── __init__.py                 # Flask application factory (create_app)
│   ├── routes/
│   │   ├── pages.py                # Server-rendered HTML pages & form actions
│   │   └── api.py                  # REST JSON endpoints
│   ├── services/
│   │   ├── detector.py             # YOLOv8 phone detector with mock fallback
│   │   ├── shift_store.py          # JSON-backed hourly/shift/monthly aggregation
│   │   ├── snapshot_store.py       # Snapshot persistence, reviews & confusion matrix
│   │   └── stats_tracker.py        # Thread-safe live session stats tracker
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html              # Live Detection page
│   │   ├── dashboard.html          # Shift & Monthly Analytics page (pure HTML/CSS)
│   │   ├── review.html             # Horizontal Detection Review page (pure HTML/CSS)
│   │   ├── review_dashboard.html   # Model Review Analytics & Confusion Matrix
│   │   └── partials/
│   │       ├── _header.html
│   │       ├── _left_nav.html
│   │       ├── _video_stage.html
│   │       └── _sidebar.html
│   └── static/
│       ├── css/
│       │   ├── variables.css       # Design tokens & palette
│       │   ├── layout.css          # App shell, header, left sidebar & responsive grid
│       │   └── components.css      # Cards, tables, CSS charts, donut & confusion matrix
│       └── js/
│           └── webcam.js           # Minimal browser webcam capture helper (index only)
└── tests/
    └── test_app.py                 # Automated unit & integration test suite (14 tests)
```

---

## Quick Start

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/abhisekkundu-DS/Smart-phone-detection.git
cd Smart-phone-detection

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Development & tests:** Install dev dependencies with:
> ```bash
> pip install -r requirements-dev.txt
> ```
> Production runs real **ONNX Runtime** inference (`model/best_100-epoches.onnx`) directly from `requirements.txt` — no `torch` or `ultralytics` installation needed.

### 2. Run the Server

```bash
python run.py
```

For lower memory usage (disables the Flask debug reloader):

```bash
FLASK_DEBUG=false PORT=5000 python run.py
```

Open **http://localhost:5000** in your browser.

---

## Configuration

All settings in [`config.py`](config.py) can be overridden via environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SECRET_KEY` | `dev-phonedetect-secret-key` | Flask session secret (override in production) |
| `FLASK_DEBUG` | `false` (`true` in `run.py`) | Enable/disable Flask debug mode & reloader |
| `PORT` | `5000` | Server port |
| `DETECTOR_MODE` | `auto` | `auto` (prefers ONNX, then YOLO `.pt`, else mock), `onnx`, `yolo`, or `mock` |
| `ONNX_MODEL_PATH` | `model/best_100-epoches.onnx` | Exported simplified ONNX model (12.1 MB, `imgsz=320`) |
| `YOLO_MODEL_PATH` | `model/best_100-epoches.pt` | Fallback PyTorch YOLO `.pt` weights |
| `YOLO_IMGSZ` | `320` | Inference image size (exported ONNX uses `320×320`) |
| `CONFIDENCE_THRESHOLD` | `0.7` | Default minimum confidence threshold (`70%`) |
| `MAX_SNAPSHOTS` | `30` | Maximum snapshots retained in `instance/snapshots.json` |
| `DEFAULT_SHIFT_HOURS` | `2` | Default shift interval (`1`, `2`, `4`, `6`, or `8`) |
| `PHONEDETECT_DATA_DIR` | `instance/` | Directory for JSON persistence files |

---

## Routes & REST API

### Web Pages (`app/routes/pages.py`)

| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Live Detection workspace |
| `GET` | `/dashboard?month=YYYY-MM&hours=2` | Shift & Monthly Analytics dashboard |
| `GET` | `/review?status=all&q=` | Horizontal Detection Review queue |
| `POST` | `/review/<snap_id>` | Save review verdict, wrong category & note |
| `GET` | `/review/dashboard` | Model Review Analytics & Confusion Matrix |
| `POST` | `/threshold` | Update detection confidence threshold via form |
| `POST` | `/stats/reset` | Reset live session statistics |
| `POST` | `/shifts/clear` | Clear today's shift counts |
| `POST` | `/snapshots/clear` | Clear saved snapshots |

### REST API (`app/routes/api.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, active detector mode & threshold |
| `POST` | `/api/detect` | Run phone detection on a base64 JPEG frame |
| `GET` | `/api/threshold` | Get current confidence threshold |
| `POST` | `/api/threshold` | Update confidence threshold (`{"threshold": 0.7}`) |
| `GET` | `/api/stats` | Retrieve live session counters |
| `POST` | `/api/stats/reset` | Reset live session counters |
| `GET` | `/api/shifts?hours=2` | Get today's shift detection series |
| `DELETE` | `/api/shifts?hours=2` | Clear today's shift counts |
| `GET` | `/api/dashboard?month=YYYY-MM&hours=2` | Monthly + shift analytics JSON payload |
| `GET` | `/api/snapshots` | List captured snapshots (newest first) |
| `POST` | `/api/snapshots` | Persist a snapshot (`image`, `confidence`, `source`, `predicted_phone`) |
| `DELETE` | `/api/snapshots` | Delete all snapshots |
| `GET` | `/api/snapshots/export` | Download snapshots as JSON |
| `PATCH` / `POST` | `/api/snapshots/<id>/review` | Save review status, category & note |
| `GET` | `/api/review/dashboard` | Review metrics, confidence buckets & confusion matrix |

---

## Data Storage & Low-RAM Design

- **No external database required** — Snapshot metadata, base64 JPEG crops, and human reviews are stored in `instance/snapshots.json` (capped at `MAX_SNAPSHOTS = 30`), and hourly shift aggregates are stored in `instance/shift_stats.json` (pruned to `365` days).
- **8 GB RAM Optimizations**:
  - Browser downscales frames to max `480px` width (`0.6` JPEG quality) before uploading every `250ms`.
  - Backend runs YOLO with `imgsz=416`, `max_det=5`, and `torch.inference_mode()`.
  - Decoded PIL images are immediately closed via context manager after inference.
  - All dashboards and review pages use pure HTML + CSS with zero client-side charting libraries.

---

## Latency & Hardware Benchmarks

| Environment | Hardware | Backend & Input Size | Avg Model Inference | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **Local** | 12th Gen Intel Core i5-12450H (CPU) | `onnxruntime` (`imgsz=320`) | **`13.46 ms`** | Measured across 5 runs after 1 warmup (`14.19, 13.35, 13.33, 13.17, 13.25 ms`) on a `480×360` JPEG |
| **Cloud (Railway)** | Shared CPU container | `onnxruntime` (`imgsz=320`) | Higher than local | Shared vCPU + browser-to-server HTTP round trip add latency |

---

## Testing

Run the automated test suite (`14` unit and integration tests covering all pages, pure-HTML form actions, shift/monthly aggregation, threshold API, review workflow, confusion matrix calculations, and ONNX Runtime inference):

```bash
.venv/bin/python -m pytest -v
```

---

## Production Deployment (Railway / Gunicorn)

1. **Lightweight ONNX stack** — [`requirements.txt`](requirements.txt) uses `onnxruntime` + `opencv-python-headless` + `gunicorn` (no full `torch` / `ultralytics`, and avoids `libGL.so.1` crashes on headless Linux servers).
2. **Real inference (never mock)** — Set `DETECTOR_MODE=onnx` and `FLASK_DEBUG=false` in Railway environment variables. With `DETECTOR_MODE=onnx`, missing weights fail fast instead of silently falling back to mock mode.
3. **Python version & start command** — [`.python-version`](.python-version) pins Python **`3.12`**. Both [`Procfile`](Procfile) and [`railway.json`](railway.json) define the single-worker threaded Gunicorn start command (`run.py` exposes module-level `app`):
   ```bash
   gunicorn run:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
   ```
   *(If Railpack ignores `Procfile`, Railway uses `railway.json` or the `RAILPACK_START_CMD` / Start Command setting in Service Settings.)*
4. **HTTPS required for webcam** — Browsers block `navigator.mediaDevices.getUserMedia(...)` on non-localhost plain HTTP URLs; Railway serves HTTPS automatically.
5. **Persist `instance/`** — Mount a persistent volume to `PHONEDETECT_DATA_DIR` so snapshots, reviews, and shift history survive restarts.
6. **Security** — Set a strong `SECRET_KEY` environment variable and place the app behind authentication if exposing it publicly.

---

## Recent Changes (Production & Dependency Cleanup)

- **Proper `requirements.txt`** — Added grouped, Python 3.12+ compatible version ranges (`Flask`, `Werkzeug`, `gunicorn`, `numpy`, `onnxruntime`, `opencv-python-headless`, `Pillow`) without `torch`/`ultralytics` bloat or GUI OpenCV (`libGL.so.1`).
- **Added `requirements-dev.txt`** — Separated local test dependency (`pytest`) and optional model-export packages (`ultralytics`, `onnx`, `onnxslim`) from production installs.
- **Switched default inference to ONNX Runtime** — Exported `model/best_100-epoches.pt` → `model/best_100-epoches.onnx` (`12.1 MB`, `imgsz=320`, `simplify=True`) with `DETECTOR_MODE=onnx` fail-fast support.
- **Added Railway deployment configs** — `Procfile`, `railway.json` (start command + `/api/health`), and `.python-version` (`3.12`).
