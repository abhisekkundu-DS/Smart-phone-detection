"""Application configuration classes."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Default configuration for PhoneDetect AI."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-phonedetect-secret-key")
    DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

    # Storage paths
    DATA_DIR = Path(os.environ.get("PHONEDETECT_DATA_DIR", BASE_DIR / "instance"))
    SNAPSHOTS_FILE = DATA_DIR / "snapshots.json"
    SHIFTS_FILE = DATA_DIR / "shift_stats.json"
    MAX_SNAPSHOTS = int(os.environ.get("MAX_SNAPSHOTS", 30))
    DEFAULT_SHIFT_HOURS = int(os.environ.get("DEFAULT_SHIFT_HOURS", 2))

    # Detection settings (ONNX Runtime preferred for lightweight production deploys)
    # Modes: "auto" (prefers ONNX, then YOLO .pt, else mock), "onnx", "yolo", "mock"
    DETECTOR_MODE = os.environ.get("DETECTOR_MODE", "auto")
    ONNX_MODEL_PATH = os.environ.get(
        "ONNX_MODEL_PATH", str(BASE_DIR / "model" / "best_100-epoches.onnx")
    )
    YOLO_MODEL_PATH = os.environ.get(
        "YOLO_MODEL_PATH", str(BASE_DIR / "model" / "best_100-epoches.pt")
    )
    YOLO_IMGSZ = int(os.environ.get("YOLO_IMGSZ", 320))
    CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", 0.7))
    SNAPSHOT_MIN_CONFIDENCE = float(os.environ.get("SNAPSHOT_MIN_CONFIDENCE", 0.7))
    SNAPSHOT_COOLDOWN_MS = int(os.environ.get("SNAPSHOT_COOLDOWN_MS", 1500))


class TestConfig(Config):
    """Configuration used during automated tests."""

    TESTING = True
    DETECTOR_MODE = "mock"
