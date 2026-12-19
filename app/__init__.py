"""Flask application factory for PhoneDetect AI."""

from pathlib import Path
from flask import Flask

from config import Config
from app.routes import register_blueprints
from app.services.detector import PhoneDetector
from app.services.shift_store import ShiftStore
from app.services.snapshot_store import SnapshotStore
from app.services.stats_tracker import StatsTracker


def create_app(config_object=Config) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config.from_object(config_object)

    data_dir = Path(app.config["DATA_DIR"])
    data_dir.mkdir(parents=True, exist_ok=True)

    app.extensions["detector"] = PhoneDetector(
        mode=app.config["DETECTOR_MODE"],
        model_path=app.config["YOLO_MODEL_PATH"],
        onnx_model_path=app.config["ONNX_MODEL_PATH"],
        confidence_threshold=app.config["CONFIDENCE_THRESHOLD"],
        imgsz=app.config["YOLO_IMGSZ"],
    )
    app.extensions["snapshot_store"] = SnapshotStore(
        storage_file=Path(app.config["SNAPSHOTS_FILE"]),
        max_items=app.config["MAX_SNAPSHOTS"],
    )
    app.extensions["shift_store"] = ShiftStore(
        storage_file=Path(app.config["SHIFTS_FILE"]),
        default_shift_hours=app.config["DEFAULT_SHIFT_HOURS"],
    )
    app.extensions["stats_tracker"] = StatsTracker()

    register_blueprints(app)
    return app
