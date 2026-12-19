"""Mobile phone detection service with YOLO support and mock fallback."""

from __future__ import annotations

import base64
import io
import random
import sys
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image


@dataclass
class Detection:
    """Represents a single detected mobile phone bounding box."""

    x: float
    y: float
    width: float
    height: float
    confidence: float
    label: str = "Smart Phone"

    def to_dict(self) -> dict:
        return asdict(self)


def _import_yolo():
    """Import ultralytics.YOLO, stubbing optional missing 'models' extensions if needed."""
    try:
        from ultralytics import YOLO

        return YOLO
    except ModuleNotFoundError as exc:
        if exc.name != "models" and not (exc.name or "").startswith("models."):
            raise
        # Some customized ultralytics installs import optional 'models.modules.*' at top level
        # even when running standard YOLO weights like model/best.pt.
        stub_modules = (
            "models",
            "models.modules",
            "models.modules.wavelet",
            "models.modules.neu_det_simam",
            "models.modules.dysample",
            "models.modules.ahsfpn",
        )
        for mod_name in stub_modules:
            if mod_name not in sys.modules:
                mod = types.ModuleType(mod_name)
                for attr in ("WaveletBlock", "WeldSimAM", "DySample", "AHSFPN"):
                    setattr(mod, attr, object)
                sys.modules[mod_name] = mod

        from ultralytics import YOLO

        return YOLO


class PhoneDetector:
    """Detects mobile phones in frames using YOLO (if available) or a mock simulator."""

    def __init__(
        self,
        mode: str = "auto",
        model_path: str = "",
        confidence_threshold: float = 0.5,
        imgsz: int = 416,
    ) -> None:
        self.requested_mode = mode
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.imgsz = imgsz
        self._model = None
        self._target_classes: Optional[List[int]] = None
        self.active_mode = self._init_backend()

    def _init_backend(self) -> str:
        if self.requested_mode == "mock":
            return "mock"

        weights_exists = bool(self.model_path) and Path(self.model_path).is_file()
        if self.requested_mode == "auto" and not weights_exists:
            return "mock"

        try:
            YOLO = _import_yolo()
            target = self.model_path if weights_exists else "yolov8n.pt"
            self._model = YOLO(target)
            self._target_classes = self._resolve_phone_classes(self._model.names)
            return "yolo"
        except Exception:
            if self.requested_mode == "yolo":
                raise
            return "mock"

    @staticmethod
    def _resolve_phone_classes(names) -> Optional[List[int]]:
        """Return class IDs corresponding to phones, or None to detect all model classes."""
        if not isinstance(names, dict):
            return None
        phone_ids = [
            int(cls_id)
            for cls_id, cls_name in names.items()
            if "phone" in str(cls_name).lower()
        ]
        return phone_ids or None

    def set_confidence_threshold(self, value: float) -> float:
        """Validate and update the active confidence threshold."""
        numeric = float(value)
        if not 0.05 <= numeric <= 0.99:
            raise ValueError("Threshold must be between 0.05 and 0.99.")
        self.confidence_threshold = round(numeric, 2)
        return self.confidence_threshold

    @staticmethod
    def decode_image(image_data_url: str) -> Image.Image:
        """Decode a base64 data URL (or raw base64 string) into an RGB PIL Image."""
        encoded = image_data_url.split(",", 1)[1] if "," in image_data_url else image_data_url
        raw_bytes = base64.b64decode(encoded)
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")

    def detect_from_data_url(
        self,
        image_data_url: Optional[str] = None,
        frame_width: int = 1280,
        frame_height: int = 720,
    ) -> Tuple[List[Detection], float]:
        """Run detection on an encoded frame and return (detections, inference_ms)."""
        start = time.perf_counter()

        if self.active_mode == "yolo":
            if image_data_url:
                with self.decode_image(image_data_url) as image:
                    detections = self._run_yolo(image)
            else:
                detections = []
        else:
            detections = self._run_mock(frame_width, frame_height)

        inference_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if self.active_mode == "mock":
            inference_ms = round(1.1 + random.random() * 0.7, 2)

        return detections, inference_ms

    def _run_yolo(self, image: Image.Image) -> List[Detection]:
        import torch

        predict_kwargs = {
            "source": image,
            "conf": self.confidence_threshold,
            "imgsz": self.imgsz,
            "max_det": 5,
            "verbose": False,
        }
        if self._target_classes is not None:
            predict_kwargs["classes"] = self._target_classes

        with torch.inference_mode():
            results = self._model.predict(**predict_kwargs)
        names = self._model.names if isinstance(self._model.names, dict) else {}
        detections: List[Detection] = []

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                cls_id = int(box.cls[0].item()) if box.cls is not None else 0
                raw_label = str(names.get(cls_id, "Smart Phone"))
                label = "Smart Phone" if raw_label.lower() in ("class_0", "0", "") else raw_label
                detections.append(
                    Detection(
                        x=round(x1, 1),
                        y=round(y1, 1),
                        width=round(x2 - x1, 1),
                        height=round(y2 - y1, 1),
                        confidence=round(conf, 4),
                        label=label,
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _run_mock(self, frame_width: int, frame_height: int) -> List[Detection]:
        """Simulate occasional mobile phone detections for demo/offline mode."""
        if random.random() >= 0.1:
            return []

        safe_w = max(frame_width, 320)
        safe_h = max(frame_height, 240)
        w = min(160.0 + random.random() * 60.0, safe_w * 0.6)
        h = min(w * 1.8, safe_h * 0.8)
        x = random.random() * max(1.0, safe_w - w)
        y = random.random() * max(1.0, safe_h - h)
        confidence = round(0.75 + random.random() * 0.24, 4)
        if confidence < self.confidence_threshold:
            return []
        return [
            Detection(
                x=round(x, 1),
                y=round(y, 1),
                width=round(w, 1),
                height=round(h, 1),
                confidence=confidence,
                label="Smart Phone",
            )
        ]
