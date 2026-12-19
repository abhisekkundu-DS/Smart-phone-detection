"""Mobile phone detection service supporting ONNX Runtime, YOLO (.pt), and mock fallback."""

from __future__ import annotations

import ast
import base64
import io
import random
import sys
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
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


def _normalize_label(raw_label: str) -> str:
    if raw_label.lower() in ("class_0", "0", ""):
        return "Smart Phone"
    return raw_label


def _nms_numpy(boxes_xywh: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> List[int]:
    """Pure-NumPy Non-Maximum Suppression fallback if cv2 is unavailable."""
    if len(boxes_xywh) == 0:
        return []
    x1 = boxes_xywh[:, 0]
    y1 = boxes_xywh[:, 1]
    x2 = x1 + boxes_xywh[:, 2]
    y2 = y1 + boxes_xywh[:, 3]
    areas = np.maximum(0.0, boxes_xywh[:, 2]) * np.maximum(0.0, boxes_xywh[:, 3])
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = order[1:][iou <= iou_threshold]
    return keep


class PhoneDetector:
    """Detects mobile phones using ONNX Runtime (preferred), YOLO .pt, or mock mode."""

    def __init__(
        self,
        mode: str = "auto",
        model_path: str = "",
        onnx_model_path: str = "",
        confidence_threshold: float = 0.7,
        imgsz: int = 320,
    ) -> None:
        self.requested_mode = mode
        self.model_path = model_path
        self.onnx_model_path = onnx_model_path
        self.confidence_threshold = confidence_threshold
        self.imgsz = imgsz

        self._onnx_session = None
        self._onnx_input_name = ""
        self._onnx_names: Dict[int, str] = {}
        self._onnx_imgsz = imgsz

        self._model = None
        self._target_classes: Optional[List[int]] = None
        self.active_mode = self._init_backend()

    def _init_backend(self) -> str:
        if self.requested_mode == "mock":
            return "mock"

        onnx_exists = bool(self.onnx_model_path) and Path(self.onnx_model_path).is_file()
        pt_exists = bool(self.model_path) and Path(self.model_path).is_file()

        # 1. Prefer lightweight ONNX Runtime backend
        if self.requested_mode in ("auto", "onnx") and onnx_exists:
            try:
                self._load_onnx(self.onnx_model_path)
                return "onnx"
            except Exception:
                if self.requested_mode == "onnx":
                    raise

        if self.requested_mode == "onnx":
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_model_path}")

        # 2. Fall back to PyTorch/Ultralytics YOLO (.pt)
        if self.requested_mode in ("auto", "yolo") and pt_exists:
            try:
                YOLO = _import_yolo()
                self._model = YOLO(self.model_path)
                self._target_classes = self._resolve_phone_classes(self._model.names)
                return "yolo"
            except Exception:
                if self.requested_mode == "yolo":
                    raise

        if self.requested_mode == "yolo":
            raise FileNotFoundError(f"YOLO model not found: {self.model_path}")

        return "mock"

    def _load_onnx(self, path: str) -> None:
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        session = ort.InferenceSession(path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

        inp = session.get_inputs()[0]
        self._onnx_session = session
        self._onnx_input_name = inp.name
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int):
            self._onnx_imgsz = int(inp.shape[2])

        meta = session.get_modelmeta().custom_metadata_map or {}
        raw_names = meta.get("names", "")
        if raw_names:
            try:
                parsed = ast.literal_eval(raw_names)
                if isinstance(parsed, dict):
                    self._onnx_names = {int(k): str(v) for k, v in parsed.items()}
            except (ValueError, SyntaxError):
                self._onnx_names = {}
        self._target_classes = self._resolve_phone_classes(self._onnx_names)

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

        if self.active_mode == "onnx":
            if image_data_url:
                with self.decode_image(image_data_url) as image:
                    detections = self._run_onnx(image)
            else:
                detections = []
        elif self.active_mode == "yolo":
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

    def _run_onnx(self, image: Image.Image) -> List[Detection]:
        orig_w, orig_h = image.size
        size = self._onnx_imgsz

        # Letterbox resize to preserve aspect ratio (matches Ultralytics preprocessing)
        scale = min(size / orig_w, size / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2

        resized = image.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        canvas.paste(resized, (pad_x, pad_y))

        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        blob = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]

        outputs = self._onnx_session.run(None, {self._onnx_input_name: blob})
        preds = np.squeeze(outputs[0], axis=0)
        if preds.ndim != 2 or preds.shape[0] < 5:
            return []
        preds = preds.T  # (num_anchors, 4 + num_classes)

        boxes_raw = preds[:, :4]
        scores_mat = preds[:, 4:]
        class_ids = np.argmax(scores_mat, axis=1)
        confidences = scores_mat[np.arange(scores_mat.shape[0]), class_ids]

        mask = confidences >= self.confidence_threshold
        if self._target_classes is not None:
            mask &= np.isin(class_ids, self._target_classes)

        if not np.any(mask):
            return []

        boxes_raw = boxes_raw[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        cx, cy, bw, bh = boxes_raw[:, 0], boxes_raw[:, 1], boxes_raw[:, 2], boxes_raw[:, 3]
        x1 = np.clip((cx - bw / 2.0 - pad_x) / scale, 0.0, float(orig_w))
        y1 = np.clip((cy - bh / 2.0 - pad_y) / scale, 0.0, float(orig_h))
        x2 = np.clip((cx + bw / 2.0 - pad_x) / scale, 0.0, float(orig_w))
        y2 = np.clip((cy + bh / 2.0 - pad_y) / scale, 0.0, float(orig_h))
        widths = np.maximum(0.0, x2 - x1)
        heights = np.maximum(0.0, y2 - y1)

        boxes_xywh = np.stack([x1, y1, widths, heights], axis=1)
        keep_indices: List[int] = []
        try:
            import cv2

            idxs = cv2.dnn.NMSBoxes(
                boxes_xywh.tolist(),
                confidences.tolist(),
                float(self.confidence_threshold),
                0.45,
            )
            if len(idxs) > 0:
                keep_indices = [int(i) for i in np.array(idxs).flatten().tolist()]
        except Exception:
            keep_indices = _nms_numpy(boxes_xywh, confidences, 0.45)

        detections: List[Detection] = []
        for idx in keep_indices[:5]:
            cls_id = int(class_ids[idx])
            raw_label = str(self._onnx_names.get(cls_id, "Smart Phone"))
            detections.append(
                Detection(
                    x=round(float(x1[idx]), 1),
                    y=round(float(y1[idx]), 1),
                    width=round(float(widths[idx]), 1),
                    height=round(float(heights[idx]), 1),
                    confidence=round(float(confidences[idx]), 4),
                    label=_normalize_label(raw_label),
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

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
                detections.append(
                    Detection(
                        x=round(x1, 1),
                        y=round(y1, 1),
                        width=round(x2 - x1, 1),
                        height=round(y2 - y1, 1),
                        confidence=round(conf, 4),
                        label=_normalize_label(raw_label),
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
