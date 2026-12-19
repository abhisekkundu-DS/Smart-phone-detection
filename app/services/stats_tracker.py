"""Thread-safe runtime statistics tracker for detection sessions."""

from __future__ import annotations

import threading
from typing import Dict


class StatsTracker:
    """Tracks frames processed, detections triggered, and latest inference metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames = 0
        self._detections = 0
        self._last_confidence = None
        self._last_inference_ms = 0.0

    def record_frame(self, detection_count: int, best_confidence: float | None, inference_ms: float) -> Dict:
        """Update counters for a processed frame and return the updated snapshot."""
        with self._lock:
            self._frames += 1
            self._detections += detection_count
            if best_confidence is not None:
                self._last_confidence = best_confidence
            self._last_inference_ms = inference_ms
            return self._snapshot_unlocked()

    def get_stats(self) -> Dict:
        """Return current session statistics."""
        with self._lock:
            return self._snapshot_unlocked()

    def reset(self) -> Dict:
        """Reset all counters to initial zero values."""
        with self._lock:
            self._frames = 0
            self._detections = 0
            self._last_confidence = None
            self._last_inference_ms = 0.0
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> Dict:
        return {
            "frames": self._frames,
            "detections": self._detections,
            "last_confidence": self._last_confidence,
            "last_inference_ms": self._last_inference_ms,
        }
