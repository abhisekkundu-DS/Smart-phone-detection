"""JSON-backed persistence service for detection snapshots and human reviews."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

VALID_REVIEW_STATUSES = ("pending", "confirmed_phone", "not_phone")


class SnapshotStore:
    """Thread-safe store for saving, listing, reviewing, exporting, and clearing snapshots."""

    def __init__(self, storage_file: Path, max_items: int = 50) -> None:
        self.storage_file = Path(storage_file)
        self.max_items = max_items
        self._lock = threading.Lock()
        self.storage_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.storage_file.exists():
            self._write_all([])

    def _read_all(self) -> List[Dict]:
        try:
            content = self.storage_file.read_text(encoding="utf-8")
            data = json.loads(content)
            if not isinstance(data, list):
                return []
            return [self._normalize_snapshot(item) for item in data if isinstance(item, dict)]
        except (OSError, json.JSONDecodeError):
            return []

    @staticmethod
    def _normalize_snapshot(snap: Dict) -> Dict:
        """Ensure legacy snapshots include default review metadata fields."""
        snap.setdefault("model_label", "Smart Phone")
        snap.setdefault("predicted_phone", True)
        snap.setdefault("review_status", "pending")
        snap.setdefault("wrong_category", "")
        snap.setdefault("review_note", "")
        snap.setdefault("reviewed_at", None)
        return snap

    def _write_all(self, snapshots: List[Dict]) -> None:
        self.storage_file.write_text(json.dumps(snapshots, indent=2), encoding="utf-8")

    def list_snapshots(self) -> List[Dict]:
        """Return snapshots ordered newest-first."""
        with self._lock:
            return self._read_all()

    def add_snapshot(
        self,
        image: str,
        confidence: float,
        source: str = "auto",
        bbox: Optional[Dict] = None,
        model_label: str = "Smart Phone",
        predicted_phone: bool = True,
    ) -> Dict:
        """Persist a new snapshot and enforce the max_items cap."""
        now = datetime.now(timezone.utc)
        snap = {
            "id": f"snap_{int(time.time() * 1000)}_{uuid.uuid4().hex[:4]}",
            "timestamp": now.isoformat(),
            "timeLabel": now.astimezone().strftime("%H:%M:%S"),
            "confidence": float(confidence),
            "source": source,
            "bbox": bbox,
            "model_label": model_label,
            "predicted_phone": bool(predicted_phone),
            "review_status": "pending",
            "wrong_category": "",
            "review_note": "",
            "reviewed_at": None,
            "image": image,
        }
        with self._lock:
            snapshots = self._read_all()
            snapshots.insert(0, snap)
            snapshots = snapshots[: self.max_items]
            self._write_all(snapshots)
        return snap

    def update_review(
        self,
        snap_id: str,
        review_status: str,
        wrong_category: str = "",
        review_note: str = "",
    ) -> Optional[Dict]:
        """Update human verification verdict and notes for a detection snapshot."""
        if review_status not in VALID_REVIEW_STATUSES:
            raise ValueError(f"Invalid review_status '{review_status}'.")

        clean_category = wrong_category.strip() if review_status == "not_phone" else ""
        clean_note = review_note.strip()
        reviewed_at = (
            datetime.now(timezone.utc).isoformat() if review_status != "pending" else None
        )

        with self._lock:
            snapshots = self._read_all()
            target = None
            for snap in snapshots:
                if snap.get("id") == snap_id:
                    snap["review_status"] = review_status
                    snap["wrong_category"] = clean_category
                    snap["review_note"] = clean_note
                    snap["reviewed_at"] = reviewed_at
                    target = snap
                    break

            if target is not None:
                self._write_all(snapshots)
            return target

    def get_review_analytics(self) -> Dict:
        """Compute model evaluation metrics and breakdowns from reviewed detections."""
        snapshots = self.list_snapshots()
        total = len(snapshots)
        confirmed = [s for s in snapshots if s["review_status"] == "confirmed_phone"]
        wrong = [s for s in snapshots if s["review_status"] == "not_phone"]
        pending = [s for s in snapshots if s["review_status"] == "pending"]

        reviewed_count = len(confirmed) + len(wrong)
        tp = sum(1 for s in confirmed if s.get("predicted_phone", True))
        fp = sum(1 for s in wrong if s.get("predicted_phone", True))
        fn = sum(1 for s in confirmed if not s.get("predicted_phone", True))
        tn = sum(1 for s in wrong if not s.get("predicted_phone", True))

        accuracy_pct = round(((tp + tn) / reviewed_count) * 100, 1) if reviewed_count else 0.0
        fp_pct = round((fp / reviewed_count) * 100, 1) if reviewed_count else 0.0
        precision_pct = round((tp / (tp + fp)) * 100, 1) if (tp + fp) else 0.0
        recall_pct = round((tp / (tp + fn)) * 100, 1) if (tp + fn) else 0.0
        f1_pct = (
            round((2 * precision_pct * recall_pct) / (precision_pct + recall_pct), 1)
            if (precision_pct + recall_pct)
            else 0.0
        )

        buckets = [
            ("40–60%", 0.0, 0.60),
            ("60–75%", 0.60, 0.75),
            ("75–90%", 0.75, 0.90),
            ("90–100%", 0.90, 1.01),
        ]
        confidence_buckets = []
        for label, low, high in buckets:
            in_bucket = [s for s in snapshots if low <= float(s.get("confidence", 0)) < high]
            confidence_buckets.append(
                {
                    "label": label,
                    "confirmed": sum(1 for s in in_bucket if s["review_status"] == "confirmed_phone"),
                    "not_phone": sum(1 for s in in_bucket if s["review_status"] == "not_phone"),
                    "pending": sum(1 for s in in_bucket if s["review_status"] == "pending"),
                }
            )

        cat_counts = Counter(
            (s.get("wrong_category") or "Unspecified") for s in wrong
        )
        wrong_categories = [
            {"category": cat, "count": count}
            for cat, count in cat_counts.most_common()
        ]

        recent_false_positives = [
            {
                "id": s["id"],
                "timeLabel": s.get("timeLabel", ""),
                "confidence": s.get("confidence", 0.0),
                "model_label": s.get("model_label", "Smart Phone"),
                "wrong_category": s.get("wrong_category") or "Unspecified",
                "review_note": s.get("review_note") or "No note provided",
                "reviewed_at": s.get("reviewed_at"),
                "image": s.get("image", ""),
            }
            for s in wrong[:15]
        ]

        return {
            "summary": {
                "total_detections": total,
                "reviewed_count": reviewed_count,
                "pending_count": len(pending),
                "confirmed_count": len(confirmed),
                "not_phone_count": len(wrong),
                "accuracy_pct": accuracy_pct,
                "false_positive_pct": fp_pct,
                "precision_pct": precision_pct,
                "recall_pct": recall_pct,
                "f1_pct": f1_pct,
            },
            "confusion_matrix": {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            },
            "outcome_distribution": [
                {"label": "Confirmed Phone", "count": len(confirmed)},
                {"label": "Not a Phone (Wrong)", "count": len(wrong)},
                {"label": "Pending Review", "count": len(pending)},
            ],
            "confidence_buckets": confidence_buckets,
            "wrong_categories": wrong_categories,
            "recent_false_positives": recent_false_positives,
        }

    def clear(self) -> int:
        """Delete all saved snapshots and return the count removed."""
        with self._lock:
            count = len(self._read_all())
            self._write_all([])
        return count
