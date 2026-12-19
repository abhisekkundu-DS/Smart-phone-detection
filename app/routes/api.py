"""REST API endpoints for detection, statistics, and snapshot management."""

import json
import time
from flask import Blueprint, Response, current_app, jsonify, request

api_bp = Blueprint("api", __name__)


@api_bp.get("/health")
def health():
    """Return service health status and active detector backend."""
    detector = current_app.extensions["detector"]
    return jsonify(
        {
            "status": "ok",
            "detector_mode": detector.active_mode,
            "confidence_threshold": detector.confidence_threshold,
        }
    )


@api_bp.get("/threshold")
def get_threshold():
    """Return the active detection confidence threshold."""
    detector = current_app.extensions["detector"]
    return jsonify({"confidence_threshold": detector.confidence_threshold})


@api_bp.post("/threshold")
def update_threshold():
    """Update the detection confidence threshold at runtime."""
    payload = request.get_json(silent=True) or {}
    raw_val = payload.get("threshold")
    if raw_val is None:
        return jsonify({"error": "Field 'threshold' is required."}), 400

    detector = current_app.extensions["detector"]
    try:
        updated = detector.set_confidence_threshold(float(raw_val))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({"confidence_threshold": updated})


@api_bp.post("/detect")
def detect():
    """Run phone detection on a submitted frame and update live statistics."""
    payload = request.get_json(silent=True) or {}
    image = payload.get("image")
    frame_width = int(payload.get("width", 1280))
    frame_height = int(payload.get("height", 720))

    detector = current_app.extensions["detector"]
    tracker = current_app.extensions["stats_tracker"]

    try:
        detections, inference_ms = detector.detect_from_data_url(
            image_data_url=image,
            frame_width=frame_width,
            frame_height=frame_height,
        )
    except Exception as exc:
        return jsonify({"error": f"Detection failed: {exc}"}), 400

    best_conf = detections[0].confidence if detections else None
    stats = tracker.record_frame(len(detections), best_conf, inference_ms)
    if detections:
        current_app.extensions["shift_store"].record_detections(len(detections))

    return jsonify(
        {
            "mode": detector.active_mode,
            "confidence_threshold": detector.confidence_threshold,
            "detections": [d.to_dict() for d in detections],
            "inference_ms": inference_ms,
            "stats": stats,
        }
    )


@api_bp.get("/stats")
def get_stats():
    """Return current session statistics."""
    tracker = current_app.extensions["stats_tracker"]
    return jsonify(tracker.get_stats())


@api_bp.post("/stats/reset")
def reset_stats():
    """Reset session statistics counters."""
    tracker = current_app.extensions["stats_tracker"]
    return jsonify(tracker.reset())


@api_bp.get("/shifts")
def get_shifts():
    """Return detection counts grouped by shift intervals (default 2-hour shifts)."""
    hours = request.args.get("hours", type=int)
    shift_store = current_app.extensions["shift_store"]
    return jsonify(shift_store.get_series(shift_hours=hours))


@api_bp.delete("/shifts")
def clear_shifts():
    """Clear today's shift detection counts and return the empty series."""
    hours = request.args.get("hours", type=int)
    shift_store = current_app.extensions["shift_store"]
    shift_store.clear_day()
    return jsonify(shift_store.get_series(shift_hours=hours))


@api_bp.get("/dashboard")
def get_dashboard_data():
    """Return monthly + shift analytics data for the dashboard page."""
    month = request.args.get("month", type=str)
    hours = request.args.get("hours", type=int)
    shift_store = current_app.extensions["shift_store"]
    return jsonify(shift_store.get_monthly_dashboard(month=month, shift_hours=hours))


@api_bp.get("/snapshots")
def list_snapshots():
    """List saved snapshots ordered newest-first."""
    store = current_app.extensions["snapshot_store"]
    return jsonify({"snapshots": store.list_snapshots()})


@api_bp.post("/snapshots")
def create_snapshot():
    """Save a new snapshot image and metadata."""
    payload = request.get_json(silent=True) or {}
    image = payload.get("image")
    if not image or not isinstance(image, str):
        return jsonify({"error": "Field 'image' is required."}), 400

    confidence = float(payload.get("confidence", 1.0))
    source = str(payload.get("source", "auto"))
    bbox = payload.get("bbox")
    model_label = str(payload.get("model_label", "Smart Phone"))
    predicted_phone = bool(payload.get("predicted_phone", True))

    store = current_app.extensions["snapshot_store"]
    snap = store.add_snapshot(
        image=image,
        confidence=confidence,
        source=source,
        bbox=bbox,
        model_label=model_label,
        predicted_phone=predicted_phone,
    )
    return jsonify({"snapshot": snap}), 201


@api_bp.route("/snapshots/<snap_id>/review", methods=["PATCH", "POST"])
def review_snapshot(snap_id: str):
    """Save human verification verdict (phone vs wrong detection) and notes."""
    payload = request.get_json(silent=True) or {}
    review_status = str(payload.get("review_status", "")).strip()
    wrong_category = str(payload.get("wrong_category", ""))
    review_note = str(payload.get("review_note", ""))

    store = current_app.extensions["snapshot_store"]
    try:
        updated = store.update_review(
            snap_id=snap_id,
            review_status=review_status,
            wrong_category=wrong_category,
            review_note=review_note,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if updated is None:
        return jsonify({"error": f"Snapshot '{snap_id}' not found."}), 404

    return jsonify({"snapshot": updated})


@api_bp.get("/review/dashboard")
def get_review_dashboard():
    """Return model accuracy & false-positive analytics derived from reviews."""
    store = current_app.extensions["snapshot_store"]
    return jsonify(store.get_review_analytics())


@api_bp.delete("/snapshots")
def clear_snapshots():
    """Delete all saved snapshots."""
    store = current_app.extensions["snapshot_store"]
    removed = store.clear()
    return jsonify({"cleared": removed})


@api_bp.get("/snapshots/export")
def export_snapshots():
    """Download all saved snapshots as a JSON file."""
    store = current_app.extensions["snapshot_store"]
    snapshots = store.list_snapshots()
    filename = f"snapshots-{int(time.time() * 1000)}.json"
    return Response(
        json.dumps(snapshots, indent=2),
        mimetype="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
