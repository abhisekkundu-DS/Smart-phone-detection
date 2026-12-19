"""Automated tests for PhoneDetect AI Flask application."""

import base64
import io
import json
import pytest
from PIL import Image

from datetime import datetime, timezone

from app import create_app
from app.services.shift_store import ShiftStore
from config import Config, TestConfig


@pytest.fixture()
def client(tmp_path):
    class TempTestConfig(TestConfig):
        DATA_DIR = tmp_path
        SNAPSHOTS_FILE = tmp_path / "snapshots.json"
        SHIFTS_FILE = tmp_path / "shift_stats.json"

    flask_app = create_app(TempTestConfig)
    with flask_app.test_client() as test_client:
        yield test_client


def test_index_renders_dashboard(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"PhoneDetect" in res.data
    assert b"Start Detection" in res.data
    assert b"shiftChartWrap" in res.data
    assert b"/dashboard" in res.data
    assert b"webcam.js" in res.data


def test_dashboard_page_renders(client):
    res = client.get("/dashboard?hours=2")
    assert res.status_code == 200
    assert b"Shift &amp; Monthly Analytics" in res.data
    assert b"css-donut" in res.data
    assert b"css-bar-chart" in res.data
    assert b"css-hbar-list" in res.data
    assert b"<script" not in res.data


def test_review_pages_render(client):
    rev_res = client.get("/review")
    assert rev_res.status_code == 200
    assert b"Model Detection Review" in rev_res.data
    assert b"reviewTableBody" in rev_res.data
    assert b"<script" not in rev_res.data

    dash_res = client.get("/review/dashboard")
    assert dash_res.status_code == 200
    assert b"Model Review Analytics Dashboard" in dash_res.data
    assert b"css-donut" in dash_res.data
    assert b"css-bar-chart grouped" in dash_res.data
    assert b"<script" not in dash_res.data


def test_static_assets_served(client):
    assets = [
        "/static/css/variables.css",
        "/static/css/layout.css",
        "/static/css/components.css",
        "/static/js/webcam.js",
    ]
    for path in assets:
        res = client.get(path)
        assert res.status_code == 200, f"Failed to load {path}"


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["detector_mode"] == "mock"
    assert data["confidence_threshold"] == 0.7


def test_threshold_api_and_form_update(client):
    page = client.get("/")
    assert page.status_code == 200
    assert b"thresholdSelect" in page.data

    get_res = client.get("/api/threshold")
    assert get_res.status_code == 200
    assert get_res.get_json()["confidence_threshold"] == 0.7

    post_res = client.post("/api/threshold", json={"threshold": 0.8})
    assert post_res.status_code == 200
    assert post_res.get_json()["confidence_threshold"] == 0.8
    assert client.application.extensions["detector"].confidence_threshold == 0.8

    bad_res = client.post("/api/threshold", json={"threshold": 1.5})
    assert bad_res.status_code == 400

    form_res = client.post("/threshold", data={"threshold": "0.55"}, follow_redirects=True)
    assert form_res.status_code == 200
    assert client.application.extensions["detector"].confidence_threshold == 0.55


def test_detect_and_stats_reset(client):
    res = client.post("/api/detect", json={"width": 1280, "height": 720})
    assert res.status_code == 200
    data = res.get_json()
    assert "detections" in data
    assert "inference_ms" in data
    assert data["stats"]["frames"] == 1

    reset_res = client.post("/api/stats/reset")
    assert reset_res.status_code == 200
    assert reset_res.get_json()["frames"] == 0


def test_confidence_persists_across_empty_frames(client):
    tracker = client.application.extensions["stats_tracker"]
    tracker.record_frame(1, 0.874, 12.0)
    # Subsequent frame with 0 detections should keep last_confidence instead of wiping it to None
    stats = tracker.record_frame(0, None, 10.0)
    assert stats["last_confidence"] == 0.874

    page = client.get("/")
    assert page.status_code == 200
    assert b"87.4" in page.data

    client.post("/api/stats/reset")
    assert tracker.get_stats()["last_confidence"] is None


def test_snapshot_crud_and_export(client):
    empty_res = client.get("/api/snapshots")
    assert empty_res.status_code == 200
    assert empty_res.get_json()["snapshots"] == []

    create_res = client.post(
        "/api/snapshots",
        json={
            "image": "data:image/jpeg;base64,/9j/4AAQSkZJRg==",
            "confidence": 0.91,
            "source": "manual",
        },
    )
    assert create_res.status_code == 201
    snap = create_res.get_json()["snapshot"]
    assert snap["confidence"] == 0.91
    assert snap["source"] == "manual"

    list_res = client.get("/api/snapshots")
    assert len(list_res.get_json()["snapshots"]) == 1

    export_res = client.get("/api/snapshots/export")
    assert export_res.status_code == 200
    exported = json.loads(export_res.data.decode("utf-8"))
    assert len(exported) == 1

    clear_res = client.delete("/api/snapshots")
    assert clear_res.status_code == 200
    assert clear_res.get_json()["cleared"] == 1


def test_shift_store_and_endpoints(tmp_path):
    store = ShiftStore(tmp_path / "shift_stats.json", default_shift_hours=2)
    t1 = datetime(2026, 12, 19, 9, 15, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 19, 14, 30, tzinfo=timezone.utc)
    store.record_detections(3, when=t1)
    store.record_detections(2, when=t2)

    series_2h = store.get_series(shift_hours=2, when=t2)
    assert len(series_2h["shifts"]) == 12
    assert series_2h["total"] == 5
    assert series_2h["current_shift"] == "14–16"
    by_label = {s["label"]: s for s in series_2h["shifts"]}
    assert by_label["08–10"]["detections"] == 3
    assert by_label["14–16"]["detections"] == 2
    assert by_label["14–16"]["is_current"] is True

    series_4h = store.get_series(shift_hours=4, when=t2)
    assert len(series_4h["shifts"]) == 6
    assert {s["label"]: s["detections"] for s in series_4h["shifts"]}["08–12"] == 3

    class ShiftTestConfig(TestConfig):
        DATA_DIR = tmp_path
        SNAPSHOTS_FILE = tmp_path / "snapshots.json"
        SHIFTS_FILE = tmp_path / "api_shifts.json"

    flask_app = create_app(ShiftTestConfig)
    with flask_app.test_client() as api_client:
        flask_app.extensions["shift_store"].record_detections(4)
        res = api_client.get("/api/shifts?hours=2")
        assert res.status_code == 200
        payload = res.get_json()
        assert len(payload["shifts"]) == 12
        assert payload["total"] == 4

        cleared = api_client.delete("/api/shifts?hours=2")
        assert cleared.status_code == 200
        assert cleared.get_json()["total"] == 0


def test_monthly_dashboard_aggregation_and_api(tmp_path):
    store = ShiftStore(tmp_path / "monthly_shifts.json", default_shift_hours=2)
    d1 = datetime(2026, 12, 5, 9, 10, tzinfo=timezone.utc)
    d2 = datetime(2026, 12, 19, 15, 20, tzinfo=timezone.utc)
    store.record_detections(6, when=d1)
    store.record_detections(4, when=d2)

    dash = store.get_monthly_dashboard(month="2026-12", shift_hours=2, when=d2)
    assert dash["month"] == "2026-12"
    assert dash["summary"]["month_total"] == 10
    assert dash["summary"]["today_total"] == 4
    assert dash["summary"]["active_days"] == 2
    assert dash["summary"]["daily_avg"] == 5.0
    assert dash["summary"]["peak_shift"] == {"label": "08–10", "detections": 6}
    assert dash["summary"]["peak_day"] == {"date": "2026-12-05", "day": 5, "detections": 6}
    assert len(dash["daily_series"]) == 31
    assert len(dash["shift_series"]) == 12
    assert sum(p["detections"] for p in dash["period_distribution"]) == 10

    class DashTestConfig(TestConfig):
        DATA_DIR = tmp_path
        SNAPSHOTS_FILE = tmp_path / "snapshots.json"
        SHIFTS_FILE = tmp_path / "monthly_api_shifts.json"

    flask_app = create_app(DashTestConfig)
    flask_app.extensions["shift_store"].record_detections(3, when=d1)
    with flask_app.test_client() as api_client:
        res = api_client.get("/api/dashboard?month=2026-12&hours=2")
        assert res.status_code == 200
        body = res.get_json()
        assert body["summary"]["month_total"] == 3
        assert len(body["daily_series"]) == 31
        assert len(body["shift_series"]) == 12


def test_review_workflow_and_review_dashboard_api(client):
    img = "data:image/jpeg;base64,/9j/4AAQSkZJRg=="
    s1 = client.post("/api/snapshots", json={"image": img, "confidence": 0.92}).get_json()["snapshot"]
    s2 = client.post("/api/snapshots", json={"image": img, "confidence": 0.52}).get_json()["snapshot"]
    s3 = client.post("/api/snapshots", json={"image": img, "confidence": 0.68}).get_json()["snapshot"]

    ok_rev = client.patch(
        f"/api/snapshots/{s1['id']}/review",
        json={"review_status": "confirmed_phone", "review_note": "Clear phone"},
    )
    assert ok_rev.status_code == 200
    assert ok_rev.get_json()["snapshot"]["review_status"] == "confirmed_phone"

    wrong_rev = client.patch(
        f"/api/snapshots/{s2['id']}/review",
        json={
            "review_status": "not_phone",
            "wrong_category": "Remote / Controller",
            "review_note": "TV remote detected as phone",
        },
    )
    assert wrong_rev.status_code == 200
    wrong_snap = wrong_rev.get_json()["snapshot"]
    assert wrong_snap["review_status"] == "not_phone"
    assert wrong_snap["wrong_category"] == "Remote / Controller"
    assert wrong_snap["review_note"] == "TV remote detected as phone"

    bad_status = client.patch(
        f"/api/snapshots/{s3['id']}/review",
        json={"review_status": "invalid_choice"},
    )
    assert bad_status.status_code == 400

    missing = client.patch(
        "/api/snapshots/snap_missing/review",
        json={"review_status": "not_phone"},
    )
    assert missing.status_code == 404

    dash = client.get("/api/review/dashboard").get_json()
    assert dash["summary"]["total_detections"] == 3
    assert dash["summary"]["reviewed_count"] == 2
    assert dash["summary"]["pending_count"] == 1
    assert dash["summary"]["confirmed_count"] == 1
    assert dash["summary"]["not_phone_count"] == 1
    assert dash["summary"]["accuracy_pct"] == 50.0
    assert dash["summary"]["false_positive_pct"] == 50.0
    assert dash["confusion_matrix"] == {"tp": 1, "fp": 1, "fn": 0, "tn": 0}
    assert dash["summary"]["precision_pct"] == 50.0
    assert dash["summary"]["recall_pct"] == 100.0
    assert dash["wrong_categories"] == [{"category": "Remote / Controller", "count": 1}]
    assert len(dash["recent_false_positives"]) == 1
    assert dash["recent_false_positives"][0]["id"] == s2["id"]

    # Manual snapshot with predicted_phone=False reviewed as phone -> FN, not_phone -> TN
    s_fn = client.post(
        "/api/snapshots",
        json={"image": img, "confidence": 1.0, "source": "manual", "predicted_phone": False},
    ).get_json()["snapshot"]
    s_tn = client.post(
        "/api/snapshots",
        json={"image": img, "confidence": 1.0, "source": "manual", "predicted_phone": False},
    ).get_json()["snapshot"]
    client.patch(f"/api/snapshots/{s_fn['id']}/review", json={"review_status": "confirmed_phone"})
    client.patch(f"/api/snapshots/{s_tn['id']}/review", json={"review_status": "not_phone"})
    dash2 = client.get("/api/review/dashboard").get_json()
    assert dash2["confusion_matrix"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert dash2["summary"]["precision_pct"] == 50.0
    assert dash2["summary"]["recall_pct"] == 50.0
    assert dash2["summary"]["f1_pct"] == 50.0


def test_html_form_review_submission_and_filters(client):
    img = "data:image/jpeg;base64,/9j/4AAQSkZJRg=="
    snap = client.post("/api/snapshots", json={"image": img, "confidence": 0.55}).get_json()["snapshot"]

    form_res = client.post(
        f"/review/{snap['id']}",
        data={
            "quick_action": "not_phone",
            "wrong_category": "Calculator",
            "review_note": "Desk calculator flagged as phone",
            "status_filter": "all",
            "search_query": "",
        },
        follow_redirects=True,
    )
    assert form_res.status_code == 200
    assert b"Calculator" in form_res.data
    assert b"Desk calculator flagged as phone" in form_res.data

    dash_html = client.get("/review/dashboard")
    assert dash_html.status_code == 200
    assert b"Confusion Matrix" in dash_html.data
    assert b"True Positive (TP)" in dash_html.data
    assert b"Calculator" in dash_html.data
    assert b"Desk calculator flagged as phone" in dash_html.data

    reset_res = client.post("/stats/reset", follow_redirects=True)
    assert reset_res.status_code == 200
    clear_shift_res = client.post("/shifts/clear", data={"hours": "2"}, follow_redirects=True)
    assert clear_shift_res.status_code == 200
    clear_snaps_res = client.post("/snapshots/clear", follow_redirects=True)
    assert clear_snaps_res.status_code == 200


def test_custom_onnx_model_loads_and_infers(tmp_path):
    class OnnxTestConfig(Config):
        TESTING = True
        DATA_DIR = tmp_path
        SNAPSHOTS_FILE = tmp_path / "snapshots.json"
        SHIFTS_FILE = tmp_path / "shift_stats.json"

    flask_app = create_app(OnnxTestConfig)
    detector = flask_app.extensions["detector"]
    assert detector.active_mode == "onnx"
    assert detector.onnx_model_path.endswith("best_100-epoches.onnx")
    assert detector.confidence_threshold == 0.7
    with flask_app.test_client() as onnx_client:
        health = onnx_client.get("/api/health").get_json()
        assert health["detector_mode"] == "onnx"

        buf = io.BytesIO()
        Image.new("RGB", (320, 240), color=(0, 0, 0)).save(buf, format="JPEG")
        data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        res = onnx_client.post(
            "/api/detect",
            json={"image": data_url, "width": 320, "height": 240},
        )
        assert res.status_code == 200
        payload = res.get_json()
        assert payload["mode"] == "onnx"
        assert isinstance(payload["detections"], list)
        assert payload["inference_ms"] >= 0
