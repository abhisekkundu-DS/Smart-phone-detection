"""Web page routes serving pure HTML/CSS views for PhoneDetect AI."""

from flask import Blueprint, current_app, redirect, render_template, request, url_for

pages_bp = Blueprint("pages", __name__)

WRONG_CATEGORIES = [
    "Remote / Controller",
    "Calculator",
    "Wallet / Card",
    "Tablet / Screen",
    "Hand / Gesture",
    "Book / Notebook",
    "Other Object",
]


def _build_conic_gradient(slices: list[tuple[int, str]], fallback: str = "#e2e8f0") -> str:
    """Build a CSS conic-gradient(...) string for pure-CSS donut charts."""
    total = sum(val for val, _ in slices)
    if total <= 0:
        return f"conic-gradient({fallback} 0deg 360deg)"

    stops = []
    deg = 0.0
    for val, color in slices:
        if val <= 0:
            continue
        span = (val / total) * 360.0
        end_deg = min(360.0, deg + span)
        stops.append(f"{color} {deg:.2f}deg {end_deg:.2f}deg")
        deg = end_deg
    return f"conic-gradient({', '.join(stops)})"


@pages_bp.get("/")
def index():
    """Render the live detection page with server-rendered shift graph & gallery."""
    detector = current_app.extensions["detector"]
    tracker = current_app.extensions["stats_tracker"]
    snapshot_store = current_app.extensions["snapshot_store"]
    shift_store = current_app.extensions["shift_store"]

    shift_hours = request.args.get("hours", type=int) or 2
    shift_series = shift_store.get_series(shift_hours=shift_hours)
    shift_max = max([s["detections"] for s in shift_series["shifts"]] + [1])

    return render_template(
        "index.html",
        detector_mode=detector.active_mode,
        active_page="home",
        stats=tracker.get_stats(),
        snapshots=snapshot_store.list_snapshots(),
        shift_series=shift_series,
        shift_max=shift_max,
        confidence_threshold=round(detector.confidence_threshold, 2),
        threshold_options=[0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
    )


@pages_bp.post("/threshold")
def set_threshold_form():
    """HTML form action to update the detection confidence threshold."""
    raw_val = request.form.get("threshold", type=float)
    if raw_val is not None:
        try:
            current_app.extensions["detector"].set_confidence_threshold(raw_val)
        except ValueError:
            pass
    return redirect(url_for("pages.index"))


@pages_bp.post("/stats/reset")
def reset_stats_form():
    """HTML form action to reset live session statistics."""
    current_app.extensions["stats_tracker"].reset()
    return redirect(url_for("pages.index"))


@pages_bp.post("/snapshots/clear")
def clear_snapshots_form():
    """HTML form action to clear all saved snapshots."""
    current_app.extensions["snapshot_store"].clear()
    return redirect(url_for("pages.index"))


@pages_bp.post("/shifts/clear")
def clear_shifts_form():
    """HTML form action to clear today's shift counts."""
    hours = request.form.get("hours", type=int) or 2
    current_app.extensions["shift_store"].clear_day()
    return redirect(url_for("pages.index", hours=hours))


@pages_bp.get("/dashboard")
def dashboard():
    """Render the monthly and shift analytics dashboard in pure HTML/CSS."""
    detector = current_app.extensions["detector"]
    shift_store = current_app.extensions["shift_store"]

    month = request.args.get("month", type=str)
    hours = request.args.get("hours", type=int) or 2
    dash = shift_store.get_monthly_dashboard(month=month, shift_hours=hours)

    period_colors = ["#64748b", "#1b54f8", "#10b981", "#f59e0b"]
    periods = dash["period_distribution"]
    period_total = sum(p["detections"] for p in periods)
    donut_gradient = _build_conic_gradient(
        [(p["detections"], period_colors[idx % len(period_colors)]) for idx, p in enumerate(periods)]
    )

    shift_max = max([s["detections"] for s in dash["shift_series"]] + [1])
    daily_max = max([d["detections"] for d in dash["daily_series"]] + [1])

    return render_template(
        "dashboard.html",
        detector_mode=detector.active_mode,
        active_page="dashboard",
        dash=dash,
        shift_max=shift_max,
        daily_max=daily_max,
        period_colors=period_colors,
        period_total=period_total,
        donut_gradient=donut_gradient,
    )


@pages_bp.get("/review")
def review():
    """Render the horizontal detection review queue in pure HTML/CSS."""
    detector = current_app.extensions["detector"]
    snapshot_store = current_app.extensions["snapshot_store"]

    status_filter = request.args.get("status", "all").strip()
    search_query = request.args.get("q", "").strip()
    saved_id = request.args.get("saved", "").strip()

    all_snaps = snapshot_store.list_snapshots()
    counts = {
        "total": len(all_snaps),
        "confirmed": sum(1 for s in all_snaps if s.get("review_status") == "confirmed_phone"),
        "wrong": sum(1 for s in all_snaps if s.get("review_status") == "not_phone"),
    }
    counts["pending"] = counts["total"] - counts["confirmed"] - counts["wrong"]

    filtered = []
    q_lower = search_query.lower()
    for snap in all_snaps:
        status = snap.get("review_status", "pending")
        if status_filter != "all" and status != status_filter:
            continue
        if q_lower:
            hay = f"{snap.get('id', '')} {snap.get('wrong_category', '')} {snap.get('review_note', '')}".lower()
            if q_lower not in hay:
                continue
        filtered.append(snap)

    return render_template(
        "review.html",
        detector_mode=detector.active_mode,
        active_page="review",
        snapshots=filtered,
        counts=counts,
        status_filter=status_filter,
        search_query=search_query,
        saved_id=saved_id,
        wrong_categories=WRONG_CATEGORIES,
    )


@pages_bp.post("/review/<snap_id>")
def submit_review_form(snap_id: str):
    """Handle HTML form submission for reviewing a detection row."""
    quick_action = request.form.get("quick_action", "").strip()
    review_status = quick_action or request.form.get("review_status", "pending").strip()
    wrong_category = request.form.get("wrong_category", "")
    review_note = request.form.get("review_note", "")

    status_filter = request.form.get("status_filter", "all").strip()
    search_query = request.form.get("search_query", "").strip()

    snapshot_store = current_app.extensions["snapshot_store"]
    if review_status in ("pending", "confirmed_phone", "not_phone"):
        snapshot_store.update_review(
            snap_id=snap_id,
            review_status=review_status,
            wrong_category=wrong_category,
            review_note=review_note,
        )

    return redirect(
        url_for(
            "pages.review",
            status=status_filter,
            q=search_query,
            saved=snap_id,
        )
    )


@pages_bp.get("/review/dashboard")
def review_dashboard():
    """Render the model review analytics dashboard in pure HTML/CSS."""
    detector = current_app.extensions["detector"]
    snapshot_store = current_app.extensions["snapshot_store"]
    analytics = snapshot_store.get_review_analytics()

    outcome_colors = ["#10b981", "#ef4444", "#f59e0b"]
    outcomes = analytics["outcome_distribution"]
    outcome_total = sum(o["count"] for o in outcomes)
    donut_gradient = _build_conic_gradient(
        [(o["count"], outcome_colors[idx % len(outcome_colors)]) for idx, o in enumerate(outcomes)]
    )

    conf_max = max(
        [max(b["confirmed"], b["not_phone"]) for b in analytics["confidence_buckets"]] + [1]
    )
    wrong_max = max(
        [c["count"] for c in analytics["wrong_categories"]] + [1]
    )

    return render_template(
        "review_dashboard.html",
        detector_mode=detector.active_mode,
        active_page="review_dashboard",
        analytics=analytics,
        outcome_colors=outcome_colors,
        outcome_total=outcome_total,
        donut_gradient=donut_gradient,
        conf_max=conf_max,
        wrong_max=wrong_max,
    )
