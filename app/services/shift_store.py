"""Lightweight JSON-backed shift time-series store for detection counts."""

from __future__ import annotations

import calendar
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

ALLOWED_SHIFT_HOURS = (1, 2, 4, 6, 8)
MAX_DAYS_KEPT = 365


class ShiftStore:
    """Tracks mobile phone detections bucketed by local hour for shift reporting."""

    def __init__(self, storage_file: Path, default_shift_hours: int = 2) -> None:
        self.storage_file = Path(storage_file)
        self.default_shift_hours = (
            default_shift_hours if default_shift_hours in ALLOWED_SHIFT_HOURS else 2
        )
        self._lock = threading.Lock()
        self.storage_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.storage_file.exists():
            self._write_all({})

    def _read_all(self) -> Dict[str, Dict[str, int]]:
        try:
            data = json.loads(self.storage_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_all(self, data: Dict[str, Dict[str, int]]) -> None:
        # Keep only the most recent MAX_DAYS_KEPT dates so memory/disk stay tiny.
        if len(data) > MAX_DAYS_KEPT:
            for old_day in sorted(data.keys())[:-MAX_DAYS_KEPT]:
                data.pop(old_day, None)
        self.storage_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @staticmethod
    def _local_now() -> datetime:
        return datetime.now().astimezone()

    @staticmethod
    def normalize_shift_hours(shift_hours: Optional[int], fallback: int = 2) -> int:
        if shift_hours in ALLOWED_SHIFT_HOURS:
            return int(shift_hours)
        return fallback

    def record_detections(self, count: int, when: Optional[datetime] = None) -> None:
        """Increment the hourly detection counter for the given local timestamp."""
        if count <= 0:
            return
        ts = when or self._local_now()
        day_key = ts.strftime("%Y-%m-%d")
        hour_key = f"{ts.hour:02d}"

        with self._lock:
            data = self._read_all()
            day_buckets = data.setdefault(day_key, {})
            day_buckets[hour_key] = int(day_buckets.get(hour_key, 0)) + int(count)
            self._write_all(data)

    def get_series(
        self,
        shift_hours: Optional[int] = None,
        when: Optional[datetime] = None,
    ) -> Dict:
        """Build the 24-hour shift time-series payload for today's date."""
        hours = self.normalize_shift_hours(shift_hours, self.default_shift_hours)
        ts = when or self._local_now()
        day_key = ts.strftime("%Y-%m-%d")
        current_hour = ts.hour

        with self._lock:
            data = self._read_all()
            day_buckets = data.get(day_key, {})

        shifts: List[Dict] = []
        current_shift_label = ""
        total = 0

        for start_hour in range(0, 24, hours):
            end_hour = min(24, start_hour + hours)
            bucket_total = sum(
                int(day_buckets.get(f"{h:02d}", 0)) for h in range(start_hour, end_hour)
            )
            label = f"{start_hour:02d}–{end_hour:02d}"
            is_current = start_hour <= current_hour < end_hour
            if is_current:
                current_shift_label = label
            total += bucket_total
            shifts.append(
                {
                    "label": label,
                    "start_hour": start_hour,
                    "end_hour": end_hour,
                    "detections": bucket_total,
                    "is_current": is_current,
                }
            )

        return {
            "date": day_key,
            "shift_hours": hours,
            "total": total,
            "current_shift": current_shift_label,
            "shifts": shifts,
        }

    def clear_day(self, when: Optional[datetime] = None) -> None:
        """Clear shift counts for today's local date."""
        ts = when or self._local_now()
        day_key = ts.strftime("%Y-%m-%d")
        with self._lock:
            data = self._read_all()
            data.pop(day_key, None)
            self._write_all(data)

    def get_monthly_dashboard(
        self,
        month: Optional[str] = None,
        shift_hours: Optional[int] = None,
        when: Optional[datetime] = None,
    ) -> Dict:
        """Aggregate shift and daily detection metrics for a given YYYY-MM month."""
        ts = when or self._local_now()
        hours = self.normalize_shift_hours(shift_hours, self.default_shift_hours)
        target_month = self._parse_month(month, ts)
        year, mon = map(int, target_month.split("-"))
        days_in_month = calendar.monthrange(year, mon)[1]
        today_key = ts.strftime("%Y-%m-%d")

        with self._lock:
            data = self._read_all()

        available_months = sorted({k[:7] for k in data.keys() if len(k) >= 7} | {ts.strftime("%Y-%m")})
        hourly_totals = [0] * 24
        daily_series: List[Dict] = []
        month_total = 0
        active_days = 0
        peak_day = {"date": f"{target_month}-01", "day": 1, "detections": 0}

        for day_num in range(1, days_in_month + 1):
            day_key = f"{target_month}-{day_num:02d}"
            day_buckets = data.get(day_key, {})
            day_total = 0
            for h in range(24):
                val = int(day_buckets.get(f"{h:02d}", 0))
                hourly_totals[h] += val
                day_total += val

            if day_total > 0:
                active_days += 1
            if day_total > peak_day["detections"]:
                peak_day = {"date": day_key, "day": day_num, "detections": day_total}

            month_total += day_total
            daily_series.append(
                {
                    "day": day_num,
                    "date": day_key,
                    "detections": day_total,
                    "is_today": day_key == today_key,
                }
            )

        today_buckets = data.get(today_key, {})
        today_total = sum(int(today_buckets.get(f"{h:02d}", 0)) for h in range(24))

        shift_series: List[Dict] = []
        peak_shift = {"label": f"00–{hours:02d}", "detections": 0}
        for start_hour in range(0, 24, hours):
            end_hour = min(24, start_hour + hours)
            val = sum(hourly_totals[h] for h in range(start_hour, end_hour))
            label = f"{start_hour:02d}–{end_hour:02d}"
            if val > peak_shift["detections"]:
                peak_shift = {"label": label, "detections": val}
            shift_series.append(
                {
                    "label": label,
                    "start_hour": start_hour,
                    "end_hour": end_hour,
                    "detections": val,
                }
            )

        periods = [
            ("Night (00–06)", 0, 6),
            ("Morning (06–12)", 6, 12),
            ("Afternoon (12–18)", 12, 18),
            ("Evening (18–24)", 18, 24),
        ]
        period_distribution = [
            {
                "label": label,
                "detections": sum(hourly_totals[h] for h in range(start_h, end_h)),
            }
            for label, start_h, end_h in periods
        ]

        return {
            "month": target_month,
            "month_label": datetime(year, mon, 1).strftime("%B %Y"),
            "available_months": available_months,
            "shift_hours": hours,
            "summary": {
                "month_total": month_total,
                "today_total": today_total,
                "active_days": active_days,
                "daily_avg": round(month_total / active_days, 1) if active_days else 0.0,
                "peak_shift": peak_shift,
                "peak_day": peak_day,
            },
            "daily_series": daily_series,
            "shift_series": shift_series,
            "period_distribution": period_distribution,
        }

    @staticmethod
    def _parse_month(month: Optional[str], fallback_ts: datetime) -> str:
        if month and len(month) == 7 and month[4] == "-":
            try:
                year, mon = int(month[:4]), int(month[5:7])
                if 1 <= mon <= 12 and 2000 <= year <= 2100:
                    return f"{year:04d}-{mon:02d}"
            except ValueError:
                pass
        return fallback_ts.strftime("%Y-%m")
