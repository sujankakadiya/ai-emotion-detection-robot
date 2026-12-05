from __future__ import annotations

import csv
import io
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any

from bson import ObjectId
from pymongo.database import Database

from database.history import get_user_history, safe_confidence
from utils.emotion_detector import SUPPORTED_EMOTIONS
from utils.helpers import format_timestamp


def resolve_report_date_range(
    period: str,
    custom_start: date | None = None,
    custom_end: date | None = None,
    reference_now: datetime | None = None,
) -> tuple[date, date]:
    """Resolve consistent UTC start/end dates for Daily, Weekly, Monthly, or Custom reports."""
    now_utc = reference_now.astimezone(timezone.utc) if reference_now else datetime.now(timezone.utc)
    today = now_utc.date()
    norm_period = (period or "Weekly").strip().lower()

    if norm_period == "daily":
        return today, today
    if norm_period == "weekly":
        return today - timedelta(days=6), today
    if norm_period == "monthly":
        return today - timedelta(days=29), today
    # Custom Date Range
    start_dt = custom_start or (today - timedelta(days=6))
    end_dt = custom_end or today
    if start_dt > end_dt:
        raise ValueError("Start date cannot be after end date.")
    return start_dt, end_dt


def _bucket_label(dt: datetime, period: str) -> str:
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    aware_utc = aware.astimezone(timezone.utc)
    norm_period = (period or "Weekly").strip().lower()
    if norm_period == "daily":
        return aware_utc.strftime("%Y-%m-%d %H:00")
    if norm_period == "monthly":
        return aware_utc.strftime("%Y-%m-%d")
    return aware_utc.strftime("%Y-%m-%d")


def build_emotion_report(
    db: Database,
    user_id: str | ObjectId,
    period: str = "Weekly",
    start_date: date | None = None,
    end_date: date | None = None,
    reference_now: datetime | None = None,
) -> dict[str, Any]:
    """Aggregate accurate Daily/Weekly/Monthly/Custom emotion report strictly for user_id."""
    resolved_start, resolved_end = resolve_report_date_range(
        period=period,
        custom_start=start_date,
        custom_end=end_date,
        reference_now=reference_now,
    )

    sessions = get_user_history(
        db=db,
        user_id=user_id,
        emotion_filter="all",
        start_date=resolved_start,
        end_date=resolved_end,
        limit=10000,
    )

    # Also compute Daily / Weekly / Monthly detection session counts relative to reference_now
    now_utc = reference_now.astimezone(timezone.utc) if reference_now else datetime.now(timezone.utc)
    today_utc = now_utc.date()
    all_recent_sessions = get_user_history(
        db=db,
        user_id=user_id,
        emotion_filter="all",
        start_date=today_utc - timedelta(days=29),
        end_date=today_utc,
        limit=10000,
    )

    daily_count = 0
    weekly_count = 0
    monthly_count = len(all_recent_sessions)
    week_cutoff = today_utc - timedelta(days=6)

    for sess in all_recent_sessions:
        dt = sess.get("detected_at") or sess.get("created_at")
        if isinstance(dt, datetime):
            sess_date = dt.astimezone(timezone.utc).date()
            if sess_date == today_utc:
                daily_count += 1
            if sess_date >= week_cutoff:
                weekly_count += 1

    total_sessions = len(sessions)
    total_faces = 0
    total_predictions = 0
    emotion_counts: Counter[str] = Counter()
    conf_sums: defaultdict[str, float] = defaultdict(float)
    conf_counts: Counter[str] = Counter()
    all_conf_values: list[float] = []
    trend_sessions: Counter[str] = Counter()
    trend_faces: Counter[str] = Counter()
    export_rows: list[dict[str, Any]] = []

    for sess in sessions:
        sess_faces = sess.get("faces") or []
        sess_total_faces = int(sess.get("total_faces") or len(sess_faces) or 0)
        total_faces += sess_total_faces

        dt = sess.get("detected_at") or sess.get("created_at")
        bucket = _bucket_label(dt, period) if isinstance(dt, datetime) else "Unknown"
        trend_sessions[bucket] += 1
        trend_faces[bucket] += sess_total_faces

        for face in sess_faces:
            emo = str(face.get("emotion", "neutral")).strip().lower() or "neutral"
            emotion_counts[emo] += 1
            total_predictions += 1

            conf = safe_confidence(face.get("confidence"))
            if conf is not None:
                conf_sums[emo] += conf
                conf_counts[emo] += 1
                all_conf_values.append(conf)

            export_rows.append(
                {
                    "session_id": sess.get("session_id", ""),
                    "detected_at": format_timestamp(dt),
                    "detection_type": sess.get("detection_type", "camera"),
                    "total_faces_in_session": sess_total_faces,
                    "face_id": face.get("face_id", f"Face {face.get('face_number', 1)}"),
                    "emotion": emo,
                    "confidence_percent": round(conf * 100, 2) if conf is not None else "",
                    "category": face.get("category", "—"),
                }
            )

    most_frequent = emotion_counts.most_common(1)[0][0] if emotion_counts else None
    avg_confidence_pct = (
        (sum(all_conf_values) / len(all_conf_values)) * 100.0 if all_conf_values else 0.0
    )

    emotion_distribution = {
        emo: (emotion_counts[emo] / total_predictions) * 100.0
        for emo in emotion_counts
    } if total_predictions else {}

    comparison_rows = []
    for emo in SUPPORTED_EMOTIONS:
        cnt = emotion_counts.get(emo, 0)
        avg_emo_conf = (
            (conf_sums[emo] / conf_counts[emo]) * 100.0 if conf_counts[emo] else 0.0
        )
        share_pct = (cnt / total_predictions) * 100.0 if total_predictions else 0.0
        comparison_rows.append(
            {
                "emotion": emo.capitalize(),
                "emotion_key": emo,
                "count": cnt,
                "share_percent": round(share_pct, 1),
                "avg_confidence_percent": round(avg_emo_conf, 1),
            }
        )

    trend_rows = [
        {
            "period_bucket": key,
            "sessions": trend_sessions[key],
            "faces": trend_faces[key],
        }
        for key in sorted(trend_sessions.keys())
    ]

    return {
        "period": period,
        "start_date": resolved_start,
        "end_date": resolved_end,
        "date_range_label": f"{resolved_start.isoformat()} to {resolved_end.isoformat()}",
        "total_sessions": total_sessions,
        "total_faces": total_faces,
        "total_predictions": total_predictions,
        "most_frequent_emotion": most_frequent,
        "average_confidence_percent": round(avg_confidence_pct, 2),
        "daily_count": daily_count,
        "weekly_count": weekly_count,
        "monthly_count": monthly_count,
        "emotion_counts": dict(emotion_counts),
        "emotion_distribution": emotion_distribution,
        "comparison_rows": comparison_rows,
        "trend_rows": trend_rows,
        "export_rows": export_rows,
    }


def generate_report_csv(report: dict[str, Any]) -> bytes:
    """Export summary statistics, emotion distribution, and session rows to UTF-8 CSV."""
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["EmotionAI Summary Report"])
    writer.writerow(["Report Period", report.get("period", "")])
    writer.writerow(["Selected Date Range (UTC)", report.get("date_range_label", "")])
    writer.writerow(["Total Detection Sessions", report.get("total_sessions", 0)])
    writer.writerow(["Total Faces Detected", report.get("total_faces", 0)])
    writer.writerow(["Total Emotion Predictions", report.get("total_predictions", 0)])
    writer.writerow(
        [
            "Most Frequently Predicted Emotion",
            (report.get("most_frequent_emotion") or "N/A").capitalize()
            if report.get("most_frequent_emotion")
            else "N/A",
        ]
    )
    writer.writerow(["Average Confidence (%)", f"{report.get('average_confidence_percent', 0.0):.2f}"])
    writer.writerow(["Daily Sessions (Today UTC)", report.get("daily_count", 0)])
    writer.writerow(["Weekly Sessions (Last 7 Days UTC)", report.get("weekly_count", 0)])
    writer.writerow(["Monthly Sessions (Last 30 Days UTC)", report.get("monthly_count", 0)])
    writer.writerow([])

    writer.writerow(["Emotion Distribution"])
    writer.writerow(["Emotion", "Count", "Distribution (%)", "Average Confidence (%)"])
    for row in report.get("comparison_rows", []):
        writer.writerow(
            [
                row["emotion"],
                row["count"],
                f"{row['share_percent']:.1f}",
                f"{row['avg_confidence_percent']:.1f}",
            ]
        )
    writer.writerow([])

    writer.writerow(["Detection Records"])
    writer.writerow(
        [
            "Session ID",
            "Detected At (UTC)",
            "Detection Type",
            "Total Faces In Session",
            "Face ID",
            "Emotion",
            "Confidence (%)",
            "Category",
        ]
    )
    for rec in report.get("export_rows", []):
        writer.writerow(
            [
                rec["session_id"],
                rec["detected_at"],
                rec["detection_type"],
                rec["total_faces_in_session"],
                rec["face_id"],
                rec["emotion"].capitalize(),
                rec["confidence_percent"],
                rec["category"],
            ]
        )

    return output.getvalue().encode("utf-8")


def generate_report_pdf(report: dict[str, Any]) -> bytes:
    """Generate a clean summary PDF report using PyMuPDF (fitz)."""
    import fitz  # PyMuPDF

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4 portrait

    y = 48.0
    margin_x = 45.0

    def _write_line(text: str, size: float = 11.0, bold: bool = False, color=(0.12, 0.16, 0.25), gap: float = 18.0):
        nonlocal page, y
        if y > 785:
            page = doc.new_page(width=595, height=842)
            y = 48.0
        fontname = "hebo" if bold else "helv"
        page.insert_text((margin_x, y), text, fontsize=size, fontname=fontname, color=color)
        y += gap

    _write_line("EmotionAI - Emotion Summary Report", size=18.0, bold=True, color=(0.25, 0.18, 0.58), gap=24.0)
    _write_line(f"Report Type: {report.get('period', 'Custom')}", size=11.0, bold=True, gap=16.0)
    _write_line(f"Date Range (UTC): {report.get('date_range_label', '')}", size=11.0, gap=22.0)

    _write_line("Summary Statistics", size=13.5, bold=True, color=(0.08, 0.35, 0.55), gap=18.0)
    most_emo = report.get("most_frequent_emotion")
    most_label = most_emo.capitalize() if most_emo else "N/A"
    summary_items = [
        f"Total Detection Sessions: {report.get('total_sessions', 0)}",
        f"Total Faces Detected: {report.get('total_faces', 0)}",
        f"Total Emotion Predictions: {report.get('total_predictions', 0)}",
        f"Most Frequently Predicted Emotion: {most_label}",
        f"Average Confidence Score: {report.get('average_confidence_percent', 0.0):.1f}%",
        f"Daily / Weekly / Monthly Sessions: {report.get('daily_count', 0)} / {report.get('weekly_count', 0)} / {report.get('monthly_count', 0)}",
    ]
    for line in summary_items:
        _write_line(f"  - {line}", size=10.5, gap=16.0)

    y += 10.0
    _write_line("Emotion Distribution", size=13.5, bold=True, color=(0.08, 0.35, 0.55), gap=18.0)
    _write_line("Emotion         Count      Share (%)      Avg Confidence (%)", size=10.5, bold=True, gap=16.0)
    for row in report.get("comparison_rows", []):
        line = (
            f"{row['emotion']:<15} "
            f"{str(row['count']):<10} "
            f"{row['share_percent']:>6.1f}%        "
            f"{row['avg_confidence_percent']:>6.1f}%"
        )
        _write_line(line, size=10.0, gap=15.0)

    y += 14.0
    _write_line(
        "Notice: Facial emotion recognition estimates are probabilistic visual predictions and do not establish internal feelings.",
        size=8.5,
        color=(0.35, 0.4, 0.48),
        gap=14.0,
    )

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes
