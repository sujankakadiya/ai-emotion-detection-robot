from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from pymongo.database import Database

from database.achievements import (
    get_user_unlocked_achievements,
    unlock_user_achievement,
)
from database.history import get_user_history
from utils.emotion_detector import SUPPORTED_EMOTIONS

ACHIEVEMENT_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "first_detection",
        "title": "First Detection",
        "icon": "🎯",
        "description": "Unlock after your first successful emotion detection session.",
        "metric": "total_sessions",
        "target": 1,
        "unit": "detection session",
    },
    {
        "id": "emotion_explorer",
        "title": "Emotion Explorer",
        "icon": "🧭",
        "description": "Unlock after 10 successful detection sessions.",
        "metric": "total_sessions",
        "target": 10,
        "unit": "detection sessions",
    },
    {
        "id": "emotion_expert",
        "title": "Emotion Expert",
        "icon": "⚡",
        "description": "Unlock after 50 successful detection sessions.",
        "metric": "total_sessions",
        "target": 50,
        "unit": "detection sessions",
    },
    {
        "id": "emotion_master",
        "title": "Emotion Master",
        "icon": "👑",
        "description": "Unlock after 100 successful detection sessions.",
        "metric": "total_sessions",
        "target": 100,
        "unit": "detection sessions",
    },
    {
        "id": "happy_discovery",
        "title": "Happy Discovery",
        "icon": "😄",
        "description": "Unlock after detecting Happy at least once.",
        "metric": "happy_count",
        "target": 1,
        "unit": "happy detection",
    },
    {
        "id": "seven_emotion_explorer",
        "title": "Seven Emotion Explorer",
        "icon": "🌈",
        "description": "Unlock after all seven emotion categories have been detected.",
        "metric": "discovered_emotions_count",
        "target": 7,
        "unit": "emotions discovered",
    },
    {
        "id": "multi_face_explorer",
        "title": "Multi-Face Explorer",
        "icon": "👥",
        "description": "Unlock after detecting at least 3 faces in one session.",
        "metric": "max_faces_in_session",
        "target": 3,
        "unit": "faces in one session",
    },
    {
        "id": "consistent_user",
        "title": "Consistent User",
        "icon": "📅",
        "description": "Unlock after using the application on 7 distinct calendar days.",
        "metric": "distinct_active_days",
        "target": 7,
        "unit": "active days",
    },
)


def compute_achievement_metrics(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute real achievement progress metrics from MongoDB history sessions."""
    discovered_emotions: set[str] = set()
    active_days: set[str] = set()
    happy_count = 0
    max_faces = 0

    for sess in sessions:
        total_faces = int(sess.get("total_faces") or len(sess.get("faces", [])) or 0)
        if total_faces > max_faces:
            max_faces = total_faces

        dt = sess.get("detected_at") or sess.get("created_at")
        if isinstance(dt, datetime):
            aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
            active_days.add(aware.astimezone(timezone.utc).strftime("%Y-%m-%d"))

        for face in sess.get("faces", []):
            emo = str(face.get("emotion", "")).strip().lower()
            if emo in SUPPORTED_EMOTIONS:
                discovered_emotions.add(emo)
            if emo == "happy":
                happy_count += 1

    return {
        "total_sessions": len(sessions),
        "happy_count": happy_count,
        "discovered_emotions": sorted(discovered_emotions),
        "discovered_emotions_count": len(discovered_emotions),
        "max_faces_in_session": max_faces,
        "distinct_active_days": len(active_days),
    }


def evaluate_and_unlock_achievements(
    db: Database,
    user_id: str | ObjectId,
) -> dict[str, Any]:
    """Evaluate all achievements against actual MongoDB history and unlock earned badges."""
    sessions = get_user_history(db, user_id, limit=10000)
    metrics = compute_achievement_metrics(sessions)
    existing_unlocked = get_user_unlocked_achievements(db, user_id)

    newly_unlocked: list[dict[str, Any]] = []

    for ach in ACHIEVEMENT_DEFINITIONS:
        ach_id = ach["id"]
        current_val = int(metrics.get(ach["metric"], 0))
        target_val = int(ach["target"])

        if current_val >= target_val and ach_id not in existing_unlocked:
            was_new, record = unlock_user_achievement(
                db=db,
                user_id=user_id,
                achievement_id=ach_id,
                metadata={
                    "title": ach["title"],
                    "target": target_val,
                    "achieved_value": current_val,
                },
            )
            existing_unlocked[ach_id] = record
            if was_new:
                newly_unlocked.append(
                    {
                        "id": ach_id,
                        "title": ach["title"],
                        "icon": ach["icon"],
                        "description": ach["description"],
                        "unlocked_at": record.get("unlocked_at"),
                    }
                )

    badges: list[dict[str, Any]] = []
    for ach in ACHIEVEMENT_DEFINITIONS:
        ach_id = ach["id"]
        unlocked_doc = existing_unlocked.get(ach_id)
        is_unlocked = unlocked_doc is not None
        current_val = int(metrics.get(ach["metric"], 0))
        target_val = int(ach["target"])
        capped_val = min(current_val, target_val) if not is_unlocked else target_val
        progress_ratio = min(1.0, capped_val / target_val) if target_val > 0 else 0.0

        badges.append(
            {
                "id": ach_id,
                "title": ach["title"],
                "icon": ach["icon"],
                "description": ach["description"],
                "unlocked": is_unlocked,
                "unlocked_at": unlocked_doc.get("unlocked_at") if unlocked_doc else None,
                "current": capped_val,
                "raw_current": current_val,
                "target": target_val,
                "unit": ach["unit"],
                "progress_ratio": progress_ratio,
                "progress_label": f"{capped_val} / {target_val} {ach['unit']}",
            }
        )

    unlocked_badges = [b for b in badges if b["unlocked"]]
    locked_badges = [b for b in badges if not b["unlocked"]]

    return {
        "total_available": len(ACHIEVEMENT_DEFINITIONS),
        "unlocked_count": len(unlocked_badges),
        "locked_count": len(locked_badges),
        "newly_unlocked": newly_unlocked,
        "unlocked_badges": unlocked_badges,
        "locked_badges": locked_badges,
        "badges": badges,
        "metrics": metrics,
    }
