from __future__ import annotations

import math
import uuid
from collections import Counter, defaultdict
from datetime import date, datetime, time, timezone
from typing import Any

from bson import ObjectId
from pymongo import DESCENDING
from pymongo.database import Database
from pymongo.errors import PyMongoError

from database.connection import DatabaseOperationError
from database.users import to_object_id


def safe_confidence(value: Any) -> float | None:
    """Parse a confidence score in [0.0, 1.0], returning None if missing or invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return min(max(num, 0.0), 1.0)


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if not isinstance(dt, datetime):
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _build_history_query(
    user_id: str | ObjectId,
    emotion_filter: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[str, Any]:
    uid = to_object_id(user_id)
    query: dict[str, Any] = {"user_id": uid}

    if emotion_filter and emotion_filter.lower() != "all":
        emo = emotion_filter.strip().lower()
        query["$or"] = [{"emotion": emo}, {"faces.emotion": emo}]

    if start_date or end_date:
        date_range: dict[str, datetime] = {}
        if start_date:
            date_range["$gte"] = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
        if end_date:
            date_range["$lte"] = datetime.combine(end_date, time.max, tzinfo=timezone.utc)
        query["created_at"] = date_range

    return query


def normalize_history_session(doc: dict[str, Any]) -> dict[str, Any]:
    """Normalize both multi-face session documents and legacy single-face documents."""
    detected_at = _ensure_utc(doc.get("detected_at") or doc.get("created_at"))
    raw_faces = doc.get("faces")

    normalized_faces: list[dict[str, Any]] = []
    if isinstance(raw_faces, list) and raw_faces:
        for idx, face in enumerate(raw_faces, start=1):
            if not isinstance(face, dict):
                continue
            emo = str(face.get("emotion", "neutral")).strip().lower() or "neutral"
            conf = safe_confidence(face.get("confidence"))
            raw_scores = face.get("all_scores")
            scores = (
                {
                    str(k).lower(): val
                    for k, v in raw_scores.items()
                    if (val := safe_confidence(v)) is not None
                }
                if isinstance(raw_scores, dict)
                else {}
            )
            face_num = int(face.get("face_number") or idx)
            normalized_faces.append(
                {
                    "face_id": str(face.get("face_id") or f"Face {face_num}"),
                    "face_number": face_num,
                    "emotion": emo,
                    "confidence": conf,
                    "all_scores": scores,
                    "category": str(face.get("category") or "—"),
                    "ai_response": str(face.get("ai_response") or ""),
                }
            )
    else:
        emo = str(doc.get("emotion", "neutral")).strip().lower() or "neutral"
        conf = safe_confidence(doc.get("confidence"))
        raw_scores = doc.get("all_scores")
        scores = (
            {
                str(k).lower(): val
                for k, v in raw_scores.items()
                if (val := safe_confidence(v)) is not None
            }
            if isinstance(raw_scores, dict)
            else {}
        )
        face_num = int(doc.get("face_number") or 1)
        normalized_faces.append(
            {
                "face_id": f"Face {face_num}",
                "face_number": face_num,
                "emotion": emo,
                "confidence": conf,
                "all_scores": scores,
                "category": str(doc.get("category") or "—"),
                "ai_response": str(doc.get("ai_response") or ""),
            }
        )

    total_faces = int(doc.get("total_faces") or len(normalized_faces) or 1)
    primary = normalized_faces[0]

    return {
        "_id": doc.get("_id"),
        "user_id": doc.get("user_id"),
        "session_id": str(doc.get("session_id") or doc.get("_id") or ""),
        "detection_type": str(doc.get("detection_type") or "camera"),
        "detected_at": detected_at,
        "created_at": _ensure_utc(doc.get("created_at")) or detected_at,
        "total_faces": total_faces,
        "faces": normalized_faces,
        "emotion": str(doc.get("emotion") or primary["emotion"]).lower(),
        "confidence": safe_confidence(doc.get("confidence"))
        if safe_confidence(doc.get("confidence")) is not None
        else primary["confidence"],
        "all_scores": primary["all_scores"],
        "category": str(doc.get("category") or primary["category"]),
        "ai_response": str(doc.get("ai_response") or primary["ai_response"]),
        "face_number": int(doc.get("face_number") or primary["face_number"]),
    }


def insert_detection_session(
    db: Database,
    user_id: str | ObjectId,
    faces: list[dict[str, Any]],
    detection_type: str = "camera",
    detected_at: datetime | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Insert one detection session document containing one or more face results."""
    if not faces:
        raise ValueError("Cannot save a detection session with zero faces.")

    uid = to_object_id(user_id)
    timestamp = _ensure_utc(detected_at) or datetime.now(timezone.utc)
    sess_id = session_id or str(uuid.uuid4())

    sanitized_faces: list[dict[str, Any]] = []
    for idx, face in enumerate(faces, start=1):
        face_num = int(face.get("face_number") or idx)
        raw_scores = face.get("all_scores") or {}
        sanitized_scores = {
            str(k).lower(): float(val)
            for k, v in raw_scores.items()
            if (val := safe_confidence(v)) is not None
        }
        conf = safe_confidence(face.get("confidence"))
        sanitized_faces.append(
            {
                "face_id": str(face.get("face_id") or f"Face {face_num}"),
                "face_number": face_num,
                "emotion": str(face.get("emotion", "neutral")).strip().lower(),
                "confidence": float(conf) if conf is not None else None,
                "all_scores": sanitized_scores,
                "category": str(face.get("category", "—")),
                "ai_response": str(face.get("ai_response", "")),
            }
        )

    primary = sanitized_faces[0]
    doc: dict[str, Any] = {
        "user_id": uid,
        "session_id": sess_id,
        "detection_type": str(detection_type).strip().lower() or "camera",
        "detected_at": timestamp,
        "created_at": timestamp,
        "total_faces": len(sanitized_faces),
        "faces": sanitized_faces,
        # Top-level summary fields preserve compatibility with single-face queries.
        "emotion": primary["emotion"],
        "confidence": primary["confidence"],
        "all_scores": primary["all_scores"],
        "category": primary["category"],
        "ai_response": primary["ai_response"],
        "face_number": primary["face_number"],
    }

    try:
        result = db["emotion_history"].insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc
    except PyMongoError as exc:
        raise DatabaseOperationError("Failed to save emotion detection session.") from exc


def insert_emotion_record(
    db: Database,
    user_id: str | ObjectId,
    emotion: str,
    confidence: float,
    all_scores: dict[str, float],
    category: str,
    ai_response: str,
    face_number: int = 1,
    created_at: datetime | None = None,
) -> str:
    """Insert a single-face emotion detection record scoped to user_id."""
    doc = insert_detection_session(
        db=db,
        user_id=user_id,
        faces=[
            {
                "face_id": f"Face {int(face_number)}",
                "face_number": int(face_number),
                "emotion": emotion,
                "confidence": confidence,
                "all_scores": all_scores,
                "category": category,
                "ai_response": ai_response,
            }
        ],
        detection_type="camera",
        detected_at=created_at,
    )
    return str(doc["_id"])


def count_user_history(
    db: Database,
    user_id: str | ObjectId,
    emotion_filter: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> int:
    """Count matching detection sessions strictly for the authenticated user."""
    query = _build_history_query(user_id, emotion_filter, start_date, end_date)
    try:
        return int(db["emotion_history"].count_documents(query))
    except PyMongoError as exc:
        raise DatabaseOperationError("Failed to count emotion history records.") from exc


def get_user_history(
    db: Database,
    user_id: str | ObjectId,
    emotion_filter: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    limit: int = 500,
    skip: int = 0,
) -> list[dict[str, Any]]:
    """Retrieve emotion detection sessions for the authenticated user, sorted newest first."""
    query = _build_history_query(user_id, emotion_filter, start_date, end_date)
    try:
        cursor = (
            db["emotion_history"]
            .find(query)
            .sort("created_at", DESCENDING)
            .skip(max(0, int(skip)))
            .limit(max(1, int(limit)))
        )
        return [normalize_history_session(doc) for doc in cursor]
    except PyMongoError as exc:
        raise DatabaseOperationError("Failed to retrieve emotion history.") from exc


def delete_history_record(
    db: Database,
    user_id: str | ObjectId,
    record_id: str | ObjectId,
) -> bool:
    """Delete a single record only if it belongs to the authenticated user."""
    uid = to_object_id(user_id)
    try:
        rid = to_object_id(record_id)
    except ValueError:
        return False

    try:
        res = db["emotion_history"].delete_one({"_id": rid, "user_id": uid})
        return res.deleted_count == 1
    except PyMongoError as exc:
        raise DatabaseOperationError("Failed to delete history record.") from exc


def clear_user_history(db: Database, user_id: str | ObjectId) -> int:
    """Delete all emotion history records belonging to the authenticated user."""
    uid = to_object_id(user_id)
    try:
        res = db["emotion_history"].delete_many({"user_id": uid})
        return int(res.deleted_count)
    except PyMongoError as exc:
        raise DatabaseOperationError("Failed to clear emotion history.") from exc


def get_user_dashboard_stats(
    db: Database,
    user_id: str | ObjectId,
    recent_limit: int = 8,
) -> dict[str, Any]:
    """Compute dashboard summary KPIs and recent activity strictly for user_id."""
    sessions = get_user_history(db, user_id, limit=5000)
    total_scans = len(sessions)

    if total_scans == 0:
        return {
            "total_scans": 0,
            "total_faces": 0,
            "happy_count": 0,
            "sad_count": 0,
            "most_frequent_emotion": None,
            "average_confidence": 0.0,
            "recent_activity": [],
        }

    counts: Counter[str] = Counter()
    conf_values: list[float] = []
    total_faces = 0

    for sess in sessions:
        total_faces += int(sess.get("total_faces", 1))
        for face in sess.get("faces", []):
            emo = str(face.get("emotion", "neutral")).lower()
            counts[emo] += 1
            conf = safe_confidence(face.get("confidence"))
            if conf is not None:
                conf_values.append(conf)

    most_frequent_emotion = counts.most_common(1)[0][0] if counts else None
    avg_confidence = (sum(conf_values) / len(conf_values)) if conf_values else 0.0

    return {
        "total_scans": total_scans,
        "total_faces": total_faces,
        "happy_count": counts.get("happy", 0),
        "sad_count": counts.get("sad", 0),
        "most_frequent_emotion": most_frequent_emotion,
        "average_confidence": avg_confidence,
        "recent_activity": sessions[:recent_limit],
    }


def get_user_analytics(db: Database, user_id: str | ObjectId) -> dict[str, Any]:
    """Compute detailed analytics from the authenticated user's MongoDB history."""
    sessions = get_user_history(db, user_id, limit=5000)
    if not sessions:
        return {
            "total_sessions": 0,
            "total_detections": 0,
            "emotion_counts": {},
            "emotion_distribution": {},
            "most_detected_emotion": None,
            "avg_confidence_overall": 0.0,
            "avg_confidence_by_emotion": {},
            "daily_activity": [],
        }

    counts: Counter[str] = Counter()
    confidence_sums: defaultdict[str, float] = defaultdict(float)
    confidence_counts: Counter[str] = Counter()
    daily_counts: Counter[str] = Counter()
    total_conf = 0.0
    total_conf_items = 0
    total_detections = 0

    for sess in sessions:
        dt = sess.get("detected_at") or sess.get("created_at")
        day_key = dt.astimezone(timezone.utc).strftime("%Y-%m-%d") if isinstance(dt, datetime) else None

        for face in sess.get("faces", []):
            emo = str(face.get("emotion", "neutral")).lower()
            counts[emo] += 1
            total_detections += 1
            if day_key:
                daily_counts[day_key] += 1

            conf = safe_confidence(face.get("confidence"))
            if conf is not None:
                confidence_sums[emo] += conf
                confidence_counts[emo] += 1
                total_conf += conf
                total_conf_items += 1

    emotion_counts = dict(counts.most_common())
    emotion_distribution = {
        emo: (cnt / total_detections) * 100.0 for emo, cnt in emotion_counts.items()
    } if total_detections else {}

    avg_confidence_by_emotion = {
        emo: ((confidence_sums[emo] / confidence_counts[emo]) * 100.0 if confidence_counts[emo] else 0.0)
        for emo in emotion_counts
    }
    daily_activity = [
        {"date": day, "detections": daily_counts[day]}
        for day in sorted(daily_counts.keys())
    ]

    return {
        "total_sessions": len(sessions),
        "total_detections": total_detections,
        "emotion_counts": emotion_counts,
        "emotion_distribution": emotion_distribution,
        "most_detected_emotion": counts.most_common(1)[0][0] if counts else None,
        "avg_confidence_overall": (total_conf / total_conf_items) * 100.0 if total_conf_items else 0.0,
        "avg_confidence_by_emotion": avg_confidence_by_emotion,
        "daily_activity": daily_activity,
    }
