from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from pymongo.database import Database
from pymongo.errors import PyMongoError

from database.connection import DatabaseOperationError
from database.users import to_object_id

DEFAULT_SETTINGS: dict[str, Any] = {
    "voice_enabled": True,
    "mtcnn_fallback_enabled": True,
    "share_recent_summary_with_ai": True,
    "default_report_period": "Weekly",
}


def get_user_settings(db: Database, user_id: str | ObjectId) -> dict[str, Any]:
    """Fetch user preferences or return sensible defaults."""
    uid = to_object_id(user_id)
    try:
        doc = db["user_settings"].find_one({"user_id": uid})
    except PyMongoError as exc:
        raise DatabaseOperationError("Unable to load user settings.") from exc

    if not doc:
        return dict(DEFAULT_SETTINGS)

    return {
        "voice_enabled": bool(doc.get("voice_enabled", DEFAULT_SETTINGS["voice_enabled"])),
        "mtcnn_fallback_enabled": bool(
            doc.get("mtcnn_fallback_enabled", DEFAULT_SETTINGS["mtcnn_fallback_enabled"])
        ),
        "share_recent_summary_with_ai": bool(
            doc.get(
                "share_recent_summary_with_ai",
                DEFAULT_SETTINGS["share_recent_summary_with_ai"],
            )
        ),
        "default_report_period": str(
            doc.get("default_report_period", DEFAULT_SETTINGS["default_report_period"])
        ),
    }


def upsert_user_settings(
    db: Database,
    user_id: str | ObjectId,
    voice_enabled: bool,
    mtcnn_fallback_enabled: bool,
    share_recent_summary_with_ai: bool | None = None,
    default_report_period: str | None = None,
) -> dict[str, Any]:
    """Create or update preferences strictly for the authenticated user."""
    uid = to_object_id(user_id)
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "voice_enabled": bool(voice_enabled),
        "mtcnn_fallback_enabled": bool(mtcnn_fallback_enabled),
        "updated_at": now,
    }
    if share_recent_summary_with_ai is not None:
        payload["share_recent_summary_with_ai"] = bool(share_recent_summary_with_ai)
    if default_report_period is not None:
        payload["default_report_period"] = str(default_report_period)

    try:
        db["user_settings"].update_one(
            {"user_id": uid},
            {"$set": payload, "$setOnInsert": {"user_id": uid, "created_at": now}},
            upsert=True,
        )
        return get_user_settings(db, uid)
    except PyMongoError as exc:
        raise DatabaseOperationError("Unable to save user settings.") from exc
