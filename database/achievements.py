from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from pymongo import DESCENDING
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError, PyMongoError

from database.connection import DatabaseOperationError
from database.users import to_object_id


def get_user_unlocked_achievements(
    db: Database,
    user_id: str | ObjectId,
) -> dict[str, dict[str, Any]]:
    """Return a mapping of achievement_id -> unlocked document strictly for user_id."""
    uid = to_object_id(user_id)
    try:
        docs = (
            db["user_achievements"]
            .find({"user_id": uid})
            .sort("unlocked_at", DESCENDING)
        )
        result: dict[str, dict[str, Any]] = {}
        for doc in docs:
            ach_id = str(doc.get("achievement_id", "")).strip()
            if ach_id and ach_id not in result:
                result[ach_id] = doc
        return result
    except PyMongoError as exc:
        raise DatabaseOperationError("Failed to retrieve user achievements.") from exc


def unlock_user_achievement(
    db: Database,
    user_id: str | ObjectId,
    achievement_id: str,
    metadata: dict[str, Any] | None = None,
    unlocked_at: datetime | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Idempotently unlock an achievement for user_id without creating duplicates.

    Returns (newly_unlocked, record_doc).
    """
    uid = to_object_id(user_id)
    ach_id = str(achievement_id).strip()
    if not ach_id:
        raise ValueError("Achievement ID cannot be empty.")

    now = unlocked_at or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    insert_doc: dict[str, Any] = {
        "user_id": uid,
        "achievement_id": ach_id,
        "unlocked_at": now,
        "metadata": dict(metadata) if metadata else {},
    }

    try:
        res = db["user_achievements"].update_one(
            {"user_id": uid, "achievement_id": ach_id},
            {"$setOnInsert": insert_doc},
            upsert=True,
        )
        # In PyMongo, upserted_id is set only when a new document was inserted.
        newly_unlocked = getattr(res, "upserted_id", None) is not None
        if not newly_unlocked:
            existing = db["user_achievements"].find_one(
                {"user_id": uid, "achievement_id": ach_id}
            )
            return False, existing or insert_doc
        stored = db["user_achievements"].find_one(
            {"user_id": uid, "achievement_id": ach_id}
        )
        return True, stored or insert_doc
    except DuplicateKeyError:
        # Concurrent write already inserted this unique (user_id, achievement_id) pair.
        existing = db["user_achievements"].find_one(
            {"user_id": uid, "achievement_id": ach_id}
        )
        return False, existing or insert_doc
    except PyMongoError as exc:
        raise DatabaseOperationError("Failed to record achievement unlock.") from exc
