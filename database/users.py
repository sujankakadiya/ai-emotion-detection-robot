from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError, PyMongoError

from database.connection import DatabaseOperationError


class DuplicateEmailError(Exception):
    """Raised when attempting to register an already existing email address."""


def to_object_id(value: str | ObjectId) -> ObjectId:
    """Convert a string or ObjectId to a valid ObjectId."""
    if isinstance(value, ObjectId):
        return value
    try:
        return ObjectId(str(value))
    except (InvalidId, TypeError) as exc:
        raise ValueError("Invalid identifier format.") from exc


def normalize_email(email: str) -> str:
    """Normalize email address consistently."""
    return email.strip().lower()


def create_user(
    db: Database,
    full_name: str,
    email: str,
    password_hash: str,
) -> dict[str, Any]:
    """Create a new user document in MongoDB with UTC timestamps."""
    now = datetime.now(timezone.utc)
    doc: dict[str, Any] = {
        "full_name": full_name.strip(),
        "email": normalize_email(email),
        "password_hash": password_hash,
        "created_at": now,
        "updated_at": now,
        "last_login_at": None,
    }
    try:
        result = db["users"].insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc
    except DuplicateKeyError as exc:
        raise DuplicateEmailError("An account with this email address already exists.") from exc
    except PyMongoError as exc:
        raise DatabaseOperationError("Unable to create user account in database.") from exc


def get_user_by_email(db: Database, email: str) -> dict[str, Any] | None:
    """Fetch a user document by normalized email address."""
    try:
        return db["users"].find_one({"email": normalize_email(email)})
    except PyMongoError as exc:
        raise DatabaseOperationError("Unable to query user account.") from exc


def get_user_by_id(db: Database, user_id: str | ObjectId) -> dict[str, Any] | None:
    """Fetch a user document by its MongoDB ObjectId."""
    try:
        oid = to_object_id(user_id)
    except ValueError:
        return None
    try:
        return db["users"].find_one({"_id": oid})
    except PyMongoError as exc:
        raise DatabaseOperationError("Unable to retrieve user profile.") from exc


def update_user_full_name(db: Database, user_id: str | ObjectId, new_full_name: str) -> bool:
    """Update the authenticated user's full name."""
    oid = to_object_id(user_id)
    cleaned = new_full_name.strip()
    if not cleaned:
        raise ValueError("Full name cannot be empty.")

    try:
        res = db["users"].update_one(
            {"_id": oid},
            {"$set": {"full_name": cleaned, "updated_at": datetime.now(timezone.utc)}},
        )
        return res.matched_count == 1
    except PyMongoError as exc:
        raise DatabaseOperationError("Unable to update profile name.") from exc


def update_last_login(db: Database, user_id: str | ObjectId) -> None:
    """Record the user's latest login timestamp in UTC."""
    oid = to_object_id(user_id)
    try:
        db["users"].update_one(
            {"_id": oid},
            {"$set": {"last_login_at": datetime.now(timezone.utc)}},
        )
    except PyMongoError:
        # Non-critical audit update; login can still proceed safely.
        pass
