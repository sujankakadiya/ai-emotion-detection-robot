from __future__ import annotations

import os
from typing import Any

import streamlit as st
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import ConfigurationError, PyMongoError


class DatabaseConfigurationError(Exception):
    """Raised when MongoDB configuration or secrets are missing or invalid."""


class DatabaseConnectionError(Exception):
    """Raised when the application cannot connect to or ping MongoDB."""


class DatabaseOperationError(Exception):
    """Raised when a MongoDB read/write operation fails."""


_PLACEHOLDER_URIS = {
    "",
    "YOUR_MONGODB_ATLAS_CONNECTION_STRING",
    "<YOUR_MONGODB_ATLAS_CONNECTION_STRING>",
}

_client_cache: dict[str, MongoClient] = {}
_indexes_initialized: set[str] = set()


def _read_db_config() -> tuple[str, str]:
    """Read MongoDB URI and database name from Streamlit secrets without logging credentials."""
    uri: str | None = None
    db_name: str = "emotion_robot"

    try:
        if "MONGODB_URI" in st.secrets:
            uri = str(st.secrets["MONGODB_URI"]).strip()
        db_name = str(st.secrets.get("MONGODB_DATABASE", "emotion_robot")).strip() or "emotion_robot"
    except Exception:
        # Secrets file may not exist yet or we may be running in a test environment.
        uri = os.environ.get("MONGODB_URI", "").strip() or None
        db_name = os.environ.get("MONGODB_DATABASE", "emotion_robot").strip() or "emotion_robot"

    if not uri or uri in _PLACEHOLDER_URIS:
        raise DatabaseConfigurationError(
            "MongoDB connection is not configured. Please add a valid MONGODB_URI in "
            ".streamlit/secrets.toml (see .streamlit/secrets.toml.example)."
        )

    if not (uri.startswith("mongodb://") or uri.startswith("mongodb+srv://")):
        raise DatabaseConfigurationError(
            "Invalid MONGODB_URI format. The URI must start with 'mongodb://' or 'mongodb+srv://'."
        )

    return uri, db_name


def get_mongo_client() -> MongoClient:
    """Return a pooled MongoClient instance configured with safe timeouts."""
    uri, _ = _read_db_config()

    cached = _client_cache.get(uri)
    if cached is not None:
        return cached

    try:
        client: MongoClient = MongoClient(
            uri,
            maxPoolSize=50,
            minPoolSize=5,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
            socketTimeoutMS=10000,
            retryWrites=True,
            tz_aware=True,
        )
        # Verify connectivity immediately before caching.
        client.admin.command("ping")
        _client_cache[uri] = client
        return client
    except ConfigurationError as exc:
        raise DatabaseConfigurationError(
            "MongoDB URI configuration error. Please verify your host, database name, and options."
        ) from exc
    except PyMongoError as exc:
        raise DatabaseConnectionError(
            "Unable to connect to MongoDB Atlas. Please check your network access list, "
            "database user credentials, and connection string."
        ) from exc


def ensure_indexes(db: Database) -> None:
    """Create required indexes idempotently for users, emotion_history, user_achievements, and user_settings."""
    db_key = db.name
    if db_key in _indexes_initialized:
        return

    try:
        db["users"].create_index(
            [("email", ASCENDING)],
            unique=True,
            name="idx_users_email_unique",
        )
        db["emotion_history"].create_index(
            [("user_id", ASCENDING), ("created_at", DESCENDING)],
            name="idx_history_user_created",
        )
        db["emotion_history"].create_index(
            [("user_id", ASCENDING), ("detected_at", DESCENDING)],
            name="idx_history_user_detected",
        )
        db["emotion_history"].create_index(
            [("user_id", ASCENDING), ("emotion", ASCENDING), ("created_at", DESCENDING)],
            name="idx_history_user_emotion_created",
        )
        db["emotion_history"].create_index(
            [("session_id", ASCENDING)],
            name="idx_history_session_id",
        )
        db["user_achievements"].create_index(
            [("user_id", ASCENDING), ("achievement_id", ASCENDING)],
            unique=True,
            name="idx_user_achievements_unique",
        )
        db["user_achievements"].create_index(
            [("user_id", ASCENDING), ("unlocked_at", DESCENDING)],
            name="idx_user_achievements_user_unlocked",
        )
        db["user_settings"].create_index(
            [("user_id", ASCENDING)],
            unique=True,
            name="idx_user_settings_user_id_unique",
        )
        _indexes_initialized.add(db_key)
    except PyMongoError as exc:
        raise DatabaseOperationError("Failed to initialize database indexes.") from exc


def get_database() -> Database:
    """Return the configured MongoDB database with indexes ensured."""
    _, db_name = _read_db_config()
    client = get_mongo_client()
    db = client[db_name]
    ensure_indexes(db)
    return db


def ping_database(db: Database | None = None) -> tuple[bool, str]:
    """Ping MongoDB and return (ok, safe_status_message)."""
    try:
        target_db = db if db is not None else get_database()
        result: dict[str, Any] = target_db.client.admin.command("ping")
        if result.get("ok") == 1:
            return True, f"Connected to MongoDB database '{target_db.name}'."
        return False, "MongoDB ping returned an unexpected response."
    except (DatabaseConfigurationError, DatabaseConnectionError, DatabaseOperationError) as exc:
        return False, str(exc)
    except PyMongoError:
        return False, "MongoDB ping failed. Please verify database connectivity."


def reset_connection_cache() -> None:
    """Close cached clients and clear index initialization state (primarily for tests)."""
    for client in list(_client_cache.values()):
        try:
            client.close()
        except Exception:
            pass
    _client_cache.clear()
    _indexes_initialized.clear()
