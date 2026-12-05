from __future__ import annotations

from typing import Any

import streamlit as st
from bson import ObjectId
from bson.errors import InvalidId
from pymongo.database import Database

from database.users import get_user_by_id

_SESSION_DEFAULTS: dict[str, Any] = {
    "authenticated": False,
    "user_id": None,
    "user_email": None,
    "user_name": None,
    "auth_view": "login",
    "current_page": "Dashboard",
    "last_processed_image_hash": None,
    "last_scan_results": None,
    "last_scan_image_rgb": None,
    "latest_detection_context": None,
    "assistant_chats": {},
    "confirm_clear_history": False,
}


_AUTH_WIDGET_KEYS: tuple[str, ...] = (
    "login_email",
    "login_password",
    "signup_full_name",
    "signup_email",
    "signup_password",
    "signup_confirm_password",
)


def clear_auth_widget_state() -> None:
    """Remove login/signup form widget values from session state."""
    for key in _AUTH_WIDGET_KEYS:
        st.session_state.pop(key, None)


def init_session_state() -> None:
    """Initialize required Streamlit session state keys safely."""
    for key, default in _SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default


def set_authenticated_user(user_doc: dict[str, Any]) -> None:
    """Store authenticated user metadata in Streamlit session state."""
    clear_auth_widget_state()
    st.session_state["authenticated"] = True
    st.session_state["user_id"] = str(user_doc["_id"])
    st.session_state["user_email"] = str(user_doc["email"])
    st.session_state["user_name"] = str(user_doc["full_name"])
    st.session_state["current_page"] = "Dashboard"
    st.session_state["last_processed_image_hash"] = None
    st.session_state["last_scan_results"] = None
    st.session_state["last_scan_image_rgb"] = None
    st.session_state["latest_detection_context"] = None
    st.session_state["confirm_clear_history"] = False


def clear_session() -> None:
    """Clear sensitive user and scan session data on logout or invalid session."""
    clear_auth_widget_state()
    for key, default in _SESSION_DEFAULTS.items():
        st.session_state[key] = {} if isinstance(default, dict) else default


def get_current_user_id() -> str | None:
    """Return the authenticated user's ObjectId string if valid."""
    uid = st.session_state.get("user_id")
    if not uid:
        return None
    try:
        ObjectId(str(uid))
        return str(uid)
    except (InvalidId, TypeError):
        return None


def is_authenticated() -> bool:
    """Check whether the current session holds a valid authenticated user."""
    return bool(st.session_state.get("authenticated")) and get_current_user_id() is not None


def require_authentication(db: Database | None = None) -> dict[str, Any] | None:
    """Server-side guard for protected pages. Clears invalid sessions and returns user info."""
    init_session_state()
    if not is_authenticated():
        clear_session()
        return None

    uid = get_current_user_id()
    if uid is None:
        clear_session()
        return None

    if db is not None:
        user_doc = get_user_by_id(db, uid)
        if not user_doc:
            clear_session()
            return None
        # Sync display name in case it was updated on the Profile page.
        st.session_state["user_name"] = str(user_doc.get("full_name", st.session_state.get("user_name", "")))
        st.session_state["user_email"] = str(user_doc.get("email", st.session_state.get("user_email", "")))
        return user_doc

    return {
        "_id": ObjectId(uid),
        "full_name": st.session_state.get("user_name", "User"),
        "email": st.session_state.get("user_email", ""),
    }
