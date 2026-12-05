from __future__ import annotations

import html

import streamlit as st

st.set_page_config(
    page_title="EmotionAI — AI Emotion Detection Robot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

from auth.login import render_login_page
from auth.session import clear_session, init_session_state, is_authenticated, require_authentication
from auth.signup import render_signup_page
from database.connection import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseOperationError,
    get_database,
)
from pages.achievements import render_achievements_page
from pages.ai_assistant import render_ai_assistant_page
from pages.analytics import render_analytics_page
from pages.dashboard import render_dashboard_page
from pages.emotion_detection import render_emotion_detection_page
from pages.history import render_history_page
from pages.profile import render_profile_page
from pages.reports import render_reports_page
from ui.styles import apply_custom_css

apply_custom_css()
init_session_state()


def _connect_database():
    """Attempt to obtain the MongoDB database connection safely."""
    try:
        return get_database(), None
    except (DatabaseConfigurationError, DatabaseConnectionError, DatabaseOperationError) as exc:
        return None, str(exc)


def _render_sidebar(user_name: str, user_email: str) -> str:
    """Render the dark SaaS sidebar navigation and logout button."""
    nav_items = [
        ("Dashboard", "🏠 Dashboard"),
        ("Emotion Detection", "📸 Multi-Face Detection"),
        ("AI Emotion Assistant", "🤖 AI Emotion Assistant"),
        ("Emotion Reports", "📑 Emotion Reports"),
        ("History", "🗂️ Emotion History"),
        ("Analytics", "📈 Analytics"),
        ("Achievements & Badges", "🏆 Achievements & Badges"),
        ("Profile", "👤 Profile"),
    ]

    with st.sidebar:
        st.markdown("## 🤖 EmotionAI")
        st.caption("Facial Expression Intelligence")
        safe_name = html.escape(user_name or "User")
        safe_email = html.escape(user_email or "")
        st.markdown(
            f"""
            <div class="sidebar-profile-box">
                <div class="sidebar-profile-name">👤 {safe_name}</div>
                <div class="sidebar-profile-email">{safe_email}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        current_page = st.session_state.get("current_page", "Dashboard")
        for page_key, page_label in nav_items:
            btn_type = "primary" if current_page == page_key else "secondary"
            if st.button(page_label, key=f"nav_{page_key}", type=btn_type, use_container_width=True):
                st.session_state["current_page"] = page_key
                st.rerun()

        st.markdown("---")
        if st.button("🚪 Logout", key="sidebar_logout_btn", use_container_width=True):
            clear_session()
            st.rerun()

    return st.session_state.get("current_page", "Dashboard")


def main() -> None:
    db, db_error = _connect_database()

    if db_error:
        st.error(f"Database Status: {db_error}")
        with st.expander("How to configure MongoDB Atlas secrets"):
            st.markdown(
                """
                1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
                2. Replace `YOUR_MONGODB_ATLAS_CONNECTION_STRING` with your MongoDB Atlas SRV URI.
                3. Keep `MONGODB_DATABASE = "emotion_robot"` (or your preferred database name).
                4. Restart the Streamlit app.
                """
            )

    # Server-side authentication gate
    if not is_authenticated():
        auth_view = st.session_state.get("auth_view", "login")
        if auth_view == "signup":
            render_signup_page(db)
        else:
            render_login_page(db)
        return

    if db is None:
        st.warning("Database connection is required for protected pages. Please check your configuration.")
        if st.button("Sign Out", key="db_missing_signout_btn"):
            clear_session()
            st.rerun()
        return

    verified_user = require_authentication(db)
    if verified_user is None:
        st.warning("Session could not be verified. Please sign in again.")
        render_login_page(db)
        return

    user_name = str(verified_user.get("full_name", "User"))
    user_email = str(verified_user.get("email", ""))

    selected_page = _render_sidebar(user_name=user_name, user_email=user_email)

    if selected_page == "Dashboard":
        render_dashboard_page(db, verified_user)
    elif selected_page == "Emotion Detection":
        render_emotion_detection_page(db, verified_user)
    elif selected_page == "AI Emotion Assistant":
        render_ai_assistant_page(db, verified_user)
    elif selected_page == "Emotion Reports":
        render_reports_page(db, verified_user)
    elif selected_page == "History":
        render_history_page(db, verified_user)
    elif selected_page == "Analytics":
        render_analytics_page(db, verified_user)
    elif selected_page == "Achievements & Badges":
        render_achievements_page(db, verified_user)
    elif selected_page == "Profile":
        render_profile_page(db, verified_user)
    else:
        render_dashboard_page(db, verified_user)


if __name__ == "__main__":
    main()
