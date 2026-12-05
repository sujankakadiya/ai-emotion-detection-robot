from __future__ import annotations

from typing import Any

import streamlit as st
from pymongo.database import Database

from auth.security import validate_full_name
from auth.session import clear_session, require_authentication
from database.connection import DatabaseOperationError, ping_database
from database.settings import get_user_settings, upsert_user_settings
from database.users import update_user_full_name
from utils.helpers import format_timestamp


def render_profile_page(db: Database, user: dict[str, Any]) -> None:
    """Render user profile details, update form, detection preferences, and logout."""
    verified_user = require_authentication(db)
    if verified_user is None:
        st.warning("Your session has expired. Please sign in again.")
        st.rerun()
        return

    user_id = str(verified_user["_id"])
    full_name = str(verified_user.get("full_name", ""))
    email = str(verified_user.get("email", ""))
    created_at = format_timestamp(verified_user.get("created_at"))
    last_login = format_timestamp(verified_user.get("last_login_at"))

    st.markdown("## 👤 User Profile & Account Settings")
    st.caption("Manage your personal details, AI detection preferences, and session security.")

    left_col, right_col = st.columns([1.2, 1.1])

    with left_col:
        with st.container(border=True):
            st.markdown("### 📋 Account Details")
            st.text_input("Email Address", value=email, disabled=True)
            st.text_input("Account Created", value=created_at, disabled=True)
            st.text_input("Last Login", value=last_login, disabled=True)

            st.markdown("---")
            st.markdown("### ✏️ Update Profile")
            with st.form("update_profile_form"):
                new_name = st.text_input("Full Name", value=full_name)
                save_btn = st.form_submit_button("Save Changes", type="primary", use_container_width=True)

            if save_btn:
                ok_name, err_msg = validate_full_name(new_name)
                if not ok_name:
                    st.error(err_msg)
                else:
                    try:
                        updated = update_user_full_name(db, user_id, new_name)
                        if updated:
                            st.session_state["user_name"] = new_name.strip()
                            st.success("Profile updated successfully!")
                            st.rerun()
                        else:
                            st.error("Unable to locate your account record.")
                    except (DatabaseOperationError, ValueError) as exc:
                        st.error(str(exc))

    with right_col:
        with st.container(border=True):
            st.markdown("### ⚙️ Detection, Assistant & Report Preferences")
            try:
                settings = get_user_settings(db, user_id)
            except DatabaseOperationError:
                settings = {
                    "voice_enabled": True,
                    "mtcnn_fallback_enabled": True,
                    "share_recent_summary_with_ai": True,
                    "default_report_period": "Weekly",
                }

            report_periods = ["Daily", "Weekly", "Monthly"]
            current_period = settings.get("default_report_period", "Weekly")
            period_idx = report_periods.index(current_period) if current_period in report_periods else 1

            with st.form("update_settings_form"):
                voice_pref = st.toggle(
                    "Enable AI Voice Responses (pyttsx3)",
                    value=settings["voice_enabled"],
                    key="profile_voice_pref",
                )
                mtcnn_pref = st.toggle(
                    "Enable MTCNN Face Detection Fallback",
                    value=settings["mtcnn_fallback_enabled"],
                    key="profile_mtcnn_pref",
                )
                ai_summary_pref = st.toggle(
                    "Allow AI Assistant to use recent aggregate summary",
                    value=settings.get("share_recent_summary_with_ai", True),
                    key="profile_ai_summary_pref",
                )
                default_period_pref = st.selectbox(
                    "Default Emotion Report Period",
                    options=report_periods,
                    index=period_idx,
                    key="profile_default_report_period",
                )
                save_prefs = st.form_submit_button("Save Preferences", use_container_width=True, key="profile_save_prefs_btn")

            if save_prefs:
                try:
                    upsert_user_settings(
                        db,
                        user_id,
                        voice_pref,
                        mtcnn_pref,
                        share_recent_summary_with_ai=ai_summary_pref,
                        default_report_period=default_period_pref,
                    )
                    st.success("Preferences saved to MongoDB.")
                except DatabaseOperationError as exc:
                    st.error(str(exc))

        with st.container(border=True):
            st.markdown("### 🔐 Security & Connection")
            db_ok, db_msg = ping_database(db)
            if db_ok:
                st.success(f"🟢 {db_msg}")
            else:
                st.error(f"🔴 {db_msg}")

            st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
            if st.button("🚪 Sign Out of EmotionAI", type="secondary", use_container_width=True):
                clear_session()
                st.rerun()
