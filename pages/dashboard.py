from __future__ import annotations

from typing import Any

import streamlit as st
from pymongo.database import Database

from auth.session import clear_session, require_authentication
from database.connection import DatabaseOperationError
from database.history import get_user_dashboard_stats
from ui.styles import render_kpi_card, render_top_header
from utils.emotion_detector import emotion_emojis
from utils.helpers import format_timestamp


def render_dashboard_page(db: Database, user: dict[str, Any]) -> None:
    """Render the personalized EmotionAI user dashboard."""
    verified_user = require_authentication(db)
    if verified_user is None:
        st.warning("Your session has expired. Please sign in again.")
        st.rerun()
        return

    user_id = str(verified_user["_id"])
    user_name = str(verified_user.get("full_name", "User"))
    user_email = str(verified_user.get("email", ""))

    header_col, action_col = st.columns([5, 1.2])
    with header_col:
        render_top_header(
            user_name=user_name,
            user_email=user_email,
            subtitle="Personal EmotionAI Dashboard",
        )
    with action_col:
        st.markdown("<div style='height: 1.4rem;'></div>", unsafe_allow_html=True)
        if st.button("🚪 Logout", key="dashboard_logout_btn", use_container_width=True):
            clear_session()
            st.rerun()

    try:
        stats = get_user_dashboard_stats(db, user_id, recent_limit=8)
    except DatabaseOperationError as exc:
        st.error(str(exc))
        return

    most_emo = stats["most_frequent_emotion"]
    if most_emo:
        most_emo_display = f"{emotion_emojis.get(most_emo, '🙂')} {most_emo.capitalize()}"
    else:
        most_emo_display = "—"

    avg_conf_display = (
        f"{stats['average_confidence'] * 100:.1f}%" if stats["total_scans"] > 0 else "—"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "Total Emotion Scans",
            str(stats["total_scans"]),
            f"{stats.get('total_faces', stats['total_scans'])} face(s) detected",
        )
    with c2:
        render_kpi_card("Happy Detections", f"😄 {stats['happy_count']}", "Positive faces")
    with c3:
        render_kpi_card("Sad Detections", f"😢 {stats['sad_count']}", "Low-mood faces")
    with c4:
        render_kpi_card("Most Frequent", most_emo_display, "Dominant mood")
    with c5:
        render_kpi_card("Avg. Confidence", avg_conf_display, "Model certainty")

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    quick_col1, quick_col2, quick_col3, quick_col4 = st.columns(4)
    with quick_col1:
        if st.button("📸 Multi-Face Scan", type="primary", use_container_width=True, key="dash_quick_scan"):
            st.session_state["current_page"] = "Emotion Detection"
            st.rerun()
    with quick_col2:
        if st.button("🤖 AI Assistant", use_container_width=True, key="dash_quick_assistant"):
            st.session_state["current_page"] = "AI Emotion Assistant"
            st.rerun()
    with quick_col3:
        if st.button("📑 Emotion Reports", use_container_width=True, key="dash_quick_reports"):
            st.session_state["current_page"] = "Emotion Reports"
            st.rerun()
    with quick_col4:
        if st.button("🏆 Achievements", use_container_width=True, key="dash_quick_badges"):
            st.session_state["current_page"] = "Achievements & Badges"
            st.rerun()

    st.markdown("### 🕒 Recent Activity")

    recent_records = stats["recent_activity"]
    if not recent_records:
        st.info(
            "No detections recorded yet. Open **Multi-Face Detection** to capture your first facial expression scan."
        )
        return

    for rec in recent_records:
        emo = str(rec.get("emotion", "neutral")).lower()
        emoji = emotion_emojis.get(emo, "🙂")
        conf = float(rec.get("confidence") or 0.0) * 100
        category = str(rec.get("category", "—"))
        ts = format_timestamp(rec.get("detected_at") or rec.get("created_at"))
        total_faces = int(rec.get("total_faces") or 1)
        face_badge = f"{total_faces} face{'s' if total_faces != 1 else ''}"

        with st.container(border=True):
            col_a, col_b, col_c, col_d = st.columns([2.0, 1.2, 1.8, 2.2])
            with col_a:
                st.markdown(f"**{emoji} {emo.capitalize()}** · {face_badge}")
            with col_b:
                st.markdown(f"Confidence: **`{conf:.1f}%`**")
            with col_c:
                st.markdown(f"Category: `{category}`")
            with col_d:
                st.caption(f"🕒 {ts}")
