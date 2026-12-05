from __future__ import annotations

from typing import Any

import streamlit as st
from pymongo.database import Database

from auth.session import require_authentication
from database.connection import DatabaseOperationError
from ui.styles import render_kpi_card
from utils.achievements import evaluate_and_unlock_achievements
from utils.helpers import format_timestamp


def render_achievements_page(db: Database, user: dict[str, Any]) -> None:
    """Render user-specific Achievements & Badges unlocked from real detection activity."""
    verified_user = require_authentication(db)
    if verified_user is None:
        st.warning("Your session has expired. Please sign in again.")
        st.rerun()
        return

    user_id = str(verified_user["_id"])

    st.markdown("## 🏆 Achievements & Badges")
    st.caption(
        "Earn badges automatically from your genuine facial emotion detection activity in MongoDB."
    )

    try:
        overview = evaluate_and_unlock_achievements(db, user_id)
    except DatabaseOperationError as exc:
        st.error(f"❌ {exc}")
        return

    unlocked_count = overview["unlocked_count"]
    total_available = overview["total_available"]
    locked_count = overview["locked_count"]
    metrics = overview["metrics"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Unlocked Badges", f"🏆 {unlocked_count}", f"of {total_available} available")
    with k2:
        render_kpi_card("Locked Badges", f"🔒 {locked_count}", "Remaining to earn")
    with k3:
        render_kpi_card(
            "Emotions Discovered",
            f"{metrics['discovered_emotions_count']} / 7",
            "Unique categories",
        )
    with k4:
        render_kpi_card(
            "Active Days (UTC)",
            f"{metrics['distinct_active_days']} / 7",
            f"{metrics['total_sessions']} total session(s)",
        )

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
    overall_pct = (unlocked_count / total_available) if total_available else 0.0
    st.progress(overall_pct, text=f"Overall Badge Completion: {unlocked_count} / {total_available}")

    st.markdown("### ✅ Unlocked Badges")
    unlocked_badges = overview["unlocked_badges"]
    if not unlocked_badges:
        st.info(
            "No badges unlocked yet. Complete your first scan in **Multi-Face Detection** to unlock **First Detection**!"
        )
    else:
        for idx in range(0, len(unlocked_badges), 2):
            cols = st.columns(2)
            for col, badge in zip(cols, unlocked_badges[idx : idx + 2]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"#### {badge['icon']} {badge['title']} · `Unlocked`")
                        st.write(badge["description"])
                        st.progress(1.0)
                        st.caption(f"🔓 Unlocked on {format_timestamp(badge.get('unlocked_at'))}")

    st.markdown("### 🔒 Locked Badges & Progress")
    locked_badges = overview["locked_badges"]
    if not locked_badges:
        st.success("🎉 Incredible! You have unlocked every available badge in EmotionAI!")
    else:
        for idx in range(0, len(locked_badges), 2):
            cols = st.columns(2)
            for col, badge in zip(cols, locked_badges[idx : idx + 2]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"#### {badge['icon']} {badge['title']} · `Locked`")
                        st.write(badge["description"])
                        st.progress(float(badge["progress_ratio"]))
                        st.caption(f"Progress: **{badge['progress_label']}**")
