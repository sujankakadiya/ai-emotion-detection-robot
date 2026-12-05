from __future__ import annotations

from datetime import date
from typing import Any

import streamlit as st
from pymongo.database import Database

from auth.session import require_authentication
from database.connection import DatabaseOperationError
from database.history import (
    clear_user_history,
    count_user_history,
    delete_history_record,
    get_user_history,
)
from utils.emotion_detector import SUPPORTED_EMOTIONS, emotion_emojis
from utils.helpers import format_timestamp

_PAGE_SIZE = 20


def render_history_page(db: Database, user: dict[str, Any]) -> None:
    """Render permanent MongoDB emotion history with filters, pagination, and deletion controls."""
    verified_user = require_authentication(db)
    if verified_user is None:
        st.warning("Your session has expired. Please sign in again.")
        st.rerun()
        return

    user_id = str(verified_user["_id"])

    st.markdown("## 🗂️ Permanent Emotion History")
    st.caption("Browse, filter, inspect multi-face sessions, or remove your saved emotion detection records.")

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.3, 1.2, 1.2, 1.1])
        with f1:
            emotion_options = ["All"] + [e.capitalize() for e in SUPPORTED_EMOTIONS]
            selected_emotion = st.selectbox(
                "Filter by Emotion",
                options=emotion_options,
                key="history_emotion_filter",
            )
        with f2:
            use_date_filter = st.checkbox(
                "Filter by Date Range",
                value=False,
                key="history_use_date_filter",
            )
        with f3:
            start_dt: date | None = (
                st.date_input("From Date", disabled=not use_date_filter, key="history_start_date")
                if use_date_filter
                else None
            )
        with f4:
            end_dt: date | None = (
                st.date_input("To Date", disabled=not use_date_filter, key="history_end_date")
                if use_date_filter
                else None
            )

    if use_date_filter and start_dt and end_dt and start_dt > end_dt:
        st.warning("⚠️ 'From Date' cannot be after 'To Date'.")
        return

    try:
        total_matching = count_user_history(
            db=db,
            user_id=user_id,
            emotion_filter=selected_emotion.lower(),
            start_date=start_dt,
            end_date=end_dt,
        )
    except DatabaseOperationError as exc:
        st.error(str(exc))
        return

    total_pages = max(1, (total_matching + _PAGE_SIZE - 1) // _PAGE_SIZE)
    page_num = st.session_state.get("history_page_num", 1)
    if page_num > total_pages:
        page_num = 1
        st.session_state["history_page_num"] = 1

    try:
        records = get_user_history(
            db=db,
            user_id=user_id,
            emotion_filter=selected_emotion.lower(),
            start_date=start_dt,
            end_date=end_dt,
            limit=_PAGE_SIZE,
            skip=(page_num - 1) * _PAGE_SIZE,
        )
    except DatabaseOperationError as exc:
        st.error(str(exc))
        return

    top_bar_left, top_bar_right = st.columns([3, 1.4])
    with top_bar_left:
        st.markdown(
            f"**Showing `{len(records)}` of `{total_matching}` session(s)** (newest first · page {page_num}/{total_pages})"
        )
    with top_bar_right:
        if total_matching > 0 and not st.session_state.get("confirm_clear_history", False):
            if st.button("🗑️ Clear All History", key="history_clear_all_btn", use_container_width=True):
                st.session_state["confirm_clear_history"] = True
                st.rerun()

    if st.session_state.get("confirm_clear_history", False):
        st.warning(
            "Are you sure you want to permanently delete ALL of your emotion history records? This cannot be undone."
        )
        c_confirm, c_cancel, _ = st.columns([1.2, 1.2, 3])
        with c_confirm:
            if st.button("Yes, Delete All", type="primary", key="history_confirm_clear_btn", use_container_width=True):
                try:
                    deleted = clear_user_history(db, user_id)
                    st.session_state["confirm_clear_history"] = False
                    st.session_state["history_page_num"] = 1
                    st.success(f"Deleted {deleted} record(s) from your history.")
                    st.rerun()
                except DatabaseOperationError as exc:
                    st.error(str(exc))
        with c_cancel:
            if st.button("Cancel", key="history_cancel_clear_btn", use_container_width=True):
                st.session_state["confirm_clear_history"] = False
                st.rerun()

    if not records:
        st.info(
            "📭 No emotion history found matching your filters. Visit **Multi-Face Detection** to run a new scan."
        )
        return

    for rec in records:
        rec_id = str(rec["_id"])
        emo = str(rec.get("emotion", "neutral")).lower()
        emoji = emotion_emojis.get(emo, "🙂")
        conf_pct = float(rec.get("confidence") or 0.0) * 100
        category = str(rec.get("category", "—"))
        ai_resp = str(rec.get("ai_response", ""))
        total_faces = int(rec.get("total_faces") or 1)
        det_type = str(rec.get("detection_type") or "camera").capitalize()
        ts = format_timestamp(rec.get("detected_at") or rec.get("created_at"))
        faces = rec.get("faces", [])

        with st.container(border=True):
            col1, col2, col3, col4 = st.columns([2.2, 1.3, 2.0, 0.9])
            with col1:
                st.markdown(f"### {emoji} {emo.capitalize()} · `{conf_pct:.1f}%`")
                st.caption(f"🕒 {ts} · {total_faces} face(s) · {det_type}")
            with col2:
                st.markdown("**Category**")
                st.write(category)
            with col3:
                st.markdown("**AI Response**")
                st.write(ai_resp or "—")
            with col4:
                if st.button("Delete", key=f"del_{rec_id}", use_container_width=True):
                    try:
                        removed = delete_history_record(db, user_id, rec_id)
                        if removed:
                            st.toast("Record deleted.", icon="🗑️")
                            st.rerun()
                        else:
                            st.error("Record could not be deleted.")
                    except DatabaseOperationError as exc:
                        st.error(str(exc))

            if faces:
                with st.expander(f"View Face Breakdown & All Emotion Scores ({len(faces)} face(s))"):
                    for f_item in faces:
                        f_id = f_item.get("face_id", f"Face {f_item.get('face_number', 1)}")
                        f_emo = str(f_item.get("emotion", "neutral")).lower()
                        f_icon = emotion_emojis.get(f_emo, "🙂")
                        f_conf = float(f_item.get("confidence") or 0.0) * 100
                        st.markdown(f"**{f_id}:** {f_icon} {f_emo.capitalize()} (`{f_conf:.1f}%`) · `{f_item.get('category', '—')}`")
                        f_scores = f_item.get("all_scores", {})
                        if isinstance(f_scores, dict) and f_scores:
                            sorted_scores = sorted(f_scores.items(), key=lambda x: x[1], reverse=True)
                            score_cols = st.columns(len(sorted_scores))
                            for scol, (s_emo, s_val) in zip(score_cols, sorted_scores):
                                s_icon = emotion_emojis.get(str(s_emo).lower(), "🙂")
                                scol.metric(f"{s_icon} {str(s_emo).capitalize()}", f"{float(s_val) * 100:.0f}%")

    if total_pages > 1:
        p_prev, p_info, p_next = st.columns([1, 2, 1])
        with p_prev:
            if st.button("⬅️ Previous", disabled=(page_num <= 1), key="history_prev_page", use_container_width=True):
                st.session_state["history_page_num"] = page_num - 1
                st.rerun()
        with p_info:
            st.markdown(f"<div style='text-align:center; padding-top:0.4rem;'>Page {page_num} of {total_pages}</div>", unsafe_allow_html=True)
        with p_next:
            if st.button("Next ➡️", disabled=(page_num >= total_pages), key="history_next_page", use_container_width=True):
                st.session_state["history_page_num"] = page_num + 1
                st.rerun()
