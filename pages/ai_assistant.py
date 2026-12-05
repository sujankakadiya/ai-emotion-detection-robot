from __future__ import annotations

from typing import Any

import streamlit as st
from pymongo.database import Database

from auth.session import require_authentication
from database.connection import DatabaseOperationError
from database.history import get_user_dashboard_stats, get_user_history
from database.settings import get_user_settings
from ui.styles import render_disclaimer_banner
from utils.ai_assistant import detect_ai_provider_config, generate_assistant_response
from utils.emotion_detector import emotion_emojis


def _get_user_chat_history(user_id: str) -> list[dict[str, str]]:
    """Retrieve isolated session chat history strictly for user_id."""
    chats = st.session_state.get("assistant_chats")
    if not isinstance(chats, dict):
        chats = {}
        st.session_state["assistant_chats"] = chats
    if user_id not in chats or not isinstance(chats[user_id], list):
        chats[user_id] = []
    return chats[user_id]


def _resolve_latest_context(db: Database, user_id: str) -> dict[str, Any] | None:
    """Use session detection context for this user or load their latest MongoDB scan."""
    session_ctx = st.session_state.get("latest_detection_context")
    if isinstance(session_ctx, dict) and session_ctx.get("user_id") == user_id:
        return session_ctx

    try:
        recent = get_user_history(db, user_id, limit=1)
    except DatabaseOperationError:
        return None

    if not recent:
        return None

    latest = recent[0]
    faces = latest.get("faces") or []
    if not faces:
        return None
    primary = faces[0]
    return {
        "user_id": user_id,
        "detection_type": latest.get("detection_type", "camera"),
        "detected_at": str(latest.get("detected_at") or latest.get("created_at") or ""),
        "total_faces": int(latest.get("total_faces") or len(faces)),
        "primary_emotion": primary.get("emotion", "neutral"),
        "primary_confidence": float(primary.get("confidence") or 0.0),
        "primary_scores": dict(primary.get("all_scores") or {}),
        "faces": faces,
    }


def render_ai_assistant_page(db: Database, user: dict[str, Any]) -> None:
    """Render the AI Emotion Assistant chat page with privacy & safety guardrails."""
    verified_user = require_authentication(db)
    if verified_user is None:
        st.warning("Your session has expired. Please sign in again.")
        st.rerun()
        return

    user_id = str(verified_user["_id"])

    st.markdown("## 🤖 AI Emotion Assistant")
    st.caption(
        "Ask questions about your facial expression predictions, confidence scores, "
        "FER limitations, or general everyday wellness ideas."
    )

    render_disclaimer_banner(
        "Safety & Accuracy Notice: This assistant helps explain probabilistic AI facial expression estimates "
        "and general wellness activities. It cannot read true internal feelings and does not provide medical or mental health diagnoses."
    )

    provider_cfg = detect_ai_provider_config()
    if provider_cfg["configured"]:
        st.success(
            f"🟢 AI Provider Connected: **{str(provider_cfg['provider']).upper()}** (`{provider_cfg['model']}`)"
        )
    else:
        st.info(
            "ℹ️ **No external AI API key is configured.** You can still use the **Offline Informational Guide** below, "
            "or add `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY` to `.streamlit/secrets.toml`."
        )
        with st.expander("How to enable an AI Provider"):
            st.markdown(
                """
                Add one of the following keys to `.streamlit/secrets.toml`:
                ```toml
                GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
                # or OPENAI_API_KEY = "YOUR_OPENAI_API_KEY"
                # or GROQ_API_KEY = "YOUR_GROQ_API_KEY"
                ```
                No personal account details (name, email, or user ID) are ever sent to external AI providers.
                """
            )

    latest_ctx = _resolve_latest_context(db, user_id)

    try:
        settings = get_user_settings(db, user_id)
    except DatabaseOperationError:
        settings = {"share_recent_summary_with_ai": True}

    top_left, top_right = st.columns([3, 1.2])
    with top_left:
        if latest_ctx and latest_ctx.get("faces"):
            faces = latest_ctx["faces"]
            summary_bits = []
            for f in faces:
                emo = str(f.get("emotion", "neutral")).lower()
                icon = emotion_emojis.get(emo, "🙂")
                conf = float(f.get("confidence") or 0.0) * 100
                f_id = f.get("face_id", f"Face {f.get('face_number', 1)}")
                summary_bits.append(f"{f_id}: {icon} {emo.capitalize()} ({conf:.1f}%)")
            st.markdown("**Active Scan Context:** " + " · ".join(summary_bits))
        else:
            st.markdown("**Active Scan Context:** No scan detected yet (general guidance mode).")

    with top_right:
        if st.button("🗑️ Clear Chat", key="assistant_clear_chat_btn", use_container_width=True):
            st.session_state.setdefault("assistant_chats", {})[user_id] = []
            st.rerun()

    share_summary = st.checkbox(
        "Include my recent aggregate emotion summary in assistant context",
        value=bool(settings.get("share_recent_summary_with_ai", True)),
        key="assistant_share_summary_chk",
    )

    recent_summary = None
    if share_summary:
        try:
            recent_summary = get_user_dashboard_stats(db, user_id, recent_limit=0)
        except DatabaseOperationError:
            recent_summary = None

    chat_history = _get_user_chat_history(user_id)

    # Quick starter prompts
    st.markdown("##### 💡 Quick Questions")
    q1, q2, q3 = st.columns(3)
    quick_prompt: str | None = None
    with q1:
        if st.button("Explain my latest result", key="assistant_q1", use_container_width=True):
            quick_prompt = "Can you explain my latest emotion detection result and confidence scores?"
    with q2:
        if st.button("What are FER limitations?", key="assistant_q2", use_container_width=True):
            quick_prompt = "What are the limitations of facial emotion recognition AI?"
    with q3:
        if st.button("Suggest simple wellness tips", key="assistant_q3", use_container_width=True):
            quick_prompt = "What are some simple everyday wellness activities like breaks, music, walking, or journaling?"

    # Render conversation history
    if not chat_history:
        with st.chat_message("assistant"):
            st.markdown(
                "Hello! I'm your **EmotionAI Assistant**. Ask me about your latest facial expression scan, "
                "what the seven confidence scores mean, or general everyday wellness activities."
            )
    else:
        for msg in chat_history:
            role = msg.get("role", "assistant")
            with st.chat_message(role):
                st.markdown(msg.get("content", ""))

    # Chat input form with explicit Send button
    with st.form("assistant_chat_form", clear_on_submit=True):
        in_col, btn_col = st.columns([5, 1])
        with in_col:
            typed_prompt = st.text_input(
                "Ask the EmotionAI Assistant",
                placeholder="Ask about your latest emotion scores, confidence %, or general mood tips...",
                label_visibility="collapsed",
                key="assistant_message_input",
            )
        with btn_col:
            send_clicked = st.form_submit_button(
                "Send",
                type="primary",
                use_container_width=True,
                key="assistant_send_btn",
            )

    user_query: str | None = None
    if quick_prompt:
        user_query = quick_prompt
    elif send_clicked:
        if not (typed_prompt or "").strip():
            st.warning("Please enter a message before sending.")
        else:
            user_query = typed_prompt.strip()

    if user_query:
        with st.spinner("Generating supportive response..."):
            result = generate_assistant_response(
                user_message=user_query,
                conversation_history=chat_history,
                latest_context=latest_ctx,
                recent_summary=recent_summary,
                allow_recent_summary=share_summary,
            )

        if result["ok"]:
            chat_history.append({"role": "user", "content": user_query})
            chat_history.append({"role": "assistant", "content": result["reply"]})
            st.rerun()
        else:
            st.error(f"❌ {result['error']}")
