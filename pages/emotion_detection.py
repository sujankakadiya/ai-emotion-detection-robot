from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import streamlit as st
from pymongo.database import Database

from auth.session import require_authentication
from database.connection import DatabaseOperationError
from database.history import insert_detection_session
from database.settings import get_user_settings, upsert_user_settings
from ui.styles import render_disclaimer_banner
from utils.achievements import evaluate_and_unlock_achievements
from utils.emotion_detector import (
    EmotionDetectorError,
    decode_image_bytes,
    detect_and_annotate_image,
    emotion_emojis,
)
from utils.helpers import compute_image_hash, validate_uploaded_image_file
from utils.voice import speak_response


def _build_assistant_context(
    user_id: str,
    faces: list[dict[str, Any]],
    detection_type: str,
) -> dict[str, Any]:
    """Build privacy-safe detection context for the AI Emotion Assistant."""
    primary = faces[0]
    return {
        "user_id": user_id,
        "detection_type": detection_type,
        "detected_at": datetime.now(timezone.utc).isoformat(),
        "total_faces": len(faces),
        "primary_emotion": primary["emotion"],
        "primary_confidence": primary["confidence"],
        "primary_scores": dict(primary["all_scores"]),
        "faces": [
            {
                "face_id": f["face_id"],
                "face_number": f["face_number"],
                "emotion": f["emotion"],
                "confidence": f["confidence"],
                "category": f["category"],
                "all_scores": dict(f["all_scores"]),
            }
            for f in faces
        ],
    }


def render_emotion_detection_page(db: Database, user: dict[str, Any]) -> None:
    """Render the Multi-Face FER Emotion Detection Studio with MongoDB persistence."""
    verified_user = require_authentication(db)
    if verified_user is None:
        st.warning("Your session has expired. Please sign in again.")
        st.rerun()
        return

    user_id = str(verified_user["_id"])

    st.markdown("## 🤖 Multi-Face AI Emotion Detection Studio")
    st.caption(
        "Capture a webcam snapshot or upload an image to detect multiple faces, "
        "analyze all seven emotion scores per face, and save your session securely."
    )

    render_disclaimer_banner(
        "Informational Notice: Automated facial expression recognition provides probabilistic visual estimates "
        "based on facial landmarks and does not establish a person's true internal emotional state. "
        "Face IDs (Face 1, Face 2, ...) are temporary labels for this session only, and original images are not stored."
    )

    try:
        settings = get_user_settings(db, user_id)
    except DatabaseOperationError:
        settings = {"voice_enabled": True, "mtcnn_fallback_enabled": True}

    opt_col1, opt_col2, opt_col3 = st.columns([1.4, 1.4, 1.4])
    with opt_col1:
        voice_enabled = st.toggle(
            "🔊 Speak AI Voice Response",
            value=settings["voice_enabled"],
            key="detect_voice_toggle",
        )
    with opt_col2:
        mtcnn_enabled = st.toggle(
            "🎯 Enable MTCNN Fallback Detector",
            value=settings["mtcnn_fallback_enabled"],
            key="detect_mtcnn_toggle",
        )
    with opt_col3:
        input_mode = st.radio(
            "Input Source",
            options=["Webcam Capture", "Upload Image"],
            horizontal=True,
            key="detect_input_mode",
        )

    if (
        voice_enabled != settings["voice_enabled"]
        or mtcnn_enabled != settings["mtcnn_fallback_enabled"]
    ):
        try:
            upsert_user_settings(db, user_id, voice_enabled, mtcnn_enabled)
        except DatabaseOperationError:
            pass

    raw_bytes: bytes | None = None
    detection_type = "camera"

    if input_mode == "Webcam Capture":
        try:
            picture = st.camera_input("📸 Capture Your Face", key="detect_camera_input")
        except Exception:
            st.error(
                "❌ Unable to access the camera. Please check browser camera permissions and ensure no other app is locking the webcam."
            )
            return

        if picture is None:
            st.session_state["last_processed_image_hash"] = None
            st.session_state["last_scan_results"] = None
            st.session_state["last_scan_image_rgb"] = None
            st.info(
                "Point your camera at one or more faces and click **Take Photo** above to run multi-face AI emotion detection."
            )
            return

        raw_bytes = picture.getvalue()
        detection_type = "camera"
    else:
        uploaded = st.file_uploader(
            "🖼️ Upload an Image (JPG, JPEG, PNG, WEBP — max 10 MB)",
            type=["jpg", "jpeg", "png", "webp"],
            key="detect_file_uploader",
        )
        if uploaded is None:
            st.session_state["last_processed_image_hash"] = None
            st.session_state["last_scan_results"] = None
            st.session_state["last_scan_image_rgb"] = None
            st.info("Upload a photo containing one or more faces to run multi-face AI emotion detection.")
            return

        candidate_bytes = uploaded.getvalue()
        valid_file, file_err = validate_uploaded_image_file(uploaded.name, candidate_bytes)
        if not valid_file:
            st.error(f"❌ {file_err}")
            return

        raw_bytes = candidate_bytes
        detection_type = "upload"

    image_hash = compute_image_hash(raw_bytes)
    is_new_capture = st.session_state.get("last_processed_image_hash") != image_hash

    if is_new_capture:
        image_bgr = decode_image_bytes(raw_bytes)
        if image_bgr is None:
            st.error("❌ Invalid or corrupted image file. Please capture or upload a valid image.")
            return

        with st.spinner("Analyzing faces and facial expressions with FER..."):
            try:
                detection_output = detect_and_annotate_image(
                    image_bgr=image_bgr,
                    use_mtcnn_fallback=mtcnn_enabled,
                )
            except EmotionDetectorError as exc:
                st.error(f"❌ {exc}")
                return

        if detection_output.get("fallback_warning"):
            st.warning(detection_output["fallback_warning"])

        faces = detection_output["faces"]
        rgb_image = detection_output["rgb_image"]

        st.session_state["last_processed_image_hash"] = image_hash
        st.session_state["last_scan_results"] = faces
        st.session_state["last_scan_image_rgb"] = rgb_image

        if faces:
            try:
                insert_detection_session(
                    db=db,
                    user_id=user_id,
                    faces=faces,
                    detection_type=detection_type,
                )
                st.toast(
                    f"Saved detection session ({len(faces)} face(s)) to MongoDB.",
                    icon="✅",
                )

                # Update latest context for AI Emotion Assistant
                st.session_state["latest_detection_context"] = _build_assistant_context(
                    user_id=user_id,
                    faces=faces,
                    detection_type=detection_type,
                )

                # Evaluate achievements immediately after saving session
                ach_status = evaluate_and_unlock_achievements(db, user_id)
                for badge in ach_status.get("newly_unlocked", []):
                    st.toast(
                        f"Achievement Unlocked: {badge['icon']} {badge['title']}!",
                        icon="🏆",
                    )
            except DatabaseOperationError as exc:
                st.error(f"⚠️ {exc}")

            if voice_enabled:
                spoken, voice_msg = speak_response(faces[0]["ai_response"])
                if not spoken:
                    st.caption(f"ℹ️ Voice output skipped: {voice_msg}")
    else:
        faces = st.session_state.get("last_scan_results") or []
        rgb_image = st.session_state.get("last_scan_image_rgb")

    if not faces:
        st.error(
            "❌ No face detected. Please ensure clear lighting, face the camera directly, and try again."
        )
        return

    st.subheader(f"👥 Total Faces Detected: {len(faces)}")

    img_col, summary_col = st.columns([1.15, 1.35])
    with img_col:
        if rgb_image is not None:
            st.image(
                rgb_image,
                caption=f"Annotated Frame ({len(faces)} face{'s' if len(faces) != 1 else ''} detected)",
                channels="RGB",
                use_container_width=True,
            )

    with summary_col:
        for face in faces:
            face_id = face.get("face_id", f"Face {face['face_number']}")
            emotion = face["emotion"]
            confidence = face["confidence"]
            emoji = face["emoji"]
            response = face["ai_response"]
            analysis_title = face["analysis_title"]
            sorted_emotions = face["sorted_emotions"]

            with st.container(border=True):
                st.success(
                    f"{emoji} **{face_id}** — Dominant Emotion: **{emotion.capitalize()}** ({confidence * 100:.1f}%)"
                )
                st.info(f"🤖 AI Supportive Message ({face_id}): {response}")

                m1, m2 = st.columns(2)
                with m1:
                    st.metric(label=f"🎯 {face_id} Emotion", value=f"{emoji} {emotion.capitalize()}")
                with m2:
                    st.metric(label="📊 Confidence", value=f"{confidence * 100:.1f}%")

                st.markdown(f"**Expression Analysis:** {analysis_title}")
                st.markdown("##### 🔢 All 7 Emotion Confidence Scores")
                for emo_name, score in sorted_emotions:
                    emo_icon = emotion_emojis.get(emo_name, "🙂")
                    pct_val = score * 100
                    c1, c2 = st.columns([1.5, 3])
                    with c1:
                        st.write(f"{emo_icon} **{emo_name.capitalize()}** `{pct_val:.1f}%`")
                    with c2:
                        st.progress(float(min(max(score, 0.0), 1.0)))
