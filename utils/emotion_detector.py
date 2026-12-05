from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import streamlit as st

from utils.helpers import EMOTION_RGB_COLORS

if TYPE_CHECKING:
    from fer import FER


class EmotionDetectorError(Exception):
    """Raised when FER, TensorFlow, or MTCNN fails to load or run."""


SUPPORTED_EMOTIONS: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
)

emotion_emojis: dict[str, str] = {
    "happy": "😄",
    "sad": "😢",
    "angry": "😠",
    "neutral": "😐",
    "surprise": "😲",
    "fear": "😨",
    "disgust": "🤢",
}

emotion_responses: dict[str, list[str]] = {
    "happy": [
        "You look very happy today.",
        "Keep smiling and enjoy your day.",
        "Your happiness is inspiring.",
        "Stay positive and cheerful.",
    ],
    "sad": [
        "You seem a little sad.",
        "Everything will become okay.",
        "Stay strong and calm.",
        "Better days are coming.",
    ],
    "angry": [
        "You seem angry right now.",
        "Take a deep breath and relax.",
        "Stay calm and peaceful.",
        "Control your emotions carefully.",
    ],
    "neutral": [
        "You look calm and focused.",
        "Your mood seems balanced.",
        "Stay productive and positive.",
        "You seem peaceful today.",
    ],
    "surprise": [
        "Wow, you look surprised.",
        "That reaction seems unexpected.",
        "Hope it is good news.",
        "Life is full of surprises.",
    ],
    "fear": [
        "You seem worried.",
        "Relax and trust yourself.",
        "Stay brave and confident.",
        "Take deep breaths slowly.",
    ],
    "disgust": [
        "You seem uncomfortable.",
        "Take care of yourself.",
        "Stay relaxed and calm.",
        "Take a short break.",
    ],
}


def _apply_keras3_patch(det: FER) -> FER:
    """Apply Keras 3 compatibility patch ensuring 4D grayscale input tensor shape."""
    orig_classify = det._classify_emotions

    def patched_classify(faces: np.ndarray) -> Any:
        if len(faces.shape) == 3:
            faces = np.expand_dims(faces, -1)
        return orig_classify(faces)

    det._classify_emotions = patched_classify
    return det


@st.cache_resource
def get_detector() -> FER:
    """Load and cache the primary Haar-cascade FER detector with Keras 3 patch."""
    try:
        from fer import FER

        det = FER(mtcnn=False)
        return _apply_keras3_patch(det)
    except Exception as exc:
        raise EmotionDetectorError(
            "Unable to initialize the FER emotion detector. Verify TensorFlow/Keras compatibility."
        ) from exc


@st.cache_resource
def get_fallback_detector() -> FER:
    """Load and cache the MTCNN FER fallback detector with Keras 3 patch."""
    try:
        from fer import FER

        det = FER(mtcnn=True)
        return _apply_keras3_patch(det)
    except Exception as exc:
        raise EmotionDetectorError(
            "Unable to initialize the MTCNN fallback detector."
        ) from exc


def analyze_expression(emotions: dict[str, float]) -> tuple[str, list[tuple[str, float]], str]:
    """Classify the expression into Uncertain, Neutral/Calm, Mixed, or Strong Emotion."""
    sorted_emotions = sorted(emotions.items(), key=lambda x: x[1], reverse=True)
    top1_emo, top1_score = sorted_emotions[0]
    top2_score = sorted_emotions[1][1] if len(sorted_emotions) > 1 else 0.0

    top1_emoji = emotion_emojis.get(top1_emo, "🙂")

    # 1. Uncertain Expression (confidence low < 35%)
    if top1_score < 0.35:
        analysis_title = "⚠️ Uncertain Expression"
        category = "Uncertain Expression"

    # 2. Neutral / Calm (highest score is neutral with clear gap)
    elif top1_emo == "neutral" and (top1_score - top2_score) > 0.15:
        analysis_title = f"😐 Neutral / Calm Expression ({top1_score * 100:.0f}%)"
        category = "Neutral/Calm"

    # 3. Mixed Expression (top two emotion scores are close, diff <= 0.20)
    elif len(sorted_emotions) > 1 and (top1_score - top2_score) <= 0.20 and top1_score < 0.70:
        top2_emo = sorted_emotions[1][0]
        analysis_title = f"🤔 Mixed Expression — {top1_emo.capitalize()} + {top2_emo.capitalize()}"
        category = "Mixed Expression"

    # 4. Strong Emotion (high confidence)
    else:
        analysis_title = f"{top1_emoji} Strong {top1_emo.capitalize()} Expression ({top1_score * 100:.0f}%)"
        category = "Strong Emotion"

    return analysis_title, sorted_emotions, category


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray | None:
    """Decode raw image bytes into a valid 3-channel OpenCV BGR array."""
    if not raw_bytes:
        return None
    try:
        file_bytes = np.asarray(bytearray(raw_bytes), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    except Exception:
        return None
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        return None
    return image


def _draw_face_annotation(
    rgb_image: np.ndarray,
    box: tuple[int, int, int, int],
    face_id: str,
    emotion: str,
    confidence: float,
) -> None:
    """Draw a high-contrast bounding box and pill label for one face."""
    img_h, img_w = rgb_image.shape[:2]
    x, y, w, h = box
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(img_w - 1, int(x + w))
    y2 = min(img_h - 1, int(y + h))

    color = EMOTION_RGB_COLORS.get(emotion, (34, 211, 238))
    cv2.rectangle(rgb_image, (x1, y1), (x2, y2), color, 2)

    label = f"{face_id}: {emotion.capitalize()} ({confidence * 100:.0f}%)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.58
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    label_y_bottom = y1 - 6 if y1 - text_h - 12 >= 0 else min(img_h - 4, y1 + text_h + 12)
    label_y_top = max(0, label_y_bottom - text_h - baseline - 6)
    label_x_right = min(img_w - 1, x1 + text_w + 10)

    # Dark background pill for legibility on any background
    cv2.rectangle(rgb_image, (x1, label_y_top), (label_x_right, label_y_bottom), (10, 16, 34), -1)
    cv2.rectangle(rgb_image, (x1, label_y_top), (label_x_right, label_y_bottom), color, 1)
    cv2.putText(
        rgb_image,
        label,
        (x1 + 5, label_y_bottom - baseline - 2),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def detect_and_annotate_image(
    image_bgr: np.ndarray,
    use_mtcnn_fallback: bool = True,
) -> dict[str, Any]:
    """Run multi-face FER detection (with optional MTCNN fallback) and annotate every face."""
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.size == 0
        or image_bgr.ndim != 3
        or image_bgr.shape[2] < 3
    ):
        raise EmotionDetectorError("Invalid image provided for emotion detection.")

    detector = get_detector()

    try:
        raw_results = detector.detect_emotions(image_bgr)
    except Exception as exc:
        raise EmotionDetectorError(
            "Emotion detection failed while running the primary FER model."
        ) from exc

    fallback_warning: str | None = None
    used_mtcnn = False

    if not raw_results and use_mtcnn_fallback:
        try:
            raw_results = get_fallback_detector().detect_emotions(image_bgr)
            used_mtcnn = bool(raw_results)
        except Exception:
            fallback_warning = (
                "MTCNN fallback detector encountered an error; continuing with primary detection result."
            )
            raw_results = []

    # Sort valid faces left-to-right for stable Face 1, Face 2, Face 3 numbering
    valid_results: list[dict[str, Any]] = []
    for res in raw_results or []:
        if not isinstance(res, dict):
            continue
        box = res.get("box")
        emotions = res.get("emotions")
        if not box or len(box) != 4 or not isinstance(emotions, dict) or not emotions:
            continue
        _, _, w, h = box
        if int(w) <= 0 or int(h) <= 0:
            continue
        valid_results.append(res)

    valid_results.sort(key=lambda r: (int(r["box"][0]), int(r["box"][1])))

    rgb_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    faces_payload: list[dict[str, Any]] = []

    for idx, result in enumerate(valid_results, start=1):
        raw_emotions = {str(k).lower(): float(v) for k, v in result["emotions"].items()}
        # Ensure all 7 standard emotions are present for consistent dashboards & reports
        emotions = {emo: float(raw_emotions.get(emo, 0.0)) for emo in SUPPORTED_EMOTIONS}

        emotion = max(emotions, key=emotions.get)
        confidence = float(emotions[emotion])

        x, y, w, h = [int(v) for v in result["box"]]
        face_id = f"Face {idx}"

        _draw_face_annotation(
            rgb_image=rgb_image,
            box=(x, y, w, h),
            face_id=face_id,
            emotion=emotion,
            confidence=confidence,
        )

        emoji = emotion_emojis.get(emotion, "🙂")
        response = random.choice(emotion_responses.get(emotion, ["You are doing great."]))
        analysis_title, sorted_emotions, category = analyze_expression(emotions)

        faces_payload.append(
            {
                "face_id": face_id,
                "face_number": idx,
                "emotion": emotion,
                "confidence": confidence,
                "emoji": emoji,
                "ai_response": response,
                "analysis_title": analysis_title,
                "category": category,
                "all_scores": emotions,
                "sorted_emotions": sorted_emotions,
                "box": [x, y, w, h],
            }
        )

    return {
        "total_faces": len(faces_payload),
        "faces": faces_payload,
        "rgb_image": rgb_image,
        "used_mtcnn": used_mtcnn,
        "fallback_warning": fallback_warning,
    }
