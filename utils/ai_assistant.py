from __future__ import annotations

import logging
import os
import re
from typing import Any

import streamlit as st

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

_DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "gemini": DEFAULT_GEMINI_MODEL,
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
}

_PLACEHOLDER_KEYS = {
    "",
    "YOUR_API_KEY",
    "YOUR_GEMINI_API_KEY",
    "YOUR_OPENAI_API_KEY",
    "YOUR_GROQ_API_KEY",
}

_SYSTEM_PROMPT = """You are the EmotionAI Informational Assistant inside an AI Emotion Detection Robot web app.
Follow these strict safety, privacy, and accuracy rules at all times:
1. Never claim that facial emotion predictions establish or reveal a person's true internal feelings.
2. Always note when relevant that facial emotion recognition (FER) is a probabilistic AI estimate from visual facial cues and can be inaccurate due to lighting, angle, or subtle expressions.
3. Never diagnose depression, anxiety, or any mental health or medical condition, and never give medical or clinical treatment recommendations.
4. You may explain what emotion predictions and confidence percentages mean in simple language, discuss FER limitations, and offer general everyday wellness ideas (such as taking a short break, listening to calming music, going for a walk, deep breathing, or journaling).
5. When multiple faces are present (Face 1, Face 2, ...), discuss each face by its temporary Face ID without attempting to identify individuals.
6. Never ask for or output sensitive personal data or credentials.
Keep answers concise, supportive, accurate, and easy to read."""


def _read_secret_or_env(name: str) -> str | None:
    """Safely read a secret from st.secrets or environment variables without logging its value."""
    try:
        if name in st.secrets:
            val = str(st.secrets[name]).strip()
            if val and val not in _PLACEHOLDER_KEYS:
                return val
    except Exception:
        pass
    env_val = os.environ.get(name, "").strip()
    if env_val and env_val not in _PLACEHOLDER_KEYS:
        return env_val
    return None


def detect_ai_provider_config() -> dict[str, Any]:
    """Detect whether an authorized AI provider API key is configured."""
    preferred = (_read_secret_or_env("AI_PROVIDER") or "").lower()
    custom_model = _read_secret_or_env("AI_MODEL")

    gemini_key = _read_secret_or_env("GEMINI_API_KEY") or _read_secret_or_env("GOOGLE_API_KEY")
    openai_key = _read_secret_or_env("OPENAI_API_KEY")
    groq_key = _read_secret_or_env("GROQ_API_KEY")

    candidates = [
        ("gemini", gemini_key, custom_model or _DEFAULT_PROVIDER_MODELS["gemini"]),
        ("openai", openai_key, custom_model or _DEFAULT_PROVIDER_MODELS["openai"]),
        ("groq", groq_key, custom_model or _DEFAULT_PROVIDER_MODELS["groq"]),
    ]

    if preferred:
        candidates.sort(key=lambda item: 0 if item[0] == preferred else 1)

    for provider_name, api_key, model_name in candidates:
        if api_key:
            return {
                "configured": True,
                "provider": provider_name,
                "model": model_name,
                "api_key": api_key,
            }

    return {
        "configured": False,
        "provider": None,
        "model": None,
        "api_key": None,
    }


def sanitize_context_for_ai(
    latest_context: dict[str, Any] | None,
    recent_summary: dict[str, Any] | None = None,
    allow_recent_summary: bool = False,
) -> dict[str, Any]:
    """Strip any user identifiers and pass only anonymized emotion metrics to the AI provider."""
    payload: dict[str, Any] = {}

    if isinstance(latest_context, dict) and latest_context.get("faces"):
        faces_clean = []
        for face in latest_context["faces"]:
            scores = face.get("all_scores") or {}
            faces_clean.append(
                {
                    "face_id": str(face.get("face_id", f"Face {face.get('face_number', 1)}")),
                    "dominant_emotion": str(face.get("emotion", "neutral")),
                    "confidence_percent": round(float(face.get("confidence", 0.0)) * 100, 1),
                    "category": str(face.get("category", "")),
                    "all_scores_percent": {
                        str(k): round(float(v) * 100, 1) for k, v in scores.items()
                    },
                }
            )
        payload["latest_detection"] = {
            "total_faces": len(faces_clean),
            "faces": faces_clean,
        }

    if allow_recent_summary and isinstance(recent_summary, dict) and recent_summary.get("total_scans", 0) > 0:
        payload["recent_history_summary"] = {
            "total_sessions": int(recent_summary.get("total_scans", 0)),
            "most_frequent_emotion": recent_summary.get("most_frequent_emotion"),
            "average_confidence_percent": round(
                float(recent_summary.get("average_confidence", 0.0)) * 100, 1
            ),
        }

    return payload


def _build_context_block(safe_context: dict[str, Any]) -> str:
    """Format anonymized context cleanly for LLM prompt grounding."""
    if not safe_context:
        return "No recent facial emotion detection scan is available in this session."

    lines: list[str] = []
    latest = safe_context.get("latest_detection")
    if latest:
        lines.append(f"Latest scan detected {latest['total_faces']} face(s):")
        for f in latest["faces"]:
            scores_str = ", ".join(
                f"{k}: {v}%" for k, v in sorted(f["all_scores_percent"].items(), key=lambda x: x[1], reverse=True)
            )
            lines.append(
                f"- {f['face_id']}: dominant={f['dominant_emotion']} ({f['confidence_percent']}%), "
                f"category={f['category']}, all_scores=[{scores_str}]"
            )

    recent = safe_context.get("recent_history_summary")
    if recent:
        lines.append(
            f"Authorized aggregate history summary: {recent['total_sessions']} session(s), "
            f"most frequent predicted emotion={recent['most_frequent_emotion']}, "
            f"average confidence={recent['average_confidence_percent']}%."
        )

    return "\n".join(lines)


def build_deterministic_fallback_reply(
    user_message: str,
    safe_context: dict[str, Any],
) -> str:
    """Provide an honest, deterministic offline guide when no AI API key is configured."""
    q = (user_message or "").lower()
    latest = safe_context.get("latest_detection")

    parts: list[str] = [
        "**Offline Informational Guide** *(no external AI API key is currently configured)*",
        "",
    ]

    if latest and latest.get("faces"):
        faces = latest["faces"]
        if len(faces) == 1:
            f = faces[0]
            parts.append(
                f"- **Latest Prediction ({f['face_id']}):** `{f['dominant_emotion'].capitalize()}` "
                f"at **{f['confidence_percent']}%** confidence ({f['category']})."
            )
            top_scores = sorted(f["all_scores_percent"].items(), key=lambda x: x[1], reverse=True)[:3]
            parts.append(
                "- **Top 3 Visual Scores:** "
                + ", ".join(f"{k.capitalize()} ({v}%)" for k, v in top_scores)
            )
        else:
            parts.append(f"- **Multi-Face Summary ({len(faces)} faces detected):**")
            for f in faces:
                parts.append(
                    f"  - **{f['face_id']}:** {f['dominant_emotion'].capitalize()} "
                    f"({f['confidence_percent']}%, {f['category']})"
                )
    else:
        parts.append(
            "- **Latest Prediction:** No scan captured yet in this session. Run a scan in **Multi-Face Detection** to get context-aware insights."
        )

    if any(word in q for word in ("confidence", "score", "percent", "mean")):
        parts.append(
            "- **What Confidence Means:** Confidence reflects how strongly the neural network matched facial patterns "
            "to each of the 7 visual categories (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral). "
            "When two scores are close, expressions are blended or ambiguous."
        )

    if any(word in q for word in ("limit", "accurate", "wrong", "real", "true", "how")):
        parts.append(
            "- **Limitations:** Facial emotion recognition is an AI approximation based on visible expression cues—"
            "lighting, camera angle, glasses, or neutral resting faces can change scores, and it cannot determine true internal feelings."
        )

    parts.append(
        "- **General Wellness Ideas:** If you'd like to recharge or reflect, simple non-clinical options include "
        "taking a 5-minute screen break, listening to music you enjoy, going for a short walk, or journaling your thoughts."
    )
    parts.append(
        "\n*Note: EmotionAI provides informational expression estimates only and does not provide medical or mental health diagnoses.*"
    )
    return "\n".join(parts)


def _redact_sensitive(text: str, api_key: str | None = None) -> str:
    """Redact API keys and bearer tokens from diagnostic error strings."""
    cleaned = str(text or "")
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED_KEY]")
    cleaned = re.sub(
        r"(AIza[0-9A-Za-z_\-]+|AQ\.[0-9A-Za-z_\-\.]+|sk-[0-9A-Za-z_\-]+|gsk_[0-9A-Za-z_\-]+)",
        "[REDACTED_KEY]",
        cleaned,
    )
    cleaned = re.sub(r"(Bearer\s+)[0-9A-Za-z_\-\.]+", r"\1[REDACTED]", cleaned, flags=re.IGNORECASE)
    return cleaned


def _call_gemini(api_key: str, model: str, prompt: str, timeout_seconds: float) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            temperature=0.5,
            max_output_tokens=600,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        ),
    )

    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("AI provider returned an empty or invalid response.")
    return text.strip()


def _call_openai_compatible(
    provider: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout_seconds: float,
) -> str:
    if provider == "groq":
        from groq import Groq

        client = Groq(api_key=api_key, timeout=timeout_seconds)
    else:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, timeout=timeout_seconds)

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.5,
        max_tokens=600,
    )
    choices = getattr(resp, "choices", None)
    if not choices:
        raise ValueError("AI provider returned no completion choices.")
    content = getattr(choices[0].message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("AI provider returned an empty or invalid message.")
    return content.strip()


def generate_assistant_response(
    user_message: str,
    conversation_history: list[dict[str, str]] | None = None,
    latest_context: dict[str, Any] | None = None,
    recent_summary: dict[str, Any] | None = None,
    allow_recent_summary: bool = False,
    timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    """Generate a response from the configured AI provider or return a safe offline/error outcome."""
    cleaned_msg = (user_message or "").strip()
    if not cleaned_msg:
        return {
            "ok": False,
            "reply": "",
            "provider": None,
            "is_fallback": False,
            "error": "Please enter a question or message before sending.",
        }

    safe_context = sanitize_context_for_ai(
        latest_context=latest_context,
        recent_summary=recent_summary,
        allow_recent_summary=allow_recent_summary,
    )
    config = detect_ai_provider_config()

    if not config["configured"]:
        fallback_text = build_deterministic_fallback_reply(cleaned_msg, safe_context)
        return {
            "ok": True,
            "reply": fallback_text,
            "provider": "offline_guide",
            "is_fallback": True,
            "error": None,
        }

    context_block = _build_context_block(safe_context)
    recent_turns = (conversation_history or [])[-8:]

    provider = str(config["provider"])
    model = str(config["model"])
    api_key = str(config["api_key"])

    try:
        if provider == "gemini":
            history_lines = [
                f"{turn['role'].capitalize()}: {turn['content']}"
                for turn in recent_turns
                if turn.get("role") in {"user", "assistant"} and turn.get("content")
            ]
            full_prompt = (
                f"Context:\n{context_block}\n\n"
                + ("Conversation so far:\n" + "\n".join(history_lines) + "\n\n" if history_lines else "")
                + f"User Question: {cleaned_msg}"
            )
            reply = _call_gemini(api_key, model, full_prompt, timeout_seconds)
        else:
            messages: list[dict[str, str]] = [
                {"role": "system", "content": f"{_SYSTEM_PROMPT}\n\nContext:\n{context_block}"}
            ]
            for turn in recent_turns:
                if turn.get("role") in {"user", "assistant"} and turn.get("content"):
                    messages.append({"role": turn["role"], "content": str(turn["content"])})
            messages.append({"role": "user", "content": cleaned_msg})
            reply = _call_openai_compatible(provider, api_key, model, messages, timeout_seconds)

        return {
            "ok": True,
            "reply": reply,
            "provider": provider,
            "is_fallback": False,
            "error": None,
        }
    except TimeoutError:
        logger.warning("AI assistant request timed out for provider %s", provider)
        return {
            "ok": False,
            "reply": "",
            "provider": provider,
            "is_fallback": False,
            "error": "The AI provider timed out. Please try again in a moment.",
        }
    except Exception as exc:
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        api_status = getattr(exc, "status", None)
        raw_reason = getattr(exc, "message", None) or str(exc)
        safe_reason = _redact_sensitive(raw_reason, api_key=api_key)
        err_lower = safe_reason.lower()

        logger.warning(
            "AI assistant request failed for provider=%s model=%s type=%s http_code=%s api_status=%s reason=%s",
            provider,
            model,
            type(exc).__name__,
            status_code,
            api_status,
            safe_reason[:240],
        )

        if "timeout" in err_lower or "timed out" in err_lower:
            msg = "The AI provider request timed out. Please try again."
        elif (
            status_code == 401
            or "unauthenticated" in str(api_status or "").lower()
            or "api_key_invalid" in err_lower
            or "api key not valid" in err_lower
        ):
            msg = "AI provider authentication failed (HTTP 401). Please verify your API key in Streamlit secrets."
        elif status_code == 403 or "permission_denied" in str(api_status or "").lower():
            msg = (
                "AI provider permission denied (HTTP 403). "
                "Please ensure your API key has permission to call the Generative Language API."
            )
        elif status_code == 404 or "not_found" in str(api_status or "").lower():
            msg = (
                f"The configured AI model ('{model}') was not found or is unavailable (HTTP 404). "
                "Check AI_MODEL in Streamlit secrets or use the default model."
            )
        elif (
            status_code == 429
            or "resource_exhausted" in str(api_status or "").lower()
            or "rate limit" in err_lower
            or "quota" in err_lower
        ):
            msg = "AI provider quota or rate limit exceeded (HTTP 429). Please wait briefly and try again."
        elif (
            status_code == 400
            or "invalid_argument" in str(api_status or "").lower()
            or "failed_precondition" in str(api_status or "").lower()
        ):
            msg = "The AI provider rejected the request (HTTP 400). Please check your request parameters and API key."
        elif isinstance(status_code, int) and 500 <= status_code < 600:
            msg = f"The AI provider service is temporarily unavailable (HTTP {status_code}). Please try again shortly."
        elif "empty or invalid" in err_lower or "no completion" in err_lower:
            msg = "The AI provider returned an invalid or empty response. Please try again."
        else:
            msg = "Unable to reach the AI provider right now. Please check your connection or try again later."

        return {
            "ok": False,
            "reply": "",
            "provider": provider,
            "is_fallback": False,
            "error": msg,
        }
