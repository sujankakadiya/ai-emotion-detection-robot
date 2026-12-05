from __future__ import annotations

import pyttsx3


def speak_response(text: str, rate: int = 160) -> tuple[bool, str]:
    """Speak the AI response offline via pyttsx3 without crashing if audio is unavailable."""
    if not text:
        return False, "No text provided for voice output."
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", rate)
        engine.say(text)
        engine.runAndWait()
        return True, "Voice response played."
    except Exception:
        return False, "Text-to-speech audio device is unavailable in this environment."
