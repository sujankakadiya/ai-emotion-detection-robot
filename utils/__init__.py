from utils.achievements import (
    ACHIEVEMENT_DEFINITIONS,
    compute_achievement_metrics,
    evaluate_and_unlock_achievements,
)
from utils.ai_assistant import (
    detect_ai_provider_config,
    generate_assistant_response,
    sanitize_context_for_ai,
)
from utils.emotion_detector import (
    SUPPORTED_EMOTIONS,
    EmotionDetectorError,
    analyze_expression,
    decode_image_bytes,
    detect_and_annotate_image,
    emotion_emojis,
    emotion_responses,
    get_detector,
    get_fallback_detector,
)
from utils.helpers import (
    EMOTION_COLORS,
    EMOTION_RGB_COLORS,
    compute_image_hash,
    format_timestamp,
    validate_uploaded_image_file,
)
from utils.reports import (
    build_emotion_report,
    generate_report_csv,
    generate_report_pdf,
    resolve_report_date_range,
)
from utils.voice import speak_response

__all__ = [
    "ACHIEVEMENT_DEFINITIONS",
    "EMOTION_COLORS",
    "EMOTION_RGB_COLORS",
    "EmotionDetectorError",
    "SUPPORTED_EMOTIONS",
    "analyze_expression",
    "build_emotion_report",
    "compute_achievement_metrics",
    "compute_image_hash",
    "decode_image_bytes",
    "detect_ai_provider_config",
    "detect_and_annotate_image",
    "emotion_emojis",
    "emotion_responses",
    "evaluate_and_unlock_achievements",
    "format_timestamp",
    "generate_assistant_response",
    "generate_report_csv",
    "generate_report_pdf",
    "get_detector",
    "get_fallback_detector",
    "resolve_report_date_range",
    "sanitize_context_for_ai",
    "speak_response",
    "validate_uploaded_image_file",
]
