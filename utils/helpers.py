from __future__ import annotations

import hashlib
from datetime import datetime, timezone

EMOTION_COLORS: dict[str, str] = {
    "happy": "#22D3EE",
    "sad": "#60A5FA",
    "angry": "#F87171",
    "neutral": "#94A3B8",
    "surprise": "#FBBF24",
    "fear": "#A78BFA",
    "disgust": "#34D399",
}

# High-contrast RGB tuples for OpenCV bounding box & label rendering on RGB images.
EMOTION_RGB_COLORS: dict[str, tuple[int, int, int]] = {
    "happy": (34, 211, 238),     # Cyan
    "sad": (96, 165, 250),       # Sky Blue
    "angry": (248, 113, 113),    # Coral Red
    "neutral": (203, 213, 225),  # Slate Silver
    "surprise": (251, 191, 36),  # Amber Gold
    "fear": (167, 139, 250),     # Violet
    "disgust": (52, 211, 153),   # Emerald
}

ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = ("jpg", "jpeg", "png", "webp")
MAX_UPLOAD_IMAGE_BYTES: int = 10 * 1024 * 1024  # 10 MB


def compute_image_hash(raw_bytes: bytes) -> str:
    """Return a SHA-256 digest for captured camera bytes to avoid duplicate DB inserts on rerun."""
    return hashlib.sha256(raw_bytes).hexdigest()


def format_timestamp(dt: datetime | None) -> str:
    """Format a UTC datetime nicely for display."""
    if not isinstance(dt, datetime):
        return "N/A"
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return aware.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def validate_uploaded_image_file(
    filename: str,
    raw_bytes: bytes,
    max_bytes: int = MAX_UPLOAD_IMAGE_BYTES,
) -> tuple[bool, str]:
    """Validate uploaded image filename extension and byte size."""
    clean_name = (filename or "").strip().lower()
    if "." not in clean_name:
        return False, "Uploaded file must have a valid image extension (.jpg, .jpeg, .png, .webp)."
    ext = clean_name.rsplit(".", 1)[-1]
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return False, f"Unsupported image format '.{ext}'. Allowed formats: JPG, JPEG, PNG, WEBP."
    if not raw_bytes:
        return False, "Uploaded image file is empty."
    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        return False, f"Uploaded image exceeds the {max_mb:.0f} MB size limit."
    return True, ""
