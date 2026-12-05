from __future__ import annotations

import copy
import py_compile
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from bson import ObjectId
from pymongo import DESCENDING
from pymongo.errors import DuplicateKeyError

from auth.login import authenticate_user
from auth.security import (
    LoginRateLimiter,
    hash_password,
    validate_email_address,
    validate_full_name,
    validate_password_strength,
    verify_password,
)
from auth.signup import register_user
from database.connection import DatabaseConfigurationError, _read_db_config, ping_database
from database.history import (
    clear_user_history,
    count_user_history,
    delete_history_record,
    get_user_analytics,
    get_user_dashboard_stats,
    get_user_history,
    insert_detection_session,
    insert_emotion_record,
)
from database.settings import get_user_settings, upsert_user_settings
from database.users import get_user_by_email, get_user_by_id, update_user_full_name
from utils.achievements import (
    ACHIEVEMENT_DEFINITIONS,
    evaluate_and_unlock_achievements,
)
from utils.ai_assistant import (
    generate_assistant_response,
    sanitize_context_for_ai,
)
from utils.emotion_detector import (
    SUPPORTED_EMOTIONS,
    EmotionDetectorError,
    analyze_expression,
    decode_image_bytes,
    detect_and_annotate_image,
    get_detector,
)
from utils.helpers import compute_image_hash, validate_uploaded_image_file
from utils.reports import (
    build_emotion_report,
    generate_report_csv,
    generate_report_pdf,
)


# ---------------------------------------------------------------------------
# Lightweight in-memory MongoDB mock for deterministic offline verification
# ---------------------------------------------------------------------------

class _InsertResult:
    def __init__(self, inserted_id: ObjectId) -> None:
        self.inserted_id = inserted_id


class _UpdateResult:
    def __init__(self, matched_count: int, upserted_id: ObjectId | None = None) -> None:
        self.matched_count = matched_count
        self.upserted_id = upserted_id


class _DeleteResult:
    def __init__(self, deleted_count: int) -> None:
        self.deleted_count = deleted_count


class _MockCursor:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def sort(self, key: str, direction: int) -> "_MockCursor":
        reverse = direction == DESCENDING
        self._docs.sort(key=lambda d: d.get(key), reverse=reverse)
        return self

    def skip(self, n: int) -> "_MockCursor":
        self._docs = self._docs[n:]
        return self

    def limit(self, n: int) -> "_MockCursor":
        self._docs = self._docs[:n]
        return self

    def __iter__(self):
        return iter(self._docs)


def _extract_values(doc: dict[str, Any], dotted_key: str) -> list[Any]:
    parts = dotted_key.split(".")
    current: list[Any] = [doc]
    for part in parts:
        nxt: list[Any] = []
        for item in current:
            if isinstance(item, dict) and part in item:
                val = item[part]
                if isinstance(val, list):
                    nxt.extend(val)
                else:
                    nxt.append(val)
        current = nxt
    return current


def _matches(doc: dict[str, Any], filt: dict[str, Any]) -> bool:
    for key, expected in filt.items():
        if key == "$or":
            if not any(_matches(doc, sub_filt) for sub_filt in expected):
                return False
            continue
        if "." in key:
            vals = _extract_values(doc, key)
            if expected not in vals:
                return False
            continue
        val = doc.get(key)
        if isinstance(expected, dict):
            if "$gte" in expected and (val is None or val < expected["$gte"]):
                return False
            if "$lte" in expected and (val is None or val > expected["$lte"]):
                return False
        else:
            if val != expected:
                return False
    return True


class _MockCollection:
    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []
        self.unique_key_tuples: list[tuple[str, ...]] = []

    def create_index(self, keys, unique: bool = False, name: str | None = None) -> None:
        if unique:
            self.unique_key_tuples.append(tuple(k[0] for k in keys))

    def insert_one(self, doc: dict[str, Any]) -> _InsertResult:
        item = copy.deepcopy(doc)
        if "_id" not in item:
            item["_id"] = ObjectId()
        for key_tuple in self.unique_key_tuples:
            if any(
                all(existing.get(k) == item.get(k) for k in key_tuple)
                for existing in self.docs
            ):
                raise DuplicateKeyError(f"Duplicate key error on {key_tuple}")
        self.docs.append(item)
        return _InsertResult(item["_id"])

    def find_one(self, filt: dict[str, Any]) -> dict[str, Any] | None:
        for doc in self.docs:
            if _matches(doc, filt):
                return copy.deepcopy(doc)
        return None

    def find(self, filt: dict[str, Any]) -> _MockCursor:
        matched = [copy.deepcopy(doc) for doc in self.docs if _matches(doc, filt)]
        return _MockCursor(matched)

    def count_documents(self, filt: dict[str, Any]) -> int:
        return sum(1 for doc in self.docs if _matches(doc, filt))

    def update_one(self, filt: dict[str, Any], update: dict[str, Any], upsert: bool = False) -> _UpdateResult:
        for doc in self.docs:
            if _matches(doc, filt):
                if "$set" in update:
                    doc.update(copy.deepcopy(update["$set"]))
                return _UpdateResult(1, None)
        if upsert:
            new_doc = copy.deepcopy(filt)
            if "$setOnInsert" in update:
                new_doc.update(copy.deepcopy(update["$setOnInsert"]))
            if "$set" in update:
                new_doc.update(copy.deepcopy(update["$set"]))
            res = self.insert_one(new_doc)
            return _UpdateResult(0, res.inserted_id)
        return _UpdateResult(0, None)

    def delete_one(self, filt: dict[str, Any]) -> _DeleteResult:
        for idx, doc in enumerate(self.docs):
            if _matches(doc, filt):
                self.docs.pop(idx)
                return _DeleteResult(1)
        return _DeleteResult(0)

    def delete_many(self, filt: dict[str, Any]) -> _DeleteResult:
        before = len(self.docs)
        self.docs = [doc for doc in self.docs if not _matches(doc, filt)]
        return _DeleteResult(before - len(self.docs))


class _MockAdmin:
    def command(self, name: str) -> dict[str, Any]:
        if name == "ping":
            return {"ok": 1}
        return {"ok": 0}


class _MockClient:
    def __init__(self) -> None:
        self.admin = _MockAdmin()


class _MockDatabase:
    def __init__(self, name: str = "emotion_robot") -> None:
        self.name = name
        self.client = _MockClient()
        self._cols: dict[str, _MockCollection] = {
            "users": _MockCollection(),
            "emotion_history": _MockCollection(),
            "user_achievements": _MockCollection(),
            "user_settings": _MockCollection(),
        }
        self._cols["users"].unique_key_tuples.append(("email",))
        self._cols["user_achievements"].unique_key_tuples.append(("user_id", "achievement_id"))
        self._cols["user_settings"].unique_key_tuples.append(("user_id",))

    def __getitem__(self, item: str) -> _MockCollection:
        if item not in self._cols:
            self._cols[item] = _MockCollection()
        return self._cols[item]


@pytest.fixture
def mock_db() -> _MockDatabase:
    return _MockDatabase()


# ---------------------------------------------------------------------------
# 1 & 2. Python syntax and module imports
# ---------------------------------------------------------------------------

def test_all_python_files_compile_cleanly() -> None:
    root = Path(__file__).resolve().parent.parent
    py_files = [
        p
        for p in root.rglob("*.py")
        if ".venv" not in p.parts and "backups" not in p.parts
    ]
    assert py_files
    for py_file in py_files:
        py_compile.compile(str(py_file), doraise=True)


# ---------------------------------------------------------------------------
# 3 & 4. MongoDB configuration error handling & ping
# ---------------------------------------------------------------------------

def test_missing_mongodb_config_raises_clear_error(monkeypatch) -> None:
    monkeypatch.delenv("MONGODB_URI", raising=False)
    # Force st.secrets lookup failure by mocking st.secrets on connection module
    import database.connection as conn_mod

    monkeypatch.setattr(conn_mod, "st", type("DummySt", (), {"secrets": {}})())
    with pytest.raises(DatabaseConfigurationError):
        _read_db_config()


def test_database_ping_with_mock_db(mock_db) -> None:
    ok, msg = ping_database(mock_db)
    assert ok is True
    assert "emotion_robot" in msg


# ---------------------------------------------------------------------------
# 5, 6, 7, 8, 9. Registration, Argon2 hashing, login, rate limiting
# ---------------------------------------------------------------------------

def test_password_hashing_and_verification() -> None:
    pw = "StrongPass123"
    hashed = hash_password(pw)
    assert hashed != pw
    assert hashed.startswith("$argon2")
    assert verify_password(hashed, pw) is True
    assert verify_password(hashed, "WrongPass123") is False


def test_validation_helpers() -> None:
    assert validate_full_name("A")[0] is False
    assert validate_full_name("Sujan Kakadiya")[0] is True
    assert validate_email_address("not-an-email")[0] is False
    assert validate_email_address("USER@Example.COM") == (True, "user@example.com")
    assert validate_password_strength("short1")[0] is False
    assert validate_password_strength("onlyletters")[0] is False
    assert validate_password_strength("12345678")[0] is False
    assert validate_password_strength("ValidPass99")[0] is True


def test_signup_duplicate_prevention_and_login(mock_db) -> None:
    ok, msg, user = register_user(
        mock_db,
        full_name="Alice Tester",
        email="Alice@Example.com",
        password="Password123",
        confirm_password="Password123",
    )
    assert ok is True
    assert user is not None
    assert user["email"] == "alice@example.com"
    assert user["password_hash"] != "Password123"

    # Duplicate email prevented
    dup_ok, dup_msg, dup_user = register_user(
        mock_db,
        full_name="Alice Duplicate",
        email="alice@example.com",
        password="Password123",
        confirm_password="Password123",
    )
    assert dup_ok is False
    assert dup_user is None
    assert "already exists" in dup_msg.lower()

    # Successful login
    login_ok, _, logged_user = authenticate_user(mock_db, "alice@example.com", "Password123")
    assert login_ok is True
    assert logged_user is not None

    # Uniform invalid login message regardless of email existence
    bad_pw_ok, bad_pw_msg, _ = authenticate_user(mock_db, "alice@example.com", "WrongPass99")
    bad_email_ok, bad_email_msg, _ = authenticate_user(mock_db, "nobody@example.com", "WrongPass99")
    assert bad_pw_ok is False
    assert bad_email_ok is False
    assert bad_pw_msg == bad_email_msg == "Invalid email or password."


def test_signup_password_validation_and_exact_comparison(mock_db) -> None:
    # Empty required fields produce clear validation errors
    ok, msg, _ = register_user(mock_db, "", "bob@example.com", "Password123", "Password123")
    assert ok is False and msg == "Full name is required."

    ok, msg, _ = register_user(mock_db, "Bob Tester", "", "Password123", "Password123")
    assert ok is False and msg == "Email address is required."

    ok, msg, _ = register_user(mock_db, "Bob Tester", "bob@example.com", "", "Password123")
    assert ok is False and msg == "Password is required."

    ok, msg, _ = register_user(mock_db, "Bob Tester", "bob@example.com", "Password123", "")
    assert ok is False and msg == "Confirm password is required."

    # Password policy failure
    ok, msg, _ = register_user(mock_db, "Bob Tester", "bob@example.com", "short1", "short1")
    assert ok is False and "at least 8 characters" in msg

    # Exact string comparison: trailing space must NOT be silently stripped
    ok, msg, _ = register_user(mock_db, "Bob Tester", "bob@example.com", "Password123", "Password123 ")
    assert ok is False and msg == "Password and confirmation password do not match."

    # Matching passwords with intentional leading/trailing spaces succeed without strip()
    ok, msg, user = register_user(
        mock_db,
        full_name="Bob Tester",
        email="bob@example.com",
        password=" Pass1234 ",
        confirm_password=" Pass1234 ",
    )
    assert ok is True
    assert user is not None
    assert verify_password(user["password_hash"], " Pass1234 ") is True
    assert verify_password(user["password_hash"], "Pass1234") is False


def test_login_rate_limiter_blocks_after_repeated_failures() -> None:
    limiter = LoginRateLimiter(max_attempts=3, window_seconds=60, lockout_seconds=30)
    email = "target@example.com"
    assert limiter.is_blocked(email) == (False, 0)
    assert limiter.record_failure(email)[0] is False
    assert limiter.record_failure(email)[0] is False
    blocked, wait_secs = limiter.record_failure(email)
    assert blocked is True
    assert wait_secs > 0
    assert limiter.is_blocked(email)[0] is True
    limiter.reset(email)
    assert limiter.is_blocked(email) == (False, 0)


# ---------------------------------------------------------------------------
# 10, 11, 12, 13. History CRUD & strict user isolation
# ---------------------------------------------------------------------------

def test_history_crud_and_user_isolation(mock_db) -> None:
    _, _, user_a = register_user(mock_db, "User A", "a@example.com", "PassWord12", "PassWord12")
    _, _, user_b = register_user(mock_db, "User B", "b@example.com", "PassWord12", "PassWord12")
    assert user_a is not None and user_b is not None

    uid_a = str(user_a["_id"])
    uid_b = str(user_b["_id"])

    now = datetime.now(timezone.utc)
    rec_a1 = insert_emotion_record(
        mock_db,
        uid_a,
        "happy",
        0.92,
        {"happy": 0.92, "neutral": 0.08},
        "Strong Emotion",
        "You look very happy today.",
        face_number=1,
        created_at=now - timedelta(days=1),
    )
    rec_a2 = insert_emotion_record(
        mock_db,
        uid_a,
        "sad",
        0.74,
        {"sad": 0.74, "neutral": 0.26},
        "Strong Emotion",
        "Better days are coming.",
        face_number=1,
        created_at=now,
    )
    rec_b1 = insert_emotion_record(
        mock_db,
        uid_b,
        "angry",
        0.81,
        {"angry": 0.81, "neutral": 0.19},
        "Strong Emotion",
        "Take a deep breath.",
        face_number=1,
        created_at=now,
    )

    # User A sees only A's records, newest first
    hist_a = get_user_history(mock_db, uid_a)
    assert len(hist_a) == 2
    assert hist_a[0]["emotion"] == "sad"
    assert hist_a[1]["emotion"] == "happy"

    # Emotion filter
    hist_a_happy = get_user_history(mock_db, uid_a, emotion_filter="happy")
    assert len(hist_a_happy) == 1
    assert str(hist_a_happy[0]["_id"]) == rec_a1

    # User B CANNOT delete User A's record
    assert delete_history_record(mock_db, uid_b, rec_a1) is False
    assert len(get_user_history(mock_db, uid_a)) == 2

    # User A CAN delete own record
    assert delete_history_record(mock_db, uid_a, rec_a2) is True
    assert len(get_user_history(mock_db, uid_a)) == 1

    # Clearing User A history does NOT touch User B
    deleted_a = clear_user_history(mock_db, uid_a)
    assert deleted_a == 1
    assert len(get_user_history(mock_db, uid_a)) == 0
    hist_b = get_user_history(mock_db, uid_b)
    assert len(hist_b) == 1
    assert str(hist_b[0]["_id"]) == rec_b1


def test_profile_update_and_user_settings(mock_db) -> None:
    _, _, user = register_user(mock_db, "Old Name", "prof@example.com", "PassWord12", "PassWord12")
    assert user is not None
    uid = str(user["_id"])

    assert update_user_full_name(mock_db, uid, "New Name") is True
    updated = get_user_by_id(mock_db, uid)
    assert updated is not None and updated["full_name"] == "New Name"

    defaults = get_user_settings(mock_db, uid)
    assert defaults == {
        "voice_enabled": True,
        "mtcnn_fallback_enabled": True,
        "share_recent_summary_with_ai": True,
        "default_report_period": "Weekly",
    }

    saved = upsert_user_settings(
        mock_db,
        uid,
        voice_enabled=False,
        mtcnn_fallback_enabled=True,
        share_recent_summary_with_ai=False,
        default_report_period="Monthly",
    )
    assert saved == {
        "voice_enabled": False,
        "mtcnn_fallback_enabled": True,
        "share_recent_summary_with_ai": False,
        "default_report_period": "Monthly",
    }
    assert get_user_settings(mock_db, uid) == saved


# ---------------------------------------------------------------------------
# 14 & 15. Dashboard & Analytics calculations
# ---------------------------------------------------------------------------

def test_dashboard_and_analytics_calculations(mock_db) -> None:
    _, _, user = register_user(mock_db, "Analyst", "analyst@example.com", "PassWord12", "PassWord12")
    assert user is not None
    uid = str(user["_id"])

    empty_dash = get_user_dashboard_stats(mock_db, uid)
    assert empty_dash["total_scans"] == 0
    assert empty_dash["most_frequent_emotion"] is None

    empty_analytics = get_user_analytics(mock_db, uid)
    assert empty_analytics["total_detections"] == 0

    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    insert_emotion_record(mock_db, uid, "happy", 0.90, {"happy": 0.9, "neutral": 0.1}, "Strong Emotion", "Smile!", 1, t0)
    insert_emotion_record(mock_db, uid, "happy", 0.80, {"happy": 0.8, "neutral": 0.2}, "Strong Emotion", "Great!", 1, t0)
    insert_emotion_record(mock_db, uid, "sad", 0.60, {"sad": 0.6, "neutral": 0.4}, "Strong Emotion", "Calm.", 1, t0 + timedelta(days=1))

    dash = get_user_dashboard_stats(mock_db, uid)
    assert dash["total_scans"] == 3
    assert dash["happy_count"] == 2
    assert dash["sad_count"] == 1
    assert dash["most_frequent_emotion"] == "happy"
    assert pytest.approx(dash["average_confidence"], rel=1e-4) == (0.9 + 0.8 + 0.6) / 3

    analytics = get_user_analytics(mock_db, uid)
    assert analytics["total_detections"] == 3
    assert analytics["emotion_counts"] == {"happy": 2, "sad": 1}
    assert analytics["most_detected_emotion"] == "happy"
    assert pytest.approx(analytics["avg_confidence_by_emotion"]["happy"], rel=1e-4) == 85.0
    assert pytest.approx(analytics["avg_confidence_by_emotion"]["sad"], rel=1e-4) == 60.0
    assert len(analytics["daily_activity"]) == 2


# ---------------------------------------------------------------------------
# 16. FER detector initialization, Keras 3 patch & expression logic
# ---------------------------------------------------------------------------

def test_analyze_expression_categories() -> None:
    title, _, cat = analyze_expression({"happy": 0.25, "neutral": 0.20, "sad": 0.15})
    assert cat == "Uncertain Expression"
    assert "Uncertain" in title

    _, _, cat = analyze_expression({"neutral": 0.70, "happy": 0.20, "sad": 0.10})
    assert cat == "Neutral/Calm"

    _, _, cat = analyze_expression({"happy": 0.45, "surprise": 0.35, "neutral": 0.20})
    assert cat == "Mixed Expression"

    _, _, cat = analyze_expression({"happy": 0.88, "neutral": 0.08, "sad": 0.04})
    assert cat == "Strong Emotion"


def test_fer_detector_initialization_and_inference() -> None:
    detector = get_detector()
    assert detector is not None
    # Verify image hashing utility works deterministically
    assert compute_image_hash(b"abc") == compute_image_hash(b"abc")

    # Run end-to-end detection on a blank BGR image (no face expected, tests TensorFlow/FER pipeline)
    dummy_bgr = np.zeros((240, 240, 3), dtype=np.uint8)
    out = detect_and_annotate_image(dummy_bgr, use_mtcnn_fallback=False)
    assert out["faces"] == []
    assert out["rgb_image"].shape == (240, 240, 3)


# ---------------------------------------------------------------------------
# 17. Streamlit AppTest UI & authentication gate verification
# ---------------------------------------------------------------------------

def test_streamlit_apptest_auth_gate_and_signup_switch(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    def _raise_config_err():
        raise DatabaseConfigurationError("MongoDB connection is not configured in test.")

    monkeypatch.setattr("database.connection.get_database", _raise_config_err)

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception
    # Without secrets configured, app displays friendly config error and Login view
    assert any("MongoDB connection is not configured" in err.value for err in at.error)
    assert any(btn.label == "Create an Account" for btn in at.button)

    # Switch to Signup view and verify protected pages are not mounted
    goto_signup = next(btn for btn in at.button if btn.key == "goto_signup_btn")
    goto_signup.click().run()
    assert not at.exception
    assert any(btn.label == "Back to Sign In" for btn in at.button)
    assert not any(btn.key == "nav_Dashboard" for btn in at.button)


def test_streamlit_apptest_signup_form_mismatch_and_success(monkeypatch, mock_db) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("database.connection.get_database", lambda: mock_db)

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    # Navigate to Signup
    at.button(key="goto_signup_btn").click().run()
    assert not at.exception

    # 1. Submit mismatched passwords
    at.text_input(key="signup_full_name").input("Jane Doe")
    at.text_input(key="signup_email").input("jane@example.com")
    at.text_input(key="signup_password").input("SecurePass123")
    at.text_input(key="signup_confirm_password").input("DifferentPass123")
    at.button(key="signup_submit_btn").click().run()
    assert not at.exception
    assert any("Password and confirmation password do not match." in err.value for err in at.error)
    assert at.session_state["authenticated"] is False

    # 2. Fix confirmation password to match exactly and resubmit
    at.text_input(key="signup_confirm_password").input("SecurePass123")
    at.button(key="signup_submit_btn").click().run()
    assert not at.exception
    assert at.session_state["authenticated"] is True
    assert at.session_state["user_email"] == "jane@example.com"

    created = get_user_by_email(mock_db, "jane@example.com")
    assert created is not None
    assert verify_password(created["password_hash"], "SecurePass123") is True


# ---------------------------------------------------------------------------
# 18. Multi-Face Detection & Session History Tests
# ---------------------------------------------------------------------------

def test_multiface_zero_one_multiple_invalid_and_persistence(monkeypatch, mock_db) -> None:
    import utils.emotion_detector as ed

    # Invalid image handling
    assert decode_image_bytes(b"") is None
    assert decode_image_bytes(b"not-a-valid-image") is None
    with pytest.raises(EmotionDetectorError):
        detect_and_annotate_image(np.array([]))

    assert validate_uploaded_image_file("photo.exe", b"123")[0] is False
    assert validate_uploaded_image_file("photo.png", b"")[0] is False
    assert validate_uploaded_image_file("photo.jpg", b"x" * (11 * 1024 * 1024))[0] is False
    assert validate_uploaded_image_file("photo.jpg", b"validbytes")[0] is True

    class _FakeDetector:
        def __init__(self, results):
            self._results = results

        def detect_emotions(self, img):
            return self._results

    img = np.zeros((300, 500, 3), dtype=np.uint8)

    # Zero faces
    monkeypatch.setattr(ed, "get_detector", lambda: _FakeDetector([]))
    zero_res = detect_and_annotate_image(img, use_mtcnn_fallback=False)
    assert zero_res["total_faces"] == 0
    assert zero_res["faces"] == []

    # One face
    monkeypatch.setattr(
        ed,
        "get_detector",
        lambda: _FakeDetector(
            [
                {
                    "box": [20, 30, 80, 80],
                    "emotions": {
                        "angry": 0.01,
                        "disgust": 0.01,
                        "fear": 0.02,
                        "happy": 0.88,
                        "sad": 0.02,
                        "surprise": 0.03,
                        "neutral": 0.03,
                    },
                }
            ]
        ),
    )
    one_res = detect_and_annotate_image(img, use_mtcnn_fallback=False)
    assert one_res["total_faces"] == 1
    assert one_res["faces"][0]["face_id"] == "Face 1"
    assert one_res["faces"][0]["emotion"] == "happy"

    # Multiple faces (sorted left-to-right into Face 1, Face 2, Face 3)
    monkeypatch.setattr(
        ed,
        "get_detector",
        lambda: _FakeDetector(
            [
                {
                    "box": [250, 40, 70, 70],
                    "emotions": {"sad": 0.75, "neutral": 0.25},
                },
                {
                    "box": [30, 40, 70, 70],
                    "emotions": {"happy": 0.90, "neutral": 0.10},
                },
                {
                    "box": [140, 40, 70, 70],
                    "emotions": {"surprise": 0.65, "happy": 0.20, "neutral": 0.15},
                },
            ]
        ),
    )
    multi_res = detect_and_annotate_image(img, use_mtcnn_fallback=False)
    assert multi_res["total_faces"] == 3
    assert [f["face_id"] for f in multi_res["faces"]] == ["Face 1", "Face 2", "Face 3"]
    assert [f["emotion"] for f in multi_res["faces"]] == ["happy", "surprise", "sad"]
    for face in multi_res["faces"]:
        assert set(face["all_scores"].keys()) == set(SUPPORTED_EMOTIONS)

    # Persist one multi-face session without saving original images
    _, _, user = register_user(mock_db, "Multi User", "multi@example.com", "PassWord12", "PassWord12")
    assert user is not None
    uid = str(user["_id"])

    saved = insert_detection_session(mock_db, uid, faces=multi_res["faces"], detection_type="upload")
    assert saved["total_faces"] == 3
    assert len(saved["faces"]) == 3
    assert "image" not in saved and "rgb_image" not in saved
    assert count_user_history(mock_db, uid) == 1

    # Filter by secondary face emotion still matches session
    sad_sessions = get_user_history(mock_db, uid, emotion_filter="sad")
    assert len(sad_sessions) == 1
    assert sad_sessions[0]["total_faces"] == 3


def test_numpy_array_boxes_and_malformed_detection_inputs(monkeypatch) -> None:
    import utils.emotion_detector as ed

    class _MixedBoxDetector:
        def detect_emotions(self, img):
            return [
                # Valid NumPy array box (as returned by OpenCV Haar cascade in FER(mtcnn=False))
                {
                    "box": np.array([180, 40, 75, 75], dtype=np.int32),
                    "emotions": {"sad": 0.72, "neutral": 0.28},
                },
                # Valid Python list box
                {
                    "box": [25, 30, 80, 80],
                    "emotions": {"happy": 0.91, "neutral": 0.09},
                },
                # None and empty bounding boxes (must be skipped safely without ValueError)
                {"box": None, "emotions": {"happy": 0.8}},
                {"box": np.array([], dtype=np.int32), "emotions": {"happy": 0.8}},
                {"box": [], "emotions": {"happy": 0.8}},
                {"box": [10, 10, 50], "emotions": {"happy": 0.8}},
                {"box": [10, 10, 0, 50], "emotions": {"happy": 0.8}},
                {"box": [10, 10, float("nan"), 50], "emotions": {"happy": 0.8}},
                # Invalid emotion payloads (must be skipped safely)
                {"box": np.array([60, 60, 40, 40]), "emotions": None},
                {"box": np.array([60, 60, 40, 40]), "emotions": {}},
                {"box": np.array([60, 60, 40, 40]), "emotions": "happy"},
                {"box": np.array([60, 60, 40, 40]), "emotions": {"happy": "bad"}},
            ]

    monkeypatch.setattr(ed, "get_detector", lambda: _MixedBoxDetector())
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    res = detect_and_annotate_image(img, use_mtcnn_fallback=False)

    assert res["total_faces"] == 2
    assert [f["face_id"] for f in res["faces"]] == ["Face 1", "Face 2"]
    assert [f["emotion"] for f in res["faces"]] == ["happy", "sad"]
    assert res["faces"][0]["box"] == [25, 30, 80, 80]
    assert res["faces"][1]["box"] == [180, 40, 75, 75]
    for face in res["faces"]:
        assert set(face["all_scores"].keys()) == set(SUPPORTED_EMOTIONS)


# ---------------------------------------------------------------------------
# 19. AI Emotion Assistant Tests
# ---------------------------------------------------------------------------

def test_ai_assistant_provider_fallback_errors_and_privacy(monkeypatch) -> None:
    import utils.ai_assistant as ai_mod

    # 1. Empty user message
    empty_res = generate_assistant_response("   ")
    assert empty_res["ok"] is False
    assert "enter a question" in empty_res["error"].lower()

    # 2. Missing API key -> deterministic informational offline guide
    monkeypatch.setattr(
        ai_mod,
        "detect_ai_provider_config",
        lambda: {"configured": False, "provider": None, "model": None, "api_key": None},
    )
    ctx = {
        "user_id": "secret_user_id_123",
        "faces": [
            {
                "face_id": "Face 1",
                "face_number": 1,
                "emotion": "happy",
                "confidence": 0.91,
                "category": "Strong Emotion",
                "all_scores": {"happy": 0.91, "neutral": 0.09},
            }
        ],
    }
    safe_ctx = sanitize_context_for_ai(ctx, allow_recent_summary=False)
    assert "user_id" not in str(safe_ctx)

    offline = generate_assistant_response("What does my confidence score mean?", latest_context=ctx)
    assert offline["ok"] is True
    assert offline["is_fallback"] is True
    assert "Offline Informational Guide" in offline["reply"]
    assert "91.0%" in offline["reply"]

    # 3. Mocked successful AI provider response
    monkeypatch.setattr(
        ai_mod,
        "detect_ai_provider_config",
        lambda: {"configured": True, "provider": "gemini", "model": "gemini-3.5-flash-lite", "api_key": "fake-key"},
    )
    monkeypatch.setattr(
        ai_mod,
        "_call_gemini",
        lambda api_key, model, prompt, timeout: "Your Face 1 prediction shows Happy (91%). Remember FER estimates visual cues only.",
    )
    ok_res = generate_assistant_response("Explain my scan", latest_context=ctx)
    assert ok_res["ok"] is True
    assert ok_res["is_fallback"] is False
    assert ok_res["provider"] == "gemini"
    assert "Happy" in ok_res["reply"]

    # 3b. Single-source Gemini model config & 400/401/403/404/429 error classification + log redaction
    from google.genai import errors as genai_errors

    assert ai_mod.DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert ai_mod._redact_sensitive("key AIzaSyDummySecret12345 failed", "AQ.FakeSecret99") == "key [REDACTED_KEY] failed"
    assert ai_mod._redact_sensitive("secret AQ.FakeSecret99 leaked", "AQ.FakeSecret99") == "secret [REDACTED_KEY] leaked"

    for code, status_name in [
        (400, "INVALID_ARGUMENT"),
        (401, "UNAUTHENTICATED"),
        (403, "PERMISSION_DENIED"),
        (404, "NOT_FOUND"),
        (429, "RESOURCE_EXHAUSTED"),
    ]:
        def _raise_err(c=code, s=status_name):
            def _inner(*args, **kwargs):
                raise genai_errors.ClientError(c, {"error": {"status": s, "message": f"Err {c}"}})
            return _inner

        monkeypatch.setattr(ai_mod, "_call_gemini", _raise_err())
        err_res = generate_assistant_response("Explain my scan", latest_context=ctx)
        assert err_res["ok"] is False
        assert f"HTTP {code}" in err_res["error"]

    # 4. Invalid/empty AI response handling
    def _raise_invalid(*args, **kwargs):
        raise ValueError("AI provider returned an empty or invalid response.")

    monkeypatch.setattr(ai_mod, "_call_gemini", _raise_invalid)
    inv_res = generate_assistant_response("Explain my scan", latest_context=ctx)
    assert inv_res["ok"] is False
    assert "invalid or empty" in inv_res["error"].lower()

    # 5. Timeout handling
    def _raise_timeout(*args, **kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr(ai_mod, "_call_gemini", _raise_timeout)
    to_res = generate_assistant_response("Explain my scan", latest_context=ctx)
    assert to_res["ok"] is False
    assert "timed out" in to_res["error"].lower()


def test_ai_assistant_conversation_isolation() -> None:
    from auth.session import clear_session, init_session_state
    import streamlit as st
    from pages.ai_assistant import _get_user_chat_history

    init_session_state()
    chat_a = _get_user_chat_history("user_a_id")
    chat_a.append({"role": "user", "content": "Private question A"})
    chat_b = _get_user_chat_history("user_b_id")
    assert chat_b == []
    clear_session()
    assert st.session_state["assistant_chats"] == {}


# ---------------------------------------------------------------------------
# 20. Daily / Weekly / Monthly Emotion Reports & Export Tests
# ---------------------------------------------------------------------------

def test_reports_periods_accuracy_isolation_and_exports(mock_db) -> None:
    _, _, user_a = register_user(mock_db, "Reporter A", "repa@example.com", "PassWord12", "PassWord12")
    _, _, user_b = register_user(mock_db, "Reporter B", "repb@example.com", "PassWord12", "PassWord12")
    assert user_a is not None and user_b is not None
    uid_a = str(user_a["_id"])
    uid_b = str(user_b["_id"])

    ref_now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)

    # Empty history
    empty_rep = build_emotion_report(mock_db, uid_a, period="Weekly", reference_now=ref_now)
    assert empty_rep["total_sessions"] == 0
    assert empty_rep["total_faces"] == 0
    assert empty_rep["most_frequent_emotion"] is None

    # Today: 1 multi-face session (3 faces) -> 1 session, 3 faces (NO double counting!)
    insert_detection_session(
        mock_db,
        uid_a,
        faces=[
            {"face_number": 1, "emotion": "happy", "confidence": 0.90, "all_scores": {"happy": 0.9}},
            {"face_number": 2, "emotion": "sad", "confidence": 0.60, "all_scores": {"sad": 0.6}},
            {"face_number": 3, "emotion": "happy", "confidence": None, "all_scores": {}},  # missing confidence handled safely
        ],
        detected_at=ref_now - timedelta(hours=1),
    )
    # 4 days ago (within Weekly and Monthly, outside Daily)
    insert_detection_session(
        mock_db,
        uid_a,
        faces=[{"face_number": 1, "emotion": "neutral", "confidence": 0.80, "all_scores": {"neutral": 0.8}}],
        detected_at=ref_now - timedelta(days=4),
    )
    # 15 days ago (within Monthly, outside Weekly)
    insert_detection_session(
        mock_db,
        uid_a,
        faces=[{"face_number": 1, "emotion": "angry", "confidence": 0.70, "all_scores": {"angry": 0.7}}],
        detected_at=ref_now - timedelta(days=15),
    )
    # User B record (must NEVER appear in User A's report)
    insert_detection_session(
        mock_db,
        uid_b,
        faces=[{"face_number": 1, "emotion": "fear", "confidence": 0.95, "all_scores": {"fear": 0.95}}],
        detected_at=ref_now,
    )

    daily_rep = build_emotion_report(mock_db, uid_a, period="Daily", reference_now=ref_now)
    assert daily_rep["total_sessions"] == 1
    assert daily_rep["total_faces"] == 3
    assert daily_rep["most_frequent_emotion"] == "happy"
    # Average of valid confidences (0.90, 0.60) = 75.0%
    assert pytest.approx(daily_rep["average_confidence_percent"], rel=1e-3) == 75.0

    weekly_rep = build_emotion_report(mock_db, uid_a, period="Weekly", reference_now=ref_now)
    assert weekly_rep["total_sessions"] == 2
    assert weekly_rep["total_faces"] == 4
    assert weekly_rep["daily_count"] == 1
    assert weekly_rep["weekly_count"] == 2
    assert weekly_rep["monthly_count"] == 3

    monthly_rep = build_emotion_report(mock_db, uid_a, period="Monthly", reference_now=ref_now)
    assert monthly_rep["total_sessions"] == 3
    assert monthly_rep["total_faces"] == 5
    assert "fear" not in monthly_rep["emotion_counts"]

    custom_rep = build_emotion_report(
        mock_db,
        uid_a,
        period="Custom Date Range",
        start_date=ref_now.date() - timedelta(days=5),
        end_date=ref_now.date() - timedelta(days=3),
        reference_now=ref_now,
    )
    assert custom_rep["total_sessions"] == 1
    assert custom_rep["most_frequent_emotion"] == "neutral"

    # CSV export
    csv_bytes = generate_report_csv(monthly_rep)
    csv_text = csv_bytes.decode("utf-8")
    assert "EmotionAI Summary Report" in csv_text
    assert monthly_rep["date_range_label"] in csv_text
    assert "Fear,0,0.0,0.0" in csv_text
    assert "95.0" not in csv_text

    # PDF export
    pdf_bytes = generate_report_pdf(monthly_rep)
    assert pdf_bytes.startswith(b"%PDF")
    import fitz
    pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pdf_text = "\n".join(page.get_text() for page in pdf_doc)
    pdf_doc.close()
    assert "EmotionAI - Emotion Summary Report" in pdf_text
    assert monthly_rep["date_range_label"] in pdf_text


# ---------------------------------------------------------------------------
# 21. Achievements & Badges Tests
# ---------------------------------------------------------------------------

def test_achievements_unlock_progress_no_duplicates_and_isolation(mock_db) -> None:
    _, _, user_a = register_user(mock_db, "Gamer A", "gamera@example.com", "PassWord12", "PassWord12")
    _, _, user_b = register_user(mock_db, "Gamer B", "gamerb@example.com", "PassWord12", "PassWord12")
    assert user_a is not None and user_b is not None
    uid_a = str(user_a["_id"])
    uid_b = str(user_b["_id"])

    # Initially 0 unlocked
    init_ov = evaluate_and_unlock_achievements(mock_db, uid_a)
    assert init_ov["unlocked_count"] == 0
    assert init_ov["total_available"] == len(ACHIEVEMENT_DEFINITIONS) == 8

    base_dt = datetime(2026, 11, 1, 10, 0, tzinfo=timezone.utc)

    # Session 1: Multi-face (3 faces) with happy -> unlocks first_detection, happy_discovery, multi_face_explorer
    insert_detection_session(
        mock_db,
        uid_a,
        faces=[
            {"face_number": 1, "emotion": "happy", "confidence": 0.9, "all_scores": {}},
            {"face_number": 2, "emotion": "sad", "confidence": 0.7, "all_scores": {}},
            {"face_number": 3, "emotion": "angry", "confidence": 0.8, "all_scores": {}},
        ],
        detected_at=base_dt,
    )
    ov1 = evaluate_and_unlock_achievements(mock_db, uid_a)
    unlocked_ids_1 = {b["id"] for b in ov1["unlocked_badges"]}
    assert {"first_detection", "happy_discovery", "multi_face_explorer"}.issubset(unlocked_ids_1)

    # Re-evaluating must NOT produce duplicate badges
    ov1_again = evaluate_and_unlock_achievements(mock_db, uid_a)
    assert ov1_again["newly_unlocked"] == []
    assert mock_db["user_achievements"].count_documents({"user_id": user_a["_id"]}) == len(unlocked_ids_1)

    # User B remains completely isolated with 0 unlocked badges
    ov_b = evaluate_and_unlock_achievements(mock_db, uid_b)
    assert ov_b["unlocked_count"] == 0

    # Add remaining 4 emotions across 6 more distinct calendar days -> 7 emotions & 7 distinct days & 10+ sessions
    remaining_emos = ["disgust", "fear", "surprise", "neutral"]
    for i in range(9):
        emo = remaining_emos[i % len(remaining_emos)]
        day_offset = (i % 6) + 1  # days 1..6 + base day 0 = 7 distinct days
        insert_detection_session(
            mock_db,
            uid_a,
            faces=[{"face_number": 1, "emotion": emo, "confidence": 0.85, "all_scores": {}}],
            detected_at=base_dt + timedelta(days=day_offset, minutes=i),
        )

    ov10 = evaluate_and_unlock_achievements(mock_db, uid_a)
    unlocked_ids_10 = {b["id"] for b in ov10["unlocked_badges"]}
    assert {
        "first_detection",
        "emotion_explorer",
        "happy_discovery",
        "seven_emotion_explorer",
        "multi_face_explorer",
        "consistent_user",
    }.issubset(unlocked_ids_10)

    # Add 40 more sessions -> 50 total -> emotion_expert
    for i in range(40):
        insert_detection_session(
            mock_db,
            uid_a,
            faces=[{"face_number": 1, "emotion": "neutral", "confidence": 0.8, "all_scores": {}}],
            detected_at=base_dt + timedelta(days=10, minutes=i),
        )
    ov50 = evaluate_and_unlock_achievements(mock_db, uid_a)
    assert "emotion_expert" in {b["id"] for b in ov50["unlocked_badges"]}
    assert "emotion_master" not in {b["id"] for b in ov50["unlocked_badges"]}

    # Add 50 more sessions -> 100 total -> emotion_master (all 8 unlocked)
    for i in range(50):
        insert_detection_session(
            mock_db,
            uid_a,
            faces=[{"face_number": 1, "emotion": "happy", "confidence": 0.9, "all_scores": {}}],
            detected_at=base_dt + timedelta(days=11, minutes=i),
        )
    ov100 = evaluate_and_unlock_achievements(mock_db, uid_a)
    assert ov100["unlocked_count"] == 8
    assert ov100["locked_count"] == 0


# ---------------------------------------------------------------------------
# 22. Regression: Authenticated Navigation Across New & Existing Pages
# ---------------------------------------------------------------------------

def test_streamlit_apptest_authenticated_navigation_all_pages(monkeypatch, mock_db) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("database.connection.get_database", lambda: mock_db)

    _, _, user = register_user(mock_db, "Nav Tester", "nav@example.com", "SecurePass123", "SecurePass123")
    assert user is not None
    insert_detection_session(
        mock_db,
        str(user["_id"]),
        faces=[
            {
                "face_number": 1,
                "emotion": "happy",
                "confidence": 0.92,
                "category": "Strong Emotion",
                "ai_response": "Keep smiling.",
                "all_scores": {e: (0.92 if e == "happy" else 0.01) for e in SUPPORTED_EMOTIONS},
            }
        ],
    )

    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    at.text_input(key="login_email").input("nav@example.com")
    at.text_input(key="login_password").input("SecurePass123")
    at.button(key="login_submit_btn").click().run()
    assert not at.exception
    assert at.session_state["authenticated"] is True

    for nav_key in [
        "nav_Emotion Detection",
        "nav_AI Emotion Assistant",
        "nav_Emotion Reports",
        "nav_History",
        "nav_Analytics",
        "nav_Achievements & Badges",
        "nav_Profile",
        "nav_Dashboard",
    ]:
        at.button(key=nav_key).click().run()
        assert not at.exception, f"Page {nav_key} raised exception: {at.exception}"

    # Logout clears session & redirects to Login
    at.button(key="sidebar_logout_btn").click().run()
    assert not at.exception
    assert at.session_state["authenticated"] is False


