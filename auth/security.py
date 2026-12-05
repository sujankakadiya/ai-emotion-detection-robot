from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from email_validator import EmailNotValidError, validate_email

_PASSWORD_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=4,
    hash_len=32,
    salt_len=16,
)

# Pre-computed dummy hash used when an email is not found so login timing remains consistent.
_DUMMY_HASH = _PASSWORD_HASHER.hash("DummyTimingProtection!2026")


def hash_password(password: str) -> str:
    """Hash a plain-text password with Argon2id."""
    if not password:
        raise ValueError("Password cannot be empty.")
    return _PASSWORD_HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    """Verify a password against an Argon2 hash safely."""
    if not password_hash or not password:
        return False
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, InvalidHashError, VerificationError):
        return False


def dummy_password_check(password: str) -> None:
    """Perform a constant-cost Argon2 check when a user record does not exist."""
    verify_password(_DUMMY_HASH, password or "invalid")


def validate_full_name(full_name: str) -> tuple[bool, str]:
    """Validate user's full name."""
    cleaned = (full_name or "").strip()
    if not cleaned:
        return False, "Full name is required."
    if len(cleaned) < 2:
        return False, "Full name must be at least 2 characters long."
    if len(cleaned) > 100:
        return False, "Full name must be 100 characters or fewer."
    return True, ""


def validate_email_address(email: str) -> tuple[bool, str]:
    """Validate email syntax without performing external DNS lookups."""
    cleaned = (email or "").strip()
    if not cleaned:
        return False, "Email address is required."
    try:
        info = validate_email(cleaned, check_deliverability=False)
        return True, info.normalized.lower()
    except EmailNotValidError:
        return False, "Please enter a valid email address."


def validate_password_strength(password: str) -> tuple[bool, str]:
    """Validate password length and basic character diversity."""
    if not password:
        return False, "Password is required."
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if len(password) > 128:
        return False, "Password must be 128 characters or fewer."
    if not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        return False, "Password must include at least one letter and one number."
    return True, ""


class LoginRateLimiter:
    """Thread-safe sliding-window rate limiter to throttle repeated failed logins."""

    def __init__(
        self,
        max_attempts: int = 5,
        window_seconds: int = 300,
        lockout_seconds: int = 60,
    ) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self.lockout_seconds = lockout_seconds
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._locked_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> None:
        cutoff = now - self.window_seconds
        attempts = self._failures[key]
        while attempts and attempts[0] < cutoff:
            attempts.popleft()

    def is_blocked(self, identifier: str) -> tuple[bool, int]:
        """Return (blocked, remaining_seconds) for the given normalized identifier."""
        key = identifier.strip().lower()
        now = time.monotonic()
        with self._lock:
            locked_until = self._locked_until.get(key, 0.0)
            if locked_until > now:
                return True, max(1, int(locked_until - now))
            if key in self._locked_until:
                del self._locked_until[key]
            return False, 0

    def record_failure(self, identifier: str) -> tuple[bool, int]:
        """Record a failed attempt and return (now_blocked, remaining_seconds)."""
        key = identifier.strip().lower()
        now = time.monotonic()
        with self._lock:
            self._prune(key, now)
            self._failures[key].append(now)
            if len(self._failures[key]) >= self.max_attempts:
                until = now + self.lockout_seconds
                self._locked_until[key] = until
                self._failures[key].clear()
                return True, self.lockout_seconds
            return False, 0

    def reset(self, identifier: str) -> None:
        """Clear failure history after a successful authentication."""
        key = identifier.strip().lower()
        with self._lock:
            self._failures.pop(key, None)
            self._locked_until.pop(key, None)


login_rate_limiter = LoginRateLimiter()
