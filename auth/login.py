from __future__ import annotations

import streamlit as st
from pymongo.database import Database

from auth.security import (
    dummy_password_check,
    login_rate_limiter,
    validate_email_address,
    verify_password,
)
from auth.session import clear_auth_widget_state, set_authenticated_user
from database.connection import DatabaseOperationError
from database.users import get_user_by_email, update_last_login


def authenticate_user(db: Database, email: str, password: str) -> tuple[bool, str, dict | None]:
    """Authenticate a user with rate limiting and uniform error messages."""
    ok_email, email_result = validate_email_address(email)
    if not ok_email:
        return False, email_result, None

    if not password:
        return False, "Password is required.", None

    normalized_email = email_result
    blocked, wait_secs = login_rate_limiter.is_blocked(normalized_email)
    if blocked:
        return (
            False,
            f"Too many failed login attempts. Please wait {wait_secs} seconds before trying again.",
            None,
        )

    try:
        user_doc = get_user_by_email(db, normalized_email)
    except DatabaseOperationError as exc:
        return False, str(exc), None

    if not user_doc:
        dummy_password_check(password)
        now_blocked, lock_secs = login_rate_limiter.record_failure(normalized_email)
        if now_blocked:
            return (
                False,
                f"Too many failed login attempts. Please wait {lock_secs} seconds before trying again.",
                None,
            )
        return False, "Invalid email or password.", None

    if not verify_password(user_doc.get("password_hash", ""), password):
        now_blocked, lock_secs = login_rate_limiter.record_failure(normalized_email)
        if now_blocked:
            return (
                False,
                f"Too many failed login attempts. Please wait {lock_secs} seconds before trying again.",
                None,
            )
        return False, "Invalid email or password.", None

    login_rate_limiter.reset(normalized_email)
    update_last_login(db, user_doc["_id"])
    return True, "Signed in successfully.", user_doc


def render_login_page(db: Database | None) -> None:
    """Render the modern SaaS Login interface."""
    _, center_col, _ = st.columns([1, 1.35, 1])

    with center_col:
        st.markdown(
            """
            <div class="auth-hero">
                <div class="brand-badge">🤖 EmotionAI Platform</div>
                <h1 class="auth-title">Welcome back</h1>
                <p class="auth-subtitle">Sign in to access your AI emotion detection workspace, analytics, and scan history.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            with st.form("login_form", clear_on_submit=False):
                email = st.text_input(
                    "Email Address",
                    placeholder="you@example.com",
                    autocomplete="email",
                    key="login_email",
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                    autocomplete="current-password",
                    key="login_password",
                )
                submitted = st.form_submit_button(
                    "Sign In",
                    type="primary",
                    use_container_width=True,
                    key="login_submit_btn",
                )

            if submitted:
                email_val = "" if email is None else str(email)
                password_val = "" if password is None else str(password)
                if db is None:
                    st.error("Database connection is unavailable. Please configure MongoDB secrets first.")
                else:
                    with st.spinner("Verifying credentials..."):
                        success, message, user_doc = authenticate_user(db, email_val, password_val)
                    if success and user_doc is not None:
                        set_authenticated_user(user_doc)
                        st.success("Login successful! Redirecting to dashboard...")
                        st.rerun()
                    else:
                        st.error(message)

        st.markdown("<div class='auth-switch-spacer'></div>", unsafe_allow_html=True)
        col_text, col_btn = st.columns([1.4, 1])
        with col_text:
            st.markdown(
                "<p class='auth-switch-label'>New to EmotionAI?</p>",
                unsafe_allow_html=True,
            )
        with col_btn:
            if st.button("Create an Account", use_container_width=True, key="goto_signup_btn"):
                clear_auth_widget_state()
                st.session_state["auth_view"] = "signup"
                st.rerun()
