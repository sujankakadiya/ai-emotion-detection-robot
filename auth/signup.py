from __future__ import annotations

import hmac

import streamlit as st
from pymongo.database import Database

from auth.security import (
    hash_password,
    validate_email_address,
    validate_full_name,
    validate_password_strength,
)
from auth.session import clear_auth_widget_state, set_authenticated_user
from database.connection import DatabaseOperationError
from database.users import DuplicateEmailError, create_user


def register_user(
    db: Database,
    full_name: str | None,
    email: str | None,
    password: str | None,
    confirm_password: str | None,
) -> tuple[bool, str, dict | None]:
    """Validate input, compare exact password strings, hash with Argon2, and register a new user."""
    full_name_val = "" if full_name is None else str(full_name)
    email_val = "" if email is None else str(email)
    # Never strip or transform password inputs so comparisons match exact user entry.
    password_val = "" if password is None else str(password)
    confirm_password_val = "" if confirm_password is None else str(confirm_password)

    ok_name, name_err = validate_full_name(full_name_val)
    if not ok_name:
        return False, name_err, None

    ok_email, email_or_err = validate_email_address(email_val)
    if not ok_email:
        return False, email_or_err, None

    if not password_val:
        return False, "Password is required.", None

    if not confirm_password_val:
        return False, "Confirm password is required.", None

    ok_pw, pw_err = validate_password_strength(password_val)
    if not ok_pw:
        return False, pw_err, None

    if not hmac.compare_digest(
        password_val.encode("utf-8"),
        confirm_password_val.encode("utf-8"),
    ):
        return False, "Password and confirmation password do not match.", None

    try:
        pw_hash = hash_password(password_val)
        user_doc = create_user(
            db=db,
            full_name=full_name_val,
            email=email_or_err,
            password_hash=pw_hash,
        )
        return True, "Account created successfully!", user_doc
    except DuplicateEmailError as exc:
        return False, str(exc), None
    except DatabaseOperationError as exc:
        return False, str(exc), None


def render_signup_page(db: Database | None) -> None:
    """Render the modern SaaS Signup interface."""
    _, center_col, _ = st.columns([1, 1.35, 1])

    with center_col:
        st.markdown(
            """
            <div class="auth-hero">
                <div class="brand-badge">🤖 EmotionAI Platform</div>
                <h1 class="auth-title">Create your account</h1>
                <p class="auth-subtitle">Start tracking facial expression insights securely with private cloud history.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            with st.form("signup_form", clear_on_submit=False):
                full_name = st.text_input(
                    "Full Name",
                    placeholder="e.g., Sujan Kakadiya",
                    autocomplete="name",
                    key="signup_full_name",
                )
                email = st.text_input(
                    "Email Address",
                    placeholder="you@example.com",
                    autocomplete="email",
                    key="signup_email",
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Minimum 8 characters (letters + numbers)",
                    autocomplete="new-password",
                    key="signup_password",
                )
                confirm_password = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter your password",
                    autocomplete="new-password",
                    key="signup_confirm_password",
                )
                st.caption("Password must be at least 8 characters and include both letters and numbers.")
                submitted = st.form_submit_button(
                    "Create Account",
                    type="primary",
                    use_container_width=True,
                    key="signup_submit_btn",
                )

            if submitted:
                if db is None:
                    st.error("Database connection is unavailable. Please configure MongoDB secrets first.")
                else:
                    with st.spinner("Creating your secure account..."):
                        success, message, user_doc = register_user(
                            db=db,
                            full_name=full_name,
                            email=email,
                            password=password,
                            confirm_password=confirm_password,
                        )
                    if success and user_doc is not None:
                        set_authenticated_user(user_doc)
                        st.success("Account created! Loading your dashboard...")
                        st.rerun()
                    else:
                        st.error(message)

        st.markdown("<div class='auth-switch-spacer'></div>", unsafe_allow_html=True)
        col_text, col_btn = st.columns([1.4, 1])
        with col_text:
            st.markdown(
                "<p class='auth-switch-label'>Already have an account?</p>",
                unsafe_allow_html=True,
            )
        with col_btn:
            if st.button("Back to Sign In", use_container_width=True, key="goto_login_btn"):
                clear_auth_widget_state()
                st.session_state["auth_view"] = "login"
                st.rerun()
