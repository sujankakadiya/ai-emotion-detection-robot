from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"


def apply_custom_css() -> None:
    """Inject the reusable dark AI SaaS stylesheet into Streamlit."""
    if _CSS_PATH.exists():
        css_content = _CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


def render_top_header(user_name: str, user_email: str, subtitle: str) -> None:
    """Render the EmotionAI branded top header banner."""
    safe_name = html.escape(user_name or "User")
    safe_email = html.escape(user_email or "")
    safe_sub = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="top-header-card">
            <div>
                <div class="top-header-brand">🤖 EmotionAI • Intelligent Expression Suite</div>
                <h2 class="top-header-welcome">Welcome, {safe_name}</h2>
                <div class="top-header-meta">{safe_sub} • Signed in as {safe_email}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a styled KPI metric card."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtext)
    sub_html = f"<div class='kpi-sub'>{safe_sub}</div>" if safe_sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{safe_label}</div>
            <div class="kpi-value">{safe_value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_banner(text: str) -> None:
    """Render an informational banner for AI limitations and privacy notices."""
    safe_text = html.escape(text)
    st.markdown(
        f"<div class='disclaimer-banner'>{safe_text}</div>",
        unsafe_allow_html=True,
    )
