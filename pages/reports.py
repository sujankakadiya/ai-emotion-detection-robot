from __future__ import annotations

from datetime import date, timedelta, timezone, datetime
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pymongo.database import Database

from auth.session import require_authentication
from database.connection import DatabaseOperationError
from database.settings import get_user_settings
from ui.styles import render_kpi_card
from utils.emotion_detector import emotion_emojis
from utils.helpers import EMOTION_COLORS
from utils.reports import (
    build_emotion_report,
    generate_report_csv,
    generate_report_pdf,
)


def _style_fig(fig: Any) -> Any:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#E2E8F0", family="Inter, sans-serif"),
        margin=dict(l=20, r=20, t=44, b=24),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.14)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.14)", zeroline=False)
    return fig


def render_reports_page(db: Database, user: dict[str, Any]) -> None:
    """Render Daily / Weekly / Monthly / Custom Emotion Reports with charts and exports."""
    verified_user = require_authentication(db)
    if verified_user is None:
        st.warning("Your session has expired. Please sign in again.")
        st.rerun()
        return

    user_id = str(verified_user["_id"])

    st.markdown("## 📑 Daily / Weekly / Monthly Emotion Reports")
    st.caption(
        "Generate accurate, user-scoped emotion reports from your MongoDB detection sessions "
        "and export summaries as CSV or PDF."
    )

    try:
        settings = get_user_settings(db, user_id)
    except DatabaseOperationError:
        settings = {"default_report_period": "Weekly"}

    period_options = ["Daily", "Weekly", "Monthly", "Custom Date Range"]
    default_period = settings.get("default_report_period", "Weekly")
    default_idx = period_options.index(default_period) if default_period in period_options else 1

    today_utc = datetime.now(timezone.utc).date()

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.2, 1.0])
        with f1:
            selected_period = st.selectbox(
                "Report Period",
                options=period_options,
                index=default_idx,
                key="reports_period_select",
            )
        is_custom = selected_period == "Custom Date Range"
        with f2:
            custom_start: date | None = st.date_input(
                "Start Date",
                value=today_utc - timedelta(days=6),
                disabled=not is_custom,
                key="reports_start_date",
            )
        with f3:
            custom_end: date | None = st.date_input(
                "End Date",
                value=today_utc,
                disabled=not is_custom,
                key="reports_end_date",
            )
        with f4:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            if st.button("🔄 Refresh Report", key="reports_refresh_btn", use_container_width=True):
                st.rerun()

    try:
        report = build_emotion_report(
            db=db,
            user_id=user_id,
            period=selected_period,
            start_date=custom_start if is_custom else None,
            end_date=custom_end if is_custom else None,
        )
    except ValueError as exc:
        st.warning(f"⚠️ {exc}")
        return
    except DatabaseOperationError as exc:
        st.error(f"❌ {exc}")
        return

    most_emo = report["most_frequent_emotion"]
    most_display = (
        f"{emotion_emojis.get(most_emo, '🙂')} {most_emo.capitalize()}" if most_emo else "—"
    )

    # Report Cards
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Sessions", str(report["total_sessions"]), f"{report['total_predictions']} predictions")
    with k2:
        render_kpi_card("Total Faces", str(report["total_faces"]), "Across sessions")
    with k3:
        render_kpi_card("Most Detected", most_display, "Top predicted")
    with k4:
        avg_lbl = f"{report['average_confidence_percent']:.1f}%" if report["total_predictions"] > 0 else "—"
        render_kpi_card("Avg. Confidence", avg_lbl, "Valid scores")
    with k5:
        render_kpi_card("Date Range (UTC)", report["period"], report["date_range_label"])

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Activity Cadence Strip
    c1, c2, c3 = st.columns(3)
    c1.metric("📅 Daily Detection Sessions (Today UTC)", report["daily_count"])
    c2.metric("🗓️ Weekly Detection Sessions (7d UTC)", report["weekly_count"])
    c3.metric("📆 Monthly Detection Sessions (30d UTC)", report["monthly_count"])

    if report["total_sessions"] == 0:
        st.info(
            "📭 No detection sessions recorded in the selected date range. "
            "Run a scan in **Multi-Face Detection** or expand your date range."
        )
        return

    comp_df = pd.DataFrame(report["comparison_rows"])
    non_zero_df = comp_df[comp_df["count"] > 0]
    color_map = {emo.capitalize(): color for emo, color in EMOTION_COLORS.items()}

    r1_col1, r1_col2 = st.columns(2)
    with r1_col1:
        with st.container(border=True):
            fig_pie = px.pie(
                non_zero_df,
                names="emotion",
                values="count",
                color="emotion",
                color_discrete_map=color_map,
                hole=0.45,
                title="1. Emotion Distribution (Pie Chart)",
            )
            st.plotly_chart(_style_fig(fig_pie), use_container_width=True)

    with r1_col2:
        with st.container(border=True):
            fig_bar = px.bar(
                comp_df,
                x="emotion",
                y="count",
                color="emotion",
                color_discrete_map=color_map,
                text="count",
                title="2. Emotion Frequency (Bar Chart)",
            )
            fig_bar.update_traces(textposition="outside", showlegend=False)
            fig_bar.update_layout(xaxis_title="Emotion", yaxis_title="Predictions")
            st.plotly_chart(_style_fig(fig_bar), use_container_width=True)

    r2_col1, r2_col2 = st.columns(2)
    with r2_col1:
        with st.container(border=True):
            trend_df = pd.DataFrame(report["trend_rows"])
            if not trend_df.empty:
                fig_line = px.line(
                    trend_df,
                    x="period_bucket",
                    y=["sessions", "faces"],
                    markers=True,
                    title=f"3. {report['period']} Detection Trend (Line Chart)",
                )
                fig_line.update_layout(xaxis_title="Time Bucket (UTC)", yaxis_title="Count")
                st.plotly_chart(_style_fig(fig_line), use_container_width=True)
            else:
                st.info("No trend points available for this date range.")

    with r2_col2:
        with st.container(border=True):
            fig_comp = go.Figure()
            fig_comp.add_trace(
                go.Bar(
                    name="Share (%)",
                    x=comp_df["emotion"],
                    y=comp_df["share_percent"],
                    marker_color="#7C3AED",
                )
            )
            fig_comp.add_trace(
                go.Bar(
                    name="Avg Confidence (%)",
                    x=comp_df["emotion"],
                    y=comp_df["avg_confidence_percent"],
                    marker_color="#22D3EE",
                )
            )
            fig_comp.update_layout(
                barmode="group",
                title="4. Emotion Comparison (Share % vs Avg Confidence %)",
                xaxis_title="Emotion",
                yaxis_title="Percentage (%)",
            )
            fig_comp.update_yaxes(range=[0, 105])
            st.plotly_chart(_style_fig(fig_comp), use_container_width=True)

    # Export Section
    st.markdown("### 📤 Export Report")
    exp_col1, exp_col2 = st.columns(2)

    csv_bytes = generate_report_csv(report)
    file_suffix = f"{report['start_date'].isoformat()}_to_{report['end_date'].isoformat()}"

    with exp_col1:
        st.download_button(
            label="⬇️ Download CSV Report",
            data=csv_bytes,
            file_name=f"emotionai_report_{file_suffix}.csv",
            mime="text/csv",
            key="reports_download_csv_btn",
            use_container_width=True,
        )

    with exp_col2:
        try:
            pdf_bytes = generate_report_pdf(report)
            st.download_button(
                label="📄 Download PDF Summary",
                data=pdf_bytes,
                file_name=f"emotionai_summary_{file_suffix}.pdf",
                mime="application/pdf",
                key="reports_download_pdf_btn",
                use_container_width=True,
            )
        except Exception:
            st.warning("PDF export is unavailable in this environment.")
