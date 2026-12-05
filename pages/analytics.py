from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from pymongo.database import Database

from auth.session import require_authentication
from database.connection import DatabaseOperationError
from database.history import get_user_analytics
from ui.styles import render_kpi_card
from utils.emotion_detector import emotion_emojis
from utils.helpers import EMOTION_COLORS


def _style_plotly_fig(fig: Any) -> Any:
    """Apply consistent dark SaaS styling to Plotly charts."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#E2E8F0", family="Inter, sans-serif"),
        margin=dict(l=24, r=24, t=44, b=24),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.14)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.14)", zeroline=False)
    return fig


def render_analytics_page(db: Database, user: dict[str, Any]) -> None:
    """Render real-data emotion analytics and interactive Plotly visualizations."""
    verified_user = require_authentication(db)
    if verified_user is None:
        st.warning("Your session has expired. Please sign in again.")
        st.rerun()
        return

    user_id = str(verified_user["_id"])

    st.markdown("## 📈 Emotion Analytics & Insights")
    st.caption("Interactive trends and confidence metrics computed directly from your MongoDB history.")

    try:
        analytics = get_user_analytics(db, user_id)
    except DatabaseOperationError as exc:
        st.error(str(exc))
        return

    total = analytics["total_detections"]
    if total == 0:
        st.info(
            "📊 No analytics data available yet. Capture facial emotion scans in **Emotion Detection** to unlock charts."
        )
        return

    top_emo = analytics["most_detected_emotion"] or "neutral"
    top_emoji = emotion_emojis.get(top_emo, "🙂")

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Total Detections", str(total), "All saved scans")
    with k2:
        render_kpi_card("Most Detected Emotion", f"{top_emoji} {top_emo.capitalize()}", "Highest frequency")
    with k3:
        render_kpi_card(
            "Overall Avg. Confidence",
            f"{analytics['avg_confidence_overall']:.1f}%",
            "Across all emotions",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    counts_map = analytics["emotion_counts"]
    avg_conf_map = analytics["avg_confidence_by_emotion"]
    dist_map = analytics["emotion_distribution"]

    summary_df = pd.DataFrame(
        [
            {
                "Emotion": emo.capitalize(),
                "EmotionKey": emo,
                "Count": cnt,
                "Share (%)": round(dist_map.get(emo, 0.0), 1),
                "Avg Confidence (%)": round(avg_conf_map.get(emo, 0.0), 1),
            }
            for emo, cnt in counts_map.items()
        ]
    )

    color_discrete_map = {
        emo.capitalize(): color for emo, color in EMOTION_COLORS.items()
    }

    row1_left, row1_right = st.columns(2)
    with row1_left:
        with st.container(border=True):
            fig_freq = px.bar(
                summary_df,
                x="Emotion",
                y="Count",
                color="Emotion",
                color_discrete_map=color_discrete_map,
                title="Emotion Frequency",
                text="Count",
            )
            fig_freq.update_traces(textposition="outside", showlegend=False)
            st.plotly_chart(_style_plotly_fig(fig_freq), use_container_width=True)

    with row1_right:
        with st.container(border=True):
            fig_dist = px.pie(
                summary_df,
                names="Emotion",
                values="Count",
                color="Emotion",
                color_discrete_map=color_discrete_map,
                hole=0.48,
                title="Emotion Distribution",
            )
            st.plotly_chart(_style_plotly_fig(fig_dist), use_container_width=True)

    row2_left, row2_right = st.columns(2)
    with row2_left:
        with st.container(border=True):
            fig_conf = px.bar(
                summary_df,
                x="Emotion",
                y="Avg Confidence (%)",
                color="Emotion",
                color_discrete_map=color_discrete_map,
                title="Average Confidence by Emotion (%)",
                text="Avg Confidence (%)",
            )
            fig_conf.update_yaxes(range=[0, 105])
            fig_conf.update_traces(textposition="outside", showlegend=False)
            st.plotly_chart(_style_plotly_fig(fig_conf), use_container_width=True)

    with row2_right:
        with st.container(border=True):
            daily_df = pd.DataFrame(analytics["daily_activity"])
            if not daily_df.empty:
                fig_time = px.area(
                    daily_df,
                    x="date",
                    y="detections",
                    markers=True,
                    title="Detection Activity Over Time (UTC)",
                )
                fig_time.update_traces(
                    line_color="#22D3EE",
                    fillcolor="rgba(124, 58, 237, 0.25)",
                )
                fig_time.update_layout(xaxis_title="Date", yaxis_title="Detections")
                st.plotly_chart(_style_plotly_fig(fig_time), use_container_width=True)
            else:
                st.info("Not enough timestamped activity to plot a timeline.")
