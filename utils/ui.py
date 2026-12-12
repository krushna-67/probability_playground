"""Shared UI components and consistent navy/white/blue styling for StatsLab."""

from __future__ import annotations

import html
import streamlit as st

NAVY = "#0F172A"
PRIMARY_BLUE = "#1E3A8A"
ACCENT_BLUE = "#2563EB"
SOFT_BLUE = "#DBEAFE"
SLATE_TEXT = "#334155"
MUTED_TEXT = "#64748B"
BORDER_COLOR = "#E2E8F0"


def apply_custom_theme() -> None:
    """Inject clean, minimal, responsive educational CSS into the Streamlit page."""
    st.markdown(
        """
        <style>
        /* Typography & overall layout */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }
        h1, h2, h3, h4 {
            color: #0F172A;
            letter-spacing: -0.015em;
        }
        p, li {
            color: #334155;
            line-height: 1.6;
        }

        /* Hero & Header cards */
        .statslab-hero {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #1D4ED8 100%);
            color: #FFFFFF;
            padding: 2.25rem 2.5rem;
            border-radius: 16px;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 25px -10px rgba(15, 23, 42, 0.25);
        }
        .statslab-hero h1 {
            color: #FFFFFF;
            margin-bottom: 0.4rem;
            font-size: 2.2rem;
            font-weight: 700;
        }
        .statslab-hero p {
            color: #E2E8F0;
            font-size: 1.05rem;
            margin-bottom: 0;
        }
        .statslab-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.25);
            color: #DBEAFE;
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.75rem;
        }

        .statslab-page-header {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #1E3A8A;
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .statslab-page-header h1 {
            font-size: 1.75rem;
            margin: 0.25rem 0 0.3rem 0;
        }
        .statslab-page-header p {
            margin: 0;
            color: #475569;
            font-size: 0.98rem;
        }
        .statslab-page-pill {
            display: inline-block;
            background: #EFF6FF;
            color: #1E3A8A;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        /* Clean rounded cards */
        .statslab-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .statslab-card h3, .statslab-card h4 {
            margin-top: 0;
            color: #0F172A;
        }

        /* Metric containers */
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        [data-testid="stMetricLabel"] {
            color: #475569;
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A;
        }

        /* Callout boxes */
        .statslab-callout {
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin: 0.75rem 0 1rem 0;
            border: 1px solid #BFDBFE;
            background: #EFF6FF;
        }
        .statslab-callout.warning {
            border-color: #FDE68A;
            background: #FFFBEB;
        }
        .statslab-callout.success {
            border-color: #BBF7D0;
            background: #F0FDF4;
        }
        .statslab-callout-title {
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.25rem;
            font-size: 0.95rem;
        }

        /* Sidebar refinement */
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Render compact StatsLab branding inside the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 0.8rem 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 0.8rem;">
                <div style="font-size: 1.25rem; font-weight: 800; color: #0F172A;">StatsLab</div>
                <div style="font-size: 0.82rem; color: #475569;">
                    Explore Probability. Understand Statistics. Experiment with Data.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_page_header(title: str, subtitle: str, badge: str) -> None:
    """Render a consistent header card at the top of each module page."""
    st.markdown(
        f"""
        <div class="statslab-page-header">
            <span class="statslab-page-pill">{html.escape(badge)}</span>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_callout(title: str, body: str, kind: str = "info") -> None:
    """Render a styled educational callout block."""
    css_class = f"statslab-callout {kind}" if kind in {"warning", "success"} else "statslab-callout"
    st.markdown(
        f"""
        <div class="{css_class}">
            <div class="statslab-callout-title">{html.escape(title)}</div>
            <div style="font-size: 0.93rem; color: #1E293B;">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
