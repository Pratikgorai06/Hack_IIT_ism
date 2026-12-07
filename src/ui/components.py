"""Shared UI components adhering to THEME.md."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config.settings import ASSETS_DIR, PROVENANCE_BANNER_TEXT, PROVENANCE_LABEL


def inject_global_css() -> None:
    """Load assets/styles/theme.css into the Streamlit app."""
    css_path = ASSETS_DIR / "styles" / "theme.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_provenance_banner() -> None:
    """Render the mandatory SIMULATED DEMONSTRATION DATA banner at the top of every page."""
    st.markdown(
        f"""
        <div class="provenance-banner">
            <span class="provenance-badge">{PROVENANCE_LABEL}</span>
            <span class="provenance-text">{PROVENANCE_BANNER_TEXT}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, date_context: str = "2026-08-11 → 2026-11-27 (12d)") -> None:
    """Render a consistent top header with title, subtitle, and date pill."""
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">{title}</h1>
                <div class="page-subtitle">{subtitle}</div>
            </div>
            <div class="date-pill">📅 {date_context}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "") -> None:
    """Render a styled KPI card."""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
