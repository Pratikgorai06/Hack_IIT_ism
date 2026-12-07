"""Page 10 (About): Data Provenance, Methodology, Limitations & Real-Data Pathway."""

from __future__ import annotations

import streamlit as st

from src.data.loader import get_provenance_summary, load_metadata, load_pil_image, load_reference_images
from src.ui.components import render_page_header


def render() -> None:
    meta = load_metadata()
    prov = get_provenance_summary()

    render_page_header(
        "About the Data & Methodology",
        "Full scientific provenance, simulation assumptions, ML split design, and pathway for real Sentinel-1 InSAR integration.",
        "Transparency & Provenance",
    )

    c1, c2 = st.columns([1.25, 1.0])
    with c1:
        st.markdown("### 1. Data Provenance & Transparency")
        st.markdown(
            f"""
            - **Status:** `{prov['status']}`
            - **Displacement Grid:** {prov['displacement']}
            - **Environmental Series:** {prov['environment']}
            - **ML Training Dataset:** {prov['ml_records']}
            - **Satellite-Style Maps:** {prov['imagery']}
            """
        )

        st.markdown("### 2. Machine Learning Methodology")
        st.markdown(
            """
            - **Objective:** Predict the next 12-day displacement increment (`target_next_interval_cm`) at each grid cell.
            - **Features (14 total):** 3 lagged cumulative displacements, 2 interval velocities, acceleration, 12-day & 30-day rainfall, temperature, soil moisture, elevation, slope, aspect, and coherence.
            - **Leakage Prevention:** Split strictly by complete synthetic scenario (`SCENARIO_01–14` train, `SCENARIO_15–17` validation, `SCENARIO_18–20` test) — never by random pixel splitting.
            - **Models Compared:** Linear Baseline (Ridge), Gradient Boosting Regressor, and Random Forest Regressor.
            """
        )

        st.markdown("### 3. Limitations & Real-Data Pathway")
        st.markdown(
            """
            - Models trained on generated data learn the mathematical assumptions of the data generator and are **not** validated on real landslide events in Sindri.
            - Single-geometry satellite Line-of-Sight (LOS) measurements do not resolve full 3D displacement vectors without multi-track ascending/descending decomposition.
            - **Future Integration:** Replace `sindri_demonstration_displacement.csv` with unwrapped, geocoded Sentinel-1 SNAP/MintPy time-series grids and local AWS/IMD meteorological feeds while keeping the exact same `src/data/` and `src/models/` interfaces.
            """
        )

    with c2:
        st.markdown("### Pack Metadata (`metadata.json`)")
        st.json(meta)
        imgs = load_reference_images()
        if "latest_3d_displacement_surface" in imgs:
            st.image(
                load_pil_image(imgs["latest_3d_displacement_surface"]),
                caption="Rendered 3D surface from data pack (SIMULATED DEMONSTRATION DATA)",
                use_container_width=True,
            )
