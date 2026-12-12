"""Module E: Simple Linear Regression Playground."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from utils.regression import fit_simple_linear_regression, generate_regression_dataset
from utils.teach_content import TEACH_CONCEPTS
from utils.teach_mode import render_teach_mode
from utils.ui import apply_custom_theme, render_callout, render_page_header, render_sidebar_brand
from utils.visualizations import plot_regression_fit, plot_residuals

st.set_page_config(
    page_title="Regression Playground | StatsLab",
    page_icon="📉",
    layout="wide",
)

apply_custom_theme()
render_sidebar_brand()

render_page_header(
    title="Module E: Simple Linear Regression Playground",
    subtitle="Fit ordinary least squares (OLS) lines on real or synthetic datasets, inspect R² and residuals, and interpret statistical relationships.",
    badge="Predictive Modeling",
)


@st.cache_data
def load_default_regression_data() -> pd.DataFrame:
    """Load bundled sample dataset for regression."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"
    return pd.read_csv(data_path)


tab_lab, tab_teach = st.tabs(["Regression Lab", "Teach Mode"])

with tab_lab:
    source = st.radio(
        "Data Source",
        options=["Built-in Student Dataset", "Synthetic Linear Data Generator", "Upload CSV File"],
        horizontal=True,
    )

    df_reg: pd.DataFrame | None = None
    if source == "Built-in Student Dataset":
        df_reg = load_default_regression_data()
    elif source == "Synthetic Linear Data Generator":
        g1, g2, g3, g4, g5 = st.columns(5)
        with g1:
            n_pts = st.slider("Points (n)", 15, 300, 80, 5)
        with g2:
            true_slope = st.slider("True Slope", -5.0, 5.0, 2.5, 0.25)
        with g3:
            true_intercept = st.slider("True Intercept", -20.0, 40.0, 15.0, 1.0)
        with g4:
            noise_std = st.slider("Noise SD (σ)", 0.0, 20.0, 5.0, 0.5)
        with g5:
            seed_reg = int(st.number_input("Seed", 0, 99999, 42, key="reg_seed"))
        df_reg = generate_regression_dataset(
            n_points=n_pts,
            true_slope=true_slope,
            true_intercept=true_intercept,
            noise_std=noise_std,
            seed=seed_reg,
        )
    else:
        uploaded = st.file_uploader("Upload CSV for regression", type=["csv"], key="reg_csv")
        if uploaded is not None:
            try:
                df_reg = pd.read_csv(uploaded)
                if df_reg.empty:
                    st.error("Uploaded CSV is empty.")
                    df_reg = None
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
                df_reg = None

    if df_reg is not None:
        numeric_cols = df_reg.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < 2:
            st.warning("At least 2 numerical columns are required for simple linear regression.")
        else:
            default_x_idx = numeric_cols.index("study_hours_weekly") if "study_hours_weekly" in numeric_cols else 0
            default_y_idx = numeric_cols.index("final_exam_score") if "final_exam_score" in numeric_cols else min(1, len(numeric_cols) - 1)

            s1, s2 = st.columns(2)
            with s1:
                x_col = st.selectbox("Independent Variable (X)", options=numeric_cols, index=default_x_idx)
            with s2:
                y_col = st.selectbox("Dependent Variable (Y)", options=numeric_cols, index=default_y_idx)

            if x_col == y_col:
                st.warning("Select two distinct variables for X and Y to fit a meaningful regression.")
            else:
                try:
                    reg_res = fit_simple_linear_regression(df_reg[x_col], df_reg[y_col])

                    sign = "+" if reg_res["intercept"] >= 0 else "−"
                    st.latex(
                        rf"\hat{{y}} = {reg_res['slope']:.4f}\,x \; {sign} \; {abs(reg_res['intercept']):.4f}"
                    )

                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Slope (β̂₁)", f"{reg_res['slope']:.4f}", f"SE: {reg_res['slope_se']:.4f}")
                    m2.metric("Intercept (β̂₀)", f"{reg_res['intercept']:.4f}")
                    m3.metric("R-squared (R²)", f"{reg_res['r_squared']:.4f}", f"r = {reg_res['r_value']:.3f}")
                    m4.metric("RMSE", f"{reg_res['rmse']:.4f}")
                    m5.metric("Slope p-value", f"{reg_res['p_value']:.4g}", f"n = {reg_res['n']}")

                    if reg_res["dropped_rows"] > 0:
                        st.caption(f"Note: {reg_res['dropped_rows']} row(s) containing missing values in '{x_col}' or '{y_col}' were excluded.")

                    st.plotly_chart(plot_regression_fit(reg_res, x_col, y_col), use_container_width=True)

                    r1, r2 = st.columns(2, gap="medium")
                    res_scatter, res_hist = plot_residuals(reg_res)
                    with r1:
                        st.plotly_chart(res_scatter, use_container_width=True)
                    with r2:
                        st.plotly_chart(res_hist, use_container_width=True)

                    # Plain-language interpretation & prediction calculator
                    st.divider()
                    interp_col, pred_col = st.columns([1.3, 1.0], gap="large")
                    with interp_col:
                        st.markdown("#### Plain-Language Interpretation")
                        direction = "increases" if reg_res["slope"] >= 0 else "decreases"
                        st.write(
                            f"- **Slope ({reg_res['slope']:.3f}):** Each 1-unit increase in **{x_col}** is associated with an average **{direction}** of **{abs(reg_res['slope']):.3f}** units in **{y_col}**."
                        )
                        st.write(
                            f"- **Intercept ({reg_res['intercept']:.3f}):** When **{x_col} = 0**, the model predicts **{y_col} = {reg_res['intercept']:.3f}** "
                            f"(only meaningful if 0 lies near the observed range [{np.min(reg_res['x']):.2f}, {np.max(reg_res['x']):.2f}])."
                        )
                        st.write(
                            f"- **Model Fit ($R^2$ = {reg_res['r_squared']*100:.1f}%):** Roughly **{reg_res['r_squared']*100:.1f}%** of the variability in **{y_col}** is explained by a linear relationship with **{x_col}**."
                        )

                    with pred_col:
                        st.markdown("#### Prediction Calculator")
                        x_min, x_max = float(np.min(reg_res["x"])), float(np.max(reg_res["x"]))
                        x_input = st.number_input(
                            f"Enter {x_col} value",
                            value=float(round(np.mean(reg_res["x"]), 2)),
                            step=0.5,
                        )
                        y_pred = reg_res["intercept"] + reg_res["slope"] * x_input
                        st.metric(f"Predicted {y_col} (ŷ)", f"{y_pred:.3f}")
                        if x_input < x_min or x_input > x_max:
                            render_callout(
                                "Extrapolation Warning",
                                f"{x_input:.2f} is outside the observed range [{x_min:.2f}, {x_max:.2f}]. Linear predictions outside the data range can be unreliable.",
                                kind="warning",
                            )
                except ValueError as exc:
                    st.error(str(exc))

with tab_teach:
    render_teach_mode(TEACH_CONCEPTS["regression"])
