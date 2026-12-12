"""Module D: Statistical Analysis Lab (Descriptive Stats, CSV Upload, Correlation, CI, Hypothesis Testing)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from utils.hypothesis_testing import (
    calculate_confidence_interval,
    one_sample_t_test,
    one_sample_t_test_from_summary,
)
from utils.statistics import (
    compute_correlation_matrices,
    compute_correlation_pair,
    compute_descriptive_stats,
    summarize_dataframe,
)
from utils.teach_content import TEACH_CONCEPTS
from utils.teach_mode import render_teach_mode
from utils.ui import apply_custom_theme, render_callout, render_page_header, render_sidebar_brand
from utils.visualizations import (
    plot_confidence_interval,
    plot_correlation_heatmap,
    plot_histogram_and_box,
    plot_hypothesis_test,
    plot_scatter_pair,
)

st.set_page_config(
    page_title="Statistical Analysis Lab | StatsLab",
    page_icon="📊",
    layout="wide",
)

apply_custom_theme()
render_sidebar_brand()

render_page_header(
    title="Module D: Statistical Analysis Lab",
    subtitle="Explore datasets, compute descriptive statistics, inspect correlation & covariance, construct confidence intervals, and run one-sample t-tests.",
    badge="Data & Inference",
)


@st.cache_data
def load_sample_dataset() -> pd.DataFrame:
    """Load the bundled sample student performance dataset."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"
    return pd.read_csv(data_path)


def make_demo_missing_dataset() -> pd.DataFrame:
    """Create a copy of the sample dataset with realistic missing entries for demonstrating data hygiene."""
    df = load_sample_dataset().copy()
    df.loc[[2, 11, 27], "study_hours_weekly"] = np.nan
    df.loc[[5, 19], "sleep_hours_avg"] = np.nan
    df.loc[[8, 34, 48], "final_exam_score"] = np.nan
    return df


# --- Shared Dataset Selector for Data-Driven Tabs ---
with st.sidebar:
    st.markdown("### Dataset Source")
    data_source = st.radio(
        "Choose dataset for Analysis Lab:",
        options=[
            "Built-in Student Dataset",
            "Built-in Dataset (With Missing Values)",
            "Upload CSV File",
        ],
        key="stat_data_source",
    )

active_df: pd.DataFrame | None = None
if data_source == "Built-in Student Dataset":
    active_df = load_sample_dataset()
elif data_source == "Built-in Dataset (With Missing Values)":
    active_df = make_demo_missing_dataset()
else:
    uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"], key="stat_csv_upload")
    if uploaded is not None:
        try:
            active_df = pd.read_csv(uploaded)
            if active_df.empty:
                st.sidebar.error("Uploaded CSV has 0 rows.")
                active_df = None
        except Exception as exc:
            st.sidebar.error(f"Could not read CSV: {exc}")
            active_df = None
    else:
        st.info("Upload a CSV file in the sidebar, or switch back to the built-in dataset.")

tab_desc, tab_corr, tab_ci, tab_ht, tab_teach = st.tabs(
    [
        "Descriptive Statistics & Data Lab",
        "Correlation & Covariance",
        "Confidence Intervals",
        "Hypothesis Testing (t-Test)",
        "Teach Mode",
    ]
)

# ---------------------------------------------------------------------------
# 1. Descriptive Statistics & Data Upload
# ---------------------------------------------------------------------------
with tab_desc:
    st.markdown("### Descriptive Statistics & Visual Exploration")

    if active_df is not None:
        st.markdown("#### Dataset Preview & Missing-Value Summary")
        p1, p2, p3 = st.columns(3)
        numeric_cols = active_df.select_dtypes(include=[np.number]).columns.tolist()
        total_missing = int(active_df.isna().sum().sum())
        p1.metric("Rows", f"{len(active_df):,}")
        p2.metric("Numeric Columns", f"{len(numeric_cols)}")
        p3.metric("Total Missing Cells", f"{total_missing}")

        with st.expander("Preview first 10 rows & column missing counts", expanded=False):
            st.dataframe(active_df.head(10), use_container_width=True)
            miss_df = pd.DataFrame(
                {
                    "Column": active_df.columns,
                    "Dtype": [str(t) for t in active_df.dtypes],
                    "Missing Count": [int(active_df[c].isna().sum()) for c in active_df.columns],
                }
            )
            st.dataframe(miss_df, use_container_width=True, hide_index=True)

        if not numeric_cols:
            st.warning("This CSV contains no numeric columns to summarize.")
        else:
            selected_cols = st.multiselect(
                "Select numerical columns for descriptive summary",
                options=numeric_cols,
                default=numeric_cols,
            )
            if selected_cols:
                try:
                    summary_df = summarize_dataframe(active_df, selected_cols)
                    st.dataframe(
                        summary_df.style.format(
                            {
                                "Mean": "{:.3f}",
                                "Median": "{:.3f}",
                                "Std Dev (s)": "{:.3f}",
                                "Variance (s²)": "{:.3f}",
                                "Min": "{:.3f}",
                                "Q1": "{:.3f}",
                                "Q3": "{:.3f}",
                                "IQR": "{:.3f}",
                                "Max": "{:.3f}",
                                "Range": "{:.3f}",
                            },
                            na_rep="—",
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                except ValueError as exc:
                    st.error(str(exc))

                st.divider()
                inspect_col = st.selectbox(
                    "Inspect single column in detail (Histogram + Box Plot)",
                    options=selected_cols,
                )
                try:
                    col_stats = compute_descriptive_stats(active_df[inspect_col])
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Mean", f"{col_stats['mean']:.3f}")
                    m2.metric("Median", f"{col_stats['median']:.3f}")
                    m3.metric(
                        "Sample SD (s)",
                        f"{col_stats['sample_std']:.3f}" if col_stats["sample_std"] is not None else "N/A",
                        f"Pop σ: {col_stats['population_std']:.3f}",
                    )
                    m4.metric("IQR (Q3 − Q1)", f"{col_stats['iqr']:.3f}")
                    m5.metric("Range (Max − Min)", f"{col_stats['range']:.3f}")

                    if col_stats["missing_count"] > 0:
                        st.caption(
                            f"Note: {col_stats['missing_count']} missing/non-numeric value(s) were automatically excluded from '{inspect_col}'."
                        )

                    hist_fig, box_fig = plot_histogram_and_box(active_df[inspect_col], inspect_col)
                    st.plotly_chart(hist_fig, use_container_width=True)
                    st.plotly_chart(box_fig, use_container_width=True)
                except ValueError as exc:
                    st.error(str(exc))

    with st.expander("Or enter a custom list of numbers manually"):
        raw_text = st.text_input(
            "Comma-separated numbers",
            value="12, 15, 18, 18, 21, 24, 29, 35, 42",
        )
        if raw_text.strip():
            try:
                parsed = [float(tok.strip()) for tok in raw_text.split(",") if tok.strip()]
                custom_stats = compute_descriptive_stats(parsed)
                cm1, cm2, cm3, cm4 = st.columns(4)
                cm1.metric("Mean", f"{custom_stats['mean']:.3f}")
                cm2.metric("Median", f"{custom_stats['median']:.3f}")
                cm3.metric(
                    "Mode(s)",
                    ", ".join(f"{m:g}" for m in custom_stats["modes"]) if custom_stats["modes"] else "Unique",
                )
                cm4.metric(
                    "Sample Var (s²)",
                    f"{custom_stats['sample_variance']:.3f}" if custom_stats["sample_variance"] is not None else "N/A",
                )
            except ValueError as exc:
                st.error(f"Invalid input: {exc}")

# ---------------------------------------------------------------------------
# 2. Correlation & Covariance
# ---------------------------------------------------------------------------
with tab_corr:
    st.markdown("### Correlation & Covariance Explorer")
    st.write(
        "**Pearson correlation ($r \\in [-1, 1]$)** measures the strength and direction of a *linear* relationship, "
        "whereas **covariance** reflects joint variability in the original units of the two variables."
    )

    c_exp1, c_exp2, c_exp3 = st.columns(3)
    with c_exp1:
        render_callout("Positive Correlation (r > 0)", "As X increases, Y tends to increase linearly (e.g., study hours and exam score).", "success")
    with c_exp2:
        render_callout("Negative Correlation (r < 0)", "As X increases, Y tends to decrease linearly (e.g., absences and course grade).", "warning")
    with c_exp3:
        render_callout("Zero Correlation (r ≈ 0)", "No linear trend exists between X and Y (though a nonlinear curve could still exist).", "info")

    if active_df is not None:
        numeric_cols = active_df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < 2:
            st.warning("At least 2 numeric columns are needed for correlation analysis.")
        else:
            corr_cols = st.multiselect(
                "Columns for Correlation & Covariance Matrices",
                options=numeric_cols,
                default=numeric_cols,
                key="corr_cols",
            )
            if len(corr_cols) >= 2:
                try:
                    corr_mat, cov_mat = compute_correlation_matrices(active_df, corr_cols)
                    m_left, m_right = st.columns([1.15, 1.0], gap="medium")
                    with m_left:
                        st.plotly_chart(plot_correlation_heatmap(corr_mat), use_container_width=True)
                    with m_right:
                        st.markdown("#### Sample Covariance Matrix")
                        st.dataframe(cov_mat.round(3), use_container_width=True)
                        st.caption("Diagonal entries equal each column's sample variance $s^2$.")

                    st.divider()
                    st.markdown("#### Pairwise Scatter Analysis")
                    sc1, sc2 = st.columns(2)
                    with sc1:
                        x_col = st.selectbox("X Variable", options=corr_cols, index=0, key="corr_x")
                    with sc2:
                        default_y = min(len(corr_cols) - 1, 1)
                        y_col = st.selectbox("Y Variable", options=corr_cols, index=default_y, key="corr_y")

                    pair_res = compute_correlation_pair(active_df[x_col], active_df[y_col])
                    pm1, pm2, pm3, pm4 = st.columns(4)
                    pm1.metric("Pearson r", f"{pair_res['pearson_r']:.4f}")
                    pm2.metric("Sample Covariance", f"{pair_res['covariance']:.4f}")
                    pm3.metric("p-value (H₀: ρ = 0)", f"{pair_res['p_value']:.4g}")
                    pm4.metric("Valid Pairs (n)", f"{pair_res['n_pairs']}", f"Dropped: {pair_res['dropped_rows']}")

                    st.plotly_chart(
                        plot_scatter_pair(pair_res["x"], pair_res["y"], x_col, y_col, pair_res["pearson_r"]),
                        use_container_width=True,
                    )
                except ValueError as exc:
                    st.error(str(exc))
            else:
                st.info("Select at least 2 numeric columns above.")

# ---------------------------------------------------------------------------
# 3. Confidence Intervals
# ---------------------------------------------------------------------------
with tab_ci:
    st.markdown("### Confidence Interval Calculator (Known $\\sigma$ vs. Unknown $\\sigma$)")
    st.write(
        "Choose whether the true population standard deviation $\\sigma$ is known ($z$-interval) or unknown and "
        "estimated from the sample standard deviation $s$ ($t$-interval with $\\text{df} = n - 1$)."
    )

    ci_mode = st.radio(
        "Population Standard Deviation Status",
        options=["Unknown σ (use Student's t-interval)", "Known σ (use Normal z-interval)"],
        horizontal=True,
    )
    sigma_known = ci_mode.startswith("Known")

    ci1, ci2, ci3, ci4 = st.columns(4)
    with ci1:
        ci_mean = st.number_input("Sample Mean (x̄)", value=76.0, step=1.0, key="ci_mean")
    with ci2:
        std_label = "Population Std Dev (σ)" if sigma_known else "Sample Std Dev (s)"
        ci_std = st.number_input(std_label, min_value=0.0001, value=10.0, step=0.5, key="ci_std")
    with ci3:
        ci_n = st.number_input("Sample Size (n)", min_value=1 if sigma_known else 2, max_value=100000, value=25, step=1, key="ci_n")
    with ci4:
        ci_conf_pct = st.selectbox("Confidence Level", options=[90.0, 95.0, 99.0, 99.5], index=1, format_func=lambda x: f"{x:.1f}%")

    try:
        ci_res = calculate_confidence_interval(
            sample_mean=ci_mean,
            std_dev=ci_std,
            sample_size=int(ci_n),
            confidence_level=ci_conf_pct / 100.0,
            sigma_known=sigma_known,
        )

        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric("Confidence Interval", f"[{ci_res['lower']:.3f}, {ci_res['upper']:.3f}]")
        cm2.metric("Margin of Error", f"± {ci_res['margin_of_error']:.3f}")
        crit_symbol = "z*" if sigma_known else f"t* (df={ci_res['df']})"
        cm3.metric(f"Critical Value {crit_symbol}", f"{ci_res['critical_value']:.4f}")
        cm4.metric("Standard Error", f"{ci_res['standard_error']:.4f}")

        if sigma_known:
            st.latex(
                rf"\text{{CI}} = \bar{{x}} \pm z^* \frac{{\sigma}}{{\sqrt{{n}}}} = {ci_res['sample_mean']:.2f} \pm {ci_res['critical_value']:.4f} \cdot \frac{{{ci_res['std_dev']:.2f}}}{{\sqrt{{{ci_res['sample_size']}}}}} = [{ci_res['lower']:.3f},\; {ci_res['upper']:.3f}]"
            )
        else:
            st.latex(
                rf"\text{{CI}} = \bar{{x}} \pm t^*_{{\text{{df}}={ci_res['df']}}} \frac{{s}}{{\sqrt{{n}}}} = {ci_res['sample_mean']:.2f} \pm {ci_res['critical_value']:.4f} \cdot \frac{{{ci_res['std_dev']:.2f}}}{{\sqrt{{{ci_res['sample_size']}}}}} = [{ci_res['lower']:.3f},\; {ci_res['upper']:.3f}]"
            )

        st.plotly_chart(plot_confidence_interval(ci_res), use_container_width=True)
    except ValueError as exc:
        st.error(str(exc))

# ---------------------------------------------------------------------------
# 4. Hypothesis Testing (One-Sample t-Test)
# ---------------------------------------------------------------------------
with tab_ht:
    st.markdown("### One-Sample t-Test")
    st.write(
        "Test whether a population mean $\\mu$ differs from a hypothesized null value $\\mu_0$. "
        "The null hypothesis assumes equality ($H_0: \\mu = \\mu_0$), and the alternative hypothesis specifies the effect we test for."
    )

    ht_source = st.radio(
        "Test Input Source",
        options=["Enter Summary Statistics", "Use Column from Active Dataset"],
        horizontal=True,
    )

    ht_res = None
    try:
        if ht_source == "Enter Summary Statistics":
            h1, h2, h3, h4 = st.columns(4)
            with h1:
                ht_mean = st.number_input("Sample Mean (x̄)", value=76.0, step=0.5, key="ht_mean")
            with h2:
                ht_std = st.number_input("Sample Std Dev (s)", min_value=0.0001, value=10.0, step=0.5, key="ht_std")
            with h3:
                ht_n = st.number_input("Sample Size (n)", min_value=2, max_value=100000, value=25, step=1, key="ht_n")
            with h4:
                ht_mu0 = st.number_input("Null Mean (μ₀)", value=70.0, step=0.5, key="ht_mu0_sum")

            h5, h6 = st.columns(2)
            with h5:
                ht_alt = st.selectbox(
                    "Alternative Hypothesis (Hₐ)",
                    options=["two-sided", "greater", "less"],
                    format_func=lambda a: {
                        "two-sided": "Two-sided: μ ≠ μ₀",
                        "greater": "Right-tailed: μ > μ₀",
                        "less": "Left-tailed: μ < μ₀",
                    }[a],
                )
            with h6:
                ht_alpha = st.selectbox("Significance Level (α)", options=[0.01, 0.05, 0.10], index=1, key="ht_alpha_sum")

            ht_res = one_sample_t_test_from_summary(
                sample_mean=ht_mean,
                sample_std=ht_std,
                sample_size=int(ht_n),
                pop_mean_h0=ht_mu0,
                alpha=ht_alpha,
                alternative=ht_alt,
            )
        else:
            if active_df is None or not active_df.select_dtypes(include=[np.number]).columns.tolist():
                st.warning("Load a dataset with numeric columns first.")
            else:
                num_cols = active_df.select_dtypes(include=[np.number]).columns.tolist()
                d1, d2, d3, d4 = st.columns(4)
                with d1:
                    ht_col = st.selectbox("Numeric Column", options=num_cols, index=len(num_cols) - 1)
                with d2:
                    col_default = float(round(active_df[ht_col].dropna().mean(), 1))
                    ht_mu0_col = st.number_input("Null Mean (μ₀)", value=col_default - 3.0, step=0.5, key="ht_mu0_col")
                with d3:
                    ht_alt_col = st.selectbox(
                        "Alternative Hypothesis (Hₐ)",
                        options=["two-sided", "greater", "less"],
                        format_func=lambda a: {
                            "two-sided": "Two-sided: μ ≠ μ₀",
                            "greater": "Right-tailed: μ > μ₀",
                            "less": "Left-tailed: μ < μ₀",
                        }[a],
                        key="ht_alt_col",
                    )
                with d4:
                    ht_alpha_col = st.selectbox("Significance Level (α)", options=[0.01, 0.05, 0.10], index=1, key="ht_alpha_col")

                ht_res = one_sample_t_test(
                    active_df[ht_col],
                    pop_mean_h0=ht_mu0_col,
                    alpha=ht_alpha_col,
                    alternative=ht_alt_col,
                )

        if ht_res is not None:
            alt_symbol = {"two-sided": r"\neq", "greater": ">", "less": "<"}[ht_res["alternative"]]
            st.latex(
                rf"H_0: \mu = {ht_res['pop_mean_h0']:.2f} \qquad \text{{vs.}} \qquad H_a: \mu {alt_symbol} {ht_res['pop_mean_h0']:.2f}"
            )

            hm1, hm2, hm3, hm4 = st.columns(4)
            hm1.metric("t-statistic", f"{ht_res['t_stat']:.4f}", f"df = {ht_res['df']}")
            hm2.metric("p-value", f"{ht_res['p_value']:.5f}")
            hm3.metric("Significance Level α", f"{ht_res['alpha']:.2f}")
            hm4.metric(
                "Decision",
                "Reject H₀" if ht_res["reject_h0"] else "Fail to Reject H₀",
                f"x̄ = {ht_res['sample_mean']:.2f}",
            )

            if ht_res["reject_h0"]:
                render_callout(
                    f"Conclusion (p = {ht_res['p_value']:.5f} < α = {ht_res['alpha']:.2f}): Reject H₀",
                    f"There is statistically significant evidence at the {ht_res['alpha']*100:.0f}% significance level against H₀: μ = {ht_res['pop_mean_h0']:.2f} in favor of Hₐ.",
                    kind="success",
                )
            else:
                render_callout(
                    f"Conclusion (p = {ht_res['p_value']:.5f} ≥ α = {ht_res['alpha']:.2f}): Fail to Reject H₀",
                    f"The observed sample does not provide sufficient evidence at the {ht_res['alpha']*100:.0f}% significance level to reject H₀: μ = {ht_res['pop_mean_h0']:.2f}. Note that failing to reject H₀ does NOT prove H₀ is true.",
                    kind="info",
                )

            render_callout(
                "What the p-value Actually Means (Important Distinction)",
                f"A p-value of {ht_res['p_value']:.5f} means: IF the null hypothesis (μ = {ht_res['pop_mean_h0']:.2f}) were true, "
                f"the probability of obtaining a sample t-statistic at least as extreme as {ht_res['t_stat']:.3f} due to random sampling variation "
                f"is {ht_res['p_value']*100:.3f}%. It is NOT the probability that H₀ is true.",
                kind="warning",
            )

            st.plotly_chart(plot_hypothesis_test(ht_res), use_container_width=True)
    except ValueError as exc:
        st.error(str(exc))

# ---------------------------------------------------------------------------
# 5. Teach Mode
# ---------------------------------------------------------------------------
with tab_teach:
    stat_teach = st.selectbox(
        "Select a Statistical Analysis concept to study:",
        options=[
            ("descriptive_stats", "1. Descriptive Statistics: Center & Spread"),
            ("correlation", "2. Correlation & Covariance"),
            ("inference", "3. Confidence Intervals & Hypothesis Testing"),
        ],
        format_func=lambda item: item[1],
    )
    render_teach_mode(TEACH_CONCEPTS[stat_teach[0]])
