"""StatsLab — Interactive Probability & Statistics Playground (Landing Page)."""

from __future__ import annotations

import streamlit as st

from utils.ui import apply_custom_theme, render_callout, render_sidebar_brand

st.set_page_config(
    page_title="StatsLab | Probability & Statistics Playground",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()
render_sidebar_brand()

# --- Hero Banner ---
st.markdown(
    """
    <div class="statslab-hero">
        <span class="statslab-badge">Interactive Academic Learning Platform</span>
        <h1>StatsLab</h1>
        <p>Explore Probability. Understand Statistics. Experiment with Data.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Project Introduction ---
st.markdown("### Welcome to StatsLab")
st.write(
    "StatsLab is an interactive educational platform designed for undergraduate Probability and Statistics courses. "
    "Instead of treating formulas as static symbols on a page, StatsLab connects exact mathematical theory with "
    "live Monte Carlo simulations, dynamic parameter controls, real dataset exploration, and structured **Teach Mode** walkthroughs."
)

col_m1, col_m2, col_m3, col_m4 = st.columns(4)
col_m1.metric("Learning Modules", "6 Pages", "Simulators to Regression")
col_m2.metric("Distributions", "5 Core Models", "PMF, PDF & CDF")
col_m3.metric("Teach Mode", "8-Part Framework", "Theory + Mistakes + Checks")
col_m4.metric("Practice Quiz", "36 Questions", "3 Difficulty Tiers")

st.divider()

# --- Available Learning Modules & Quick Navigation ---
st.markdown("### Available Learning Modules")
st.caption("Select any module below or use the sidebar navigation to jump directly into an interactive lab.")

modules = [
    (
        "1. Probability Simulator",
        "pages/1_Probability_Simulator.py",
        "Simulate up to 100,000 coin tosses and die rolls, explore conditional probability vs. independence, "
        "walk step-by-step through Bayes' Theorem, and observe the Law of Large Numbers.",
        "Coins · Dice · Conditional · Bayes · LLN",
    ),
    (
        "2. Probability Distributions",
        "pages/2_Distributions.py",
        "Experiment with Bernoulli, Binomial, Normal, Poisson, and Uniform distributions. Inspect formulas, "
        "parameters, expected values, variances, PMF/PDF/CDF charts, and real-world applications.",
        "PMF · PDF · CDF · Moments",
    ),
    (
        "3. Central Limit Theorem",
        "pages/3_Central_Limit_Theorem.py",
        "Draw thousands of samples from skewed, uniform, discrete, or bimodal populations and watch the "
        "sampling distribution of sample means converge to a Normal curve with standard error σ/√n.",
        "Sampling Distributions · Standard Error",
    ),
    (
        "4. Statistical Analysis Lab",
        "pages/4_Statistical_Analysis.py",
        "Upload CSV datasets or use the built-in academic dataset to compute descriptive statistics, histograms, "
        "box plots, correlation/covariance matrices, z vs. t confidence intervals, and one-sample t-tests.",
        "CSV Lab · Correlation · CI · t-Test",
    ),
    (
        "5. Regression Playground",
        "pages/5_Regression.py",
        "Fit ordinary least squares (OLS) simple linear regression on uploaded or synthetic data. Inspect "
        "slope, intercept, R², 95% confidence bands, residual diagnostics, and plain-language interpretations.",
        "OLS Fit · R² · Residual Diagnostics",
    ),
    (
        "6. Interactive Quiz",
        "pages/6_Quiz.py",
        "Test your mastery with 36 randomized multiple-choice questions across Easy, Intermediate, and Advanced "
        "difficulty levels—complete with detailed mathematical explanations and topic score breakdowns.",
        "36 MCQs · Instant Feedback · Retry",
    ),
]

for row_start in range(0, len(modules), 3):
    cols = st.columns(3, gap="medium")
    for col, (title, page_path, desc, tags) in zip(cols, modules[row_start : row_start + 3]):
        with col:
            with st.container(border=True):
                st.markdown(f"#### {title}")
                st.caption(tags)
                st.write(desc)
                st.page_link(page_path, label=f"Open {title.split('. ', 1)[1]} →", use_container_width=True)

st.divider()

# --- Key Features & How to Use ---
feat_col, guide_col = st.columns([1.05, 0.95], gap="large")

with feat_col:
    st.markdown("### Key Features")
    with st.container(border=True):
        st.markdown(
            """
            - **Real Dynamic Computation:** Every curve, histogram, confidence interval, p-value, and regression line is computed live with NumPy and SciPy—never hardcoded.
            - **Built-in Teach Mode:** Every major topic includes an 8-part pedagogical guide covering intuition, mathematical formulas, variable definitions, worked examples, interactive experiments, common student pitfalls, and practice questions.
            - **Edge-Case & Data Hygiene:** Handles missing values in CSV uploads, validates probability axioms (including Fréchet bounds), and distinguishes sample ($n-1$) vs. population ($n$) formulas.
            - **Interactive Quiz Assessment:** Filterable by topic and difficulty with randomized question order and step-by-step answer explanations.
            """
        )

with guide_col:
    st.markdown("### How to Use StatsLab")
    with st.container(border=True):
        st.markdown(
            """
            1. **Choose a Module:** Start with *Probability Simulator* for foundations or jump straight to *Central Limit Theorem* or *Statistical Analysis Lab*.
            2. **Read the Teach Mode Tab:** Review the formula, worked numerical example, and common pitfalls before experimenting.
            3. **Vary Parameters Live:** Adjust sample sizes, probabilities, or significance levels and observe how visualizations and metrics respond immediately.
            4. **Verify Understanding:** Complete the embedded practice checks in Teach Mode, then challenge yourself in the *Interactive Quiz*.
            """
        )

render_callout(
    "Academic Assistant Showcase Note",
    "All formulas, simulations, and statistical tests in StatsLab are backed by automated unit tests verifying mathematical correctness and edge-case handling.",
    kind="info",
)
