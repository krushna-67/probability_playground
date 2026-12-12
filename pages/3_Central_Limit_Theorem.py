"""Module C: Central Limit Theorem (CLT) Simulator."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils.distributions import simulate_central_limit_theorem
from utils.teach_content import TEACH_CONCEPTS
from utils.teach_mode import render_teach_mode
from utils.ui import apply_custom_theme, render_callout, render_page_header, render_sidebar_brand
from utils.visualizations import plot_clt_population, plot_clt_sampling

st.set_page_config(
    page_title="Central Limit Theorem | StatsLab",
    page_icon="🔔",
    layout="wide",
)

apply_custom_theme()
render_sidebar_brand()

render_page_header(
    title="Module C: Central Limit Theorem (CLT) Simulator",
    subtitle="Visualize how the sampling distribution of sample means converges to a Normal curve as sample size n increases—even from skewed or bimodal populations.",
    badge="Flagship Simulation",
)

tab_sim, tab_compare, tab_why, tab_teach = st.tabs(
    [
        "Interactive CLT Lab",
        "Effect of Sample Size (n = 2, 10, 30, 100)",
        "Why CLT Matters",
        "Teach Mode",
    ]
)

with tab_sim:
    st.markdown("### Configure Population & Sampling Parameters")

    c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.0, 0.8])
    with c1:
        pop_dist = st.selectbox(
            "Population Distribution",
            options=["Exponential", "Uniform", "Bimodal Mixture", "Poisson", "Bernoulli", "Normal"],
            index=0,
        )
    with c2:
        sample_size = st.slider("Sample Size (n)", min_value=1, max_value=300, value=30, step=1)
    with c3:
        n_samples = st.slider("Number of Samples (k)", min_value=100, max_value=5000, value=1500, step=100)
    with c4:
        use_seed = st.checkbox("Fixed seed", value=True, key="clt_use_seed")
        seed = (
            int(st.number_input("Seed", min_value=0, max_value=999999, value=42, key="clt_seed"))
            if use_seed
            else None
        )

    # Distribution-specific parameter controls
    clt_params: dict[str, float] = {}
    if pop_dist == "Exponential":
        clt_params["lam"] = st.slider("Exponential Rate (λ)", 0.2, 3.0, 1.0, 0.1, key="clt_exp_lam")
    elif pop_dist == "Uniform":
        u1, u2 = st.columns(2)
        with u1:
            clt_params["a"] = st.number_input("Uniform lower bound a", value=0.0, step=1.0, key="clt_unif_a")
        with u2:
            clt_params["b"] = st.number_input("Uniform upper bound b", value=10.0, step=1.0, key="clt_unif_b")
    elif pop_dist == "Poisson":
        clt_params["lam"] = st.slider("Poisson Rate (λ)", 0.5, 15.0, 2.0, 0.5, key="clt_pois_lam")
    elif pop_dist == "Bernoulli":
        clt_params["p"] = st.slider("Bernoulli Probability (p)", 0.05, 0.95, 0.20, 0.05, key="clt_bern_p")
    elif pop_dist == "Normal":
        n1, n2 = st.columns(2)
        with n1:
            clt_params["mu"] = st.number_input("Population Mean (μ)", value=0.0, step=1.0, key="clt_norm_mu")
        with n2:
            clt_params["sigma"] = st.number_input("Population Std Dev (σ)", min_value=0.1, value=2.0, step=0.5, key="clt_norm_sig")

    try:
        clt_res = simulate_central_limit_theorem(
            distribution=pop_dist,
            sample_size=sample_size,
            n_samples=n_samples,
            params=clt_params,
            seed=seed,
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Population Mean (μ)", f"{clt_res['pop_mean_theo']:.4f}")
        m2.metric("Mean of Sample Means", f"{clt_res['obs_mean_of_means']:.4f}")
        m3.metric("Population Std Dev (σ)", f"{clt_res['pop_std_theo']:.4f}")
        m4.metric("Theoretical SE (σ/√n)", f"{clt_res['se_theo']:.4f}")
        m5.metric("Observed SE (SD of x̄)", f"{clt_res['obs_se']:.4f}")

        p_col, s_col = st.columns(2, gap="medium")
        with p_col:
            st.plotly_chart(plot_clt_population(clt_res), use_container_width=True)
        with s_col:
            st.plotly_chart(plot_clt_sampling(clt_res), use_container_width=True)

        # Diagnostics strip
        d1, d2, d3 = st.columns(3)
        d1.metric("Sample Means Skewness", f"{clt_res['skewness']:.3f}", "0 = symmetric")
        d2.metric("Excess Kurtosis", f"{clt_res['excess_kurtosis']:.3f}", "0 = Normal tails")
        if clt_res["shapiro_p"] is not None:
            d3.metric(
                "Shapiro-Wilk p-value",
                f"{clt_res['shapiro_p']:.4f}",
                "Higher = consistent with Normality",
            )
        else:
            d3.metric("Shapiro-Wilk p-value", "N/A")

        render_callout(
            "What the Simulation Shows",
            f"From a {pop_dist} population (μ = {clt_res['pop_mean_theo']:.3f}, σ = {clt_res['pop_std_theo']:.3f}), "
            f"drawing {n_samples:,} samples of size n = {sample_size} produced sample means centered at "
            f"{clt_res['obs_mean_of_means']:.3f} with observed standard error {clt_res['obs_se']:.4f} "
            f"(closely matching σ/√n = {clt_res['se_theo']:.4f}).",
            kind="success" if abs(clt_res["skewness"]) < 0.35 else "info",
        )
    except ValueError as exc:
        st.error(str(exc))

with tab_compare:
    st.markdown("### Side-by-Side Progression as Sample Size $n$ Increases")
    st.write(
        "Watch the exact same population distribution produce progressively tighter and more Gaussian "
        "sampling distributions across $n = 2$, $n = 10$, $n = 30$, and $n = 100$."
    )
    comp_pop = st.selectbox(
        "Population for Multi-n Comparison",
        options=["Exponential", "Bimodal Mixture", "Uniform", "Bernoulli", "Poisson"],
        index=0,
        key="clt_comp_pop",
    )
    comp_k = st.slider("Samples per panel", 500, 3000, 1200, 100, key="clt_comp_k")

    n_values = [2, 10, 30, 100]
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[f"Sample Size n = {n}" for n in n_values],
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
    )
    for idx, n_val in enumerate(n_values):
        row = idx // 2 + 1
        col = idx % 2 + 1
        sim = simulate_central_limit_theorem(
            distribution=comp_pop,
            sample_size=n_val,
            n_samples=comp_k,
            seed=42 + idx,
        )
        fig.add_trace(
            go.Histogram(
                x=sim["sample_means"],
                histnorm="probability density",
                nbinsx=35,
                marker_color="rgba(37, 99, 235, 0.52)",
                showlegend=(idx == 0),
                name="Simulated Sample Means",
            ),
            row=row,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=sim["normal_x"],
                y=sim["normal_pdf"],
                mode="lines",
                line=dict(color="#0F172A", width=2.2),
                showlegend=(idx == 0),
                name="Theoretical Normal(μ, σ²/n)",
            ),
            row=row,
            col=col,
        )
    fig.update_layout(
        height=640,
        template="plotly_white",
        title=f"CLT Convergence Across Sample Sizes ({comp_pop} Population)",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
    )
    st.plotly_chart(fig, use_container_width=True)

with tab_why:
    st.markdown("### Why Does the Central Limit Theorem Matter?")
    st.markdown(
        """
        The Central Limit Theorem is arguably the single most important theorem in inferential statistics:

        1. **Population-Free Inference for Means:** Real-world data—income, wait times, website visits, sensor spikes—are rarely Normally distributed. Yet because $\\bar{X}_n$ becomes approximately Normal for moderate-to-large $n$, we can still construct reliable confidence intervals and run $z$- or $t$-tests on averages.
        2. **Quantifying Precision via Standard Error:** The theorem predicts *exactly* how fast uncertainty shrinks: $\\text{SE}(\\bar{X}_n) = \\sigma / \\sqrt{n}$. To halve the margin of error, you need $4\\times$ as much data—a crucial insight for A/B testing and survey design.
        3. **Foundation of Statistical Quality Control & Polling:** Election polls, clinical trials, and manufacturing control charts rely on sample proportions and sample means behaving predictably around the true parameter.
        """
    )
    st.latex(r"\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1) \quad \text{as } n \to \infty")

with tab_teach:
    render_teach_mode(TEACH_CONCEPTS["central_limit_theorem"])
