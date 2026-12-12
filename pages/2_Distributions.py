"""Module B: Probability Distributions (Bernoulli, Binomial, Normal, Poisson, Uniform)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.distributions import (
    evaluate_bernoulli,
    evaluate_binomial,
    evaluate_normal,
    evaluate_poisson,
    evaluate_uniform,
)
from utils.teach_content import TEACH_CONCEPTS
from utils.teach_mode import render_teach_mode
from utils.ui import apply_custom_theme, render_callout, render_page_header, render_sidebar_brand
from utils.visualizations import plot_continuous_distribution, plot_discrete_distribution

st.set_page_config(
    page_title="Probability Distributions | StatsLab",
    page_icon="📈",
    layout="wide",
)

apply_custom_theme()
render_sidebar_brand()

render_page_header(
    title="Module B: Probability Distributions",
    subtitle="Explore PMFs, PDFs, CDFs, mathematical formulas, moments, and real-world applications for five foundational distributions.",
    badge="Probability Models",
)

tab_explore, tab_teach = st.tabs(["Interactive Distribution Explorer", "Teach Mode"])

with tab_explore:
    dist_choice = st.selectbox(
        "Select a Probability Distribution",
        options=[
            "Bernoulli Distribution",
            "Binomial Distribution",
            "Normal Distribution",
            "Poisson Distribution",
            "Uniform Distribution",
        ],
    )

    view_mode = st.radio(
        "Display Function",
        options=["PMF / PDF", "CDF (Cumulative Distribution)"],
        horizontal=True,
    )
    show_cdf = view_mode.startswith("CDF")

    st.divider()

    # -----------------------------------------------------------------------
    # 1. Bernoulli Distribution
    # -----------------------------------------------------------------------
    if dist_choice == "Bernoulli Distribution":
        col_info, col_ctrl = st.columns([1.2, 1.0], gap="large")
        with col_info:
            st.markdown("### Bernoulli Distribution: $X \\sim \\text{Bernoulli}(p)$")
            st.write(
                "**What it represents:** A single trial with exactly two mutually exclusive outcomes: "
                "**Success** ($X = 1$) with probability $p$, and **Failure** ($X = 0$) with probability $1 - p$."
            )
            st.latex(r"P(X = x) = p^x (1 - p)^{1 - x}, \quad x \in \{0, 1\}")
            st.markdown(
                """
                **Parameters & Moments:**
                - **$p \\in [0, 1]$**: Probability of success on a single trial.
                - **$E[X] = p$**, $\\quad \\text{Var}(X) = p(1 - p)$
                """
            )
            render_callout(
                "Real-World Example",
                "Whether a randomly selected email is spam ($X=1$) or not spam ($X=0$), or whether a manufactured microchip passes ($1$) or fails ($0$) a single quality check.",
                kind="info",
            )

        with col_ctrl:
            p = st.slider("Success Probability (p)", 0.0, 1.0, 0.35, 0.01, key="bern_p")
            res = evaluate_bernoulli(p)
            m1, m2, m3 = st.columns(3)
            m1.metric("Expected Value E[X]", f"{res['mean']:.4f}")
            m2.metric("Variance Var(X)", f"{res['variance']:.4f}")
            m3.metric("Std Dev σ", f"{res['std']:.4f}")

            vals = res["cdf"] if show_cdf else res["pmf"]
            ylabel = "CDF F(x) = P(X ≤ x)" if show_cdf else "PMF P(X = x)"
            st.plotly_chart(
                plot_discrete_distribution(
                    res["x"],
                    vals,
                    title=f"Bernoulli(p = {p:.2f}) — {ylabel}",
                    yaxis_title=ylabel,
                    mean_val=res["mean"],
                ),
                use_container_width=True,
            )

    # -----------------------------------------------------------------------
    # 2. Binomial Distribution
    # -----------------------------------------------------------------------
    elif dist_choice == "Binomial Distribution":
        col_info, col_ctrl = st.columns([1.1, 1.2], gap="large")
        with col_info:
            st.markdown("### Binomial Distribution: $X \\sim \\text{Binomial}(n, p)$")
            st.write(
                "**What it represents:** The total number of successes $k$ in $n$ independent, identical "
                "Bernoulli trials, each having success probability $p$."
            )
            st.latex(r"P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}, \quad k \in \{0, 1, \dots, n\}")
            st.markdown(
                """
                **Parameters & Moments:**
                - **$n \\in \\mathbb{Z}^+$**: Fixed number of independent trials.
                - **$p \\in [0, 1]$**: Probability of success on each trial.
                - **$E[X] = np$**, $\\quad \\text{Var}(X) = np(1 - p)$
                """
            )
            render_callout(
                "Real-World Example",
                "Counting how many out of $n = 20$ patients respond positively to a treatment when each independent patient has recovery probability $p = 0.70$.",
                kind="info",
            )

        with col_ctrl:
            bc1, bc2 = st.columns(2)
            with bc1:
                n = st.slider("Number of Trials (n)", 1, 80, 20, 1, key="binom_n")
            with bc2:
                p = st.slider("Success Probability (p)", 0.0, 1.0, 0.40, 0.01, key="binom_p")

            res = evaluate_binomial(n, p)
            m1, m2, m3 = st.columns(3)
            m1.metric("Expected Value E[X]", f"{res['mean']:.3f}")
            m2.metric("Variance Var(X)", f"{res['variance']:.3f}")
            m3.metric("Std Dev σ", f"{res['std']:.3f}")

            vals = res["cdf"] if show_cdf else res["pmf"]
            ylabel = "CDF F(k) = P(X ≤ k)" if show_cdf else "PMF P(X = k)"
            st.plotly_chart(
                plot_discrete_distribution(
                    res["x"],
                    vals,
                    title=f"Binomial(n = {n}, p = {p:.2f}) — {ylabel}",
                    yaxis_title=ylabel,
                    mean_val=res["mean"],
                ),
                use_container_width=True,
            )

    # -----------------------------------------------------------------------
    # 3. Normal Distribution
    # -----------------------------------------------------------------------
    elif dist_choice == "Normal Distribution":
        col_info, col_ctrl = st.columns([1.05, 1.25], gap="large")
        with col_info:
            st.markdown("### Normal (Gaussian) Distribution: $X \\sim \\mathcal{N}(\\mu, \\sigma^2)$")
            st.write(
                "**What it represents:** A symmetric, bell-shaped continuous distribution describing many natural "
                "measurements and—via the Central Limit Theorem—the limiting distribution of sample means."
            )
            st.latex(r"f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right), \quad x \in \mathbb{R}")
            st.markdown(
                """
                **Parameters & Moments:**
                - **$\\mu \\in \\mathbb{R}$**: Mean (center and peak of the symmetric bell curve).
                - **$\\sigma > 0$**: Standard deviation (controls horizontal spread).
                - **$E[X] = \\mu$**, $\\quad \\text{Var}(X) = \\sigma^2$
                """
            )
            render_callout(
                "Real-World Example",
                "Standardized exam scores ($\\mu = 75, \\sigma = 10$) or precision manufacturing errors around a target specification.",
                kind="info",
            )

        with col_ctrl:
            nc1, nc2 = st.columns(2)
            with nc1:
                mu = st.slider("Mean (μ)", -20.0, 100.0, 0.0, 0.5, key="norm_mu")
            with nc2:
                sigma = st.slider("Standard Deviation (σ)", 0.2, 20.0, 1.0, 0.1, key="norm_sigma")

            shade_on = st.checkbox("Compute & shade interval probability P(a ≤ X ≤ b)", value=True)
            a_val = b_val = None
            if shade_on:
                sc1, sc2 = st.columns(2)
                with sc1:
                    a_val = st.number_input("Lower bound a", value=float(mu - sigma), step=0.5, key="norm_a")
                with sc2:
                    b_val = st.number_input("Upper bound b", value=float(mu + sigma), step=0.5, key="norm_b")

            try:
                res = evaluate_normal(mu=mu, sigma=sigma, a=a_val, b=b_val)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Mean E[X]", f"{res['mean']:.3f}")
                m2.metric("Variance σ²", f"{res['variance']:.3f}")
                m3.metric("Std Dev σ", f"{res['std']:.3f}")
                m4.metric(
                    "P(a ≤ X ≤ b)",
                    f"{res['interval_prob']:.4f}" if res["interval_prob"] is not None else "—",
                )

                vals = res["cdf"] if show_cdf else res["pdf"]
                ylabel = "CDF F(x) = P(X ≤ x)" if show_cdf else "PDF f(x)"
                st.plotly_chart(
                    plot_continuous_distribution(
                        res["x"],
                        vals,
                        title=f"Normal(μ = {mu:.1f}, σ = {sigma:.1f}) — {ylabel}",
                        yaxis_title=ylabel,
                        mean_val=res["mean"],
                        shade_range=(a_val, b_val) if (shade_on and not show_cdf and a_val is not None and b_val is not None) else None,
                        pdf_for_shade=res["pdf"],
                    ),
                    use_container_width=True,
                )
            except ValueError as exc:
                st.error(str(exc))

    # -----------------------------------------------------------------------
    # 4. Poisson Distribution
    # -----------------------------------------------------------------------
    elif dist_choice == "Poisson Distribution":
        col_info, col_ctrl = st.columns([1.05, 1.25], gap="large")
        with col_info:
            st.markdown("### Poisson Distribution: $X \\sim \\text{Poisson}(\\lambda)$")
            st.write(
                "**What it represents:** The count of independent events occurring within a fixed interval of time "
                "or space when events happen at a constant average rate $\\lambda$."
            )
            st.latex(r"P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}, \quad k \in \{0, 1, 2, \dots\}")
            st.markdown(
                """
                **Parameters & Moments:**
                - **$\\lambda > 0$**: Expected rate (average number of occurrences per interval).
                - **$E[X] = \\lambda$**, $\\quad \\text{Var}(X) = \\lambda$
                """
            )
            render_callout(
                "Real-World Example",
                "Number of support tickets arriving at a help desk per hour ($\\lambda = 4.5$), or radioactive decays recorded per second.",
                kind="info",
            )

        with col_ctrl:
            lam = st.slider("Rate Parameter (λ)", 0.2, 30.0, 4.5, 0.1, key="pois_lam")
            res = evaluate_poisson(lam)
            m1, m2, m3 = st.columns(3)
            m1.metric("Expected Value E[X]", f"{res['mean']:.3f}")
            m2.metric("Variance Var(X)", f"{res['variance']:.3f}")
            m3.metric("Std Dev σ", f"{res['std']:.3f}")

            vals = res["cdf"] if show_cdf else res["pmf"]
            ylabel = "CDF F(k) = P(X ≤ k)" if show_cdf else "PMF P(X = k)"
            st.plotly_chart(
                plot_discrete_distribution(
                    res["x"],
                    vals,
                    title=f"Poisson(λ = {lam:.1f}) — {ylabel}",
                    yaxis_title=ylabel,
                    mean_val=res["mean"],
                ),
                use_container_width=True,
            )

    # -----------------------------------------------------------------------
    # 5. Uniform Distribution
    # -----------------------------------------------------------------------
    elif dist_choice == "Uniform Distribution":
        col_info, col_ctrl = st.columns([1.05, 1.25], gap="large")
        with col_info:
            st.markdown("### Continuous Uniform Distribution: $X \\sim \\text{Uniform}(a, b)$")
            st.write(
                "**What it represents:** A continuous random variable equally likely to fall anywhere inside the "
                "interval $[a, b]$, having constant probability density across $[a, b]$ and zero outside."
            )
            st.latex(r"f(x) = \begin{cases} \frac{1}{b - a}, & a \le x \le b \\ 0, & \text{otherwise} \end{cases}")
            st.markdown(
                """
                **Parameters & Moments:**
                - **$a$**: Minimum (lower endpoint of support).
                - **$b$**: Maximum (upper endpoint of support, $b > a$).
                - **$E[X] = \\frac{a + b}{2}$**, $\\quad \\text{Var}(X) = \\frac{(b - a)^2}{12}$
                """
            )
            render_callout(
                "Real-World Example",
                "Waiting time for a shuttle that arrives strictly every 15 minutes when you arrive at a random instant: $X \\sim \\text{Uniform}(0, 15)$.",
                kind="info",
            )

        with col_ctrl:
            uc1, uc2 = st.columns(2)
            with uc1:
                a_unif = st.number_input("Lower Bound (a)", value=2.0, step=0.5, key="unif_a")
            with uc2:
                b_unif = st.number_input("Upper Bound (b)", value=10.0, step=0.5, key="unif_b")

            try:
                res = evaluate_uniform(a=a_unif, b=b_unif)
                m1, m2, m3 = st.columns(3)
                m1.metric("Expected Value E[X]", f"{res['mean']:.3f}")
                m2.metric("Variance Var(X)", f"{res['variance']:.3f}")
                m3.metric("Std Dev σ", f"{res['std']:.3f}")

                vals = res["cdf"] if show_cdf else res["pdf"]
                ylabel = "CDF F(x) = P(X ≤ x)" if show_cdf else "PDF f(x)"
                st.plotly_chart(
                    plot_continuous_distribution(
                        res["x"],
                        vals,
                        title=f"Uniform(a = {a_unif:.2f}, b = {b_unif:.2f}) — {ylabel}",
                        yaxis_title=ylabel,
                        mean_val=res["mean"],
                    ),
                    use_container_width=True,
                )
            except ValueError as exc:
                st.error(str(exc))

    # Summary Reference Table
    with st.expander("Quick Reference Comparison Table"):
        ref_df = pd.DataFrame(
            [
                {"Distribution": "Bernoulli(p)", "Type": "Discrete", "Support": "{0, 1}", "E[X]": "p", "Var(X)": "p(1 − p)"},
                {"Distribution": "Binomial(n, p)", "Type": "Discrete", "Support": "{0, …, n}", "E[X]": "np", "Var(X)": "np(1 − p)"},
                {"Distribution": "Poisson(λ)", "Type": "Discrete", "Support": "{0, 1, 2, …}", "E[X]": "λ", "Var(X)": "λ"},
                {"Distribution": "Normal(μ, σ²)", "Type": "Continuous", "Support": "(-∞, ∞)", "E[X]": "μ", "Var(X)": "σ²"},
                {"Distribution": "Uniform(a, b)", "Type": "Continuous", "Support": "[a, b]", "E[X]": "(a + b) / 2", "Var(X)": "(b − a)² / 12"},
            ]
        )
        st.dataframe(ref_df, use_container_width=True, hide_index=True)

with tab_teach:
    render_teach_mode(TEACH_CONCEPTS["distributions"])
