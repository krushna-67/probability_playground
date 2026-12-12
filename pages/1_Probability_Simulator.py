"""Module A: Probability Simulator (Coins, Dice, Conditional Probability, Bayes' Theorem, LLN)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.probability import (
    calculate_bayes_theorem,
    calculate_conditional_probability,
    simulate_coin_tosses,
    simulate_dice_rolls,
    simulate_law_of_large_numbers,
)
from utils.teach_content import TEACH_CONCEPTS
from utils.teach_mode import render_teach_mode
from utils.ui import apply_custom_theme, render_callout, render_page_header, render_sidebar_brand
from utils.visualizations import (
    plot_bayes_natural_frequency,
    plot_coin_comparison,
    plot_coin_convergence,
    plot_conditional_probability,
    plot_dice_distribution,
    plot_lln_paths,
)

st.set_page_config(
    page_title="Probability Simulator | StatsLab",
    page_icon="🎲",
    layout="wide",
)

apply_custom_theme()
render_sidebar_brand()

render_page_header(
    title="Module A: Probability Simulator",
    subtitle="Experiment with random trials, conditional probability, Bayesian updating, and the Law of Large Numbers.",
    badge="Probability Foundations",
)

tab_coin, tab_dice, tab_cond, tab_bayes, tab_lln, tab_teach = st.tabs(
    [
        "Coin Toss",
        "Dice Roll",
        "Conditional Probability",
        "Bayes' Theorem",
        "Law of Large Numbers",
        "Teach Mode",
    ]
)

# ---------------------------------------------------------------------------
# 1. Coin Toss Simulator
# ---------------------------------------------------------------------------
with tab_coin:
    st.markdown("### Coin Toss Simulator")
    st.write(
        "Simulate between **1 and 100,000** coin tosses to compare experimental relative frequencies "
        "against theoretical probabilities and observe long-run convergence."
    )

    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    with c1:
        n_tosses = st.slider(
            "Number of Tosses",
            min_value=1,
            max_value=100_000,
            value=2000,
            step=1,
            key="coin_n_tosses",
        )
    with c2:
        p_heads = st.number_input(
            "Theoretical P(Heads)",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.05,
            format="%.2f",
            help="Default is 0.50 for a fair coin.",
        )
    with c3:
        use_seed_coin = st.checkbox("Use fixed random seed", value=True, key="coin_use_seed")
        seed_coin = (
            int(st.number_input("Seed", min_value=0, max_value=999999, value=42, key="coin_seed"))
            if use_seed_coin
            else None
        )

    coin_res = simulate_coin_tosses(n_tosses=n_tosses, p_heads=p_heads, seed=seed_coin)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Heads Count", f"{coin_res['heads_count']:,}", f"Tails: {coin_res['tails_count']:,}")
    m2.metric("Experimental P(Heads)", f"{coin_res['p_heads_exp']:.4f}")
    m3.metric("Theoretical P(Heads)", f"{coin_res['p_heads_theo']:.4f}")
    m4.metric("Absolute Error |p̂ − p|", f"{coin_res['abs_error']:.4f}")

    g1, g2 = st.columns([1.4, 1.0])
    with g1:
        st.plotly_chart(plot_coin_convergence(coin_res), use_container_width=True)
    with g2:
        st.plotly_chart(plot_coin_comparison(coin_res), use_container_width=True)

# ---------------------------------------------------------------------------
# 2. Dice Roll Simulator
# ---------------------------------------------------------------------------
with tab_dice:
    st.markdown("### Dice Roll Simulator")
    st.write("Roll a fair die repeatedly to compare the empirical frequency distribution with the uniform theoretical probability $1/k$.")

    d1, d2, d3 = st.columns([1.4, 1.0, 1.0])
    with d1:
        n_rolls = st.slider(
            "Number of Dice Rolls",
            min_value=1,
            max_value=100_000,
            value=3000,
            step=1,
            key="dice_n_rolls",
        )
    with d2:
        n_sides = st.selectbox("Die Sides", options=[4, 6, 8, 10, 12, 20], index=1)
    with d3:
        use_seed_dice = st.checkbox("Use fixed random seed", value=True, key="dice_use_seed")
        seed_dice = (
            int(st.number_input("Seed", min_value=0, max_value=999999, value=42, key="dice_seed"))
            if use_seed_dice
            else None
        )

    dice_res = simulate_dice_rolls(n_rolls=n_rolls, n_sides=n_sides, seed=seed_dice)

    dm1, dm2, dm3, dm4 = st.columns(4)
    dm1.metric("Total Rolls", f"{dice_res['n_rolls']:,}")
    dm2.metric("Theoretical P(Face)", f"{1 / n_sides:.4f}", f"1/{n_sides}")
    dm3.metric("Observed Sample Mean", f"{dice_res['sample_mean']:.3f}", f"Theo: {dice_res['theoretical_mean']:.2f}")
    dm4.metric("Max |p̂ − p|", f"{dice_res['max_abs_deviation']:.4f}")

    st.plotly_chart(plot_dice_distribution(dice_res), use_container_width=True)

    freq_df = pd.DataFrame(
        {
            "Face": dice_res["faces"],
            "Observed Count": dice_res["counts"],
            "Expected Count": dice_res["expected_counts"].round(2),
            "Experimental Prob": dice_res["exp_probs"].round(4),
            "Theoretical Prob": dice_res["theo_probs"].round(4),
        }
    )
    st.dataframe(freq_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 3. Conditional Probability
# ---------------------------------------------------------------------------
with tab_cond:
    st.markdown("### Conditional Probability: $P(A \\mid B)$")
    st.write(
        "Conditional probability measures how the probability of event $A$ updates once we know event $B$ occurred: "
        "$P(A \\mid B) = \\frac{P(A \\cap B)}{P(B)}$. When $A$ and $B$ are **independent**, $P(A \\mid B) = P(A)$."
    )

    preset = st.selectbox(
        "Choose an interactive scenario or customize your own:",
        options=[
            "Custom Probabilities",
            "Standard Deck: A = Queen, B = Face Card (Dependent)",
            "Two Fair Coins: A = 2nd is Heads, B = 1st is Heads (Independent)",
            "Medical Screening: A = Disease, B = Risk Factor (Positive Dependence)",
            "Mutually Exclusive Events: A and B cannot co-occur (Strongly Dependent)",
        ],
    )

    defaults = {
        "Custom Probabilities": (0.30, 0.40, 0.18),
        "Standard Deck: A = Queen, B = Face Card (Dependent)": (4 / 52, 12 / 52, 4 / 52),
        "Two Fair Coins: A = 2nd is Heads, B = 1st is Heads (Independent)": (0.50, 0.50, 0.25),
        "Medical Screening: A = Disease, B = Risk Factor (Positive Dependence)": (0.10, 0.25, 0.08),
        "Mutually Exclusive Events: A and B cannot co-occur (Strongly Dependent)": (0.30, 0.40, 0.00),
    }
    def_a, def_b, def_ab = defaults[preset]

    cp1, cp2, cp3 = st.columns(3)
    with cp1:
        p_a = st.slider("Prior Probability P(A)", 0.01, 1.00, float(round(def_a, 4)), 0.01)
    with cp2:
        p_b = st.slider("Conditioning Event P(B)", 0.01, 1.00, float(round(def_b, 4)), 0.01)

    low_bound = round(max(0.0, p_a + p_b - 1.0), 4)
    high_bound = round(min(p_a, p_b), 4)
    clamped_ab = min(max(float(round(def_ab, 4)), low_bound), high_bound)
    with cp3:
        if abs(high_bound - low_bound) < 1e-6:
            p_ab = low_bound
            st.info(f"P(A ∩ B) is uniquely determined as {p_ab:.4f}")
        else:
            p_ab = st.slider(
                f"Joint Probability P(A ∩ B)  [valid: {low_bound:.2f}–{high_bound:.2f}]",
                min_value=float(low_bound),
                max_value=float(high_bound),
                value=float(clamped_ab),
                step=0.01,
            )

    try:
        cond_res = calculate_conditional_probability(p_a, p_b, p_ab)
        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric("Conditional P(A | B)", f"{cond_res['p_a_given_b']:.4f}")
        cm2.metric("Prior P(A)", f"{cond_res['p_a']:.4f}")
        cm3.metric("If Independent: P(A)P(B)", f"{cond_res['p_independent_product']:.4f}")
        cm4.metric(
            "Independence Check",
            "Independent" if cond_res["is_independent"] else "Dependent",
            f"Δ = {cond_res['difference_from_prior']:+.4f}",
        )

        st.latex(
            rf"P(A \mid B) = \frac{{P(A \cap B)}}{{P(B)}} = \frac{{{cond_res['p_a_and_b']:.4f}}}{{{cond_res['p_b']:.4f}}} = {cond_res['p_a_given_b']:.4f}"
        )

        if cond_res["is_independent"]:
            render_callout(
                "Independent Events",
                f"Because P(A ∩ B) = P(A)·P(B) = {cond_res['p_independent_product']:.4f}, conditioning on B does not change the probability of A: P(A | B) = P(A) = {cond_res['p_a']:.4f}.",
                kind="success",
            )
        else:
            direction = "increases" if cond_res["difference_from_prior"] > 0 else "decreases"
            render_callout(
                "Dependent Events",
                f"Knowing B occurred {direction} the probability of A from {cond_res['p_a']:.4f} to {cond_res['p_a_given_b']:.4f}. "
                f"Under independence, P(A ∩ B) would equal {cond_res['p_independent_product']:.4f}, not {cond_res['p_a_and_b']:.4f}.",
                kind="info",
            )

        st.plotly_chart(plot_conditional_probability(cond_res), use_container_width=True)
    except ValueError as exc:
        st.error(str(exc))

# ---------------------------------------------------------------------------
# 4. Bayes' Theorem
# ---------------------------------------------------------------------------
with tab_bayes:
    st.markdown("### Bayes' Theorem & Medical Screening Example")
    st.write(
        "Compute the posterior probability $P(D \\mid +)$ after observing a positive diagnostic test result, "
        "accounting for baseline prevalence (prior), test sensitivity, and the false positive rate."
    )

    bayes_preset = st.selectbox(
        "Load a practical scenario:",
        options=[
            "Rare Disease Screening (1% prevalence, 95% sensitivity, 5% FPR)",
            "Moderate Prevalence Flu Clinic (15% prevalence, 90% sensitivity, 8% FPR)",
            "High-Specificity Confirmatory Test (5% prevalence, 98% sensitivity, 0.5% FPR)",
        ],
    )
    bayes_defaults = {
        "Rare Disease Screening (1% prevalence, 95% sensitivity, 5% FPR)": (0.01, 0.95, 0.05),
        "Moderate Prevalence Flu Clinic (15% prevalence, 90% sensitivity, 8% FPR)": (0.15, 0.90, 0.08),
        "High-Specificity Confirmatory Test (5% prevalence, 98% sensitivity, 0.5% FPR)": (0.05, 0.98, 0.005),
    }
    b_prior_def, b_sens_def, b_fpr_def = bayes_defaults[bayes_preset]

    b1, b2, b3 = st.columns(3)
    with b1:
        prior = st.number_input(
            "Prior Probability P(D)",
            min_value=0.0001,
            max_value=0.9999,
            value=float(b_prior_def),
            step=0.005,
            format="%.4f",
        )
    with b2:
        sensitivity = st.number_input(
            "Sensitivity P(+ | D)",
            min_value=0.0000,
            max_value=1.0000,
            value=float(b_sens_def),
            step=0.01,
            format="%.4f",
        )
    with b3:
        fpr = st.number_input(
            "False Positive Rate P(+ | ¬D)",
            min_value=0.0000,
            max_value=1.0000,
            value=float(b_fpr_def),
            step=0.005,
            format="%.4f",
        )

    try:
        bayes_res = calculate_bayes_theorem(prior=prior, sensitivity=sensitivity, false_positive_rate=fpr)

        bm1, bm2, bm3, bm4 = st.columns(4)
        bm1.metric("Posterior P(D | +)", f"{bayes_res['posterior'] * 100:.2f}%", f"{bayes_res['posterior']:.4f}")
        bm2.metric("Total Positive Rate P(+)", f"{bayes_res['p_evidence'] * 100:.2f}%")
        bm3.metric("Specificity P(− | ¬D)", f"{bayes_res['specificity'] * 100:.2f}%")
        neg_post = bayes_res["posterior_given_negative"]
        bm4.metric(
            "False Omission P(D | −)",
            f"{neg_post * 100:.3f}%" if neg_post is not None else "N/A",
        )

        st.markdown("#### Step-by-Step Calculation")
        st.latex(
            rf"""
            \begin{{aligned}}
            P(\neg D) &= 1 - P(D) = 1 - {bayes_res['prior']:.4f} = {bayes_res['p_not_h']:.4f} \\
            P(+ \cap D) &= P(+ \mid D)\,P(D) = {bayes_res['sensitivity']:.4f} \times {bayes_res['prior']:.4f} = {bayes_res['true_positive_joint']:.6f} \\
            P(+ \cap \neg D) &= P(+ \mid \neg D)\,P(\neg D) = {bayes_res['false_positive_rate']:.4f} \times {bayes_res['p_not_h']:.4f} = {bayes_res['false_positive_joint']:.6f} \\
            P(+) &= P(+ \cap D) + P(+ \cap \neg D) = {bayes_res['p_evidence']:.6f} \\
            P(D \mid +) &= \frac{{P(+ \cap D)}}{{P(+)}} = \frac{{{bayes_res['true_positive_joint']:.6f}}}{{{bayes_res['p_evidence']:.6f}}} = {bayes_res['posterior']:.4f} \; ({bayes_res['posterior'] * 100:.2f}\%)
            \end{{aligned}}
            """
        )

        st.plotly_chart(plot_bayes_natural_frequency(bayes_res, population_size=1000), use_container_width=True)

        with st.expander("Assumptions in this Medical Testing Model", expanded=True):
            st.markdown(
                """
                - **Representative random individual:** Before testing, the patient's probability equals the population prevalence $P(D)$ (no prior symptoms or targeted selection).
                - **Constant test accuracy:** Sensitivity $P(+ \\mid D)$ and false positive rate $P(+ \\mid \\neg D)$ do not vary by disease severity or patient subgroup.
                - **Binary outcome:** Test results are strictly positive ($+$) or negative ($-$) with no inconclusive results.
                """
            )
    except ValueError as exc:
        st.error(str(exc))

# ---------------------------------------------------------------------------
# 5. Law of Large Numbers
# ---------------------------------------------------------------------------
with tab_lln:
    st.markdown("### Law of Large Numbers (LLN)")
    st.write(
        "Run repeated i.i.d. random experiments and watch the running sample average $\\bar{X}_n$ converge "
        "toward the theoretical expected value $E[X]$ as $n$ increases."
    )

    exp_label_map = {
        "Fair Coin (Bernoulli 0.5)": "fair_coin",
        "Biased Coin (Bernoulli p)": "biased_coin",
        "Fair 6-Sided Die": "fair_die",
        "Exponential (rate λ)": "exponential",
        "Continuous Uniform (a, b)": "uniform",
    }

    l1, l2, l3 = st.columns([1.2, 1.2, 0.8])
    with l1:
        exp_choice = st.selectbox("Random Experiment", list(exp_label_map.keys()))
    with l2:
        n_trials_lln = st.slider("Number of Trials (n)", 50, 100_000, 5000, step=50, key="lln_trials")
    with l3:
        n_paths_lln = st.slider("Simulation Paths", 1, 8, 3, key="lln_paths")

    exp_key = exp_label_map[exp_choice]
    lln_params: dict[str, float] = {}
    if exp_key == "biased_coin":
        lln_params["p"] = st.slider("Success Probability p", 0.05, 0.95, 0.70, 0.05, key="lln_p")
    elif exp_key == "exponential":
        lln_params["lam"] = st.slider("Rate Parameter λ", 0.2, 5.0, 1.0, 0.1, key="lln_lam")
    elif exp_key == "uniform":
        ua, ub = st.columns(2)
        with ua:
            a_val = st.number_input("Lower bound a", value=0.0, step=1.0, key="lln_a")
        with ub:
            b_val = st.number_input("Upper bound b", value=10.0, step=1.0, key="lln_b")
        lln_params["a"] = a_val
        lln_params["b"] = b_val

    use_seed_lln = st.checkbox("Use fixed random seed", value=True, key="lln_use_seed")
    seed_lln = (
        int(st.number_input("Seed", min_value=0, max_value=999999, value=123, key="lln_seed"))
        if use_seed_lln
        else None
    )

    try:
        lln_res = simulate_law_of_large_numbers(
            experiment=exp_key,
            n_trials=n_trials_lln,
            params=lln_params,
            n_paths=n_paths_lln,
            seed=seed_lln,
        )

        lm1, lm2, lm3, lm4 = st.columns(4)
        lm1.metric("Theoretical E[X]", f"{lln_res['expected_value']:.4f}")
        lm2.metric("Run 1 Final Mean", f"{lln_res['final_means'][0]:.4f}")
        lm3.metric("Run 1 |x̄ − E[X]|", f"{lln_res['abs_error']:.4f}")
        lm4.metric("Single-Trial Var(X)", f"{lln_res['variance']:.4f}")

        st.plotly_chart(plot_lln_paths(lln_res), use_container_width=True)
    except ValueError as exc:
        st.error(str(exc))

# ---------------------------------------------------------------------------
# 6. Teach Mode
# ---------------------------------------------------------------------------
with tab_teach:
    teach_topic = st.selectbox(
        "Select a Probability concept to study:",
        options=[
            ("relative_frequency", "1. Experimental vs. Theoretical Probability"),
            ("conditional_probability", "2. Conditional Probability & Independence"),
            ("bayes_theorem", "3. Bayes' Theorem"),
            ("law_of_large_numbers", "4. Law of Large Numbers (LLN)"),
        ],
        format_func=lambda item: item[1],
    )
    render_teach_mode(TEACH_CONCEPTS[teach_topic[0]])
