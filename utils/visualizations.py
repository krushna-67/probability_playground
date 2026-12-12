"""Reusable Plotly visualization builders for StatsLab."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

NAVY = "#0F172A"
ROYAL = "#1E3A8A"
BLUE = "#2563EB"
LIGHT_BLUE = "#60A5FA"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
GRID_COLOR = "#E2E8F0"


def _apply_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    height: int = 420,
) -> go.Figure:
    """Apply uniform clean academic styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=NAVY)),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=NAVY),
        margin=dict(l=55, r=25, t=55, b=50),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.85)",
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    return fig


def plot_coin_convergence(sim_result: dict[str, Any]) -> go.Figure:
    """Plot cumulative proportion of heads vs theoretical probability."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sim_result["trials"],
            y=sim_result["running_proportion"],
            mode="lines",
            name="Experimental P(Heads)",
            line=dict(color=BLUE, width=2.2),
        )
    )
    fig.add_hline(
        y=sim_result["p_heads_theo"],
        line_dash="dash",
        line_color=CRIMSON,
        line_width=2,
        annotation_text=f"Theoretical p = {sim_result['p_heads_theo']:.3f}",
        annotation_position="top right",
    )
    _apply_layout(
        fig,
        title="Convergence of Observed Heads Proportion",
        xaxis_title="Number of Tosses (n)",
        yaxis_title="Cumulative Proportion of Heads",
    )
    fig.update_yaxes(range=[0.0, 1.0])
    return fig


def plot_coin_comparison(sim_result: dict[str, Any]) -> go.Figure:
    """Plot experimental vs theoretical probabilities for Heads and Tails."""
    outcomes = ["Heads", "Tails"]
    exp_vals = [sim_result["p_heads_exp"], sim_result["p_tails_exp"]]
    theo_vals = [sim_result["p_heads_theo"], sim_result["p_tails_theo"]]
    fig = go.Figure(
        data=[
            go.Bar(name="Experimental", x=outcomes, y=exp_vals, marker_color=BLUE),
            go.Bar(name="Theoretical", x=outcomes, y=theo_vals, marker_color="#94A3B8"),
        ]
    )
    fig.update_layout(barmode="group")
    _apply_layout(
        fig,
        title="Experimental vs. Theoretical Probabilities",
        xaxis_title="Outcome",
        yaxis_title="Probability",
        height=380,
    )
    fig.update_yaxes(range=[0.0, 1.0])
    return fig


def plot_dice_distribution(sim_result: dict[str, Any]) -> go.Figure:
    """Plot die roll probability distribution vs theoretical uniform probability."""
    faces = [str(f) for f in sim_result["faces"]]
    theo_p = float(sim_result["theo_probs"][0])
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=faces,
            y=sim_result["exp_probs"],
            name="Experimental Probability",
            marker_color=BLUE,
            customdata=sim_result["counts"],
            hovertemplate="Face %{x}<br>Prob: %{y:.4f}<br>Count: %{customdata}<extra></extra>",
        )
    )
    fig.add_hline(
        y=theo_p,
        line_dash="dash",
        line_color=CRIMSON,
        line_width=2,
        annotation_text=f"Theoretical = 1/{sim_result['n_sides']} ({theo_p:.4f})",
        annotation_position="top right",
    )
    _apply_layout(
        fig,
        title=f"Die Roll Outcome Distribution (n = {sim_result['n_rolls']:,})",
        xaxis_title="Die Face",
        yaxis_title="Relative Frequency (Probability)",
    )
    fig.update_yaxes(range=[0.0, max(float(np.max(sim_result["exp_probs"])) * 1.25, theo_p * 1.5)])
    return fig


def plot_conditional_probability(cond_res: dict[str, Any]) -> go.Figure:
    """Compare prior P(A), conditional P(A|B), and joint P(A ∩ B)."""
    labels = ["Prior P(A)", "Conditional P(A | B)", "Joint P(A ∩ B)"]
    values = [cond_res["p_a"], cond_res["p_a_given_b"], cond_res["p_a_and_b"]]
    colors = ["#64748B", BLUE, TEAL]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"{v:.4f}" for v in values],
            textposition="outside",
        )
    )
    _apply_layout(
        fig,
        title="How Conditioning on B Shifts the Probability of A",
        xaxis_title="Probability Quantity",
        yaxis_title="Probability",
        height=380,
    )
    fig.update_yaxes(range=[0.0, 1.12])
    return fig


def plot_bayes_natural_frequency(bayes_res: dict[str, Any], population_size: int = 1000) -> go.Figure:
    """Visualize Bayes' theorem breakdown in natural frequencies for a cohort."""
    tp = bayes_res["true_positive_joint"] * population_size
    fp = bayes_res["false_positive_joint"] * population_size
    fn = bayes_res["false_negative_joint"] * population_size
    tn = bayes_res["true_negative_joint"] * population_size

    categories = [
        "True Positives<br>(H & +)",
        "False Positives<br>(¬H & +)",
        "False Negatives<br>(H & −)",
        "True Negatives<br>(¬H & −)",
    ]
    counts = [tp, fp, fn, tn]
    colors = [TEAL, AMBER, CRIMSON, "#94A3B8"]

    fig = go.Figure(
        go.Bar(
            x=categories,
            y=counts,
            marker_color=colors,
            text=[f"{c:.1f}" for c in counts],
            textposition="outside",
        )
    )
    _apply_layout(
        fig,
        title=f"Expected Case Breakdown per {population_size:,} Individuals",
        xaxis_title="Diagnostic Outcome",
        yaxis_title=f"Expected Count (out of {population_size:,})",
        height=400,
    )
    fig.update_yaxes(range=[0, max(counts) * 1.18 if max(counts) > 0 else 10])
    return fig


def plot_lln_paths(lln_res: dict[str, Any]) -> go.Figure:
    """Plot one or more running sample-average trajectories converging to E[X]."""
    fig = go.Figure()
    palette = [BLUE, TEAL, ROYAL, "#6366F1", "#0284C7", "#0F766E", "#4338CA", "#1D4ED8", "#0369A1", "#334155"]
    trials = lln_res["trials"]
    for idx, path in enumerate(lln_res["paths"]):
        fig.add_trace(
            go.Scatter(
                x=trials,
                y=path,
                mode="lines",
                name=f"Run {idx + 1}",
                line=dict(color=palette[idx % len(palette)], width=2.0),
                opacity=0.88,
            )
        )
    fig.add_hline(
        y=lln_res["expected_value"],
        line_dash="dash",
        line_color=CRIMSON,
        line_width=2.2,
        annotation_text=f"Expected Value μ = {lln_res['expected_value']:.4f}",
        annotation_position="top right",
    )
    _apply_layout(
        fig,
        title="Law of Large Numbers: Convergence of Sample Mean to E[X]",
        xaxis_title="Number of Trials (n)",
        yaxis_title="Running Sample Mean",
    )
    return fig


def plot_discrete_distribution(
    x: np.ndarray,
    values: np.ndarray,
    title: str,
    yaxis_title: str,
    mean_val: float,
) -> go.Figure:
    """Plot a discrete PMF or CDF bar chart with an expected-value marker."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x,
            y=values,
            marker_color=BLUE,
            name=yaxis_title,
            hovertemplate="k = %{x}<br>Value = %{y:.5f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color=CRIMSON,
        line_width=2,
        annotation_text=f"E[X] = {mean_val:.3f}",
        annotation_position="top right",
    )
    _apply_layout(fig, title=title, xaxis_title="Outcome (k)", yaxis_title=yaxis_title)
    return fig


def plot_continuous_distribution(
    x: np.ndarray,
    values: np.ndarray,
    title: str,
    yaxis_title: str,
    mean_val: float,
    shade_range: tuple[float, float] | None = None,
    pdf_for_shade: np.ndarray | None = None,
) -> go.Figure:
    """Plot a continuous PDF or CDF curve with optional shaded probability interval."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=values,
            mode="lines",
            name=yaxis_title,
            line=dict(color=ROYAL, width=2.6),
            fill="tozeroy" if shade_range is None else None,
            fillcolor="rgba(37, 99, 235, 0.12)" if shade_range is None else None,
        )
    )
    if shade_range is not None and pdf_for_shade is not None:
        a, b = shade_range
        mask = (x >= a) & (x <= b)
        if np.any(mask):
            fig.add_trace(
                go.Scatter(
                    x=x[mask],
                    y=pdf_for_shade[mask],
                    mode="lines",
                    line=dict(width=0),
                    fill="tozeroy",
                    fillcolor="rgba(37, 99, 235, 0.28)",
                    name=f"P({a:.2f} ≤ X ≤ {b:.2f})",
                )
            )
    fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color=CRIMSON,
        line_width=2,
        annotation_text=f"E[X] = {mean_val:.3f}",
        annotation_position="top right",
    )
    _apply_layout(fig, title=title, xaxis_title="x", yaxis_title=yaxis_title)
    return fig


def plot_clt_population(clt_res: dict[str, Any]) -> go.Figure:
    """Plot the original population distribution alongside its theoretical shape."""
    fig = go.Figure()
    if clt_res["is_discrete"]:
        vals, counts = np.unique(clt_res["population_draws"], return_counts=True)
        probs = counts / len(clt_res["population_draws"])
        fig.add_trace(
            go.Bar(
                x=vals,
                y=probs,
                name="Sampled Population",
                marker_color="rgba(37, 99, 235, 0.55)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=clt_res["pop_x_grid"],
                y=clt_res["pop_density"],
                mode="markers+lines",
                name="Theoretical PMF",
                line=dict(color=NAVY, width=2),
                marker=dict(size=7, color=NAVY),
            )
        )
        yaxis_title = "Probability"
    else:
        fig.add_trace(
            go.Histogram(
                x=clt_res["population_draws"],
                histnorm="probability density",
                nbinsx=40,
                name="Population Histogram",
                marker_color="rgba(37, 99, 235, 0.45)",
                marker_line=dict(color="#FFFFFF", width=0.6),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=clt_res["pop_x_grid"],
                y=clt_res["pop_density"],
                mode="lines",
                name="Theoretical PDF",
                line=dict(color=NAVY, width=2.5),
            )
        )
        yaxis_title = "Density"

    fig.add_vline(
        x=clt_res["pop_mean_theo"],
        line_dash="dash",
        line_color=CRIMSON,
        line_width=2,
        annotation_text=f"μ = {clt_res['pop_mean_theo']:.3f}",
        annotation_position="top right",
    )
    _apply_layout(
        fig,
        title=f"Original Population Distribution ({clt_res['distribution']})",
        xaxis_title="Value (X)",
        yaxis_title=yaxis_title,
        height=400,
    )
    return fig


def plot_clt_sampling(clt_res: dict[str, Any]) -> go.Figure:
    """Plot the sampling distribution of sample means overlaid with the theoretical Normal curve."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=clt_res["sample_means"],
            histnorm="probability density",
            nbinsx=40,
            name="Simulated Sample Means",
            marker_color="rgba(13, 148, 136, 0.55)",
            marker_line=dict(color="#FFFFFF", width=0.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=clt_res["normal_x"],
            y=clt_res["normal_pdf"],
            mode="lines",
            name=f"Normal(μ={clt_res['pop_mean_theo']:.2f}, SE={clt_res['se_theo']:.3f})",
            line=dict(color=NAVY, width=2.8),
        )
    )
    fig.add_vline(
        x=clt_res["pop_mean_theo"],
        line_dash="dash",
        line_color=CRIMSON,
        line_width=2,
        annotation_text=f"μ = {clt_res['pop_mean_theo']:.3f}",
        annotation_position="top right",
    )
    _apply_layout(
        fig,
        title=f"Sampling Distribution of Sample Means (n = {clt_res['sample_size']}, {clt_res['n_samples']:,} samples)",
        xaxis_title="Sample Mean (x̄)",
        yaxis_title="Density",
        height=400,
    )
    return fig


def plot_histogram_and_box(series: pd.Series, col_name: str) -> tuple[go.Figure, go.Figure]:
    """Create separate clean histogram and horizontal box plot for a numeric column."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    hist_fig = go.Figure(
        go.Histogram(
            x=clean,
            nbinsx=30,
            marker_color=BLUE,
            marker_line=dict(color="#FFFFFF", width=0.8),
            name=col_name,
        )
    )
    mean_val = float(clean.mean())
    median_val = float(clean.median())
    hist_fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color=CRIMSON,
        annotation_text=f"Mean = {mean_val:.2f}",
        annotation_position="top right",
    )
    hist_fig.add_vline(
        x=median_val,
        line_dash="dot",
        line_color=TEAL,
        annotation_text=f"Median = {median_val:.2f}",
        annotation_position="top left",
    )
    _apply_layout(
        hist_fig,
        title=f"Distribution of {col_name}",
        xaxis_title=col_name,
        yaxis_title="Frequency",
        height=370,
    )

    box_fig = go.Figure(
        go.Box(
            x=clean,
            name=col_name,
            marker_color=ROYAL,
            boxmean="sd",
            orientation="h",
        )
    )
    _apply_layout(
        box_fig,
        title=f"Box Plot of {col_name} (Quartiles, IQR & Outliers)",
        xaxis_title=col_name,
        yaxis_title="",
        height=260,
    )
    return hist_fig, box_fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Plot an annotated Pearson correlation heatmap."""
    z = corr_matrix.to_numpy()
    labels = corr_matrix.columns.tolist()
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            zmin=-1.0,
            zmax=1.0,
            colorscale="RdBu",
            reversescale=True,
            text=np.round(z, 2),
            texttemplate="%{text}",
            colorbar=dict(title="Pearson r"),
        )
    )
    _apply_layout(
        fig,
        title="Pearson Correlation Matrix",
        xaxis_title="Variables",
        yaxis_title="Variables",
        height=430,
    )
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_scatter_pair(
    x: np.ndarray,
    y: np.ndarray,
    x_name: str,
    y_name: str,
    r_val: float,
) -> go.Figure:
    """Plot a scatter plot for correlation exploration."""
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker=dict(color=BLUE, size=8, opacity=0.75, line=dict(color=NAVY, width=0.6)),
            name="Observations",
        )
    )
    _apply_layout(
        fig,
        title=f"{y_name} vs. {x_name} (Pearson r = {r_val:.3f})",
        xaxis_title=x_name,
        yaxis_title=y_name,
        height=400,
    )
    fig.update_layout(hovermode="closest")
    return fig


def plot_confidence_interval(ci_res: dict[str, Any]) -> go.Figure:
    """Visualize a confidence interval around the sample mean."""
    mean_val = ci_res["sample_mean"]
    lower = ci_res["lower"]
    upper = ci_res["upper"]
    moe = ci_res["margin_of_error"]
    se = ci_res["standard_error"]

    x = np.linspace(mean_val - 4.0 * se, mean_val + 4.0 * se, 350)
    if ci_res["sigma_known"]:
        y = stats.norm.pdf(x, loc=mean_val, scale=se)
    else:
        y = stats.t.pdf((x - mean_val) / se, df=ci_res["df"]) / se

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name="Sampling Distribution",
            line=dict(color=ROYAL, width=2.2),
        )
    )
    mask = (x >= lower) & (x <= upper)
    fig.add_trace(
        go.Scatter(
            x=x[mask],
            y=y[mask],
            mode="lines",
            line=dict(width=0),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.25)",
            name=f"{ci_res['confidence_level'] * 100:.0f}% CI [{lower:.3f}, {upper:.3f}]",
        )
    )
    fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color=NAVY,
        annotation_text=f"x̄ = {mean_val:.3f} (±{moe:.3f})",
        annotation_position="top right",
    )
    _apply_layout(
        fig,
        title=f"{ci_res['confidence_level'] * 100:.1f}% Confidence Interval ({ci_res['method']})",
        xaxis_title="Estimated Mean",
        yaxis_title="Density",
        height=380,
    )
    return fig


def plot_hypothesis_test(test_res: dict[str, Any]) -> go.Figure:
    """Plot the t-distribution under H0, critical rejection regions, and observed t-statistic."""
    df = test_res["df"]
    t_obs = test_res["t_stat"]
    limit = max(4.2, abs(t_obs) + 1.0)
    x = np.linspace(-limit, limit, 500)
    y = stats.t.pdf(x, df=df)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name=f"t-distribution (df = {df})",
            line=dict(color=ROYAL, width=2.4),
        )
    )

    crit_low, crit_high = test_res["critical_region"]
    if crit_low is not None:
        mask_low = x <= crit_low
        if np.any(mask_low):
            fig.add_trace(
                go.Scatter(
                    x=x[mask_low],
                    y=y[mask_low],
                    mode="lines",
                    line=dict(width=0),
                    fill="tozeroy",
                    fillcolor="rgba(220, 38, 38, 0.28)",
                    name="Rejection Region",
                )
            )
    if crit_high is not None:
        mask_high = x >= crit_high
        if np.any(mask_high):
            fig.add_trace(
                go.Scatter(
                    x=x[mask_high],
                    y=y[mask_high],
                    mode="lines",
                    line=dict(width=0),
                    fill="tozeroy",
                    fillcolor="rgba(220, 38, 38, 0.28)",
                    name="Rejection Region" if crit_low is None else "Upper Rejection Region",
                )
            )

    fig.add_vline(
        x=t_obs,
        line_dash="dash",
        line_color=TEAL,
        line_width=2.5,
        annotation_text=f"t = {t_obs:.3f} (p = {test_res['p_value']:.4f})",
        annotation_position="top right",
    )
    _apply_layout(
        fig,
        title=f"One-Sample t-Test Null Distribution (α = {test_res['alpha']:.2f})",
        xaxis_title="t-statistic",
        yaxis_title="Density",
        height=390,
    )
    return fig


def plot_regression_fit(
    reg_res: dict[str, Any],
    x_label: str,
    y_label: str,
) -> go.Figure:
    """Plot scatter points, OLS regression line, and 95% confidence band."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=reg_res["x_grid"],
            y=reg_res["ci_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=reg_res["x_grid"],
            y=reg_res["ci_lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.14)",
            name="95% Confidence Band",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=reg_res["x"],
            y=reg_res["y"],
            mode="markers",
            name="Observed Data",
            marker=dict(color=BLUE, size=8, opacity=0.78, line=dict(color=NAVY, width=0.6)),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=reg_res["x_grid"],
            y=reg_res["y_grid"],
            mode="lines",
            name=f"Fit: ŷ = {reg_res['intercept']:.2f} + {reg_res['slope']:.2f}x",
            line=dict(color=CRIMSON, width=2.6),
        )
    )
    _apply_layout(
        fig,
        title=f"Simple Linear Regression: {y_label} vs. {x_label} (R² = {reg_res['r_squared']:.3f})",
        xaxis_title=x_label,
        yaxis_title=y_label,
        height=430,
    )
    fig.update_layout(hovermode="closest")
    return fig


def plot_residuals(reg_res: dict[str, Any]) -> tuple[go.Figure, go.Figure]:
    """Create Residuals vs. Fitted Values and Residual Histogram plots."""
    res_scatter = go.Figure()
    res_scatter.add_trace(
        go.Scatter(
            x=reg_res["y_hat"],
            y=reg_res["residuals"],
            mode="markers",
            name="Residuals",
            marker=dict(color=TEAL, size=8, opacity=0.78, line=dict(color=NAVY, width=0.5)),
        )
    )
    res_scatter.add_hline(y=0.0, line_dash="dash", line_color=CRIMSON, line_width=2)
    _apply_layout(
        res_scatter,
        title="Residuals vs. Fitted Values",
        xaxis_title="Fitted Values (ŷ)",
        yaxis_title="Residuals (y − ŷ)",
        height=370,
    )
    res_scatter.update_layout(hovermode="closest")

    res_hist = go.Figure(
        go.Histogram(
            x=reg_res["residuals"],
            nbinsx=25,
            marker_color=ROYAL,
            marker_line=dict(color="#FFFFFF", width=0.7),
            name="Residuals",
        )
    )
    res_hist.add_vline(x=0.0, line_dash="dash", line_color=CRIMSON, line_width=2)
    _apply_layout(
        res_hist,
        title="Distribution of Residuals",
        xaxis_title="Residual (y − ŷ)",
        yaxis_title="Frequency",
        height=370,
    )
    return res_scatter, res_hist
