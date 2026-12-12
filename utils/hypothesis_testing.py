"""Confidence intervals and hypothesis testing utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def calculate_confidence_interval(
    sample_mean: float,
    std_dev: float,
    sample_size: int,
    confidence_level: float = 0.95,
    sigma_known: bool = False,
) -> dict[str, Any]:
    """Calculate a confidence interval for a population mean.

    Uses the z-distribution when population standard deviation σ is known,
    and Student's t-distribution (df = n - 1) when σ is unknown.
    """
    if not isinstance(sample_size, (int, np.integer)) or isinstance(sample_size, bool):
        raise ValueError("Sample size n must be an integer.")
    n = int(sample_size)
    if n < 1:
        raise ValueError("Sample size n must be at least 1.")
    if not sigma_known and n < 2:
        raise ValueError(
            "Sample size n must be at least 2 when population σ is unknown (t-interval requires df = n - 1 >= 1)."
        )
    if not np.isfinite(sample_mean):
        raise ValueError("Sample mean must be a finite number.")
    if not np.isfinite(std_dev) or std_dev <= 0.0:
        raise ValueError("Standard deviation must be strictly positive.")
    if not np.isfinite(confidence_level) or confidence_level <= 0.0 or confidence_level >= 1.0:
        raise ValueError("Confidence level must lie strictly between 0 and 1 (e.g., 0.95).")

    sample_mean = float(sample_mean)
    std_dev = float(std_dev)
    confidence_level = float(confidence_level)
    alpha = 1.0 - confidence_level
    se = std_dev / float(np.sqrt(n))

    if sigma_known:
        critical_value = float(stats.norm.ppf(1.0 - alpha / 2.0))
        method = "z-interval (population σ known)"
        df = None
    else:
        df = n - 1
        critical_value = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
        method = "t-interval (population σ unknown)"

    margin_of_error = critical_value * se
    lower = sample_mean - margin_of_error
    upper = sample_mean + margin_of_error

    return {
        "sample_mean": sample_mean,
        "std_dev": std_dev,
        "sample_size": n,
        "confidence_level": confidence_level,
        "alpha": alpha,
        "sigma_known": sigma_known,
        "method": method,
        "df": df,
        "standard_error": float(se),
        "critical_value": critical_value,
        "margin_of_error": float(margin_of_error),
        "lower": float(lower),
        "upper": float(upper),
    }


def one_sample_t_test_from_summary(
    sample_mean: float,
    sample_std: float,
    sample_size: int,
    pop_mean_h0: float,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Perform a one-sample t-test from summary statistics."""
    if not isinstance(sample_size, (int, np.integer)) or isinstance(sample_size, bool):
        raise ValueError("Sample size n must be an integer.")
    n = int(sample_size)
    if n < 2:
        raise ValueError("One-sample t-test requires sample size n >= 2.")
    if not np.isfinite(sample_mean) or not np.isfinite(pop_mean_h0):
        raise ValueError("Sample mean and hypothesized mean μ₀ must be finite numbers.")
    if not np.isfinite(sample_std) or sample_std <= 0.0:
        raise ValueError("Sample standard deviation s must be strictly positive.")
    if not np.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise ValueError("Significance level α must lie strictly between 0 and 1.")
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError("Alternative hypothesis must be 'two-sided', 'less', or 'greater'.")

    sample_mean = float(sample_mean)
    sample_std = float(sample_std)
    pop_mean_h0 = float(pop_mean_h0)
    alpha = float(alpha)

    df = n - 1
    se = sample_std / float(np.sqrt(n))
    t_stat = (sample_mean - pop_mean_h0) / se

    if alternative == "two-sided":
        p_value = float(2.0 * stats.t.sf(abs(t_stat), df=df))
        crit_val = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
        critical_region = (-crit_val, crit_val)
    elif alternative == "greater":
        p_value = float(stats.t.sf(t_stat, df=df))
        crit_val = float(stats.t.ppf(1.0 - alpha, df=df))
        critical_region = (None, crit_val)
    else:  # "less"
        p_value = float(stats.t.cdf(t_stat, df=df))
        crit_val = float(stats.t.ppf(alpha, df=df))
        critical_region = (crit_val, None)

    reject_h0 = bool(p_value < alpha)
    ci = calculate_confidence_interval(
        sample_mean=sample_mean,
        std_dev=sample_std,
        sample_size=n,
        confidence_level=1.0 - alpha,
        sigma_known=False,
    )

    return {
        "sample_mean": sample_mean,
        "sample_std": sample_std,
        "sample_size": n,
        "pop_mean_h0": pop_mean_h0,
        "alpha": alpha,
        "alternative": alternative,
        "df": df,
        "standard_error": float(se),
        "t_stat": float(t_stat),
        "p_value": p_value,
        "critical_region": critical_region,
        "reject_h0": reject_h0,
        "ci_lower": ci["lower"],
        "ci_upper": ci["upper"],
    }


def one_sample_t_test(
    values: Any,
    pop_mean_h0: float,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Perform a one-sample t-test on raw observations."""
    arr = np.asarray(pd.to_numeric(pd.Series(values), errors="coerce"), dtype=float)
    clean = arr[np.isfinite(arr)]
    if clean.size < 2:
        raise ValueError("One-sample t-test requires at least 2 valid numeric observations.")
    sample_mean = float(np.mean(clean))
    sample_std = float(np.std(clean, ddof=1))
    if sample_std <= 0.0:
        raise ValueError("Sample standard deviation is 0; t-statistic is undefined.")

    res = one_sample_t_test_from_summary(
        sample_mean=sample_mean,
        sample_std=sample_std,
        sample_size=int(clean.size),
        pop_mean_h0=pop_mean_h0,
        alpha=alpha,
        alternative=alternative,
    )
    res["missing_dropped"] = int(arr.size - clean.size)
    return res
