"""Simple linear regression calculations and synthetic dataset generator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def fit_simple_linear_regression(x_values: Any, y_values: Any) -> dict[str, Any]:
    """Fit ordinary least squares (OLS) simple linear regression y = b0 + b1*x.

    Handles missing/non-finite entries pairwise and returns slope, intercept,
    R-squared, residuals, standard errors, and a 95% mean confidence band.
    """
    df_pair = pd.DataFrame(
        {
            "x": pd.to_numeric(pd.Series(x_values), errors="coerce"),
            "y": pd.to_numeric(pd.Series(y_values), errors="coerce"),
        }
    )
    total_rows = len(df_pair)
    clean = df_pair.replace([np.inf, -np.inf], np.nan).dropna()
    n = len(clean)
    if n < 2:
        raise ValueError("At least 2 valid (x, y) pairs are required for linear regression.")

    x = clean["x"].to_numpy(dtype=float)
    y = clean["y"].to_numpy(dtype=float)

    if np.std(x, ddof=0) == 0.0:
        raise ValueError(
            "Independent variable X has zero variance; regression slope is undefined."
        )

    res = stats.linregress(x, y)
    slope = float(res.slope)
    intercept = float(res.intercept)
    r_value = float(res.rvalue)
    r_squared = r_value ** 2
    p_value = float(res.pvalue)
    slope_se = float(res.stderr)
    intercept_se = float(res.intercept_stderr) if res.intercept_stderr is not None else 0.0

    y_hat = intercept + slope * x
    residuals = y - y_hat

    sse = float(np.sum(residuals ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    ssr = float(np.sum((y_hat - np.mean(y)) ** 2))
    rmse = float(np.sqrt(sse / n))
    residual_se = float(np.sqrt(sse / (n - 2))) if n > 2 else None

    # Build 95% confidence interval band for the regression line E[Y | X = x0]
    x_grid = np.linspace(float(np.min(x)), float(np.max(x)), 120)
    y_grid = intercept + slope * x_grid
    if n > 2 and residual_se is not None:
        x_mean = float(np.mean(x))
        sxx = float(np.sum((x - x_mean) ** 2))
        t_crit = float(stats.t.ppf(0.975, df=n - 2))
        se_fit = residual_se * np.sqrt((1.0 / n) + ((x_grid - x_mean) ** 2) / sxx)
        ci_lower = y_grid - t_crit * se_fit
        ci_upper = y_grid + t_crit * se_fit
    else:
        ci_lower = y_grid
        ci_upper = y_grid

    return {
        "n": n,
        "dropped_rows": total_rows - n,
        "x": x,
        "y": y,
        "y_hat": y_hat,
        "residuals": residuals,
        "slope": slope,
        "intercept": intercept,
        "r_value": r_value,
        "r_squared": r_squared,
        "p_value": p_value,
        "slope_se": slope_se,
        "intercept_se": intercept_se,
        "sse": sse,
        "sst": sst,
        "ssr": ssr,
        "rmse": rmse,
        "residual_se": residual_se,
        "x_grid": x_grid,
        "y_grid": y_grid,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


def generate_regression_dataset(
    n_points: int = 80,
    true_slope: float = 2.5,
    true_intercept: float = 15.0,
    noise_std: float = 5.0,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Generate a synthetic linear regression dataset with Gaussian noise."""
    if n_points < 5 or n_points > 2000:
        raise ValueError("Number of points must be between 5 and 2,000.")
    if noise_std < 0.0:
        raise ValueError("Noise standard deviation cannot be negative.")
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 20.0, size=n_points)
    noise = rng.normal(0.0, noise_std, size=n_points)
    y = true_intercept + true_slope * x + noise
    return pd.DataFrame({"X_Feature": np.round(x, 3), "Y_Target": np.round(y, 3)})
