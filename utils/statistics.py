"""Descriptive statistics, CSV handling, and correlation/covariance utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def clean_numeric_array(values: Any) -> tuple[np.ndarray, int]:
    """Convert input to a 1D float array with NaN/inf values removed.

    Returns
    -------
    tuple[np.ndarray, int]
        (clean_array, missing_or_nonfinite_count)
    """
    arr = np.asarray(pd.to_numeric(pd.Series(values), errors="coerce"), dtype=float)
    finite_mask = np.isfinite(arr)
    missing_count = int(arr.size - np.sum(finite_mask))
    clean = arr[finite_mask]
    if clean.size == 0:
        raise ValueError("No valid numeric values remain after removing missing entries.")
    return clean, missing_count


def compute_descriptive_stats(values: Any) -> dict[str, Any]:
    """Compute comprehensive descriptive statistics for a numeric dataset."""
    clean, missing_count = clean_numeric_array(values)
    n = int(clean.size)

    mean_val = float(np.mean(clean))
    median_val = float(np.median(clean))
    min_val = float(np.min(clean))
    max_val = float(np.max(clean))
    range_val = max_val - min_val

    pop_var = float(np.var(clean, ddof=0))
    pop_std = float(np.std(clean, ddof=0))
    sample_var = float(np.var(clean, ddof=1)) if n >= 2 else None
    sample_std = float(np.std(clean, ddof=1)) if n >= 2 else None

    q1, q2, q3 = [float(q) for q in np.percentile(clean, [25.0, 50.0, 75.0])]
    iqr = q3 - q1

    # Mode calculation: handle ties cleanly and detect when all values are unique
    unique_vals, counts = np.unique(clean, return_counts=True)
    max_freq = int(np.max(counts))
    if max_freq == 1 and n > 1:
        modes: list[float] = []
        mode_note = "No repeated values (all observations unique)"
    else:
        modes = [float(v) for v in unique_vals[counts == max_freq]]
        mode_note = f"Frequency = {max_freq}"

    skewness = float(stats.skew(clean)) if (n >= 3 and pop_std > 0.0) else None

    return {
        "count": n,
        "missing_count": missing_count,
        "mean": mean_val,
        "median": median_val,
        "modes": modes,
        "mode_note": mode_note,
        "min": min_val,
        "max": max_val,
        "range": range_val,
        "sample_variance": sample_var,
        "population_variance": pop_var,
        "sample_std": sample_std,
        "population_std": pop_std,
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "iqr": iqr,
        "skewness": skewness,
    }


def summarize_dataframe(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Create a descriptive summary DataFrame for selected numeric columns."""
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if columns is not None:
        selected = [c for c in columns if c in numeric_cols]
    else:
        selected = numeric_cols

    if not selected:
        raise ValueError("No valid numeric columns available for summary.")

    rows = []
    for col in selected:
        try:
            s = compute_descriptive_stats(df[col])
            mode_str = (
                ", ".join(f"{m:.4g}" for m in s["modes"][:3])
                if s["modes"]
                else "None (unique)"
            )
            rows.append(
                {
                    "Column": col,
                    "Count": s["count"],
                    "Missing": s["missing_count"],
                    "Mean": s["mean"],
                    "Median": s["median"],
                    "Mode": mode_str,
                    "Std Dev (s)": s["sample_std"],
                    "Variance (s²)": s["sample_variance"],
                    "Min": s["min"],
                    "Q1": s["q1"],
                    "Q3": s["q3"],
                    "IQR": s["iqr"],
                    "Max": s["max"],
                    "Range": s["range"],
                }
            )
        except ValueError:
            rows.append(
                {
                    "Column": col,
                    "Count": 0,
                    "Missing": int(df[col].isna().sum()),
                    "Mean": np.nan,
                    "Median": np.nan,
                    "Mode": "N/A",
                    "Std Dev (s)": np.nan,
                    "Variance (s²)": np.nan,
                    "Min": np.nan,
                    "Q1": np.nan,
                    "Q3": np.nan,
                    "IQR": np.nan,
                    "Max": np.nan,
                    "Range": np.nan,
                }
            )
    return pd.DataFrame(rows)


def compute_correlation_pair(
    x_values: Any,
    y_values: Any,
) -> dict[str, Any]:
    """Compute pairwise Pearson correlation, p-value, and sample covariance."""
    df_pair = pd.DataFrame(
        {
            "x": pd.to_numeric(pd.Series(x_values), errors="coerce"),
            "y": pd.to_numeric(pd.Series(y_values), errors="coerce"),
        }
    )
    total_rows = len(df_pair)
    clean_df = df_pair.replace([np.inf, -np.inf], np.nan).dropna()
    n = len(clean_df)
    if n < 2:
        raise ValueError("At least 2 complete (x, y) pairs are required.")

    x = clean_df["x"].to_numpy(dtype=float)
    y = clean_df["y"].to_numpy(dtype=float)
    cov_sample = float(np.cov(x, y, ddof=1)[0, 1])

    if np.std(x, ddof=1) == 0.0 or np.std(y, ddof=1) == 0.0:
        raise ValueError(
            "Pearson correlation is undefined when either variable has zero variance."
        )

    r, p_value = stats.pearsonr(x, y)
    return {
        "n_pairs": n,
        "dropped_rows": total_rows - n,
        "pearson_r": float(r),
        "p_value": float(p_value),
        "covariance": cov_sample,
        "x": x,
        "y": y,
    }


def compute_correlation_matrices(
    df: pd.DataFrame,
    columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Pearson correlation matrix and sample covariance matrix for numeric columns."""
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")
    numeric_df = df.select_dtypes(include=[np.number])
    if columns is not None:
        numeric_df = numeric_df[[c for c in columns if c in numeric_df.columns]]
    if numeric_df.shape[1] < 2:
        raise ValueError("Select at least 2 numeric columns to compute correlation matrices.")
    corr_matrix = numeric_df.corr(method="pearson")
    cov_matrix = numeric_df.cov()
    return corr_matrix, cov_matrix
