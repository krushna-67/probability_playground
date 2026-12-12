"""Unit tests for descriptive statistics, correlation, confidence intervals, t-tests, and regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from utils.hypothesis_testing import (
    calculate_confidence_interval,
    one_sample_t_test,
    one_sample_t_test_from_summary,
)
from utils.regression import fit_simple_linear_regression, generate_regression_dataset
from utils.statistics import (
    compute_correlation_matrices,
    compute_correlation_pair,
    compute_descriptive_stats,
    summarize_dataframe,
)


def test_descriptive_stats_exact_values_and_missing() -> None:
    data = [2, 4, 4, 6, 14, np.nan]
    res = compute_descriptive_stats(data)
    assert res["count"] == 5
    assert res["missing_count"] == 1
    assert pytest.approx(6.0) == res["mean"]
    assert pytest.approx(4.0) == res["median"]
    assert res["modes"] == [4.0]
    assert pytest.approx(12.0) == res["range"]
    assert pytest.approx(22.0) == res["sample_variance"]
    assert pytest.approx(17.6) == res["population_variance"]
    assert pytest.approx(np.sqrt(22.0)) == res["sample_std"]
    assert pytest.approx(2.0) == res["iqr"]  # Q3=6, Q1=4 -> IQR=2


def test_descriptive_stats_edge_cases() -> None:
    single = compute_descriptive_stats([42.0])
    assert single["count"] == 1
    assert single["sample_variance"] is None
    assert single["population_variance"] == 0.0

    with pytest.raises(ValueError):
        compute_descriptive_stats([np.nan, None])

    with pytest.raises(ValueError):
        summarize_dataframe(pd.DataFrame())


def test_correlation_and_covariance() -> None:
    x = [1, 2, 3, 4, 5, np.nan]
    y = [2, 4, 6, 8, 10, 99]
    pair = compute_correlation_pair(x, y)
    assert pair["n_pairs"] == 5
    assert pair["dropped_rows"] == 1
    assert pytest.approx(1.0) == pair["pearson_r"]
    assert pytest.approx(5.0) == pair["covariance"]

    # Orthogonal nonlinear relationship y = x^2 around 0 -> r = 0
    quad = compute_correlation_pair([-2, -1, 0, 1, 2], [4, 1, 0, 1, 4])
    assert pytest.approx(0.0, abs=1e-12) == quad["pearson_r"]

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]})
    corr_m, cov_m = compute_correlation_matrices(df)
    assert pytest.approx(-1.0) == float(corr_m.loc["a", "b"])
    assert pytest.approx(-1.0) == float(cov_m.loc["a", "b"])

    with pytest.raises(ValueError):
        compute_correlation_pair([1, 1, 1], [2, 3, 4])


def test_confidence_intervals_known_vs_unknown_sigma() -> None:
    # z-interval: xbar=50, sigma=12, n=36, 95% -> SE=2, MOE ≈ 3.9199
    z_ci = calculate_confidence_interval(
        sample_mean=50.0,
        std_dev=12.0,
        sample_size=36,
        confidence_level=0.95,
        sigma_known=True,
    )
    assert z_ci["df"] is None
    assert pytest.approx(2.0) == z_ci["standard_error"]
    assert pytest.approx(1.959964, abs=1e-4) == z_ci["critical_value"]
    assert pytest.approx(50.0 - 3.919928, abs=1e-4) == z_ci["lower"]

    # t-interval must be strictly wider than z-interval for same inputs
    t_ci = calculate_confidence_interval(
        sample_mean=50.0,
        std_dev=12.0,
        sample_size=36,
        confidence_level=0.95,
        sigma_known=False,
    )
    assert t_ci["df"] == 35
    assert t_ci["margin_of_error"] > z_ci["margin_of_error"]

    with pytest.raises(ValueError):
        calculate_confidence_interval(10.0, 2.0, 1, sigma_known=False)


def test_one_sample_t_test_accuracy() -> None:
    # Worked example: xbar=76, s=10, n=25, mu0=70 -> t=3.0, df=24, two-sided p ≈ 0.006206
    res = one_sample_t_test_from_summary(
        sample_mean=76.0,
        sample_std=10.0,
        sample_size=25,
        pop_mean_h0=70.0,
        alpha=0.05,
        alternative="two-sided",
    )
    assert res["df"] == 24
    assert pytest.approx(3.0) == res["t_stat"]
    assert pytest.approx(0.006206, abs=1e-4) == res["p_value"]
    assert res["reject_h0"] is True

    # Raw data consistency check
    raw = [10.0, 12.0, 14.0, 16.0, 18.0, np.nan]
    raw_res = one_sample_t_test(raw, pop_mean_h0=10.0, alpha=0.05, alternative="greater")
    sum_res = one_sample_t_test_from_summary(
        sample_mean=14.0,
        sample_std=float(np.std([10.0, 12.0, 14.0, 16.0, 18.0], ddof=1)),
        sample_size=5,
        pop_mean_h0=10.0,
        alpha=0.05,
        alternative="greater",
    )
    assert pytest.approx(sum_res["t_stat"]) == raw_res["t_stat"]
    assert pytest.approx(sum_res["p_value"]) == raw_res["p_value"]
    assert raw_res["missing_dropped"] == 1

    with pytest.raises(ValueError):
        one_sample_t_test([5.0, 5.0, 5.0], pop_mean_h0=5.0)


def test_simple_linear_regression() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0, np.nan]
    y = [7.0, 9.0, 11.0, 13.0, 15.0, 100.0]  # Exact y = 5 + 2x
    reg = fit_simple_linear_regression(x, y)
    assert reg["n"] == 5
    assert reg["dropped_rows"] == 1
    assert pytest.approx(2.0) == reg["slope"]
    assert pytest.approx(5.0) == reg["intercept"]
    assert pytest.approx(1.0) == reg["r_squared"]
    assert pytest.approx(0.0, abs=1e-12) == reg["sse"]

    syn = generate_regression_dataset(n_points=50, true_slope=3.0, true_intercept=10.0, noise_std=0.0, seed=1)
    syn_fit = fit_simple_linear_regression(syn["X_Feature"], syn["Y_Target"])
    assert pytest.approx(3.0, abs=1e-2) == syn_fit["slope"]
    assert pytest.approx(10.0, abs=1e-2) == syn_fit["intercept"]

    with pytest.raises(ValueError):
        fit_simple_linear_regression([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        fit_simple_linear_regression([1.0], [2.0])


def test_bundled_sample_dataset_pipeline() -> None:
    from pathlib import Path

    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"
    df = pd.read_csv(sample_path)
    assert len(df) == 60
    summary = summarize_dataframe(df)
    assert len(summary) == 6
    reg = fit_simple_linear_regression(df["study_hours_weekly"], df["final_exam_score"])
    assert reg["n"] == 60
    assert reg["slope"] > 0.0
    assert 0.0 < reg["r_squared"] < 1.0

