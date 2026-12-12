"""Probability simulation and calculation utilities for StatsLab."""

from __future__ import annotations

from typing import Any

import numpy as np


def _validate_probability(value: float, name: str) -> float:
    """Validate that a numeric value lies in [0, 1]."""
    if not isinstance(value, (int, float)) or np.isnan(value):
        raise ValueError(f"{name} must be a valid number.")
    val = float(value)
    if val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be between 0 and 1 (got {val}).")
    return val


def _sample_trajectory_indices(n_trials: int, max_points: int = 1200) -> np.ndarray:
    """Return sorted 1-based trial indices for efficient plotting without losing early detail."""
    if n_trials <= max_points:
        return np.arange(1, n_trials + 1, dtype=int)
    early = np.arange(1, min(101, n_trials + 1), dtype=int)
    remaining = max_points - len(early)
    log_grid = np.unique(
        np.round(np.geomspace(101, n_trials, num=remaining)).astype(int)
    )
    indices = np.unique(np.concatenate([early, log_grid, np.array([n_trials], dtype=int)]))
    return indices


def simulate_coin_tosses(
    n_tosses: int,
    p_heads: float = 0.5,
    seed: int | None = None,
) -> dict[str, Any]:
    """Simulate coin tosses and track convergence of heads proportion.

    Parameters
    ----------
    n_tosses : int
        Number of coin tosses (1 to 100,000).
    p_heads : float
        Theoretical probability of heads in [0, 1]. Defaults to 0.5.
    seed : int | None
        Optional random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Simulation counts, experimental/theoretical probabilities, and trajectory.
    """
    if not isinstance(n_tosses, (int, np.integer)) or isinstance(n_tosses, bool):
        raise ValueError("Number of tosses must be an integer.")
    n_tosses = int(n_tosses)
    if n_tosses < 1 or n_tosses > 100_000:
        raise ValueError("Number of tosses must be between 1 and 100,000.")
    p_heads = _validate_probability(p_heads, "Probability of heads")

    rng = np.random.default_rng(seed)
    outcomes = rng.binomial(n=1, p=p_heads, size=n_tosses)

    heads_count = int(outcomes.sum())
    tails_count = int(n_tosses - heads_count)
    p_heads_exp = heads_count / n_tosses
    p_tails_exp = tails_count / n_tosses

    cum_heads = np.cumsum(outcomes)
    idx = _sample_trajectory_indices(n_tosses)
    running_prop = cum_heads[idx - 1] / idx

    return {
        "n_tosses": n_tosses,
        "heads_count": heads_count,
        "tails_count": tails_count,
        "p_heads_exp": p_heads_exp,
        "p_tails_exp": p_tails_exp,
        "p_heads_theo": p_heads,
        "p_tails_theo": 1.0 - p_heads,
        "abs_error": abs(p_heads_exp - p_heads),
        "trials": idx,
        "running_proportion": running_prop,
    }


def simulate_dice_rolls(
    n_rolls: int,
    n_sides: int = 6,
    seed: int | None = None,
) -> dict[str, Any]:
    """Simulate fair die rolls and compare observed vs theoretical frequencies.

    Parameters
    ----------
    n_rolls : int
        Number of rolls (1 to 100,000).
    n_sides : int
        Number of faces on the die (>= 2). Defaults to 6.
    seed : int | None
        Optional random seed for reproducibility.
    """
    if not isinstance(n_rolls, (int, np.integer)) or isinstance(n_rolls, bool):
        raise ValueError("Number of rolls must be an integer.")
    if not isinstance(n_sides, (int, np.integer)) or isinstance(n_sides, bool):
        raise ValueError("Number of sides must be an integer.")
    n_rolls = int(n_rolls)
    n_sides = int(n_sides)
    if n_rolls < 1 or n_rolls > 100_000:
        raise ValueError("Number of rolls must be between 1 and 100,000.")
    if n_sides < 2 or n_sides > 20:
        raise ValueError("Number of sides must be between 2 and 20.")

    rng = np.random.default_rng(seed)
    rolls = rng.integers(1, n_sides + 1, size=n_rolls)
    counts = np.bincount(rolls, minlength=n_sides + 1)[1:]
    faces = np.arange(1, n_sides + 1)
    exp_probs = counts / n_rolls
    theo_prob = 1.0 / n_sides
    theo_probs = np.full(n_sides, theo_prob)
    expected_counts = np.full(n_sides, n_rolls * theo_prob)

    return {
        "n_rolls": n_rolls,
        "n_sides": n_sides,
        "faces": faces,
        "counts": counts,
        "expected_counts": expected_counts,
        "exp_probs": exp_probs,
        "theo_probs": theo_probs,
        "max_abs_deviation": float(np.max(np.abs(exp_probs - theo_prob))),
        "sample_mean": float(np.mean(rolls)),
        "theoretical_mean": (n_sides + 1) / 2.0,
    }


def calculate_conditional_probability(
    p_a: float,
    p_b: float,
    p_a_and_b: float,
) -> dict[str, Any]:
    """Calculate conditional probabilities and test independence of events A and B.

    Validates probability axioms including Fréchet bounds:
        max(0, P(A) + P(B) - 1) <= P(A ∩ B) <= min(P(A), P(B))
    """
    p_a = _validate_probability(p_a, "P(A)")
    p_b = _validate_probability(p_b, "P(B)")
    p_a_and_b = _validate_probability(p_a_and_b, "P(A ∩ B)")

    if p_b <= 0.0:
        raise ValueError("P(B) must be greater than 0 to condition on event B.")

    lower_bound = max(0.0, p_a + p_b - 1.0)
    upper_bound = min(p_a, p_b)
    eps = 1e-9
    if p_a_and_b < lower_bound - eps or p_a_and_b > upper_bound + eps:
        raise ValueError(
            f"Invalid joint probability P(A ∩ B) = {p_a_and_b:.4f}. "
            f"For P(A)={p_a:.4f} and P(B)={p_b:.4f}, it must lie in "
            f"[{lower_bound:.4f}, {upper_bound:.4f}]."
        )

    p_a_and_b = min(max(p_a_and_b, lower_bound), upper_bound)
    p_a_given_b = p_a_and_b / p_b
    p_b_given_a = (p_a_and_b / p_a) if p_a > 0.0 else None
    p_a_or_b = p_a + p_b - p_a_and_b
    p_independent = p_a * p_b
    is_independent = abs(p_a_and_b - p_independent) < 1e-6

    return {
        "p_a": p_a,
        "p_b": p_b,
        "p_a_and_b": p_a_and_b,
        "p_a_given_b": p_a_given_b,
        "p_b_given_a": p_b_given_a,
        "p_a_or_b": p_a_or_b,
        "p_independent_product": p_independent,
        "is_independent": is_independent,
        "difference_from_prior": p_a_given_b - p_a,
    }


def calculate_bayes_theorem(
    prior: float,
    sensitivity: float,
    false_positive_rate: float,
) -> dict[str, Any]:
    """Apply Bayes' Theorem to compute posterior probability P(H | E).

    Parameters
    ----------
    prior : float
        Prior probability P(H), e.g., disease prevalence.
    sensitivity : float
        True positive rate P(E | H).
    false_positive_rate : float
        False positive rate P(E | not H).
    """
    prior = _validate_probability(prior, "Prior probability P(H)")
    sensitivity = _validate_probability(sensitivity, "Sensitivity P(E | H)")
    false_positive_rate = _validate_probability(
        false_positive_rate, "False positive rate P(E | ¬H)"
    )

    p_not_h = 1.0 - prior
    specificity = 1.0 - false_positive_rate
    true_positive_joint = sensitivity * prior
    false_positive_joint = false_positive_rate * p_not_h
    false_negative_joint = (1.0 - sensitivity) * prior
    true_negative_joint = specificity * p_not_h

    p_evidence = true_positive_joint + false_positive_joint
    if p_evidence <= 0.0:
        raise ValueError(
            "Total probability of evidence P(E) is 0; posterior P(H | E) is undefined."
        )

    posterior = true_positive_joint / p_evidence
    p_not_evidence = 1.0 - p_evidence
    posterior_given_negative = (
        false_negative_joint / p_not_evidence if p_not_evidence > 0.0 else None
    )

    return {
        "prior": prior,
        "p_not_h": p_not_h,
        "sensitivity": sensitivity,
        "false_positive_rate": false_positive_rate,
        "specificity": specificity,
        "true_positive_joint": true_positive_joint,
        "false_positive_joint": false_positive_joint,
        "false_negative_joint": false_negative_joint,
        "true_negative_joint": true_negative_joint,
        "p_evidence": p_evidence,
        "posterior": posterior,
        "posterior_given_negative": posterior_given_negative,
    }


def simulate_law_of_large_numbers(
    experiment: str,
    n_trials: int,
    params: dict[str, float] | None = None,
    n_paths: int = 1,
    seed: int | None = None,
) -> dict[str, Any]:
    """Simulate repeated i.i.d. random experiments to illustrate the Law of Large Numbers.

    Supported experiments:
    - "fair_coin": Bernoulli(0.5)
    - "biased_coin": Bernoulli(p)
    - "fair_die": Discrete Uniform{1..6}
    - "exponential": Exponential(rate=lam)
    - "uniform": Continuous Uniform(a, b)
    """
    if not isinstance(n_trials, (int, np.integer)) or isinstance(n_trials, bool):
        raise ValueError("Number of trials must be an integer.")
    n_trials = int(n_trials)
    if n_trials < 1 or n_trials > 100_000:
        raise ValueError("Number of trials must be between 1 and 100,000.")
    if n_paths < 1 or n_paths > 10:
        raise ValueError("Number of simulation paths must be between 1 and 10.")

    params = params or {}
    rng = np.random.default_rng(seed)

    if experiment == "fair_coin":
        expected_value = 0.5
        variance = 0.25
        sampler = lambda size: rng.binomial(1, 0.5, size=size).astype(float)
    elif experiment == "biased_coin":
        p = _validate_probability(params.get("p", 0.7), "p")
        expected_value = p
        variance = p * (1.0 - p)
        sampler = lambda size: rng.binomial(1, p, size=size).astype(float)
    elif experiment == "fair_die":
        expected_value = 3.5
        variance = 35.0 / 12.0
        sampler = lambda size: rng.integers(1, 7, size=size).astype(float)
    elif experiment == "exponential":
        lam = float(params.get("lam", 1.0))
        if lam <= 0.0:
            raise ValueError("Exponential rate λ must be strictly positive.")
        expected_value = 1.0 / lam
        variance = 1.0 / (lam ** 2)
        sampler = lambda size: rng.exponential(scale=1.0 / lam, size=size)
    elif experiment == "uniform":
        a = float(params.get("a", 0.0))
        b = float(params.get("b", 10.0))
        if b <= a:
            raise ValueError("Uniform upper bound b must be greater than lower bound a.")
        expected_value = 0.5 * (a + b)
        variance = ((b - a) ** 2) / 12.0
        sampler = lambda size: rng.uniform(a, b, size=size)
    else:
        raise ValueError(f"Unsupported experiment type: {experiment}")

    idx = _sample_trajectory_indices(n_trials)
    paths: list[np.ndarray] = []
    final_means: list[float] = []

    for _ in range(n_paths):
        draws = sampler(n_trials)
        cum_sum = np.cumsum(draws)
        running_means = cum_sum[idx - 1] / idx
        paths.append(running_means)
        final_means.append(float(running_means[-1]))

    return {
        "experiment": experiment,
        "n_trials": n_trials,
        "n_paths": n_paths,
        "expected_value": float(expected_value),
        "variance": float(variance),
        "trials": idx,
        "paths": paths,
        "final_means": final_means,
        "final_mean_avg": float(np.mean(final_means)),
        "abs_error": float(abs(final_means[0] - expected_value)),
    }
