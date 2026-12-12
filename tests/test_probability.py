"""Unit tests for probability simulations, conditional probability, Bayes' theorem, and LLN."""

from __future__ import annotations

import numpy as np
import pytest

from utils.probability import (
    calculate_bayes_theorem,
    calculate_conditional_probability,
    simulate_coin_tosses,
    simulate_dice_rolls,
    simulate_law_of_large_numbers,
)


def test_coin_toss_bounds_and_reproducibility() -> None:
    res1 = simulate_coin_tosses(1000, p_heads=0.5, seed=42)
    res2 = simulate_coin_tosses(1000, p_heads=0.5, seed=42)
    assert res1["heads_count"] == res2["heads_count"]
    assert res1["heads_count"] + res1["tails_count"] == 1000
    assert pytest.approx(1.0) == res1["p_heads_exp"] + res1["p_tails_exp"]
    assert res1["trials"][-1] == 1000

    # Boundary values: 1 and 100,000
    min_res = simulate_coin_tosses(1, seed=7)
    assert min_res["heads_count"] + min_res["tails_count"] == 1
    max_res = simulate_coin_tosses(100_000, p_heads=0.5, seed=7)
    assert abs(max_res["p_heads_exp"] - 0.5) < 0.01


def test_coin_toss_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        simulate_coin_tosses(0)
    with pytest.raises(ValueError):
        simulate_coin_tosses(100_001)
    with pytest.raises(ValueError):
        simulate_coin_tosses(10, p_heads=1.2)
    with pytest.raises(ValueError):
        simulate_coin_tosses(True)


def test_dice_roll_distribution() -> None:
    res = simulate_dice_rolls(12_000, n_sides=6, seed=99)
    assert int(np.sum(res["counts"])) == 12_000
    assert pytest.approx(1.0) == float(np.sum(res["exp_probs"]))
    assert res["max_abs_deviation"] < 0.02
    assert abs(res["sample_mean"] - 3.5) < 0.1


def test_dice_roll_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        simulate_dice_rolls(0, n_sides=6)
    with pytest.raises(ValueError):
        simulate_dice_rolls(100, n_sides=1)


def test_conditional_probability_independent_and_dependent() -> None:
    indep = calculate_conditional_probability(p_a=0.4, p_b=0.5, p_a_and_b=0.2)
    assert indep["is_independent"] is True
    assert pytest.approx(0.4) == indep["p_a_given_b"]
    assert pytest.approx(0.7) == indep["p_a_or_b"]

    dep = calculate_conditional_probability(p_a=4 / 52, p_b=12 / 52, p_a_and_b=4 / 52)
    assert dep["is_independent"] is False
    assert pytest.approx(1 / 3) == dep["p_a_given_b"]


def test_conditional_probability_validation() -> None:
    with pytest.raises(ValueError):
        calculate_conditional_probability(0.5, 0.0, 0.0)
    # Violates P(A ∩ B) <= min(P(A), P(B))
    with pytest.raises(ValueError):
        calculate_conditional_probability(0.3, 0.4, 0.35)
    # Violates lower Fréchet bound max(0, 0.8 + 0.7 - 1) = 0.5
    with pytest.raises(ValueError):
        calculate_conditional_probability(0.8, 0.7, 0.3)


def test_bayes_theorem_medical_example() -> None:
    # Known exact values: P(D)=0.01, sens=0.95, fpr=0.05 -> 0.0095 / 0.059
    res = calculate_bayes_theorem(prior=0.01, sensitivity=0.95, false_positive_rate=0.05)
    expected_evidence = 0.95 * 0.01 + 0.05 * 0.99
    expected_posterior = (0.95 * 0.01) / expected_evidence
    assert pytest.approx(expected_evidence) == res["p_evidence"]
    assert pytest.approx(expected_posterior) == res["posterior"]
    assert pytest.approx(0.95) == res["specificity"]


def test_bayes_theorem_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        calculate_bayes_theorem(prior=0.5, sensitivity=0.0, false_positive_rate=0.0)
    with pytest.raises(ValueError):
        calculate_bayes_theorem(prior=-0.1, sensitivity=0.9, false_positive_rate=0.1)


def test_law_of_large_numbers_convergence() -> None:
    die_res = simulate_law_of_large_numbers("fair_die", n_trials=25_000, n_paths=2, seed=42)
    assert pytest.approx(3.5) == die_res["expected_value"]
    assert abs(die_res["final_means"][0] - 3.5) < 0.05

    exp_res = simulate_law_of_large_numbers("exponential", n_trials=20_000, params={"lam": 2.0}, seed=42)
    assert pytest.approx(0.5) == exp_res["expected_value"]
    assert pytest.approx(0.25) == exp_res["variance"]
    assert abs(exp_res["final_means"][0] - 0.5) < 0.03

    with pytest.raises(ValueError):
        simulate_law_of_large_numbers("uniform", n_trials=100, params={"a": 5.0, "b": 5.0})
