"""Unit tests for probability distributions, CLT simulator, Teach Mode, and Quiz Bank."""

from __future__ import annotations

import numpy as np
import pytest

from utils.distributions import (
    evaluate_bernoulli,
    evaluate_binomial,
    evaluate_normal,
    evaluate_poisson,
    evaluate_uniform,
    simulate_central_limit_theorem,
)
from utils.quiz_data import QUIZ_BANK
from utils.teach_content import TEACH_CONCEPTS


def test_bernoulli_and_binomial() -> None:
    bern = evaluate_bernoulli(0.3)
    assert pytest.approx(0.3) == bern["mean"]
    assert pytest.approx(0.21) == bern["variance"]
    assert pytest.approx(1.0) == float(np.sum(bern["pmf"]))

    binom = evaluate_binomial(n=10, p=0.4)
    assert pytest.approx(4.0) == binom["mean"]
    assert pytest.approx(2.4) == binom["variance"]
    assert pytest.approx(1.0) == float(np.sum(binom["pmf"]))
    assert pytest.approx(1.0) == float(binom["cdf"][-1])

    with pytest.raises(ValueError):
        evaluate_binomial(n=0, p=0.5)
    with pytest.raises(ValueError):
        evaluate_bernoulli(p=1.5)


def test_normal_distribution() -> None:
    norm = evaluate_normal(mu=100.0, sigma=15.0, a=85.0, b=115.0)
    assert pytest.approx(100.0) == norm["mean"]
    assert pytest.approx(225.0) == norm["variance"]
    assert pytest.approx(0.68268949, abs=1e-5) == norm["interval_prob"]

    with pytest.raises(ValueError):
        evaluate_normal(mu=0.0, sigma=0.0)
    with pytest.raises(ValueError):
        evaluate_normal(mu=0.0, sigma=1.0, a=5.0, b=2.0)


def test_poisson_and_uniform() -> None:
    pois = evaluate_poisson(4.5)
    assert pytest.approx(4.5) == pois["mean"]
    assert pytest.approx(4.5) == pois["variance"]
    assert pytest.approx(np.exp(-4.5)) == float(pois["pmf"][0])
    assert float(np.sum(pois["pmf"])) > 0.999

    unif = evaluate_uniform(a=2.0, b=10.0)
    assert pytest.approx(6.0) == unif["mean"]
    assert pytest.approx(64.0 / 12.0) == unif["variance"]

    with pytest.raises(ValueError):
        evaluate_poisson(0.0)
    with pytest.raises(ValueError):
        evaluate_uniform(5.0, 5.0)


def test_central_limit_theorem_simulation() -> None:
    # Exponential(lambda=1): mu=1, sigma=1, for n=64 -> SE = 1/8 = 0.125
    clt = simulate_central_limit_theorem(
        distribution="Exponential",
        sample_size=64,
        n_samples=2000,
        params={"lam": 1.0},
        seed=42,
    )
    assert pytest.approx(1.0) == clt["pop_mean_theo"]
    assert pytest.approx(1.0) == clt["pop_std_theo"]
    assert pytest.approx(0.125) == clt["se_theo"]
    assert abs(clt["obs_mean_of_means"] - 1.0) < 0.02
    assert abs(clt["obs_se"] - 0.125) < 0.015

    # Bimodal Mixture should also have accurate moments and shrink SE
    bimodal = simulate_central_limit_theorem(
        distribution="Bimodal Mixture",
        sample_size=36,
        n_samples=1000,
        seed=7,
    )
    expected_var = 0.75 ** 2 + 2.5 ** 2
    assert pytest.approx(0.0) == bimodal["pop_mean_theo"]
    assert pytest.approx(np.sqrt(expected_var) / 6.0) == bimodal["se_theo"]
    assert abs(bimodal["obs_mean_of_means"]) < 0.05

    with pytest.raises(ValueError):
        simulate_central_limit_theorem("Normal", sample_size=0, n_samples=100)
    with pytest.raises(ValueError):
        simulate_central_limit_theorem("Normal", sample_size=10, n_samples=5)


def test_quiz_bank_and_teach_content_integrity() -> None:
    assert len(QUIZ_BANK) >= 30
    ids = [q.id for q in QUIZ_BANK]
    assert len(ids) == len(set(ids))
    difficulties = {q.difficulty for q in QUIZ_BANK}
    assert difficulties == {"Easy", "Intermediate", "Advanced"}
    for q in QUIZ_BANK:
        assert 0 <= q.correct_index < len(q.options)
        assert len(set(q.options)) == len(q.options)
        assert len(q.explanation.strip()) > 10

    assert len(TEACH_CONCEPTS) >= 7
    for concept in TEACH_CONCEPTS.values():
        assert 3 <= len(concept.practice_questions) <= 5
        for pq in concept.practice_questions:
            assert 0 <= pq.correct_index < len(pq.options)
