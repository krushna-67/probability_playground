"""Probability distribution computations and Central Limit Theorem simulator."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def evaluate_bernoulli(p: float) -> dict[str, Any]:
    """Compute PMF, CDF, mean, and variance for Bernoulli(p)."""
    if not isinstance(p, (int, float)) or np.isnan(p) or p < 0.0 or p > 1.0:
        raise ValueError("Success probability p must be between 0 and 1.")
    p = float(p)
    x = np.array([0, 1], dtype=int)
    pmf = stats.bernoulli.pmf(x, p)
    cdf = stats.bernoulli.cdf(x, p)
    mean = p
    variance = p * (1.0 - p)
    return {
        "name": "Bernoulli",
        "x": x,
        "pmf": pmf,
        "cdf": cdf,
        "mean": mean,
        "variance": variance,
        "std": float(np.sqrt(variance)),
    }


def evaluate_binomial(n: int, p: float) -> dict[str, Any]:
    """Compute PMF, CDF, mean, and variance for Binomial(n, p)."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or int(n) < 1:
        raise ValueError("Number of trials n must be a positive integer (>= 1).")
    if not isinstance(p, (int, float)) or np.isnan(p) or p < 0.0 or p > 1.0:
        raise ValueError("Success probability p must be between 0 and 1.")
    n = int(n)
    p = float(p)
    x = np.arange(0, n + 1, dtype=int)
    pmf = stats.binom.pmf(x, n, p)
    cdf = stats.binom.cdf(x, n, p)
    mean = n * p
    variance = n * p * (1.0 - p)
    return {
        "name": "Binomial",
        "x": x,
        "pmf": pmf,
        "cdf": cdf,
        "mean": float(mean),
        "variance": float(variance),
        "std": float(np.sqrt(variance)),
    }


def evaluate_normal(
    mu: float,
    sigma: float,
    a: float | None = None,
    b: float | None = None,
    num_points: int = 500,
) -> dict[str, Any]:
    """Compute PDF, CDF, mean, variance, and optional interval probability for Normal(mu, sigma)."""
    if not isinstance(mu, (int, float)) or np.isnan(mu):
        raise ValueError("Mean μ must be a finite number.")
    if not isinstance(sigma, (int, float)) or np.isnan(sigma) or sigma <= 0.0:
        raise ValueError("Standard deviation σ must be strictly positive.")
    mu = float(mu)
    sigma = float(sigma)

    x = np.linspace(mu - 4.0 * sigma, mu + 4.0 * sigma, num_points)
    pdf = stats.norm.pdf(x, loc=mu, scale=sigma)
    cdf = stats.norm.cdf(x, loc=mu, scale=sigma)

    interval_prob = None
    if a is not None and b is not None:
        if a > b:
            raise ValueError("Interval lower bound a cannot exceed upper bound b.")
        interval_prob = float(
            stats.norm.cdf(b, loc=mu, scale=sigma)
            - stats.norm.cdf(a, loc=mu, scale=sigma)
        )

    return {
        "name": "Normal",
        "x": x,
        "pdf": pdf,
        "cdf": cdf,
        "mean": mu,
        "variance": sigma ** 2,
        "std": sigma,
        "interval_prob": interval_prob,
    }


def evaluate_poisson(lam: float) -> dict[str, Any]:
    """Compute PMF, CDF, mean, and variance for Poisson(λ)."""
    if not isinstance(lam, (int, float)) or np.isnan(lam) or lam <= 0.0:
        raise ValueError("Rate parameter λ must be strictly positive.")
    lam = float(lam)
    max_k = max(12, int(np.ceil(lam + 5.0 * np.sqrt(lam) + 5)))
    x = np.arange(0, max_k + 1, dtype=int)
    pmf = stats.poisson.pmf(x, mu=lam)
    cdf = stats.poisson.cdf(x, mu=lam)
    return {
        "name": "Poisson",
        "x": x,
        "pmf": pmf,
        "cdf": cdf,
        "mean": lam,
        "variance": lam,
        "std": float(np.sqrt(lam)),
    }


def evaluate_uniform(a: float, b: float, num_points: int = 500) -> dict[str, Any]:
    """Compute PDF, CDF, mean, and variance for Continuous Uniform(a, b)."""
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        raise ValueError("Bounds a and b must be numbers.")
    if np.isnan(a) or np.isnan(b):
        raise ValueError("Bounds a and b cannot be NaN.")
    a = float(a)
    b = float(b)
    if b <= a:
        raise ValueError("Upper bound b must be strictly greater than lower bound a.")

    width = b - a
    pad = 0.25 * width
    x = np.linspace(a - pad, b + pad, num_points)
    pdf = stats.uniform.pdf(x, loc=a, scale=width)
    cdf = stats.uniform.cdf(x, loc=a, scale=width)
    mean = 0.5 * (a + b)
    variance = (width ** 2) / 12.0

    return {
        "name": "Uniform",
        "x": x,
        "pdf": pdf,
        "cdf": cdf,
        "mean": float(mean),
        "variance": float(variance),
        "std": float(np.sqrt(variance)),
    }


def _population_spec(
    distribution: str,
    params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Return theoretical moments, support type, and sampler for a population distribution."""
    params = params or {}

    if distribution == "Uniform":
        a = float(params.get("a", 0.0))
        b = float(params.get("b", 10.0))
        if b <= a:
            raise ValueError("Uniform upper bound b must be greater than lower bound a.")
        mean = 0.5 * (a + b)
        var = ((b - a) ** 2) / 12.0
        pad = 0.15 * (b - a)
        x_grid = np.linspace(a - pad, b + pad, 400)
        density = stats.uniform.pdf(x_grid, loc=a, scale=b - a)
        return {
            "is_discrete": False,
            "mean": mean,
            "std": float(np.sqrt(var)),
            "x_grid": x_grid,
            "density": density,
            "sampler": lambda rng, shape: rng.uniform(a, b, size=shape),
        }

    if distribution == "Exponential":
        lam = float(params.get("lam", 1.0))
        if lam <= 0.0:
            raise ValueError("Exponential rate λ must be strictly positive.")
        mean = 1.0 / lam
        std = 1.0 / lam
        x_grid = np.linspace(0.0, 6.0 / lam, 400)
        density = stats.expon.pdf(x_grid, scale=1.0 / lam)
        return {
            "is_discrete": False,
            "mean": mean,
            "std": std,
            "x_grid": x_grid,
            "density": density,
            "sampler": lambda rng, shape: rng.exponential(scale=1.0 / lam, size=shape),
        }

    if distribution == "Poisson":
        lam = float(params.get("lam", 3.0))
        if lam <= 0.0:
            raise ValueError("Poisson rate λ must be strictly positive.")
        mean = lam
        std = float(np.sqrt(lam))
        max_k = max(12, int(np.ceil(lam + 5.0 * std + 4)))
        x_grid = np.arange(0, max_k + 1)
        density = stats.poisson.pmf(x_grid, mu=lam)
        return {
            "is_discrete": True,
            "mean": mean,
            "std": std,
            "x_grid": x_grid,
            "density": density,
            "sampler": lambda rng, shape: rng.poisson(lam=lam, size=shape).astype(float),
        }

    if distribution == "Bernoulli":
        p = float(params.get("p", 0.2))
        if p <= 0.0 or p >= 1.0:
            raise ValueError("Bernoulli p for CLT must be strictly between 0 and 1.")
        mean = p
        std = float(np.sqrt(p * (1.0 - p)))
        x_grid = np.array([0, 1])
        density = np.array([1.0 - p, p])
        return {
            "is_discrete": True,
            "mean": mean,
            "std": std,
            "x_grid": x_grid,
            "density": density,
            "sampler": lambda rng, shape: rng.binomial(1, p, size=shape).astype(float),
        }

    if distribution == "Bimodal Mixture":
        mu1, mu2, s = -2.5, 2.5, 0.75
        mean = 0.5 * (mu1 + mu2)
        var = (s ** 2) + ((mu1 - mu2) ** 2) / 4.0
        std = float(np.sqrt(var))
        x_grid = np.linspace(-6.0, 6.0, 400)
        density = 0.5 * stats.norm.pdf(x_grid, mu1, s) + 0.5 * stats.norm.pdf(
            x_grid, mu2, s
        )

        def _sample_bimodal(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
            comp = rng.binomial(1, 0.5, size=shape)
            centers = np.where(comp == 1, mu2, mu1)
            return centers + rng.normal(0.0, s, size=shape)

        return {
            "is_discrete": False,
            "mean": mean,
            "std": std,
            "x_grid": x_grid,
            "density": density,
            "sampler": _sample_bimodal,
        }

    if distribution == "Normal":
        mu = float(params.get("mu", 0.0))
        sigma = float(params.get("sigma", 2.0))
        if sigma <= 0.0:
            raise ValueError("Normal σ must be strictly positive.")
        x_grid = np.linspace(mu - 4.0 * sigma, mu + 4.0 * sigma, 400)
        density = stats.norm.pdf(x_grid, loc=mu, scale=sigma)
        return {
            "is_discrete": False,
            "mean": mu,
            "std": sigma,
            "x_grid": x_grid,
            "density": density,
            "sampler": lambda rng, shape: rng.normal(mu, sigma, size=shape),
        }

    raise ValueError(f"Unsupported population distribution: {distribution}")


def simulate_central_limit_theorem(
    distribution: str,
    sample_size: int,
    n_samples: int,
    params: dict[str, float] | None = None,
    seed: int | None = None,
    pop_preview_size: int = 5000,
) -> dict[str, Any]:
    """Run a Central Limit Theorem simulation and compare against the theoretical Normal curve."""
    if not isinstance(sample_size, (int, np.integer)) or isinstance(sample_size, bool):
        raise ValueError("Sample size n must be an integer.")
    if not isinstance(n_samples, (int, np.integer)) or isinstance(n_samples, bool):
        raise ValueError("Number of samples must be an integer.")
    sample_size = int(sample_size)
    n_samples = int(n_samples)
    if sample_size < 1 or sample_size > 1000:
        raise ValueError("Sample size n must be between 1 and 1,000.")
    if n_samples < 10 or n_samples > 10_000:
        raise ValueError("Number of samples must be between 10 and 10,000.")

    spec = _population_spec(distribution, params)
    rng = np.random.default_rng(seed)

    population_draws = spec["sampler"](rng, (pop_preview_size,))
    samples = spec["sampler"](rng, (n_samples, sample_size))
    sample_means = np.mean(samples, axis=1)

    pop_mean_theo = float(spec["mean"])
    pop_std_theo = float(spec["std"])
    se_theo = pop_std_theo / float(np.sqrt(sample_size))

    obs_mean_of_means = float(np.mean(sample_means))
    obs_se = float(np.std(sample_means, ddof=1))

    # Build theoretical Normal(mu, (sigma/sqrt(n))^2) overlay spanning the sampling distribution
    x_min = min(float(np.min(sample_means)), pop_mean_theo - 4.0 * se_theo)
    x_max = max(float(np.max(sample_means)), pop_mean_theo + 4.0 * se_theo)
    if x_max <= x_min:
        x_min -= 1.0
        x_max += 1.0
    normal_x = np.linspace(x_min, x_max, 400)
    normal_pdf = stats.norm.pdf(normal_x, loc=pop_mean_theo, scale=se_theo)

    skewness = float(stats.skew(sample_means)) if obs_se > 1e-12 else 0.0
    excess_kurtosis = float(stats.kurtosis(sample_means)) if obs_se > 1e-12 else 0.0

    shapiro_stat = None
    shapiro_p = None
    if 3 <= n_samples <= 5000 and obs_se > 1e-12:
        shapiro_res = stats.shapiro(sample_means)
        shapiro_stat = float(shapiro_res.statistic)
        shapiro_p = float(shapiro_res.pvalue)

    return {
        "distribution": distribution,
        "is_discrete": spec["is_discrete"],
        "sample_size": sample_size,
        "n_samples": n_samples,
        "population_draws": population_draws,
        "pop_x_grid": spec["x_grid"],
        "pop_density": spec["density"],
        "sample_means": sample_means,
        "pop_mean_theo": pop_mean_theo,
        "pop_std_theo": pop_std_theo,
        "se_theo": float(se_theo),
        "obs_mean_of_means": obs_mean_of_means,
        "obs_se": obs_se,
        "normal_x": normal_x,
        "normal_pdf": normal_pdf,
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "shapiro_stat": shapiro_stat,
        "shapiro_p": shapiro_p,
    }
