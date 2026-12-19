"""Paired full nested runs for the online reflection bias study."""

import argparse
import csv
from pathlib import Path

import jax
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from benchmarks.difficult_problems.main import build_rosenbrock_model
from benchmarks.paper_phantom_conditioning.cases import (
    CSS8_COMPONENT_COVARIANCES,
    CSS8_COMPONENT_MEANS,
    build_cg8,
    build_css8,
)
from cicd.tests.stiff_ridge import REFERENCE_LOG_Z, build_ridge_model
from cicd.tests.test_ns_standard_problems import (
    _jones_scalar_model_case,
    _spike_slab10_model_case,
)
from jaxns.constrained_sampler import ReflectionSampler
from jaxns.core import NestedSampler
from jaxns.model import Model
from jaxns.results import NestedSamplerResults


def problem(name: str) -> tuple[Model, float]:
    if name == "ridge":
        return build_ridge_model(), REFERENCE_LOG_Z
    if name == "rosen":
        return build_rosenbrock_model(10), -43.10835521465388
    factories = {
        "curve": build_cg8,
        "css": build_css8,
        "jones": _jones_scalar_model_case,
        "spike": _spike_slab10_model_case,
    }
    model, reference = factories[name]()
    return model, float(reference)


def posterior_error(name: str, result: NestedSamplerResults, n: int) -> float:
    """One signed observable per problem, using independent reference moments."""
    log_weight = np.asarray(result.log_dp)[:n]
    w = np.exp(log_weight - logsumexp(log_weight))
    if name == "jones":
        phase = np.asarray(result.X_samples["constant"])[:n]
        return w @ np.cos(phase) - (-0.012636450745318203)
    if name == "rosen":
        x = np.asarray(result.X_samples["z"])[:n]
        return w @ (x[:, 0] < 0) - 0.025228411160966947
    x = np.asarray(result.X_samples["x"], dtype=float)[:n]
    if name == "ridge":
        # Second moment about the *known* centre avoids the finite-sample
        # downward bias of a variance about the run's own estimated mean.
        return w @ (x[:, 1] - 0.5) ** 2 - 1 / 12
    if name == "curve":
        return w @ x[:, 0] - 2.644478458054882
    if name == "css":
        means = np.asarray(CSS8_COMPONENT_MEANS)
        cov = np.asarray(CSS8_COMPONENT_COVARIANCES)
        weights = np.ones(2)
        prior_var = 1.0
    else:
        means = np.array([[4] * 3 + [0] * 7, [-3.5] * 3 + [2] * 3 + [0] * 4])
        cov = [
            np.diag([0.03] * 3 + [0.7] * 7),
            np.diag([0.5] * 3 + [0.06] * 3 + [0.9] * 4),
        ]
        weights = np.array([0.4, 0.6])
        prior_var = 9.0
    # Integrate soft component responsibilities, avoiding a hard mode boundary.
    terms = np.stack([
        np.log(weight) + multivariate_normal.logpdf(x, mean, covariance)
        for weight, mean, covariance in zip(weights, means, cov)
    ])
    evidence = np.array([
        weight * multivariate_normal.pdf(mean, cov=covariance + prior_var * np.eye(mean.size))
        for weight, mean, covariance in zip(weights, means, cov)
    ])
    return w @ np.exp(terms[0] - logsumexp(terms, axis=0)) - evidence[0] / evidence.sum()


def run(name: str, start: int, count: int, output: Path, separate: bool = False) -> None:
    model, reference = problem(name)
    # Pin the historical comparison independently of the sampler defaults.
    policies = {
        "fixed": ReflectionSampler(num_cycles=18, adapt_step_size=False, adapt_velocity=False),
        "online": ReflectionSampler(num_cycles=18, adapt_velocity=True),
    }
    if separate:
        policies["step"] = ReflectionSampler(num_cycles=18, adapt_velocity=False)
        policies["velocity"] = ReflectionSampler(
            num_cycles=18, adapt_step_size=False, adapt_velocity=True,
        )
    runners = {
        arm: NestedSampler(
            model=model,
            root_allocation_degree=150,
            allocation_target="uniform",
            collect_phantom_samples=False,
            initial_capacity=13500,
            sampler=sampler,
        )
        for arm, sampler in policies.items()
    }
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "problem", "seed", "arm", "error", "uncert", "moment_error", "calls", "updates", "h"
        ])
        for seed in range(start, start + count):
            for arm, runner in runners.items():
                state = runner.run(jax.random.PRNGKey(seed))
                if bool(state.needs_growth) or int(state.termination_reason):
                    raise RuntimeError(f"Unexpected early stop for {name} {seed} {arm}")
                result = state.to_result()
                n = int(result.total_num_samples)
                assert result.log_L_phantom.shape[1] == 0
                tuning = state.reflection_tuning
                if arm != "fixed":
                    assert int(tuning.settings.generation) > 0
                writer.writerow([
                    name, seed, arm, float(result.log_Z_mean) - reference,
                    float(result.log_Z_uncert), posterior_error(name, result, n),
                    int(result.total_num_likelihood_evaluations),
                    0 if tuning is None else int(tuning.settings.generation),
                    0.003 if tuning is None else float(tuning.settings.step_size),
                ])
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", choices=["ridge", "rosen", "curve", "jones", "css", "spike"])
    parser.add_argument("start", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--separate", action="store_true")
    options = parser.parse_args()
    run(options.problem, options.start, options.count, options.output, options.separate)
