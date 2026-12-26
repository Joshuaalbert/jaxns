"""Cheap analytic likelihoods for the public JAXNS benchmark examples."""

import math
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from tensorflow_probability.substrates.jax import distributions as tfpd

from cicd.tests.stiff_ridge import REFERENCE_LOG_Z, build_ridge_model
from jaxns.model import Model
from jaxns.priors import Prior

DIMENSION = 18
MODE_AXES = 8
WEAK_MASS = 0.05
ACCURACY_PROBLEMS = ("ridge", "weak", "many")


@dataclass(frozen=True)
class Problem:
    model: Model
    log_z: float


def _cube(dimension: int):
    return Prior(tfpd.Uniform(jnp.zeros(dimension), jnp.ones(dimension)), name="x").realise()


def _normal(x, mean: float, sigma: float):
    """Log density of a Gaussian normalized on [0, 1], including both tails."""
    scale = math.sqrt(2) * sigma
    mass = (math.erf(mean / scale) + math.erf((1 - mean) / scale)) / 2
    return -0.5 * ((x - mean) / sigma) ** 2 - math.log(math.sqrt(2 * math.pi) * sigma * mass)


def _components(x):
    # The smaller component is also narrower, so it is easy to lose early.
    broad = _normal(x, 0.30, 0.065).sum(axis=-1) + math.log1p(-WEAK_MASS)
    weak = _normal(x, 0.70, 0.055).sum(axis=-1) + math.log(WEAK_MASS)
    return broad, weak


def weak_mode():
    broad, weak = _components(_cube(DIMENSION))
    return jnp.logaddexp(broad, weak)


def many_modes():
    # Factorization avoids enumerating 256 components in every likelihood call.
    x = _cube(DIMENSION)
    left = _normal(x[:MODE_AXES], 0.25, 0.045)
    right = _normal(x[:MODE_AXES], 0.75, 0.045)
    modes = (jnp.logaddexp(left, right) - math.log(2)).sum()
    return modes + _normal(x[MODE_AXES:], 0.5, 0.07).sum()


def cheap_gaussian():
    return _normal(_cube(6), 0.5, 0.12).sum()


def problem(name: str) -> Problem:
    if name == "ridge":
        return Problem(build_ridge_model(), REFERENCE_LOG_Z)
    prior = {"weak": weak_mode, "many": many_modes, "cheap": cheap_gaussian}[name]
    return Problem(Model(prior_model=prior), 0.0)


def posterior_error(name: str, x: np.ndarray, log_dp: np.ndarray) -> float:
    """Return the per-run discrepancy of the indicated posterior observable."""
    w = np.exp(log_dp - log_dp.max())
    w /= w.sum()
    if name == "weak":
        # Posterior expectation of component responsibility is its true mass.
        broad, weak = _components(x)
        return float(w @ np.exp(weak - np.logaddexp(broad, weak))) - WEAK_MASS
    if name == "many":
        # By symmetry every binary orthant has exactly equal posterior mass.
        labels = (x[:, :MODE_AXES] > 0.5) @ (1 << np.arange(MODE_AXES))
        masses = np.bincount(labels, weights=w, minlength=2**MODE_AXES)
        return float(0.5 * np.abs(masses - 1 / len(masses)).sum())
    if name == "ridge":
        flat = x[:, [1, 16, 17]]
        widths = np.sqrt(w @ (flat - w @ flat) ** 2)
        return float(np.max(np.abs(widths * math.sqrt(12) - 1)))
    raise ValueError(f"Unknown accuracy problem {name!r}")
