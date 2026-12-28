"""The normalized 18-dimensional curved ridge reported in issue #312."""

import math

import jax
from jax import numpy as jnp
from tensorflow_probability.substrates.jax import distributions as tfpd

from jaxns.model import Model
from jaxns.priors import Prior

DIMENSION = 18
STIFF_SIGMA = 1e-5
GAUSSIAN_SIGMA = 0.05
GAUSSIAN_COUNT = 14
PEAK_LOG_L = -math.log(STIFF_SIGMA * math.sqrt(2 * math.pi)) - (
    GAUSSIAN_COUNT * math.log(GAUSSIAN_SIGMA * math.sqrt(2 * math.pi))
)
# The 14 Gaussians each lose two 10-sigma tails to the cube. For every x1
# the stiff Gaussian is at least 20,000 sigma from either face, so its
# additional truncation is smaller than the smallest representable float.
REFERENCE_LOG_Z = GAUSSIAN_COUNT * math.log1p(-math.erfc(10.0 / math.sqrt(2.0)))


def ridge_log_likelihood(x: jax.Array) -> jax.Array:
    centre = 0.5 + 0.3 * jnp.sin(2.0 * jnp.pi * x[1])
    stiff = (x[0] - centre) / STIFF_SIGMA
    gaussians = (x[2:16] - 0.5) / GAUSSIAN_SIGMA
    return PEAK_LOG_L - 0.5 * (stiff**2 + jnp.sum(gaussians**2))


def _ridge_prior_model():
    x = Prior(
        tfpd.Uniform(jnp.zeros(DIMENSION), jnp.ones(DIMENSION)), name="x"
    ).realise()
    return ridge_log_likelihood(x)


def build_ridge_model() -> Model:
    return Model(prior_model=_ridge_prior_model)
