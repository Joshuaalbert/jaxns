"""Synthetic light curves of two gravitationally lensed images of one quasar."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular
from tensorflow_probability.substrates.jax import distributions as tfd

from jaxns.priors import Prior

LAG_LIMIT = 60.0  # days, symmetric uniform prior
TRUE_LAG = 23.5  # image B arrives this many days after A
TRUE_TREND = np.array([0.18, 0.06, -0.045])
SCALES = np.array([0.3, 0.10, 0.08])  # Gaussian priors in magnitudes
TAU = 70.0  # days
SIGMA = 0.16  # stationary standard deviation in magnitudes


Observations = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def observations(visits: int) -> Observations:
    """Simulate the stochastic process directly at the actual source times."""
    if visits < 8:
        raise ValueError("Use at least eight visits per image.")
    rng = np.random.default_rng(275)
    season = np.arange(visits) % 3
    t = np.sort(365 * season + rng.uniform(0, 195, visits))
    x = (t - 460) / 460
    basis = np.column_stack([np.ones_like(x), x, 0.5 * (3 * x * x - 1)])
    design = np.vstack([np.zeros_like(basis), basis])
    noise = rng.uniform(0.026, 0.045, 2 * visits)
    source_time = np.concatenate([t, t - TRUE_LAG])
    order = np.argsort(source_time)
    source = np.empty_like(source_time)
    source[order[0]] = SIGMA * rng.normal()
    for before, after in itertools.pairwise(order):
        decay = np.exp(-(source_time[after] - source_time[before]) / TAU)
        source[after] = decay * source[before] + SIGMA * np.sqrt(1 - decay**2) * rng.normal()
    magnitudes = source + design @ TRUE_TREND + noise * rng.normal(size=2 * visits)
    return t, magnitudes, noise, design


def prior_model(
    t: jax.Array,
    data: jax.Array,
    noise: jax.Array,
    design: jax.Array,
) -> jax.Array:
    """Joint normalized Gaussian likelihood, with analytic source marginalization."""
    lag = Prior(
        tfd.Uniform(jnp.float64(-LAG_LIMIT), jnp.float64(LAG_LIMIT)),
        name="delay_days",
    ).realise()
    trend = Prior(
        tfd.Normal(jnp.zeros(3, jnp.float64), jnp.asarray(SCALES, jnp.float64)),
        name="trend",
    ).realise()
    # A positive delay means the second image shows an earlier source epoch.
    source_time = jnp.concatenate([t, t - lag])
    distance = jnp.abs(source_time[:, None] - source_time[None, :])
    covariance = SIGMA**2 * jnp.exp(-distance / TAU) + jnp.diag(noise**2)
    lower = jnp.linalg.cholesky(covariance)
    residual = solve_triangular(lower, data - design @ trend, lower=True)
    return (
        -0.5 * (data.size * jnp.log(2 * jnp.pi) + residual @ residual)
        - jnp.log(jnp.diag(lower)).sum()
    )
