"""Differentiable timing likelihood shared by local and remote JAXNS workers."""

import jax
import jax.numpy as jnp
from tensorflow_probability.substrates.jax import distributions as tfd

from benchmarks.pulsar.system import (
    AMP,
    CENT,
    DIM,
    FIRST,
    KDEL,
    NOISE,
    SCALE,
    TIMES,
    TRAIN,
    WIDTH,
    F,
)
from benchmarks.pulsar.timing import Campaign
from jaxns.priors import Prior


def log_likelihood(w: jax.Array, data: Campaign) -> jax.Array:
    """Evaluate in rotated Gaussian coordinates, marginalizing the unknown gap."""
    rotation, base, coeff, ii, jj, schedule, y = data
    z = w @ rotation
    q = CENT + SCALE * z
    t = TIMES[:TRAIN]
    features = jnp.concatenate((z, z[ii] * z[jj]))
    o = base + (features @ coeff).reshape(base.shape)
    # The three measured channel phases share a common emission clock.
    dt = (schedule - o[:, 1]) / (1 - o[:, 4])
    f = q[17]
    tau = t + o[:, 0] + dt
    phi = q[23] + (f - F) * t + f * (o[:, 0] + dt) + 0.5 * q[24] * tau**2 - o[:, 2]
    residual = phi[:, None] - y[:, :3] - (q[28] - 100) * KDEL[None, :]
    # Each campaign is internally phase-connected. A has a reference
    # pulse. B has one common integer offset across channels and visits.
    sa, sb, sw = NOISE, AMP, WIDTH
    # Center once per visit block to avoid subtracting large pulse counts
    # in each of the five terms of the Gaussian mixture.
    gap = residual[FIRST:].mean()
    centre_k = jnp.rint(gap)
    offsets = centre_k + jnp.arange(-2, 3, dtype=jnp.float64)
    penalty = jax.scipy.special.logsumexp(
        -0.5 * residual[FIRST:].size * ((gap - offsets) / sa) ** 2
    )
    errors = jnp.sum(residual[:FIRST] ** 2) + jnp.sum((residual[FIRST:] - gap) ** 2)
    beta = o[:, 3]
    alpha = jnp.deg2rad(q[25])
    sigma = jnp.deg2rad(jnp.exp(q[26]))
    peak = jnp.exp(-0.5 * ((beta - alpha) / sigma) ** 2)
    width = sigma / jnp.sqrt(jnp.sin(alpha) * jnp.sin(beta))
    chi2 = errors / sa**2 + jnp.sum(((peak - y[:, 3]) / sb) ** 2 + ((width - y[:, 4]) / sw) ** 2)
    return -TRAIN * jnp.log((2 * jnp.pi) ** 2.5 * sa**3 * sb * sw) - 0.5 * chi2 + penalty


def prior_model(data: Campaign) -> jax.Array:
    """The orthogonal rotation preserves this independent standard normal prior."""
    w = Prior(
        tfd.Normal(jnp.zeros(DIM, jnp.float64), jnp.ones(DIM, jnp.float64)), name="w"
    ).realise()
    return log_likelihood(w, data)
