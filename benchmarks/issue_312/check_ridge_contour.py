"""Compare constrained-kernel movement on stationary seeds on the stiff ridge.

From the repository root run with PYTHONPATH=src JAX_PLATFORMS=cpu.
"""

import dataclasses
import time

import jax
import numpy as np
from jax import numpy as jnp
from jax import random

from cicd.tests.stiff_ridge import PEAK_LOG_L, ridge_log_likelihood
from jaxns.constrained_sampler import ReflectionSampler, UniDimSliceSampler
from jaxns.samples import SeedPoint
from jaxns.sampling.covariance import DirectionContext
from jaxns.sampling.protocol import ConstrainedSampleRequest


class Ridge:
    def log_likelihood(self, x, args=(), params=None):
        return ridge_log_likelihood(x) - PEAK_LOG_L


def constrained_draws(generator: np.random.Generator, count: int) -> jax.Array:
    """The residuals form a uniform 15-ball and the curved shear has unit Jacobian."""
    residuals = generator.normal(size=(count, 15))
    radii = generator.uniform(size=count) ** (1 / 15) * np.sqrt(20.0)
    residuals *= (radii / np.linalg.norm(residuals, axis=1))[:, None]
    points = generator.uniform(size=(count, 18))
    points[:, 0] = 0.5 + 0.3 * np.sin(2 * np.pi * points[:, 1]) + 1e-5 * residuals[:, 0]
    points[:, 2:16] = 0.5 + 0.05 * residuals[:, 1:]
    return jnp.asarray(points)


def main() -> None:
    generator = np.random.default_rng(20261212)
    model = Ridge()
    count = 512
    seeds = constrained_draws(generator, count)
    values = jax.vmap(model.log_likelihood)(seeds)
    request = ConstrainedSampleRequest(
        keys=random.split(random.PRNGKey(315), count),
        valid=jnp.ones(count, bool),
        from_root=jnp.zeros(count, bool),
        log_L_constraints=jnp.full(count, -10.0),
        seed_points=SeedPoint(U0=seeds, log_L0=values),
    )
    # Independent reference ensemble isolates the fixed-contour transition
    # law from adaptive refresh timing, ancestry and the tree's shrinkage.
    population = constrained_draws(generator, count)
    covariance = np.cov(population.T)
    covariance += 1e-8 * np.trace(covariance) / 18 * np.eye(18)
    bank = population[:32]
    context = DirectionContext(
        cholesky=jnp.asarray(np.linalg.cholesky(covariance)),
        donors=bank,
        donor_ids=jnp.arange(32),
        donor_log_l=jax.vmap(model.log_likelihood)(bank),
    )
    arms = [
        ("isotropic", UniDimSliceSampler(90, whiten=False), None),
        ("whitening", UniDimSliceSampler(90), context),
        ("pair25", UniDimSliceSampler(90, differential_probability=0.25), context),
        (
            "exact_hessian",
            UniDimSliceSampler(90, use_exact_hessian=True),
            DirectionContext(peak=jnp.max(values)),
        ),
        ("reflection", ReflectionSampler(
            num_cycles=9, num_bounces=10, step_size=0.003,
            coordinate_slices=False, adapt_step_size=False, adapt_velocity=False,
        ), None),
    ]
    for name, kernel, geometry in arms:
        started = time.monotonic()
        result = jax.jit(lambda req, sampler=kernel: sampler.get_samples(req, model=model))(
            dataclasses.replace(request, directions=geometry),
        )
        children = np.asarray(result.U_samples)
        assert np.all(np.asarray(result.log_likelihoods) > -10.0)
        assert np.all((children >= 0.0) & (children <= 1.0))
        displacement = children[:, [1, 16]] - np.asarray(seeds)[:, [1, 16]]
        print(
            name,
            "calls/child",
            np.mean(result.num_likelihood_evaluations),
            "x1/x16 RMS",
            np.sqrt(np.mean(displacement**2, axis=0)),
            "x1/x16 widths",
            np.std(children[:, [1, 16]], axis=0),
            "seconds including compilation",
            round(time.monotonic() - started, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
