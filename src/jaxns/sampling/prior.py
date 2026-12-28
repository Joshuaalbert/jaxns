"""Unconditional prior draws for children of the negative sentinel."""

import jax
from jax import numpy as jnp
from jaxctx import CtxParams

from jaxns.mixed_precision import mp_policy
from jaxns.model import Model
from jaxns.sampling.evaluation import evaluate_ready
from jaxns.types import BoolArray, FloatArray, IntArray, PRNGKey, UType


def sample_prior_batch(
        keys: PRNGKey,
        model: Model,
        args: tuple,
        params: CtxParams | None,
        *,
        valid: BoolArray,
        likelihood_batch_size: int | None,
) -> tuple[UType, FloatArray, IntArray]:
    """Draw sentinel children, retaining zero and NaN-mapped likelihoods.

    The model maps NaN to -inf. Redrawing either kind of zero would condition
    the prior and lose its normalization. Inactive vector lanes are only filler.
    """
    points = jax.vmap(lambda key: model.sample_U(key, args=args, params=params))(keys)

    def likelihood(u):
        return model.log_likelihood(u, args=args, params=params).astype(mp_policy.measure_dtype)

    values = evaluate_ready(
        likelihood, points, valid, jnp.full(valid.shape, -jnp.inf, mp_policy.measure_dtype),
        likelihood_batch_size,
    )
    return points, values, valid.astype(mp_policy.count_dtype)
