"""Reference scalar/vmapped execution for constrained-sampling requests."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import jax
from jax import numpy as jnp

from jaxns.mixed_precision import mp_policy
from jaxns.model import Model
from jaxns.samples import PhantomSamples, SeedPoint
from jaxns.sampling.evaluation import evaluate_ready
from jaxns.sampling.prior import sample_prior_batch
from jaxns.sampling.protocol import (
    ConstrainedSampleBatch,
    ConstrainedSampleRequest,
    LikelihoodEvaluation,
    LikelihoodRequest,
)
from jaxns.sampling.reflection import ReflectionStats

if TYPE_CHECKING:
    from jaxns.constrained_sampler import AbstractSampler


def packed_results(sampled, valid: jax.Array) -> ConstrainedSampleBatch:
    """Discard padded counts and feedback before returning to either runner."""
    (points, values, calls, phantoms), stats = sampled

    def mask(x):
        return jnp.where(valid.reshape(valid.shape + (1,) * (x.ndim - 1)), x, 0)

    return ConstrainedSampleBatch(
        U_samples=points,
        log_likelihoods=jnp.where(valid, values, -jnp.inf),
        num_likelihood_evaluations=mask(calls),
        phantom_samples=dataclasses.replace(phantoms, valid_mask=valid & phantoms.valid_mask),
        reflection_stats=jax.tree.map(mask, stats),
    )


def evaluate_request(
        model: Model,
        request: LikelihoodRequest,
        *,
        args=(),
        params=None,
        likelihood_batch_size: int | None = None,
) -> LikelihoodEvaluation:
    """Evaluate likelihoods without involving constrained-chain state."""

    def evaluate_one(U):
        return model.log_likelihood(
            U,
            args=args,
            params=params,
        ).astype(mp_policy.measure_dtype)

    width = jax.tree.leaves(request.U_samples)[0].shape[0]
    return LikelihoodEvaluation(log_likelihoods=evaluate_ready(
        evaluate_one, request.U_samples, jnp.ones(width, bool),
        jnp.zeros(width, mp_policy.measure_dtype), likelihood_batch_size,
    ))


def sample_complete_chains(
        sampler: AbstractSampler,
        request: ConstrainedSampleRequest,
        *,
        model: Model,
        args=(),
        params=None,
) -> ConstrainedSampleBatch:
    """Run the reference complete-chain scalar or ``vmap`` implementation.

    The local depth loop and worker program own the enclosing JIT boundary.
    Keeping this compositional helper undecorated lets those boundaries capture
    registered session objects such as notebook functions in ``args``; a
    nested JIT would instead try to interpret them as dynamic arrays.
    """

    def sample_one(sample_key, constraint, seed_u, seed_log_likelihood, seed_id):
        seed = SeedPoint(U0=seed_u, log_L0=seed_log_likelihood)
        return sampler._sample_chain(
            sample_key,
            constraint,
            seed,
            request.directions,
            seed_id,
            model=model,
            args=args,
            params=params,
        )

    batch_size = request.log_L_constraints.shape[0]
    if batch_size == 1:
        sampled = sample_one(
            request.keys[0],
            request.log_L_constraints[0],
            jax.tree.map(lambda values: values[0], request.seed_points.U0),
            request.seed_points.log_L0[0],
            request.seed_id_array()[0],
        )
        sampled = jax.tree.map(lambda value: value[None], sampled)
    else:
        sampled = jax.vmap(sample_one)(
            request.keys,
            request.log_L_constraints,
            request.seed_points.U0,
            request.seed_points.log_L0,
            request.seed_id_array(),
        )
    (U_samples, log_likelihoods, num_evals, phantom_samples), stats = sampled
    return ConstrainedSampleBatch(
        U_samples=U_samples,
        log_likelihoods=log_likelihoods,
        num_likelihood_evaluations=num_evals,
        phantom_samples=phantom_samples,
        reflection_stats=stats,
    )


def sample_request(
        sampler: AbstractSampler,
        request: ConstrainedSampleRequest,
        *,
        model: Model,
        args=(),
        params=None,
) -> ConstrainedSampleBatch:
    """Execute one local or worker-side constrained-sampling batch.

    Samplers own their batch execution because only the sampler knows whether
    its data-dependent work can be continued between likelihood evaluations.
    The base implementation retains complete-chain ``vmap`` as the reference
    and fallback for samplers without an explicit batching strategy.
    Sentinel lanes draw directly from the prior. Returned phantom data keeps
    likelihoods and one validity flag per chain, without transient coordinates.
    """

    # The scheduler knows the parent identity before it is discarded. Draw
    # roots from the prior directly, so zero likelihood is accepted without
    # inventing a logarithm of the negative sentinel or adding sample metadata.
    from_root = request.valid & request.from_root
    chain_valid = request.valid & ~request.from_root
    width = request.valid.shape[0]
    settings = None if request.directions is None else request.directions.reflection
    empty = ConstrainedSampleBatch(
        reflection_stats=None if settings is None else ReflectionStats.empty(settings, width),
        U_samples=jax.tree.map(jnp.zeros_like, request.seed_points.U0),
        log_likelihoods=jnp.full_like(request.log_L_constraints, -jnp.inf),
        num_likelihood_evaluations=jnp.zeros((width,), mp_policy.count_dtype),
        phantom_samples=PhantomSamples(
            # Scheduled work persists likelihoods only. Drop coordinates here
            # as well as at commit, including for custom constrained samplers.
            U_samples=None,
            log_L=jnp.full(
                (width, sampler.num_phantom()),
                -jnp.inf,
                mp_policy.measure_dtype,
            ),
            valid_mask=jnp.zeros((width,), mp_policy.bool_dtype),
        ),
    )

    def draw_roots(unused):
        U, log_L, num_evals = sample_prior_batch(
            request.keys, model, args, params, valid=from_root,
            likelihood_batch_size=sampler.likelihood_batch_size,
        )
        return dataclasses.replace(
            empty, U_samples=U, log_likelihoods=log_L,
            num_likelihood_evaluations=num_evals,
        )

    def draw_chains(unused):
        # Scalar-chain vmap can execute padded branches too. Give every root
        # or padding lane a real non-root seed/contour, so speculative work
        # cannot get trapped above an empty zero-likelihood support.
        first = jnp.argmax(chain_valid)

        def fill(values):
            mask = chain_valid.reshape((width,) + (1,) * (values.ndim - 1))
            return jnp.where(mask, values, jnp.take(values, first, axis=0))

        chains = dataclasses.replace(
            request,
            valid=chain_valid,
            from_root=jnp.zeros_like(chain_valid),
            log_L_constraints=fill(request.log_L_constraints),
            seed_points=jax.tree.map(fill, request.seed_points),
            seed_ids=fill(request.seed_id_array()),
        )
        sampled = sampler.get_samples(
            chains, model=model, args=args, params=params,
        )
        if sampled.phantom_samples.valid_mask.shape != (width,):
            raise ValueError("Phantom validity must be one scalar per chain.")
        return dataclasses.replace(
            sampled,
            # Custom samplers may count in int32. Scheduled prior and chain
            # branches share the run's count dtype, as stored samples do.
            num_likelihood_evaluations=jnp.where(
                chain_valid, sampled.num_likelihood_evaluations, 0,
            ).astype(mp_policy.count_dtype),
            phantom_samples=dataclasses.replace(
                sampled.phantom_samples,
                U_samples=None,
                valid_mask=sampled.phantom_samples.valid_mask & chain_valid,
            ),
        )

    roots = jax.lax.cond(
        jnp.any(from_root), draw_roots, lambda _: empty, None,
    )
    chains = jax.lax.cond(
        jnp.any(chain_valid), draw_chains, lambda _: empty, None,
    )

    def select(root_values, chain_values):
        mask = from_root.reshape((width,) + (1,) * (root_values.ndim - 1))
        return jnp.where(mask, root_values, chain_values)

    return jax.tree.map(select, roots, chains)
