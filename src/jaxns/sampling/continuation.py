"""Barrier-free continuation of fixed-width slice-sampling batches."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import jax
from jax import numpy as jnp
from jax import random

from jaxns.mixed_precision import mp_policy
from jaxns.model import Model
from jaxns.pytree import PureDataclassPytree, TreeField
from jaxns.samples import PhantomSamples
from jaxns.sampling.evaluation import evaluate_ready
from jaxns.sampling.protocol import (
    ConstrainedSampleBatch,
    ConstrainedSampleRequest,
)
from jaxns.sampling.slice import Chord, _slice_keys, retry_chord, start_chord
from jaxns.types import BoolArray, FloatArray, IntArray, PRNGKey, UType

if TYPE_CHECKING:
    from jaxns.constrained_sampler import UniDimSliceSampler


@dataclasses.dataclass(slots=True, frozen=True)
class SliceBatchState(PureDataclassPytree):
    """Logical slice chains continued between batched likelihood calls."""

    anchor: UType  # [S, ...] last accepted point in each chain
    log_likelihood: FloatArray  # [S]
    directions: UType  # [S, T, ...] direction for each transition
    chord: Chord  # [S, ...] one ready proposal, interval and retry key per lane
    transition_keys: PRNGKey  # [S, T, 2]
    transition_index: IntArray  # [S]
    done: BoolArray  # [S]
    num_likelihood_evaluations: IntArray  # [S] logical calls only
    phantom_samples: UType  # [S, P, ...] retained start prefix
    phantom_log_likelihoods: FloatArray  # [S, P]


SliceBatchState.register_pytree()


def _initialise_slice_chains(
        sampler: UniDimSliceSampler,
        request: ConstrainedSampleRequest,
) -> SliceBatchState:
    """Prepare one unevaluated proposal per logical slice chain."""
    num_slices = sampler.num_slices
    num_phantom = sampler.num_phantom()

    def draw_direction_stream(key, seed_u, seed_id):
        # Match the scalar chain's keys. The direction law is frozen for this
        # seed, so the whole stream can be drawn before evaluating proposals.
        template = TreeField(seed_u)
        direction_key, sample_key = random.split(key, 2)
        initial = sampler.slice_direction(direction_key, template, request.directions, seed_id).tree
        sample_key, initial_key = random.split(sample_key, 2)
        later_keys = random.split(sample_key, num_slices - 1)
        transition_keys = jnp.concatenate([initial_key[None], later_keys])

        def next_direction(unused, transition_key):
            after_key = _slice_keys(transition_key, sampler._periodic)[-1]
            return None, sampler.slice_direction(after_key, template, request.directions, seed_id).tree

        # Scanning keeps scalar floating-point reduction order on difficult
        # contours. Batching over transitions could change the accepted chord.
        _, later = jax.lax.scan(next_direction, None, transition_keys[:-1])
        directions = jax.tree.map(
            lambda first, rest: jnp.concatenate([first[None], rest]),
            initial, later,
        )
        return directions, transition_keys

    directions, transition_keys = jax.vmap(draw_direction_stream)(
        request.keys, request.seed_points.U0, request.seed_id_array(),
    )

    def initialise_one(
            valid,
            log_L_constraint,
            seed_u,
            seed_log_likelihood,
            chain_directions,
            chain_transition_keys,
    ):

        direction = TreeField(jax.tree.map(lambda values: values[0], chain_directions))
        chord = start_chord(
            chain_transition_keys[0], TreeField(seed_u), direction, sampler._periodic,
        )
        phantom_samples = jax.tree.map(
            lambda value: jnp.zeros(
                (num_phantom,) + value.shape,
                value.dtype,
            ),
            seed_u,
        )
        return SliceBatchState(
            anchor=seed_u,
            chord=chord,
            log_likelihood=jnp.asarray(
                seed_log_likelihood,
                log_L_constraint.dtype,
            ),
            directions=chain_directions,
            transition_keys=chain_transition_keys,
            transition_index=jnp.asarray(0, mp_policy.index_dtype),
            # Padding cannot extend the loop or consume logical calls.
            done=jnp.bitwise_not(valid),
            num_likelihood_evaluations=jnp.asarray(
                0,
                mp_policy.count_dtype,
            ),
            phantom_samples=phantom_samples,
            phantom_log_likelihoods=jnp.full(
                (num_phantom,),
                -jnp.inf,
                log_L_constraint.dtype,
            ),
        )

    return jax.vmap(initialise_one)(
        request.valid,
        request.log_L_constraints,
        request.seed_points.U0,
        request.seed_points.log_L0,
        directions,
        transition_keys,
    )


def _continue_slice_chains(
        sampler: UniDimSliceSampler,
        request: ConstrainedSampleRequest,
        *,
        model: Model,
        args=(),
        params=None,
) -> ConstrainedSampleBatch:
    """Batch ready likelihoods while each logical chain advances freely.

    Each active chain has exactly one proposal. Its next transition can
    start while other chains are still shrinking their previous brackets.

    As with the complete-chain reference, the enclosing local or worker
    program owns JIT compilation so registered non-array session objects remain
    captured Python closure values.
    """
    num_slices = sampler.num_slices
    num_phantom = sampler.num_phantom()
    assert 0 <= num_phantom <= num_slices - 1, (
        "num_phantom() should be in [0, num_slices - 1]"
    )

    def evaluate_one(u_sample):
        return model.log_likelihood(
            u_sample,
            args=args,
            params=params,
        ).astype(request.log_L_constraints.dtype)

    def consume_one(chain, log_likelihood, active, constraint):
        def consume(active_chain):
            transition_index = active_chain.transition_index
            active_chain = dataclasses.replace(
                active_chain,
                log_likelihood=log_likelihood,
                num_likelihood_evaluations=(
                    active_chain.num_likelihood_evaluations
                    + jnp.asarray(1, mp_policy.count_dtype)
                ),
            )

            def accept(accepted_chain):
                if num_phantom == 0:
                    phantom_samples = accepted_chain.phantom_samples
                    phantom_log_likelihoods = (
                        accepted_chain.phantom_log_likelihoods
                    )
                else:
                    phantom_index = jnp.minimum(
                        transition_index,
                        num_phantom - 1,
                    )
                    retain = transition_index < num_phantom
                    phantom_samples = jax.tree.map(
                        lambda history, value: history.at[
                            phantom_index
                        ].set(
                            jnp.where(
                                retain,
                                value,
                                history[phantom_index],
                            )
                        ),
                        accepted_chain.phantom_samples,
                        accepted_chain.chord.point.tree,
                    )
                    phantom_log_likelihoods = (
                        accepted_chain.phantom_log_likelihoods.at[
                            phantom_index
                        ].set(
                            jnp.where(
                                retain,
                                log_likelihood,
                                accepted_chain.phantom_log_likelihoods[
                                    phantom_index
                                ],
                            )
                        )
                    )
                next_index = transition_index + jnp.asarray(
                    1,
                    mp_policy.index_dtype,
                )
                finished = next_index == num_slices
                accepted_chain = dataclasses.replace(
                    accepted_chain,
                    anchor=accepted_chain.chord.point.tree,
                    phantom_samples=phantom_samples,
                    phantom_log_likelihoods=phantom_log_likelihoods,
                    transition_index=next_index,
                    done=finished,
                )

                def prepare_next(unfinished_chain):
                    # A batched ``cond`` traces this branch for a finished lane
                    # too. The safe index makes that unused value explicit and
                    # avoids relying on out-of-range gather clamping.
                    safe_index = jnp.minimum(next_index, num_slices - 1)
                    direction = TreeField(
                        jax.tree.map(
                            lambda values: values[safe_index],
                            unfinished_chain.directions,
                        )
                    )
                    chord = start_chord(
                        unfinished_chain.transition_keys[safe_index],
                        TreeField(unfinished_chain.anchor),
                        direction,
                        sampler._periodic,
                    )
                    return dataclasses.replace(unfinished_chain, chord=chord)

                return jax.lax.cond(
                    finished,
                    lambda value: value,
                    prepare_next,
                    accepted_chain,
                )

            def reject(rejected_chain):
                direction = TreeField(jax.tree.map(
                    lambda values: values[transition_index], rejected_chain.directions,
                ))
                chord = retry_chord(
                    rejected_chain.chord, TreeField(rejected_chain.anchor),
                    direction, sampler._periodic,
                )
                return dataclasses.replace(rejected_chain, chord=chord)

            return jax.lax.cond(
                log_likelihood > constraint,
                accept,
                reject,
                active_chain,
            )

        return jax.lax.cond(
            active,
            consume,
            lambda value: value,
            chain,
        )

    def continue_condition(state):
        return jnp.any(jnp.bitwise_not(state.done))

    def continue_body(state):
        active = jnp.bitwise_not(state.done)
        log_likelihoods = evaluate_ready(
            evaluate_one, state.chord.point.tree, active, state.log_likelihood,
            sampler.likelihood_batch_size,
        )
        return jax.vmap(consume_one)(
            state,
            log_likelihoods,
            active,
            request.log_L_constraints,
        )

    state = jax.lax.while_loop(
        continue_condition,
        continue_body,
        _initialise_slice_chains(sampler, request),
    )
    phantom_samples = PhantomSamples(
        U_samples=state.phantom_samples,
        log_L=state.phantom_log_likelihoods,
        valid_mask=request.valid & (num_phantom > 0),
    )
    return ConstrainedSampleBatch(
        U_samples=state.anchor,
        log_likelihoods=state.log_likelihood,
        num_likelihood_evaluations=state.num_likelihood_evaluations,
        phantom_samples=phantom_samples,
    )
