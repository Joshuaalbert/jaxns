"""Barrier-free continuation of fixed-width slice-sampling batches."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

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
        retain_coordinates: bool,
        likelihood: Callable,
        size: int,
) -> SliceBatchState:
    """Prepare one unevaluated proposal per logical slice chain."""
    del likelihood, size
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
            phantom_samples=phantom_samples if retain_coordinates else None,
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


def _advance_slices(sampler, request, state, likelihood, size):
    """Consume one proposal and prepare the next chord or retry."""
    num_slices = sampler.num_slices
    num_phantom = sampler.num_phantom()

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
                    # Final classics and transitions after a bounded prefix
                    # use an out-of-range index and are discarded.
                    phantom_samples = None
                    if accepted_chain.phantom_samples is not None:
                        phantom_samples = jax.tree.map(
                            lambda history, value: history.at[transition_index].set(
                                value, mode="drop",
                            ),
                            accepted_chain.phantom_samples,
                            accepted_chain.chord.point.tree,
                        )
                    phantom_log_likelihoods = accepted_chain.phantom_log_likelihoods.at[
                        transition_index
                    ].set(log_likelihood, mode="drop")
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

    active = ~state.done
    values = evaluate_ready(
        lambda u: likelihood(u).astype(request.log_L_constraints.dtype),
        state.chord.point.tree, active, state.log_likelihood, size,
    )
    return jax.vmap(consume_one)(state, values, active, request.log_L_constraints)


def _slice_results(sampler, request, state):
    return ConstrainedSampleBatch(
        U_samples=state.anchor,
        log_likelihoods=state.log_likelihood,
        num_likelihood_evaluations=state.num_likelihood_evaluations,
        phantom_samples=PhantomSamples(
            U_samples=state.phantom_samples,
            log_L=state.phantom_log_likelihoods,
            valid_mask=request.valid & (sampler.num_phantom() > 0),
        ),
    )


class Continuation(NamedTuple):
    """All leaves of the resumable state have a leading chain axis."""

    start: Callable
    advance: Callable
    results: Callable


SLICES = Continuation(_initialise_slice_chains, _advance_slices, _slice_results)


def select_lanes(mask, new, old):
    """Select complete chain records. Histories and keys always follow their owner."""
    def choose(x, y):
        return jnp.where(mask.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)

    return jax.tree.map(choose, new, old)


def run_chains(
    sampler, request: ConstrainedSampleRequest, *, model: Model, args=(), params=None,
    likelihood_batch_size: int | None = None, retain_coordinates: bool = True,
) -> ConstrainedSampleBatch:
    """Continuously refill the device from one immutable queue of logical tasks.

    The window is in scientific order. Completion frees a physical slot immediately,
    but each result goes back to its original index before the caller commits it.
    """
    kernel = sampler._continuation()
    width = request.valid.shape[0]
    size = min(width, likelihood_batch_size or 8)
    # More residents than physical slots allow packing differentiated stages.
    slots = min(width, max(8, 2 * size))

    def likelihood(u):
        return model.log_likelihood(u, args=args, params=params)

    initial = kernel.start(sampler, request, retain_coordinates, likelihood, size)
    if slots == width:
        final = jax.lax.while_loop(
            lambda s: jnp.any(~s.done),
            lambda s: kernel.advance(sampler, request, s, likelihood, size),
            initial,
        )
        return kernel.results(sampler, request, final)

    def gather(tree, ids):
        return jax.tree.map(lambda leaf: leaf[ids], tree)

    def run(carry):
        ids, next_id, state, output = carry
        # Context is common to a plan. Only per-chain inputs follow the slots.
        lanes = dataclasses.replace(
            gather(dataclasses.replace(request, directions=None), ids),
            directions=request.directions,
        )
        state = kernel.advance(sampler, lanes, state, likelihood, size)
        done = state.done

        # Most steps only shrink a bracket. Keep the large key and direction
        # arrays untouched until at least one slot can actually be reused.
        def refill_slots():
            finished = kernel.results(sampler, lanes, state)
            destination = jnp.where(done, ids, width)
            results = jax.tree.map(
                lambda x, y: x.at[destination].set(y, mode="drop"), output, finished,
            )
            # A sentinel lane is permanently inactive once the queue runs dry.
            ranks = jnp.cumsum(done, dtype=jnp.int32)
            offered = next_id + ranks - 1
            refill = done & (offered < limit)
            next_ids = jnp.where(done, jnp.where(refill, offered, width), ids)
            updated = select_lanes(refill, gather(initial, offered), state)
            return next_ids, jnp.minimum(next_id + ranks[-1], width), updated, results

        return jax.lax.cond(
            jnp.any(done & (ids < width)), refill_slots, lambda: (ids, next_id, state, output),
        )

    # A short plan can have a large static tail. Stop admitting slots at
    # the last live task, while still supporting interleaved roots and padding.
    limit = jnp.max(jnp.where(request.valid, jnp.arange(width, dtype=jnp.int32) + 1, 0))
    indices = jnp.arange(slots, dtype=jnp.int32)
    first = (indices, jnp.int32(slots), gather(initial, indices),
             kernel.results(sampler, request, initial))
    _, _, _, result = jax.lax.while_loop(
        lambda c: (c[1] < limit) | jnp.any(~c[2].done), run, first,
    )
    return result
