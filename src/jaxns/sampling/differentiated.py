"""Resumable chord retries for reflection and exact-curvature sampling."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import random
from jax.flatten_util import ravel_pytree

from jaxns.mixed_precision import mp_policy
from jaxns.pytree import TreeField
from jaxns.samples import PhantomSamples
from jaxns.sampling.continuation import Continuation, select_lanes
from jaxns.sampling.evaluation import EvaluationBatch, evaluate_ready
from jaxns.sampling.gradient import (
    DirectionGeometry,
    correct_hessian,
    hessian_geometry,
    hessian_proposal,
    midpoint_trajectory,
)
from jaxns.sampling.protocol import ConstrainedSampleBatch
from jaxns.sampling.reflection import (
    ReflectionStats,
    finish_reflection,
    reflection_direction,
    reflection_inputs,
    reflection_schedule,
)
from jaxns.sampling.slice import Chord, retry_chord, start_chord


class PathState(NamedTuple):
    """Every active row is poised to evaluate a chord proposal."""

    x: jax.Array
    log_l: jax.Array
    calls: jax.Array
    index: jax.Array
    done: jax.Array
    chord: Chord
    direction: jax.Array
    history: jax.Array | None
    values: jax.Array
    path: tuple


class ReflectionPath(NamedTuple):
    directions: jax.Array
    keys: jax.Array
    velocity: jax.Array
    step: jax.Array
    levels: jax.Array | None
    waiting: jax.Array
    previous_calls: jax.Array
    totals: tuple | None


class HessianPath(NamedTuple):
    keys: jax.Array
    scale: jax.Array
    geometry: DirectionGeometry
    accept_key: jax.Array


def _unravel(request):
    return ravel_pytree(jax.tree.map(lambda x: x[0], request.seed_points.U0))[1]


def _settings(request):
    return None if request.directions is None else request.directions.reflection


def _start(sampler, request, coordinates, x, key, direction, path):
    width, dimension = x.shape
    p = sampler.num_phantom()
    chord = jax.vmap(lambda k, u, v: start_chord(
        k, TreeField(u), TreeField(v), sampler._periodic,
    ))(key, x, direction)
    return PathState(
        x, request.seed_points.log_L0, jnp.zeros(width, mp_policy.count_dtype),
        jnp.zeros(width, mp_policy.index_dtype), ~request.valid, chord, direction,
        jnp.zeros((width, p, dimension), x.dtype) if coordinates else None,
        jnp.full((width, p), -jnp.inf, request.log_L_constraints.dtype), path,
    )


def _record(state, mask, index, x, value):
    """Store the post-correction endpoint, including any self-transition."""
    if state.values.shape[1] == 0:
        return state.history, state.values
    rows = jnp.arange(mask.size)
    columns = jnp.where(mask, index, state.values.shape[1])
    history = state.history
    if history is not None:
        history = history.at[rows, columns].set(x, mode="drop")
    return history, state.values.at[rows, columns].set(value, mode="drop")


def _results(sampler, request, state, stats=None):
    unravel = _unravel(request)
    points = None if state.history is None else jax.vmap(jax.vmap(unravel))(state.history)
    return ConstrainedSampleBatch(
        jax.vmap(unravel)(state.x), state.log_l, state.calls,
        PhantomSamples(points, request.valid & (sampler.num_phantom() > 0), state.values),
        stats,
    )


def _chord(state, request, likelihood, size, active):
    values = evaluate_ready(
        lambda x: likelihood(x).astype(state.log_l.dtype),
        state.chord.point.tree, active, state.log_l, size,
    )
    accepted = active & (values > request.log_L_constraints)
    calls = state.calls + active.astype(state.calls.dtype)
    return accepted, values, calls


def _next_chord(sampler, state, accepted, x, keys, directions):
    def prepare(chord, u, key, direction, success):
        return jax.lax.cond(
            success,
            lambda: start_chord(key, TreeField(u), TreeField(direction), sampler._periodic),
            lambda: retry_chord(chord, TreeField(u), TreeField(direction), sampler._periodic),
        )
    return jax.vmap(prepare)(state.chord, x, keys, directions, accepted)


def _start_reflection(sampler, request, coordinates, likelihood, size):
    del likelihood, size
    settings = _settings(request)
    x = jax.vmap(lambda u: ravel_pytree(u)[0])(request.seed_points.U0)
    width, d = x.shape
    cycles = sampler._cycle_count(d)
    if sampler.num_phantom() >= cycles:
        raise ValueError("num_phantom_samples must exclude the final cycle.")

    def initialise(key):
        cycle_keys, axes, levels = reflection_schedule(sampler, key, d, cycles, settings)

        def cycle(k, level):
            return reflection_inputs(sampler, k, level, d, x.dtype, settings)

        def direction(k, axis):
            return reflection_direction(sampler, k, axis, d, x.dtype)

        keys, velocities, steps = jax.vmap(cycle)(cycle_keys, levels)
        keys, directions = jax.vmap(jax.vmap(direction))(keys, axes)
        count = cycles * sampler.slices_per_cycle
        return (keys.reshape((count,) + keys.shape[2:]), directions.reshape(count, d),
                velocities, steps, levels)

    keys, directions, velocities, steps, levels = jax.vmap(initialise)(request.keys)
    totals = None
    if settings is not None:
        stats = ReflectionStats.empty(settings, width)
        totals = stats.count, stats.cost, stats.jump
    path = ReflectionPath(
        directions, keys, velocities, steps, levels, jnp.zeros(width, bool),
        jnp.zeros(width, mp_policy.count_dtype), totals,
    )
    return _start(sampler, request, coordinates, x, keys[:, 0], directions[:, 0], path)


def _advance_reflection(sampler, request, state, evaluate, size):
    path = state.path
    unravel = _unravel(request)
    settings = _settings(request)
    scale = None
    if settings is not None and sampler.adapt_velocity:
        scale = settings.velocity_scale.astype(state.x.dtype)

    def likelihood(x):
        return evaluate(unravel(x))

    ready = ~state.done & ~path.waiting
    accepted, value, calls = _chord(state, request, likelihood, size, ready)
    x = jnp.where(accepted[:, None], state.chord.point.tree, state.x)
    log_l = jnp.where(accepted, value, state.log_l)
    index = state.index + accepted.astype(state.index.dtype)
    # Accumulate complete chords so one late acceptance does not trigger a
    # padded gradient batch at every bounce. Always flush a partial tail.
    waiting = path.waiting | (accepted & (index % sampler.slices_per_cycle == 0))
    # A worker can have as many resident chains as likelihood slots.
    # Waiting for a full gradient batch there would recreate a barrier at
    # every cycle. A final trajectory should always be able to return now.
    target = min(size, max(1, waiting.size // 2))
    terminal = waiting & (index == path.keys.shape[1])
    flush = (waiting.sum() >= target) | jnp.all(waiting | state.done) | jnp.any(terminal)
    bounce = waiting & flush
    rows = jnp.arange(index.size)
    cycle = jnp.maximum(index - 1, 0) // sampler.slices_per_cycle
    calls += bounce.astype(calls.dtype) * (sampler.num_bounces + 1)

    def reflect():
        # Only chains with all ordinary slices accepted enter a trajectory.
        # The same mask applies to every gradient and its terminal likelihood.
        batch = EvaluationBatch(bounce, size)
        y, _ = midpoint_trajectory(
            x, path.velocity[rows, cycle], path.step[rows, cycle], sampler.num_bounces,
            jax.grad(likelihood), sampler._periodic, velocity_scale=scale, batch=batch,
        )
        values = batch.evaluate(lambda u: likelihood(u).astype(log_l.dtype), y, log_l)
        levels = None if path.levels is None else path.levels[rows, cycle]
        result = jax.vmap(lambda *args: finish_reflection(sampler, *args))(
            x, log_l, y, values, request.log_L_constraints, levels,
            calls - path.previous_calls, path.totals,
        )
        return select_lanes(bounce, result, (x, log_l, path.totals))

    x, log_l, totals = jax.lax.cond(
        jnp.any(bounce), reflect, lambda: (x, log_l, path.totals),
    )
    history, values = _record(state, bounce, cycle, x, log_l)
    path = path._replace(
        waiting=waiting & ~bounce, previous_calls=jnp.where(bounce, calls, path.previous_calls),
        totals=totals,
    )
    next_index = jnp.minimum(index, path.keys.shape[1] - 1)
    direction = path.directions[rows, next_index]
    chord = _next_chord(sampler, state, accepted | bounce, x, path.keys[rows, next_index], direction)
    return PathState(
        x, log_l, calls, index, state.done | (bounce & (index == path.keys.shape[1])),
        chord, direction, history, values, path,
    )


def _reflection_results(sampler, request, state):
    settings = _settings(request)
    stats = None
    if settings is not None:
        seed = jax.vmap(lambda x: ravel_pytree(x)[0])(request.seed_points.U0)
        stats = ReflectionStats(
            jnp.broadcast_to(settings.generation, state.calls.shape),
            seed.astype(mp_policy.measure_dtype), *state.path.totals,
        )
    return _results(sampler, request, state, stats)


def _geometry(x, likelihood, scale, mask, size):
    shape = x.shape + (x.shape[-1],)
    h = evaluate_ready(jax.hessian(likelihood), x, mask, jnp.zeros(shape, x.dtype), size)
    return jax.vmap(hessian_geometry)(h, scale)


def _start_hessian(sampler, request, coordinates, likelihood, size):
    x = jax.vmap(lambda u: ravel_pytree(u)[0])(request.seed_points.U0)
    unravel = _unravel(request)
    peak = None if request.directions is None else request.directions.peak
    scale = jnp.ones_like(request.log_L_constraints)
    if peak is not None:
        scale = 2 * (peak - request.log_L_constraints) / ((sampler.hessian_dimension or x.shape[1]) + 2)
    geometry = _geometry(x, lambda u: likelihood(unravel(u)), scale, request.valid, size)
    keys = jax.vmap(lambda k: random.split(k, sampler.num_slices))(request.keys)
    direction, key, accept = jax.vmap(hessian_proposal)(keys[:, 0], x, geometry)
    path = HessianPath(keys, scale, geometry, accept)
    state = _start(sampler, request, coordinates, x, key, direction, path)
    return state._replace(calls=request.valid.astype(state.calls.dtype))


def _advance_hessian(sampler, request, state, evaluate, size):
    unravel = _unravel(request)
    path = state.path

    def likelihood(x):
        return evaluate(unravel(x))

    accepted, values, calls = _chord(state, request, likelihood, size, ~state.done)
    y = state.chord.point.tree
    # The MH step requires a new Hessian even when the direction is rejected.
    proposed = _geometry(y, likelihood, path.scale, accepted, size)
    corrected = jax.vmap(correct_hessian)(
        path.accept_key, state.direction, state.x, state.log_l, path.geometry, y, values, proposed,
    )
    x, log_l, geometry = select_lanes(accepted, corrected, (state.x, state.log_l, path.geometry))
    history, values = _record(state, accepted, state.index, x, log_l)
    index = state.index + accepted.astype(state.index.dtype)
    next_key = path.keys[jnp.arange(index.size), jnp.minimum(index, sampler.num_slices - 1)]
    v, key, accept_key = jax.vmap(hessian_proposal)(next_key, x, geometry)
    v, accept_key = select_lanes(accepted, (v, accept_key), (state.direction, path.accept_key))
    chord = _next_chord(sampler, state, accepted, x, key, v)
    return PathState(
        x, log_l, calls + accepted.astype(calls.dtype), index,
        state.done | (index == sampler.num_slices), chord, v, history, values,
        path._replace(geometry=geometry, accept_key=accept_key),
    )


REFLECTION = Continuation(_start_reflection, _advance_reflection, _reflection_results)
HESSIAN = Continuation(_start_hessian, _advance_hessian, _results)
