"""One-dimensional slice transitions and periodic chart geometry."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import numpy as np
from jax import numpy as jnp
from jax import random

from jaxns.mixed_precision import mp_policy
from jaxns.pytree import TreeField
from jaxns.sampling.evaluation import SCALAR, EvaluationBatch
from jaxns.types import FloatArray, IntArray, PRNGKey, UType


@partial(jax.jit, inline=True)
def _sample_direction(key: PRNGKey, u0: TreeField[UType]) -> TreeField[UType]:
    """
    Choose a direction randomly from S^(D-1).

    Args:
        key: PRNG key
        u0: a point in the sample space, used to determine the shape of the direction.

    Returns:
        direction: [D] direction from S^(D-1)
    """
    ndim = u0.ndim()
    if ndim == 1:
        return u0.ones_like()

    # Keep the cube's random stream. A float32 inverse error function can
    # round differently across JAX versions before we even take the norm.
    # Compute the Gaussian transform and normalization in measure precision
    # and round only the final unit vector back to the coordinate dtype.
    def gaussian(k: PRNGKey, x: jax.Array) -> jax.Array:
        if x.dtype == mp_policy.measure_dtype:
            return random.normal(k, x.shape, dtype=x.dtype)
        # The open interval keeps erf_inv finite even for an all-zero draw.
        low = jnp.nextafter(jnp.asarray(-1, x.dtype), jnp.asarray(0, x.dtype))
        u = random.uniform(k, x.shape, dtype=x.dtype, minval=low, maxval=1)
        return jnp.sqrt(2.0) * jax.lax.erf_inv(u.astype(mp_policy.measure_dtype))

    leaves, structure = jax.tree.flatten(u0)
    keys = random.split(key, len(leaves))
    direction = jax.tree.unflatten(
        structure, [gaussian(k, x) for k, x in zip(keys, leaves, strict=True)],
    )
    norm = jnp.maximum(1e-6, direction.norm())
    return jax.tree.map(lambda d, x: (d / norm).astype(x.dtype), direction, u0)


def _periodic_tree(
        point: TreeField[UType],
        periodic: tuple[bool, ...],
) -> TreeField[UType]:
    """Expand static scalar flags to the structure of one U-space point."""
    leaves, structure = jax.tree.flatten(point.tree)
    masks = []
    offset = 0
    for leaf in leaves:
        size = int(np.prod(leaf.shape))
        # [...] mask is constant in the compiled program and aligned to leaf.
        mask = jnp.asarray(
            periodic[offset:offset + size],
            dtype=mp_policy.bool_dtype,
        ).reshape(leaf.shape)
        masks.append(mask)
        offset += size
    if offset != len(periodic):
        raise ValueError(
            "Periodic U-space topology does not match the sampled U shape."
        )
    return TreeField(jax.tree.unflatten(structure, masks))


def _open_chart(
        key: PRNGKey,
        point: TreeField[UType],
        periodic: tuple[bool, ...],
) -> tuple[TreeField[UType], TreeField[UType]]:
    """Translate periodic coordinates into an independent random chart."""
    offset = point.random_uniform_like(key)
    # The offset is state-independent. For a fixed offset this is a
    # measure-preserving torus translation, so mixing over offsets preserves
    # reversibility of the existing cube-bracket transition.
    return _to_chart(point, offset, periodic), offset


def _to_chart(
        point: TreeField[UType],
        offset: TreeField[UType],
        periodic: tuple[bool, ...],
) -> TreeField[UType]:
    """Map a canonical point into an already selected random chart."""
    mask = _periodic_tree(point, periodic)
    return TreeField(jax.tree.map(
        lambda value, shift, select: jnp.where(
            select,
            jnp.mod(value + shift, 1.0),
            value,
        ),
        point.tree,
        offset.tree,
        mask.tree,
    ))


def _close_chart(
        point: TreeField[UType],
        offset: TreeField[UType],
        periodic: tuple[bool, ...],
) -> TreeField[UType]:
    """Return a chart point to canonical U in the half-open unit cube."""
    mask = _periodic_tree(point, periodic)
    return TreeField(jax.tree.map(
        lambda value, shift, select: jnp.where(
            select,
            jnp.mod(value - shift, 1.0),
            value,
        ),
        point.tree,
        offset.tree,
        mask.tree,
    ))


def _slice_keys(
        key: PRNGKey,
        periodic: tuple[bool, ...],
) -> tuple[PRNGKey, PRNGKey, PRNGKey, PRNGKey, PRNGKey]:
    """Assign one independent chart key without perturbing the ordinary path."""
    chart_key = key
    if periodic:
        chart_key, key = random.split(key, 2)
    # Reserve the former step-out stream even though it is unused. Changing
    # the split count would change every subsequent fixed-key trajectory.
    run_key, t_key, step_key, after_key = random.split(key, 4)
    return chart_key, run_key, t_key, step_key, after_key


@partial(jax.jit, inline=True)
def _slice_bounds(
        point_U0: TreeField[UType],
        direction: TreeField[UType],
) -> tuple[FloatArray, FloatArray]:
    """Intersect the line ``point_U0 + direction * t`` with the unit cube.

    Args:
        point_U0: Anchor in the closed unit cube, including its faces.
        direction: Nonzero line direction, with the same structure as the anchor.

    Returns:
        The lower and upper displacement bounds, containing zero. Coordinates
        parallel to a cube face impose no restriction on the line interval.
    """
    leaf_dtype = jax.tree.leaves(point_U0)[0].dtype
    zero = jnp.zeros((), leaf_dtype)
    one = jnp.ones((), leaf_dtype)
    inf = jnp.full((), jnp.inf, leaf_dtype)
    # A stationary coordinate admits every t. Avoid 0/0 on a parallel face
    # before replacing that coordinate's interval with [-inf, inf].
    denominator = jax.tree.map(
        lambda value: jnp.where(value == zero, one, value), direction,
    )
    t0 = -point_U0 / denominator
    t1 = (one - point_U0) / denominator
    # Order each coordinate's two face intersections before intersecting the
    # intervals. Classifying t=0 as both signs would trap exact-face anchors.
    lower = jax.tree.map(
        lambda a, b, d: jnp.where(d == zero, -inf, jnp.minimum(a, b)),
        t0, t1, direction,
    )
    upper = jax.tree.map(
        lambda a, b, d: jnp.where(d == zero, inf, jnp.maximum(a, b)),
        t0, t1, direction,
    )
    left_bound = jax.tree.reduce(
        lambda bound, values: jnp.maximum(bound, jnp.max(values)),
        lower, initializer=-inf,
    )
    right_bound = jax.tree.reduce(
        lambda bound, values: jnp.minimum(bound, jnp.min(values)),
        upper, initializer=inf,
    )
    return left_bound, right_bound


@partial(jax.jit, inline=True)
def _pick_point_in_interval(key: PRNGKey, point_U0: TreeField[UType], direction: TreeField[UType], left: FloatArray,
                            right: FloatArray) -> tuple[TreeField[UType], FloatArray]:
    """
    Select a point along slice in [point_U0 + direction * left, point_U0 + direction * right]

    Args:
        key: PRNG key
        point_U0: [D]
        direction: [D]
        left: left most point (<= 0).
        right: right most point (>= 0).

    Returns:
        point_U: [D]
        t: selection point between [left, right]
    """
    leaf_dtype = jax.tree.leaves(point_U0)[0].dtype
    t = left + random.uniform(key, dtype=leaf_dtype) * (right - left)
    point_U = point_U0 + direction * t
    return point_U, t


@partial(jax.jit, inline=True)
def _shrink_interval(t: FloatArray, left: FloatArray, right: FloatArray) -> tuple[FloatArray, FloatArray]:
    """
    Not successful proposal, so shrink, optionally apply exponential shrinkage.
    """
    zero = jnp.zeros_like(t)
    left = jnp.where(t < zero, t, left)
    right = jnp.where(t > zero, t, right)
    return left, right


class Chord(NamedTuple):
    """One unevaluated proposal with its bracket and retry stream."""

    key: PRNGKey
    left: FloatArray
    right: FloatArray
    t: FloatArray
    point: TreeField[UType]
    offset: TreeField[UType] | None


def start_chord(
    key: PRNGKey, anchor: TreeField[UType], direction: TreeField[UType],
    periodic: tuple[bool, ...],
) -> Chord:
    """Draw the first point from a full chord in one fixed chart."""
    chart_key, run_key, t_key, _, _ = _slice_keys(key, periodic)
    offset = None
    if periodic:
        anchor, offset = _open_chart(chart_key, anchor, periodic)
    left, right = _slice_bounds(anchor, direction)
    point, t = _pick_point_in_interval(t_key, anchor, direction, left, right)
    if periodic:
        point = _close_chart(point, offset, periodic)
    return Chord(run_key, left, right, t, point, offset)


def retry_chord(
    chord: Chord, anchor: TreeField[UType], direction: TreeField[UType],
    periodic: tuple[bool, ...],
) -> Chord:
    """Shrink against the rejected point and prepare the next trial."""
    # Reuse the seam for the whole bracket, including every rejection.
    key, t_key = random.split(chord.key)
    left, right = _shrink_interval(chord.t, chord.left, chord.right)
    if periodic:
        anchor = _to_chart(anchor, chord.offset, periodic)
    point, t = _pick_point_in_interval(t_key, anchor, direction, left, right)
    if periodic:
        point = _close_chart(point, chord.offset, periodic)
    return Chord(key, left, right, t, point, chord.offset)


def _new_proposal(
    key: PRNGKey,
    U0: TreeField[UType],
    direction: TreeField[UType],
    log_L_constraint: FloatArray,
    log_likelihood_fn: Callable[[UType], FloatArray],
    periodic: tuple[bool, ...] = (),
    *,
    batch: EvaluationBatch = SCALAR,
) -> tuple[TreeField[UType], FloatArray, IntArray]:
    """Complete one chord, scheduling only the still-rejected proposals."""

    @batch.per_chain
    def start(key, anchor, direction):
        return start_chord(key, anchor, direction, periodic)

    @batch.per_chain
    def advance(chord, anchor, direction, rejected):
        return jax.lax.cond(
            rejected, lambda: retry_chord(chord, anchor, direction, periodic), lambda: chord,
        )

    def evaluate(u):
        return log_likelihood_fn(u).astype(log_L_constraint.dtype)

    def test(chord, values, calls, ready):
        result = batch.evaluate(evaluate, chord.point.tree, values, ready)
        values = jnp.where(ready, result, values)
        calls = calls + ready.astype(mp_policy.count_dtype)
        rejected = ready & ~(values > log_L_constraint)
        return chord, values, calls, rejected

    def retry(state):
        chord, values, calls, rejected = state
        chord = advance(chord, U0, direction, rejected)
        return test(chord, values, calls, rejected)

    ready = jnp.asarray(True) if batch.valid is None else batch.valid
    initial = test(
        start(key, U0, direction),
        jnp.full_like(log_L_constraint, -jnp.inf),
        jnp.zeros_like(log_L_constraint, dtype=mp_policy.count_dtype),
        ready,
    )
    chord, values, calls, _ = jax.lax.while_loop(lambda state: jnp.any(state[-1]), retry, initial)
    return chord.point, values, calls
