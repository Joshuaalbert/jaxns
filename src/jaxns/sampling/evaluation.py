"""Schedule model calls independently of the number of logical chains."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from jaxns.types import BoolArray, UType


def validate_batch_size(size: int | None) -> None:
    if size is not None and (type(size) is not int or size < 1):
        raise ValueError("likelihood_batch_size must be a positive Python integer or None.")


def evaluate_ready(
    evaluate: Callable[[UType], jax.Array],
    proposals: UType,
    ready: BoolArray,
    output: jax.Array,
    batch_size: int | None,
) -> jax.Array:
    """Evaluate ready points in fixed-size batches and restore logical lane order.

    The leading axis of each input leaf and of the output buffer identifies
    a chain. Only the input points move. Keys, brackets, histories and gradient
    state stay in their original lanes. A scalar call keeps lax.cond lazy.
    """
    width = ready.shape[0]
    size = min(batch_size or width, width)

    def run(points):
        if size == 1:
            return evaluate(jax.tree.map(lambda x: x[0], points))[None]
        return jax.vmap(evaluate)(points)

    if size == width:
        # A single full-width program avoids packing overhead on cheap models.
        def fill(x):
            mask = ready.reshape((width,) + (1,) * (x.ndim - 1))
            return jnp.where(mask, x, jnp.full_like(x, 0.5))

        def full_batch():
            result = run(jax.tree.map(fill, proposals))
            mask = ready.reshape((width,) + (1,) * (result.ndim - 1))
            return jnp.where(mask, result, output)

        return jax.lax.cond(jnp.any(ready), full_batch, lambda: output)

    # A prefix sum assigns each ready point a unique slot. The sentinel
    # width reads U=0.5 in the tail and drops the corresponding output.
    slots = jnp.cumsum(ready, dtype=jnp.int32)
    count = slots[-1]
    capacity = ((width + size - 1) // size) * size
    ids = jnp.full((capacity,), width, jnp.int32)
    ids = ids.at[jnp.where(ready, slots - 1, capacity)].set(
        jnp.arange(width, dtype=jnp.int32), mode="drop",
    )

    def batch(i, values):
        lanes = jax.lax.dynamic_slice_in_dim(ids, i * size, size)
        points = jax.tree.map(
            lambda x: x.at[lanes].get(mode="fill", fill_value=0.5), proposals,
        )
        return values.at[lanes].set(run(points), mode="drop")

    return jax.lax.fori_loop(0, (count + size - 1) // size, batch, output)


class EvaluationBatch(NamedTuple):
    """Execution policy for the same single-point and packed transitions.

    A missing mask denotes a scalar program, including the reference path
    vmapped over whole chains. Otherwise only geometry and random draws map
    over logical chains. Model calls use the current readiness mask.
    """

    valid: BoolArray | None = None  # [S] or scalar execution
    size: int | None = None

    def per_chain(self, fn: Callable) -> Callable:
        return fn if self.valid is None else jax.vmap(fn)

    def scan_axes(self, tree):
        """Swap the chain and transition axes on entry and exit from scan."""
        if self.valid is None:
            return tree
        return jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), tree)

    def flatten_points(self, points: UType) -> tuple[jax.Array, Callable]:
        """Keep a single-point unravel function for model differentiation."""
        if self.valid is None:
            return ravel_pytree(points)
        _, unravel = ravel_pytree(jax.tree.map(lambda x: x[0], points))
        return jax.vmap(lambda x: ravel_pytree(x)[0])(points), unravel

    def evaluate(self, fn: Callable, points, output: jax.Array, ready=None) -> jax.Array:
        if self.valid is None:
            return fn(points)
        mask = self.valid if ready is None else ready
        return evaluate_ready(fn, points, mask, output, self.size)


# The reference policy has no dynamic leaves and is safe to share across traces.
SCALAR = EvaluationBatch()
