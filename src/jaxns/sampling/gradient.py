"""Reversible gradient-based transitions for the strict unit-cube prior."""

from collections.abc import Callable
from typing import NamedTuple

import jax
from jax import numpy as jnp
from jax import random

from jaxns.mixed_precision import mp_policy
from jaxns.pytree import TreeField
from jaxns.sampling.evaluation import EvaluationBatch
from jaxns.sampling.slice import _new_proposal

Likelihood = Callable[[jax.Array], jax.Array]


class DirectionGeometry(NamedTuple):
    axes: jax.Array  # [D, D] eigenvectors in columns
    precision: jax.Array  # [D] inverse variances in the eigenbasis


def hessian_geometry(
    hessian: jax.Array,
    contour_scale: jax.Array,
) -> DirectionGeometry:
    """Floor the precision at the inverse variance of a uniform cube axis."""
    curvature = -hessian.astype(mp_policy.measure_dtype)
    finite = jnp.all(jnp.isfinite(curvature))
    values, axes = jnp.linalg.eigh(jnp.where(finite, curvature, 0.0))
    floor = 12.0
    precision = jnp.maximum(values / jnp.maximum(contour_scale, 1e-12), floor)
    # A nonfinite derivative or a failed eigensolve defines an isotropic law
    # at this endpoint. The same rule enters the reverse proposal density.
    usable = finite & jnp.all(jnp.isfinite(precision)) & jnp.all(jnp.isfinite(axes))
    return DirectionGeometry(
        jnp.where(usable, axes, jnp.eye(curvature.shape[0], dtype=curvature.dtype)),
        jnp.where(usable, precision, floor),
    )


def log_direction_density(direction: jax.Array, geometry: DirectionGeometry) -> jax.Array:
    """Angular central Gaussian log density, up to a shared sphere constant."""
    components = geometry.axes.T @ direction
    quadratic = jnp.sum(geometry.precision * components**2)
    return 0.5 * (jnp.sum(jnp.log(geometry.precision)) - direction.size * jnp.log(quadratic))


def hessian_slice_chain(
    key: jax.Array,
    point: jax.Array,
    log_likelihood: jax.Array,
    contour: jax.Array,
    likelihood: Likelihood,
    num_slices: int,
    periodic: tuple[bool, ...],
    peak: jax.Array | None,
    effective_dimension: int | None,
    *,
    batch: EvaluationBatch = EvaluationBatch(),
) -> tuple[jax.Array, jax.Array, jax.Array, tuple[jax.Array, jax.Array]]:
    """Sample full chords and correct the direction law at both endpoints."""
    hessian = jax.hessian(likelihood)

    # Use the largest likelihood observed BEFORE dispatch for both endpoints.
    # A standalone transition has no population, so uses fixed unit scale.
    dimension = point.shape[-1]
    scale = (
        jnp.ones_like(contour) if peak is None
        else 2.0 * (peak - contour) / ((effective_dimension or dimension) + 2)
    )

    def geometry_at(x):
        matrix = batch.evaluate(hessian, x, jnp.zeros((*x.shape, dimension), x.dtype))
        return batch.per_chain(hessian_geometry)(matrix, scale)

    @batch.per_chain
    def propose(step_key, x, geometry):
        direction_key, chord_key, accept_key = random.split(step_key, 3)
        normal = random.normal(direction_key, x.shape, dtype=geometry.precision.dtype)
        v = geometry.axes @ (normal / jnp.sqrt(geometry.precision))
        v = (v / jnp.linalg.norm(v)).astype(x.dtype)
        return v, chord_key, accept_key

    @batch.per_chain
    def correct(accept_key, v, x, log_l, geometry, y, proposed_log_l, proposed_geometry):
        log_ratio = log_direction_density(v, proposed_geometry) - log_direction_density(v, geometry)
        # For fixed v the chord kernel is reversible. Only the relative
        # angular densities remain. Rejections are retained as self-transitions.
        accept = jnp.log(random.uniform(accept_key, dtype=log_ratio.dtype)) < jnp.minimum(
            0.0, log_ratio
        )
        return jax.tree.map(
            lambda new, old: jnp.where(accept, new, old),
            (y, proposed_log_l, proposed_geometry),
            (x, log_l, geometry),
        )

    def transition(carry, step_key):
        x, log_l, geometry, calls = carry
        v, chord_key, accept_key = propose(step_key, x, geometry)
        y, proposed_log_l, chord_calls = _new_proposal(
            chord_key, TreeField(x), TreeField(v), contour, likelihood, periodic, batch=batch,
        )
        x, log_l, geometry = correct(
            accept_key, v, x, log_l, geometry, y.tree, proposed_log_l.astype(log_l.dtype),
            geometry_at(y.tree),
        )
        return (x, log_l, geometry, calls + chord_calls + 1), (x, log_l)

    # Count each differentiated model evaluation once, including the seed.
    initial = (point, log_likelihood, geometry_at(point), jnp.ones_like(contour, mp_policy.count_dtype))
    keys = batch.per_chain(lambda k: random.split(k, num_slices))(key)
    (x, log_l, _, calls), history = jax.lax.scan(transition, initial, batch.scan_axes(keys))
    return x, log_l, calls, history


def cube_drift(
    point: jax.Array,
    velocity: jax.Array,
    time: jax.Array,
    periodic: tuple[bool, ...] = (),
) -> tuple[jax.Array, jax.Array]:
    """Advance exactly across any number of cube faces or periodic seams."""
    unfolded = point + time * velocity
    phase = jnp.mod(unfolded, 2.0)
    forward = phase < 1.0
    folded = jnp.where(forward, phase, 2.0 - phase)
    reflected = jnp.where(forward, velocity, -velocity)
    if periodic:
        mask = jnp.asarray(periodic)
        folded = jnp.where(mask, jnp.mod(unfolded, 1.0), folded)
        reflected = jnp.where(mask, velocity, reflected)
    return folded, reflected


def midpoint_trajectory(
    point: jax.Array,
    velocity: jax.Array,
    step: jax.Array,
    num_bounces: int,
    gradient: Callable[[jax.Array], jax.Array],
    periodic: tuple[bool, ...] = (),
    *,
    velocity_scale: jax.Array | None = None,
    batch: EvaluationBatch = EvaluationBatch(),
) -> tuple[jax.Array, jax.Array]:
    """Compose fixed half drifts and norm-preserving midpoint reflections."""
    @batch.per_chain
    def drift(x, v, time):
        if velocity_scale is not None:
            time = time * velocity_scale
        return cube_drift(x, v, 0.5 * time, periodic)

    @batch.per_chain
    def reflect(v, g):
        if velocity_scale is not None:
            # Drift is D v in cube space. Reflect the standard normal v
            # about D grad(log L) in velocity space, preserving its norm.
            g = g * velocity_scale
        magnitude = jnp.max(jnp.abs(g))
        # Flat and undefined gradients deterministically leave v alone. This
        # choice depends only on the midpoint and is identical in reverse.
        g = jnp.where((magnitude > 0) & jnp.isfinite(magnitude), g / magnitude, 0.0)
        norm = jnp.linalg.norm(g)
        normal = g / jnp.where(norm > 0, norm, 1.0)
        return v - 2.0 * jnp.dot(v, normal) * normal

    def bounce(_, carry):
        x, v = drift(*carry, step)
        g = batch.evaluate(gradient, x, jnp.zeros_like(x))
        return drift(x, reflect(v, g), step)

    return jax.lax.fori_loop(0, num_bounces, bounce, (point, velocity))
