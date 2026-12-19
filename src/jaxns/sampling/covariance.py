"""Frozen sampling geometry and contour covariance for slice directions."""

from __future__ import annotations

import dataclasses

import jax
from jax import numpy as jnp
from jax import random
from jax.flatten_util import ravel_pytree

from jaxns.mixed_precision import mp_policy
from jaxns.pytree import PureDataclassPytree, TreeField
from jaxns.samples import Samples
from jaxns.sampling.reflection import ReflectionSettings
from jaxns.types import FloatArray, IntArray


@dataclasses.dataclass(frozen=True, slots=True)
class DirectionContext(PureDataclassPytree):
    """Only these frozen values travel with a constrained worker request."""

    cholesky: FloatArray | None = None  # [D,D] externally fixed direction law
    donors: FloatArray | None = None  # [M,D]
    donor_log_l: FloatArray | None = None  # [M]
    donor_birth: FloatArray | None = None  # [M] parent contours
    donor_ids: IntArray | None = None  # [M] append-order identities
    peak: FloatArray | None = None  # [] observed before dispatch
    crossfit_cholesky: FloatArray | None = None  # [2,D,D] indexed by seed group
    fit_key: jax.Array | None = None  # [2] legacy key or [] typed key for the frozen partition
    reflection: ReflectionSettings | None = None

    def cholesky_for_seed(self, seed_id: IntArray) -> FloatArray | None:
        if self.crossfit_cholesky is None:
            return self.cholesky
        # A caller with no seed identity cannot exclude it from a fitted group.
        group = _fit_group(self.fit_key, seed_id)
        factor = self.crossfit_cholesky[group]
        return jnp.where(seed_id >= 0, factor, jnp.eye(factor.shape[0], dtype=factor.dtype))


DirectionContext.register_pytree()


@dataclasses.dataclass(frozen=True, slots=True)
class ContourCovariance(PureDataclassPytree):
    context: DirectionContext
    mean: FloatArray  # [D]
    log_x: FloatArray  # [] expected log volume at last refresh
    contour: FloatArray  # []
    num_points: IntArray  # []
    num_updates: IntArray  # []


ContourCovariance.register_pytree()


def empty_covariance(dimension: int, donor_count: int) -> ContourCovariance:
    dtype = mp_policy.measure_dtype
    zero = jnp.asarray(0, mp_policy.count_dtype)
    return ContourCovariance(
        DirectionContext(
            crossfit_cholesky=jnp.stack([jnp.eye(dimension, dtype=dtype)] * 2),
            fit_key=random.PRNGKey(0),
            donors=jnp.zeros((donor_count, dimension), dtype) if donor_count else None,
            donor_log_l=jnp.full((donor_count,), -jnp.inf, dtype) if donor_count else None,
            donor_birth=jnp.full((donor_count,), jnp.inf, dtype) if donor_count else None,
            donor_ids=jnp.full((donor_count,), -1, mp_policy.index_dtype) if donor_count else None,
        ),
        jnp.full((dimension,), 0.5, dtype),
        jnp.asarray(0.0, dtype),
        jnp.asarray(-jnp.inf, dtype),
        zero,
        zero,
    )


def _fit_group(key: jax.Array, row_id: IntArray) -> IntArray:
    """Assign an append-order identity to a group without inspecting its coordinates."""
    word = jnp.asarray(row_id, dtype=mp_policy.index_dtype).astype(jnp.uint32)
    return random.bits(random.fold_in(key, word), (), dtype=jnp.uint32) % 2


def _population_factor(points: FloatArray, mask: jax.Array, ridge: float) -> jax.Array:
    count = jnp.sum(mask, dtype=mp_policy.count_dtype)
    mean = jnp.sum(jnp.where(mask[:, None], points, 0.0), axis=0) / jnp.maximum(count, 1)
    centred = jnp.where(mask[:, None], points - mean, 0.0)
    covariance = centred.T @ centred / jnp.maximum(count - 1, 1)
    variance = jnp.trace(covariance) / points.shape[1]
    scale = jnp.where(variance > 0.0, variance, 1.0 / 12.0)
    identity = jnp.eye(points.shape[1], dtype=points.dtype)
    chol = jnp.linalg.cholesky(covariance + ridge * scale * identity)
    usable = (count >= 2) & jnp.all(jnp.isfinite(chol))
    return jnp.where(usable, chol, identity)


def refresh_covariance(
    previous: ContourCovariance,
    key: jax.Array,
    samples: Samples,
    num_samples: IntArray,
    contour: FloatArray,
    log_x: FloatArray,
    interval: float,
    ridge: float,
) -> ContourCovariance:
    """Fit the equally weighted classic population alive at the dispatch contour."""

    def fit(_):
        points = jax.vmap(lambda u: ravel_pytree(u)[0])(samples.U_samples)
        points = points.astype(mp_policy.measure_dtype)
        ids = jnp.arange(points.shape[0], dtype=mp_policy.index_dtype)
        # A stored child born deeper than this contour is already conditional
        # on a smaller region. Only lineages crossing the contour represent
        # its constrained prior. This is also the stationary seed criterion.
        valid = (
            (ids < num_samples)
            & (samples.log_L_constraints <= contour)
            & (samples.log_likelihoods > contour)
        )
        count = jnp.sum(valid, dtype=mp_policy.count_dtype)
        mean = jnp.sum(jnp.where(valid[:, None], points, 0.0), axis=0) / jnp.maximum(count, 1)
        partition_key, donor_key = random.split(key)
        groups = jax.vmap(lambda i: _fit_group(partition_key, i))(ids)
        # Including a chain's own starting point in its direction covariance
        # biases even a flat cube. Fit each group's factor using only the other
        # group. The identity partition and both factors stay fixed until refresh.
        factors = jnp.stack([
            _population_factor(points, valid & (groups != group), ridge) for group in (0, 1)
        ])
        context = dataclasses.replace(
            previous.context, crossfit_cholesky=factors, fit_key=partition_key,
        )
        if context.donors is not None:
            # One uniform subset without replacement per refresh. Fix it for
            # the entire chain. Append-only IDs let us exclude its own seed.
            size = context.donors.shape[0]
            priorities = random.bits(donor_key, shape=ids.shape, dtype=jnp.uint32)
            scores = jnp.where(valid, priorities.astype(jnp.int64), -1)
            _, indices = jax.lax.top_k(scores, min(size, points.shape[0]))
            indices = indices.astype(mp_policy.index_dtype)
            indices = jnp.pad(indices, (0, size - indices.size), constant_values=-1)
            selected = (indices >= 0) & valid[jnp.maximum(indices, 0)]
            context = dataclasses.replace(
                context,
                donors=points[jnp.maximum(indices, 0)],
                donor_birth=jnp.where(selected, samples.log_L_constraints[indices], jnp.inf).astype(
                    points.dtype
                ),
                donor_log_l=jnp.where(selected, samples.log_likelihoods[indices], -jnp.inf).astype(
                    points.dtype
                ),
                donor_ids=jnp.where(selected, indices, -1),
            )
        updated = ContourCovariance(context, mean, log_x, contour, count, previous.num_updates + 1)
        return jax.lax.cond(count >= 2, lambda _: updated, lambda _: previous, None)

    due = (previous.num_updates == 0) | (jnp.abs(log_x - previous.log_x) >= interval)
    return jax.lax.cond(due, fit, lambda _: previous, None)


def population_direction(
    key: jax.Array,
    point: TreeField,
    context: DirectionContext,
    seed_id: IntArray,
    contour: FloatArray,
    differential_probability: float,
) -> TreeField:
    """Choose one unoriented line from a frozen, position-independent law."""
    factor = context.cholesky_for_seed(seed_id)
    if factor is None:
        raise ValueError("A population direction requires fitted or fixed covariance.")
    flat, unravel = ravel_pytree(point.tree)
    noise = random.normal(key, flat.shape, dtype=flat.dtype)
    direction = factor @ noise.astype(factor.dtype)
    if differential_probability:
        mix, pair = random.split(random.fold_in(key, 1))
        eligible = (context.donor_log_l > contour) & (context.donor_ids != seed_id)
        if context.donor_birth is not None:
            eligible &= context.donor_birth <= contour
        # Exchangeable priorities select two distinct donors above this lane's
        # actual contour, even if the cached covariance was fitted shallower.
        priority = random.uniform(pair, eligible.shape, dtype=mp_policy.measure_dtype)
        _, ij = jax.lax.top_k(jnp.where(eligible, priority, -1.0), 2)
        difference = context.donors[ij[1]] - context.donors[ij[0]]
        use_pair = (random.uniform(mix) < differential_probability) & jnp.all(eligible[ij])
        direction = jnp.where(use_pair & jnp.any(difference != 0.0), difference, direction)
    return TreeField(unravel((direction / jnp.linalg.norm(direction)).astype(flat.dtype)))
